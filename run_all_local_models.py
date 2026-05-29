#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

from hermes_quant_eval import load_results, write_report

SERVICE_PATH = Path.home() / ".config/systemd/user/llama-server.service"
DEFAULT_HEALTH_URL = "http://127.0.0.1:8080/health"
PROJECT_DIR = Path(__file__).resolve().parent

MODELS = [
    {
        "name": "local-qwen3",
        "model_path": "/home/maciej/models/qwen3/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        "hermes_model": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        "mtp": False,
    },
    {
        "name": "local-qwen35-mtp",
        "model_path": "/home/maciej/models/qwen3/Qwen3.5-4B-Q4_K_M.gguf",
        "hermes_model": "Qwen3.5-4B-Q4_K_M.gguf",
        "mtp": True,
    },
    {
        "name": "local-qwen35-nonmtp",
        "model_path": "/home/maciej/models/qwen3/Qwen3.5-4B-Q4_K_M-nonmtp.gguf",
        "hermes_model": "Qwen3.5-4B-Q4_K_M-nonmtp.gguf",
        "mtp": False,
    },
]


def run(cmd: list[str], *, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, text=True, capture_output=True, timeout=timeout)


def render_service(original: str, model: dict[str, object]) -> str:
    lines = original.splitlines()
    rendered: list[str] = []
    skip_next_mtp_value = False
    for line in lines:
        stripped = line.strip()
        if skip_next_mtp_value:
            skip_next_mtp_value = False
            continue
        if line.startswith("Description="):
            rendered.append(f"Description=Llama.cpp Server ({model['name']})")
            continue
        if stripped.startswith("--model "):
            suffix = " \\" if line.rstrip().endswith("\\") else ""
            rendered.append(f"    --model {model['model_path']}{suffix}")
            continue
        if stripped.startswith("--spec-type "):
            continue
        if stripped.startswith("--spec-draft-n-max"):
            if stripped == "--spec-draft-n-max":
                skip_next_mtp_value = True
            continue
        rendered.append(line)

    if model["mtp"]:
        out: list[str] = []
        inserted = False
        for line in rendered:
            if line.strip().startswith("--no-warmup") and not inserted:
                out.append("    --spec-type draft-mtp \\")
                out.append("    --spec-draft-n-max 2 \\")
                inserted = True
            out.append(line)
        rendered = out
    return "\n".join(rendered).rstrip() + "\n"


def write_single_model_config(path: Path, model: dict[str, object]) -> None:
    data = {
        "models": [
            {
                "name": model["name"],
                "provider": "local",
                "model": model["hermes_model"],
            }
        ]
    }
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def wait_for_health(url: str, timeout: int) -> None:
    deadline = time.time() + timeout
    last_error = ""
    while time.time() < deadline:
        proc = subprocess.run(
            ["python3", "-c", f"import urllib.request; print(urllib.request.urlopen('{url}', timeout=5).read().decode())"],
            text=True,
            capture_output=True,
        )
        if proc.returncode == 0:
            text = (proc.stdout + proc.stderr).lower()
            if "ok" in text or "true" in text or proc.stdout.strip():
                print(f"health ok: {proc.stdout.strip()}", flush=True)
                return
        last_error = (proc.stderr or proc.stdout).strip()
        time.sleep(3)
    raise SystemExit(f"Timed out waiting for {url}: {last_error}")


def run_eval_for_model(model: dict[str, object], args: argparse.Namespace) -> Path:
    config_path = PROJECT_DIR / f".model.{model['name']}.json"
    out_path = PROJECT_DIR / f"results.{model['name']}.jsonl"
    report_path = PROJECT_DIR / f"report.{model['name']}.md"
    write_single_model_config(config_path, model)
    cmd = [
        "python3",
        "hermes_quant_eval.py",
        "--models",
        str(config_path),
        "--prompts",
        args.prompts,
        "--out",
        str(out_path),
        "--report",
        str(report_path),
        "--repeats",
        str(args.repeats),
        "--timeout",
        str(args.eval_timeout),
    ]
    if args.limit:
        cmd.extend(["--limit", str(args.limit)])
    proc = subprocess.run(cmd, cwd=PROJECT_DIR, text=True, timeout=args.eval_command_timeout)
    if proc.returncode != 0:
        raise SystemExit(f"Eval failed for {model['name']} with return code {proc.returncode}")
    return out_path


def merge_results(paths: list[Path], out_path: Path, report_path: Path) -> None:
    rows = []
    with out_path.open("w", encoding="utf-8") as merged:
        for path in paths:
            text = path.read_text(encoding="utf-8")
            merged.write(text)
            if text and not text.endswith("\n"):
                merged.write("\n")
            rows.extend(load_results(path))
    write_report(report_path, rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Switch llama-server GGUFs and run Hermes Quant-Eval for each model.")
    parser.add_argument("--prompts", default="prompts.json")
    parser.add_argument("--out", default="results.all.jsonl")
    parser.add_argument("--report", default="report.all.md")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--health-url", default=DEFAULT_HEALTH_URL)
    parser.add_argument("--health-timeout", type=int, default=180)
    parser.add_argument("--eval-timeout", type=int, default=180)
    parser.add_argument("--eval-command-timeout", type=int, default=7200)
    args = parser.parse_args()

    original = SERVICE_PATH.read_text(encoding="utf-8")
    backup_path = SERVICE_PATH.with_suffix(".service.hermes-quant-eval.bak")
    shutil.copy2(SERVICE_PATH, backup_path)
    result_paths: list[Path] = []

    try:
        for model in MODELS:
            print(f"\n=== {model['name']} ===", flush=True)
            SERVICE_PATH.write_text(render_service(original, model), encoding="utf-8")
            run(["systemctl", "--user", "daemon-reload"])
            run(["systemctl", "--user", "restart", "llama-server.service"], timeout=30)
            wait_for_health(args.health_url, args.health_timeout)
            result_paths.append(run_eval_for_model(model, args))
        merge_results(result_paths, PROJECT_DIR / args.out, PROJECT_DIR / args.report)
        print(f"\nMerged results: {PROJECT_DIR / args.out}", flush=True)
        print(f"Merged report:  {PROJECT_DIR / args.report}", flush=True)
    finally:
        SERVICE_PATH.write_text(original, encoding="utf-8")
        run(["systemctl", "--user", "daemon-reload"])
        run(["systemctl", "--user", "restart", "llama-server.service"], timeout=30)
        print(f"Restored original service from backup: {backup_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
