#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
SESSION_ID_RE = re.compile(r"session_id:\s*([^\s]+)")
TOKEN_PATTERNS = {
    "input_tokens": [
        r"(?:input|prompt)\s+tokens?\s*[:=]\s*([0-9][0-9,]*)",
        r"prompt[_\s-]?tokens?\s*[:=]\s*([0-9][0-9,]*)",
    ],
    "output_tokens": [
        r"(?:output|completion)\s+tokens?\s*[:=]\s*([0-9][0-9,]*)",
        r"completion[_\s-]?tokens?\s*[:=]\s*([0-9][0-9,]*)",
    ],
    "total_tokens": [
        r"total\s+tokens?\s*[:=]\s*([0-9][0-9,]*)",
        r"total[_\s-]?tokens?\s*[:=]\s*([0-9][0-9,]*)",
    ],
}
TOKENS_PER_SECOND_PATTERNS = [
    r"Generation:\s+([0-9]+(?:[.,][0-9]+)?)\s+t/s",
    r"eval rate:\s+([0-9]+(?:\.[0-9]+)?)\s+tokens/s",
    r"([0-9]+(?:\.[0-9]+)?)\s+tokens per second",
    r"([0-9]+(?:\.[0-9]+)?)\s+tok/s",
    r"([0-9]+(?:\.[0-9]+)?)\s+tokens/s",
]
STDERR_TAIL_CHARS = 1200
OUTPUT_PREVIEW_CHARS = 3000


def strip_cli_noise(text: str) -> str:
    text = ANSI_RE.sub("", text or "")
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            lines.append(line)
            continue
        if stripped.startswith("session_id:"):
            continue
        if stripped.startswith("usage:"):
            continue
        if "hermes: error:" in stripped:
            lines.append(line)
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def read_json(path: str | Path) -> Any:
    p = Path(path)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, FileNotFoundError) as exc:
        raise SystemExit(f"Cannot load {p}: {exc}") from exc


def load_models(path: str | Path) -> list[dict[str, Any]]:
    data = read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise SystemExit(f"{path}: expected top-level object with a 'models' list")
    for idx, model in enumerate(data["models"], 1):
        if not isinstance(model, dict):
            raise SystemExit(f"{path}: model #{idx} must be an object")
        if not isinstance(model.get("name"), str) or not model["name"]:
            raise SystemExit(f"{path}: model #{idx} must have a non-empty string 'name'")
        if not isinstance(model.get("provider"), str) or not model["provider"]:
            raise SystemExit(f"{path}: model #{idx} must have a non-empty string 'provider'")
        if not isinstance(model.get("model"), str) or not model["model"]:
            raise SystemExit(f"{path}: model #{idx} must have a non-empty string 'model'")
        if "extra_args" in model and not isinstance(model["extra_args"], list):
            raise SystemExit(f"{path}: model #{idx} 'extra_args' must be a list")
    return data["models"]


def load_prompts(path: str | Path) -> list[dict[str, Any]]:
    data = read_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("prompts"), list):
        raise SystemExit(f"{path}: expected top-level object with a 'prompts' list")
    for idx, case in enumerate(data["prompts"], 1):
        if not isinstance(case, dict):
            raise SystemExit(f"{path}: prompt #{idx} must be an object")
        if not isinstance(case.get("id"), str) or not case["id"]:
            raise SystemExit(f"{path}: prompt #{idx} must have a non-empty string 'id'")
        if not isinstance(case.get("prompt"), str) or not case["prompt"]:
            raise SystemExit(f"{path}: prompt #{idx} must have a non-empty string 'prompt'")
        if "max_words" in case and not isinstance(case["max_words"], int):
            raise SystemExit(f"{path}: prompt #{idx} 'max_words' must be an integer")
    return data["prompts"]


def build_hermes_cmd(model: dict[str, Any], prompt: str, hermes_bin: str) -> list[str]:
    cmd = [
        hermes_bin,
        "chat",
        "-q",
        prompt,
        "--provider",
        model["provider"],
        "-m",
        model["model"],
        "-Q",
    ]
    toolsets = model.get("toolsets")
    if toolsets:
        cmd.extend(["-t", str(toolsets)])
    skills = model.get("skills")
    if skills:
        cmd.extend(["-s", str(skills)])
    if model.get("verbose"):
        cmd.append("-v")
    cmd.extend(str(part) for part in model.get("extra_args", []))
    return cmd


def parse_first_int(patterns: list[str], text: str) -> int | None:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1).replace(",", ""))
    return None


def parse_tokens_per_second(text: str) -> float | None:
    for pattern in TOKENS_PER_SECOND_PATTERNS:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return float(match.group(1).replace(",", "."))
    return None


def approx_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def extract_metrics(raw_text: str, prompt: str, output: str, seconds: float) -> dict[str, Any]:
    input_tokens = parse_first_int(TOKEN_PATTERNS["input_tokens"], raw_text)
    output_tokens = parse_first_int(TOKEN_PATTERNS["output_tokens"], raw_text)
    total_tokens = parse_first_int(TOKEN_PATTERNS["total_tokens"], raw_text)
    exact_usage = any(value is not None for value in (input_tokens, output_tokens, total_tokens))

    approx_input = approx_tokens(prompt)
    approx_output = approx_tokens(output)

    if input_tokens is None:
        input_tokens = approx_input
    if output_tokens is None:
        output_tokens = approx_output
    if total_tokens is None:
        total_tokens = input_tokens + output_tokens

    parsed_tps = parse_tokens_per_second(raw_text)
    if parsed_tps is not None:
        tokens_per_second = parsed_tps
        token_metric_source = "parsed"
    elif seconds > 0 and output_tokens:
        tokens_per_second = round(output_tokens / seconds, 2)
        token_metric_source = "estimated_output_tokens_per_second"
    else:
        tokens_per_second = None
        token_metric_source = "unavailable"

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "approx_input_tokens": approx_input,
        "approx_output_tokens": approx_output,
        "token_usage_source": "parsed" if exact_usage else "estimated_chars_div_4",
        "tokens_per_second": tokens_per_second,
        "token_speed_source": token_metric_source,
    }


def extract_session_id(text: str) -> str | None:
    match = SESSION_ID_RE.search(text)
    return match.group(1) if match else None


def extract_reasoning_chars(text: str) -> int | None:
    match = re.search(r"Captured reasoning \(([0-9,]+) chars\)", text)
    if match:
        return int(match.group(1).replace(",", ""))
    return None


def detect_tool_calls(text: str) -> bool:
    lower = text.lower()
    markers = ["tool call", "tool_calls", "calling tool", "running tool", "mcp servers", "tool preview"]
    return any(marker in lower for marker in markers)


def _base_result(model: dict[str, Any], case: dict[str, Any], repeat: int) -> dict[str, Any]:
    return {
        "model": model["name"],
        "provider": model["provider"],
        "hermes_model": model["model"],
        "case_id": case["id"],
        "repeat": repeat,
        "category": case.get("category", ""),
        "prompt": case["prompt"],
    }


def run_one(model: dict[str, Any], case: dict[str, Any], timeout: int, repeat: int, hermes_bin: str) -> dict[str, Any]:
    cmd = build_hermes_cmd(model, case["prompt"], hermes_bin)
    result = _base_result(model, case, repeat)
    start = time.perf_counter()
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
        stdout, stderr_raw = proc.communicate(timeout=timeout)
        seconds = time.perf_counter() - start
        raw_text = f"{stdout}\n{stderr_raw}"
        output = strip_cli_noise(stdout)
        stderr = strip_cli_noise(stderr_raw)
        checks = check_output(output, case)
        result.update({
            "completed": proc.returncode == 0 and bool(output),
            "timeout": False,
            "returncode": proc.returncode,
            "seconds": round(seconds, 3),
            "output_words": len(output.split()),
            "empty_output": not bool(output),
            "session_id": extract_session_id(raw_text),
            "reasoning_chars": extract_reasoning_chars(raw_text),
            "tool_calls_detected": detect_tool_calls(raw_text),
            **extract_metrics(raw_text, case["prompt"], output, seconds),
            **checks,
            "output": output,
            "stderr_tail": stderr[-STDERR_TAIL_CHARS:],
            "command": cmd,
        })
    except subprocess.TimeoutExpired as exc:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                stdout, stderr_raw = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                stdout, stderr_raw = proc.communicate()
        else:
            stdout = exc.stdout or ""
            stderr_raw = exc.stderr or ""
        seconds = time.perf_counter() - start
        output = strip_cli_noise(stdout) if isinstance(stdout, str) else ""
        stderr = strip_cli_noise(stderr_raw) if isinstance(stderr_raw, str) else ""
        raw_text = f"{stdout}\n{stderr_raw}"
        result.update({
            "completed": False,
            "timeout": True,
            "returncode": None,
            "seconds": round(seconds, 3),
            "output_words": len(output.split()),
            "empty_output": not bool(output),
            "session_id": extract_session_id(raw_text),
            "reasoning_chars": extract_reasoning_chars(raw_text),
            "tool_calls_detected": detect_tool_calls(raw_text),
            **extract_metrics(raw_text, case["prompt"], output, seconds),
            **_failed_checks(),
            "output": output,
            "stderr_tail": stderr[-STDERR_TAIL_CHARS:],
            "command": cmd,
        })
    except OSError as exc:
        seconds = time.perf_counter() - start
        result.update({
            "completed": False,
            "timeout": False,
            "returncode": None,
            "seconds": round(seconds, 3),
            "output_words": 0,
            "empty_output": True,
            "session_id": None,
            "reasoning_chars": None,
            "tool_calls_detected": False,
            **extract_metrics("", case["prompt"], "", seconds),
            **_failed_checks(),
            "output": "",
            "stderr_tail": str(exc),
            "command": cmd,
        })
    return result


def _failed_checks() -> dict[str, Any]:
    return {
        "required_phrase_found": None,
        "must_include_all_found": None,
        "must_include_any_found": None,
        "must_include_groups_found": None,
        "must_not_include_pass": None,
        "max_words_pass": None,
        "valid_json_pass": None,
        "auto_checks_pass": False,
    }


def check_required_phrase(output: str, case: dict[str, Any]) -> bool | None:
    phrase = case.get("required_phrase")
    if not phrase:
        return None
    return phrase.lower() in output.lower()


def contains_all(output: str, values: list[str]) -> bool | None:
    if not values:
        return None
    text = output.lower()
    return all(value.lower() in text for value in values)


def contains_any(output: str, values: list[str]) -> bool | None:
    if not values:
        return None
    text = output.lower()
    return any(value.lower() in text for value in values)


def excludes_all(output: str, values: list[str]) -> bool | None:
    if not values:
        return None
    text = output.lower()
    return all(value.lower() not in text for value in values)


def contains_each_group(output: str, groups: list[list[str]]) -> bool | None:
    if not groups:
        return None
    text = output.lower()
    return all(any(value.lower() in text for value in group) for group in groups)


def valid_json_object(output: str) -> bool | None:
    if not output.strip():
        return False
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, dict)


def check_output(output: str, case: dict[str, Any]) -> dict[str, Any]:
    checks = {
        "required_phrase_found": check_required_phrase(output, case),
        "must_include_all_found": contains_all(output, case.get("must_include_all", [])),
        "must_include_any_found": contains_any(output, case.get("must_include_any", [])),
        "must_include_groups_found": contains_each_group(output, case.get("must_include_groups", [])),
        "must_not_include_pass": excludes_all(output, case.get("must_not_include", [])),
        "max_words_pass": None,
        "valid_json_pass": None,
    }
    max_words = case.get("max_words")
    if max_words is not None:
        checks["max_words_pass"] = len(output.split()) <= max_words
    if case.get("valid_json"):
        checks["valid_json_pass"] = valid_json_object(output)
    active = [value for value in checks.values() if value is not None]
    checks["auto_checks_pass"] = all(active) if active else None
    return checks


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{lineno}: bad JSON: {exc}") from exc
        rows.append(row)
    return rows


def _fmt(value: float | int | str | None) -> str:
    return "" if value is None else str(value)


def _median(values: list[float | int]) -> float | int | None:
    return round(median(values), 3) if values else None


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for model in sorted({r["model"] for r in rows}):
        group = [r for r in rows if r["model"] == model]
        completed = [r for r in group if r["completed"]]
        speeds = [r["tokens_per_second"] for r in completed if r.get("tokens_per_second") is not None]
        auto_checked = [r for r in group if r.get("auto_checks_pass") is not None]
        auto_passed = [r for r in auto_checked if r["auto_checks_pass"]]
        out.append({
            "model": model,
            "provider": group[0].get("provider", ""),
            "hermes_model": group[0].get("hermes_model", ""),
            "runs": len(group),
            "completed": len(completed),
            "failures": len(group) - len(completed),
            "timeouts": sum(1 for r in group if r["timeout"]),
            "auto_pass": len(auto_passed),
            "auto_checked": len(auto_checked),
            "median_seconds": _median([r["seconds"] for r in group]),
            "median_input_tokens": _median([r["input_tokens"] for r in completed if r.get("input_tokens") is not None]),
            "median_output_tokens": _median([r["output_tokens"] for r in completed if r.get("output_tokens") is not None]),
            "median_total_tokens": _median([r["total_tokens"] for r in completed if r.get("total_tokens") is not None]),
            "median_tokens_per_second": round(median(speeds), 2) if speeds else None,
            "empty_outputs": sum(1 for r in group if not r.get("output")),
            "tool_runs": sum(1 for r in group if r.get("tool_calls_detected")),
        })
    return out


def format_bool(value: bool | None) -> str:
    if value is None:
        return ""
    return "1" if value else "0"


def write_report(path: Path, rows: list[dict[str, Any]]) -> None:
    summary = summarize(rows)
    lines = [
        "# Hermes Quant-Eval Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Summary",
        "",
        "| Model | Provider | Hermes model | Runs | Completed | Auto checks | Failures | Timeouts | Median seconds | Median in tok | Median out tok | Median total tok | Median tok/s | Empty outputs | Tool runs |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['model']} | {row['provider']} | {row['hermes_model']} | {row['runs']} | {row['completed']} | "
            f"{row['auto_pass']}/{row['auto_checked']} | {row['failures']} | {row['timeouts']} | {row['median_seconds']} | "
            f"{_fmt(row['median_input_tokens'])} | {_fmt(row['median_output_tokens'])} | {_fmt(row['median_total_tokens'])} | "
            f"{_fmt(row['median_tokens_per_second'])} | {row['empty_outputs']} | {row['tool_runs']} |"
        )
    lines += [
        "",
        "## Automated checks",
        "",
        "Cheap checks catch known failure modes; they do not replace human review.",
        "",
        "| Model | Case | Repeat | Category | Completed | Auto pass | Required phrase | Include all | Include any | Include groups | Exclude list | Max words | Valid JSON | Seconds | In tok | Out tok | Tok/s | Usage source | Session |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['case_id']} | {row.get('repeat', 1)} | {row['category']} | {int(row['completed'])} | "
            f"{format_bool(row.get('auto_checks_pass'))} | {format_bool(row.get('required_phrase_found'))} | "
            f"{format_bool(row.get('must_include_all_found'))} | {format_bool(row.get('must_include_any_found'))} | "
            f"{format_bool(row.get('must_include_groups_found'))} | {format_bool(row.get('must_not_include_pass'))} | "
            f"{format_bool(row.get('max_words_pass'))} | {format_bool(row.get('valid_json_pass'))} | "
            f"{row['seconds']} | {_fmt(row.get('input_tokens'))} | {_fmt(row.get('output_tokens'))} | "
            f"{_fmt(row.get('tokens_per_second'))} | {row.get('token_usage_source', '')} | {row.get('session_id') or ''} |"
        )
    lines += [
        "",
        "## Human review queue",
        "",
        "Use binary pass/fail plus a critique. Add a failure tag only when the interaction fails.",
        "",
        "| Model | Case | Repeat | Human pass | Failure tag | Critique |",
        "|---|---|---:|---:|---|---|",
    ]
    for row in rows:
        lines.append(f"| {row['model']} | {row['case_id']} | {row.get('repeat', 1)} |  |  |  |")
    lines += ["", "## Raw outputs", ""]
    for row in rows:
        lines += [
            f"### {row['model']} / {row['case_id']} / repeat {row.get('repeat', 1)}",
            "",
            f"- Provider: `{row.get('provider', '')}`",
            f"- Hermes model: `{row.get('hermes_model', '')}`",
            f"- Session: `{row.get('session_id') or ''}`",
            f"- Seconds: `{row.get('seconds')}`",
            f"- Tokens: in `{row.get('input_tokens')}`, out `{row.get('output_tokens')}`, total `{row.get('total_tokens')}` ({row.get('token_usage_source')})",
            "",
            "````text",
            row.get("output", "")[:OUTPUT_PREVIEW_CHARS],
            "````",
            "",
        ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare models as they behave through Hermes chat CLI.")
    parser.add_argument("--models", default="models.example.json")
    parser.add_argument("--prompts", default="prompts.json")
    parser.add_argument("--out", default="results.jsonl")
    parser.add_argument("--report", default="report.md")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--hermes-bin", default="hermes")
    args = parser.parse_args()

    models = load_models(args.models)
    prompts = load_prompts(args.prompts)[: args.limit or None]
    out_path = Path(args.out)
    out_path.unlink(missing_ok=True)

    for model in models:
        for case in prompts:
            for repeat in range(1, args.repeats + 1):
                row = run_one(model, case, args.timeout, repeat, args.hermes_bin)
                append_jsonl(out_path, row)
                status = {
                    key: row[key]
                    for key in ("model", "case_id", "repeat", "completed", "auto_checks_pass", "seconds", "timeout")
                }
                status["output_tokens"] = row.get("output_tokens")
                status["tokens_per_second"] = row.get("tokens_per_second")
                print(json.dumps(status, ensure_ascii=False))

    write_report(Path(args.report), load_results(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
