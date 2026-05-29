# Hermes Quant-Eval

A small evaluation harness for measuring how local or remote models behave when used through the real Hermes CLI.

This is intentionally similar to `bielik-quant-eval`, but it evaluates the full Hermes path instead of calling `llama.cpp` or an OpenAI-compatible server directly. That means results include Hermes system prompt behavior, configured provider/model routing, session output format, and CLI overhead.

## Run

Smoke test one model and two prompts:

```bash
python3 hermes_quant_eval.py \
  --models models.example.json \
  --prompts prompts.json \
  --out smoke.jsonl \
  --report smoke.md \
  --limit 2 \
  --repeats 1
```

Full run:

```bash
python3 hermes_quant_eval.py \
  --models models.example.json \
  --prompts prompts.json \
  --out results.jsonl \
  --report report.md \
  --repeats 3
```

## Model config

Each model entry maps to `hermes chat` arguments:

```json
{
  "name": "local-qwen35-mtp",
  "provider": "local",
  "model": "Qwen3.5-4B-Q4_K_M.gguf"
}
```

The command produced is equivalent to:

```bash
hermes chat -q "PROMPT" --provider local -m Qwen3.5-4B-Q4_K_M.gguf -Q
```

For a quick test against whatever the `local` Hermes provider currently points to, use:

```bash
python3 hermes_quant_eval.py \
  --models models.local.active.json \
  --prompts prompts.json \
  --out smoke.jsonl \
  --report smoke.md \
  --limit 2
```

`models.example.json` contains three local Qwen model names for comparison, but Hermes will still route them through the currently running local backend. To compare MTP vs non-MTP GGUF files fairly, restart/switch `llama-server` between runs or add an orchestration wrapper.

Optional fields:

- `toolsets`: passed as `-t`
- `skills`: passed as `-s`
- `verbose`: adds `-v`
- `extra_args`: appended to the Hermes CLI command

## Metrics

The harness writes every result immediately to JSONL and then creates a markdown report. It tracks:

- completion, timeout, return code,
- latency,
- input/output/total token estimates or parsed usage if available,
- output tokens per second,
- session id,
- empty outputs,
- basic tool-call/reasoning heuristics,
- deterministic quality checks,
- raw output excerpts for manual review.

If Hermes CLI does not expose exact token usage, token counts are estimated as `ceil(characters / 4)` and marked with `token_usage_source: estimated_chars_div_4`.

## Review pattern

The report includes a human review queue. Use binary pass/fail plus a short critique and failure tag. Automated checks are cheap regression guards, not a replacement for reading traces.
