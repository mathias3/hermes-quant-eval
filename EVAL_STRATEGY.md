# Eval Strategy

Hermes Quant-Eval treats model selection as an empirical measurement problem for real Hermes usage.

## Loop

1. Start from actual Hermes use cases: orchestration, concise answers, JSON/tool-intent formatting, abstention, coding, Polish nuance.
2. Run each prompt through `hermes chat`, not a direct model server call.
3. Write every trace to JSONL immediately.
4. Track operational fit: success, timeout, latency, empty output, token usage, output speed, and session id.
5. Apply cheap deterministic checks for known failure modes.
6. Read raw outputs manually and label each result as pass/fail with critique and failure tag.
7. Convert recurring human-observed failures into new deterministic checks.

## Why through Hermes

Direct model APIs can misrepresent real agent performance. Hermes adds system prompts, configuration, provider quirks, reasoning handling, session formatting, and CLI/runtime overhead. This harness measures that full path.

## Token policy

Exact token usage is used when Hermes exposes it in CLI output or logs. Otherwise the harness records explicit approximations using `ceil(characters / 4)`, keeping the source visible in every JSONL row and report table.

## What automated checks cover

- required phrase checks,
- required concept checks,
- forbidden phrase checks,
- max-word checks,
- valid JSON object checks,
- completion/empty-output checks,
- latency and token speed capture.

## What remains human-reviewed

Usefulness, correctness, Polish tone, hallucination risk, and whether the response is good enough for Hermes agent use remain human-reviewed. The goal is not to hide quality behind a judge model; it is to preserve traces and build a practical failure taxonomy.
