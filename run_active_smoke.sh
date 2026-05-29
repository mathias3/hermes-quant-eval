#!/usr/bin/env bash
set -euo pipefail

python3 hermes_quant_eval.py \
  --models models.local.active.json \
  --prompts prompts.json \
  --out smoke.active.jsonl \
  --report smoke.active.md \
  --limit 2 \
  --repeats 1 \
  --timeout 120
