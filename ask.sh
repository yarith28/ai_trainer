#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
MODEL_DIR="${MODEL_DIR:-$ROOT_DIR/models/Qwen3-4B-Instruct-2507-4bit-mlx-4bit}"
MAX_TOKENS="${MAX_TOKENS:-128}"
TEMP="${TEMP:-0}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: ./ask.sh \"your prompt\""
  echo
  echo "Optional environment variables:"
  echo "  MAX_TOKENS=128"
  echo "  TEMP=0"
  echo "  MODEL_DIR=/path/to/mlx-model"
  exit 0
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing Python venv at: $PYTHON_BIN" >&2
  exit 1
fi

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "Missing model directory at: $MODEL_DIR" >&2
  exit 1
fi

PROMPT="${*:-Say hello in one short sentence.}"

"$PYTHON_BIN" -m mlx_lm generate \
  --model "$MODEL_DIR" \
  --prompt "$PROMPT" \
  --max-tokens "$MAX_TOKENS" \
  --temp "$TEMP"
