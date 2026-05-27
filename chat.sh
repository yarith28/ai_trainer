#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
MODEL_DIR="${MODEL_DIR:-$ROOT_DIR/models/Qwen3-4B-Instruct-2507-4bit-mlx-4bit}"
MAX_TOKENS="${MAX_TOKENS:-256}"
TEMP="${TEMP:-0}"
SYSTEM_PROMPT="${SYSTEM_PROMPT:-}"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: ./chat.sh"
  echo
  echo "Optional environment variables:"
  echo "  MAX_TOKENS=256"
  echo "  TEMP=0"
  echo "  SYSTEM_PROMPT='You are a helpful assistant.'"
  echo "  MODEL_DIR=/path/to/mlx-model"
  echo
  echo "Inside chat:"
  echo "  q  exit"
  echo "  r  reset chat"
  echo "  h  show chat help"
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

ARGS=(
  -m mlx_lm chat
  --model "$MODEL_DIR"
  --max-tokens "$MAX_TOKENS"
  --temp "$TEMP"
)

if [[ -n "$SYSTEM_PROMPT" ]]; then
  ARGS+=(--system-prompt "$SYSTEM_PROMPT")
fi

"$PYTHON_BIN" "${ARGS[@]}"
