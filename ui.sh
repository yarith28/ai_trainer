#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  echo "Usage: ./ui.sh [--dev]"
  echo
  echo "Starts the Electron UI for the local MLX model."
  echo
  echo "Options:"
  echo "  --dev    Start with hot reload for Electron files."
  exit 0
fi

if [[ ! -d "$ROOT_DIR/node_modules/electron" ]]; then
  echo "Missing Electron dependency. Run: npm install" >&2
  exit 1
fi

cd "$ROOT_DIR"
if [[ "${1:-}" == "--dev" ]]; then
  exec npm run dev
fi

exec npm run ui
