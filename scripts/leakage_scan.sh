#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

if rg --hidden --glob '!.git/**' --glob '!.venv/**' \
  --glob '!scripts/leakage_scan.sh' \
  --ignore-case \
  '(api[_-]?key|secret[_-]?key|access[_-]?token|private[_-]?key|BEGIN [A-Z ]*PRIVATE KEY|customer[_-]?id|prod(uction)?[_-]?(host|url|endpoint))' .; then
  echo "Potential secret or production identifier found. Review before release." >&2
  exit 1
fi

echo "No obvious secret or production identifier patterns found."
