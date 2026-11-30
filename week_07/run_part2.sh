#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${PART1_ADAPTER:?Set PART1_ADAPTER to your Part 1 adapter_final absolute path}"
python -u part2_all.py --part1 "$PART1_ADAPTER" "$@"
