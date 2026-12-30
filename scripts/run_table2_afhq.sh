#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python main.py --dataset afhq_cat --method all --problem all "$@"
