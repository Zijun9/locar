#!/usr/bin/env bash
# Paper figures 1-3 (overview, where/how, controls) -> docs/figures/fig_*.pdf
set -euo pipefail
cd "$(dirname "$0")"
for f in fig_overview.py fig_where_how.py fig_controls.py; do python3 "$f"; done
