#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Υ5Τ exploratory measure (E1/E2), after run_all.sh. Each step goes through `heavy`; finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=2026-12-02; OUT=runs/$D/y5t/explore; PY=.venv/bin/python
for a in "A0 0" "A0 1" "A0 2" "A1 0" "A1 1" "A1 2" "A1 3" "A1 4" "A2 0" "A2 1" "A2 2" "A2 3" "A2 4" "A4 0" "A4 1" "A4 2"; do
  set -- $a; [ -f "$OUT/explore_$1_seed$2.json" ] && continue
  echo "== explore $1 seed $2"; heavy $PY explore_y5t.py run --date $D --arm $1 --seed $2
done
$PY explore_y5t.py summary --date $D
