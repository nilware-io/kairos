#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Υ5Τ: all 16 training runs, then eval and compare. Each step goes through `heavy`; finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=2026-12-02; PC=af24859; OUT=runs/$D/y5t; PY=.venv/bin/python
train() { [ -f "$OUT/record_$1_seed$2.json" ] && return 0; echo "== train $1 seed $2"; heavy $PY stage_y5t.py train --date $D --arm $1 --seed $2 --prereg-commit $PC; }
evalr() { [ -f "$OUT/eval/eval_$1_seed$2.json" ] && return 0; echo "== eval $1 seed $2"; heavy $PY stage_y5t.py eval --date $D --arm $1 --seed $2; }
for s in 0 1 2 3 4; do train A1 $s; train A2 $s; done
for s in 0 1 2; do train A0 $s; train A4 $s; done
for s in 0 1 2; do evalr A0 $s; done
for s in 0 1 2 3 4; do evalr A1 $s; evalr A2 $s; done
for s in 0 1 2; do evalr A4 $s; done
heavy $PY stage_y5t.py compare --date $D
echo "== done"
