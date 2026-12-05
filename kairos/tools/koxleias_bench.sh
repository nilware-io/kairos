#!/bin/bash
# SPDX-License-Identifier: MIT
# Builds and runs the Υ7Α streaming-cochlea benchmark (koxleias_bench.cc).
# Run the whole script under `heavy`: heavy bash kairos/tools/koxleias_bench.sh [SECONDS]
set -euo pipefail
cd "$(dirname "$0")"
S=${1:-20}
B=../koxleias/build
mkdir -p "$B"
F="-O3 -march=native -std=c++17 -pthread -I../koxleias"
g++ $F -o "$B/koxleias_bench" koxleias_bench.cc ../koxleias/kairos_koxleias.cc
g++ $F -DKC_REAL=double -o "$B/koxleias_bench_f64" koxleias_bench.cc ../koxleias/kairos_koxleias.cc
echo "# single thread: Σ0 (μ) blocks 128 / 480, and 1 s; synapse on/off; womb on/off; float64"
for blk in 128 480 48000; do "$B/koxleias_bench" 1 "$S" $blk 1 2000; done
"$B/koxleias_bench" 1 "$S" 48000 1 0
"$B/koxleias_bench" 1 "$S" 48000 0 0
"$B/koxleias_bench" 1 "$S" 48000 1 0 1
"$B/koxleias_bench_f64" 1 "$S" 48000 1 2000
echo "# threads (1 s blocks, synapse, womb 2 kHz)"
for t in 1 8 18 36 64; do "$B/koxleias_bench" $t "$S" 48000 1 2000; done
echo "# threads without synapse (overhead)"
for t in 36 64; do "$B/koxleias_bench" $t "$S" 48000 0 2000; done
