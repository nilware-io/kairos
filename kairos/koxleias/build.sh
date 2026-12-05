#!/bin/bash
# SPDX-License-Identifier: MIT
# Builds the Υ7Α streaming cochlea shared libraries:
#   libkairos_koxleias.so      float32 model (production, benchmark)
#   libkairos_koxleias_f64.so  float64 model (equivalence tests)
# Usage: ./build.sh [OUTDIR]   (default kairos/koxleias/build; needs g++ >= 11)
# upsilon7alpha_koxleias.build() calls this with a directory keyed on a hash of
# the sources and the CPU flags (-march=native), under a file lock, and
# renames the result into place, so stale or half-written libraries are never
# loaded.
set -euo pipefail
cd "$(dirname "$0")"
OUT=${1:-build}
mkdir -p "$OUT"
CXX=${CXX:-g++}
FLAGS="-O3 -march=native -std=c++17 -fPIC -shared -Wall -Wextra"
$CXX $FLAGS -o "$OUT/libkairos_koxleias.so" kairos_koxleias.cc
$CXX $FLAGS -DKC_REAL=double -o "$OUT/libkairos_koxleias_f64.so" kairos_koxleias.cc
echo "built: $(ls "$OUT"/*.so | tr '\n' ' ')"
