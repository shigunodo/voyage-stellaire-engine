#!/usr/bin/env bash
# Export the tables for stellar-core from MESA.  Usage: tools/mesa/export/build_and_run.sh [output dir] [Z (default 0.014)]
# The default output is data/tables/ of the repository (a generated product that can be regenerated at any time)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
OUT="${1:-$ROOT/data/tables}"
set +u; source "$HERE/../env.sh"; set -u
BUILD="$MESA_STACK/build/export"
mkdir -p "$BUILD" "$OUT"
cd "$BUILD"
gfortran -O2 -fopenmp -ffree-line-length-none -x f95-cpp-input -I"$MESA_DIR/include" \
  "$HERE/src/export_tables.f90" -o export_tables \
  -L"$MESA_DIR/lib" -lkap -leos -lneu -lrates -lchem -linterp_2d -linterp_1d -lnum -lauto_diff -lmtx -lconst -lmath -lforum -lutils \
  $(mesasdk_crmath_link) $(mesasdk_lapack95_link) $(mesasdk_lapack_link) $(mesasdk_blas_link) $(mesasdk_hdf5_link) -lz
time ./export_tables "$OUT" "${2:-0.014}"
ls -la "$OUT"
