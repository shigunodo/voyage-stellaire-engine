#!/usr/bin/env bash
# Count which parts of MESA's EOS and opacities are used over the range of the tables (to check which references to cite).
# Usage: tools/mesa/export/check_fracs.sh [Z (default 0.014)]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
set +u; source "$HERE/../env.sh"; set -u
BUILD="$MESA_STACK/build/export"
mkdir -p "$BUILD"
cd "$BUILD"
gfortran -O2 -fopenmp -ffree-line-length-none -x f95-cpp-input -I"$MESA_DIR/include" \
  "$HERE/src/check_fracs.f90" -o check_fracs \
  -L"$MESA_DIR/lib" -lkap -leos -lchem -linterp_2d -linterp_1d -lnum -lauto_diff -lmtx -lconst -lmath -lforum -lutils \
  $(mesasdk_crmath_link) $(mesasdk_lapack95_link) $(mesasdk_lapack_link) $(mesasdk_blas_link) $(mesasdk_hdf5_link) -lz
./check_fracs "${1:-0.014}"
