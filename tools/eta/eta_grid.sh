#!/usr/bin/env bash
# Compute whole lives (stellar life) for every mass at solar-like and population II composition, for evaluating accuracy and computational work.
#   The same settings as the app (overshoot at 1.2 Msun and above). Natively each run takes 10 s to about 20 min.
#   The asm and res columns of the history (numbers of assemblies and of residual-only evaluations) measure the computational work.
#   The history also has columns for accuracy evaluation (convective core mass, Lnuc/L, surface composition, time per step, ...),
#   and the per-zone quantities of milestone models are kept in <out>/<z>/prof/<M>/ (stellar life --profiles).
#   The run conditions are written to <out>/RUN.txt. Compare the results with tools/compare/eval_eta.py.
#
# Lives with the experimental strong winds (--superwind of the CLI, selectable at 15 Msun and above) are also computed for SW_MASSES
# and put in <out>/<z>sw/.
#
# Usage: tools/eta/eta_grid.sh [output dir (default data/eta)]   (run cargo build --release first)
# Number of parallel jobs: environment variable JOBS (default 12).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${1:-data/eta}"
SOLAR_TABLES=data/tables
MASSES=(0.7 0.75 0.8 0.85 0.9 1 1.1 1.2 1.35 1.5 1.8 2.2 3 4 5 7 10 15 20 30 40)
SW_MASSES=(15 18 20 22 25 30 35 40)
mkdir -p "$OUT/z0140" "$OUT/z0001" "$OUT/z0140sw" "$OUT/z0001sw"
run_one() {
  m=$1; z=$2; tag=$3; tables=$4
  opt=""
  if awk "BEGIN{exit !($m>=1.2)}"; then opt="--ov"; fi
  case "$tag" in *sw) opt="$opt --superwind";; esac
  STELLAR_TABLES=$tables timeout 10800 ./target/release/stellar life "$m" "$z" $opt --profiles "$OUT/$tag/prof/$m" \
    > "$OUT/$tag/$m.tsv" 2> "$OUT/$tag/$m.err" \
    || echo "end: Timeout" >> "$OUT/$tag/$m.err"
}
export -f run_one
export OUT
{
  echo "start: $(date -Iseconds)"
  echo "stellar: $(ls -l --time-style=+%FT%T target/release/stellar | awk '{print $6}') (build time), engine v$(grep -m1 '^version' Cargo.toml | cut -d'"' -f2)"
  echo "settings: same as the app (--ov at 1.2 Msun and above; default Reimers eta). Solar-like tables $SOLAR_TABLES, population II tables data/tables_z0001"
  echo "parallel jobs: ${JOBS:-12} (the ms column is native time under this load). CPU: $(nproc) cores"
  echo "masses: ${MASSES[*]}"
  echo "masses with strong winds (--superwind): ${SW_MASSES[*]}"
} > "$OUT/RUN.txt"
# start the slow low-mass stars first
{
  for m in "${MASSES[@]}"; do
    echo "$m 0.0001 z0001 data/tables_z0001"
    echo "$m 0.014 z0140 $SOLAR_TABLES"
  done | sort -g
  for m in "${SW_MASSES[@]}"; do
    echo "$m 0.0001 z0001sw data/tables_z0001"
    echo "$m 0.014 z0140sw $SOLAR_TABLES"
  done
} | xargs -P "${JOBS:-12}" -L1 bash -c 'run_one "$@"' _
echo "end: $(date -Iseconds)" >> "$OUT/RUN.txt"
