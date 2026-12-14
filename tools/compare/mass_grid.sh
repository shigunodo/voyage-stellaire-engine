#!/usr/bin/env bash
# Check that the whole mass range (0.7-40 Msun) can be computed from the pre-main sequence to the end of the main sequence without failure.
# Overshoot is used at 1.2 Msun and above (the default of the app). Runs in parallel.
# Usage: tools/compare/mass_grid.sh [output dir]   (run cargo build --release first)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${1:-$(mktemp -d)}"
mkdir -p "$OUT"
BIN=./target/release/stellar
export STELLAR_TABLES="${STELLAR_TABLES:-data/tables}"
MASSES=(0.7 0.85 1.0 1.2 1.5 2 3 5 8 12 15 20 30 40)
for m in "${MASSES[@]}"; do
  ov=""
  if awk "BEGIN{exit !($m>=1.2)}"; then ov="--ov"; fi
  ( timeout 1200 "$BIN" evolve "$m" $ov > "$OUT/$m.tsv" 2> "$OUT/$m.err" || true ) &
done
wait
printf '%-6s %-8s %-8s %-12s %s\n' "Msun" "models" "retry" "MS lifetime" "status"
fail=0
for m in "${MASSES[@]}"; do
  models=$(awk -F'\t' 'END{print $1}' "$OUT/$m.tsv")
  retry=$(awk -F'\t' 'NR>1{r+=$13} END{print r+0}' "$OUT/$m.tsv")
  life=$(grep -o 'MS lifetime (ZAMS→Xc<1e-4) [0-9.]* Gyr' "$OUT/$m.err" | grep -o '[0-9.]* Gyr' || echo "-")
  xc=$(awk -F'\t' 'END{print $9}' "$OUT/$m.tsv")
  xc=${xc:-1}
  if awk "BEGIN{exit !($xc<1e-4)}"; then st="done"; else st="incomplete ($(grep -o 'stopped.*' "$OUT/$m.err" || echo 'timeout'))"; fail=1; fi
  printf '%-6s %-8s %-8s %-12s %s\n' "$m" "$models" "$retry" "$life" "$st"
done
echo "output: $OUT"
exit $fail
