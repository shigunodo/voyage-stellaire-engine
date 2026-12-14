#!/usr/bin/env bash
# Check that the whole mass range (0.8-40 Msun) can be computed from the pre-main sequence to the end
# (thermal pulses, envelope loss, carbon depletion) without failure.
# Overshoot is used at 1.2 Msun and above (the default of the app). Number of parallel jobs: environment variable JOBS (default 8).
# Usage: tools/compare/life_grid.sh [output dir]   (run cargo build --release first)
# Population II: environment variable Z=0.0001 (tables in data/tables_z0001; the Reimers eta defaults to 0.3 in stellar-core)
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT="${1:-$(mktemp -d)}"
mkdir -p "$OUT"
export Z="${Z:-0.014}"
TAG=$(awk "BEGIN{printf \"z%04d\", $Z * 1e4 + 0.5}")
if [ "$TAG" = "z0140" ]; then export STELLAR_TABLES="${STELLAR_TABLES:-data/tables}"; else export STELLAR_TABLES="${STELLAR_TABLES:-data/tables_$TAG}"; fi
MASSES=(${MASSES:-0.8 0.9 1.0 1.2 1.5 1.8 2 2.5 3 4 5 6 8 10 12 15 20 25 30 40})
run_one() {
  m=$1; out=$2
  ov=""
  if awk "BEGIN{exit !($m>=1.2)}"; then ov="--ov"; fi
  timeout 5400 ./target/release/stellar life "$m" "$Z" $ov > "$out/$m.tsv" 2> "$out/$m.err" || echo "end: Timeout" >> "$out/$m.err"
}
export -f run_one
printf '%s\n' "${MASSES[@]}" | xargs -P "${JOBS:-8}" -I{} bash -c 'run_one {} '"$OUT"
printf '%-6s %-8s %-9s %-9s %-8s %-8s %s\n' "Msun" "models" "age[yr]" "mass" "M_CO" "time[s]" "end"
ok=0; total=0
for m in "${MASSES[@]}"; do
  total=$((total + 1))
  last=$(tail -1 "$OUT/$m.tsv")
  end=$(grep -o 'end: [^ ]*' "$OUT/$m.err" | tail -1 | sed 's/end: //' || true)
  sec=$(grep -o 'time [0-9.]* s' "$OUT/$m.err" | tail -1 | grep -o '[0-9.]*' || echo -)
  case "$end" in ThermalPulse|EnvelopeLost|CarbonDepleted|CarbonStalled|TableEdge) ok=$((ok + 1));; esac
  printf '%-6s %-8s %-9s %-9s %-8s %-8s %s\n' "$m" "$(echo "$last" | cut -f1)" "$(echo "$last" | cut -f2 | awk '{printf "%.3e", $1}')" \
    "$(echo "$last" | cut -f13)" "$(echo "$last" | cut -f19)" "$sec" "$(grep -o '\(end\|stopped\): .*' "$OUT/$m.err" | tail -1 | cut -c1-90)"
done
echo "computed to the end: $ok / $total"
echo "output: $OUT"
