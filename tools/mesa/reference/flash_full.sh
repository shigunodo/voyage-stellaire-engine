#!/usr/bin/env bash
# Helium flash reference run computed straight through from the pre-main sequence (1M_flash is a restart from the middle of 1M_late; flash.sh).
#   Usage: tools/mesa/reference/flash_full.sh 17M_flash            (uses inlist_17M_flash; ~/mesa-stack/runs/17M_flash/)
#          tools/mesa/reference/flash_full.sh 15M_flash_pop2 0.0001 (replaces Z; ~/mesa-stack/runs/15M_flash_pop2_z0001/)
# 1. With run.sh, compute until He starts burning at the center (stop_at_phase_ZACHeB: central triple-α heating > 100 erg/g/s).
#    For stars igniting off center (1 M☉ etc.) this is where the flame reaches the center; for stars igniting near the center, the start of the main flash.
# 2. From the last photo, continue to that age + MORE years (default 2 Myr) (in both cases including the formation of a central convective core).
# With 8 GB under WSL, MESA runs one at a time. On the RGB of 1.7 M☉ a single run can grow to 4–5 GB:
# when the memory (RSS) exceeds LIM_KB (default 6.3 GB), the run is stopped and restarted from the latest photo (overlapping history rows should keep the later ones).
set -euo pipefail
NAME="$1"; ZNEW="${2:-}"; MORE="${MORE:-2e6}"; LIM_KB="${LIM_KB:-6300000}"
HERE="$(cd "$(dirname "$0")" && pwd)"
set +u; source "$HERE/../env.sh"; set -u
RUN="$MESA_STACK/runs/$NAME"
if [ -n "$ZNEW" ]; then RUN="$RUN"_$(awk "BEGIN{printf \"z%04d\", $ZNEW * 1e4 + 0.5}"); fi
rm -rf "$RUN"   # start over so that the history of a previous run is not appended to

# Run one stage of MESA. If memory exceeds LIM_KB, stop and restart from the latest photo, until a termination code appears
run_stage() {   # run_stage <log name> <first command: ./rn or ./re photo>
  local log="$1"; shift
  local i=0 cmd=("$@")
  while true; do
    i=$((i + 1))
    "${cmd[@]}" > "$log.$i" 2>&1 &
    local job=$!
    while kill -0 "$job" 2>/dev/null; do
      sleep 10
      local pid rss
      pid=$(pgrep -P "$job" -x star || true)
      [ -n "$pid" ] || continue
      rss=$(ps -o rss= -p "$pid" 2>/dev/null | tr -d ' ' || echo 0)
      if [ "${rss:-0}" -gt "$LIM_KB" ]; then echo "memory ${rss} kB: stopping and restarting from the latest photo"; kill "$pid"; fi
    done
    wait "$job" || true
    cat "$log.$i" >> "$log"
    if grep -q "termination code" "$log.$i"; then return 0; fi
    [ "$i" -lt 20 ] || { echo "more than 20 restarts: $RUN/$log"; return 1; }
    cmd=(./re)   # ./re without arguments restarts from the newest photo
  done
}

# stage 1: same preparation as run.sh (only running MESA is done here)
RUNSH_NO_RUN=1 "$HERE/run.sh" "$NAME" $ZNEW
cd "$RUN"
run_stage run.log ./rn
grep -q "termination code: phase_ZACHeB" run.log || { echo "stage 1 did not end at phase_ZACHeB: $RUN/run.log"; tail -5 run.log; exit 1; }
AGE=$(awk 'NR>6{a=$3} END{printf "%.10e", a}' LOGS/history.data)
STOP=$(awk -v a="$AGE" -v s="$MORE" 'BEGIN{printf "%.10e", a + s}')
sed -i -e "s/^ *stop_at_phase_ZACHeB = .true./   stop_at_phase_ZACHeB = .false.\n   max_age = ${STOP/e/d}/" inlist_case
PHOTO=$(ls -t photos | head -1)
echo "continuing: from $PHOTO until age $STOP yr"
run_stage run2.log ./re "$PHOTO"
echo "done: $RUN"; tail -3 run2.log
