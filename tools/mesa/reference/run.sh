#!/usr/bin/env bash
# Run one reference computation.  Usage: tools/mesa/reference/run.sh 1M_MS [Z]
# The run directory is ~/mesa-stack/runs/<name>/ (on a native Linux file system; /mnt/c under WSL is slow).
# If Z is given, Z (initial_z, Zbase) and Y = 0.25 + 1.5 Z in inlist_common are replaced, and the run goes to <name>_z<Z×10⁴>.
# history.data and the profiles are written to LOGS/ there.
set -euo pipefail
NAME="$1"
ZNEW="${2:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
set +u; source "$HERE/../env.sh"; set -u
RUN="$MESA_STACK/runs/$NAME"
if [ -n "$ZNEW" ]; then RUN="$RUN"_$(awk "BEGIN{printf \"z%04d\", $ZNEW * 1e4 + 0.5}"); fi
mkdir -p "$RUN"
# copy MESA's bundled work directory as a template (src/, make/ and scripts)
cp -r "$MESA_DIR/star/work/." "$RUN/"
cp "$HERE/inlist_common" "$RUN/inlist_common"
if [ -n "$ZNEW" ]; then
  YNEW=$(awk "BEGIN{printf \"%.6f\", 0.25 + 1.5 * $ZNEW}")
  sed -i -e "s/^\( *initial_z = \).*/\1$ZNEW/" -e "s/^\( *Zbase = \).*/\1$ZNEW/" -e "s/^\( *initial_y = \).*/\1$YNEW/" "$RUN/inlist_common"
fi
cp "$HERE/profile_columns.list" "$RUN/profile_columns.list"
cp "$HERE/history_flash.list" "$RUN/history_flash.list"   # used by the helium flash runs (inlist_*_flash)
cp "$HERE/inlist_$NAME" "$RUN/inlist_case"
# inlist: read the common settings, then the case settings
cat > "$RUN/inlist" <<'INL'
&star_job
   read_extra_star_job_inlist(1) = .true.
   extra_star_job_inlist_name(1) = 'inlist_common'
   read_extra_star_job_inlist(2) = .true.
   extra_star_job_inlist_name(2) = 'inlist_case'
/
&eos
   read_extra_eos_inlist(1) = .true.
   extra_eos_inlist_name(1) = 'inlist_common'
/
&kap
   read_extra_kap_inlist(1) = .true.
   extra_kap_inlist_name(1) = 'inlist_common'
/
&controls
   read_extra_controls_inlist(1) = .true.
   extra_controls_inlist_name(1) = 'inlist_common'
   read_extra_controls_inlist(2) = .true.
   extra_controls_inlist_name(2) = 'inlist_case'
/
&pgstar
/
INL
cd "$RUN"
./mk > mk.log 2>&1
[ -z "${RUNSH_NO_RUN:-}" ] || exit 0   # preparation only (flash_full.sh runs MESA itself)
start=$(date +%s)
./rn > run.log 2>&1 || { tail -30 run.log; exit 1; }
echo "done: $NAME ($(( $(date +%s) - start )) s)  results: $RUN/LOGS/"
tail -3 run.log
