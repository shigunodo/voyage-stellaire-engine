#!/usr/bin/env bash
# Helium flash reference run: restart a run such as 1M_late from a photo just before the flash with the settings of inlist_flash,
# and advance 3 Myr from just before the flash (until the smaller flashes end and the star settles on the ZAHB).
#   Usage: tools/mesa/reference/flash.sh 1M_late x150 1M_flash
# The original run directory is left unchanged; the run is copied to ~/mesa-stack/runs/<output name>/.
set -euo pipefail
SRC="$1"; PHOTO="$2"; DST="$3"; SPAN="${4:-3e6}"
HERE="$(cd "$(dirname "$0")" && pwd)"
set +u; source "$HERE/../env.sh"; set -u
FROM="$MESA_STACK/runs/$SRC"
RUN="$MESA_STACK/runs/$DST"
rm -rf "$RUN"; mkdir -p "$RUN"
# copy only the executables, inlists and photos (LOGS keeps the part up to the photo's model)
( cd "$FROM" && cp -r star rn re mk make src inlist inlist_common inlist_case profile_columns.list photos "$RUN/" )
mkdir -p "$RUN/LOGS"
cp "$HERE/inlist_flash" "$HERE/history_flash.list" "$RUN/"
# read the age of the photo's model (x150 → last 3 digits) from the original history, and stop at that age + SPAN
M3="${PHOTO#x}"
AGE=$(awk -v m3="$M3" 'NR>6 && ($1 % 1000) == m3+0 {a=$3} END {printf "%.10e", a}' "$FROM/LOGS/history.data")
STOP=$(awk -v a="$AGE" -v s="$SPAN" 'BEGIN{printf "%.10e", a + s}')
sed -i "s|^ *! max_age is set by flash.sh.*|   max_age = ${STOP/e/d}|" "$RUN/inlist_flash"
# add inlist_flash to the inlist as the third file to read
sed -i -e "/extra_star_job_inlist_name(2)/a\\   read_extra_star_job_inlist(3) = .true.\n   extra_star_job_inlist_name(3) = 'inlist_flash'" \
       -e "/extra_controls_inlist_name(2)/a\\   read_extra_controls_inlist(3) = .true.\n   extra_controls_inlist_name(3) = 'inlist_flash'" "$RUN/inlist"
cd "$RUN"
echo "restart: $PHOTO of $SRC (age $AGE yr) -> until age $STOP yr"
start=$(date +%s)
./re "$PHOTO" > run.log 2>&1 || { tail -30 run.log; exit 1; }
echo "done: $DST ($(( $(date +%s) - start )) s)  results: $RUN/LOGS/"
tail -3 run.log
