#!/bin/bash
# usage: build_page.sh [TABLE.json [CARUNCLE.json]]  -> face-creator.html (the recipe, in order)
# With no arguments the surround is re-solved on the page's own baseline first (dump, solve, caruncle fit; the solve's
# stages are cached, so an unchanged baseline costs the dump alone) and the tables in face-structure/ are replaced.
# The page refuses a table whose baseline checksum is not its own (console: STALE TABLE), so run this after any change
# to the baseline eye, lids or grid.
# EYE_DEPTH=2.6 ./build_page.sh  brings the baseline globe that many mm forward (EXPERIMENTAL, off by default: apply-eye-depth.py).
set -e; cd "$(dirname "$0")"
base() {
  git show 73d5032:tools/face-creator/face-creator.html > face-creator.html
  python3 apply-baseline-lids.py face-creator.html >/dev/null; python3 apply-undereye-carry.py face-creator.html >/dev/null; [ -n "$EYE_DEPTH" ] && python3 apply-eye-depth.py face-creator.html "$EYE_DEPTH" >/dev/null; python3 apply-reference-opening.py face-creator.html >/dev/null
}
T="$1"; C="$2"
if [ -z "$T" ]; then
  W="${SURROUND_WORK:-/tmp/surround_build}"; mkdir -p "$W"; base; python3 apply-surround-solve.py face-creator.html >/dev/null
  node face-structure/scripts/dump_surround_base.cjs face-creator.html "$W/base.json" Warden
  python3 face-structure/scripts/creator_surround_solve.py "$W/base.json" "$W/table.json" "$W/debug.npz" > "$W/solve.log"
  python3 face-structure/scripts/creator_caruncle_fit.py "$W/base.json" "$W/debug.npz" "$W/caruncle.json" > "$W/caruncle.log"
  cp "$W/table.json" face-structure/surround_bl.json; cp "$W/caruncle.json" face-structure/caruncle_ref.json
  T=face-structure/surround_bl.json; C=face-structure/caruncle_ref.json
fi
base
python3 apply-surround-solve.py face-creator.html "$T" >/dev/null
[ -n "$C" ] && python3 apply-reference-caruncle.py face-creator.html "$C"
python3 apply-clean-skin.py face-creator.html
python3 apply-eye-anchored-shift.py face-creator.html
