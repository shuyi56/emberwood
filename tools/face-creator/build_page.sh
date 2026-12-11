#!/bin/bash
# usage: build_page.sh TABLE.json [CARUNCLE.json]  -> face-creator.html (the recipe, in order)
set -e; cd "$(dirname "$0")"
git show 73d5032:tools/face-creator/face-creator.html > face-creator.html
python3 apply-baseline-lids.py face-creator.html >/dev/null; python3 apply-undereye-carry.py face-creator.html >/dev/null; python3 apply-reference-opening.py face-creator.html >/dev/null
python3 apply-surround-solve.py face-creator.html "$1" >/dev/null
[ -n "$2" ] && python3 apply-reference-caruncle.py face-creator.html "$2"
python3 apply-clean-skin.py face-creator.html
python3 apply-eye-anchored-shift.py face-creator.html
