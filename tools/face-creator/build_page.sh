#!/bin/bash
# usage: build_page.sh [GUIDE_FACE.npz]  -> face-creator.html
# The Face Creator built around the Blender head (John 2026-12-11: "rebuild face creator model around this new model").
# 1. the page of commit 6270139, the version the Blender head was built from (its Warden is the guide head, vertex for vertex);
# 2. clean skin: no dirt, oil, spots or pore mottling by default (apply-clean-skin.py);
# 3. the Blender head under every face, and the studio light (apply-blender-head.py, table blender-head/blender_head.json).
# Blender's ambient light baked per vertex: python3 apply-light-bake.py table LIGHT_BAKE.npz blender-head/light_bake.json (skull_build.py --bake-light).
# With GUIDE_FACE.npz (python3 blender/face/guide_face.py SKULL_DIR OUT) the table is rewritten from it first.
set -e; cd "$(dirname "$0")"
[ -n "$1" ] && python3 blender_head.py "$1" blender-head/blender_head.json
git show 6270139:tools/face-creator/face-creator.html > face-creator.html
python3 apply-clean-skin.py face-creator.html
python3 apply-blender-head.py face-creator.html blender-head/blender_head.json
python3 apply-strands.py face-creator.html
python3 apply-sclera-map.py face-creator.html
python3 apply-shadow-tone.py face-creator.html
python3 apply-cavity-shade.py face-creator.html
python3 apply-light-bake.py apply face-creator.html blender-head/light_bake.json      # (replaces the uniform skin bounce, rejection 693)
python3 apply-skin-density.py face-creator.html
python3 apply-warden-liner.py face-creator.html
python3 apply-blush-normal.py face-creator.html      # (blush, cheek flush and cheekbone highlight on the head's normals, experimental)
python3 apply-presets-speed.py face-creator.html
python3 apply-warden-preset.py face-creator.html      # (John's Warden jaw, 2026-12-13)
python3 apply-new-topology.py face-creator.html blender-head/new_topology_shapes.json      # (the new head: its own blend shapes, layers bound to the old build; newtopo_shapes.py, experimental)
python3 apply-brow-bone.py face-creator.html      # (the brows on the orbital bone: brow_place.py, docs/faces/brow-study.md)
python3 apply-brow-ridge.py face-creator.html      # (the brow hairs carried onto the ridge keeping the field's front-view direction: the plane break)
python3 apply-brow-exit.py face-creator.html      # (the brow hairs leave the skin at 12 degrees, the middle of the transplant sources' 10-15)
python3 apply-brow-field.py face-creator.html      # (the brow's rest field: angle tables per zone from the photo, docs/faces/brow-solver-params.md section 6)
python3 apply-slider-speed.py face-creator.html      # (faster shape and lid sliders, same output bit for bit; docs/face/slider-speed.md)
# SHELVED (John 2026-12-14: "shelve all the eye changes for now until the anatomy is fixed for eyes"): kept in the repo,
# not in the build. Bring them back in this order after apply-brow-bone.py: apply-lash-shading.py, apply-lid-finish.py,
# apply-lashes-off.py (only if the lashes should stay off), apply-lid-folds.py. Notes: docs/faces/brow-study.md.
python3 apply-warden-iris.py face-creator.html
