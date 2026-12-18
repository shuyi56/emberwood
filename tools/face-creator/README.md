# The Face Creator

`face-creator.html` is the Face Creator built around the Blender head (John 2026-12-11: "unify everything, blender is the
single source of truth, build it first then derive and map"; "rebuild face creator model around this new model";
"delete everything old so you dont get tripped up"). Open it in a browser; it loads three.js 0.160.0 from jsdelivr.

## How the page is built

    ./build_page.sh                        # the page, from the table in blender-head/
    ./build_page.sh GUIDE_FACE.npz         # first rewrite the table from a new Blender build

1. **The base page** is commit `6270139`'s. Its Warden head is the guide head that Blender builds from
   (`blender/face/data/guide_head_creator.json.gz`): 84,619 skin points, 6,543 per eyeball and 11,801 per ear, in the
   same order. Checked: the page's export and the guide agree to 0.000 mm.
2. **Clean skin** (`apply-clean-skin.py`): no blotch, oil, sunspots, moles or pore mottling by default.
3. **The Blender head** (`apply-blender-head.py`, table `blender-head/blender_head.json` written by `blender_head.py`):
   Blender sets the guide head on the skull with one gentle warp through the tissue-depth pegs
   (`blender/face/guide_face.py`). `blender_head.py` undoes the rigid pose (pitch -6 deg, scale 1.0008 about the eyeball)
   so only the warp is left, and writes Blender minus the creator's Warden as one offset per vertex (int16, 0.002 mm
   steps) for the skin, both eyeballs and both ears. The page adds the offsets to every face as the last step of its
   build, before normals and the baked shade. So the Warden is the Blender head (measured: 0.002 mm median, 0.005 mm
   max), and every other face is the Blender head plus its own sliders' change from the Warden. A face whose mesh has
   another vertex count is left as the creator builds it, with a console warning (`blender head: ... not applied`).
   The setting is `blenderHead` (1 on). The studio light rig is the default (`lightRig: 'studio'`).

## Blender reads the creator's paint

`export-skin-paint.cjs` writes the creator's skin map (bare: makeup and painted lashes off) and every skin vertex's uv;
`skin_paint_table.py` reads the map at each uv into `blender/face/data/guide_head_paint.npz`. The Blender head is the
creator's own mesh, so its paint is the creator's own at each vertex, with no transfer between meshes.

    node tools/face-creator/export-skin-paint.cjs tools/face-creator/face-creator.html /tmp/paint Warden
    python3 tools/face-creator/skin_paint_table.py /tmp/paint blender/face/data/guide_head_paint.npz

## What was deleted (2026-12-11)

Everything that shaped the head after commit `6270139` on top of the old procedural head: the lid builder, surround
solve, caruncle fits, eye-anchored shift, jaw and width tables, sculpt study, reference opening and the face-structure
folder of tables and scripts, and the Blender side's old route (reference head v32b, tissue_warp's feature rules and
repairs, the Manchester nose, canthus model, eye build). They are in git history if anything needs to be read back.

## Kept, because other threads use them

`main.js` (the module body other tools port from), `export-hair.cjs`, `dump-face.cjs`, `hair-fidelity.js` and
`apply-hair-fidelity.py`, `apply-messy-low-bun.py`, `mannequin_light.py`, `face_colorcheck.py`, `eye-curves/` and
`apply-lash-strands.py` (the eye-views gauge), and the patches the Ranger's Blender face and `blender/shared/orbit.py`
name (`apply-eye-makeup.py`, `apply-pores.py`, `apply-sclera-*.py`, `apply-shade-fix.py`, `apply-lip-layers.py`,
`apply-inner-corner*.py`, `apply-lid-margin.py`, `apply-canthus-cusps.py`, and the sclera thread's caruncle patches
`apply-caruncle.py`, `apply-caruncle-wetline.py`, `apply-caruncle-join.py`, `apply-plica-blend.py`). None of them is part of this page's build.
