# Curtain bangs with long face-framing layers (Blender)

John, 2026-12-08: curtain bangs and the layered long hair from his reference photo, built from a fresh head (the Face
Creator's Warden sculpt base, branch `claude/project-thread-9uuyfg`), with Blender's hair tools and the updo's lessons
(`docs/hair/blender-hair-tools.md`).

1. Reference measured with refmeasure (PR #89): `ref-curtain.measure.json` (unit H = hair top to chin). The photo
   maps onto the head by hairline-to-chin (1 photo H = 1.21 HH).
2. Head: `node tools/hair/updo3d/head_mesh_export.cjs face-creator.html headmesh.json.gz` (84,619 points on the sculpt).
3. Guides: `python3 guides.py headmesh.json.gz /mnt/project-files/mannequin/body.npz ref-curtain.measure.json OUT`
   (the body is the one mannequin, `tools/mannequin`: the Blender body fitted to the creator head; the old
   `curtain-bangs/body.npz` was the creator's radius table rebuilt as a mesh, about 8% too large and 38 mm too low) (cached stages, about 7 s cold).
   Design parts: bangs (two rows of 7 a side, from a triangle section 51 mm deep on the part), face frame, front long,
   back long.
4. Checks: `guideplot.py OUT/guides.npz plot.png` (orthographic guide plot, roots marked) and
   `build.py OUT/guides.npz RENDER --mode guides` (Cycles clay, cached scene and renders).

Files for the run are in `/mnt/project-files/hair-rebuild/curtain-bangs/`.
