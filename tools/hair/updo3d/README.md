# Updo blockout against a 3D reference

John, 2026-12-06: build the updo from a 3D modelled reference, not the tutorial photo. Reference A: "Messy Low Bun
Female Hairstyle" by CliffUnderside (Sketchfab db7a61ea9f2c45ddb0b7571972f9738f, CC BY 4.0).

1. `capture_views.cjs UID TAG D0 STEP N SIZE`: the Sketchfab embed in headless Chromium, turned by mouse drags. 25 px
   of drag is 24 deg (15 drags repeat exactly); front found by left-right symmetry. Views are in
   `/mnt/project-files/hair-rebuild/updo-3dref/refA/views/`.
2. `refA.json` (pixel landmarks) -> `measure_ref.py` -> `refA_ratios.json` (head units H, and mm).
3. `updo3d.py HEAD RATIOS VIEWS OUT [--quick] [--cache DIR]`: the blockout in cached stages (head, scalp, places,
   cap, fringe, locks, wisps, bun, hangs, points), rendered clay and design-part colours from the reference's cameras.
   Cold about 60 s, a render-only change about 20 s, quick mode 3 views.
4. `compare.py RUN VIEWS refA.json OUT`: the reference's hair outline over ours, magenta missing, cyan extra, IoU and
   the bun's box gap in H. `turnaround.py` and `sheet.py` make the sheets.

Rounds and the foundation research between them are logged in the thread and in `rounds/` beside the views.
