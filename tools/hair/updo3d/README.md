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

## What sits under the strands (the 2026-12-07 rebuild)

John's second correction ("strands are still wrong, bun is better but still wrong") was traced to causes under the
strands. Each is fixed where it starts:

- **The head surface was a staircase.** The creator's skull points lie in rows 12 to 15 mm apart; the shared
  `scalp_field.Surface` reads the radius off the 6 nearest points, always one row, so the skin stepped between rows (up
  to 60 degrees). `updo3d.SmoothSurface` fits the radius across the rows (moving least squares) and carries the skin
  down the back of the neck. Steepest step 17 degrees; residual at the skull's export points 0.08 mm (p95).
- **No nape.** The scalp field stopped at 0.30 head heights, unsourced. Measured on the reference: nape hairline 0.14,
  0.19 behind the ear at theta 2.4, 0.24 half a radian behind the ear. Roots are drawn evenly by skin area.
- **Rings across the cap** were shadow acne: `render.deep_shadow` ranks one light texel's samples by depth with no
  bias. `strands.biased_shadow` adds a slope-scaled depth bias.
- **The bun** is one wide band (54 by 25 mm from the hair count) wrapped once round a ball, its section bent round the
  ball's centre, the end coiled as a knob at the pole measured from two views (`bun_form`, `bun_map`).
- **The fringe** is a sweep to each temple that joins the cap, plus a few loose strands 1.5 to 4 mm wide, as measured
  on the front view; not a curtain.
- **The backdrop** (`strands.backdrop`) draws the creator's own face, ears and jaw; `STRAND_LOOK=ref` (default) renders
  in the reference's look, `warden` in the character's tones.

Check a strand run with `strandsheet.py RUN OUT.png` (reference above, ours below, same scale, all views) and
`contours.py HEAD RUN BUILD_JSON OUT.png` (section cuts of the cap at five heights and of the bun along its pole).
