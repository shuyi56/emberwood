# The low ponytail in the Face Creator: retrospective (2026-12-13)

John accepted it: "everything is fixed, lock problem was an inner problem".

## What was built

- `tools/hair/pony_creator_asset.py`: the Blender pony (20,109 hairs, `pony_wisps_fan.py` output) as a hair fidelity
  asset for the Face Creator, with stage caches (resample, depth, light, body shadow, iso).
- `tools/face-creator/hair-fidelity.js`: opt-in look `subpixel` (true-width hairs by stochastic coverage), and
  `asset.tail` (the page works out each point's shading direction and combed-flat value from the tie, 7 MB less per
  page). A Marschner/Karis hair shader (`hair_bsdf`) and debug views were built and then deleted at John's request
  (he kept the old shader).
- `tools/face-creator/apply-hair-fidelity.py --open STYLE=MODE`, `tools/hair/creator_shots.cjs` with `SCALE=2`,
  `tools/hair/pony_tail_contrast.py` (strand-scale and lock-scale contrast of a tail crop).

The accepted page: `/mnt/project-files/hair-rebuild/low-ponytail/round15-creator/face-creator-pony.html` (26.5 MB).
Settings: old shader, one hair per curve at Blender's 0.08 mm, sub-pixel coverage, depth shade, light bake with the
head and neck shadowing each lamp, Blender clump lock ids, lock edges shaded as loose hairs, and no stand-in layers.

## What failed, and why

| Round | Symptom John named | Cause | Kind |
|---|---|---|---|
| 1 | flat, dark, no depth | bare strands: none of the page's depth or light inputs given | modelling (inputs missing) |
| 2 | "locks don't read as ribbons" | I read it as *wanting* ribbons and shared one normal per lock | misreading |
| 3 | "has to be strand by strand" | each curve drawn 0.70 mm wide (5 hairs x 0.07 x fuzz 2.0), 9x Blender's 0.08 mm | modelling (width) |
| 4 | "too thick, need better shaders" | the page never drew a hair under one pixel: about 5x too wide at head shots | renderer |
| 5 | head pale from behind (new shader) | the key lamp lit the back hair through the skull: a 40% baked light floor, and no head shadow on the lobes | renderer |
| 6 | "normal maps wrong for roots, fix the inner layer" | the head had almost no inner layer (tier picked on the whole hair: tail-dominated, 14% on the head) and a borrowed cap whose hairline was not the pony's | modelling |
| 7 | "solve the inner layer properly, render what Blender does" | the page's stand-ins for an inner layer (mid tier drawn 1 mm in and 1.5x wider, a solid coverage copy of every strand 2.8 mm in, the scalp cap) were what made the locks read as one mass | renderer (stand-ins) |

The upstream cause of rounds 2 to 7 was one thing: the page painted an inner layer instead of drawing the real one.
Section cuts showed the groom already had it, 1.5 mm (p10) to 9-13 mm (p90-p99) over the scalp, median 4-5 mm at the
occiput. Drawn as Blender draws it (each hair where it lies, hidden by the hairs in front, darkened by the hair
between it and each lamp), the locks read correctly with no fill layers at all.

## Numbers that mattered

- Tail contrast, back view, as a share of the median (Blender 0.11 strand-scale, 0.049 lock-scale): round 1 0.29 and
  0.22; with bakes 0.19 and 0.073.
- Width: 0.70 mm drawn against 0.08 mm; the inner tier 1.05 mm.
- Light bake with 5 hairs per curve: key light reached 8% of points (wavy groom 23%); baked at Blender's 1.14 it was
  14%.
- From behind with the new shader, the TT lobe alone gave 0.57 of white on the head. With the head shadow and no
  floor, the head went from (0.62, 0.53, 0.49) to (0.15, 0.05, 0.02).
- Page size 60.6 MB to 33.5 MB by keeping each hair's points to its shape within 0.1 mm (2.55M to 1.32M points); the
  views changed by under 0.5/255 once smoothed. Then to 26.5 MB by deriving the shading direction and combed-flat
  value in the page (views changed by 0.04/255).
- Root density 76 per cm2 against about 160 on a real scalp (Lin & Sinclair 2020): what still shows skin at the
  temple.

## Which checks caught it and which missed it

- Caught: the lobe-by-lobe debug render (found the light through the skull in one pass). The section cuts over the
  creator scalp found the real inner layer. The layer map (`debug_normal: 'tier'`) showed the head with no inner tier.
- Missed: the contrast gauge pointed at the right gap but I tuned the stand-in layers against it instead of asking
  why they were there. A front-on render alone hid the width problem: a close-up at the hairline showed it at once.

## What to do differently

- Before tuning a renderer to match Blender, list what Blender does *not* have (fill layers, caps, width floors,
  light floors) and switch those off first.
- Measure the drawn width of a hair against the pixel at the shot's camera before judging shading.
- When John's wording can be read two ways ("don't read as ribbons"), ask before building.
- Bake shadows from the head and body, not only from the hair, whenever a shader's lobes skip the shadow map.
- Next for this groom: regrow at the real root density if the temple must read full.

## Speckle at live resolution and alpha to coverage (2026-12-13)

John: "inner shading breaks for other colors like brown". The sub-pixel hairs are kept or dropped at random per pixel
(stochastic transparency), which needs many samples averaged; the review shots were taken at 2x and scaled down, so
they averaged it and hid the dots the live page shows. Speckle / brightness at the temple, live 1x: auburn 0.095,
brown 0.176; 2x shots 0.045 and 0.080. Lesson: shoot at the live device pixel ratio as well as 2x.

Alpha to coverage (MSAA, 4 samples), John's choice, two rounds then stopped:
1. alpha = the hair's width share: hairs under 1/8 pixel got no sample and the hair vanished.
2. alpha dithered half a step per pixel: speckle 0.030 / 0.043, but the hair reads as a pale ghost. The mask a given
   alpha produces is the same sample pattern for every hair, so overlapping thin hairs cover the same samples and the
   coverage never builds up past one layer (and the canvas alpha leaves a grey halo at the silhouette).
Cause: the method, not tuning. WebGL has no per-fragment sample mask (gl_SampleMask), which is what layered stochastic
coverage needs. Off (`A2C = false`); the next step is averaging re-dithered frames while the view is still.

## Strand level of detail and bundle highlights (2026-12-13)

John: "interpolate hair strands from the density map instead of trying to draw each strand", then "read more about
shading fine inner hair". Following Wu et al. 2025 (EGSR, arXiv 2405.10565):
1. Strand LoD (`STRAND_LOD`): each strand is kept or dropped whole by its own random rank against its width share,
   so the kept ones are whole lines, not dots. Mean brightness unchanged (0.44 auburn, 0.38 brown).
2. Bundle highlights (`LOD_SPREAD`): a kept strand stands for n = 1 / width share hairs, so each highlight lobe's
   variance widens to 1/E + (n - 1) sigma^2 with its energy kept (scaled by sqrt(E'/E)). sigma measured on the groom:
   rms tangent angle of the 4-12 nearest hairs about their mean, 0.058-0.079 rad, so sigma^2 = 0.0049.
   Result at live 1x: the brightest glints at the hairline soften; speckle 0.102 -> 0.101 (auburn), 0.186 -> 0.184
   (brown). A real but small change.

What the shots showed: the remaining "speckle" at the hairline is not shading. It is the stair-steps of 1-pixel
lines drawn with no coverage, so a shallow strand reads as a dashed line. Setting the soft band to 0 changed nothing,
which rules out the LoD's own dither. Cause: binary visibility (a pixel is hair or not). The fix is per-pixel coverage
with ordered blending (Scthe's WebGPU rasterizer: analytic coverage plus per-pixel lists; Frostbite: a visibility
buffer), which is a renderer change, not a constant.

## The coverage renderer (2026-12-13)

John: "make the renderer change", then "same speckle fix for the tail". `OIT` in hair-fidelity.js. When a groom with
subpixel strands is showing, the page's one draw becomes six:
1. the scene without the strands (they sit on their own layer, `OIT_LAYER`; the lamps' shadow cameras keep it, so the
   hair still shadows the neck);
2. that scene's depth;
3. the strands' front depth;
4. optical depth -ln(1 - a), summed into 4 depth layers behind the front hair (`OIT_LAYERS_MM` 1, 2.5, 5.5, 11.5);
5. weighted blended OIT (McGuire & Bavoil 2013): colour x a x exp(-optical depth in front), and the product of (1 - a);
6. one full-screen blend over the canvas.
Each fragment's a is its hair's true width overlapping a 1-pixel box. The ribbon is drawn one pixel wider to hold it.
The old random keep-or-drops (fuzz, coverage layer, loose hairs) become alphas.

Results:
- Speckle and dashes are gone on the head and the tail at live 1x.
- Coverage buffer: the tail is fully covered, and the head's edges thin out.
- Cost: five strand passes in place of one. The close tail view took 50 s a frame in the software renderer here.
  Not measured on a GPU.

The tail reads paler. In the 3/4 view, the red level in the tail's middle is 127 against 102 before (brown) and 174
against 150 (auburn); the head is within 2 levels. Three rounds, then stopped:
1. Tone-mapping each hair before the blend: 128 to 127.
2. Averaging the fuzz and highlight edge over the part of the hair inside the pixel (`oS2`): 1 level.
3. Every hair drawn solid in both renderers: 131 against 137. Each hair is shaded the same, so the difference is in how
   deep the blend sees.

A front-only weight gives 136 and a flat weight gives 88. The old page's 102 means it saw deeper into the tail than
its per-hair coverage says it should. The cause is not found yet. Candidates: the layered weight's straight-line
interpolation inside a layer, and ribbons lying flat on the tail (sleek_flat), which narrow on screen at a slant while
the coverage formula assumes they face the camera.

Diagnostic switches in the page: `window.__oitDbg = 1` (show coverage), `__oitSolid = 1` (every hair solid), and
`__hairFidelity.oit(false)` (the old path).
