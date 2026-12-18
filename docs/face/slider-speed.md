# Face Creator: slider speed

John (2026-12-18): "work the face sliders which cause major lag". A slider's `input` event calls `schedule()`, which
waits until the drag pauses (160 ms for shape and lid sliders, 70 ms for paint sliders) and then runs `update()`: the
whole head rebuilt, then the eyes, the face paint and the hair as their keys change, then the hair's refit in a second
pass if the scalp moved. Nothing moves while that runs, so the lag is the time of one `update()`.

## Tools

- `tools/face-creator/profile-sliders.cjs <page> <out> [keys] [steps]`: times `update()` per slider at new values and
  writes Chrome's CPU profile by function, self time (`profile.json`) and time including callees (`profile-total.json`).
- `tools/face-creator/compare-sliders.cjs <before.html> <after.html> <out> [keys] [steps]`: the same slider moves on two
  copies of the page, each in its own browser context (no shared cache), timed the way `schedule()` runs them, with every
  output hashed (head, ears, eyes and hair geometry; face, skin mask and eye textures). It lists which outputs differ.

Both run in headless Chromium with SwiftShader on 4 cores: the times are slower than a desktop with a GPU, but the
ranking of the stages holds.

## Where the time went (before)

Per shape slider move: the head's rebuild 3.4 s (the eye sockets' harmonic field 1.1 s of it, the cavity shade 0.6 s,
the sculpt's plain grid 0.7 s), the eyes' repaint 2 to 3 s on every slider that moves an eye (5 million `lidCurve` calls,
each building a string key), the white of the eye 1.5 s on the same sliders, the face paint 0.9 s, the hair's shade on
the head 0.4 s, and the hair's refit 3.7 s on the six sliders that move the scalp (jaw width, jaw edge crispness, soft
under jaw, jaw to chin, sex, face width).

## What changed (`apply-slider-speed.py`, in `build_page.sh`)

1. `lidCurve` returns its last table after a check by value; `paintEye` reads the lid heights once per column.
2. `makeSclera` is keyed on the lid curves' values instead of the eyes' placement (it reads nothing else); the eye
   painting's own key takes the placement.
3. `orbitHarmonicSpokes` keeps its last 8 solves with their inputs and reuses one when the inputs are equal value for
   value; the SOR sweep runs over a list of the free cells in the same order.
4. `cavityWorld` and `hairShade` recompute only the vertices whose neighbourhood changed since the last call; the rest
   keep their last values, which the same sums in the same order would give.

All four are exact: every output hash matches the old page on every slider below.

## Before and after (one move per slider, the old page against the new, seconds)

| slider | value | before | after | saved | identical |
|---|---|---|---|---|---|
| jawWidth | 0 | 13.1 | 10.5 | 20% | yes |
| jawDef | 1.25 | 5.0 | 3.5 | 30% | yes |
| jawSharp | 1.2 | 8.5 | 6.8 | 20% | yes |
| jawAngle | 0.76 | 4.8 | 3.3 | 32% | yes |
| jawUnder | 0.075 | 9.8 | 7.4 | 25% | yes |
| chinProj | 1.1 | 4.8 | 3.7 | 23% | yes |
| chinWidth | 1.11 | 4.9 | 3.0 | 39% | yes |
| chinHeight | 1.05 | 4.8 | 2.9 | 39% | yes |
| chinTaper | 0 | 9.4 | 7.4 | 21% | yes |
| sex | 0.5 | 12.1 | 9.7 | 20% | yes |
| cheekWidth | 0 | 11.8 | 9.7 | 18% | yes |
| cheekbones | 1.25 | 8.1 | 5.7 | 29% | yes |
| cbHeight | 0 | 8.6 | 5.9 | 32% | yes |
| apples | 1 | 8.1 | 5.3 | 34% | yes |
| cheekFull | 1 | 7.9 | 5.4 | 31% | yes |
| noseProj | 1.1 | 4.9 | 4.5 | 6% | yes |
| noseWidth | 1.1 | 5.5 | 4.7 | 15% | yes |
| noseLen | 0 | 4.9 | 4.2 | 14% | yes |
| tipBall | 1.5 | 4.7 | 4.1 | 13% | yes |
| nostrils | 1 | 4.8 | 4.0 | 17% | yes |
| browRidge | 1.25 | 8.4 | 5.7 | 33% | yes |
| sockets | 1 | 4.1 | 2.6 | 36% | yes |
| eyeSpacing | 0.14 | 7.8 | 5.2 | 33% | yes |
| mouthWidth | 1.02 | 4.8 | 3.4 | 29% | yes |
| lipUpper | 1.14 | 4.6 | 3.0 | 35% | yes |
| lipLower | 1.14 | 5.4 | 3.5 | 34% | yes |
| smile | 0.75 | 4.5 | 2.8 | 38% | yes |
| irisSize | 0.315 | 3.2 | 1.7 | 48% | yes |
| open | 0.75 | 4.8 | 2.7 | 43% | yes |
| tilt | 0.085 | 7.7 | 4.8 | 37% | yes |
| innerAngle | 47.5 | 5.7 | 3.7 | 35% | yes |
| innerRun | 0.1 | 5.0 | 2.7 | 46% | yes |
| archFull | 1.2 | 5.1 | 2.9 | 43% | yes |
| peakPos | -0.1 | 5.5 | 2.9 | 48% | yes |
| outerAngle | 43.5 | 5.6 | 3.6 | 35% | yes |
| gazeX | 0.005 | 3.3 | 1.8 | 46% | yes |
| vessels | 1250 | 3.8 | 2.3 | 38% | yes |
| browArch | 1.1 | 0.8 | 1.0 | -23% | yes |
| lipLines | 1.02 | 0.8 | 0.8 | 1% | yes |
| freckles | 1 | 0.8 | 0.7 | 11% | yes |
| texture | 1 | 0.6 | 0.6 | -4% | yes |
| skinLayers | 0.5 | 0.7 | 0.7 | 11% | yes |

Over these 42 moves: 239 s before, 171 s after (29% less). The six scalp sliders still
spend 3.7 s refitting the hair in their second pass (the head shows before it starts).

## Not changed, and why

- The SOR in the eye-socket field converges to rounding at about 1,300 of its 2,500 sweeps, then wanders in the last
  bit. Stopping there would save about 0.25 s per eye, but the output would no longer be bit-identical (differences of
  about 1e-14 in the field), so it is left as it is.
- The face paint (0.9 s) reads the head's normals, the eyes and the face warp over the whole 1280 x 1446 texture on
  every head change; it has no small region to redo.
- The per-vertex head evaluation (`headPoint` and the sculpt's plain grid) runs the whole parametric head; the sliders
  reach 14 to 70 per cent of the vertices, through smooth falloffs, so the touched region is not known before the build.
