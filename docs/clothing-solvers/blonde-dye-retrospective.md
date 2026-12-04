# Blonde dye: retrospective (accepted by John 2026-12-03, round 3h)

## What was built
- `tools/hair/hair_blonde.py`: the colour a stylist would apply, step by step. It lifts the hair in foils to levels 8.5-10,
  adds a shadow root melted down, weaves in lowlights and finishes with a gloss. The colour is computed per strand point
  from a melanin pigment model fitted to measured bleached-hair CIELAB values (Cosmetics 11(5):150, 2024).
- `tools/hair/inner_layer.py`: the under layer of hair grown where the scalp density falls short of LS20 (about 160
  hairs/cm²). Without it, the dye showed through to the skull and read green.
- `tools/hair/render_swatch.py`: the renderer's colour gauge. A swatch of known colour must come back at that colour.
- `tools/hair/dye_fill_solve.py`: the root and lowlight formulas over a filler, solved for a target hue and chroma.

## What failed and why
| Round | John's words | Cause | Kind |
|---|---|---|---|
| 1-2 | "too light, platinum", "green" | no inner layer, so the scalp showed through; lift too high | modelling |
| 3 | "rose pink" | COLOUR_SHADOW tinted the shadow with the fibre's apparent colour, not its forward scattering (Zinke a_f) | renderer |
| 3b | "yellows lit too much like white" | SPEC_GAIN 1.7 was tuned for the brunette | renderer tuning |
| 3c-3e | "still not yellow", "render not picking up yellows" | too dark overall; 9-20% of pixels above L* 78 against the photo's 1.7% | renderer exposure |
| 3f | (warm shade chosen) | the gloss hue curve fixed the lights; the shade stayed at hue 70 | dye |
| 3g | (self-rejected, 333) | filler + half gold-copper: the hue was right but chroma 26, so the roots read salmon | dye tuning |
| 3h | "looks correct now" | root 6NV and lowlights 7NW over a filler, solved for the photo's hue and chroma | done |

## Numbers that mattered
- Photo hue by L* band: 50 → 63, from shade to light. Chroma 14-18 throughout.
- Before 3g, the darker hair in the recipe was cool. The root 6N was hue 79 (khaki) and the lowlights 7NV + 7NA were hue
  62 at chroma 10 (mushroom). After the filler: root hue 59 C 17, lowlights hue 61 C 21.
- The render still adds 6-8 chroma in the shaded roots (25 against the dye's 17). John accepted the look with it.

## Which checks caught problems
- **Per-L\*-band hue and chroma against the photo** (`cmp.py` in the scratch run). This was the check that worked.
  Medians over the whole head hid the problem: the median hue matched while the shade was 15° off.
- **The flat render** (DIFF_FLOOR 1, spec 0, exposure 1) separated dye from lighting in one run. Use it before blaming
  the renderer.
- **Per-part colours** (root, lowlight, lifted, inner) of the recipe. These named the khaki root at once.
- **The swatch gauge** caught the rose-pink renderer fault. It missed the chroma gain in deep shade because the swatch
  is a flat lit sheet.

## What to do differently
- Measure the photo by lightness band on day one. Fit the dye to the band curve, not to one median colour.
- Run the flat render and the per-part colours before any change to the light. Two rounds (3c-3e) went to exposure
  while the cool root was sitting in the recipe.
- Never put a neutral or ash formula over lifted hair without a filler. This is the stylist's rule (OpenTextBC Hair
  Colour level 2, ch. 7). It held in the model too.
- Solve any formula for hue and chroma together. Solving for hue alone overshot the chroma (3g).
- Extend `render_swatch.py` with a deep, shaded swatch so it catches chroma gain in shadow.
