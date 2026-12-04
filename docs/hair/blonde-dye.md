# Blonde dyed as a colourist would (tools/hair/hair_blonde.py)

The Warden's wavy groom (`asset-wavyFull-groom157.json`) recoloured from her natural level 3 dark brown to a
lived-in blonde, by the steps a colourist takes. Every point of the groom gets a colour (`strands.col`) and a
porosity (`strands.por`) from its own root-to-tip distance and its strand's place in the groom (face frame, under
layer, the balayage pieces and lowlights `hair_dye.py` already marks). Nothing is painted by hand.

    python3 tools/hair/hair_blonde.py ASSET.json OUT_DIR
    python3 tools/face-creator/apply-hair-fidelity.py tools/face-creator/face-creator.html PAGE.html wavyFull=OUT_DIR/asset-wavyFull-blonde.json
    node tools/hair/creator_shots.cjs PAGE.html PREFIX wavyFull Warden strands front,profile,back

## The recipe and its sources

| Step | What | Numbers | Source |
|---|---|---|---|
| 1 | Natural level 3 dark brown | creator tone #36251c; eumelanin with trace pheomelanin | Ito & Wakamatsu 2011 (PubMed 22077870) |
| 2 | Lighten in foils, through the underlying pigment | L4 red, L5 red-orange, L6 orange, L7 yellow-orange, L8 yellow, L9 pale yellow, L10 extra pale yellow; target L9 mid-lengths, L10 ends | open-exam-prep CA cosmetology 5.1 chart; OpenTextBC Hair Colour L2 ch. 4 (7, 8, 9) |
| 2 | Why it goes warm | "pheomelanin in hair is more resistant than eumelanin to oxidative or photo-degradation"; the red shift is pigment breakdown and solubilisation | Albrecht et al. 1987, J Soc Cosmet Chem 38:3 |
| 3 | Shadow root, 7N | full over 25 mm, melted to 51 mm front and sides, 76 mm back, face frame left out | OpenTextBC ch. 5 (3/4 to 1 in); J. Park, BTC "Rooty blonde blend" (2 in, 3 in back); M. Hancock, BTC "Shadow root + blonde balayage" |
| 3 | Smudge within 2 to 3 levels of the toner | 7N under a level 9 gloss | E. Faye, BTC "6 toning & root smudge tips" (level 3 base lifted to 8/9, corrected with 7N/7NA) |
| 4 | Lowlights, golden level 7 demi | 15% of the top, 35% of the under layer (STYLE) | Hancock's golden lowlight in foils |
| 5 | Gloss | violet on yellow, blue-violet on yellow-orange; ends 3:1 violet to gold because porous hair "absorb[s] cool tones" | OpenTextBC ch. 4 (Uneven porosity: 20 ml 9V; ends 15 ml 9V + 5 ml 9G) |

## The optics

- Absorption per melanin unit: eumelanin (0.506, 0.841, 1.653), pheomelanin (0.343, 0.733, 1.924) (d'Eon et al. 2011,
  as in Blender's Principled Hair BSDF). Colour from absorption: Chiang et al. 2016, c = exp(-sqrt(sigma_a) D(beta_n)),
  beta_n 0.3.
- The creator draws a hair at A c + B: B the uncoloured surface reflection (Marschner et al. 2003, the R lobe), A the
  light that went inside the fibre. A, B and the natural eumelanin are fitted to the tone, so the roots draw as before.
- The oxidised eumelanin is one intermediate species (eu -> ox -> colourless). Its absorption, its decay rate and the
  pheomelanin's rate and amount are fitted to the underlying pigment chart's hues (levels equal steps in L* from the
  natural, L* 16.5, to level 10, L* 88). The fit's hues land within a degree or two of the chart's names: L4 36 deg
  (red), L5 47, L6 60, L7 71, L8 80, L9 87, L10 92.
- The gloss amount is solved: it takes the bleached hair to the chroma of natural (never bleached) blonde at the same
  lightness, and may take it down at most one level (a level 9 demi). L9 pale yellow #dabc7c becomes #c1ab7a.
- Melanin gone, light crosses the fibre: the TRT glints scale with transmittance squared (two diameters' path), 0.95 at
  level 9 against 0.10 natural, so the blonde switches its glints back on (look.glint 0.47). The primary highlight is
  kept near white (spec1_hue 0.35), and porous ends lose up to 45% of it (look.por_spec; Robbins ch. 5 on bleach damage).
- The scalp cap takes the dyed root zone's colour (look.cap_col): at the natural tone it showed as dark gaps on the
  crown under blonde.

## Colour map (mean colours against the neighbours, colorcheck.py's limits)

- Passes: root, mid-length and ends against the robe (#2e1d33), the cape (#23162a), its lining and the backdrop; the
  mid-lengths against her skin once the gloss had its ash share (hue gap 16 -> 24 deg).
- Flags left for John: the gold robe trim #9c7c45 sits on the same hue as the root and mid-length hair (2 and 6 deg);
  the lightest ends are 6 L* from her skin (they lie on the chest and shoulders, over the robe, in her pose).

## Lessons

- The creator's own tone is a display colour, not a melanin albedo: the physical model is fitted to it (A c + B), or
  ratios of absorption blow up in blue.
- A toner solved on chroma alone found its answer by darkening the hair to near black. Bound it by level.
- Anything left at the natural tone under blonde (cap, shell) reads as a dark gap.
- A smudge melted to one length draws a line round the head; melt it strand by strand.

## Under the mannequin light (John, 2026-12-02: "different lighting, use the mannequin light")

`tools/face-creator/mannequin_light.py` reads the mannequin's rig from `blender/base/views.py` (`look_3d`) and
restates it for the creator. The hair's baked light (`strands.light`) is re-baked toward the same rig.

| Light | From the head (page x, y, z) | Irradiance at the head | Creator intensity |
|---|---|---|---|
| Key | (-40, 21.5, 48) | 3.68 | 2.6 (the anchor) |
| Rim | (20, 11.5, -60) | 1.93 | 1.36 |
| Fill | (46, -8.5, 36) | 1.04 | 0.74 |
| Floor bounce | (-15, -118.5, 70) | 0.49 | 0.35 |
| Grey world | (all round) | 0.21 | 0.15 (hemisphere) |

The irradiance is E = P cos(theta) / (pi d^2) for each area light and pi c s for the world. The view is AgX, as in
Blender, and the creator's room environment is off.

    python3 tools/face-creator/mannequin_light.py rig RIG.json
    python3 tools/face-creator/mannequin_light.py bake ASSET.json ASSET-mq.json --cache DIR     # 5 s, then cached
    LIGHT_RIG=RIG.json node tools/hair/creator_shots.cjs PAGE.html PREFIX wavyFull Warden strands front,profile,back

Under this light the blonde reads lighter and more neutral than under the creator's warm key. The dark band across
the back of the head under the creator's light was its baked light, not the dye, and it is gone here.

## Round 2 (John, 2026-12-02: "too light, it's looking like platinum and it's too washed"; "use the head mannequin render")

- Measured on the creator draft: median L* 48, chroma 15 to 17, hue 81 to 84. Level 10 is the chart's "lightest pale
  yellow / platinum" (open-exam-prep NY 11.2), and the ends were lifted to it.
- Lift lowered a level: L8 mid-lengths, L9 ends (pieces 8.5, face frame 8.8, under layer 7.5); shadow root 6N and
  lowlights L6 (two levels under the mids, within 2 to 3 of the gloss: Faye).
- The gloss's ash share 0.4 -> 0.15: at 0.4 the hair read olive (hue 83) on the mannequin head.
- Glints take the hair's colour (glint_hue 0.8: TRT light crosses the fibre twice, Marschner 2003 5.2.3).
- Rendered on the mannequin head: `tools/hair/blonde_render.py` draws the groom with render.py (the renderer of
  groom_full_render.py), each fibre point given the recipe's fill colour and its absorption for the TT and TRT lobes
  (render.DYE). Back view median L* 39, chroma 19, hue 76 (before: L* 16, chroma 7).
- Colour map after round 2: the mid-lengths now match the gold robe trim (#9c7c45, dE 5), and the ends sit 18 deg of
  hue from her skin. Both are for John.

## Round 3: the inner layer first (John 2026-12-02, "the color is completely wrong it's green now you need proper layering"; "you need the proper inner layer first")

Section cuts of the full groom (`tools/hair/inner_layer.py --gauge-only`):

| measure | full groom (groom157) | photo-field groom (wavy_flow) | after the inner layer |
|---|---|---|---|
| roots, back, hairs/cm2 at z 0.3 / 0.5 / 0.9 HH | 16 / 43 / 57 | 26 / 112 / 188 | 27 / 73 / 80 |
| nape cut, nearest hair to the skin (p5), back | 11.7 mm | 4.5 mm | 6.0 mm |
| stacking at the ear (Spearman, height vs root height), back / side | -0.17 / -0.30 | +0.90 / +0.80 | +0.14 / -0.23 (top layer unchanged) |

LS20 has the occipital scalp as dense as the vertex (160.1 against 162.6 hairs/cm2). The wave set roots mostly at the
part (part_lift), so the lower scalp was 3 to 8 times too sparse and nothing lay under the waves at the nape. The cuts
also show that the hair rooted at the crown lies under the hair from the mid-back. That is the reverse of a blunt cut,
where the upper sections fall over the lower ones (open-exam-prep, cosmetology 7.3).

- Round 1 restacked the whole groom by root height. The order came out right (+0.86 to +0.96), but points moved
  43 mm at the median and 103 mm at p95, and the waves went flat. Rejected (327).
- Round 2 leaves the top layer as it is and adds the inner layer as new hair. Roots go first where the root density
  falls short of LS20 at the groom's own scale (0.42 of LS20), then elsewhere until the inner layer makes up 200/700
  of the strands (Unreal's Hair Card Generator mid-to-top ratio). Each inner hair follows the top-layer hair that
  passes over its root, lowered under that place's top-layer floor (its p10 height) by its stacking share. That gives
  2,043 inner strands, 25% of the total, and they sit at the top layer's p5 to p10 height.
- The outline is unchanged: 0.9% more dark-hair pixels, none lost.
- `blonde_render.py --mode layers` draws the colour-coded layer pass (render.LAYER_TINT).
- Open: the top layer's own reversed order is the wave set's. Fixing it means re-rooting the wave lines, not moving
  points.

### Round 3 colour (John 2026-12-03, "continue": colour the inner layer, then the blonde)

- Cause of the green and the wash. The pigment fit was fitted to the chart's hues only, so its chroma was free. It
  drew bleached hair at chroma 54 at L* 57, against the measured 29 at L* 59 (bleached Caucasian hair, L* 58.6, a* 9.0,
  b* 27.7: Cosmetics 11(5):150, 2024). No gloss could bring that down without taking the hair down several levels: the
  violet gloss went red, the blue one green. That is a modelling error, not a tuning one. The fit now also matches the
  measured chroma (BLEACH_LAB). Hue residuals stay under 2 degrees, and the ladder's chroma is 30 at level 7, 20 at
  level 8 and 11 at level 9.
- The gloss is the salon's neutral-violet (7NV with 9NA, behindthechair.com "Neutral balayage", formula B), with a
  golden side for the palest levels (Hancock's formula C). The mix and the amount are solved per dose to the reference
  photo's lit hair: hue 62 (TONER_H) and chroma 17 (TONER_C), at most one level down.
- The inner layer keeps the natural base, apart from 20% in paper-thin slices (behindthechair.com "Rooty sandy
  blonde balayage"; "don't over foil ... you will lose dimension").
- render.COLOUR_SHADOW: the light reaching a point through other hairs takes the hair's colour (Zinke et al. 2008, dual
  scattering), so the inside of the mass goes warm brown, not grey. It is on in blonde_render.py only.
- Back view against the photo, by L* band: hue 57 / 59 / 62 / 65 / 65 (photo 50 / 53 / 59 / 60 / 63), chroma 13 to
  17 (photo 14 to 18). The render is darker than the photo (median L* 42 against 64). That is partly the photo's bright
  light and partly levels 8 and 9, set after "too light".
- Colour-map flags still open: the mid-lengths and ends against the gold robe trim (gray gap 2 to 4), and the root
  against the cape lining (gray gap 3).
- Round 3b (John 2026-12-03 picked "match the photo's lightness", then said "the new colour looks like rose pink under
  this lighting"; rejection 329). Every lift target went up one level (LIFT_SHIFT). The lowlights went to 7NV + 7NA
  (LOW_DYE). Median L* on the back view rose from 42 to 48 (photo 64). The pink is the renderer's, not the dye's. On the
  front locks, the coloured shadow renders chroma 24 at L* 30-45, against 14-18 in the photo and 18 in the dye itself.
  With the grey shadow, the same hair renders chroma 9-10 at hue 71, the washed look of round 2.
  `blonde_render.py --grey-shadow` draws the comparison. Next: calibrate render.py so that a single-colour hair swatch
  under the mannequin light comes back at its own colour, before any more dye changes.
- Round 3c, calibrating the renderer (John chose "calibrate the renderer first"). `tools/hair/render_swatch.py`
  renders a thick swatch of one known colour under the mannequin-head light. With grey shading it came back at 0.50
  to 0.60 of its chroma; with round 3's tint, too colourful in the shade. The tint now uses the fibre's forward
  scattering per crossing (Zinke et al. 2008's a_f: the TT lobe, (1 - F0)^2 exp(-2 sigma), plus the forward half of R)
  in place of its apparent colour, and the swatch comes back at 0.88 to 1.0 of its chroma for the blondes (0.63 for
  the dark brown). On the head: hue 58 to 62 (photo 50 to 63) and chroma 13 to 16 (photo 14 to 18), with no pink.
  The palest levels now blend the warm side of the gloss from gold to golden-copper (TONER_G to TONER_W), solved per
  dose. A gold alone left levels 9.5 and 10 at hue 74.
- Still open: lightness, median L* 47 against the photo's 64. That gap is the light (the mannequin-head key and fill
  against the photo's soft daylight), not the dye.
- Round 3d (John 2026-12-03, "the yellows are being lit too much like white"; rejection 331). render.SPEC_GAIN 1.7 was
  set for the brunette's crest contrast, and on blonde its white R lobe took the lit hair to chroma 11-12, against
  15-16 in the photo's brightest hair. blonde_render.py now uses SPEC_GAIN 1.0 and exposure 1.5 (the light's
  strength). Back view: median L* 53, chroma 17.5, hue 61 (photo 64 / 17 / 61). Chroma by band: 14 to 18 (photo 14 to
  18). The brightest 1% stays at chroma about 16. At exposure 2.0, 6% of the front's hair clipped to white.
- Round 3e (John 2026-12-03, "why does it still not look yellow"). Hue and chroma already matched the photo, but only
  29% of the hair rendered above L* 60, against the photo's 61%, and a yellow that dark reads khaki. blonde_render now
  defaults to fill (DIFF_FLOOR) 0.6 and exposure 1.7, set to the photo's soft light: hair lightness p10/50/90 49/61/75
  on the back (photo 41/64/75), 2.9% clipping on the front. The photo itself measures hue 61, a beige-honey blonde. A
  yellower target would mean changing TONER_H.
- Round 3f (John 2026-12-03, "make it slightly more yellow"): TONER_H 62 to 68. Back view: hue 61 to 67, chroma 18 to 19.5, median L* 61.

## Round 3g-3h: warm shade (John 2026-12-03, "Yellow lights, warm shade")

**Diagnosis.** The gloss hue curve (3f) made the lights yellow, but the shade stayed at hue 68-72 against the photo's 50-60.
A flat render (fill only, no shading) showed the cause is the dye, not the light: the recipe's darker hair was cool.
The shadow root (6N, pure eumelanin) came out hue 79 C 19 (khaki), the lowlights (7NV + 7NA) hue 62 C 10 (mushroom).
Neutral or cool brown on a pale yellow canvas goes green or muddy. Stylists fill first (OpenTextBC Hair Colour level 2,
ch. 7: a tint-back is needed at three or more levels darker, "fill to two levels lighter than our target"; "Blue +
Yellow = Green"; behindthechair.com "Why filling blonde hair is a must before going darker": "green, mushroom brown").

**Change.** `FILL_LEVELS = 2`: root and lowlight zones carry the underlying pigment of level 8 and 9 before the deposit.
ROOT_DYE 0.725 N + 0.05 W + 0.225 V, LOW_DYE 0.575 N + 0.35 W + 0.075 V, solved by `tools/hair/dye_fill_solve.py` for the
photo's hue and chroma at levels 6 and 7 (hue 59 C 17, hue 61 C 17.5). 3g (N + half W) hit the hue at chroma 26 and the
root read salmon (rejection 333).

**Numbers (back view, render vs photo by L\* band).** Hue L35/45/55/65/75: 3f 67/70/72/73/74, 3h 62/64/67/68/71, photo
53/59/60/63/63. Chroma at L45: 3f 19.5, 3h 25.8, photo 17.2. Dye colours: root hue 59 C 17.4, lowlights 61 C 20.7.
**Open.** The render adds 6-8 chroma over the dye in the dark band (root dye C 17, render C 25 there); the swatch gauge
(flat sheet) showed no such gain, so it comes from the tinted shadow on deep, shaded hair.
