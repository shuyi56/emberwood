# Makeup against the value and tone fields: a study

Started 2026-12-18 for John: "a study on makeup and value and tonal field awareness and how makeup should be used in
regards to smoothing those two fields". Nothing in the Face Creator is changed by this study. The prototype at the end
works on screenshots only and is labelled experimental until John has read this.

Measured on the current Warden (section 3) and on main's Warden, Rogue and Ranger (section 3b).

## 1. The two fields, and what makeup is for

A face as the eye reads it carries two fields over its surface:

- **Value field**: lightness, CIE L*. Most of it is the light on the form (the shading), the rest is the skin's own
  pigment and blood showing through (under-eye shade, flush, spots), plus the sheen.
- **Tone field**: hue and chroma, CIE a* (red-green) and b* (yellow-blue). In skin this is set by two pigments,
  melanin (brown) and haemoglobin (red), each with its own map (Tsumura et al. 2003, SIGGRAPH, "Image-based skin color
  and texture analysis/synthesis by extracting hemoglobin and melanin information": in optical density the skin is
  linear, log c = -rho_m sigma_m - rho_h sigma_h + log p 1 + log e, so shading moves every pixel along one direction
  and the two pigments along two others, and each map can be smoothed or scaled by itself).

Each field has structure at three scales, and makeup treats each scale differently. The split at 14 mm is Jones,
Porcheron and Russell 2018 (Psychol. Aesthet. Creat. Arts 12:359), who low- and high-passed faces at 10 cycles per
face width (about 140 mm) to separate makeup's effect on form from its detail.

| Band | Period | What lives there | What makeup should do |
| --- | --- | --- | --- |
| high | under 2 mm | pores, fine mottle, fine lines | **keep it**. A base that erases it reads as a mask. Skin quality is read from this band's luminance distribution (Arce-Lopera, Igarashi, Okajima 2014, J Vis 14(10):461); adding the specular part alone made skin look 5 years older (Arce-Lopera et al. 2012, Opt Rev 19:167). |
| mid | 2 to 14 mm | blotches, redness, spots, the edge of a flush, the under-eye's shade, the edge of any product | **smooth it**. This is the band of "even skin". Colour homogeneity of the cheek predicts perceived age (r = -0.45), health and attractiveness (r > 0.40); haemoglobin and melanin homogeneity track it (r = 0.92 and 0.68) (Matts, Fink, Grammer, Burquest 2007, J Am Acad Dermatol). |
| low | over 14 mm | the form's shading; the broad tone of a region (a flushed cheek, a cooler temple) | **follow it**. Contour and highlight deepen the form's own value field; blush adds chroma where blood already shows. Changing apparent size works through this band: makeup made the nose look smaller in the low-pass version only (d = 0.56; Jones et al. 2018). |

So "smoothing the fields" has a precise meaning: lower the **mid band** of both fields inside the skin, leave the
**high band**, and change the **low band** only along the form (never across it).

The second job of makeup is the contrast at the features, which pulls the other way (it sharpens):

- Women's faces have more luminance contrast between eyes, lips and skin than men's; cosmetics exaggerate it (Russell
  2009, Perception 38:1211).
- Contrast falls with age (brow L* r = -0.50, eye a* r = -0.32, mouth a* r = -0.29), and raising it makes a face look
  younger, chosen in 93% of trials (Porcheron, Mauger, Russell 2013, PLoS ONE 8:e57985). Contrast is Michelson,
  (skin - feature) / (skin + feature), per CIELAB channel.
- Real makeup on 44 women raised eye contrast in L*, a* and b* (d = 1.46, 2.09, 1.99) and lip contrast (d = 0.32 to 0.86),
  mostly by darkening the lid (upper-eye L 121.8 to 106.8 on a 0-255 scale) (Jones, Russell, Ward 2015, Evol Psychol
  13:210).
- Makeup on the eyes, brows and lips alone, with the skin untouched, made people rate the skin as more even (Batres et al.
  2022, Vision Research). Feature contrast and skin smoothing work together: one is the edge the eye goes to, the other
  is the quiet field around it.

What the products are, in field terms:

| Product | Field | Band | Rule (source) |
| --- | --- | --- | --- |
| Foundation | value and tone | mid (some low) | Matched to the skin's mean; lowers the spread (Blaksley et al. 2024, Front Chem 12:1400796, measure coverage as the rise in spectral homogeneity across a region, and colour change as a separate shift). |
| Concealer | value | mid, local | Lifts a local shade (under-eye, a spot) to the level of its surroundings, not above. |
| Corrector | tone | mid, local | The complement of the local cast: peach or orange on blue-violet under-eye shade, green on redness (colour-wheel rule in every artist's guide; e.g. the corrective-makeup chapter on Plastic Surgery Key). The under-eye's measured casts: constitutional type dL* 3.75 darker than the mid-cheek, vascular type da* 4.89, shadow type da* 3.30 (Lim et al. 2021, Ann Dermatol 33:393, chromameter, bare skin). |
| Contour | value (tone follows) | low | Where the shadows of the bone fall: under the cheekbone from the ear toward the mouth corner, temples, jaw, sides of the nose; cool or neutral, a few shades darker; blended so no edge shows (Kevyn Aucoin Beauty, "How to apply contour"). |
| Highlight | value | low | The planes that face the light: top of the cheekbone, bridge, centre forehead, chin. |
| Blush | tone | low | Where blood already flushes (the apple), blended up and out along the cheekbone (the normal-aware blush, PR #122). |
| Eye and lip colour | both | mid edge at the feature | Raise feature contrast (Russell, Porcheron, Jones above). |

## 2. The gauge

`tools/gauges/face/tone_field_shots.cjs` takes three shots of one face from one camera (hair hidden, the creator's own
light), and `tools/gauges/face/value_tone_field.py` subtracts them:

- **flat**: one skin albedo, no flush, no under-eye shade, no blotch, no texture, no makeup. Its L* is the **form field**.
- **bare**: the face's own skin, makeup off. bare - flat is the **skin field**.
- **made**: the preset. made - bare is the **makeup field**.

Per view and region (infraorbital, cheek, nose, forehead, perioral, chin; unit: pupil distance = 63 mm) it reports:
evenness (mid-band RMS of L*, a*, b*), texture (high-band RMS), the under-eye's offset from the cheek (as Lim 2021),
and three numbers for whether the makeup is aware of the form:

- **agree**: correlation of the makeup's value change with the form's local residual. Above 0 the makeup darkens where
  the light already falls off and lightens where it peaks.
- **iso**: whether the makeup's edges run along the shading's isophotes (1) or across them (0); 0.5 is unrelated.
- **step**: the makeup's steepest value edge (p99, L* per mm) over the form's own p95 gradient. Above 1 the makeup draws
  a harder edge than any turn of the form.

Timings: the shots take about 55 s per face (19 s of it the page load), cached per face on the page's mtime; the gauge
takes 1.5 s per view, cached per view on the shots' mtimes.

## 3. The current Warden (the accepted solved and carved head, 2026-12-18)

John asked for the study to run on the Warden that is being built now. That is the solved, carved head with the brow
fixes and lid texture, as the face thread's working page (`/mnt/project-files/makeup-fields/warden-current.html`, the
same head as `apply-solved-head.py` with `eye-seating/bake/mould_geo_final.json` on PR #136's page). It is not on
main. Sheets: `makeup-fields-data/current-warden-*.png`. Everything in `/mnt/project-files/makeup-fields/current-warden/`.

| Current Warden | agree | iso | step | makeup dL* range |
| --- | --- | --- | --- | --- |
| preset, front | **-0.26** | 0.43 | x0.35 | -1.3 to +0.5 |
| preset, q34 | +0.80 | 0.42 | x0.37 | |
| preset, side | -0.28 | 0.38 | x0.23 | |
| slider max, front | +0.28 | 0.61 | x0.93 | -3.5 to +2.9 |
| slider max, q34 | +0.36 | 0.49 | x0.71 | |
| slider max, side | +0.20 | 0.40 | x0.62 | |
| EXPERIMENTAL prototype, front | **+0.75** | 0.66 | x1.05 | -3.9 to +3.2 |

The skin field is unchanged from the old head: dL* -6.6, da* +10.6, iso 0.62 (the paint did not move with the
carving). The under-eye still sits 3.4 L* lighter than the cheek and 2.1 a* less red when bare. The prototype's
concealer and corrector bring the a* gap to -0.65.

**The one new finding: the carving turned the preset's front-view agreement negative.** It was +0.23 on main's head and
is -0.26 on the solved head. The makeup did not change. The form under it did: the contour and highlight are painted at
fixed places in the face texture, and the carved cheekbones and jaw now turn the light somewhere else. This is the
strongest argument for proposal point 3 below. Makeup must take its weights from the head's own geometry, or every
reshaping of the face leaves it behind. The prototype, which reads the form, still scores +0.75 on the new head.

## 3b. Earlier faces (main's head, 2026-12-18)

Warden, Rogue and Ranger at their presets ("made") and with blush 1.4, contour 1.2, highlight 1.2 ("heavy"). Sheets in
`makeup-fields-data/` and `/mnt/project-files/makeup-fields/`.

| Face, layer | agree (front) | iso | step | under-eye minus cheek, L* / a* (bare) |
| --- | --- | --- | --- | --- |
| Warden made | +0.23 | 0.55 | x0.83 | +3.4 / -2.0 |
| Warden heavy | +0.43 | 0.61 | x1.06 | |
| Rogue made | +0.24 | 0.65 | x2.73 | +4.5 / -2.1 |
| Rogue heavy | +0.26 | 0.63 | x2.81 | |
| Ranger made | +0.04 | 0.64 | x1.61 | +2.6 / -1.1 |
| Ranger heavy | +0.35 | 0.59 | x1.79 | |

Side view, preset: agree -0.33 (Warden), +0.40 (Rogue), -0.87 (Ranger).

Findings:

1. **The makeup barely knows the form.** Agreement is +0.04 to +0.24 at the presets, and iso sits near 0.6 (0.5 is
   unrelated). The contour and highlight are separable Gaussians on the flat front projection of the face texture,
   scaled by a cylinder guess at the facing (`paintFace`, the `cline`, `jaw`, `nose` and `gH*` terms), the same fault
   the blush had before PR #122.
2. **In profile the contour fights the form.** On the Warden's side view the contour is a level band from the cheek to the
   ear at one texture height (`warden-fields-side.png`), and agreement turns negative (-0.33 Warden, -0.87 Ranger). The
   front view hides it, as CLAUDE.md warns.
3. **The largest non-form field is the skin's own flush, not the makeup.** On the Warden the skin field runs dL* -6.6 and
   da* +10.6, a horizontal band across both cheeks and the nose (`warden-fields-front.png`, top middle and right); the
   whole preset makeup layer moves L* only -1.6 to +0.5. The skin field's own iso is 0.60 on all three faces: the flush,
   the under-eye shade and the nose's redness are drawn in the same flat texture Gaussians, not along the form.
4. **The under-eye is lighter than the cheek, and cooler.** Bare, the infraorbital zone is 2.6 to 4.5 L* lighter than the
   mid-cheek and 1.1 to 2.1 a* less red. Real bare skin goes the other way in value (Lim 2021: 3.75 L* darker in the
   commonest type). Part of it is the light (the flat layer alone gives +1.6 to +4.1), part is the cheek flush sitting
   right under the zone. A concealer has nothing to lift here; the tone gap (the cooler under-eye against a flushed
   cheek) is the corrector's job.
5. **The hard makeup edges are at the eyes.** The steepest 1% of every face's makeup gradient sits between the brow and
   the lid and at the outer corner (eyeshadow and liner), 1.6 to 2.8 times steeper than any turn of the form on Rogue
   and Ranger. That is for the eyeshadow placement study, not the skin.
6. **There is no base layer.** The creator has blush, contour, highlight, eyes and lips, but no foundation, concealer or
   corrector, so nothing in the makeup smooths the mid band: the preset makeup leaves evenness where it was or worse
   (Warden a* 0.36 to 0.37, Rogue L* 0.89 to 1.04).

## 4. Prototype: field-aware base and sculpt (EXPERIMENTAL, image space)

`tools/gauges/face/makeup_field_proto.py` applies, to the shots only:

1. **Foundation**, coverage 0.6: the skin field keeps its mean, its low and mid bands scale by 0.4, its high band by 0.85.
2. **Concealer and corrector**, 0.8, in a soft infraorbital zone: the zone's remaining skin field is pulled to its 12 mm
   neighbourhood. In value only upward (a concealer lifts to its surroundings, never above); in a* and b* both ways, so
   the corrector's colour is the complement of the zone's own measured cast, not a fixed peach.
3. **Contour and highlight as a gain on the form's own field**: R = L_form at 4 mm minus L_form at 16 mm. In contour
   zones dL = R where R < 0; in highlight zones dL = 0.6 R where R > 0. The contour's a* and b* move along the
   form's own shade direction, regressed on the flat layer: da*/dL* -0.09 to -0.16 and db*/dL* -0.09 to -0.19 under the
   creator's light. That is the "cool or neutral, a few shades darker" rule, measured instead of guessed. Contour
   reaches -4.4 to -4.9 L*, highlight +2.0 to +2.4.

The preset's own makeup stays on top. Result (`compare-front.png`, zones in `proto-zones.png`):

| Face | agree, preset to proto | under-eye minus cheek a*, bare to proto |
| --- | --- | --- |
| Warden | +0.23 to +0.72 | -2.0 to -0.6 |
| Rogue | +0.24 to +0.65 | -2.1 to -1.2 |
| Ranger | +0.04 to +0.77 | -1.1 to -0.4 |

Limits of the prototype: it works in one view, on the creator's light. Its form field includes cast shadows, so where a
contour zone meets one (under the jaw) it hardens the shadow's line; the neck is left out for that reason. Mid-band
evenness overall barely moves (Warden a* 0.36 to 0.35), because the creator's skin has little mid-band blotch to begin
with: most of its unevenness is the low-band flush stripe, which a foundation at 0.6 only partly covers. The mask
follows the skin's chromaticity and can miss the turned-away edge of the face.

## 5. Proposal for the Face Creator (for John to read before any change)

1. **Split the skin field from the base colour in `paintFace`.** Accumulate the flush, under-eye shade, nose redness,
   drift and blotch into their own buffer (in L*a*b*, or better as Tsumura's melanin and haemoglobin densities), so a
   base layer can act on it by band.
2. **Add a base layer before the blush**: foundation (coverage), concealer and corrector, as in section 4 but in the face
   texture's uv. The bands are blurs on the texture at its known pixels per mm. Sliders: coverage, concealer, and
   "corrector" on or off (its colour comes from the field).
3. **Take the form field from the geometry, not the render.** Rasterise into uv a view-independent form field: N.L for
   a canonical key light (the creator's key, above and in front) times ambient occlusion. The normal-aware blush already
   rasterises the head's normals into uv, so reuse that. Band-pass it (4 to 16 mm) for R. Then a contour follows the
   bone in every view, and cast shadows never enter it.
4. **Contour and highlight become gains on R inside soft zones** placed from landmarks (tragus to mouth corner under
   the zygoma, temples, mandible, the nose's side walls; zygoma top, dorsum, glabella-to-forehead centre, mental
   protuberance), with the shade direction for the contour's colour.
5. **Redraw the flush and the under-eye shade with the blush's form-following weight** (the spherical Gaussian lobe of
   PR #122), so the skin field stops being a level band across the face (skin iso 0.60 now).
6. **Acceptance numbers for any makeup change**, from this gauge in front, q34 and side: agree at least +0.5 in front and
   above 0 in q34 and side; iso at least 0.65; step at most 1.0 on the skin (eye liner excepted); under-eye minus cheek
   within 1.5 L* and 1 a* after concealer; high-band texture kept within 10% of bare. These thresholds are experimental:
   set from this study's spread, not from a published standard.

Next steps once John has read it: feature contrast (Michelson per channel, as Porcheron 2013) for eyes and lips in the
gauge, so smoothing the skin is checked against keeping the features' contrast; and a real-skin reference photo
measured with the same bands, to set how much mid-band variation a believable face keeps.

## 6. Eyeliner and the lid (John 2026-12-18: "Read on eyeliner how they respect the eyelid")

What artists and the eye literature say:

- **It sits in the lash roots, not on the lid.** Artists draw "as close to the root of the lashes as possible" and
  tightline by pushing pencil between the lashes on the margin's front edge (Charlotte Tilbury, "Eyeliner for hooded
  eyes"; mindbodygreen's artist round-up). The lid margin from front to back is skin and lash roots, then the meibomian
  gland orifices, then the mucocutaneous junction and the wet lid wiper (AAO; Zhou and Robertson 2018, IOVS 59:4249).
  Liner on the inner lash line (the waterline, behind the lashes) gets into the tear film faster and more than liner at
  the outer or mid lash line (Goto et al., 75 people, in Wang and Craig 2018, Clin Optom 10:33). So a liner ends at the
  lashes' front row, and the wet line behind it stays its own pink colour.
- **It follows the lash line's curve, and it is drawn with the eye open.** Pulling the lid or closing the eye moves the
  line onto skin that folds away; on a hooded lid the line is kept thin so the fold does not swallow it, and the wing is
  mapped over the fold with the eye open (Tilbury; Emily Rudman in mindbodygreen).
- **Its width runs thin to thick, inner to outer.** The wing continues the lower lash line's slope up toward the tail of
  the brow, and it tapers to its thinnest at the tip (Tilbury).
- **Its value is a gradient, not a slab.** It is darkest at the roots, where it merges with the lashes. Above that it
  is either a crisp liquid edge or smudged upward (kohl, gel), and the lower line is kept soft and often partial.
- **Its job is feature contrast.** Eye makeup raised the eyes' L* contrast with d = 1.46 (Jones, Russell, Ward 2015).

How the Face Creator's liner compares (`paintFace`, `P.liner`, `P.wing`; off on the Warden since 2026-12-12):

| Rule | Creator now |
| --- | --- |
| In the lash roots, under the lashes | A band from 0.004 eye units below the lid's top edge upward onto the lid skin, so it lies on the skin above the roots. This is the "flat band under the lashes reads as a hole" John rejected. |
| Follows the lid in 3D, eye open | Drawn on the flat 2D eye canvas along `lidTop(u)`, so it does not foreshorten where the lid turns at the corners, or on the far eye in 3/4. |
| Width thin to thick inner to outer | Yes: 0.8 mm inner third to 2.4 mm outer at liner 1 (matches). |
| Wing on the lower lash line's slope, toward the brow tail | A fixed 0.42 rad (24 degree) wing, not taken from the lower lid or the brow. |
| Darkest at the roots, softening upward | One flat tone at alpha 0.92, with a 2 px blur on the whole canvas. That is a hard slab, step far above 1 in section 2's terms. |

Proposal (no change until John says): draw the liner on the solved lid's own lash line (the `lidLines` the solved page
already finds), with its value falling off across the margin from the roots upward (a field across the lid, not a
band). Leave the wet line behind the lashes uncoloured, so the lashes' root shade carries the edge. Take the wing's angle
from the lower lash line's outer slope, aimed at the brow tail. Then gauge it with section 2's step and iso numbers in
front, 3/4 and side.


**Built (John 2026-12-18: "Yes"), EXPERIMENTAL: `tools/face-creator/apply-lid-liner.py`**, applied to the current Warden
page (`/mnt/project-files/makeup-fields/lid-liner/warden-lid-liner.html`). On that page the liner was already laid on
the solved lid's skin per vertex, not painted from the front. The table above describes main's painted liner. Three
faults were left, and each is fixed:

- **It hardly showed.** Painted bright green with the lashes off, it lay in patches along the rim
  (`lid-liner/liner-footprint-green.png` is after the fix). It kept only points past the lash line in the margin's own
  direction, which points forward, so the lid's front failed the test. Now the test is the height up the lid. Points
  below the lash line, or more than 0.6 mm back on the shelf, take none, so the wet line stays bare.
- **Its value was a slab.** Now a 0.35 mm full-strength core in the roots, then (1 - s)^2 to the width, with a
  softness slider (0 crisp, 1 smudged to 1.6 times the width). Widths are unchanged.
- **The wing slider did nothing on this page.** Now the wing runs along the lower lash line's outer-half chord from the
  outer corner, 7 mm x wing, its lower edge on that line, tapering from the corner's width to 0.15 mm.

Before and after, front, 3/4 and side: `makeup-fields-data/lid-liner-grid.png`. The Warden's preset keeps liner 0 (John
2026-12-12), so this only changes the liner when it is turned on.

## 7. The Warden at the high blush range (2026-12-18)

The current Warden at blush 0.7, 1.0 and 1.4, each compared with blush 0. Her flush and the rest of her makeup are the
same in all four. Maps: `makeup-fields-data/blush-front.png`. All views are in
`/mnt/project-files/makeup-fields/blush-range/`.

| Blush | peak a* | L* at the footprint (p5) | L* per a* | footprint | share inside the artist zone |
| --- | --- | --- | --- | --- | --- |
| 0.7 | +2.9 | -2.1 | -0.68 | 511 mm2 | 0.88 |
| 1.0 | +4.1 | -2.8 | -0.68 | 968 mm2 | 0.69 |
| 1.4 | +5.7 | -3.8 | -0.68 | 1428 mm2 | 0.58 |

The artist zone is approximate: the apple, swept up and out along the cheekbone toward the temple, kept outside the
mid-pupil line and above the nose's base (Kevyn Aucoin Beauty; Charlotte Tilbury).

- **Every unit of colour costs 0.68 L\*.** The blush tone `#e08a84` is far darker than her skin `#efcfb9`, and the
  Beer-Lambert mix darkens as it reddens. At 1.4 it takes L\* down 3.8 for a\* +5.7, so it reads as a shade on the
  cheek, not a tint. A fair-skin blush should cost close to nothing in value.
- **It grows as concentric ovals, not up and out.** As the slider rises the footprint widens evenly, toward the lower lid
  and the nose as much as toward the temple, so the share inside the zone falls from 0.88 to 0.58.
- **It puts as much colour in the lights as in the half-tones.** a\* by the form's value in thirds at 1.4, darkest to
  lightest: 3.06, 3.65, 3.67.

EXPERIMENTAL, image space (`blush-equal-value.png`): the same a\* peak at equal value (L\* -0.1 per a\*), weighted to the
zone and a little richer in the half-tones. On the Face Creator this means a blush tone matched to the skin's value, a
footprint that stretches along the cheekbone as the slider rises, and the lobe weighted toward the turning planes.

## 8. The upper lip, and the tension between the lips (2026-12-18)

John: "Fix what's wrong with the upper lips, explain how makeup solves that tension between top and bottom". Current
Warden, close-ups in front, 3/4 and side: `makeup-fields-data/lips-grid.png`. Everything is in
`/mnt/project-files/makeup-fields/lips/`, including the fixed page `warden-lips.html`.

**What was wrong: a torn seam (geometry).** Section cuts (`lip-seam-cuts-before.png`, `-after.png`): the solved head's
lips are one closed surface. The upper lip comes down to a knife edge at the stomion, and the triangle row along that
edge is folded. In every view it showed as torn notches along the upper lip's lower contour. The p95 spread of the
normals round a vertex in that band was 112 degrees, against 9 for the rest of the lip. Fixed with
`tools/face-creator/fair-lip-seam.py`: Taubin smoothing (Taubin 1995), weighted to the seam band only. The p95 spread is
now 50 degrees, the notches are gone, and the median move is 0.03 mm (at most 1.2 mm). The 3D cause is upstream in the
face solve's re-cut of the mouth, so the face thread has been told.

**The tension: the light splits the lips, and dark lipstick doubles it.** The upper lip faces down, out of the key light.
The lower lip faces up into it.

| Front, upper minus lower lip | dL* | da* |
| --- | --- | --- |
| bare | -5.0 | +2.0 |
| her lipstick (#6e2438 at 0.85), before | -9.7 | +4.5 |
| her lipstick, balanced (`apply-lip-balance.py`) | -5.1 | +6.6 |

A dark pigment takes away the light that scatters through the lip and fills its shaded side, so the shaded upper lip
falls further than the lit lower one. The film alone doubles the split, and the upper lip reads as a dark band over a
lit pillow.

How makeup solves it (the lip contour): **lighter in the centre of both lips, deeper at the outer corners and the
outline** (Charlotte Tilbury, "How to lip contour"). For a heavy lower lip, **line the top lip just above its natural
line and put highlighter on the Cupid's bow to add light and size to the top lip** (Butterfield, in ipsy's "Lip
shapes"). The pigment does the opposite of the light: it lifts the shaded upper lip's centre and deepens the corners,
so the two lips read as one rounded shape, and the value step at the mouth is the lip's contrast with the skin (Jones
2015), not a step between the lips.

`apply-lip-balance.py` (EXPERIMENTAL): under the lipstick only 35 % of the lip's own paint variation shows through (an
opaque film). The film is lifted in the centre of the upper lip (x 1.45) and the lower (x 1.12), and deepened 15 % at
the outer corners. The upper-to-lower split goes back to the bare lips' -5.1. Its cost is that the upper lip is now
+6.6 a* redder than the lower, because lightening a deep wine raises its chroma. A small step in the lift's
saturation would fix it, if John wants the tone matched as well as the value. Lip contrast with the skin stays high
(0.231 against 0.259), so the makeup's purpose at the mouth is kept.

Not changed: the upper lip in profile is a thin, upturned sliver. That is the solved head's shape, for the face thread.

## Run

```
node tools/gauges/face/tone_field_shots.cjs tools/face-creator/face-creator.html SHOTS Warden,Rogue,Ranger "" '{"heavy":{"blush":1.4,"contour":1.2,"highlight":1.2}}'
python3 tools/gauges/face/value_tone_field.py SHOTS/Warden OUT/Warden-made --made made
python3 tools/gauges/face/makeup_field_proto.py SHOTS/Warden          # EXPERIMENTAL
python3 tools/gauges/face/value_tone_field.py SHOTS/Warden OUT/Warden-proto --made proto --views front
```
