# Eye shape: the opening, the lids and the ball

Eye shape thread, 2026-12-01. Geometry only (lids, canthi, crease, the ball in the socket); the sclera's texture is
another thread's. Gauges: `tools/gauges/face/eye_measure.cjs` (numbers) and `tools/gauges/face/eye_views.cjs` (close
clay views from fixed cameras on the eyeball). Images: `/mnt/project-files/eye-shape/`.

## 1. The head measured first

The creator's head is 8.6 units chin to crown, taken as 219 mm (`ORBIT_LIFE.head_h`), so 1 mm = 0.0393 units. The eye
is derived from it in `orbitSpec`: ball 24.0 mm (`globe_r` 12), cornea 11.7 mm across, the pupils `eyeSpacing` x head
apart (Ranger 61.3 mm), the inner corner a quarter of the IPD in from the pupil, the outer corner 1.1 ball radii out,
the crease 8 mm over the margin. The opening's outline is the creator's own almond (`lidCurve`), set on that frame.

## 2. Norms (adult women where given)

| Measure | Norm used | Sources |
| --- | --- | --- |
| Fissure width (en-ex) | 27.5 +/- 2.5 mm | 25.1 photo (Rana 2023, PMC10371930; van den Bosch 1999, Br J Ophthalmol 83:347); 26.0 3dMD (Jayaratne 2013, PMC3730197); 29.6 photo (PMC3482776); 30-31 (Entokey, Anatomy of the Eyelids). The spread follows method and population. |
| Fissure height at the pupil | 9.5 +/- 1.3 mm | 8.5 (Rana 2023); 10.6 young women (Vaca 2021, PMC8830303); 8-10 (Entokey) |
| MRD1 / MRD2 | 4.0 +/- 0.8 / 5.4 +/- 1.0 mm | Rana 2023 3.6 / 5.0; Vaca 2021 4.54 / 5.93; StatPearls MRD1 4 |
| Inner / outer intercanthal | 32.9 +/- 3.4 / 86 +/- 4.5 mm | Rana 2023 32.9 / 82.9; Jayaratne 2013 ex-ex 88.4 |
| Outer corner above inner | 2.0 +/- 1.3 mm (about 4-5 deg) | Vaca 2021 2.55; van den Bosch 1999 1.9; White 4.6 deg (Hanada, cited in PMC3482776) |
| Upper lid's peak across the pupil | 0.25 +/- 0.73 mm lateral | Vaca 2021 (12 young women) |
| Upper lid crease over the margin | 8.0 +/- 2.2 mm | PMC5586704 women 7.98 |
| Lid margin thickness | 2.0 mm | Entokey ("the margin of each eyelid is about 2 mm thick") |
| Lids on the ball | apposed; the margin's front edge rounded, its back edge sharp on the ball | Gray's Anatomy (via Wikipedia, Canthi: "the eyelids here lie in close contact with the bulb") |

## 3. Gaps found (before), Ranger

The outline was in range: fissure 28.5 mm, height 10.0, MRD1 4.5, MRD2 5.5, en-en 30.7, ex-ex 87.7, outer corner 2.4 mm
up (4.9 deg), crease 8.0. Two gaps:

1. **The margin was a wall along the camera axis.** The lash line sat at the same front-view point as the wet line,
   only further forward, so the margin had no width from the front (0.0 mm) and was 2.7 to 2.8 mm deep, 5.3 mm at the
   inner corner's upper lid. In profile and from below the lid ended in a thin forward beak: the skin above sloped back
   over the ball and the margin ran straight back, so the lids read as paper flaps.
2. **The upper lid's peak sits 2.1 mm nasal of the pupil** (Warden 2.5), against Vaca 2021's 0.25 mm lateral, 3 sd
   off. Not changed (section 5).

## 4. Change: the margin as a strip square to the ball (`apply-lid-margin.py`)

The wet line stays where the creator's almond puts it (the white's outline, the edge the earlier photo trace matched).
The lash line is the wet line pushed out along the ball's normal by the margin's thickness, so the margin is a 2 mm
strip square to the ball, as the lid lies on it. Its front lip is rounded (a bulge of 0.3 of the thickness, heaviest a
third of the way in), its back edge sharp on the ball. `margin_t` 1.8 -> 2.0 mm (Entokey). Two fixes inside the round,
both logged as a rejection (291): the raw normal threw the lash line out in a notch where the ball meets the socket's
tissue (the bed's slope jumps from 1.7 to 0.45), so the normal is taken from the soft bed over 1 mm and averaged along
the margin over about 2 mm each way; and the outer corner showed a tab, so the thickness tapers to a fifth at the
corners, where the two margins meet in the commissure.

| Ranger | Before | After | Norm |
| --- | --- | --- | --- |
| Margin thickness, upper / lower | 2.72 / 2.82 mm | 2.00 / 2.00 | 2.0 |
| Margin seen from the front, upper / lower (mid-pupil) | 0.00 / 0.00 mm | 0.95 / 1.14 | about 1 (2 mm x sine of the ball's slope) |
| Margin thickness 12 mm nasal, upper / lower | 5.3 / 3.6 mm | 2.0 / 2.0 | 2.0 |
| Outline (fissure, height, MRD1, MRD2, canthi) | unchanged | unchanged | |

Warden and Sorceress: margins 2.00 / 2.00 after. Clay before and after on fixed cameras:
`ranger-eye-before-after.png` (one eye close: front, 3/4, profile, below, above) and `ranger-head-before-after.png`.

Blender: mirrored in `blender/shared/orbit.py` (`carve`), checked headless on a test head (margin median 2.00 mm, 0.4 at
the corners).

## 5. Open, not changed

- **Upper lid peak** (2.1 mm nasal against 0.25 lateral). The one source is a small study (12 women); the classical
  teaching puts the peak just nasal of the pupil. Changing it moves `peakPos` in every preset, a design choice.
- **Outer corner depth.** The outer canthus measures 9.0 mm behind the corneal apex and the inner one 10.2, so the outer
  sits in front of the inner. Anatomically the outer corner should be the deeper one (the lateral orbital rim lies
  12-21 mm behind the cornea, EyeWiki, Hertel; the lateral retinaculum inserts 8 mm behind the rim, plasticsurgerykey;
  the inner canthal tendon holds to the anterior lacrimal crest), but no source with a measured canthus depth was
  reachable (the 3D studies, PRS Global Open 2019 and others, were behind errors). Next step: a profile reference
  photo measured with refmeasure, then the socket's tissue profile (`orbitProfile`) set from it. EXPERIMENTAL until
  then.
- **Sorceress**: aperture 7.7 mm and MRD1 3.0 (1.3-1.4 sd low), lower lid's low point 4 mm nasal, outer corner 3.7 mm
  up: her hooded, lifted design, flagged only.
- **For the texture thread**: the liner and lashes are painted along the almond (the wet line); with the margin now
  about 1 mm wide in the front view, they fall on the margin's band rather than outside it.

## 6. The lid curves: one smooth bend per lid (drawn, previewed on the clay; not yet in the creator)

John, 2026-12-01: "Draw some more beautiful curves on eye shapes." Tools: `tools/face-creator/eye-curves/`
(`lidcurve.py`, `curves_sheet.py`, `variants.json`). Sheet: `/mnt/project-files/eye-shape/eye-curves-sheet.png`.

**What reads as a beautiful eye line.**

- The upper lid's high point and the lower lid's low point are shifted in opposite directions, the top toward the nose
  and the bottom toward the ear: "Its top and bottom points are not on the same vertical line but shifted off-center in
  opposite directions", the top point "one third the distance from the eye's medial corner", the bottom "two-thirds"
  (Life Drawing Academy, How to draw eyes). "The eyes are not shaped like footballs or almonds" (Vitruvian Studio, How
  to draw better eyes). The upper lid is the rounder one and the lower lid "pulls relatively straight across" (same).
- Measured, real eyes sit between that ideal and the middle: the lash line's peak 0.25 mm lateral of the pupil in 12
  young women (Vaca 2021). The variants put the peak at 0.36 to 0.41 of the width and the low at 0.58 to 0.62, a
  stylization toward the drawing rule, and hold MRD1 and MRD2 inside the female norms (section 2).
- A line reads smooth when its curvature changes smoothly and has one maximum on each side of which it falls
  steadily: the "aesthetic curve" family of industrial design (Harada, Yoshimoto and Moriyama 1999) and the curvature
  plot check of CAGD (Farin, Curves and Surfaces for CAGD). Where curvature jumps, the eye sees a kink.

**What the creator draws now.** `lidCurve` builds each lid from a straight run and two cubic Hermite arcs. Measured
on the default: the upper peak at 0.48 of the width and the lower low at 0.52, nearly on one vertical (the football
shape the drawing books warn against), and curvature jumps of 0.028 /mm (upper, at the peak's join) and 0.058 /mm
(lower) where the arcs meet. Quintic (G2) joins on the same construction cut the jumps but not the shape: the arcs
still bend twice.

**The new construction (`lid3`).** Each lid's turning is laid out along its length as a beta distribution, so its
curvature is one smooth bump: it bends most in one place and eases off evenly either side, with no straight stretch
and no second bend. Both beta exponents are at least 2, so the curvature is zero at the corners and the corners
come to a point (the canthi are angles, Gray's: the lateral commissure "more acute than the medial"). Per lid the
turning and the bend's skew are solved so the extreme sits where asked and the lid crosses the pupil's vertical at the
asked MRD; "soft" sets how spread the bend is. The corner angles follow. Curvature jumps on every variant: 0.001 to
0.004 /mm (the sampling), against 0.028 and 0.058.

| Variant | Peak / low (of the width) | MRD1 / MRD2 mm | Outer corner above inner | Character |
| --- | --- | --- | --- | --- |
| Current | 0.48 / 0.52 | 4.0 / 5.2 | 2.6 | near-symmetric, kinks |
| Classic | 0.37 / 0.61 | 4.0 / 5.9 | 2.6 | the drawing rule, eased |
| Doe | 0.41 / 0.58 | 5.0 / 6.0 | 1.7 | round and open, bend spread |
| Lifted | 0.37 / 0.62 | 3.4 / 6.3 | 4.3 | outer corner up, long outer slope |
| Soft | 0.38 / 0.61 | 4.0 / 5.2 | 1.1 | level corners, gentle |
| Hooded | 0.36 / 0.61 | 3.0 / 6.1 | 2.9 | narrow, bend gathered |

(The sheet's MRDs come from the Ranger's frame, a = 14.26 mm, the pupil 1.05 mm lateral of the opening's centre.)
Kempa 2025 (2081 raters) found a raised outer corner lowered rated attractiveness and femininity, while Bashour and
Geist 2007 found an accentuated tilt preferred 93 % of the time; the Lifted variant (4.3 mm, 1.8 sd over the norm) is
there as a style, not as the target.

**Status: EXPERIMENTAL, drawn and previewed only.** The clay previews feed the tables into a patched copy of the page
(`window.__LIDTAB`, `eye_views.cjs` settings `__lidtab`). Putting `lid3` into the creator means a port of `lid3` to
`lidCurve` with new controls (peak and low place, MRD1, MRD2, softness per lid) in place of the five current ones.

**Correction.** The previews named above showed the plain Ranger: the creator's head cache is keyed on the
parameters, not on `window.__LIDTAB`, so setting the tables rebuilt nothing. `eye-curves/preview_page.py` now makes
the preview copy and adds the tables' id to the cache key, and `eye_views.cjs` sets that id. Previews from before this
fix are void.

## 7. The corners (the cusps)

**What the anatomy says.** The lateral canthus is "sharply peaked" and "more acute" than the medial, and it rests on
the globe (Plastic Surgery Key, Eyelid anatomy; Entokey, Embryology and anatomy of the eyelid; Wikipedia, Canthus,
after Gray's). The medial canthus is "slightly rounded" and "prolonged for a short distance toward the nose" round the
triangular lacus lacrimalis and the caruncle (same sources). The lateral canthus sits about 2 mm above the medial
(Plastic Surgery Key), 1.2 mm with a 4.1 ± 2.2° fissure tilt in 200 young women (Avance, Blepharoplasty). No source
gives apex angles or radii in numbers.

**The reference photo, measured** (refmeasure grids, scale from the iris: 11.7 mm = 320 px, 27.4 px/mm; fissure 28.1
mm). The angle between the lids 1.5 mm out from the tip: inner 95°, outer 101°; 3 mm out, the outer 105°. The outer
tip is a point within the photo's resolution (radius under 0.3 mm); the inner one is a soft U holding the caruncle.
This eye is wide open (height to width 0.46 against the Ranger's 0.33), which opens both angles, so the angles are not
targets; the radii are.

**The plain curves get the corners backwards.** The creator's lids, and `lid3`, meet at points with no rounding at
either corner, and the creator's inner corner is the sharper (60° against 69° outer). The anatomy wants the inner
corner rounded and the outer sharp.

**The construction (`eye-curves/cusp.py`).** Each corner is a quintic blend between the two lids that leaves each lid
in the lid's own direction with no curvature (G2, so no jump in the curvature comb, which a circle fillet would leave);
its setback is solved so the tightest radius in the blend is the asked one: inner 1.0 mm (the floor for a corner that
holds the lacus and caruncle), outer 0.4 mm (bounded below by the margin, about 2 mm thick, tapered to 0.2 of that at
the corners). The lids are then re-solved a little longer so the rounded tips sit on the measured corners: the
fissure keeps its width, to 0.01 mm.

| Variant | Inner corner, plain → cusps | Outer corner, plain → cusps |
| --- | --- | --- |
| Current | 60° → 119° | 69° → 83° |
| Classic | 77° → 110° | 69° → 84° |
| Doe | 75° → 110° | 67° → 83° |
| Lifted | 81° → 110° | 75° → 87° |
| Soft | 70° → 114° | 58° → 77° |
| Hooded | 70° → 113° | 65° → 81° |

(Angles 1.5 mm out from the tip; the rounded inner tip opens the inner reading, as on the photo.) Every variant now
has the inner corner rounder and wider than the outer, as the anatomy says. Sheet: `python3
tools/face-creator/eye-curves/cusp_sheet.py OUT.png`.

**In the creator (applied, `apply-canthus-cusps.py`).** Measured first on the carved socket (the wet ring of the live
Ranger, front view): `orbitCarve` smoothed the wet line's corners with 40 Laplacian passes, which rounded both corners
alike (about 0.6 mm) and stopped the wet line 0.74 mm short of the outer corner and 0.61 mm short of the inner. That
was the blunt outer corner in the clay, whatever curve was drawn. The smoothing is gone; `orbitWetLine` builds the
wet line with the cusps above (inner tip radius 1.0 mm, outer 0.4 mm, `ORBIT_LIFE.canthus_r_med` and
`canthus_r_lat`), the lids stretched across with their heights kept so the tips land on the measured corners. After:
wet tips at 13.24 and -15.38 mm from the pupil against corners at 13.20 and -15.33 (the spokes' spacing). The gauge's
canthus depths move 0.3 mm back (lateral 8.97 to 9.31 mm behind the corneal apex, medial 10.17 to 10.45) because the
tips now reach round the ball. Blender: mirrored in `blender/shared/orbit.py` (`wet_line`), checked headless on the
test head (tips 13.30 and -15.39 against 13.20 and -15.33, margin median 2.00 mm).

**Open: the pocket beside the inner corner** (the sclera thread's sections, John's "not fitting properly"). The inner
canthus sits 3.3 mm nasal of the ball's edge, 2.3 mm in front of its centre, and the skin beside it climbs from 3 mm to
8 mm in front of the ball's centre within 0.9 mm sideways, then to 13.5 mm within 3 mm: a near-upright wall that
leaves a deep well in front of the caruncle. Diagnosed on 3/4 clay with the sclera thread's caruncle fix and these corners
together: the dark wedge is not skin standing off the ball but the lacus. The canthus is 15.3 mm from the pupil and the
ball's radius 12, so the inner 3.3 mm of the opening lies nasal of the ball, and the caruncle cone filled only its lower
part; above it the conjunctival floor faced away from the camera. In the eye the caruncle (3 mm broad, 5 mm high, Levy
2009) and the plica semilunaris fill the lacus between the lids. Fixed in the sclera thread (`apply-caruncle-wetline.py`,
PR #103): the caruncle, its 4 mm width including the plica, starts at `orbitWetLine`'s inner tip and takes its top and
bottom from the lids at each x; the wedge is gone in 3/4 clay. No separate plica fold in the conjunctiva: the
caruncle's width already carries it. No source with an endocanthion depth was reachable (3D Facial Normotypes 2026,
FaceBase norms: coordinates not published), so the canthus depth stays as built.

**Status:** the corner shapes are in the creator; the lid-curve variants of section 6 stay EXPERIMENTAL.


## 8. The lids hold the ball, and the inner corner's join (EXPERIMENTAL, round 2)

John: "Fix the eyelids deeper creases to hold the eyeballs in" and "Fix this ugly join" (the inner corner).

**Measured first** (the carved rings of the Ranger, radial height of the skin over the 12 mm ball). Upper lid, middle:
2.5 to 2.9 mm over the ball up to 4 mm above the wet line, then rising evenly, 6.7 mm off the ball at 8.9 mm: no
crease, the lid ramps straight into the face. Upper lid near the inner corner: 5.5 mm off the ball 3 mm above the wet
line, 13 mm off at 8.5 mm: the lid left the ball at once, so it did not hold the eye.

**The rule** (`apply-tarsal-apposition.py`): over the tarsal plate the lid lies on the ball (the lids apposed to the
globe, Gray's; Entokey), its thickness easing from the margin's 2 mm at the lash line to lid_t 1.4 mm, and the skin
leaves the ball only above the plate, over a 3.5 mm crease. Plate heights: upper 8 mm (the crease in women 7.98 +/- 2.2
mm, PMC5586704, on the plate's upper border), lower 4 mm (Entokey), each narrowing to the canthi as half an ellipse.
The step is held to at most 3 mm behind the face's own surface and fades out at the canthi. The cap, the crease width
and the plate shape along the lid are not from a source (no crease or sulcus depth in mm was reachable: Chen 2019 and
2022 give only ordinal crease levels): EXPERIMENTAL. Round 1 (2 mm crease, no cap) stepped in a serrated ridge and
knotted the inner corner; round 2 (3.5 mm, cap 3 mm, none at the canthi) is smooth in front and 3/4. The profile shows
the upper fold as a thin shelf: open.

**The join** (`apply-caruncle-reach.py`, run after the sclera thread's caruncle scripts). The caruncle's edge ran 0.8
to 1.2 of its width out from the inner tip, narrowest at the lids; the ball meets the lower lid 11.3 mm nasal of the
pupil, so the mound's lower corner stopped 0.8 mm short of the ball and left a notch. The plica lies on the globe
(Gray's), so its edge now reaches 0.5 mm onto the ball at every height. Seating the mound on the hard bed instead of
the soft one changed nothing measurable and was dropped.

Preview with all of it on the live creator: `/mnt/project-files/eye-shape/candidate/face-creator.html`.

## 9. Foundations from anatomy: what gives the eye its shape (audit and rebuild order)

John, 2 Dec: "Redo foundations for the eye. Read the actual anatomy what gives the eye shapes and figure out the proper
connection between eye socket eyelids and eyes so the join look correct." Sheet:
`/mnt/project-files/eye-shape/eye-foundation-audit.png`.

### The structures, outside in

| Structure | What it is | Numbers | Source |
| --- | --- | --- | --- |
| Orbital rim | The bony opening the eye sits in. Medial wall parallel to the sagittal plane, lateral wall 45 degrees to it; the lateral rim "is the least projected". | 40 mm wide, 35 mm high | Turvey and Golden 2012 (PMC3566239); Hu and Colley 2019 (PMC6486368); AO Surgery Reference |
| Globe in the orbit | Corneal apex ahead of the lateral rim (Hertel); upper rim ahead of the cornea. | apex to lateral rim 15.4 mm women, 16.5 men (normal 12-21); upper bony rim 8-10 mm ahead of the corneal plane | EyeWiki, Exophthalmometry; Pocketdentistry, Forehead, Eyebrows, and Eyes |
| Canthal tendons | The two anchors of both lids. Medial: mainly on the anterior lacrimal crest (the medial rim). Lateral: Whitnall's tubercle inside the lateral rim. | lateral 3-4 mm behind the rim (StatPearls; 1.5 mm to 1 cm in other sources) | StatPearls NBK537078; Turvey and Golden |
| Tarsal plates | The lids' stiff plates, slung between the tendons, riding the ball. Their free edges are the lid margins. | upper 10-12 mm high (10.1 Caucasian, 8.2 Japanese), lower up to 4 mm, both about 29 mm long, about 1 mm thick | StatPearls NBK482304, NBK537078 |
| Orbital septum and fat | A sheet from the rim (arcus marginalis) to the levator aponeurosis above the upper plate, and to the capsulopalpebral fascia just under the lower plate; fat behind it (2 pads upper, 3 lower). | no depth found | StatPearls NBK482304, NBK537078 |
| Crease | Where the levator's front fibres insert into the skin through the orbicularis. | 8-10 mm (Wolfort), 9-11 mm (Putterman); 1-3 mm in Asian lids | StatPearls NBK537078; Pocketdentistry |
| Skin | No fat under it, the thinnest on the body. | about 0.85 mm | StatPearls NBK537078 |
| Lashes | 2-3 rows on the margin's front edge. | about 100 upper, 50 lower (StatPearls); 7-8 mm and 5-6 mm long | StatPearls NBK482304; Wikipedia, Eyelash |

So the eye's shape is set by: the rim's shape and how far back the ball sits in it (deep-set or prominent), the two
anchors' heights (the tilt), how far the upper plate is drawn up (the opening), and how full the fat behind the septum
is (hooded, full or hollow lids).

### Audit of the live model (Warden, open 0.64)

| Check | Anatomy | Ours | |
| --- | --- | --- | --- |
| Brow over the eye centre | 17.5 mm (a 35 mm opening) | +18 to +22 mm | ok |
| Skin at the lateral rim behind the corneal apex | 15.4 mm | 15 mm at 20 mm lateral | ok |
| Slit length | 29 mm (plates) | 29.1 mm | ok |
| Upper margin over the pupil centre | 3.5-4 mm | 3.3 mm | ok |
| Corners in depth | inner forward of outer (inner on the medial rim, outer inside the set-back lateral rim) | inner 1.9 mm forward of the ball centre, outer 3.4 mm: reversed | wrong |
| Lid on the ball | 10 mm of plate | 4 mm through the pupil, none toward the nose | wrong |
| Skin above the plate | a sheet from the plate's edge to the rim | a Coons patch to a rectangular mesh block's border | wrong |
| Lid line | a sling between two anchors over the ball | a 2D outline projected on the ball, with depth patches at the corners | wrong |

Not found in any source reached: the medial canthus's depth behind the corneal apex, the superior sulcus's depth, the
canthal height difference, and lash curl angles. Anything built on those is EXPERIMENTAL.

### Rebuild order

1. The rim as a closed 3D curve from the head's measure (40 x 35 mm, medial side forward, lateral side set back by the
   Hertel distance).
2. The ball placed in it (apex 15.4 mm ahead of the lateral rim).
3. Two anchors: medial on the rim's medial edge, lateral 3-4 mm inside the lateral rim. Their heights set the tilt.
4. The plates slung between the anchors on the ball; their free edges are the margins; the opening draws the upper plate up.
5. The septum sheets from the plates' far edges to the rim curve; a fat fullness setting bulges or hollows them. Outside
   the rim the head's own surface is left alone.
6. Skin and fold over that, then the lashes on the margin.

Drafts from before this (lid loft, socket shade, grown lashes: `apply-lid-loft.py`, `apply-socket-shade.py`,
`apply-lash-strands.py`) stay on the branch, not live; steps 4 to 6 reuse them on the new base.
