# The Face Creator

`face-creator.html` is the live Face Creator as it stands in the project files (`face-creator/face-creator.html`),
snapshotted on 2026-11-21 with all of the recent face work in it. Open it in a browser; it loads three.js 0.160.0 from
jsdelivr. `main.js` is the same module body without the page's first part (imports, eye constants, sclera), the file
the `apply-*.py` scripts edit and the body viewer is rebuilt from.

What the snapshot holds, oldest first:

| Change | Where it came from | Re-apply |
| --- | --- | --- |
| Eye sockets carved into the head, a round eyeball set in each | eye sockets thread, PR #71 (`orbit.js`, `blender/shared/orbit.py`) | in the snapshot |
| Layered lips: smooth pink under layer, rougher top coat with lip lines | lips thread (`blender/base/female.py`, `skin_layers.py`) | `apply-lip-layers.py` |
| Nose rebuilt (hybrid head grid of 93k vertices, 300 columns round the head, nose u1, new lights) | nose thread | in the snapshot |
| Creamy eye whites | lips thread | `apply-sclera-milk.py` |
| Eye-white vessels rooted at the corners, five trunks fanned per corner | lips thread | `apply-sclera-veins.py` |
| Pores in the skin's layers: 64/cm2 at 0.16 mm2 (Flament 2015), per-colour diffuse normals, occlusion not paint | pores thread | `apply-pores.py` (on `face-creator.html` or `main.js`) |
| Face flow: the bridge's side walls run out into the cheeks and the inner corners (slope 2.0 to 1.2-1.28, crest wider at the radix, the upper wall turning back at 8 mm, not 5.5), and the bridge sinks into the glabella above the radix; tip, wings and nostrils unchanged | face flow thread (`docs/faces/face-flow.md`) | `apply-face-flow.py` |
| Brow arc: the brows thicker (10 mm at the head) and curved round the eye on Park 2017's heights (peak over the lateral limbus), the brow ridge following them, the socket carved under the arc inside the skin field so the nose's side wall runs on into it along the eye's curve | face flow thread (`docs/faces/face-flow.md` section 7) | `apply-brow-arc.py` |
| The standard sculpt is every face's base (2026-12-08): the head, nose, lips, eyes' openings and ears are the retopologized sculpt (`face-structure/warden-head.json`, `face-structure/scripts/retopo.py`); each face is the sculpt plus its sliders' change from the base (the plain creator head for its sliders minus the plain head for the base's, per grid vertex, smoothed over 2.5 cells; the sculpt's nose and eye pieces follow by a Poisson solve that meets the grid at the seam; the ears move whole with the head round their root). The defaults are the base's (the Warden's) values; every other face lists its old values in full, so it keeps its look | face sculpt thread, PR #112 | `apply-sculpt-study.py` (step 12 and 13) |
| Every face's eyes are the base's eyes under one smooth warp (2026-12-08, John: smooth deformations from the Warden with valid curves, no separate carving): a thin-plate spline in the front plane carries the Warden's lid line, measured on the sculpt (`face-structure/warden-eye-opening.json`, `scripts/eye_opening.py`: 18.2 mm wide, 25 points a lid), onto each face's own almond (orbitSpec's opening) and holds a ring 25 by 18 mm round it; skin, lids and lining go by that one map. It does not fold (least area factor 0.39) and the lid line turns 11 to 17 degrees per mm (the Warden's own: 15). The globe moves as the creator sets a globe (orbitSpec, from brow and cheek), the skin goes with it, and the old head's socket depth is left out of the head's change. The carved-socket path stays behind `CARVE` (off). Head tables in 0.002 mm steps | face sculpt thread, PR #112 | `apply-sculpt-study.py` (steps 13 to 15) |
| Lids seated on the creator's lid bed, the Warden on her own almond, and her jaw taper (2026-12-08, John: fit the eyeballs without the sockets deforming them; the Warden's cheek reads long): In the eye warp the skin's depth follows `orbitBed` at the source place and at the warped place (ball plus the sling to the corners), not the bare sphere clamped at half a radius, which sent the lid down the ball's side at the inner corner and left a pit beside the eyeball; past the ball's edge on the nose side the lining is lifted to the caruncle's floor. The Warden goes through the same warp onto her own almond (29.1 by 9.3 mm; the sculpt's opening was 18.2 mm against Farkas's 30.7 mm for women). `PRESET_FIX` (chinTaper 0.15) is what the preset's face changes on the base, as a shape key: the sculpt held its width 25 mm below the mouth (82.4 mm wide midway from mouth to chin, taper 0.739 of the width at the mouth) against the Ranger's 78.3 mm (0.701); now 78.5 mm (0.706). The target is the Ranger's ratio, an experimental value: no published norm for this index was found. Check with section cuts (horizontal through pupil and corner line, vertical at -9, -5, 0, +6 mm from the pupil). | face sculpt thread, PR #112 | `apply-sculpt-study.py` (step 14, `PRESET_FIX`) |
| Less pink at the inner eye corner, and blunter jaws (2026-12-08, John: the flesh part is too big; jaws too sharp on the Sorceress and Rogue, the Warden's base jaw less sharp): the waterline's wet pink paint is held to a 1 mm strip inside the opening line (`/*sculpt waterline*/`; margin 2 mm, Entokey; the 1 mm is EXPERIMENTAL). It had no far limit and covered the lining that shows beside the ball on the sculpt: pink at the Ranger's corner 26 to 17 mm2, the Rogue's 14 to 8 (`/tmp` gauge: pink pixels in the eye close-up, scaled by the pupils). The lining at the corner is seated behind the caruncle's sheet on both sides. Jaws: the edge gauge (coronal sections, turn over 10 mm) found every jaw edge soft, 17 to 29 mm radius; the sharpness is the narrow chin. Chin width 8 mm above its base: Warden 61.2 to 62.8 (`PRESET_FIX` chinTaper 0), Rogue 56.3 to 60.6, Sorceress 53.0 to 57.3 (presets: jawWidth, chinTaper 0.05); the Ranger's is 63.2. Open: the corner's opening is still wide on the Ranger (4 mm tall 3 mm from the tip), which is the almond's shape, not the paint. | face sculpt thread, PR #112 | `apply-sculpt-study.py`, `FACES` presets |
| The base head narrowed to published face widths, with a straight cheek and a jaw corner (2026-12-08, John: faces look too oval; chose to narrow the base): the base was 142 to 146 mm wide at the cheekbones on a face 112 mm tall (height over width 0.77, Farkas 0.86) and its outline turned in like an ellipse, 0 to 50 degrees with no straight part. Step 16 moves the head's sides in by one field (`face-structure/base-width.json`, made by `scripts/face_width.py` from the base's own outline): cheekbones 130.0 mm at 88 mm above the chin and jaw corner 94.5 mm at 30 mm (Farkas, women; the corner's height from a 25 degree mandibular plane, EXPERIMENTAL), a straight cheek between them, head breadth 144 mm. Nothing nearer the midline than 0.62 of the outline moves, so eyes, nose and mouth keep place and size. Measured after: Warden 130 mm, 92 mm, cheek slope near 17 degrees. `PRESET_FIX` is empty again (the Warden's chin taper is not needed on the new outline). Open: the Knight's beard does not follow the narrower cheek (gaps at the sideburns). | face sculpt thread, PR #112 | `apply-sculpt-study.py` (step 16, `WIDTH`) |
| The Warden's eyes lowered to every other face's level, the narrowing switched off (2026-12-08, John: likes the old cheeks; the Ranger looks more balanced because the eyes are lower): the long look was her eye lift, 0.183 against 0.11 on the other four, which put her pupils 1.9 mm higher over the same mouth (pupil to mouth 67.0 mm against 65.2). `PRESET_FIX` is now `{lift: 0.11}`, a shape key on the base, so her eyes go down through the same smooth eye warp; pupil to mouth is 65.2 mm on all five. Step 16 (`WIDTH`) stays in the script, off by default. Against research: the canon puts the eyes at half the head's height (111 mm above the chin here); hers were at 109.2 and are now at 107.3, so this follows John's eye, not the canon. | face sculpt thread, PR #112 | `apply-sculpt-study.py` (`PRESET_FIX`, `WIDTH`) |
| The Warden's eyes less slanted, and the brows ride on the eyes (2026-12-08, John: too slanted, try a different eye shape; eyebrows need to move with the eyes): her corner line was 5.6 degrees (Ranger 4.9, Rogue and Sorceress 7.4, Knight 2.3); `PRESET_FIX` sets tilt 0.08, 4.6 degrees, the white mean (Hanada et al., cited in PMC3482776), and the creator's drawn lids (lidTab '') in place of the traced Warden table, the Ranger's lid shape at her own opening. The brows were placed in the head's frame, so eye height and tilt left them behind; `/*sculpt brow follow*/` moves them with the change of lift and turns them with the change of tilt from the sculpt's own eye (0.183, 0.0975), so every face keeps the base's brow-to-eye gap. Every face's brows moved: down 1.9 mm where the eyes sit at 0.11, the Rogue's and Sorceress's tails up with their 7.4 degree eyes. | face sculpt thread, PR #112 | `apply-sculpt-study.py` (`PRESET_FIX`, `BROW_FOLLOW`) |
| The cheek's mass and the fold that bounds it, so the mouth sits in its triangle (2026-12-08, John, lines drawn from the nose wings past the mouth corners: model the proper cheek bones that create the triangle recesses): sections from above at 62, 52 and 42 mm over the chin showed one convex sweep from lip to cheek, 0 to 0.9 mm under the chord. Step 17 adds three forward forms on the base: the cheekbone's prominence where Wilkinson puts it (plumb from the outer eye corner, a third down, a little lateral: 46 mm out, 76 mm up, 2.0 mm), a fold from beside the nose wing (18, 66) past a point 8 mm outside the mouth corner (31, 41) to beside the chin (36, 28), 1.5 mm deep, wide toward the mouth and tight toward the cheek, and the cheek's edge rolling over it (1.5 mm, 6 mm outside). After: 1.0 mm under the chord at 62 mm and 2.1 mm at 52 mm. The depths are EXPERIMENTAL (no norm for the fold's depth in the young was found). | face sculpt thread, PR #112 | `apply-sculpt-study.py` (step 17, `CHEEK`, `CHEEK_FORM`) |
| The jaw rebuilt to a photo's measured outline, the nose and mouth sized to it (2026-12-08, John, with a reference photo: rebuild the facial shape from scratch, a shape more like this than our oval; rebuild all the features from the new shape): on one grid with pupils 62 mm apart the cheeks agreed (photo 126, ours 124 mm) but ours was 94 mm wide at mouth level against 117, and 72 against 102 at 18 mm under the mouth. Sections by depth showed why: the base head was a wedge, widest 55 mm out only 30 to 40 mm behind the cheek's front and back to the neck's 43 mm by the ear, with no jaw corner (the side view had no jaw line). Step 18 moves the sides out by one field over height and depth: full width held from the cheekbone down to a corner under the ear, an arch toward the chin, nothing under the jaw's lower edge, the chin 2 mm lower (42 to 44 mm, Farkas sto-gn). The front outline then lies within 2 mm of the photo's. Step 19 scales the nose wings 24 to 28 mm and the mouth 47.6 to 51 mm (Farkas al-al 31.4, ch-ch 50.2; the photo 28 and about 53). The Warden's lips to 1.0, brows thicker, flatter and longer, and the cheek roll off (it read as a jowl on the wider jaw). The arch's exponent and the edge's ease are EXPERIMENTAL (fitted to the photo). A first reading of a 36 mm chin was the render's frame cutting the chin off. Later the same day (John, circling both lower cheeks: this region is sculpted wrong): sections from above showed the widened side was a flat plane from 40 mm out to the jaw, meeting the front at a crease, its rise over the chord halved (10 to 5 mm). The field now swells the lower cheek forward by 0.25 of the row's widening (3.5 mm at most) between 30 mm out and the outline (one convex sweep, the ogee curve, Little 2000), the fold is shallowed to 0.4 mm, and step 19 lost a depth gate that cut its scaling off along a line. Then (John: her face looks fat now because of the sagging near the jaw; chose to widen the bone only, at the back): the full outline of a smiling photo on a resting face had put the mass low and forward, section area +14 to 18 % from mouth to chin against +2 % at the cheekbone, +6 to 10 mm beside the chin, and 45 mm out the surface hung straight down to the jaw's edge. The field now widens only behind 45 mm of depth, to 59.5 mm a side at the corner (Farkas go-go 94.5 plus soft tissue), with no swell and an 8 mm edge: area +7 to 9 %, nothing added at the front, and the side section back to its 7 mm recession. Then (John, marking lines from the eyes past the nose to the mouth corners and down both sides of the lower face: fix all the sharp lines; the nose looks too big): a bend map (each point's offset from its 3 mm plane fit, less the 8 mm average) showed step 19's window edges as lines at 25 mm out by the nose and 33 mm out by the mouth, and the jaw field as a ridge 40 to 58 mm out where the widened side met the unmoved front. Step 19 is off (nose and mouth back to their earlier size) and the jaw's displacement is now averaged over a 3 mm voxel grid with three passes of a 15 mm box blur before it is applied, so it has no edge: the band's 95th percentile bend went from 0.090 to 0.048 mm (the old oval's was 0.054), with the width at the corner 103 mm and the side section's recession 5.9 mm. Then (John: eyes and nose look too close together; chose bigger eyes and mouth, same spacing): at equal pupil spacing the photo's inner corners are 0.54 of it and ours 0.52 (Farkas 0.52), so the spacing was right; her eye opening is about 1.3 times taller and her mouth wider. The Warden's eye opening goes 0.64 to 0.76 (about 19 % taller) and step 19 is back on as a mouth-only widening to 50 mm (Farkas ch-ch 50.2; factor 1.055), full out to 25 mm and fading to nothing by 62 mm with a 12 mm vertical spread, so it has no edge (the bend map's band stays at 0.048 mm). Then (John: why do the cheeks look good from the sides but too full from the front; chose both, lightly): the side shows depth (the cheek steps back 7 mm to the jaw), the front shows width and shading, and a vertical cut 48 mm out from cheekbone to jaw was straight, 0 mm of hollow, so the lower face lit as one convex mass beside 4 to 5 mm of added width. Step 17 now carves a submalar hollow (a Gaussian 2.7 mm deep at 48 mm out, 54 mm up, 8 by 10 mm) and the jaw table eases the outline at mouth level (MID 3.4, a Gaussian at L 44 over 9 mm, the corner kept): the cut now dips 2.0 mm under its chord and the half width at h 40 is 57.1 mm, from 59.0. Both depths are EXPERIMENTAL (no soft-tissue norm for the hollow's depth in young women was found); the bend map's band is 0.052 mm. Then (John: eyebrow too thick): at browThick 1.4 the brow's head measured about 13 mm tall on the front render (pupils 62 mm apart as the scale), against a measured mean of 8.0 mm at the head and 9.7 mm at the arch (Korean women, Asian J Beauty Cosmetol 2023, doi 10.20402/ajbc.2023.0035). browThick is now 0.6: the head measures about 7.7 mm. Then (John, with a photo of a woman with soft cheeks: less defined cheekbones; chose the softer of two previews): the cheekbone's 2 mm forward form (CHEEK_FORM H) is off, the hollow under it is 1.5 (about 1 mm deep), and the Warden's cheekbones slider is 1.0, from 1.5. | face sculpt thread, PR #112 | `apply-sculpt-study.py` (steps 18 and 19, `JAW`, `JAW_TABLE`, `FEATURES`, `FEATURE_FIT`), `face-structure/scripts/face_jaw.py`, `face-structure/base-jaw.json` |
| A new face, Reference, from John's second photo, eyes first (2026-12-08, John: build a new face from this reference, begin with the eyes): measured on a grid with the pupils as the unit, her eye opening is 0.38 of its length (the Warden's 0.28), the corner line tilts 7.8 degrees once the head's 2.1 degree roll is taken out (Hanada's white mean 4.6), pupil spacing is 0.48 of the cheek width (ours 0.50), and the iris nearly fills the opening's height. The face starts as the Warden's head with eyeSpacing 0.139, tilt 0.135 (the Sorceress's 0.13 measures 7.4 degrees), open 0.95, irisSize 0.35, a hazel ramp, dark winged liner and a pink lower lid. Then (John: bottom lid needs to curve up more): the creator split the opening 0.62 to 0.32 between the lids with the lower lid lowest at u 0.30, fixed in lidCurve. Three settings now open that: lidTop and lidLow (the split), lowShift (moves the low point) and lowFull (the lower lid's fullness; lower is rounder). The Reference face has lidLow 0.36, lowShift -0.2 (lowest just temporal of centre) and lowFull 0.55, so the lower lid is a U that rises into both corners. John rejected that U (Before was almost correct, it needs a tighter cusp with a slight inward bend near the end), so the Reference lower lid is back on the defaults and only its inner-corner tangent is steeper: a fifth setting, lowInner, sets it in degrees (0 keeps the creator's innerAngle times 0.26, about 13 degrees). The Reference face has lowInner 30 and innerRun 0.02 (B, 40, is the other choice shown). The inner corner's lid angle averages 36 degrees in Caucasian faces (Latino eyelid study, PMC5432423), but the creator's tangent angles are not the same measure. The defaults keep every other face as it was. All EXPERIMENTAL: set from the ratios and checked on the render, not taken from a table. | face sculpt thread, PR #112 | `apply-sculpt-study.py` (`REFERENCE_FACE`) |

The grid code indexes the head through `NS` (columns) and `NR` (rings) everywhere, so the nose's change of column
count carries through the sockets, the mouth block and the lips without edits. The pores bake on the head's UVs and
the eye whites live on the eyeballs' own sphere, so neither depends on the grid.

One fix was made when combining: the pores' colour-coded check read `bumpMap` in the skin shader without
`#ifdef USE_BUMPMAP`. three.js declares that sampler only when the material has a bump map
(`bumpmap_pars_fragment`), and the skin's bump texture is attached a few frames after the first compile, so the first
compile failed ("'bumpMap' : undeclared identifier"). The read is now guarded; the look is unchanged.

Two more fixes after combining (`apply-shade-fix.py`, `apply-eye-makeup.py`, each documented in its docstring):

- **The upper lip's dark trapezoid.** The baked cavity shade measured index neighbours 2 and 7 grid steps away, with
  weights tuned on the old 600-column grid; on the nose's 300-column hybrid grid and the mouth's loops those steps
  are different distances, so the upper lip and the sides of the nose went dark. It is now measured in world space
  (area-weighted discs of 0.07 and 0.25 units, the old calibration). The key light's shadow also had a 0.55 mm
  penumbra; it is now PCF radius 4 (1.5 mm), from the Blender key's size (24 across at about 64).
- **The Ranger's eye make-up.** A mulberry-brown shadow (#6e4652) opposite her green iris and beside her copper hair,
  and a tapered plum-brown liner (#3a2228, 0.8 to 2.4 mm at liner 1) with a short wing, as for a round, open eye.
- **The inner corner of the eye** (`apply-inner-corner.py`, mirrored in `blender/shared/orbit.py`). From 3/4 the near
  eye showed dark red flesh between the ball and the lids at the inner corner: the lid was held to the face's plane
  there, so over the inner 4.5 mm its margin stood up to 10 mm off the ball. Toward the inner corner the lid now lies
  on the ball down to the canthus (lids apposed to the globe; the canthus separated from it only by the small
  lacrimal lake and the caruncle).
- **The skin below the inner corner** (`apply-inner-corner-blend.py`, run after `apply-inner-corner.py`; mirrored in
  `blender/shared/orbit.py`). The inner-corner fix put the ball's depth back into the lid depth, which the corner's
  narrow 5e hand-over band gave back to the face at once, so below the canthus the lid stepped down beside the nose.
  The extra depth is now taken at the margin and added to the surface with a fade over 8e, so the skin slopes into the
  canthus with the lid.
- **The lid margin** (`apply-lid-margin.py`, mirrored in `blender/shared/orbit.py`; eye shape thread,
  `docs/faces/eye-shape.md`). The lash line sat at the same point of the front view as the wet line, only further
  forward, so the margin was a wall running straight back along the camera axis: no width from the front, a thin beak
  in profile and from below. The lash line is now the wet line pushed out along the ball's normal by the margin's
  thickness, 2.0 mm (Entokey: about 2 mm), so the margin is a strip square to the ball with a rounded front lip and a
  sharp back edge on the ball (Gray's Anatomy), and the front view shows it as a band of about 1 mm.

## The eye surround (apply-surround-solve.py)

The baseline lids are carved once and every face blend-shapes from them. Their surround is solved offline by
`face-structure/scripts/creator_surround_solve.py` and rides in the page as a table of offsets on the baseline's own
vertices (`face-structure/surround_bl.json`). Stages, each cached by hash (about 5 s cold, under 1 s cached):
weld, the join faired (the sculpt's tri-Laplacian fill, from 11 mm), points put back on the solved surface, the
Reference eye's lid shape inside 9.4 mm, and that change carried into the face as a tri-Laplacian displacement.

    node dumpb.cjs page-with-hook.html base.json Warden        # window.__BL_DUMP = 1 before load
    python3 face-structure/scripts/creator_surround_solve.py base.json face-structure/surround_bl.json debug.npz
    git show 73d5032:tools/face-creator/face-creator.html > face-creator.html
    python3 apply-baseline-lids.py face-creator.html && python3 apply-undereye-carry.py face-creator.html
    python3 apply-surround-solve.py face-creator.html face-structure/surround_bl.json

### The caruncle and the inner corner (John 2026-12-11)

The builder's caruncle was a 4.8 x 5.1 mm sheet cut to fit exactly inside the opening: the lids covered 3% of it, the Reference's
60%. Now the Reference's own caruncle is seated in her corner (`face-structure/scripts/creator_caruncle_fit.py`, data in
`face-structure/caruncle_ref.json`, page patch `apply-reference-caruncle.py`): through the lash-line map the lids use, its depth over
her ball as the Reference seats it, tucked 0.4 mm behind lid and nose-wall skin, tinted pink over its visible wedge. The lids'
medial corner takes the Reference's depth too (`MED0`/`MED1`, ramp 0 to 0.16 of the eye width; 0.06 left a crease line down from
the corner). Rebuild the page with `./build_page.sh face-structure/surround_bl.json face-structure/caruncle_ref.json`.
Dirt and oil (blotch, oil, sunspots, moles) default to 0 (`apply-clean-skin.py`).

## The eye surround is one depth field (stage 7 of the surround solve)

The skin round each eye used to take its depth point by point: each point looked up its nearest lash-line point,
and an on-mesh fill joined the result to the head. Neighbouring spokes could pick lash points up to 5 mm apart, so
the surface carried spoke-to-spoke ripples (0.021 mm p95 under the eye) that showed as fine streaks, and straight
fans ran from the patch corners to the cheek and temple.

Stage 7 of `creator_surround_solve.py` defines the surround as one depth field on a 0.2 mm raster in the eye's own
frame, and every free skin point reads its depth from that field at its own position, whatever mesh it belongs to:

- in the lid band, the Reference depth plus the lash-line offset, extended harmonically over the raster (not taken
  from the nearest lash point);
- from the band out to the held face, a bi-harmonic fill, which meets both sides with matching slope (Botsch and
  Sorkine 2008, k-harmonic fill is C(k-1) at its boundary);
- cubic look-up for every point, faded in over 0.3 to 0.9 mm from the lash line.

This follows the sculpting rule that the socket is "one continuous cavity, not a line cut around the eye", with the
primary planes set before any detail (ZBrush orbital and brow construction notes), and the topology rule that eye
loops are evenly spaced with no sudden change where they join the face.

Measured on the Warden: spoke-to-spoke jump under the eye 0.021 to 0.005 mm (p95); cut at x = 50 mm, turns over
3 degrees 13 to 0; turn at the patch-to-grid tie (y = 100 mm) 13.5 to 4.9 degrees; left and right eyes agree to
0.12 mm (p95). The field stage takes 9 s and is cached under the key `field5`.

## Eye changes carry their surround (eye-anchored shift)

`apply-eye-anchored-shift.py` makes the skin beside, under and over the eye move sideways with the eye as one
profile: nose stretch up to the inner corner, the eye's own move between the corners, eased out over 24 mm past the
outer corner. The eye warp's ring keeps the eye itself; the two are weighted so they never add. Test any eye change
with the bent-edge count away from the eye (edges over 15 degrees, more than 17 mm from the eye's centre): the Warden
reads 109 at the defaults, and eye spacing +0.03 went from 429 to 124. Narrowing the spacing (-0.02) squeezes the nose
bridge (290); that is the nose scaling, not the join.

Still baked: the depth table of the surround solve (`surround_bl.json`). It follows small eye moves through the
face's shape change; the live minimum-curvature fill (zone by distance to the lash line, 22 mm, 1 mm raster, about
1,750 unknowns, prototype `ZD` and `FRS` in `creator_surround_solve.py`) is the next step.

## The surround table cannot go stale

The surround table (`face-structure/surround_bl.json`) is solved on the baseline, before any face's sliders, and every
face blend-shapes from it: the same baseline checksum comes out for the Warden and the Ranger. So a slider never makes
it stale; only a change to the baseline itself does (the eye, the lids, the grid). Two guards cover that:

- the table carries the baseline's checksum (`h`), and the page refuses a table solved on another baseline, with
  `STALE TABLE` in the console and `window.__BL_STALE = 1`;
- `./build_page.sh` with no arguments re-solves the surround on the page's own baseline (dump, solve, caruncle fit)
  and rebuilds the page: 63 s with the solve's stages cached.
