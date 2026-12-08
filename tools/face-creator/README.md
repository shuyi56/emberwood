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
