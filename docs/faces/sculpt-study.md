# The Warden's nose and eyes from the woman_face sculpt

John (2026-12-07): "Study this face sculpt and improve our current face accordingly, look at how it sculpts the nose
and eyes." The sculpt is `woman_face.glb` ("Woman Face" by mina on Sketchfab, CC-BY-4.0; meshes 1-4 the face, 0 the
eyeballs, 5-15 hair). The study and the gap list are in the Claude Doc "Woman face sculpt vs our face: nose and eyes".

## How it was measured

Both heads scaled to 219 mm chin to crown and measured from the same orthographic cameras with
`tools/gauges/face/sculpt_compare/` (midline profile landmarks, alar rows 3-13 mm over the subnasale, the eye opening
where the eyeball wins the depth test). The eye rows were checked again with `tools/gauges/face/eye_measure.cjs`.

## What the sculpt does that ours did not

- **The face beside the nose lies well behind the subnasale.** 30 mm off the midline the sculpt's face is 19 mm
  behind the subnasale, ours was 4.8. So our alar crease sat level with the lip line, the tip had little projection
  over it (Goode 0.48) and the wing read as pasted on.
- **The eye sits deep under the brow.** The sculpt's nasion is 15.8 mm ahead of the corneal apex, ours 6.1, so our
  eyes sat near the face's surface.
- **The tip turns up.** The sculpt's nasolabial angle is 110, ours was 89.
- **The eye is open.** Sculpt aperture 10.3 mm, ours 7.7 (MRD1 2.8, under the 4.0 norm).

The sculpt is a stylised head (n-prn 40 mm, a 15 mm nose depth): we took its structure and set the amounts from the
published norms, not from the sculpt's own numbers.

## What changed (`tools/face-creator/apply-sculpt-study.py`, the Warden only)

Every change is one parameter, switched on by the preset's `sculpt: 1` (every other face: 0, unchanged, checked
vertex for vertex on the Ranger).

| Step | Parameter | Value | Target and source |
| --- | --- | --- | --- |
| 1 | `MID_D` paranasal setback, along the nasolabial fold (`MID_TAN`) | 8 mm, slope 1.0 | Goode 0.55-0.60 (Suhk 2015); alar crease 6-8 mm behind sn; the fold from al to ch (Farkas al-al 31.4, ch-ch 50) |
| 1 | wing base (`W4.cf0`) and the nose grid's ray centre carried back with it | x MID_D | no undercut, no crumple (section cuts) |
| 2 | `EYE_DEEP` | 3.5 mm | nasion 10 mm ahead of the cornea (Mowlavi 2003), 15 mm ahead of the medial canthus (Rohrich 2020) |
| 3 | `TILT` (W4.tilt) | +7 deg | nasolabial 95-110 (Rohrich 2020), 99.1 +/- 8.7 (Farkas) |
| 4 | `SCOOP` | 0 (from 4.2) | dorsum 2 mm behind its line (Rohrich 2020) |
| 5 | subnasale raised | not applied | see below |
| 7 | `GRADE_TOP`, the face mesh's ring spacing graded over the cheek (every face) | 0.47 (from 0.39) | neighbouring rings within the usual 1.2 growth rate |
| 6 | `LID_K` (Warden lid tables) | 1.174, 1.235 | MRD1 4.0 +/- 0.8, MRD2 5.4 +/- 1.0, aperture 9.5 +/- 1.3 (Rana 2023, Vaca 2021) |

## Results (sculpt, before, after)

| Measure | Sculpt | Before | After | Norm |
| --- | --- | --- | --- | --- |
| Goode | 0.57 | 0.48 | 0.57 | 0.55-0.60 |
| Alar crease behind sn, mm | 7.5 | 2.1 | 6.2 | |
| al-al, mm | 30.6 | 35.0 | 33.1 | 31.4 +/- 1.9 |
| Face 20 / 30 mm out, behind sn, mm | 12.3 / 19.0 | 2.3 / 4.8 | 8.8 / 7.9 | |
| Nasolabial, deg | 110 | 89 | 93 | 95-110 (Farkas 99 +/- 9) |
| Nasofrontal, deg | 147 | 140 | 140 | 134 (women) |
| Dorsum behind its line, mm | 1.9 | 4.0 | 2.4 | about 2 |
| Nasion ahead of corneal apex, mm | 15.8 | 6.1 | 9.7 | 10 |
| Nasion ahead of medial canthus, mm | 18.7 | 12.5 | 16.5 | about 15 |
| Aperture, mm | 10.3 | 7.7 | 9.3 | 9.5 +/- 1.3 |
| MRD1 / MRD2, mm | 3.6 / 6.7 | 2.8 / 4.9 | 4.0 / 5.3 | 4.0 / 5.4 |
| n-sn, mm | 51.2 | 55.0 | 54.9 | 48.9 +/- 2.6 |
| sn-sto, mm | 16.8 | 17.5 | 17.5 | 19.6 +/- 2.4 |

## What failed, and why

- **Smoothstep bands for the setback** shaded as horizontal stripes and pushed the mouth corners through the lips
  (modelling). One Gaussian falloff fixed it.
- **The wing stood free with an undercut** once the face behind it went back (modelling: the wedge nose's base did
  not follow the face). Caught by the section cuts 4-7 mm over the subnasale, not by the front render.
- **The skin crumpled beside the upper lip.** The nose grid is laid along rays from a point behind the subnasale;
  with the face set back, the rays to it ran almost along the skin (modelling). Moving the ray centre back with the
  face fixed it. A fade on the nose's box cutoff did nothing and was removed.
- **Raising the radix** (3.2 mm) moved the measured nasion up and lengthened n-sn to 59 mm; the nasion's depth came
  from setting the eye deeper instead.
- **Step 5, the subnasale raised 2 mm**, did not move the measured subnasale (the nose solid sets it) and pushed the
  nasolabial angle to 114. Dropped. The long nose (n-sn 55 against 48.9) is upstream: the nose's length and the eye
  line, a change of its own.
- **A level setback band** made one dark band across the cheek at the wing's height. Running it down and out along
  the nasolabial fold (slope 1.0) cleared it; 1.8 drew a hard line to the mouth corner.
- **The preset's `open` does nothing on the Warden**: her lids are traced tables, so the opening is the tables' scale.

- **The first textured render (John, 2026-12-07) showed two faults the clay views hid.** A hard tone line ran
  across the cheeks at the wings' height. Its cause was the face mesh's rings jumping from 0.9 to 1.7 mm apart
  there, which the setback made plain. The ring spacing is now graded. The nose base also faced the camera as a flat
  shelf with a long dark slit, and the tip came to a point: the floor tilt of 13.5 degrees was too much. It is now
  7 degrees (nasolabial 93). Lesson: render the textured face from the front and 3/4 before calling a face change
  done, because the clay sheet does not show colour steps or how much of the nostril floor shows.

## Known and left

- The eye's upper-lid peak sits 1.4 mm out from the pupil (eye_measure flags it; it did before this change).
- n-sn stays long (54.9 mm). That needs the nose length and the eye line, not this change.

## Whole-nose rebuild: stopped after four rounds (2026-12-07)

John asked for a round profile, then for the whole nose rebuilt. Both are in `apply-sculpt-study.py` as
experiments, off in FINAL (steps 8 and 9), with the loft in `tools/face-creator/nose-loft/loft.js`.

- **Tip (step 8).** Profile fixed: tip radius 2.5 -> 7.2 mm, columella-lobule angle 39 (30-45 in women,
  StatPearls). Clay front showed the nostrils open toward the camera.
- **Loft (step 9), four rounds.** Bridge now a flat bell matching the sculpt's half-widths. Every round still
  showed the nostrils as black holes from the front, and the alar lobes came out as a plateau 7-9 mm proud of the
  cheek with vertical walls at x = +-16 mm (sculpt: a sloping lobe that runs into the cheek, see
  `nose_loft_L4_diagnosis.png` in the project files).
- **Upstream cause (modelling, not tuning).** `buildNose` lays the face's grid on the nose solid along rays from
  one point C inside the nose. That can only mesh a surface every ray leaves once (star-shaped from C). The
  nostril is a cavity entered from below and the alar crease is an undercut, so rays from C land on the cavity's
  back wall: the hole shows from the front and the wing's side becomes a cliff of stretched cells. No profile or
  base-plane tuning changes that.
- **Second cause.** Our face beside the nose base sits about 4 mm further forward than the sculpt's (x = +-20 mm:
  -8 against -12 mm from the subnasale), so any ala has to stand on a ledge instead of sloping back into the cheek.

Next (John decides): give the nose its own patch with its own topology (loops round each nostril and along the
alar crease, as in a sculpt's edge flow), stitched into the face grid's nose hole, and set the paranasal face back.
