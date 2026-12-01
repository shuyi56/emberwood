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
