# Retrospective: Warden's face, from the eye seating to the constrained midface

John accepted the result on 2026-12-18 (thread "Shape the nose-mouth-chin line on the Warden", PR 134). This file
covers the whole run: where the face started, why each form it took was forced by that start, and what ended it.

## The initial condition

The Face Creator head (w4) is a sculpted surface with no anatomy under it: no skull, no ligaments, no fat
compartments. Its eyes are balls dropped into sockets cut in that surface. Three facts about that start set
everything that followed:

1. **The eye was the only thing with a measured frame.** We rebuilt the orbit round the eyeball from CT (rim depth
   behind the cornea, Kim et al. 2017; tissue depth over the rim, De Greef et al. 2006). The rest of the face had no
   frame at all, so every later pass measured itself against the eye build.
2. **The eye's depth in the head was a fit, not a measurement.** `eyeAhead = 3.0 mm` was the median of six
   mismatches between her skin and CT bone plus tissue (nose root 4.4, glabella 4.3, brow 1.6, rim at the ear 6.1,
   below 1.4, at the nose 0.5). The spread (0.5 to 6.1 mm) already said one rigid offset could not fit them all, and
   the two numbers under the lower lid (1.4 and 0.5) were the smallest.
3. **The eye build was a polar ring sheet round each eyeball** (180 columns, rows out to the rim and past it). That
   shape is right for lids, which really are arranged round the eye. It is wrong for the nose wall and the upper
   cheek, which are not.

## Why that start forced each form

| Form John saw | Forced by | What fixed it |
|---|---|---|
| Rings round the eyes, straight lines at the nose and fold zones, doubled fold lines | Each pass (eye build, outline, planes, perioral fat) moved the skin inside its own zone and faded to zero at the edge. With no shared frame, every edge was a seam. | One whole-face solve (`face_solve.py`): the passes became soft targets, and a bilaplacian on the displacement filtered the seams out (surface lines 282 → 228 mm²). |
| The C-fold above the inner corner | Tying the ring sheet's nose side round the whole rim circle. The ring has no way to express "attached here, free there". | The ties were limited to where the anatomy attaches: the medial canthal tendon and the tear trough ligament (PMC6486368; Wong et al. 2012). |
| The U / drop shape under each inner corner | The same ring sheet, its columns folding where the ties pulled the nose side in. This was raised five rounds running, so the stop rule fired. Softer ties, a wider band and a limited seat all failed, because the fold lived in the sheet's structure, not in its settings. | The ring was cut back to the lids. Below the lower tarsus, the depth now comes from the constraints, not from the ring. |
| A flat cheek under a proud lid: no lid–cheek S | The lid was held where the eye build put it, 3 mm forward. Nothing under the cheek came forward with it, because there was no cheek fat in the model. | The constrained midface (below). |
| The dark crescent at the outer lid–cheek seam (round 1 of the constraints) | The lower lid was still 2 mm proud at the inner corner, a leftover from `eyeAhead = 3`. The infraorbital pad keeps a fixed volume at one pressure, so it shed that extra evenly along its length and dug the outer seam 2.5 mm too deep. | `eyeAhead` refitted on the lower rim: 1.7 mm. |

The thread kept running into one pattern: each symptom was the eye build's start showing through. The ring sheet's
topology caused the folds, and the fitted offset caused the proud lid and the crescent. Fixes made downstream (tie
widths, softer ties, a midface grey-closing fill) changed the creases by less than 0.2 mm, or moved the fault
somewhere else.

## Draft by draft: what the lines said was missing

Each draft below is the one John saw in the thread. The caption says what its lines showed and what was missing
underneath them. Images are in `img/face-midface/`.

**1. The start: the eye rebuilt from CT, the face as the creator made it.**
![start](img/face-midface/01-start.jpg)
The face read as smooth at render scale, but nothing under it agreed with the new eye. The brow, nose root and
cheek still sat where the old eye had put them. *Missing: a frame for the face; only the eye had one.*

**2. Relief and zebra maps, three rounds of line flow.**
![relief rings](img/face-midface/02-relief-rings.jpg)
Closed rings round each eye at the eye build's edge, and short broken stripes over the cheek and nose. The rings
are where the eye pass stopped, not any form in the anatomy. *Missing: continuity between passes; each pass faded
to zero at its own border.*

**3. Brow to jaw: where the front turns into the side.**
![brow to jaw](img/face-midface/03-brow-to-jaw.jpg)
The 45° turn line wandered: in at the temple, out at the cheek, in again at the jaw. The cuts across the lower face
crossed each other instead of nesting. *Missing: one large cheek form for the turn to run along. The cheek was a
set of local patches.*

**4. The mouth absorbing the tension.**
![mouth](img/face-midface/04-mouth-tension.jpg)
Once the cheek and fold were pulled into line, the mouth corners and lips took the leftover strain and pinched.
*Missing: a place for that move to go. With no fat pads, the solve pushed it into the softest feature nearby.*

**5. Nose, mouth and chin: the fold and the cuts across the cheek.**
![nose mouth chin](img/face-midface/05-nose-mouth-chin.jpg)
The nasolabial fold ran short and curved, where it should break at the modiolus and turn to the chin line. The
cuts showed a second hump between the corner and the modiolus. *Missing: the nasolabial fat as its own volume
against the fold's septum (the perioral fat pass added it).*

**6. Every pass stacked.**
![passes](img/face-midface/06-passes-stacked.jpg)
Each pass fixed its own zone, and the face looked better in colour. But every zone border still left a line, and
each new pass added another one. *Missing: one solve that treats the passes as goals.*

**7. The whole-face solve (normals).**
![whole face solve](img/face-midface/07-whole-face-solve.jpg)
The cheek and mouth seams were gone (surface lines 282 → 228 mm²), and the fold (crease share 0.63) and the
nose–mouth break (117°) survived. A C-shaped fold appeared above each inner corner. *Missing: the nose side's
attachment. The ring sheet was tied round the whole rim circle, where the real skin attaches only at the canthal
tendon and the tear trough.*

**8. The fold under the inner corner, depth-shaded: original, old eye build, tied, untied.**
![inner corner fold](img/face-midface/08-inner-corner-fold.jpg)
With the ties limited to the tendon and the tear trough, the C-fold went, but a U-shaped drop stayed under each
inner corner whenever the nose side was tied at all. Five rounds of softer ties and bands left it in place. *Missing:
the right structure. The fold was in the ring sheet's columns, so the ring had to stop at the lids.*

**9. The whole face, depth-shaded: original, the approved one-solve head, current.**
![missing cheek mound](img/face-midface/09-missing-cheek-mound.jpg)
The original shows an S under the eye: lid roll, a seam along the rim, then the cheek mound. Our head had the lid
and a flat cheek below it, with the U marking where the eye patch stood out. *Missing: the cheek fat (the medial
and middle cheek pads under the ORL) and the ligament line that separates them from the lid fat.*

**10–12. Constraints round 1: bone frame, ligament ties, fat pads that keep their volume.**
![constraints normals](img/face-midface/10-constraints-normals.jpg)
![constraints colour](img/face-midface/11-constraints-crescent.jpg)
![constraints cuts](img/face-midface/12-constraints-cuts.jpg)
The U fold went from the 3/4 view and the S came back in the cuts at x 22–38. In colour, though, a dark crescent
sat at the outer side of each lid–cheek seam, 1.5 to 2.5 mm deeper than the original. The infraorbital pad's
pressure (0.78) was thirty times its neighbours'. *Missing: a correct input. The pad was shedding 280 mm³ of extra
volume that the proud lid at the inner corner had brought in.*

**13–15. eyeAhead refitted on the lower rim (3.0 → 1.7 mm).**
![eyeahead normals](img/face-midface/13-eyeahead-normals.jpg)
![eyeahead colour](img/face-midface/14-eyeahead-color-three.jpg)
![eyeahead cuts](img/face-midface/15-eyeahead-cuts.jpg)
The drop outline and the crescent are both gone. The pad pressures fell to a third, the inner corner is within
1.3 mm of the original and the outer seam within 1.0 mm. The cuts match the original's sequence: lid roll, then
seam, then cheek mound. *Nothing missing in this region.* The colour renders are unlit until the bake is redone.

## The constrained midface (what was built)

`face_solve.py`, `midface_constraints()`; on by default (`constraints=1`):

- **Bone frame:** the orbital rim from `eye_hollow` (Kim 2017 rim depths behind the cornea). The skin over it is set
  at bone plus tissue depth (De Greef 2006: suborbital 9.4 mm, lateral nasal 3.7), measured along the skin normal.
- **Ligaments:** the tear trough ligament and the orbicularis retaining ligament (ORL) are tension-only ties along
  that rim curve, solved with an active set (7 to 8 rounds). They are stiffest medially (tear trough) and
  inferolaterally, and weakest in the middle (Muzaffar et al. 2002). The stiffness values (40 / 8 / 40) are
  EXPERIMENTAL.
- **Fat pads:** infraorbital, medial cheek (the deep and superficial medial pads) and middle cheek, on each side
  (Rohrich and Pessa 2007). Each keeps the rest head's volume as a hard constraint, solved by KKT with a Schur
  complement. The Lagrange multiplier is the pad's pressure.
- **One skin:** inside the region, the depth is smoothed on the surface itself, not on the displacement, so the eye
  ring's own shape no longer carries through. The goals' weight on depth there is 0.02 (E).
- **Lids:** still fixed over the tarsal plates. The tarsus is the infraorbital pad's upper boundary, so the coupling
  runs one way, lid to pad. A true two-way coupling (the pad pushing on the septum) would need the eye build inside
  the solve; it has not been built.

## Numbers that mattered

| | Before (u3, eye at 3 mm) | Constraints, eye at 3 mm (u5) | Constraints, eye at 1.7 mm (u9) |
|---|---|---|---|
| Inner corner vs original, 8–14 mm below the eye | +3.5 to +4.9 mm | +1.3 to +2.0 | −0.3 to +1.3 |
| Outer seam (x 38), 14–20 mm below | ~+0.4 | −1.5 to −2.5 | −0.6 to −1.0 |
| Infraorbital pad pressure | — | 0.78 | 0.28 |
| Vertical cut at x 14 (concave / convex, mm below the eye centre) | extra kinks | close | c 2–15, v 16–27 (original: c 8–14, v 16–27) |
| Vertical cut at x 30, seam | none (flat 12–34) | 14–22 | 14–21 (original: 12–22) |

## Checks that caught or missed problems

- **Caught:** the vertical cuts under the eye (`/tmp` scratch `vcut.py`, worth promoting to `tools/gauges/face/`).
  They showed the missing S on u3 and the over-deep seam on u5. Depth difference from the original along fixed
  cuts (`dz.py`) separated "too proud" from "too deep" in one table.
- **Caught:** turning one constraint off at a time (`ligaments=0`) cleared the ties in one run and pointed at the
  pads, and from the pads to their input.
- **Caught:** measuring before believing. The septum-volume idea (round 2) assumed the lid edge sat in front of the
  original. Measured, it sat 0.7 mm behind, so the idea was reverted inside the round.
- **Missed:** for days the drop outline was blamed on the skin paint/UV. It was geometry from the eye build. A
  normal-material render had already shown the line, and normals carry no paint, so that render was enough to rule
  paint out sooner.
- **Missed:** the colour renders used a light bake made for an older mesh. Once the eye build changed its points,
  the bake drew a black ring. Any colour render after the mesh topology changes should be unlit until the bake is
  redone.

## What to do differently next time

1. **Start from the anatomy's frame, not from passes.** Bone, ligaments and closed fat volumes under one skin
   should have been the first solve. The passes then become goals inside it, not layers on top of each other.
2. **Fit offsets per region.** When a fit's inputs spread from 0.5 to 6.1 mm, one number is the wrong model. Fit
   each region against the part of the frame that touches it (here, the lower rim for the lower lid).
3. **Match the topology to the anatomy.** A ring is right for lids and wrong for the nose wall and cheek. When the
   same fold returns after its settings change, look at the mesh's structure, not its stiffness.
4. **When one compartment sheds volume, find where the excess came from.** A single pressure spreads any excess
   along the whole pad. A pressure high next to its neighbours (0.78 against 0.02) means the pad's input is wrong,
   not the pad.

## Open after acceptance

- The light bake has to be redone on the rebuilt mesh (on John's word).
- `eyeAhead` is fitted on the lower rim only. The brow and nose-root mismatches (4.3 to 4.4 mm) remain and belong
  to the brow thread's rim work.
- Promote `vcut.py` and `dz.py` to `tools/gauges/face/`, with an index row.
- The ligament stiffness (40 / 8 / 40) and the goals' weight inside the region (0.02) are unmeasured.
