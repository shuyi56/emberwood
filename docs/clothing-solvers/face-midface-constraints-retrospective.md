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
