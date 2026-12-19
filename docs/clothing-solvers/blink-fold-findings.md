# Blink fold: findings that simplify the pipeline (running)

A running log, kept while the upper-lid fold's blink is still being worked on (thread "Make the blink solve fast and
seam-true", PR #136). It is not the retrospective, which comes after John accepts the result. Each finding says what it
lets the pipeline drop or merge. Numbers are from the quick 3/4 render at 75 % closed and shut, against the cut
(`rest_len`).

## Findings, in the order found

1. **The tucked fold rows were cut short.** Rows cut on the folded shape are 10 to 16 % shorter along the lid than the
   crease row. At shut they must lie at crease length, so the strip twisted like a ribbon. Cutting them to their
   unrolled length (`FOLD_UNROLLED`) turned the roll outward from c3 to c66.
   *Simplifies:* the roll's handedness follows from the cut, so starting-shape tricks for handedness can go: `ROLL_ELASTICA`,
   mirror-to-rest, and `ROLL_BRIDLE` as a start floor.
2. **Fitting rows to more poses is flat.** Fitting to shut (`FOLD_FIT`) helped. Fitting to the mean over the closing
   poses (`FOLD_FIT_FROM`) changed nothing. *Simplifies:* one fit pass, to shut; the averaging can go.
3. **A tape along the crease is wrong for a lid.** A 3 %-short, x10-stiff tape (`ROLL_TAPE`; tailors cut it 1/4 in short)
   pulled the brow skin at both free ends (75 % edges past 20 %: 12 to 98). A jacket's tape is anchored at both ends;
   the lid's crease is not. *Remove:* `ROLL_TAPE`.
4. **The crease is held by the levator, not by the skin.** The aponeurosis's fibres fan into the crease skin (EyeWiki).
   Holding the crease to the analytic carry fought the solved plate (+263 % stretch). Tying it to the solved plate with
   a fan of stiff struts (`CREASE_RIDES = 2`, `ties` in lid_skin) cut 75 % edges past 20 % from 15 to 9 and shut from
   31 to 10. *Remove:* `CREASE_RIDES = 1`, `CREASE_BAND`. *Merge:* the crease is part of the plate's structure, one
   rule instead of three.
5. **Roll lines are one line through the gorge.** The fold and the inner corner's roll were two rolls, broken at c93.
   Tailors draft collar and lapel roll as one line, meeting exactly at the gorge; surgeons see a tarsalis canthal fold
   run on to the canthus, mild at under a third of the caruncle (EyeWiki). The eye builder flattened any shallow fold
   before the seat, so the fix went there (`foldGorge`: the pocket tapers from the punctum under the 30 degree dart
   rule to a 1 mm canthal fold, roll radius at least 0.57 mm). The roll now turns 107 degrees at c93 against 14.
   *Remove:* `foldPunct` (the punctum taper that over-stretched the inner third).
6. **Skin pre-stretch is tension, not slack.** Excised skin shrinks 9 % along Langer's lines and 5 % across (Ridge and
   Wright). The solver let the skin shorten by that much for free, so the fold went limp where it broke. As tension
   (`FOLD_TENSE`, lid_skin `tense=`) the 75 % holes shrank. *Next:* the same rule for the whole sheet, so one
   pre-stretch model replaces slack everywhere.
7. **Contact belongs in the fast stage.** The fold's front passes behind its own underside (45 points at 75 %, columns
   10 to 40), which is what the holes are. Contact added only to the L-BFGS polish (`selfgap=`) at full stiffness
   crushed triangles (299 edges past 20 %). The working fold-lid contact is the radial layer floor inside projective
   dynamics. A radial pairing for the fold on itself picked the wrong partners, because the fold folds along the lid,
   not outward (102 edges). *Rule:* every contact is a projection in the PD step; the polish only smooths.
   *Remove:* `PENCIL_CONTACT` and the polish-only contact once the PD self-contact works.
8. **Contact is structure, not a search.** Once the front and underside touch, the fold is one layered piece of known
   thickness: the front is an offset of the underside, the outer layer is longer by the turn of cloth, and the roll
   cannot bend tighter than about half the thickness. Basting each front point to the underside point mirrored about
   the roll (`FOLD_BASTE`, 358 struts, only where the open eye has the layers within 2.5 mm) took the points of the
   front behind its underside at 75 % from 45 to 1, with no contact search. Basting the whole front (out to 21.6 mm)
   tied the far rows and raised 75 % edges past 20 % to 140. *Remove:* `FOLD_SELF`, lid_skin `selfgap=`, pd `SelfC`.
9. **The holes are not crossings, and not z-fighting.** With the crossings gone the holes stay; under 50 of 7,007 fold
   triangles are inverted against their neighbours. Giving the front the fold's thickness over the lid (`FRONT_THICK`:
   0.2 + 2 x 0.57 mm; upper lid skin 0.57 mm, PMC12693017) cut 75 % edges past 20 % from 19 to 16 and shut from 23 to
   15, but left the holes. The clay renderer shades a face at 0.32 of its colour when its normal faces away from the
   light, and the holes are that colour: they are skin seen from its back (the underside, or a strip turned over), not
   gaps or depth fights. *Next:* a face-id render to find which rows show their back.
10. **Speed comes from structure and from rendering less.** The secant predictor (101 s to 40 s for the skin), the
   levator ties (fewer free directions), and `--quick` (the 3/4 view at 75 % and shut only) bring a round from 2 m 47 s
   to 1 m 29 s.

## Knobs that are off and can be deleted

`PAD_STITCH` (and lid_skin `padstitch=`), `FAT_CANVAS`, `ROLL_ELASTICA`, `ROLL_TAPE`, `FOLD_SELF` (both modes, and pd `SelfC`), `CREASE_BAND`,
`CREASE_RIDES = 1`, `foldPunct`, `FOLD_FIT_FROM`. Each failed with a logged rejection (809, 811, 812, 815, 816, 819,
820). Deleting them removes about a fifth of `solve_skin_pencil`'s branches.

## The pipeline these findings point to

1. Eye build: one fold whose pocket depth follows the lid's travel and runs on to the canthus (`foldTravel` + `foldGorge`).
2. Pattern: fold rows cut to their unrolled length, fitted once to shut.
3. Structure: the tarsal plate (stiff), the crease tied to it (levator), skin at its in vivo tension.
4. Solve: projective dynamics, the fold basted into one layered piece, every remaining contact a projection, the secant predictor between poses, a short polish.
5. Check: `--quick`, then the full turnaround only for review.
