# The eyebrow solver: its real free parameters

What a brow solver has to take as input, what it must derive from the face, the physical ranges of each number,
and the shape of the hair field before the face bends it. Every range below names its source. Our Warden brow
(build 8d4eb14, `R1/current-brow_geo.json`, measured with `/tmp/brow/params_measure.py`) sits beside each one.

## 1. Derived, not free: where a brow begins and ends

These come from the face's own landmarks. A solver computes them and does not let them be tuned.

| landmark | rule | source |
|---|---|---|
| Head (medial start) | On the vertical through the alar base, which is also the vertical of the medial canthus; it starts at the supraorbital rim | Periorbital rejuvenation review, PMC5587258; JCAS eyebrow FUE (Gandelman-style design) |
| Tail (lateral end) | On the oblique line from the alar base through the lateral canthus | same two sources; pubmed 25348339 |
| Apex (highest point) | Between the lateral limbus and the lateral canthus, at the junction of the middle and lateral thirds. In measured young women the highest point is at the lateral limbus | PMC5587258; Park 2017 (PMC5300927) |
| Support | A fat pad (ROOF) under the brow is tied down to the supraorbital ridge, but the ridge covers only the medial half to two thirds of the orbit. The lateral third has no deep support, so the tail falls and turns in | Lemke & Stasior 1982 (pubmed 7092640) |
| Height against the bone | Women: 0.5–1 mm above the rim medially, about 3 mm above the rim at the apex, tail 1–2 mm above the lowest medial point. Men: on the rim, flatter, no peak | PMC5587258 |

The tail end is the only derived landmark we cannot read off our mesh yet (we have no alar landmark in the export).
An estimate from typical nose height puts the alar–canthus line about 60 mm from the midline at tail height.
**This number is an estimate and still has to be measured on the mesh.**

| | real | ours |
|---|---|---|
| head x, from the midline | over the medial canthus (13.9 mm) | 13.5 mm ✓ |
| tail end x | on the alar–canthus line, about 60 mm (estimate) | 65.4 mm, about 5 mm long (to confirm) |
| brow length along the spine | 50 mm women, 55 mm men (JCAS) | 51.3 mm ✓ |
| zones | head 5–7 mm, body 25 mm, tail 20 mm (JCAS) | not separated in our field |

## 2. The real free parameters

The brow varies between people in these numbers alone. Each is a measured range, not a style knob.

### Spine heights (the curve)

The curve is set by four heights of the brow's **upper border**, measured above the horizontal through the medial
canthi. These are Park et al. 2017 (PMC5300927): young women aged 20–30, eyes opened naturally, ruler-calibrated,
Frankfort-horizontal photos. Our brow is measured the same way.

| point | real, mean ± SD (mm) | ours (mm) | z |
|---|---|---|---|
| above the medial canthus | 26.4 ± 3.1 | 23.4 | −1.0 |
| above the lateral limbus (apex) | 31.0 ± 3.1 | 28.2 | −0.9 |
| above the lateral canthus | 28.4 ± 3.1 | 27.3 | −0.4 |
| lateral end point | 21.6 ± 3.7 | about 21–23 | ≈0 |

What the curve does, as ratios: the apex is 4.7 mm above the head, and the end is 4.8 mm under the head. The
Westmore ideal of "head and tail on one level" is an aesthetic drawing. Measured brows drop at the tail, because the
lateral third has no bony support. Age lowers the medial and central brow (by 1.4 mm at the medial canthus and
1.2–1.6 mm at mid-pupil in women) and leaves the lateral canthus point where it was (Asaad 2019 meta-analysis,
PMC6908395).

**Our brow is at the low edge of normal: about 1 SD under the mean at the head and the apex.**

### Width (the brow's thickness across)

| | real | ours |
|---|---|---|
| maximum width | up to 13 mm women, 15 mm men (JCAS) | 6.4 mm, near the head |
| profile | widest and thickest medially, then tapering to the tail (Hall 2009, Elements of Morphology) | 5.0 → 6.4 → 1.5 mm ✓ shape |

Width is a real per-person parameter: thin brows are normal, and a sparse brow is defined only subjectively
(Hall 2009). The shape of the profile is fixed: widest medially, tapering laterally.

### Hairs

| | real | ours |
|---|---|---|
| count per brow | about 250 (unsourced encyclopedic figure); a full reconstruction uses 250–350 single-hair grafts (hairtransplantsource) | 638 |
| density | at most 30–35 follicular units per cm², nearly all single-hair (JCAS) | — |
| length | 7–10 mm at most; growth 0.14–0.16 mm/day; short anagen of 1–3 months caps the length | 4.3 / 8.1 / 11.2 mm (5th/50th/95th) ✓ |
| exit angle to the skin | 10–20°, nearly flat; above 20° the hair stands off the brow (hairtransplantsource, lhcsc) | 8° at the root (an experimental value) → now 12° (`apply-brow-exit.py`) |

The exit angle was set at 8° as an experiment, because the journal sources say only "as flat as possible". The
transplant sources give 10–15° for the sites they cut and 10–20° for native hair, so `apply-brow-exit.py` sets 12°.
The hair still bends back down to the skin along one arc over its length. Measured as the chord of the first
segment, the median goes from 6.4° to 9.7°. (A first reading of 3.3° took the chord over three segments, which
already curve back down, so it understated the lift.) The change is small: the side and 3/4 views gain a little
separation between hairs (`brow-study/exit/brow-exit-zoom.png`).

The count is 2.5 times the real one. That is not wrong in itself, because our hairs are drawn thinner than a
real eyebrow hair. Hair diameter has no sourced number yet, so the trade between count and diameter is still open.

### Field angles (the free parameters of the field)

| zone | real direction | our photo measurement (structure tensor, against the spine) |
|---|---|---|
| head | near vertical, pointing up, turning outward (JCAS; Bernstein; hairtransplantsource) | 41° |
| body, lower rows | up and outward (JCAS; Bernstein) | +1 to +19° |
| body, upper rows | down and outward; the two streams meet in a horizontal ridge, the herringbone (Bernstein) | −5 to +7° |
| tail | lateral, then turning down (lhcsc); rows close in | upper −54°, lower −19° |

Four numbers set the field: the head angle, the lower-row angle, the upper-row angle (their difference is the
herringbone crossing, about 15° in the photo), and the tail drop angle. About 10–15% of follicles are misdirected
in a real brow (JCAS), so the field also carries a noise amplitude.

## 3. The rest shape of the field

The direction of every hair is set before birth, on nearly flat skin, by planar cell polarity. In mice, Frizzled6
is expressed in the skin from about E11. The order it sets is local: each follicle takes its neighbours' direction,
and without it the hair forms whorls and tufts that last into adulthood. Nothing smooths the pattern after birth
(Guo, Hawkins & Nathans 2004, PMC438967).

So the rest field is a 2D field on the brow's own flat sheet. Take `s` = 0..1 along the spine from the head and
`t` = −1..1 across, from the lower edge to the upper edge. The angle against the spine is:

- **head** (`s` < 0.12): θ runs from about 90° at the medial edge to about 40°;
- **body** (0.12 < `s` < 0.62): θ = −k·`t` + θ₀, with k ≈ 8–10° (so the rows cross by about 15°) and θ₀ ≈ +3°. The
  lower rows point up into the spine, and the upper rows point down into it;
- **tail** (`s` > 0.62): every row turns toward the spine and then down, by up to −20° at the tip;
- **out of the sheet**: every hair leaves the skin at 10–20° and then lies down along its length.

The face then bends this sheet. The sheet is carried onto the skin over the brow ridge and the orbital rim, and
each hair keeps its angle to the skin. The plane breaks John wants come from that carrying, not from the field.
The field stays simple: that is the meaning of "build the field nearly flat and then follow the lines".

## 4. Conflict: John's line against the measured range

John's line sits 4.4–6.4 mm under today's brow's lower edge. Moving the brow onto it would put the brow's upper
border about 17–19 mm above the medial canthus. That is 2–3 SD under the young-women mean of 26.4 mm, and below
the 21.6 mm of the lowest point (the tail end). It is outside the measured range.

The earlier crest analysis found the bony crest 0.3–2 mm under today's lower edge, which matches PMC5587258's
"0.5–1 mm above the rim". So today's brow already sits where a woman's brow sits on our bone. John's line follows
the socket's shadow edge, not the rim. If the brow should look as if it lies on that shadow edge, the cause to
check is upstream: the depth and position of the orbital rim and the socket shading, not the brow's height.

## 5. Section cuts: where the ridge turns, against the brow and John's line

Sagittal cuts through the clay head at six stations (`tools/gauges/face/brow_rim_cuts.py`, sheet
`brow-study/rim/brow-rim-section-cuts.png`). The heights are in mm on the face's vertical; the medial canthus is at 112.3.

| station | brow lower edge | most forward point | skin faces 30° down | 45° down | John's line |
|---|---|---|---|---|---|
| medial canthus | 130.6 | 132.7 | 128.5 | 126.9 | 124.1 |
| eye centre | 133.9 | 133.3 | 131.0 | 129.2 | 127.7 |
| lateral limbus | 134.9 | 134.2 | 130.0 | 126.7 | 128.7 |
| lateral canthus | 134.8 | 132.7 | 127.6 | 125.1 | 129.5 |
| tail | 134.2 | 128.5 | — | — | 129.6 |

John's line runs where the skin has turned 30–60° down, on the underside of the ridge. Our brow sits wholly on
the front plane above that turn, so it never crosses the plane break, which is what John keeps asking for.

Take the skin's 30° turn as the mark of the bony rim. **This is an assumption: the cuts show only the skin, not the
bone.** On that reading, our brow's lower edge sits 2.1 mm above the rim at the medial canthus, 2.9 at the eye
centre, 4.9 at the lateral limbus and 7.2 at the lateral canthus. A woman's brow sits 0.5–1 mm above the rim
medially and about 3 mm at the apex (PMC5587258). Measured against the eye, our brow is low-normal (Park 2017,
section 2). Both are true together only if the ridge's turn sits too low under the brow. It is 1–2 mm too low
medially and 2–6 mm too low laterally, and it rolls off softly: from 30° to 60° takes 8–9 mm at the eye centre.

The upstream cause is the sculpt of the ridge, not the brow's height. Raising and firming the ridge's turn, so that
it runs through the lower third of the brow, puts the break inside the brow and leaves the brow in the measured range.

## 6. The idealized ridge, and our field against the photo

`tools/gauges/face/brow_ideal_ridge.py` draws an idealized ridge as terrain (sheet `brow-study/ideal/ideal-ridge-field.png`).
The brow's top follows Park 2017, its width tapers from 9 to 2 mm (experimental), and its lower edge sits 0.75 / 3 /
2.5 / 1.5 mm over the bony margin (PMC5587258). The skin's crest stands over the bone's front, not its edge, because
5.4 mm of tissue (De Greef 2006) covers a margin that rounds from facing down to facing forward. It is drawn at 0.35
of the brow's width up from the lower edge (experimental). The steep turn into the socket falls on the margin.

So in the ideal, **the crest runs inside the brow's lower third**. The lower rows lie on the under plane, the upper
rows on the forehead plane, and the plane break runs along the brow. On our head the crest sits at the brow's lower
edge, or under it (section 5), and the turn is 8–9 mm wide. That is the head, and the eye-shape thread owns it.

The field, front view, measured against the brow's spine at ten stations (`geo_angles.py` method). The photo is
read with a structure tensor:

| station | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| photo, upper rows | 41 | 24 | 2 | 0 | -4 | -5 | -2 | 1 | 7 | -54 |
| ours, upper rows | 32 | 8 | -6 | -11 | -10 | -7 | -8 | -7 | -5 | -4 |
| photo, lower rows | 41 | 3 | 5 | 1 | 3 | 2 | 6 | 19 | 14 | -19 |
| ours, lower rows | 35 | 14 | 8 | 4 | 5 | 8 | 0 | 3 | -1 | 2 |

Three faults, each in the 2D field, not the carrying:

- the head lies 6–9° too flat;
- the upper rows point 5–10° too far down through the body, so the rows cross by 15° where the photo's cross by about 5°;
- the tail never turns down or closes in. The photo's tail falls 19° in its lower rows and 54° in its upper rows; ours stays level.

### The field corrected (`apply-brow-field.py`)

The field is now two tables of angles against the spine, one for the lower rows and one for the upper rows, set
from the photo at ten stations. A hair's row blends between them by its height in the brow. Measured in the front
view after each round, as the mean absolute error against the photo in degrees (upper rows / lower rows):

| round | upper | lower | what changed |
|---|---|---|---|
| before (one rule) | 12.8 | 8.9 | — |
| 1 | 6.7 | 5.1 | tables = the photo |
| 2 | **5.2** | **3.3** | tables moved by 0.7 of the photo minus round 1 |
| 3 | 7.8 | 6.3 | each hair reads its zone from its root, not along its shaft, with round 2's tables (worse) |
| 4 | 4.7 | 2.7 | root reading, tables recalibrated by 0.8 of the photo minus round 3 (John: one more round) |
| 4b | 5.7 | 2.7 | round 4 with the tip's upper rows held at −60: the calibration asked for −87 and −111, which point the tip's hairs back toward the head and drew a cross-hatch at the tip |

| 5 | 8.3 | 7.9 | one smoothing spline through the photo's stations (John: "what breaks continuity" / "fix it") |
| 6 | **4.4** | **2.8** | round 5 plus one smooth correction for both rows, 0.8 of round 5's mean error (the turn the ridge adds) |

Round 6 is in the build. Rounds 2 to 4 moved each knot by its own station's error. That fitted the photo station by
station but made the field swing: the lower rows went 42 → −10 → 6° within 10 mm of the head, and the rows swapped
sides three times, so the field lines broke and crossed. Neighbouring follicles share a direction (local order,
PMC438967), so the tables are now one smoothing spline (s = 600, 21 knots) with at most 11° of turn per mm. Through
the body the rows close at 3 to 14° (the herringbone), and at the head they open into a fan. The field lines run
unbroken from the head's fan through the body to the tip (`brow-study/field/brow-field-3d-zoom.png`, `brow-field-flat.png`).
The tip's upper rows are still flatter than the photo (−33 against −54; see round 4b).

## Sources

- Park J, Yun S, Son D. Changes in eyebrow position and movement with aging. Arch Plast Surg 2017;44(1):65–71. https://pmc.ncbi.nlm.nih.gov/articles/PMC5300927
- Asaad M et al. Eyebrow height changes with aging: systematic review and meta-analysis. PRS Global Open 2019. https://pmc.ncbi.nlm.nih.gov/articles/PMC6908395
- Periorbital facial rejuvenation; applied anatomy and pre-operative assessment. https://pmc.ncbi.nlm.nih.gov/articles/PMC5587258
- The science and art of eyebrow transplantation by FUE. J Cutan Aesthet Surg. https://jcasonline.com/the-science-and-art-of-eyebrow-transplantation-by-follicular-unit-extraction/
- Aesthetic analysis of the ideal eyebrow shape and position. https://pubmed.ncbi.nlm.nih.gov/25348339/
- Lemke BN, Stasior OG. The anatomy of eyebrow ptosis. 1982. https://pubmed.ncbi.nlm.nih.gov/7092640/
- Hall BD et al. Elements of morphology: standard terminology for the periorbital region. 2009. https://learn.rarediseases.org/wp-content/uploads/2024/04/Elements-of-Morphology-Periorbital-Hall-2009.pdf
- Guo N, Hawkins C, Nathans J. Frizzled6 controls hair patterning in mice. PNAS 2004. https://pmc.ncbi.nlm.nih.gov/articles/PMC438967
- Eyebrow transplant technique (exit angle, counts). https://www.hairtransplantsource.com/articles/eyebrow-transplant-technique-clinic
- Why eyebrow grafts need different angles. https://lhcsc.co.uk/blog/why-eyebrow-hair-transplants-require-different-graft-angles-than-scalp-procedures
- Bernstein Medical, eyebrow transplant (row directions). https://www.bernsteinmedical.com/hair-transplant/eyebrow-transplant/
- Eyebrow (encyclopedic summary: count, length, growth). https://grokipedia.com/page/Eyebrow
