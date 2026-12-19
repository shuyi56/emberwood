# Curly hair with lifted roots (study, 2026-12-18)

John asked for a test of curly hair with lifted roots. This study sweeps two inputs together on the house head and the
root-pattern study's 1,061 roots (centre part, one crown whorl, 200 mm hair). The question is how root lift and curl
change the settle, the crossings, the volume and the part, and whether the spectral rule (hang a few guides, fill the
rest) still holds for curls.

Code: `tools/hair/curly_roots/curly_study.py` (stages, gauges, guide fill, full check) and `draft.py` (clay drafts with
`render.py`'s clay pass). Figures and numbers: `/mnt/project-files/hair-rebuild/curly-roots/` (`field.png`,
`sweep_grid.png`, `full_vs_guides.png`, `study.json`, `noise.json`).

Flags as in `ranger-foundations.md`: **SOURCED**, **EXPERIMENTAL**, **STYLE**, **TOOL**.

## 1. Definitions

**Root lift** is the angle at which the hair leaves the scalp, measured off the scalp's tangent plane toward the comb
direction (the part-aware comb of `root_patterns/study.py`). The root is **clamped** in that direction. The follicle
anchors the shaft at its angle, and this is the "follicle-length clamp" that the root-pattern study (section 6) named
as missing.

| Lift | Angle | Source |
| --- | --- | --- |
| natural | the follicle's exit angle: 12.5° sides, 15° front hairline, 35° mid-scalp | SOURCED, `scalp_field` (Park 2023 citing Unger 2004; Wu 2025) |
| off base | 45° | SOURCED, salon base control (Zoltan, eHair College lesson 5), as `standard-profile.md` |
| half off base | 90° | same |
| on base | 135°, leaning back over its own base | same |

**Curl** is a helix of radius R and pitch p as the rod's natural shape: curvature κ0 = R / (R² + c²) and torsion
τ0 = c / (R² + c²), with c = p / 2π (Bertails et al. 2006, Super-Helices). The pitch comes from the curl index i (relaxed
over extended length, the definition in Loussouarn et al. 2007): p = 2πR · i / sqrt(1 − i²).

| Curl | R | i | Pitch | Flags |
| --- | --- | --- | --- | --- |
| straight | — | 1 | — | reference |
| wavy | 20 mm | 0.85 | 203 mm | R SOURCED: Lasisi et al. 2016, European mean curvature 0.042/mm, so R is about 24 mm. i EXPERIMENTAL |
| curly | 10 mm | 0.60 | 47 mm | EXPERIMENTAL, between the European and African means (Lasisi 2016) |
| ringlet | 5 mm | 0.45 | 16 mm | R SOURCED: a 10 mm curve diameter, the curl-meter boundary of types VI/VII (De La Mettrie et al. 2007). i EXPERIMENTAL |

Lasisi 2016 does not print the units of its curvature table. They are read as per mm from its definition (curve
diameter halved), which gives African hair a 2.5 mm radius and European hair 24 mm. That reading is plausible but
inferred. Each ringlet's hand (left or right) and its phase are drawn per root (EXPERIMENTAL), so neighbouring
ringlets curl out of step. The curl starts at the skin, eased in over 3 mm, because a curly hair is curved from the
bulb (Thibaut et al. 2005).

**Solver.** Each guide is one lock (a ringlet), solved as a Kirchhoff rod with `tools/solvers/hair/tail_lock_rods.py`.
The rod has its root clamped, its natural curl and twist, gravity, lock-on-lock contact at the lock's packed radius
(packing 0.165, as `standard_profile`), and the head and body as a signed distance field. A lock's stiffness and weight
both scale with its hair count, so its bending length (EI / w)^(1/3) is 45 mm at any size (Robbins ch. 9 values, as in
`tail_lock_rods`).

**The prediction it is checked against.** Miller, Lazarus, Audoly and Reis 2014 ("Shapes of a suspended curly hair",
PRL 112, 068103) show that a hanging, naturally curved rod keeps its helix only over the last
s_LH = 1.5 · EI κ0² / w of its length (ν = 0.5) and is pulled straight above that.

## 2. Results: the sweep (128 guides per case, 25 to 39 s each)

Root height is the curl axis's height off the skin, for roots on top of the head. The axis is a running mean over one
turn of the curl. Volume is the hair's silhouette area beyond the head and body.

| Case (lift, curl) | Root height at 10 / 20 / 40 mm | Curl radius kept, by quarter | Hang ratio | Area front / side, cm² | Order swaps | Part open, mm / crossing |
| --- | --- | --- | --- | --- | --- | --- |
| natural, straight | 2.9 / 4.6 / 4.3 | — | 0.98 | 182 / 171 | 0.19 | 29.7 / 0 |
| off base, straight | 3.8 / 6.3 / 5.9 | — | 0.97 | 199 / 199 | 0.16 | 32.0 / 0 |
| half off, straight | 6.7 / 13.4 / 15.9 | — | 0.92 | 281 / 281 | 0.10 | 0 / 0.05 |
| on base, straight | 4.6 / 8.4 / 9.0 | — | 0.88 | 313 / 280 | 0.61 | 0 / 0.91 |
| natural, curly | 4.0 / 3.5 / 5.0 | 9.2 9.2 9.5 10.1 (rest 10) | 0.67 | 257 / 193 | 0.38 | 13.4 / 0 |
| off base, curly | 4.6 / 4.0 / 5.1 | 9.3 9.2 9.5 10.1 | 0.66 | 308 / 213 | 0.40 | 12.1 / 0.05 |
| half off, curly | 8.0 / 6.4 / 5.7 | 10.4 9.0 9.5 10.2 | 0.62 | 277 / 228 | 0.32 | 0.4 / 0.36 |
| on base, curly | 7.5 / 6.0 / 4.7 | 11.1 8.6 9.7 10.1 | 0.61 | 235 / 204 | 0.43 | 0 / 0.55 |
| natural, ringlet | 6.3 / 8.9 / 14.1 | 3.8 3.5 3.6 3.8 (rest 5) | 0.39 | 252 / 225 | 0.48 | 0 / 0.14 |
| half off, ringlet | 7.3 / 8.7 / 14.0 | 4.0 3.9 3.9 4.0 | 0.41 | 288 / 259 | 0.52 | 0 / 0.46 |

The wavy rows are in `study.json`. Their curl gauge cannot be read, because one turn (238 mm) is longer than the hair.

What this says:

1. **Curls survive the full length, as Miller et al. predict.** For R = 10 mm, s_LH is 575 mm, nearly three times
   the hair, and the solve keeps 9 to 10 mm of curl radius in every quarter, root to tip. Ringlets keep 3.5 to 4 mm of
   their 5 mm (−25%). Gravity does not pull 200 mm of curly hair straight. A curl straightens at the root only on hair
   longer than s_LH, which is about 0.6 m for curly hair and 3.6 m for ringlets. **The preloading that `wavy_flow.py`
   uses for loose waves is not needed for curls of this length.**
2. **Curl sets the length, not lift.** The hang ratio (root-to-tip distance over hair length) tracks the curl index:
   0.67 for curly (rest 0.60) and 0.39 to 0.45 for ringlets (rest 0.45). This is shrinkage: 200 mm curly hair hangs
   about 130 mm, and ringlets about 85 mm. Lift moves it by 0.05 at most.
3. **A clamped root alone does not hold a lift.** A single lock at 90° falls over within about 10 mm, because the
   200 mm of hair below it is 4.4 bending lengths long. The axis then stands 8 mm off at 10 mm along (natural: 4 mm).
   On straight hair, a 90° root reaches 13 to 16 mm at 20 to 40 mm, which is below the styled 22 mm of
   `standard-profile.md`. That profile also holds a set over the first 20 to 45 mm. The clamp gives the angle, and the
   height comes from the set or from other hair. On base (135°) stands lower than half off, because the hair leans back
   over its base and falls across the part (91% of the part's roots cross it on straight hair).
4. **Ringlets stand off the head without any lift.** Their axis is 14 mm off the skin at 40 mm whatever the lift,
   because the helix's own envelope keeps the axis about one radius off the skin, and neighbouring ringlets stack.
   For tight curls, root lift barely changes the root height (6 to 7 mm at 10 mm for every lift). The curl is the
   volume.
5. **Curls close the part.** At natural lift, the bare band seen from above narrows from 29.7 mm (straight) to
   13.4 mm (curly) to none (ringlets). Lift closes it further: at 90° with curls it is 0.4 mm, and 36% of the roots
   beside the part reach across it in their first 60 mm. A visible part on curly hair has to be styled in (a set or a
   cut), because it does not hold by itself.
6. **Curls cross much more.** The share of neighbouring roots whose order across the fall flips from root to tip goes
   from 0.19 (straight) to 0.38 (curly) to 0.48 (ringlets). This is expected (ringlets interleave), but it means any
   child interpolation that assumes neighbours stay neighbours will be wrong for curls.

## 3. The spectral rule does not hold for curls as it stands

The rule: hang a small set of guides, fill the rest, and check against a full rod solve on one case. The test case
was a 90° lift with R 10 mm curls (`full_vs_guides.png`).

| | Full solve (1,061 rods) | 128 guides only |
| --- | --- | --- |
| Time | 220 s (3,000 iterations), 310 s (4,200) | 27 s |
| Root height at 10 / 20 / 40 mm | 15.8 / 16.7 / 15.8 | 8.0 / 6.4 / 5.7 |
| Area front / side, cm² | 422 / 353 (380 / 316 at 4,200 iterations) | 277 / 228 |
| Where the guides land, axis mean / p95 | — | 18.5 / 41 mm from the same roots in the full solve |
| Whole field filled from the guides: naive fill (harmonic, per node) | — | axis 27.6 mm, curl radius 6.8 mm (full 9.9, −31%) |
| Whole field filled from the guides: axis plus regrown curl | — | axis 28.2 mm, curl radius 11.1 mm (+12%) |
| **Noise floor**: full solve at 3,000 against 4,200 iterations | axis mean 5.3 mm, p95 11 | |

**Diagnosis: a modelling cause, not a tuning one.** In the full solve, the curls hold each other out. Neighbouring
helices 6.5 mm apart with 10 mm radii interleave and stack, and that doubles the root height and adds about half
again to the volume. Hang only 128 guides, 19 mm apart, and that contact is gone, so each guide falls as if it were
alone. The root-pattern study found that straight guides barely act on each other ("a guide hung alone lands where it
lands in the full hang"). For curls the opposite is true: **the volume of curly hair is hair-on-hair contact.** The
gap between guides and full solve (18.5 mm) is three and a half times the full solve's own noise floor (5.3 mm), so it
is real.

**Two fixes tried, then stopped under the iteration rule.** Both gave each guide a contact radius that stands for the
curls it carries:

| Guide contact radius | Root height at 10 / 20 / 40 / 80 mm | Area front, cm² | Guides vs full, axis mean |
| --- | --- | --- | --- |
| packed lock (2.1 mm) | 8.0 / 6.4 / 5.7 / 8.5 | 277 | 18.5 mm |
| 0.5 R (5 mm) | 10.8 / 10.1 / 9.9 / 18.1 | 330 | 24.3 mm |
| 1.0 R (10 mm) | 16.1 / 18.4 / 21.9 / 37.3 | 546 | 36.0 mm |
| full solve | 15.8 / 16.7 / 15.8 / 17.0 | 422 | — |

At 1.0 R the root height matches, but volume overshoots by 30% and the hair stands up along its whole length. No
single radius matches the full solve's profile, and the per-guide placement gets worse as the radius grows. Per the
stopping rule, no third round was run.

**What the fill test says.** Filling per node averages ringlets that are out of phase, so the curls flatten by 31%.
Filling the axis and regrowing each strand's own curl about it keeps the radius (+12%), and that is the right
decompression for curls (Perm, He et al. 2024: curl lives in the high frequencies along the strand). Its placement
error is no better, though, because it inherits the guides' 18 mm.

## 4. Recommended next steps (John's call)

1. **Hang curly hair with every lock for now.** At 1,061 locks a case costs 4 to 5 minutes, which fits a round. The
   16-case sweep at full resolution is about 75 minutes, so it needs John's go.
2. **Make guides carry the hair they stand for as a fill, not a fatter rod.** Hang the guides inside `hang_rods`'s
   density field, with each guide's volume set to the helix envelopes of the curls it stands for (π (R + r)² per
   length of axis, times its ringlet count), calibrate the rest fill on this full solve, and check it on a second case
   (natural lift, ringlets). This is the hair version of a coarse grid with a pressure term (Quaffure 2024's density
   term; Bando et al.'s SPH hair). EXPERIMENTAL until checked.
3. **Judge curly settles statistically.** Use root height, volume, curl radius kept, the part and the crossings, not
   per-strand position. The full solve itself moves 5 mm a strand between 3,000 and 4,200 iterations. In a contact-held
   mass, where one ringlet lands is not a stable quantity, and its envelope is.
4. **A styled part on curly hair needs a set.** Per finding 5, use `standard_profile`'s set weights over the first
   20 to 45 mm near the part, or cut the part in.
5. **Reference.** There is no creator curly style yet, so these settles have no ground truth to trace. Before a curly
   style is built, measure a reference photo with `refmeasure` (curl diameter against head height, shrinkage, root
   height at the part) and export the creator's style.

## 5. Limits

- The front roots are combed forward-down by the comb field, and with no style cut the curls fall over the face.
  That is a style question, not a solver fault.
- A few guides leave nearly horizontally where the comb meets the face, and show as strays in `sweep_grid.png`.
- The curly guide solves end at 0.15 to 0.19 mm a step (straight hair: under 0.001), within `tail_lock_rods`'
  0.5 mm limit, but the full solve still drifts (section 3, noise floor). For a final settle, raise the iterations and
  log the drift.
- Hair-on-hair friction is not modelled (only contact), so the real stacking may hold more volume than this.
- The curl indices and the 10 mm curly radius are EXPERIMENTAL. The 5 mm ringlet radius and the 24 mm wave are
  sourced.

## 6. Slight waves instead of curls (John 2026-12-18: "That's too much curly, slight wavy hair")

The curls were swapped for the Face Creator's own wave as ground truth (main.js `wavyMass`, as `wavy_flow.py` reads it):

- **Wave shape:** an elliptical helix 0.034 by 0.040 HH, mean height 8.1 mm, with a wavelength of 110 to 180 mm (140 mm
  used here).
- **Where it starts:** it grows in by depth from z 0.30 down to −0.05 HH (jaw level). The last inch is left straight.
- **A slighter wave** at half the creator's height is also tested (EXPERIMENTAL).
- **Hair length:** 300 mm (STYLE). On 200 mm hair the creator's wave barely starts, because it begins at jaw level.

A wave this loose straightens under its own weight: Miller's helical length is only 29 mm. So the rest wave is
preloaded by 1 + h / (Lb³ k²), as `wavy_flow` does (h is the hair hanging below the point, k the wavenumber).
Figures: `wave_grid.png`, `wave_full_vs_guides.png`, `settle-waves.png`, `study-waves.json`.

### Sweep (128 guides, about 37 s a case)

| Lift, wave | Root height at 10 / 20 / 40 mm | Wave height kept (rest) | Hang ratio | Area front / side, cm² | Order swaps | Part open, mm / crossing |
| --- | --- | --- | --- | --- | --- | --- |
| natural, creator | 0.4 / −0.2 / −0.1 | 5.6 (8.1) | 0.96 | 224 / 254 | 0.19 | 29.7 / 0 |
| off base, creator | 1.2 / 0.5 / 0.4 | 5.6 | 0.96 | 242 / 272 | 0.29 | 29.5 / 0 |
| half off, creator | 8.1 / 6.7 / 6.0 | 5.6 | 0.93 | 324 / 373 | 0.20 | 0.2 / 0.05 |
| on base, creator | 3.5 / 2.5 / 1.5 | 5.6 | 0.89 | 370 / 374 | 0.57 | 0 / 0.91 |
| natural, slight | 0.5 / −0.2 / −0.3 | 3.1 (4.1) | 0.98 | 237 / 249 | 0.16 | 29.7 / 0 |
| half off, slight | 7.7 / 6.7 / 5.2 | 3.1 | 0.95 | 332 / 365 | 0.10 | 0.7 / 0.05 |

Wave height is the median distance from the wave's axis over the lower half of the hair. That range includes the
grow-in, so the full rest height is not reached there.

- **A slight wave doesn't move the roots.** Lift sets root height, volume and the part exactly as it does for
  straight hair. The wave keeps about 70% of its rest height in the lower half at every lift.
- **On base (135°) sends the top hair across the part** (91% of the roots beside it cross) and lies lower than half
  off. For a lifted look that keeps a part, half off base is the setting.
- A wave adds almost no crossing (0.10 to 0.20, the same as straight) and barely shortens the hair (hang ratio 0.93 to
  0.98).

### Guides against the full solve (1,061 hairs, 317 s each)

| | Natural lift | 90° lift |
| --- | --- | --- |
| Root height at 10 / 40 mm, full | 9.4 / 10.1 | 28.4 / 31.8 |
| Root height at 10 / 40 mm, 128 guides | 0.4 / −0.1 | 8.1 / 6.0 |
| Wave height, full / guides | 5.8 / 5.6 | 5.8 / 5.6 |
| Guides vs full, axis mean / p95 | 8.9 / 17.5 mm | 32.0 / 53.2 mm |
| Filled head, naive per-node fill (axis mean) | 8.8 mm | 29.5 mm |
| Filled head, axis plus regrown wave (axis mean) | 12.9 mm | 30.9 mm |
| Area front, full / guides | 366 / 224 cm² | 538 / 324 cm² |

**This sharpens the section 3 diagnosis.** The guides get the wave itself right (5.6 against 5.8 mm). What they miss
is the hair's own stack under the roots, and that gap grows with the lift: 9 mm at natural lift and 32 mm at 90°. In
the full solve, 90° roots hold each other up 30 mm off the scalp. That matches `standard-profile.md`'s half-off-base
target (T = 25.6 mm, 22 mm at 20 mm along) without any set. On their own, the guides fall to 6 to 8 mm.

So the missing piece is not curl-specific. **Any lifted root needs the hair under it.** Section 4's step 2 stands:
hang the guides on a fill field of the hair they stand for (`hang_rods`' fill and `under`, which `standard_profile`
already uses). For slight waves the naive per-node fill is the better of the two fills (8.8 against 12.9 mm), because
a slight wave averaged out of phase loses little.

### Noisy waves (John 2026-12-18: "add some noise, too regular waves", on the 90° full solve)

`creator_wave_noisy` breaks up the regular wave in two layers. Figure: `noisy_vs_regular.png`.

- **The creator's own variation (SOURCED, `wavy_flow.creator_wave`).** Each section round the head gets its own
  wavelength, 0.5 + 0.08 × section HH (110 to 180 mm), and its own phase.
- **Per-lock noise (EXPERIMENTAL, `WAVE_NOISE`).** Height varies by ±30% and wavelength by ±15%, and the phase is
  jittered by ±0.3 rad.
- **Along each lock (EXPERIMENTAL).** The bend varies by ±30% through a smooth three-sine field over one wavelength.
  Lasisi 2016 measure each hair's largest and smallest curve diameter, but do not print the spread.

Full solve at 90° (329 s), against the regular wave:

- Wave height in the lower half: 4.9 mm against 5.8 mm.
- Root height: 28 to 34 mm against 28 to 34 mm.
- Front area: 544 against 538 cm².
- Order swaps: 0.24 against 0.22.

The noise changes the look of the lengths and nothing at the roots. The guides alone still miss the root stack in the
same way (31.8 mm axis mean), which is section 6's open step.

### The fill field (written; calibration waits for the Rust solvers, John 2026-12-18)

`tools/hair/curly_roots/fill_field.py` gives each guide the hair it stands for as volume. Each node deposits its
hairs' fibre volume on a 4 mm grid (blurred 2 mm), and where the fibre share is over the loose-hair rest, the node is
pushed down the gradient of the excess (Quaffure 2024's density term; Petrovic et al. 2005). It plugs into
`tail_lock_rods` as the head contact (`curly_study.py --fill K`), so the solver needs no change. Figure:
`fill_field.png`, with sections of the field for the full solve, the guides alone, and the guides in the field.

- **The rest is loose hair, not a packed lock.** On the 90° full solve the hair fills only 1.6% of the volume (median;
  90th percentile 3.3%). The same 128 guides concentrate it to 8.9%, so lifted hair is about 98% air. The standard
  profile's 0.165 is the packing inside a lock. As a rest value it never pushed: the first smoke test peaked at 0.035
  and did nothing. REST_LOOSE is 0.02 (CALIBRATED on that solve).
- **Smoke test** (128 guides, 90° lift, noisy wave, draft K 1.5e-3, 42 s): root height 10.4 / 9.7 / 9.1 mm at
  10 / 20 / 40 mm. That is against 7.7 / 7.1 / 6.4 with no field and 28 / 30 / 32 in the full solve. The field lifts
  in the right direction, and K still needs calibrating.
- **Next**, on the Rust solver: calibrate K on the 90° full solve (root height and front area), then check it with no
  change on the natural lift's full solve (9 to 10 mm, 366 cm²).

## 7. The fill field, calibrated and checked (Rust lock solver, 2026-12-18)

These runs use `tail_lock_rods` on the Rust backend (PR 140, merged). The guides take 52 to 59 s each, most of it in
the Python head-and-fill callback. A full 1,061-lock solve with the Python head callback took 809 s, slower than numpy's
317 s, because the callback runs on all 80,000 nodes every iteration. The fill strength K was calibrated on the 90°
full solve, and then the natural lift was checked with K unchanged. The reference is the full solve of each case.
Figure: `fill_check.png`.

**Calibration at 90° lift** (128 guides; the full solve is numpy, 1,061 locks):

| K | Root height at 10 / 20 / 40 / 80 mm | Area front / side, cm² | Width at chin / temple, mm |
| --- | --- | --- | --- |
| none | 7.7 / 7.1 / 6.4 / 6.4 | 336 / 355 | 210 / 203 |
| 3e-3 | 13.2 / 13.1 / 12.1 / 12.1 | 358 / 408 | 228 / 219 |
| 6e-3 | 16.9 / 16.9 / 17.1 / 18.8 | 397 / 471 | 238 / 232 |
| 1.2e-2 | 22.7 / 23.5 / 24.4 / 27.3 | 496 / 550 | 285 / 255 |
| **2e-2** | **27.3 / 29.3 / 32.4 / 38.7** | **577 / 642** | **318 / 295** |
| 2.4e-2 | 29.1 / 31.4 / 34.4 / 41.2 | 580 / 657 | 325 / 304 |
| full solve | 28.4 / 30.1 / 31.8 / 34.0 | 544 / 533 | 256 / 261 |

**Check at natural lift, K = 2e-2 unchanged** (full solve on Rust, 1,061 locks):

| | Root height at 10 / 20 / 40 / 80 mm | Area front / side, cm² | Width at chin / temple, mm | Part open |
| --- | --- | --- | --- | --- |
| guides alone | 0.4 / −0.3 / −0.1 / 0.9 | 230 / 253 | 185 / 179 | 29.7 mm |
| guides in the field | 12.2 / 13.2 / 14.9 / 19.4 | 405 / 434 | 272 / 238 | 36.1 mm |
| full solve | 9.4 / 9.6 / 10.0 / 12.5 | 372 / 286 | 215 / 201 | 5.1 mm |

What this says:

- **The theory holds at the roots.** With each guide carrying its hidden hair as volume, 128 guides reach the full
  solve's root height. At 90° they are within 1 mm at 10 to 40 mm along (the error was 22 mm without the field). At
  natural lift, with the same K, they are 3 to 5 mm over (it was 9 to 10 mm under). The guides now stand up from the
  same cause as the full head: the hair under them.
- **It overshoots lower down.** At 80 mm along it is 5 to 7 mm over. The sides and the chin come out 20 to 50% too
  wide (side area 642 against 533 at 90°, and 434 against 286 at natural). One rest value pushes the whole length
  equally, but in the full solve the lengths gather where the hair converges, which shows in the fill sections as a
  higher fill below the ears (90th percentile 0.033 against 0.016 at the median). Next: let the rest follow the hair's
  convergence (the rest by height, or the full solve's fill as a function of arc length), or fade K along the hair
  beyond about 80 mm. One more calibration round would settle it.
- **The natural part does not open in the guides.** The full solve's part is 5 mm open and the guides' is 36 mm, the
  same as without the field. With 128 guides there are no hairs right beside the part, so a part needs its own guides
  or the band-limited fill with the part-aware graph (`root-patterns-and-guide-compression.md`).

### Round 2: the rest follows the length (John: "Solve")

**What was measured.** In both full solves, loose hair packs more densely along its length than at the root (median
fibre share by arc length):

- At 90° lift it rises from 0.010 at the root to 0.021 by 140 mm.
- At natural lift it rises from 0.011 to 0.031, and to 0.037 near the tips.

One rest for the whole hair therefore under-asks at the root and over-pushes the lengths. The rest now follows the
90° profile (`fill_field.REST_PROFILE`, CALIBRATED on that case; `--fill-profile`). K was then raised to win back the
root height. The natural lift was the check, with the same settings.

| Setting | 90° root height at 10 / 20 / 40 / 80 mm | 90° area front / side, chin, temple | Natural root height | Natural area front / side, chin, temple |
| --- | --- | --- | --- | --- |
| full solve | 28.4 / 30.1 / 31.8 / 34.0 | 544 / 533, 256, 261 | 9.4 / 9.6 / 10.0 / 12.5 | 372 / 286, 215, 201 |
| flat rest, K 2e-2 (round 1) | 27.3 / 29.3 / 32.4 / 38.7 | 577 / 642, 318, 295 | 12.2 / 13.2 / 14.9 / 19.4 | 405 / 434, 272, 238 |
| profile, K 2e-2 | 15.6 / 15.5 / 15.0 / 15.5 | 389 / 443, 241, 231 | 5.0 / 4.4 / 4.2 / 6.1 | 278 / 307, 210, 192 |
| profile, K 3.5e-2 | 20.7 / 21.3 / 21.3 / 22.5 | 424 / 503, 252, 240 | 8.1 / 8.4 / 8.2 / 9.2 | 322 / 343, 224, 206 |
| **profile, K 5e-2** | **24.2 / 25.1 / 26.2 / 29.5** | **488 / 569, 281, 264** | **10.6 / 11.0 / 11.3 / 13.3** | **329 / 401, 233, 212** |

**Result.** With the profile and K 5e-2, both lifts are close at once:

- At natural lift the root height is within 1 mm.
- At 90° it is 4 to 6 mm low.
- The widths are within about 10% (the flat rest was 24 to 27% wide at the chin).

Two misses remain: the natural side area is still 40% over, and the 90° front area is 10% under. Figure:
`fill_fade.png`. Each run takes 45 to 52 s on the Rust backend, with two jobs at a time (RAYON_NUM_THREADS 1 or 2).

**Stopping here, per the iteration rule.** Two rounds improved the numbers. Pushing the 90° roots higher would widen
the natural lift again, because one profile cannot fit both lifts exactly (their own profiles rise by 2.1× and 2.8×).
A better fit needs the rest to depend on how the hair lies (lift, or the local fill of the drawn lines), not on a
tuned constant.

## Stages and timings

| Stage | First run | Cached |
| --- | --- | --- |
| scalp, roots, sdf, walk, guides | 7.5 s | under 0.1 s |
| one case, 64 guides | 14 s | load |
| one case, 128 guides | 25 to 39 s | load |
| full solve, 1,061 locks | 220 s (3,000 iterations) | load |
| gauges and figures for the whole sweep | 4 s | — |

`--quick` runs 64 guides and three cases (under 1 minute cold). A whole warm rerun takes 4 seconds.

## Sources

- Miller, J. T., Lazarus, A., Audoly, B. and Reis, P. M. 2014. Shapes of a suspended curly hair. PRL 112, 068103.
- Bertails, F. et al. 2006. Super-helices for predicting the dynamics of natural hair. SIGGRAPH.
- Lasisi, T., Ito, S., Wakamatsu, K. and Shriver, M. 2016. Quantifying variation in human scalp hair fiber shape and
  pigmentation (AMNH). Table 2 curvature.
- De La Mettrie, R. et al. 2007. Shape variability and classification of human hair: a worldwide approach. Human
  Biology 79(3). Loussouarn, G. et al. 2007. Worldwide diversity of hair curliness. Int J Dermatol 46 Suppl 1. The
  curl meter and the curl index, as summarised in PMC5453415.
- Thibaut, S. et al. 2005. Human hair shape is programmed from the bulb. Br J Dermatol 152.
- He et al. 2024. Perm (arXiv 2407.19451). Stuyck et al. 2024, Quaffure (arXiv 2412.10061).
- Salon base control: Zoltan, eHair College lesson 5 (via `standard-profile.md`).
- Robbins, Chemical and Physical Behavior of Human Hair, ch. 9 (via `tail_lock_rods.py`).

## 8. Simple curtain bangs (first pass)

`curtain.py` styles a curtain fringe on the natural-lift full solve (noisy creator wave). Styled hair is combed,
not solved (CLAUDE.md, hair grooms rule 2).

- Section: a triangle off the centre part, apex 60 mm behind the hairline (creator bang depth, SOURCED from
  CLAUDE.md), 45 mm half-width at the hairline (EXPERIMENTAL; Ogle School and Behind the Chair place curtain
  sections as a triangle off the part, with the cheekbones as the guide).
- Each root keeps its settled exit direction, joins the creator's bang strand (lock −1, ranked by tip x) with a
  Hermite curve over 18 mm, then follows that strand to its end, which is the cut. One side is combed and mirrored
  (`SET_SYMMETRIC_SIDE`). Strands are pushed 1 mm clear of the skin.
- Result: 51 section roots, 28 kept and mirrored to 56 bang lines, 67 creator strands per side. Bang length
  80/128/146 mm (p5/p50/p95); tips at 0.40/0.57/0.68 HH, so the fringe opens at the brow and sweeps to the cheekbones.
- `creator_truth` against the Warden style (whole head, IoU front/45/90/135/180): 0.58/0.59/0.65/0.70/0.67. The
  fringe follows the creator's blue lines over the forehead. Most of the magenta is at the sides and ends, where
  the Warden is longer and fuller than this 300 mm study hair, not in the bangs.

Run: `python3 tools/hair/curly_roots/curtain.py HEAD CREATOR.json.gz SETTLE.pkl OUT`, then `draft.py` for the clay sheet.

### Field-aware cut (John 2026-12-18: "New field aware bang cut is required so you preserve continuity and smoothness with side flow")

The first pass switched hair from the solve to the bang comb at a hard triangle edge and mirrored one side, so the
bangs and the side hair met with a step. The field-aware cut replaces the switch with a weight field:

- **Weight:** w = 1 inside the triangle, falling to 0 across BLEND_MM = 20 mm outside its edge by Yu 2001's smooth
  cosine transition (Modeling realistic virtual hairstyles, Eq. 2). BLEND_MM is EXPERIMENTAL, about 3 root spacings.
  A band centred on the edge thinned the fringe to 27 core lines, so the band sits outside the section.
- **Direction:** each line is (1 − w)·solved line + w·bang comb, by arc length. Past the bang's end the comb carries on
  along the solved shape, so a part-bang line flows on into the side hair.
- **Target:** the creator strand is read as a continuous field. The root's position across the section picks a
  fractional rank, which blends the two neighbouring strands.
- **Cut:** the length grades from the bang's to the solved length with the same w (Ogle School step 4, point-cut
  shortest to longest to blend into the surrounding hair).
- **No mirror:** each side combs its own roots to the creator's strands on that side.

The gauge compares lines with their 6 nearest roots on the same side of the part. It reports how much farther apart
they are at 30/60/90 mm than at the root, and the jump in cut length (median / p95, mm):

| cut | spread 30 | spread 60 | spread 90 | length jump |
| --- | --- | --- | --- | --- |
| untouched solve | 1.4 / 6.9 | 2.2 / 11.0 | 2.4 / 13.2 | 0 / 0 |
| hard section | 1.9 / 31.7 | 3.1 / 42.5 | 6.3 / 45.6 | 16 / 171 |
| field, band centred | 2.2 / 22.7 | 3.3 / 28.8 | 3.9 / 33.1 | 26 / 95 |
| field, band outside (kept) | 2.7 / 19.9 | 3.1 / 34.7 | 4.0 / 39.4 | 24 / 80 |

Some spread is the style itself: a curtain opens away from the side hair. The tail against the untouched solve is
the part of the cut that still breaks the flow.

## 9. From the curtain to the accepted look (2026-12-18 and 19)

Each step names John's words, the tool and the number that decided it. Renders are clay check-quality jobs in the
shared queue (#557 to #573).

| step | what changed | tool | the number |
| --- | --- | --- | --- |
| second whorl | a whorl at the front of the part (0, -14 mm, spin 90, r 18) plus a saddle, so the curtain's flow comes from a root pattern and not a comb | `root_patterns/study.py` pattern `curtain_whorl`, `comb_whorls` | bare crown cells 36-42 -> 1-3 (with scalp roots) |
| scalp-rooted children | drawn hairs rooted over the scalp by density x area, each taking the inverse-square blend of 3 rods' axes plus its nearest rod's whole wave | `blender_render.scalp_children` | wave on the children 5.8 mm against 6.6 on the rods; blending whole rods had flattened it |
| locks | hair drawn toward its rod's axis from 15 to 45 mm, 50% (John's pick) | `LOCK_FROM_MM`, `LOCK_FULL_MM` | |
| root-length noise | each lock's length x U(1 -/+ 0.1), so ends stagger from the root, not by a cut | `curly_study.WAVE_NOISE['length']` | lock lengths 273 / 299 / 327 mm (p10/50/90) |
| tapered bang finish, eye cut, pull aside | slide and point cut along the bang's flow (Kenra); strands into the eye window cut at the brow; the one bang on the midline recombed onto a neighbour | `curtain.py` `eye_cut`, `pull_aside`; `BANG_TAPER` | 11 rods cut, children over the eyes 105 -> 0 |
| cohesion (tried, then dropped) | friction between neighbouring locks in the solve | `solvers/hair/lock_cohesion.py` | tip spacing 25.5 -> 18.8 mm; John: too much. The forks it cured came from the drawn hair, not the rods |
| Blender declump | drawn hair from Blender's own nodes (Interpolate Curves nb 2, Clump 12 mm F 0.35 and 4.5 mm F 0.45, Noise 0.25 mm) with an unclumped build blended in by hand (XGen clump mask) | `curly_roots/blender_declump.py` | declump 0.5 chosen; nb 2 averages out-of-phase waves, so the wave weakens |
| grown bevel | the flips (stylists' kick-out: ends landing on the shoulder) fixed by a length field over the scalp, not a cut: under layer ends 10 mm above its shoulder contact, top layer 15 mm longer, smoothed 6 mm, then a full re-solve | `curly_roots/length_field.py`, `curly_study --shorten` | 324 locks touched the shoulder 32 mm past contact; ends past 150 mm out 10 -> 6 (cut) -> 0 (grown) |
| soft blunt (tried) | clumps faded over the last 30 mm, 4 mm end jitter, bevel bend | `blender_declump --finish soft_blunt` | ends fuller; John chose another finish |
| mirror | the side John chose (+x, the right of the front picture) copied to the other side below the jaw, 25 mm off the part | `blender_declump --mirror 1` | 17,737 children; mirrored roots within 1.4 mm of real roots (p99) |
| teased needles (accepted) | each hanging lock's hairs drawn 85% onto the lock's mean tip over the last 40 mm | `blender_declump --finish tease` | neighbouring tips 1.9 -> 0.4 mm apart |

The accepted look (#573): `curly_study.py HEAD OUT --cases natural:creator_wave_noisy --full-check
natural:creator_wave_noisy --root-profile PROFILE` (734 s, cached), then `curtain.py`, then
`blender_declump.py ... --declump 0.5 --finish tease --mirror 1`.

### The root profile

`curly_roots/root_profile.py save` writes the roots, their exit frames (natural lift, `curtain_whorl`), each lock's
length (wave length, root-length noise, grown bevel) and hairs to
`hair-rebuild/standard-profile/curly-root-profile/root-profile-curtain_whorl-natural.npz` (with a `.json` of its
settings). `curly_study.py --root-profile FILE` imports it: it checks the head gives the same roots, then sets the
pattern and the length field from the file. Checked: the import loads the accepted solve from its cache, and the
profile's lengths match the solved rods to 0.0 mm.
