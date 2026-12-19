# The eye build and the face solve in Rust

John (2026-12-18): "add the current eye reparameterization and resolver to rust". Ported from the face thread's branch
(`claude/project-thread-vydjwc`) at commit 632cbd7 (plicaEdge, rejected and off by default, ported too; the lid_tag is in
the shared tail): the conjunctiva's
sheet, the lid margins and the inner corner solved as one shell (`sleeve=1`, coupled), the corner hung from the
lacrimal crest (`crestFixed`), the margin's lacrimal part (`lacrimal`), the rounded medial angle (`enRound`).

## What is in Rust

`tools/solvers/face/face_rs/src/eye.rs` is eye_region.build's mould path (`mould=1`, the one eye_mould.py runs) from
the head to the solved grid, with the same parameters, the same constants and the same order of operations:

- the parameterization: lid_seat.outline (the opening's cubic lids), eye_hollow's curves (rim_rho, rim_back,
  rim_tissue, brow_up, fat_pad), eye_region.columns (corner rounding, enRound, the nasal zone), surf (eyeball, lacus
  round, lacus plane), the cornea's bump off the eyeball's mesh;
- the armature: the brow's move and lift, the bony rim's lean solve, the rim's skin kept in Kim 2017's range, the face
  outside brought along, the crest-hung corner, the lid's rows (margin, lip, lacrimal part and papilla, plate), the
  conjunctiva's sheet (meniscus, caruncle swell, plica) and the caruncle's mass sized from the lid gap;
- the resolver: eye_mould.stages' masses (eyeball and cornea, tear film, the sheet's tuck, the caruncle, the rim's
  tissue, the brow's fat pad, the face outside the rim, the inner corner's seat, the old ridge, the ligaments and the
  nose side's attachment, the plate and sheet drawn to where they were laid) and lid_shell.relax_soft (bending plus
  tension plus the springs, damped, faer's Cholesky with the pattern analysed once), the moulding and then the carve.

The mesh's own work stays in Python: loading, the eyeball's sphere fit (scipy), the gaze turn, and eye_region's tail
(the cut, the stitch, the fornix, the conjunctiva's tag), now the function `eye_region._finish` that both paths call.
The older order (`mould=0`: the hollow, then the lids into it) is not ported; it runs in Python as before.

`tools/solvers/face/face_rs/src/solve.rs` is face_solve's cotangent Laplacian and its one solve (x and y, then z with
the ligaments' active set and the pads' volumes held by multipliers). face_solve.py computes the targets and weights
as before and hands them over.

`FACE_BACKEND=python` keeps the Python reference for everything; auto (the default) uses Rust when face_rs is installed.
fast.py now treats the crate's source folder, which Python imports as an empty package when run from
tools/solvers/face without the wheel, as not installed (the face thread had to run with FACE_BACKEND=python for that).

Constants: every one is declared once in `eye.rs`'s `k` module with its source as eye_region.py, eye_mould.py,
lid_seat.py and eye_hollow.py give it, and `tools/solvers/tests/test_eye_rs.py` fails if any differs from the Python
value (61 compared). No model value was changed.

## Stages and cache

Each stage is cached in the output's `cache/` folder as `rs_<stage>_<key>.bin`, the key a hash of the stage's own
inputs (the head, the eyeball, the side, the parameters it reads, the upstream key and the crate's source):

| stage | cold s (one eye) | loaded s | re-runs when |
|---|---|---|---|
| armature (rays, curves, rows, sheet, caruncle) | 0.07 to 0.09 | 0.001 | the head, the eye or any parameter but carveDepth and carveRows |
| mould (300 iterations) | 1.7 to 1.9 | 0.0001 | the armature |
| carve (120 iterations) | 0.7 | | the mould, carveDepth, carveRows |

Both eyes, the Warden, the current settings: 6.2 s cold, 1.24 s with every stage loaded (JSON and the stitch). A
change to carveDepth re-runs only the first eye's carve (1.4 s); the second eye is built on the first eye's output, so
its head changed and it runs whole (3.3 s). Python's own mould key holds every numeric parameter, carveDepth
included, so there a carve change re-runs the moulding too.

## Check (`face_rs/check_eye.py`, numbers in /mnt/project-files/eye-rust-port/check_eye.json)

The Warden from `face-creator.html` (dump-geo.cjs), `sleeve=1 crestFixed=1 eyeAhead=0 nasalIn=12 nasalOut=45
lacrimal=1 enRound=6`. Python is FACE_BACKEND=python (scipy, trimesh). 4 cores.

| | Rust against Python, max / p99 mm |
|---|---|
| the curves on 40 random settings inside the sourced bounds (outline, columns, surf) | 6e-14 |
| the armature on the Warden (G0, rim, zR, caruncle) | 3e-14 |
| one eye's moulding, padFull=0, after 1 / 20 / 300 iterations | 2.1e-11 / 6.2e-11 / 8.5e-11 |
| both eyes end to end, padFull=0 (the head written out; the lid and conjunctiva tags equal) | 1.0e-10 / 7.2e-11 |
| the same with plicaEdge=1 (which itself moves the head up to 2.8 mm) | 1.0e-10 / 7.2e-11 |
| both eyes end to end, the pad as set | 0.088 / 2.9e-4 |
| face_solve (same goals; same active set rounds 445, 149, 72, 52, 20, 8, 1, 0; same pad pressures) | 4.6e-12 / 5.9e-13 |
| cotan on a test sphere | 1.3e-15 |

The 0.088 mm with the pad on is Python's own, not the port's. The brow's fat pad is a contact tested with
`tq < 1`, where tq is the point's place along the line from the crease to the rim's skin, and the rim's row starts
exactly on that line's end: tq is |ch|^2 / |ch|^2 there, 1 to the last bit. On the Warden 25 of the 84 padded
columns count the rim's row as inside; moving the rim's depth by 1e-14 mm flips 24 of them in Python alone. Already
after one iteration the two differ by 0.011 mm there, and the contact loop does not settle in its 300 iterations (last
move 0.0047 to 0.0059 mm against its 0.004 tolerance), so the difference grows to about 0.09 mm, as it does between
Rust and Rust with the head moved 1e-12 mm (0.05 mm). With padFull=0 nothing sits on such an edge and the two agree to
1e-10 mm through all 300 iterations and the carve. A fix (the pad's test as `tq <= 1`, or the pad's line ending just
past the rim's row) would change the model, so it is left to the face thread.

One more finding from the random settings: at 7 of 40 in-range settings the opening's outline table folds back near
the inner corner (its angles stop rising), and numpy's interp then picks a segment by its search order. The port does
the same (numpy's search with its carried guess), so it agrees there too; the fold itself is the outline's.

## Timings (the same run)

| | Python s | earlier face_rs (Cholesky, rays) s | Rust s |
|---|---|---|---|
| both eyes (eye_mould without gauge and clay) | 47.2 | 11.2 | 6.2 (1.24 cached) |
| one eye's moulding, 300 iterations | 15.0 | 3.2 | 1.8 |
| face_solve | 23.5 | 3.4 | 3.3 |

face_solve gains nothing more from the port: with the earlier face_rs its time was already the Cholesky's and the
heightmaps' (2.2 s against 2.3 s for the solve stage).

## Build

    cd tools/solvers/face/face_rs && maturin build --release && pip install target/wheels/face_rs-*.whl
    python3 tools/solvers/tests/test_eye_rs.py
    python3 tools/solvers/face/face_rs/check_eye.py GEO.json WORKDIR sleeve=1 crestFixed=1 ...      # about 4 minutes

The WASM build was not run here (no wasm32 target installed); eye.rs uses nothing the WASM build lacks but the cache
files.

## The rules-based lining (`lining=1`, EXPERIMENTAL, work in progress)

`lining=1` with `sleeve=1` replaces the 8-row sleeve and the soft branch with one sheet per column, solved from rules in
`face_rs/src/lining.rs` (Rust only so far; the Python path has no `lining=1` yet). Knobs: `liningAbd` (degrees at which
the sheet is taut, E, 9.5), `gazeAdd` (adduction +, abduction −), `liningRows` (64), `liningRmin` (0.3 mm), `liningGap`
(0.2 mm, also the sheet's thickness), `liningIters` (3000). Cached as the `lining` stage, keyed on the carve.

Rounds on the Warden, side +1, settings sleeve=1 crestFixed=1 eyeAhead=0 nasalIn=12 nasalOut=45 lacrimal=1 enRound=6:

| round | change | fold height | pocket | least concave radius | last move | lining s |
|---|---|---|---|---|---|---|
| 1 | slack spread over the whole on-ball run, bending weight 0.02 | 0.63 | 0.50 | 0.157 | 0.0126 | 21.5 |
| 2 | bending from thin-plate theory t²/12(1−ν²)h², slack ramped in over 600 iterations | 0.60 | 0.51 | 0.196 | 0.0076 | 26.9 |
| 3 | the ball carries its conjunctiva: slack only on the free run (lacus, caruncle, 2 mm of plica), tied past it | 0.50 | 0.62 | 0.207 | 0.0071 | 21.8 |
| 4 | sheet on the caruncle and the lacus floor seated (rule 4); the free run seeded in its first clamped buckling mode, A = 2 sqrt(slack Lf)/pi (Hutchinson and Suo 1992), `liningSeed` | 1.88 | 0.33 | 0.072 | 0.008 | 21.6 |
| 5 | tear-film adhesion: surfaces within a meniscus height (0.3 mm, Wang 2008) drawn together | 1.79 | 0.38 | 0.058 | 0.067 | 29.0 |

Round 3 put the fold in the right place (where the sheet leaves the ball at the caruncle), but the slack does not turn
into one fold. Path lengths show 30 to 70 % of the 2 mm slack is taken as compression, and in adduction (4.1 mm slack)
it breaks into small steps; abduction (no slack) gives about the same fold height and pocket, so those numbers come from
the caruncle's mound and the end rows, not from the slack. Diagnosis: the solver. The quasi-static projective-dynamics
solve starts flat against the ball and settles in the nearest local minimum (many small wrinkles); it also does not
converge in 3000 iterations. Next: seed the fold from the compressed sheet's lowest buckling modes and finish with a
Newton solve on the same energy. Section sheet: `/mnt/project-files/eye-rust-port/lining-sections-round3.png`.

Rounds 4 and 5 (John: "sure try it"). The seed turns the slack into one fold, and the fold now grows with gaze (fold
height 0.40 mm in abduction, 1.79 in primary, 2.58 in adduction), but it stands straight up off the lacus as a wall
1.8 to 2.6 mm tall, in front of the lid margins, and bridges back to the ball instead of lying on it. Adhesion does
not lay it down: the seed already put it out of capture range. Diagnosis: modelling. Nothing presses the fold onto the
ball; in the real corner the lids close the conjunctival sac over it and the plica lies against the globe inside the
lacus. Next: the lids' inner surfaces as a one-sided contact (the sac's other wall), so the fold has to lie down;
also check liningAbd, whose 2 mm of slack in primary gaze is a guess. Sheet: `lining-sections-round5.png`.

John's read of the colour close-ups (2026-12-19): "the groove is correct", "the ball is not". The caruncle came out a
ball because eye_region sizes its mass to the lids' gap, so its half-axes are nearly equal (1.62, 1.72, 1.62 mm).
The lining's caruncle now takes the measured shape, "a soft, pink, ovoid body, about 5 mm high and 3 mm broad"
(Levy et al. 2009, Eye 23:1004), standing 1.5 mm (CAR_STAND): half-axes 1.5, 2.5, 1.5 about the same centre
(`liningCarOvoid`, default on with lining=1; the mould's own caruncle contact is unchanged). Its top and bottom run
under the lid margins, as the lacus there is 4.04 mm high. Fold heights after: 0.40 / 1.83 / 2.69 mm (abduction /
primary / adduction). Sheet: `lining-caruncle-ovoid.png`.

Round 6 (John: "fix the fold"): `liningSeed=2` starts the slack folded over on the ball, a flap over a pocket
(the plica: free border toward the cornea, cul-de-sac behind; pocket = slack / 2). Adduction pocket 1.65 mm.
Round 7 (John: "multi dimen deformed ... solve the outer creases as well"): `liningRest=1` takes the rest state from
the ball's turn about its vertical axis (the carried sheet turned by liningAbd + gazeAdd, the free run blended across),
so rest lengths along and across the columns both carry slack and the fold creases around the corner as well as
inward. Numbers (abduction / primary / adduction): fold height 0.40 / 0.68 / 0.65 mm, pocket 0.41 / 0.50 / 1.38 mm,
least concave radius 0.03 to 0.05 mm (rule 0.3, not met), not converged at 3000 iterations (last move 0.013 to 0.017).
Sheet: `eye-colour-2d-fold.png`.

Rounds 8 to 10 (John: "why is this not smooth", "what are these remaining stretches and tears"). Measured the stretch
of every connection against the laid sheet. The worst tear (a 0.45 mm edge pulled to 3.8 mm, 8.7x) was there with no
slack at all: the sheet over the caruncle was pushed out radially from the mass's centre, throwing neighbours apart.
It is now draped (each point lifted along the floor's normal to the mass's top, a graph over the floor): worst
stretch 8.7x -> 1.9x, tightest crease in abduction 0.03 -> 0.19 mm. The fold is now one crescent (`liningSeed=3`):
the run on the ball from where the sheet meets it folds by one rule with the pocket smoothed round the ring, so its
free border is one curve from the upper fornix to the lower (Entokey "Conjunctiva": "more or less vertical", concave
border lateral, 2 mm cul-de-sac in adduction; IMAIOS: joins the fornices). The plica bends as 0.57 mm thick (E, top of
Howlett's range; no plica measurement found). The ball's turn loads only the plica's window (PLICA_HALF); elsewhere
the fornices take it. Numbers (abduction / primary / adduction): worst row stretch 1.86 / 1.86 / 2.27, tightest crease
0.19 / 0.11 / 0.10 mm, pocket 0.29 / 0.31 / 0.37 mm (seeded 1.39 in adduction; the solve flattens most of it: open).
Sheet: `fold-drape-crescent.png`.

Continuity (John: "what are these remaining stretches and tears", "what exactly is the red lining"). Two findings:
1. The lid strips' 1 mm bulge was self-contact between neighbours: with a fixed 3-row window, the lids' short columns
   (0.05 mm a row) met their own neighbours 4 rows on at 0.2 mm and pushed apart. Self-contact now skips points within
   the material a fold's turn takes (pi g / 2). The bulge is gone and the solve settles (last move 0.01-0.03 -> 0.002).
2. The red band along the lids was the colour map, not the sheet: "on the eyeball" was measured against the bare
   sphere, so sheet lying on the cornea's bulge read as off it. Measured against the eye's own surface, the lids' wet
   row sits FILM (0.15 mm) off the eye all round except the lacus (1.7 to 2.7 mm, which is the lacus), and the lid
   strips are on the eye. 77 to 78 % of the sheet lies within 0.2 mm of the eye's surface in every gaze. (A first
   reading that the lids stood 0.45 to 0.95 mm off was this same error; a lid-seating change made for it had no
   effect, as rows up to the rim row are laid, not moulded, and was reverted.) Sheet: `eye-colour-continuity.png`.

## Settling the lining (Dec 19)

The cornea's bulge is read by direction about the eye's own axis in Rust too (mirrors 0d18b79): Rust matches Python to
9.7e-11 mm on the sleeve build, and with lining=1 the upper lid's wet row sits 0.15 to 0.18 mm off the eye (was 0.65 to
0.83; trimesh closest point, columns 40 to 140 degrees).

Why the solve never settled, found from the PD energy traced every 250 steps (`lining_trace_*`):

| run (4000 steps, no AA) | energy 500 -> 4000 | last move (mm) |
|---|---|---|
| adhesion and self-contact off | 15.7 -> 13.0 (falls) | 0.0002 |
| self-contact only | 15.6 -> 13.0 (falls) | 0.0003 |
| adhesion only, ball and leaf | 42.2 -> 51.5 (rises) | 0.0027 |
| adhesion to the ball only | 17.6 -> 15.2 (falls) | 0.0009 |

The leaf-to-leaf tear bridge was a one-point target on a moving partner, held one way: q chased o while o chased a third
point, which is no energy at all, and the sheet crept. Changes, all switchable:

- `liningAdhLag` (1): bridges found at each candidate rebuild and held between rebuilds (contacts fixed through a frame's
  iterations: Macklin et al. 2014), forming within CAPTURE and breaking past RUPTURE = 2 CAPTURE (the hysteretic
  capillary bridge of wet DEM: Lian et al. 1993, Willett et al. 2000, Roy et al. 2016; the factor is EXPERIMENTAL).
- Leaf bridges are pairs (q holds o and o holds q), formed only where the two leaves are nearer each other than either is
  to the ball. Paired first regardless, the leaves held each other 2 mm up off the ball (lifted band 2.1 to 2.5 mm).
- `liningSelfLag` (1): each self-contact's partner is held between rebuilds, both ways, with hysteresis (kept within
  gap + 2 SC_REACH). Picked afresh every step, the nearest point flipped and the solve jittered 0.02 mm a step.
- `liningLeafPlane` (0, EXPERIMENTAL, rejected): the gap along the other leaf's normal (Bridson et al. 2002) caught
  points of the same leaf; the energy rose.

Result (1500 / 4000 / 12000 steps): energy falls monotonically to 17.2 / 16.9; last move 0.0002 / 0.00007 mm (was 0.002
to 0.003); lifted band over the ball 0.15 to 0.6 mm (was 0.24 to 0.74); pocket 0.30 (was 0.34); row stretch 1.85 (1.84).
4000 against 12000 steps still differ by 0.32 mm (p99 0.25), all of it sliding along the ball: the free sheet has no
stiffness against sliding on a frictionless ball, the slowest mode of the local/global iteration. Two crease radii at
the crescent's horns (174 and 208 degrees) read 0.004 to 0.006 mm, single-node kinks against the 0.3 mm rule.
Sections: /mnt/project-files/eye-rust-port/lining-settle-sections.png.

### Converged (John: "sure go ahead")

- W_SLIDE = 0.05 (EXPERIMENTAL): a point of the free run lying wet on the ball is tied back toward its laid place along
  the ball only (the loose tissue on Tenon's capsule, StatPearls NBK519502; no measured shear stiffness). 1500 steps
  against 12000: 0.51 mm apart with none, 0.33 at 0.01, 0.22 (p99 0.08) at 0.05; pocket, fold and lifted band within 0.02.
- LINING_ITERS 3000 -> 1500. With a true energy, Anderson acceleration (AA_M 6) now works: the solve meets LINING_TOL at
  1356 steps and a 12000-step run gives the same sheet to 0.000 mm.
- Timings (one eye, lining=1): lining 15.9 -> 7.0 s; the whole eye run 19.1 -> 9.8 s.
- The crease gauge reads the column resampled at GAUGE_DS = 0.05 mm of arc, in sight only (not the seam tucked 0.3 mm
  into the white). On the raw nodes, rows squeezed to 0.009 mm read a 1e-5 mm wobble as a 0.004 mm crease.
- Visible creases are 0.07 to 0.34 mm (before: 0.11 to 0.43): under the 0.3 rule at most corner columns, now and before.
  Cause, upstream: a closed two-leaved fold with leaves SELF_GAP = 0.2 mm apart turns through a radius of about half
  that gap, 0.1 mm, so the self-contact and the 0.3 mm rule cannot both hold at the pocket's turn. The 0.3 mm is the tear
  meniscus's radius (Wang 2008): tears fill a sharper valley, so it belongs to the wet surface drawn over the sheet, not
  to the tissue. `liningRminCur` (rmin at the current spacing) was tried and is off (EXPERIMENTAL): mid-columns 0.09 ->
  0.15, but column stretch 3.3 -> 4.0 and the worst crease 0.08 -> 0.05.
Sections: /mnt/project-files/eye-rust-port/lining-converged-sections.png.

### With the taut-band seat (face thread's findings, Dec 19)

- Red speckle over the white beyond the corner: where the solved sheet lies on the ball it coincided with the eyeball's
  surface (z-fighting). The drawn sheet is now taken under the white by the tuck (SLEEVE_TUCK 0.3 mm, no deeper than
  that), fading out by TUCK_FADE = 0.15 mm off the ball (`liningTuck`). Drawing only: the solve and its sections are on
  the sheet as solved. Points within 0.03 mm of the eyeball and outside it: 3782 -> 154.
- Folds over 90 degrees across the sheet's quads (the seam gauge's 179-degree folds): they sit at the pocket's turns,
  where the plica's two leaves 0.2 mm apart turn back on each other over two rows, and are already in the laid sheet.
  In sight (every corner of both quads no deeper than 0.02 mm under the ball): 27 -> 12 over 90 degrees, 178 -> 88
  over 30, once the sheet on the ball is drawn under the white. A shear stiffness on the quads' diagonals
  (`liningShear`, W_STRETCH / 3 from G = E / 2(1 + nu)) was tried: the folds stayed and the solve stopped settling, so it
  is off.
- seatPunctum (the face thread's 6666415) is mirrored; Rust matches Python to 9.8e-11 mm. With it the lining stopped
  settling (last step 0.017 mm, eight points at the corner column). Switching constraints off one at a time found the
  crease-radius limit: a valley sharper than rmin was shrunk to the limit, while a turning that leant just the other way
  was left alone, so a node crossing that line jumped. It now takes the nearer of the two allowed turnings (shrunk to
  the limit, or with its valley part removed), the nearest-point projection onto the allowed set that projective
  dynamics assumes. All three seats settle: last step 2e-6 to 4e-6 mm at 594 to 1499 steps.
