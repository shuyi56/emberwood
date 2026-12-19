# Solvers

A solver finds a shape from forces, constraints or a cost: the fold a lapel takes, the drape of a sheet, a strand's
fall, a heel's height. Read [`../INDEX.md`](../INDEX.md) first for which ones your project needs. Every solver run is
followed by its contour inspection ([`../gauges/README.md`](../gauges/README.md#contours)) before any render.

**Every solver and render driver caches its stages.** A stage whose inputs did not change is read from disk, not
rebuilt: key each stage on its input files' hashes and on the code and constants it depends on (`folds.cache_key`,
`ponytail_flow`'s `OUT/../cache`, `photo_waves._cached` with `_code_key`), keep the stages apart so that a change late
in the chain (a cut, the locks, a camera) does not redo the early ones (the scalp field, the comb, the backdrops), give
the driver a `--quick` look for iteration, and write the seconds per stage into its report. A driver that starts from
zero on every run is a fault: the photo hair's first driver did, and every change cost 10 minutes (2026-11-28).

Three ways a cached solve still gets rebuilt for nothing, all found on the photo hair's root solve (2026-11-30), and
what to do instead:

- **Key a solve on what it is given, not on its whole settings table.** `repr(ROOT_SOLVE)` in the key rebuilt the
  5 minute solve for a change to the depth share and the fade, which are read after it. Hash the arrays and the
  scalars passed to the solver (`photo_waves._arr_key`).
- **Key the code without its comments.** The whole text of `hang_rods.py` in the key rebuilt both solves for every
  note added to the file. `photo_waves._src_key` keys the syntax tree, with comments, docstrings and layout left out.
- **Take a stage's input from before the next stage touches it.** The root solve read each line after the hang had
  been faired into it (`_join` moves the last 14 nodes on the head by up to 1.4 mm) and used the hung fall as its
  overhang, so every hang change rebuilt the roots. It now starts from the path on the head as it was before the
  fairing, with a straight overhang. Test the separation: change a constant of the later stage and check that the
  earlier one is read from disk.

Keep several versions of a slow stage (`_cached(..., keep=8)` for the two hair solves), so that going between a coarse
test (`every=16`) and the final settings, or back to an earlier constant, rebuilds nothing.

Each entry: **what it is for**, **in and out**, **run**, **trouble looks like**, **use it when**, **grounded in**.
Known limits and their fixes for the cloth solvers are kept in
[`docs/clothing-solvers/solver-issues.md`](../../docs/clothing-solvers/solver-issues.md); read it before calling a
flaw a solver fault.

---

## Folds

### Authored folds: `folds/folds.py`

**What it is for.** Baking a fold into a sheet of the local fabric solver to a measured angle: a lapel turned back
over its roll line, a collar turned down at its roll, a pressed hem or pleat. The fabric's own bending only ever pulls
a sheet back toward its cut shape, so it cannot hold a fold (a lapel ended 19 degrees short of target that way); here
the fold is its own constraint, a hinge on each inner edge holding the angle between its two triangles.

**In and out.** A `Fabric` sheet (`blender/shared/fabric.py`), its flat pattern `[n, 2]` and triangles, and creases
(a line on the pattern, an angle in radians, a radius: 0 for a pressed fold, the roll's radius for a rolled one, and
a side). Out: the folded points, and a report (`ok`, `achieved_deg`, `target_deg`, `steps`, and where each flap lands
against its draft, `land_along`, `land_off`, `land_worst`). `bake_cached` adds the fold cache: the same piece, creases,
settings and body load the solved points instead of solving.

**Run.**
```python
import sys; sys.path.insert(0, 'blender/shared')    # fabric.py; folds and contours through their shims
import fabric as xf, folds as fo
F = fo.Folds(fab, flat, T)
F.add(line, angle, radius=0.0, side=+1)
report = F.bake(body=None, h=1/240, tol_deg=1.0)   # writes the contour sheet when it converges
pos, report, state = fo.bake_cached('lapel', fab, flat, T, creases, body=body, extra=(body_points,))
```
Set `EMBER_CLOTH_CACHE` to keep the cache somewhere lasting (default: the temp folder).

**Trouble looks like.**
- `report.ok` false, "stopped short": it ran out of `most` steps before the angle reached tolerance. The result is not
  cached. A fold that geometry blocks will not move however many passes it gets (solver-issues G1: a rolled fold on a
  curved roll line needs more cloth at the outer edge, a draft change).
- The angle on target but `|land_along|` over one row: the turn took less cloth than its arc and the flap sits off its
  line (S2). Treat it as a failed fold.
- Strain jumping inside the roll once a floor or body holds the flap (worst edges 300 to 500 %): pass
  `body_band=False` (S1).
- A fold that closes past target on a curved front: `correct=True` meeting G1, not a hinge fault.

**Use it when.** Any pressed or rolled fold: lapels, collars, cuffs, hems, pleats, a boot tongue's turn
(`blender/boot/sew.py`). Do not use Blender's cloth for authored folds (project rule).

**Grounded in.** Bridson, Marino and Fedkiw 2003, "Simulation of clothing with folds and wrinkles" (the hinge's
dihedral angle and its gradient); Mueller et al. 2007, "Position based dynamics", and Macklin, Mueller and Chentanez
2016, XPBD (the hinge as a compliant constraint); the rest angles measured on the fold as a tailor makes it (the flat
pattern turned about the fold line through a cylinder of the fold's radius: a pressed fold has the cloth's thickness
as radius, a rolled fold spreads its turn over `r * angle`).

**Note.** Moved byte for byte. Its cache key hashes its own source, so do not edit the file just to tidy it: an edit
re-solves every cached fold.

---

## Cloth

### Local fabric solver, Python: `blender/shared/fabric.py` (stays until PR #85 lands)

**What it is for.** The game's particle cloth (`src/world/fabric-core.js`) for the Blender scripts: settle, sew and
fold sheets the way the game does. Project rule: simple pieces and authored folds use this, not Blender's cloth.

**In and out.** Points `[n, 3]` (z up, the caller's units; the figure is 63 units for 1.65 m) and settings
(`FABRIC_DEFAULTS`). `mesh(faces)` makes threads, shear and bend ties (rest lengths from the flat pattern with
`rest_pos=`); `pin`, `tie`, `tether`, `sew`, `flatten`, `hold_chain`. Bodies are callables `body(P) -> (pushed P,
touched)`: `MeshBody` (scipy) or `bvh_body` (Blender). Out: `f.pos`, and `settle()` returns the steps taken.

**Run.** See the module docstring's API block; `tools/solvers/tests/` has three small worked scenes.

**Trouble looks like.** Tears in body creases (the armpit): `MeshBody(planes=8)` (S3), but check the armhole cut
first. Strain frozen between step 500 and 2000 with the fastest point steady, next to a cloth collider's rim:
`MeshBody(tangent=1.5 * spacing)` (S5). NaN on the first step: pins set after `mesh()` (S4, fixed; pin first anyway).
Normals of a cloth collider must have one sign for the whole mesh.

**Use it when.** Cloaks, capes, sheets, petticoats, skirts' draft settles, any sewn piece before a final render.

**Grounded in.** XPBD (Macklin, Mueller and Chentanez 2016) in small fixed steps (Macklin et al. 2019); Coulomb
friction against the body; long-range attachments (Kim, Chentanez and Mueller 2012) for `tether`; follow-the-leader
chains (Mueller et al. 2012) for `hold_chain`.

### Woven local solver: `cloth/woven.py`, Rust core `cloth/woven_rs/`, bench `cloth/woven_bench.py` (EXPERIMENTAL)

**What it is for.** The local fabric solver started from the woven embedding instead of from an isotropic sheet
(John, 2026-12-19: "Use our local for now", "Tune it for our new embedding of cloth"). The same XPBD solver as
`fabric.py` (small steps, Gauss-Seidel, a body with Coulomb friction, compliance over the step squared), with:
the rest shape from the Chebyshev net flattening (`codesign_net.net_flatten`, warp along flat x on the piece's grain);
woven triangles in the grain frame with their own warp, weft and shear stiffness and a shear lock; signed bending hinges
whose rest angle stores a roll's side; seams sewn by share of length, so a seam's leftover length is eased evenly
along it; layers as separate sheets, each the one-sided floor of the next. No garment uses it yet.

**In and out.** `woven.make_sheet(X, w)` (Rust, or `backend='python'` for the reference) and the builders:
`tri_constraints(U, T, mat)`, `hinges(T)` with `hinge_constraints(U, T, H, mat, rest)`, `seams(T, src, group)` with
`sew_by_share(U, seam)`, `masses(U, T, mat, n)`. The sheet takes `add_tris`, `add_hinges`, `add_ties`, `add_sews`,
`add_floors`, `set_mirror`, `set_body`, `set`, then `settle(h, most, tol, damping)` or `step(h, neutral)`; out
`pos`, `tri_measures()` (warp, weft, shear per triangle), `hinge_angles()`. SI units (metres).
`MATERIALS` holds wool (Kocic et al. 2008, FAST), a silk lining and a cotton interlining, every value flagged
MEASURED, INFERRED or GUESSED with its reason.

**Run.**
```
cd tools/solvers/cloth/woven_rs && maturin build --release && pip install --force-reinstall target/wheels/*.whl
python3 tools/solvers/tests/test_woven.py                        # Rust against numpy, gradients, the lock
python3 tools/solvers/cloth/woven_bench.py OUT [--quick]          # half bodice, roll strip, three layers
```
Stages cached in `OUT/cache` (the repattern's cut, the nets, each solve; keyed on inputs, code and the Rust source
without comments). Cold: about 6 minutes (`--quick`: 1.5); warm: seconds. Writes `bench.json`,
`bodice-contours.png` (sections, profiles, strain and bend maps, seams, settling), `bodice-clay.png`, `roll-strip.png`.

**Results (2026-12-19, habit bodice repattern from PR #153 with its slivers collapsed in the cut, commit aec2700d; half
bodice mirrored, wool).**

| Solve | Step x walks | Run | Time | Off the full solve (RMS / worst) | Seams |
| --- | --- | --- | --- | --- | --- |
| full (reference) | 1/9600 s x 4 | to rest (0.66 s) | 72 s | 0 | all closed within 0.36 mm |
| quick, from the net embedding | 1/9600 s x 4 | 0.15 s | 16.4 s | 0.29 / 1.31 mm | all closed within 0.35 mm, no flags |
| woven model on the ARAP rest | 1/9600 s x 4 | not at rest at 1.0 s | 96 s | 5.5 / 19 mm | |
| today's `fabric.py`, same steps | 1/9600 s x 4 | 0.15 s | 28 s | 26 / 38 mm | open 6 to 38 mm |

At rest the wool's threads hold within 0.24 % (warp) and 0.29 % (weft) at p95; the shear falls from the net's 13 deg
to 2.9 deg at p95, none past the lock. The front / back shoulder seam carries 5.9 % of ease (front edge 11.54 cm,
back 10.89) and takes it evenly: -3.8 % and +1.9 %, spread 1.4 % along the seam, no cone at either end.

**Step sweep (findings).** Step size and walks set how stiff the wool is, not the material: 1/2400 s x 1 walk lands
13.4 mm off (threads stretched 3.6 %), 1/4800 x 1 8.4 mm, 1/9600 x 1 4.9 mm, 1/4800 x 4 4.1 mm. Smaller steps beat more
walks for the same cost (Macklin et al. 2019). Run length does nothing once the step is too coarse (on the first cut, 1/4800 x 1: 9.001 mm
after 0.25 s and after 0.5 s): a soft solve lets the bodice slide down the corset, and the body's friction holds it
there, so a stiff polish afterwards does not recover it (0.1 s more at 1/9600 x 4: still 8.3 mm). At the full step the
run length is what the embedding buys: 0.05 s 3.7 mm, 0.1 s 1.0 mm, 0.15 s 0.29 mm, 0.25 s 0.09 mm.

**Spectral check.** The move from the embedding to rest (5 to 11 mm RMS by piece) does not compress: the first 16
modes of each piece leave 16 to 39 % of it, 32 modes 11 to 21 %. A modal solve cannot stand in for this one, unlike the
curvature field (16 modes to 3-11 %, `codesign_spectral.py`). The cheap solve here is the short run from the embedding.

**Roll strip.** Squeezed 40 % across, a wool strip with unsigned bending (`fabric.py`'s ties) wrinkles into 8 waves
across its width and its roll line goes whichever way the start's 0.02 mm noise leans: all 49 columns on the stored
side for one seed, all 49 on the wrong side for another, 12 wrong with 8 flips for a third. A stored curl in the start
keeps the side but still makes 6 waves. Signed hinges with the rest curl make one roll, on the stored side, in every
column, for both seeds tried.

**Layers.** The front in three layers (silk lining on the shell, cotton interlining, wool face), each its own net,
joined at the piece's rim: slip on the layer beneath p95 0.62 mm (lining to interlining), 0.79 (interlining to face),
1.44 (lining to face). The fishnet march found 2.6 and 1.8 mm; it lays the layers apart and joins them nowhere, so the
gap points at the rim join, not at the floor (checked after the fact, as the reference-form rule says). The floor holds
everywhere but 1, 6 and 1 points (to -0.5, -1.0, -1.5 mm), near the centre front and the hem.

**Trouble looks like.** A triangle thrown 1,000 % in the first steps: a sliver in the cut (quality under 0.05; the
cut now collapses them, and the bench's `clean_cut` drops any that remain: none on the current cut). Threads stretched several percent and the piece slid down the body: the step is too
coarse for the material (see the sweep), not a material fault. A seam open by millimetres: check `seam_filter`'s gap
and that its two edges' points are in order (`seams`). Layers through each other at the rim: vertex normals at a raw
edge are one-sided; the rim ties carry the layers there.

**Use it when.** Any sewn woven piece once it has a flat cut from the net (`codesign_net.py`, `fishnet_pieces.py`):
the bodice, the lapel and collar roll (signed hinges for the roll line), lined or interlined pieces. Keep `fabric.py`
for the existing garments until John asks for them to be rebuilt.

**Grounded in.** Mueller, Chentanez, Kim and Macklin 2014, "Strain Based Dynamics" (stretch along each material axis
and normalised shear as separate constraints, each with its own stiffness); Macklin, Mueller and Chentanez 2016 (XPBD)
and Macklin et al. 2019 (small steps); Bridson, Marino and Fedkiw 2003 (the signed dihedral angle and its gradient,
checked here against finite differences to 1e-8); Grinspun et al. 2003 (discrete shells: the hinge weight
3 |e|^2 / (A1 + A2)); Allaoui et al. 2011, arXiv 1110.5178 (shear stiffness rises sharply past the locking angle and
the cloth wrinkles); Kocic et al. 2008 (the wool's FAST values); Chassagne et al. 2020, AUTEX Res. J. 20(2)
(fabric-on-fabric friction 0.5 to 0.7). GUESSED: the shear locks (40 wool, 45 silk, 30 cotton; no measured apparel
value found: picture-frame studies report curves, not angles), the lock's stiffness (the weft thread's), the lining's
and interlining's stiffness and weight, the sew ramp.

### Local fabric solver, game: `src/world/fabric-core.js`, `fabric-stiff.js` (PR #83)

The runtime twin of `fabric.py`, used by the cape, the cloak's settle (`blender/cloak/fabric_settle.mjs`) and the
lace study. Adds per-point mass (`weigh`), air drag, hinges with authored creases and creep, and an implicit bend
solve (`stiffen`: a quadratic bending energy after Bergou et al. 2006, its stiffness from the cloth's bending length,
B = weight x g x c^3). On the fabric bench all five materials land within 5 % of their target bending length (silk
1.2 cm, linen 2.5, wool 4.0, leather 7.0, boot leather 14.0). Docs: `tools/fabric-bench/README.md` on that PR.

### Blender cloth drivers (stay, one per garment)

`blender/chemise/solver.py` (linen), `blender/petticoat/cloth.py` (starched cotton), and on PR #91
`blender/skirt/settle.py` (broadcloth). Each puts the drafted piece on the posed body, lets Blender's cloth settle it,
and carries the result back to the garment's rest shape through its bones. The figure is 63 units for 1.65 m and
Blender takes a unit for a metre, so each cloth's numbers are set at this scale on a swatch bench
(`blender/petticoat/swatch.py`; PR #91 `blender/chemise/swatch.py`, `blender/redingote/bench.py`: the cantilever's
bending length after Peirce 1930, and a gathered curtain's folds), never copied from a preset. Use Blender's cloth
only for final renders and structured pieces such as the chemise (project rule). These stay with their garments
because each is that garment's own settings and hand-off.

### Solver regression tests: `tests/`

`test_folds_band.py` (S1 and S2: the floor under a rolled fold), `test_crease_body.py` (S3: the armpit crease, planes
1 against 8), `test_sheet_edge.py` (S5: cloth above an open sheet's rim). Numpy and scipy, no Blender, seconds each:
```
python3 tools/solvers/tests/test_folds_band.py
```
Run all three after any change to `fabric.py` or `folds.py`; the numbers in `solver-issues.md` are their output.

---

## Footwear

### Boot last and pieces: `blender/boot/last.py` (stays: the boot is built from it)

The last a bootmaker works the leather over (level sections of the leg pulled taut, closing in only as fast as a stiff
hide can, never narrower at the ankle than the heel needs to pass) and the pieces cut from it: toe cap, vamp, two
quarters, two shaft panels, tongue, bindings, sole, each with its seam edges paired by letter (A to H, L for the
lacing). Every size is a share of the head's height H. Measure it with
[`leather_gauge.py`](../gauges/README.md#leather-gauges).

### Heel optimizer: `footwear/heel/optimize.py`

**What it is for.** The heel's height and shape found by gradient descent on the support gauge
(`gauges/footwear/heel/study.py`), not chosen by eye.

**In and out.** `DUMP.npz`, the feet a build saved (`HEEL_DUMP=PATH` with the heel figure). Varies the height (cm),
the tread's width, length and rake, the footbed's arch fill and heel cup. Out: `--out OUT.json` (the optimum and each
term) and `--plot OUT.png`.

**Run.**
```
HEEL_DUMP=/tmp/heel.npz python3 tools/render-review/smoke.py blender/base/views.py --figure heel --mannequin --head --out /tmp/hv
python3 tools/solvers/footwear/heel/optimize.py /tmp/heel.npz --out opt.json --plot opt.png [--steps 60] [--shapes]
```

**Trouble looks like.** A variable pinned at its bound (the cost wants past what the bounds allow: check the bound's
source before widening it); a term that dominates the sum (its weight is EXPERIMENTAL unless the term names a source).

**Use it when.** Any heeled shoe or boot, before the heel is modelled (`blender/heelboot/heelboot.py` takes its
numbers from it).

**Grounded in.** The gauge's physics and sources (Golding c. 1902, Cavanagh et al. 1987, Chen et al. 2020 and others,
listed under the heel gauge); the gradient by central differences (the gauge is a contact solve, not a formula) and
Adam steps within bounds. Which readings count, and how much (`WEIGHTS`), is EXPERIMENTAL unless a term names a source.

### Stylized heel: `footwear/heel/stylize.py`

**What it is for.** The optimizer's seat, height and footbed kept, and the heel's body given a flare and a waist
(Louis, French, Ferragamo-style), scored on the same gauge plus the neck's stress at heel strike.

**Run.** `python3 tools/solvers/footwear/heel/stylize.py DUMP.npz --out sty.json --plot sty.png [--base opt.json]`

**Trouble looks like.** A style whose neck stress exceeds the straight block's at the optimizer's height. That limit
is EXPERIMENTAL: a ratio, not a strength (no source gives a breaking stress for a stacked leather heel; a real
waisted heel is built round a stiffener or cut in wood).

**Grounded in.** Roark (elliptical section: area pi w l / 4, modulus pi w l^2 / 32); Perry and Burnfield 2010
(vertical peak about 110 % of body weight); Winter (fore-aft force peaks near 0.2 body weight); American Duchess 2024
and SATRA heel styles for the shapes.

### Lace tension solver: `blender/shared/lace_tension.py` (PR #76)

Finds a laced opening's proportions (gap, eyelet inset, row offset) from the forces: the cord's tension
T = N p / (2 cos theta), the capstan friction exp(mu * turn) at each eyelet, a plane-stress cell of leather per pitch,
and the cord bridging the ankle's hollow. Stored energy is least at a row spacing D = sqrt(2) p (frictionless). Gives
ratios to the eyelet pitch and to H, so they carry to any boot. Docs: `docs/clothing-solvers/lace-tension-solver.md`
on that PR.

---

## Laces and pleats

### Lace and pleating study: `tools/lace-study/` (PR #79)

Lace strips cut, folded (pressed or fluted), stitched, pressed and hung on the game's fabric solver, as a dressmaker
makes them; `calibrate.mjs` sets each lace's bending length with the cantilever test (Peirce 1930; ASTM D1388);
`study.mjs` solves, inspects contours (spread, ripple, waves, flags for too round, flat, kinked, stretched) and keeps
the fold cache. Docs: `docs/clothing-solvers/lace-and-pleating.md` on that PR.

---

## Hair

### Hair foundations: `tools/hair/` (PR #88)

The Ranger's hair rebuild, foundations 1 to 8 (read `/mnt/project-files/hair-rebuild/ranger-foundations.md`):
- `scalp_field.py`: where hair grows on the creator's head, its density (Leerunyakul and Suchonwanit 2020: 133 to
  163 hairs/cm2 by region), growth direction and exit angle. Every style is built on it.
- `groom.py`: strands on the scalp settled under their own weight by an inextensible Kirchhoff rod (bending energy
  EI/2 times curvature squared; Young's modulus 2.9 GPa, do Amaral 2022; density 1.312 g/cm3; diameter 80 um),
  checked against the cantilever sag w L^4 / (8 EI) (`--selftest`). A style is operations on the natural fall (part,
  comb, settle, cut), never hand-placed guides.
- `cards.py`: game cards fitted to clusters of the settled guides, with LODs.
- Always paired with the tracer, `creator_truth.py` (see gauges): the creator's own outline is the ground truth
  (John's hair rule).

### Wavy hair as wave locks: `tools/hair/wavy_flow.py`

**Purpose.** The Warden's long wavy hair (the creator's `wavyFull`) rebuilt with the ponytail's generation: fibres
grown from the approved groom on the head, then below z 0.3 each of about 120 wave locks solved as a Kirchhoff rod
with the creator's own wave as its rest shape, the hairs riding their lock (drawn in, then opening into sub-locks),
finished with the mid layer, the noising round, fairing, light through the hair, strand isolation and the 0.4 mm
scalp cap. Writes the Face Creator asset (`asset-wavyFull.json`), the fibres (`fibres.npz`) and every gauge
(`wavy.json`: wave height against the creator, rod report, kinks, light, hairline, join cover).

**Run.** `python3 tools/hair/wavy_flow.py HEAD.json.gz GROOM_DIR wavyFull.json.gz OUT --noise 1.0 --rest-gain 1.4`
(about 10 minutes, most of it the rods), then `apply-hair-fidelity.py ... wavyFull=OUT/asset-wavyFull.json` and
`node tools/hair/creator_shots.cjs PAGE OUT_PREFIX wavyFull Warden` for the five views.

**Trouble looks like.** `wave_groom_after_mm` off the creator's `wave_creator_mm` by more than 1.5 mm in a band (the
rest gain is calibrated: re-calibrate when the body, the cut or the lock count changes); rods `residual_mm` over 0.5;
`kinks.faired` over 20 deg; hairline bare cells; join cover under 1; `sides.hair` left and right front tips apart
by more than 0.03 HH where the creator's are level (front locks take the creator's strands of both sides, mirrored,
and are cut as well as grown); `locks.hairs_min` far under the median (a thin lock on its own rod dangles alone:
locks under a quarter of the median join a neighbour). The asset's `look` tints its highlight and glints toward
the hair's hue (white ones read ashy on a wavy fall), and a lock's far half has its "out" mirrored outward (lit
by its own lock normal it showed as a black inner layer). `curtain` (empty 4 mm cells round the body inside the
hair's span, by height, and the hem's step): high when the hair hangs as separate ropes. The locks are sections of
a brushed-out set, not ropes: each hair takes the smooth lines of its nearest locks (`--blend`, default 0.8) and
its own lock's wave.

**Grounded in.** The creator's wave (main.js `wavyMass`: 0.034 / 0.040 HH axes, wavelength 0.5 + 0.08 x section HH,
grown in from z 0.3 to -0.05) as ground truth; the settled wave under its own hanging weight A0 / (1 + h / (Lb^3 k^2))
(small-amplitude Kirchhoff rod), so the rest curvature is preloaded by that factor (gravity preloading, as in film
long-hair rigs); the last inch left straight (stylists); rod constants from Robbins ch. 9. CALIBRATED: the rest gain
(the cape and back flatten the wave's outward half, so the linear preload alone settles low). DRAFT: lock split 30 mm,
packing 0.1, the clump and opening amounts.

---

### Wavy hair from a reference photo: `tools/hair/photo_waves.py`, `tools/hair/photo_render.py` (PR #99)

**Purpose.** Long layered waves with a curtain fringe built from a photo, in the ponytail recipe's order: measure,
flow field, gauges, look, then hair. `build` combs every root over the scalp (gravity, a push off the part, the
sides directed diagonally back) and lifts it onto one outer surface (`ENV_MM`) on an arc that leaves the root at an
angle; `field2` hangs the hair below the head as a front fall and a back fall per side (rank kept, faired, one S wave
a side by height) and builds each side's bang as one smooth S sheet (`bang_sheet`); `lock_fall` groups the falls'
lines into locks (about 120 lines each) that gather, take their own share of the wave and open into 3 sub-locks;
`photo_render.py` draws the lines as fibres with `render.py` and saves the front close-up beside the photo.

**Run.** `python3 tools/hair/photo_render.py HEAD.json.gz OUT --lines 16000 --per-root 2 --size 750 --photo PHOTO`
(about 10 minutes, nearly all of it shading: six shadow maps a view over tens of millions of samples). The finished
hair (field, locks) is cached as the `hair` stage, keyed on every upper-case setting of the loaded tools modules and the
code of every `.py` under `tools/` except `render.py`, so a shading-only change starts rendering in 5 s, not 60. The field alone, drawn as lines: `field2` then `draw2` (driver in the project files,
`hair-rebuild/wavy-photo/field/field2_driver.py`; about 2 minutes at 8,000 lines).

**Trouble looks like.** `smooth_falls` or `smooth_fringe` not ok (`gauges/hair/flow_smooth.py`; it reads the course
before the S wave, so a waved line under 45 mm is the wave, not a fault); rank moves over 3% above about 2% of a
fall; `lines_turning_up` over 0; half widths off the photo's (0.45 / 0.54 / 0.63 at z 0.52 / 0.2 / -0.15). On the
head: a node turning over 20 degrees (the comb steps along the skin and then lifts: `_fair_head` pins the root only).
A step in height between sections means the lift is not one surface. A bare middle of the forehead: the bang's
inner end (`BANG_END`) is too far out.

**Grounded in.** Sectioning and direction: NY cosmetology study guide 8.5, Sam Villa, Red Seal 6.4. Lift as an angle
at the root: SideFX Houdini Lift Guides ("applies a rotation"), Behind the Chair ("overdirect each section to a
90-degree angle"), Yuksel et al. 2009 Hair Meshes (strands traced through an outer volume, C1 joined). Bend bounds: a
hair's bending length about 45 mm (Goldstein, Warren, Ball 2012), a fringe dried on a 35 mm brush (ghd). Locks: the
ponytail recipe's step 6. MEASURED off the photo: widths, the fringe's ends, the front fall's band. Overridden by John
(2026-11-28): the lift height (32 then 27 mm against the photo's 9), the fringe's depth (66 mm). DRAFT: lock size,
lock wave depth, copy offset.

---

## Accessories

### Chain drop: inside `blender/shared/accessories.py` (stays)

A necklace is a closed chain of a given length dropped over the head and let fall (a small Verlet simulation against
the body and the clothes built so far): it comes to rest on the trapezius at the back and falls into a U (a V with a
pendant) in front. The pendant hangs from the chain's lowest point and turns about its bail only as far as it must.

## Hair

### Endpoint flow: `hair/endpoint_flow.py` (PR #99)

**What it is for.** A hair line from a set start to a set end: the smoothest line between a root (a point and the way
it leaves the skin) and an end (a point and the way it arrives), kept off the head. It was written for the photo hair's
fringe, which had been a sheet solved apart from the rest of the flow and then a heading authored by height; with the
two ends set, nothing in between is authored.

**In and out.** `solve(P0, T0, P1, T1, floor, m0, m1, N)`: start and end points `[n, 3]`, unit directions there, how
far the line keeps each direction (`m0`, `m1`, lengths), and `floor(X)`, which returns points pushed out to the body
plus its clearance. Out: lines `[n, N, 3]` and a report (`passes`, `pushed`, `worst_inside`, `bend_radius_min`,
`bend_radius_p1`, `bend_radius_median`, in the caller's units). The line minimises the summed squared second
differences with two nodes held at each end; nodes inside the floor are held softly to the floor under them and the
line solved again, the targets sliding along the body from pass to pass.

**Run.** `photo_waves.fringe_flow(root, layer, surf, side)` sets the ends (`FRINGE_ENDS`, `FRINGE_END_DIR`, `FRINGE_M`)
and calls it; `field2` caches each side's result (`fringe+1`, `fringe-1`). Look at it with
`python3 tools/hair/overlays/head_flow.py HEAD CACHE OUT.png`.

**Trouble looks like.** `bend_radius_min` far under the median with a sampled (voxel) body: the hold is too hard and the
line is copying the body's bumps (a hard snap gave 0.03 mm); `worst_inside` larger than the clearance can spare; lines
crossing the middle: `m1` too large (2.2 x the chord closed the curtain; 1.0 is right).

**Use it when.** A styled piece has a known resting place: a fringe, a face-framing piece, a tucked lock. Not for hair
that hangs free: that is the falls' flow field.

**Grounded in.** The minimiser of the bending energy with both ends' points and directions fixed is the cubic Hermite
curve; contact is an active set on top of it. John 2026-11-29: "set the start and end points then set a solver to build
the smooth flow".

### Sheet flow: `hair/sheet_flow.py` (PR #99)

**What it is for.** A styled piece of hair solved as ONE SURFACE in 3D, with its hairs drawn as lines on it. A fringe
is a sheet: its hairs lie side by side and move together. Solved one at a time (endpoint flow, above) each line found
its own way round the head, so neighbours wobbled apart and a shape that bends two ways needed every line told so.

**In and out.** `solve(P0, T0, P1, T1, gap, Nv, across, via)`: the sheet's root edge and end edge as points and unit
directions per column `[Nu, 3]`; `gap(X)`, which returns how far each point stands above the body plus its clearance
(negative: inside) and the outward normal there; `across`, the weight of bending across the hairs against bending
along them; `via`, set curves on the way `(share along, points [Nu, 3], weight)`. Out: the sheet `[Nu, Nv, 3]` and a
report (`passes`, `pushed`, `on_body`, `worst_inside`, `along_radius_min`, `along_radius_p1`, `along_radius_median`,
`across_radius_median`). `lines(sheet, t)` reads a hair off the sheet at its place `t` across it. All three
coordinates of every node are in one system. The body holds a node along its normal only and lets it go when it
lifts; along the skin the node stays free. The step pinned at each edge is the column's own node spacing.

**Run.** `photo_waves.fringe_flow(root, layer, surf, side)` builds the edges (`FRINGE_ENDS`, `FRINGE_WAIST`,
`FRINGE_SHEET`) and calls it; `field2` caches each side (`fringe+1`, `fringe-1`), keyed on this file's text too. Look
at it with `python3 tools/hair/overlays/head_flow.py HEAD CACHE OUT.png`.

**Trouble looks like.** A corner where the lines pass a `via`: the body is holding nodes in all three coordinates, or
the via's weight is acting as a hard point (weight 1.0 gave a 56 degree turn at one node; 0.03 gives a bow). A kink at
the root or the end: the pinned step differs from the column's spacing (1.9 mm beside 4.9 mm gave a 53 degree turn).
`along_radius_min` was 0.9 mm with both faults and is 2.7 mm without them.

**Use it when.** The piece is a section whose hairs lie together: a fringe, a curtain, a swept side. Use endpoint flow
for a single lock.

**Grounded in.** The thin-plate energy (squared second differences both ways) with clamped edges; contact as an active
set on the normal component. John 2026-11-29: "you need a 3d solver, treat bangs as surfaces".


Also used for the back section that comes forward over the shoulder (`photo_waves.ON_TOP`, 2026-11-29): one sheet a side from where the hair leaves the head to its ends on the chest, kept outside the body and the front fall's outer face (smoothed table by angle and height, applied below `in_z[0]`). Cached per side (`ontop+1`, `ontop-1`). Round 61: no node inside, tightest bend 15 mm.

### Hang rods: `hair/hang_rods.py` (PR #99)

**What it is for.** Where hair comes to rest. Every strand is a rod hung from its root under gravity, on the body,
among the other hair. Use it instead of drawing a section's way over the body: which hair ends in front of the
shoulder, how it lies on the neck, how wide it lies on the chest are results of the rest state, never inputs. The
photo hair's forward back section was first a sheet drawn through set points on the cheek, the neck and the collarbone
(sheet flow with `via` curves); John rejected it four times in a row and it was scrapped for this.

**In and out.** `sdf = body_field(inside, lo, hi, voxel)` makes the body's signed distance field from an inside test.
`X, rep = solve(X0, n, sdf, seg, hairs=, rest=, under=, hold=, comb=, ...)`: `X0 [S, N, 3]` the start (nodes 0 and 1
are the root and its leaving direction, pinned), `n` nodes per strand, `hairs` per strand (the fill's weight), `rest`
a rest shape (none: straight; give the styled shape to keep a style under gravity), `under` hair already at rest as a
fixed fill to lie on, `comb` the stylist's comb (the strand's end drawn one way for some passes, then let go). `styled`
(target, weight per node) draws each node to its styled place: the SET, weighted over the first 45 mm from the root.
`floor` (height per node, weight) keeps each node at least that far off the skin: the groom's volume on the head. Both
are how Iben et al. hold a groom (Pixar, "Holding the Shape in Hair Simulation", SIGGRAPH 2019 Talks). The roots of
the photo hair are solved with them (`photo_waves.ROOT_SOLVE`, stage `rootsolve`): solved bare, 600 passes pressed
every root flat onto the skin, since the fill's grid cannot hold a layer that is 0.65 mm of solid hair. Do not name
an argument after a local (`shape` was the grid's shape inside `solve`, and every solve blew up in its first pass). Out: the
strands at rest and a report (`moved_mm`, `inside`, `on_body`, `fill_max`, `stretch_worst`, bend radius).

**Run.** `import hang_rods as HR` with `tools/solvers/hair` on the path; `photo_waves.field2` calls it for the forward
back section and, with `sides`, the face frame and front fall in the same solve (`ON_TOP_HANG`), caching the field (`bodysdf`) and the rest state (`hang`) as stages.

**Trouble looks like.** `moved_mm` over 0.5: not at rest, raise the passes. `inside` over 0: under the skin. A section
that lies as a rope: `fill` too high. A draped section sliding back off the shoulder: the tension is not carried along
the strand (it was, twice: restoring lengths from the root down only, then with a few local sweeps; `_lengths` now
solves each strand's tensions together as one tridiagonal system). A section hung with no comb falls straight behind
the shoulder: that is the physics, bringing it forward is the styling. Combed forward from a start hanging behind, every
strand ran into the back of the shoulder and none came over: start the section CARRIED, a straight run from where it
leaves the head to the point in front of the chest where the hand lets go (`ON_TOP_HANG['hand']`). A draped strand
with its front hanging free rests as a straight taut run from the head to the shoulder; gentler combs, more length and
more friction (`stick`) did not change that, it is the rest state. Width on the chest comes from `fill` (0.03 lay as a
26 mm rope, 0.016 as 65 mm). `fill` is the hair's share of space and depends on how much hair is hung: set for the forward
section alone (0.016) and then given the whole side (`ON_TOP_HANG['sides']`, 25,000 hairs a side), the side spread to a
half width of 0.77 head heights on the chest against the photo's 0.62 and ran down the shoulder; 0.05 gives 0.61.
Hang everything that lies together in ONE solve, so the layers stack by their own thickness. Hair that leaves the head at the forehead hangs plumb in front of the face and stands 35 to 50 mm off
the chest: that is the rest state of unstyled hair, and it reads as far too full. What takes it off the face is the SET,
which a hair holds over about 45 mm: lay that much as a curve on the head to beside the cheekbone and hang from there
(`ON_TOP_HANG['sweep']`). Layers are cut by length from the root after the solve (`layers`).

**Use it when.** Long hair must lie on the neck, shoulders or chest, or one layer on another.

**Grounded in.** Takahashi and Batty, "Rest Shape Optimization for Sag-Free Discrete Elastic Rods" (arXiv 2409.12362)
and "Optimizing Parameters for Static Equilibrium of Discrete Elastic Rods with Active-Set Cholesky" (arXiv
2412.16461): rods with stretch and bend, gravity, banded per-strand solves, the rest shape holding a style. Stuyck et
al., "Quaffure" (arXiv 2412.10061): body contact as a penalty below a clearance on the signed distance, hair on hair as
a penalty on density over the rest density, quasi-static rest by damped position-based relaxation. Friction, the fill
and the stiffnesses are DRAFT.

### Clamped rods: `hair/clamped_rods.py`

**What it is for.** Hair hung from a clamp (a tie, a band, a clip): hang rods' rest state with a rod's bending, so the
direction the clamp gives the hair is carried into it. Hang rods bends a strand by drawing each node toward the middle
of its neighbours, a chain's term: one hair clamped level hangs 89 degrees down at its first 2.5 mm, and a ponytail's
tail left its band with a 33 degree kink whatever was pinned.

**In and out.** `X, rep = solve(X0, n, sdf, seg, hairs=, under=, bend_len=, fill_rest=, ...)`: as `hang_rods.solve`
(nodes 0 and 1 are the clamp: the place and the launch direction), without `rest`, `styled`, `comb`, `hold`, `floor`,
`cohere`. `bend_len` is the hair's bending length (50 mm). Out: the strands at rest and hang rods' report.

**Run.** `python3 tools/solvers/hair/clamped_rods.py` prints the cantilever gauge (a level-clamped 200 mm hair:
6 degrees at 2.5 mm, 45 at 20 mm, 69 at 50 mm; a 50 mm hair's tip near (L/l)^3 / 6 rad). `tools/hair/pony_hang.py`
calls it for a low ponytail's tail.

**Trouble looks like.** A kink at the first free node: `bend_len` 0, or the two clamp nodes not on the launch line.
`moved_mm` near 1 after 4,000 passes is the fill's churn in a dense bundle, not the bending.

**Use it when.** The hair leaves something that holds its direction. From the scalp among other hair, hang rods.

**Grounded in.** Goldstein, Warren & Ball 2012, "Shape of a ponytail and the statistical physics of hair fiber
bundles" (PRL 108, 078101; arXiv 1204.0371): bending modulus A = E pi d^4 / 64 (about 8e-9 N m2), linear density 65
ug/cm, bending length l = (A / lambda g)^(1/3), about 5 cm; the shape equation's elastic term l^3 R_ssss. The bending
step is implicit, (I + kappa K) X_new = X with kappa = gravity (l / step)^3, so at rest A X_ssss = lambda g.

### Tail lock rods: `hair/tail_lock_rods.py` (PR #97)

**Purpose.** The locks of a ponytail in 3D: each lock is one Kirchhoff rod clamped at the tie and free at the tip,
with natural curl, bent by its weight and pushed off the other locks and the head. Locks part as they fall because
nothing below the tie holds them together.

**Inputs.** Per lock: root (mm), frame at the tie (d1, d2, tangent), length, hairs, radius; optionally a head
function (points, radii) -> (depth inside, outward normal). **Outputs.** Node positions, frames, arc lengths, radii
and a report.

**Run.** `import tail_lock_rods as TR; out = TR.solve(roots, frames, lengths, n_hairs, radius, head=head)`. The
creator asset drives it: `tools/hair/bangs_creator_asset.py ... --tail-locks` (hairs ride their lock's rod as a flat
ribbon that rolls). About 30 s for 33 locks of 75 segments.

**Trouble looks like.** `residual_mm` over 0.5 or `imbalance_rad_max` over 0.5 (not settled: raise ITERS);
`gap_under_half_share` over 0.01 (locks inside each other: raise CONTACT_K, which needs a smaller RELAX);
`rank_swaps_outer` above 0 (outer locks crossed round the axis); a plain fixed-point iteration (RELAX near 1) never
settles, since a 300 mm lock is far past its 45 mm bending length.

**When.** Any tail, braid end or loose hank below a tie. Not for hair lying on the head (that is the flow field).
Also the hang of loose long hair: `wavy_flow.py` (below) clamps one rod per wave lock where the hair leaves the head
and passes each lock its own natural wave through `solve(..., rest=f)`, where `f(s)` returns the rest curvature per
node, the signed turn rate and the phase per lock (the tail's fixed helix is the default).

**Grounded in.** Kirchhoff rod statics; Bertails et al. 2006, Super-Helices (hair as an inextensible rod with
natural curvature under gravity); Bergou et al. 2008, Discrete Elastic Rods (the Bishop frame). E 3.9 GPa, density
1.3 g/cm3, 70 um (Robbins ch. 9). DRAFT: GJ/EI 0.7, the curl (radius 12 mm, pitch 100 mm, off the reference photo),
contact stiffness, lock packing 0.1.

## Faces

### Lid seat: `face/lid_seat.py`, `tools/face-creator/apply-lid-seat.py` (EXPERIMENTAL preview)

**What it is for.** Seating the eyeball: the lids rebuilt as a shell on the eyeball, its radius plus the lid's
thickness, in spherical coordinates about the eye's centre (Pinskiy and Miller 2009, Disney). It replaces a lid edge
that was a 3 to 6 mm shelf standing off the ball. The eyeball does not move and nothing is smoothed afterwards.

**In and out.** In: `geo.json` from `node tools/face-creator/dump-geo.cjs PAGE DIR` (the drawn head, the eyeballs).
Out: a table (wet line, tangent, the ball's radius along the slide, each lid point's place across the lid, bounds,
fitted values) and `*_placed.npz`. Seven free parameters, each a slider in the page with its bound as the range:

| Parameter | Bounds | Source |
|---|---|---|
| `lidShowUp` upper platform | 2.07 to 5.35 mm | Rajabi 2017 (PMC5533483), 3.71 +/- 1.64 |
| `lidShowLo` lower lid on the ball | 4.0 to 5.1 mm | Entokey 4 mm; Kakizaki 5.1 mm (PMC4536062) |
| `lidUp`, `lidLo` lid slide | per face | MRD1 4.0 +/- 0.8, MRD2 5.4 +/- 1.0 (`docs/faces/eye-shape.md`) |
| `lidThick` thickness at the crease | 2.0 to 3.0 mm | experimental (margin 2 mm, Entokey, is the floor) |
| `lidFold` fold fullness | 1 to 3 | experimental |
| `lidLip` margin lip radius | 0.3 to 1.0 mm | experimental |

**Run.**
```
node tools/face-creator/dump-geo.cjs tools/face-creator/face-creator.html DIR
python3 tools/solvers/face/lid_seat.py DIR/geo.json LID_SEAT.json --cache CACHE      # 3 to 4 min first, seconds cached
python3 tools/face-creator/apply-lid-seat.py PAGE_COPY.html LID_SEAT.json
```
The Warden: fitted move 1.42 mm rms; the page matches this file to 0.0005 mm; lid edge off the ball p50 4.5 to 2.3 mm.

**Trouble looks like.** The console says the lids are not where the reading was taken: the head changed and the reading
must be taken again (the page then leaves that eye alone). Ragged lid edges: something is guessing per vertex again;
every point must come from the ring's curves. A reading on the old head (`--mesh head`) does nothing in the page: it
draws the retopologized head.

**Use it when.** A creator head's lids stand off the eyeball. It is read for one face at a time; it is not in
`build_page.sh` until John accepts it.

### Eye hollow curves: `face/eye_hollow.py`

**What it is for.** The eye hollow as curves built from parameters: the orbit rim's outline (a rounded rectangle,
wider than tall, outer end tipped down), its depth behind the cornea, the tissue over it, the brow's most forward line
(level ends, peak over the outer third) and the fat pad under the brow. `PARAMS` holds each default, its low and high
and its source (Howells, Botwe 2017, Kim 2017, De Greef 2006, Eckstein 2011, Vaca 2021, Yalcinkaya 2016), with E on
the ones no measurement backs. `noseFollow` makes the hollow's nose side the nose's own wall, from the nose root
down, and `eye_region.py` reports the bone depth that implies (`nose_bone_back`) to check against Kim's 5.8 +/- 2.0.

**Run.** `python3 tools/solvers/face/eye_hollow.py OUT.png [key=value ...]` draws the curves; `eye_region.py` takes
the same `key=value` overrides. Instant; nothing to cache.

**Trouble looks like.** A shelf at the upper inner corner: the rim there was set from the four measured sides, where
no depth is measured (keep `noseFollow` at 1). Ribs on the fold: the fat pad's round touches the crease and the rim's
skin exactly, so the contact flickers from column to column (open).

**Use it when.** Any change to the shape or depth of the eye socket, the brow ridge's line or the fold's fullness.

### Lid shell: `face/lid_shell.py` (library)

**What it is for.** A sheet of skin solved as one surface: least bending (the squared Laplacian of its positions,
Botsch and Kobbelt 2004; Grinspun et al. 2003), pinned along curves, hinged where told, kept outside obstacles by an
active set. `eye_region.py` uses it for the lid skin from the crease to the orbit's rim.

**In and out.** `lid_shell.relax(G, fixed, project, hinge=row)`: a ring grid (rows, columns, 3), a mask of pinned
points, and a function that pushes points out of the obstacles. Out: the solved grid and the iteration count, the
contact points and the worst bend. 5,400 free points solve in about 3 seconds (22 passes); nothing to cache.

`relax_soft(..., tension=t)` adds the membrane term (skin pulled taut over the masses under it, so it bridges a
concave gap and rounds over about `sqrt(1/t)` cells where it meets a mass; Li et al. 2013 thin skin, Bergou et al. 2006).
`eye_region.py` uses it by default (`drape=1`, `bendLen` 3 mm): the globe, lids, fat pad, rim tissue and the face
outside the rim are contacts, and the retaining ligaments hold the rim's skin. `drape=0` is the older bending-only
build. Trouble looks like: a wall at the crease when the pinned rows' spacing differs from the free rows' (the slope is
read in rows, not mm); a slab where a thin fat pad's sphere fills everything under the crease-to-rim line (open at the
upper-nasal lid).

`lid_shell.relax_soft(G, fixed, springs, hinge=row)` is the same sheet with soft constraints (attachments and contacts as
springs whose targets are rebuilt each pass): use it for staged builds; contacts do not flicker between neighbours.

**Trouble looks like.** A dent line: the sheet sticks to an obstacle. A kink at a pinned edge: only one row is pinned
there, so the sheet has no slope to keep. A fold-over above a pinned tip: the pinned part pokes out under the sheet
(shorten it; the lid's plate at the eye's corners did this).

**Use it when.** Any skin or membrane between attachment curves over a body: lids, lips' corners, a nostril's rim.

### Eye mould: `face/eye_mould.py` (EXPERIMENTAL, clay only)

**What it is for.** The eye region built the way a sculptor models it: the armature (eyeball, cornea, the CT rim with
its tissue, the brow line and nose wall, all from `eye_region.py`), then the masses blocked in (tarsal plates, the
eyeball under the lid's thickness, the fat under the brow on the line from the crease to the rim, the rim's tissue,
the face outside the rim, the retaining ligaments as springs spread over a band of rows), then one skin moulded over
all of them (`lid_shell.relax_soft` with tension, nothing pinned between the tarsal plate and the face's edge), then
the crease carved (its first rows held CARVE_DEPTH into the moulded skin, the sheet re-settled). It replaces the older
order (a hollow carved first, the lids solved into it), which left a carved ring and a wall at the crease.

**Run.** `python3 tools/solvers/face/eye_mould.py GEO.json OUTDIR [key=value ...] [--quick]`: both eyes in one run,
then `mould_gauge.py` and the clay views. About 42 s cold (each eye 16 s, gauge 5 s, clay 5 s); the moulding and the
carve are cached in `OUTDIR/cache` per eye, so a change to the carve (`carveDepth`, `carveRows`) re-runs only the
carve. `stage=3` writes the moulding without the carve.

**Sources.** Novedge, ZBrush orbital and brow plane construction (eyeballs first, then rim, brow, cheekbone and nose
wall built up, lids for thickness, creases sparingly; "a continuous cavity rather than a line carved around the eye");
Life Drawing Academy (the lids have thickness and wrap the sphere); Proko (inner corner forward of the outer);
Li et al. 2013, Neog et al. 2016, Warburton et al. 2015 (skin as a membrane over a sealed skull, fixed at the
ligaments); PMC2884834 (the ligaments round the rim; their central part weakest); PMC11748098 (tissue thickness).
Experimental: CARVE_DEPTH, CARVE_ROWS, LIG_ROWS, ROW_STEP, the ligament's share by side.

**Trouble looks like.** A valley at the rim (a ligament held along one row, or held above the eye where the brow fat
lies); kinks at the outer upper rim and the nose wall where the face outside is the old face warped (an armature
problem: the moulding lies on it as a mass); the inner corner behind the outer (LACUS_BEHIND_CREST).

### Eye region, generated: `face/eye_region.py` (EXPERIMENTAL, one eye, clay only)

**What it is for.** The eye region as new geometry on the eyeball, where `lid_seat.py`'s warp of the old lids tears
(any reshape of the opening over about 1.5 mm). It cuts the old region out of the head, builds a ring of 44 rows by
180 columns from the parameters (opening outline, margin, lid, fold, hollow) and stitches it to the face.
The region's outer edge is the skull's: the bony orbit rim placed round the eyeball from CT (Kim 2017, PMC5386925:
the cornea 17.9, 6.3, 5.8 and 12.4 mm ahead of the rim at the ear side, above, the nose side and below; Eckstein
2011, PubMed 21242432: the rim 4.6, 3.7, 7.6 and 6.6 mm outside the eyeball's circumference) with De Greef's tissue
depths over it. The face outside that ring is brought to it, the eyeball comes forward `eyeAhead` (3 mm on this
head, a fit to six landmarks) and the brow's apex goes to `browUp` above the pupil and `browAhead` ahead of the cornea.

**In and out.** In: `geo.json` from `dump-geo.cjs`, `key=value` overrides of `lid_seat.FREE`. Out: one mesh in a
`geo.json` of the same shape, read by `gauges/face/mesh_clay.cjs` and `gauges/face/lid_standoff.py`.

**Run.** `python3 tools/solvers/face/eye_region.py DIR/geo.json OUT/geo.json [--side -1] [hollowUp=0 ...]`, then
`node tools/gauges/face/mesh_clay.cjs OUT/geo.json OUT/clay.png`. About 20 seconds; nothing to cache but the dump.

**Trouble looks like.** Thin dark slivers on the region's edge: the stitch (the hole's edge is walked, then zipped by
angle). A dark awning over the lid: the brow stands far ahead of a lid that is now on the eyeball; that is the rim's
depth, not the lid. A pinch at the inner corner: the lacus plane and the nose wall meet badly. The inner corner boxed out in front of the eye: the
lacus plane is ahead of the eyeball's flank (its depth is `LACUS_BEHIND_CREST` behind the lacrimal crest). A cliff
under the brow: the brow's apex is at the rim's height, so the bone's lean has no room (`browUp`).

Ribs fanning in from the rim: a pinned row was read
back off the old face's facets (0.5 mm of ripple from column to column); pin it to the builder's curve instead.

**Stages and cache.** Hollow first (about 3.2 s, cached beside OUT in `cache/`, 0 s when loaded), then the lids
solved into it (about 1.4 s). `stage=1` writes the hollow alone.

**Use it when.** The opening's outline or the lids' whole form must change. Not in the page yet: the page's skin
paint and lashes are bound to the old points.

### Face outline and face planes: `face/face_outline.py`, `face/face_planes.py` (EXPERIMENTAL reach)

**What it is for.** Two whole-face corrections run after the eye build, each answering one of `face_flows.py`'s
flows. `face_outline.py` fills the front outline from cheekbone to chin out to the egg through her own widest point and
chin (flow 1). `face_planes.py` refits the lower cheek and the chin's sides as one form, so the edge where the front of
the face turns into the side runs from the cheekbone to the chin as one C (flow 6).

**In and out.** `GEO.json` (eye_mould's) in, the same with moved points out; a JSON line with the flow before and after.

**Run.** `python3 tools/solvers/face/face_outline.py GEO OUT [fill=1.0]`, then
`python3 tools/solvers/face/face_planes.py GEO OUT [reach=12] [rounds=2] [carve=0] [fade=6] [mouthHalf=25] [chinHalf=11]`.
Planes caches the front depth map and each round's fit in `OUT's folder/cache` (first run 13 s, 2 s cached).

**Trouble looks like.** A groove from the mouth corner to the chin: the fit was allowed to carve beside the chin
(`carve=1`); the chin is left out of the fit, so the form passes behind it and the skin beside it is pulled in. Keep
`carve=0` (below the lower lip the skin is only ever built up). A third round makes the edge worse (a second bend 0.9 mm
deep comes back): stop at two. A fit on the front depth map pulls the side plane in 3 mm; a fit on the face unrolled
about an upright axis puts a ridge down the cheek. Both were tried.

A tight mouth (John 2026-12-14: "absorbing too much tension"): the refit treated the upper lip, the skin beside the
corners and the nasolabial fold as surface and smoothed them, pulling the skin beside the corners in 1.3 mm and leaving a
ridge round the lips. The mouth is now one unit (the nose's base to the lip-chin fold, out to beside the corners), and
the modiolus (10 mm lateral to the corner, 9 mm radius) and the nasolabial fold (wing to modiolus) are kept out of the
fit as structure; those points ride on the form's move instead of being held still (`stress=1`, the default).

**Use it when.** Flow 1 or flow 6 fails, or the cheek-to-jaw line is drawn on a render.

**Grounded in.** Expert consensus on face shape (PMC7605391) for the egg; Proko, Planes and Forms of the Head, for the
edge ("a long c-curve that ends at the front end of the mandible"); moving least squares surfaces (Levin 2003; Alexa
et al. 2003) for the fit; Radiopaedia, Modiolus (mouth), for the modiolus (~1 cm lateral to the commissure, up to 2 cm
across); the facial creases review (LJMU) for the folds' course (the nasolabial fold from the wing to beside the corner). The reach (12 mm), the features' zones and the outline fill's reach have no source.



### Face solve: `face/face_solve.py` (EXPERIMENTAL scale)

Run it after the passes (eye build, `face_outline`, `face_planes`, `perioral_fat`), never instead of a fresh look at
their goals: `python3 tools/solvers/face/face_solve.py REST EYES GOALS OUT [scale=10] [hollow=0]`. Each pass moved the
skin inside its zone and faded to nothing at the zone's edge, and every edge left a line on the relief map (rings round
the eyes, straight lines at the nose and fold zones, doubled fold lines). Here the passes' combined move is only a
target, weight 1; the lids are fixed over their tarsal plates (10 mm above the opening, 5 mm below, narrowing to the
canthi; Gray's Anatomy via Wikipedia, Tarsus (eyelids)) and on every surface behind the front skin; the displacement
is found once, minimising the data term plus lam times its bilaplacian energy (cotangent Laplacian, lumped mass;
Sorkine et al. 2004, Botsch and Sorkine 2008). lam = (scale / 2 pi)^4: scale is the wavelength halved. At 10 mm the
cheek seams go and the fold (crease share 0.63) and the nose-mouth break (117 degrees) stay. The base is the eye build,
not the rest head: a base read off the rest head brought its old lids back as ghost lines once the moves were smoothed.

Under the eye the depth is not the passes' (`constraints=1`, the default): the CT rim plus tissue depth is the bone
frame, the tear trough ligament and ORL are tension-only ties on it, and the infraorbital, medial cheek and middle
cheek pads each keep the rest head's volume (hard constraints; the multipliers, reported as `pad_pressure`, are the
pads' pressures). A pad pressure far above its neighbours means its input is wrong (see
`docs/clothing-solvers/face-midface-constraints-retrospective.md`).

`hollow=1` also sends the skin between the bridge and the inner canthus back to the rest head's depth (the eye build
pushed it 6 to 9 mm forward). It tears at the inner corner: the eye build's mesh there is folded (323 faces against
their 2 mm neighbourhood, 7 on the rest head) and its lower lid sits 4 to 5 mm in front of the rest head's skin, so
moving the skin cannot make the hollow. Off by default; the inner corner has to be rebuilt in the eye build.
Stages cached in OUT's folder/cache: the Laplacian (on the mesh), the solve (on targets, weights, lam and the code
without comments). About 3 s cold.
### Perioral fat: `face/perioral_fat.py` (EXPERIMENTAL sizes)

Sets the cheek's and jowl's fat pads forward of the lip and chin along the lines `perioral_lines.py` places, with a
crease at each septum and the lip side eased to its smooth form (the skin there is tied to the muscle). Positions are
anatomical; pad, septum width and groove depth are not sourced (a 1.5 mm septum read as an incision, 6 mm vanished).
`python3 tools/solvers/face/perioral_fat.py GEO OUT [pad=1.0] [septum=4] [groove=0.35] [width=14]`.
