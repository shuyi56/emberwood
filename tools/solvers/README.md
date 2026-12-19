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

### Brow place: `face/brow_place.py`

**Purpose.** Solves the Face Creator's brow table (`BROWT`, the brow's middle line along it) on the head under the
faces: the brow's lower edge 0.75 mm over the orbital margin at the head, rising on a quarter sine to the apex (2/3 of
the way from the lateral limbus to the lateral canthus), falling on a quarter cosine to a tail end 1.5 mm over the head.
Each node moves by its measured miss, carried from skull millimetres into the page's own frame through the brow
frame's grid on the skin. `tools/face-creator/apply-brow-bone.py` puts the table (and the real-length, flush hairs) into
the page; it is the last step of `build_page.sh`.

**Run.** After `brow_bone.py` (gauges README):

```bash
python3 tools/solvers/face/brow_place.py out/bone.json out/current-brow_geo.json face-creator.html tools/face-creator/blender-head/brow_bone.json
python3 tools/face-creator/apply-brow-bone.py tools/face-creator/face-creator.html
```

Re-run when the head under the faces changes: the table is a measurement of one head. Converges in two passes (the
second corrects the first's measured miss); stop there.

**Grounded in.** Kashkouli et al. 2017 (PMC5587258). Numbers and conflicts: `docs/faces/brow-study.md`.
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
carve. `stage=3` writes the moulding without the carve. In Rust (`face_rs.eye_build`, used when face_rs is installed; `FACE_BACKEND=python` for the reference) both eyes
take 6.2 s cold and 1.2 s cached, each stage (armature, mould, carve) cached as `cache/rs_*.bin`: `docs/face/eye-rust-port.md`.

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

**The fold's pocket (`pocket=1`, EXPERIMENTAL, Python path only).** Without it the upper lid's skin stops at the visible
show line, so a blink has no skin to unroll (the skin solve stretched 94 % at the 90th percentile at shut). With it the
pretarsal skin runs on up the plate to the crease (`creaseUp` 9.5 mm above the margin: Putterman 9 to 11, Wolfort and
Kashkouli 2017 8 to 10), turns back down as the fold's underside, rolls round the fold's edge at the show line
(`lidShowUp`) and heads for the brow, where the moulded sheet takes over: 14.4 mm of hidden skin at mid-lid, scaled by the
fold's taper and flattened onto the plate where it runs out (`POCKET_MIN`, `POCKET_FLAT`). Its rows are held where laid in
the moulding, the crease carve is off, and `info.lid_tag` gains `pocket` (first row, count) and `crease` (row per
column), which `blink_render.py --skin` uses to free the fold's skin from the plate. Her measurements (`eye_measured`)
and the open eye's look are unchanged; `eye_seams` counts the crease turn and the roll as seams, by design.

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

---

### Eye fit: `face/eye_fit.py` (fit; EXPERIMENTAL weights)

The lid settings that reproduce a given eye curve: a traced curve (mm), a solved face's opening (`geo`), or a front photo
(`photo`, the iris as the 11.7 mm scale, optional canthi read off a gridded zoom). The model is `lid_seat.outline()`,
the one `eye_mould.py` builds the eye from, so the answer is an `eye_mould` key=value line for the full face resolve.

- Method: bounded least squares (3 sd about the measured means in `lid_seat.FREE`) of the symmetric curve distance,
  robust past 0.5 mm, with a weak pull to the means (PRIOR 0.05 mm per sd) and the canthi held at CORNER_W.
- Checks: recovers each of five synthetic shapes within 0.25 mm under 0.15 mm noise; the Warden's solved opening at
  0.29 mm rms; John's frontal photo at 0.7 mm rms with the canthi held.
- Layer 2 (`--free --brow`): the eye fits with its limits opened to 6 sd, then the brow follows it. The platform show
  comes from the photo's fold, the brow fat span is kept from the face the eye goes on, and the brow moves by the eye's
  change in MRD1 + platform show, its peak carried with the outer corner (Vaca 2021). On John's frontal photo the brow
  rises 0.6 mm and lands on the photo's own brow line.
- Run: `python3 tools/solvers/face/eye_fit.py photo IMG OUT --iris CX,CY,R --side left --corners IX,IY,OX,OY --free --brow`.

### Eye shape warp: `face/eye_shape.py` (EXPERIMENTAL, preview only)

Moves a solved face's lids from their outline to a new one (both `lid_seat.outline()`), with the tarsal plates held and
a 10 mm fade. A preview only: a real shape change needs the full resolve (eye_mould onward), because the ridge and the
rings round the eye depend on the lids (John, 2026-12-18).

### The inner corner as a generative model: `face/eye_generative.mjs` (EXPERIMENTAL)

A pure function for the browser and for node: parameters in, the eye's pieces and contact lines out, in mm about the
eyeball's centre. No solver and no stages (a call is under a millisecond, so nothing is cached).

    import { eye, DEFAULTS, toOBJ } from './eye_generative.mjs'
    node tools/solvers/face/eye_generative.mjs [key=value ...] [--obj OUTDIR]

- **What it holds**: the relations checked on the solved head (build T1): a lid tied at the corner is a tangent line
  to the ball, of length sqrt(D^2 - r^2); all such lines make a cone of half angle asin(r / D); the corner's distance
  can be derived from the puncta (6 and 6.5 mm) and a meniscus's reach (0.305 mm) with `derive=true`; the lacus is the
  puncta's distance along the corner's axis.
- **Returns**: the corner (point, D, tangent length, cone), each lid's line from the corner over its touch point and
  apex to the outer corner with its gap to the ball, the puncta with their gaps, the lid edges, tear menisci and
  caruncle as meshes, and the numbers.
- **Checked against T1**: gaps at the puncta 0.59 and 0.45 mm (T1 0.61 and 0.40), tangent length 9.83, cone 50.9.
- **Not derived**: past the touch point the lid line is the design's opening drawn as a curve on the ball. The corner
  is a sharp V, so the caruncle's height (1.4 mm) is the V's room, not the rounded corner's 3.2 of the build.

### A blink as a turn of the lid plates: `face/blink_turn.py` (EXPERIMENTAL)

    node tools/solvers/face/eye_generative.mjs --blink 8 FRAMES.json      # blink by redrawing the edges (the model's own poses)
    python3 tools/solvers/face/blink_turn.py FRAMES.json POSES.json [steps=8] [lowerRise=1.0]

One stage, under a second, nothing cached. A plate on a ball moves without strain only by turning about the ball's
centre; pinned at the outer corner, each lid's plate has one freedom, a turn about the line from the centre through
that corner. The solver turns the upper plate until the edges meet at the middle and writes, per pose, what the soft
inner part must do: its taut length against the tangent length, the bend where it joins the plate, the gaps at the
puncta, and how badly the two rigid edges fit when shut. Read the poses with `gauges/face/blink_strain.py`.
On build T1's eye: the plates stay unstrained, the upper soft part goes slack by up to 31 % (9.83 to 6.79 mm), the
join bends 72 degrees and the shut edges misfit by 1.4 mm.
`--slide [lams=...] [horner=1] [drop=1.0]` frees each plate to turn all three ways: the edge's middle is driven
(the lower drops 1 mm as the upper reaches it, Doane 1980), and the rest costs lam * (outer end's travel)^2 + (soft
part's change)^2. Both corners are still in a blink (lid speed zero at each canthus, Fatt and Weissman 1992), so lam
is large: the upper lid then comes down 9.9 mm and 1.1 mm toward the nose (down and medial, Evinger 1984) and its soft
part shortens 31 %, the work of Horner's muscle. A pure slide (lam 0) moves the outer corner 7.5 mm and fails.
`horner=1` shortens the lower soft part by the same share (one muscle round both canaliculi): the lower lid then
slides 2.0 mm toward the nose, as Doane saw, but its outer end gives 2.2 mm, so the short lower plate must flex there.

### The elastic blink, in Rust: `face/blink_rs` (EXPERIMENTAL)

    cargo build --release --manifest-path tools/solvers/face/blink_rs/Cargo.toml
    tools/solvers/face/blink_rs/target/release/blink_elastic TURN.json OUT.json [steps=8] [drop=1.0] [quick=1] [cache=DIR]
    python3 tools/gauges/face/blink_strain.py OUT.json OUT.png

The lids' tarsal plates as spring shells (stretch, shear and bending struts; E 1.73 MPa, Flinders; 1 mm thick) sliding
on the ball, the outer end on the lateral canthal tendon (a spring), the inner end on a tension-only soft band, the
upper margin's middle drawn down to the lower's and the margins sealed at shut, each lower station on the upper margin
straight across it. TURN.json is `blink_turn.py`'s poses: its open pose is the rest shape. Writes poses in the same
shape, so `blink_strain.py` gauges them. Stages: one per pose, cached; quick=1 solves open, half and shut. Rust takes
7 s for 9 poses (the Python reference, `face/blink_elastic.py`, 40 s); the two agree to 0.0001 mm. Finding: no strain
until 88 % shut, then 35 % of the upper plate and 22 % of the lower over 3 % at the seal (stretch up to 21 %, past the
tarsus's 15.8 % extensibility), because one point drives the closure and the outer half is still 1.7 mm open at 88 %.

`rest=1 [wopen=1]` first solves the plates' unloaded shape: the open eye is held by the levator (a third nerve palsy
drops the lid fully, StatPearls), so it is a loaded pose, not the rest. Unknowns: the rest shape R on the ball and the
shut pose S; minimised: the plates' energy in the measured open eye against R (weight wopen) plus in S against R, with
the shut constraints on S and each margin segment's rest length no longer than in either pose (a healthy lid is held to
the globe by horizontal tension: pinch test under 6 mm, snap-back under 2 s, EyeWiki). Writes OUT.json.rest.json and
runs the blink against it; gauge with `blink_strain.py ... --rest OUT.json.rest.json`. Found: plate share over 3 %,
upper / lower, is 12.5 / 13.3 % in the open eye and 9.5 / 12.7 % at shut (against the open eye as rest: 0 and 35 / 22 %).
With rest=1 the blink is driven by the muscles: at the open pose the levator holds the front of the tarsus's lower
part and its top border, and the lower lid's retractors its bottom border ("inferiorly on the anterior surface of the
upper tarsal plate", Mueller's muscle on its top, StatPearls); they let go once the blink starts (Evinger 1991). The
orbicularis pulls each upper margin station softly toward the lower lid's line, the outer end leading by `lead` (0.2,
INFERRED; lids close lateral to medial, Doane 1980), and the middle's height sets the pace. Each pose starts from the
one before. Result (Warden T1): open 2 % / 0 % of the plates over 3 %, shut 18 % / 2 %, at most 34 % mid-blink; the
largest stretch anywhere 10 % (the tarsus extends 15.8 %); the lids stay on the ball within 0.002 mm, the outer
corner moves at most 0.37 mm, the seal closes to 0.004 mm. The lower margin sits at zero tension, not positive.

### The lid's skin in a blink, in Rust: `face/blink_rs` `lid_skin` (EXPERIMENTAL)

    python3 tools/solvers/face/blink_render.py POSES.json OUT --face GEO.json [--lashes LASHES.npz] --skin [--full]

The face's mesh round the eye as an elastic membrane (shear modulus 2.32 kPa, Weickenmeier et al. 2015, so E 7 kPa;
0.5 mm thick): skin within 3 mm of a tarsal plate is held to it, skin 9 mm past the plates or 21 mm from the ball's
centre is held still, the rest is solved per pose (L-BFGS, cached), never nearer the ball than in the open eye. About
15 s a pose, 8,000 points. Finding on the Warden: from the top of the upper plate to the fixed skin above is 9.9 mm open
and 19.3 mm shut, so the skin must stretch to twice its length (up to 397 % on single edges): her lid has no spare
skin. A real upper lid keeps that skin folded above a crease 8 to 11 mm over the margin; hers has its crease at 3 mm and
a taut sheet from there to the brow. The fix is in the Face Creator's lid, not in the solver (rejection 786).

With the folded lid (`eye_region.py pocket=1`, 2026-12-19) only the pretarsal skin up to the crease is held to the plate
and the fold's underside and roll are free: at shut the 90th percentile stretch of the free skin fell from 94 % to 11 %
(edges over 50 %: 14.6 % to 0.6 %; the remaining peaks of 300 % sit on single edges where the pin boundary is jagged).
About 32 s a pose with 13,500 points. Still wrong (rejection 787): the fold's edge stays rolled while the lid shuts,
because the bending is a strut across each pair of triangles at about 0.13 of the membrane's stiffness, which holds a 1 mm
curl like a hoop. `bend=hinge` (EXPERIMENTAL) puts in the discrete-shell bending of real 0.5 mm skin (Grinspun 2003,
D = E h^3 / 12; gradient from Bridson 2003, checked against finite differences) with a 0.1 mm step cap, but its L-BFGS
stalls after about 100 steps from the second pose, so it is off by default.

### The lids as circles through both corners: `face/lid_pencil.py` (EXPERIMENTAL)

Each lid's wet line on the Warden lies close to one plane through both canthi (upper within 1.26 mm, lower within
1.05 mm, the lower's plane 0.26 mm from the ball's centre: nearly a great circle). Every circle on the ball through
both corners belongs to the planes turning about the chord between them, so a blink is that plane turning (67.5 degrees
on her, from the open upper lid's plane to the lower lid's): fastest mid-lid, still at the corners (Doane 1980). The
margin keeps its length by sliding toward the nose, the lateral end held (the upper lid moves "downward and
medially", same source). `Pencil` gives (alpha, s, rho) coordinates and back (round trip 3e-14 mm); `carry` moves the
lid band (wet line to crease) with the margin at constant width. Measured at shut: across the rows 0 %, along them +1 %
at the margin and -12 % (median) at the crease, inside the tarsus's 15.8 % extensibility (Flinders). Keeping every
row's length instead shears the band (across rows 7 % median, 79 % p90), so the band keeps its width.

`blink_render.py POSES.json OUT --face GEO.json --pencil [--lashes NPZ] [--full]` drives the blink from it: the face's own
band (fornix to crease, every column) held to the pencil's motion, the turn fading in over 3 mm at the lateral corner
and over the 6.25 mm lacrimal part at the medial (`LATERAL_HOLD`, `MEDIAL_HOLD`; without them the lacrimal margin, off
the ball, swung 12 times its spacing), the lashes carried with the margin, the fold and the skin round it solved by
`lid_skin`. POSES.json gives only the closures and the ball. At shut on the Warden: the lids meet within 0.28 mm
(median), the margin stretches 1 % (median), the free skin 2.9 % at the 90th percentile (11 % glued to blink_elastic's
plates, 94 % before the fold). Left: the fold's top edge still stands as a lip over the turned band, and the hidden
lining tears at the inner corner (rows 0 and 1, columns 90 to 94).

The fold on the pencil (`lid_pencil.roll`, `PENCIL_ROLL = 1`, on by default with `--pencil`): each column's skin past
the crease is a rolling diaphragm between the moving band and the still fold (underside, roll and front held by the
septum and the brow). The skin just past the crease passes round it onto the band, which grows on the ball beyond the
carried crease; the amount e is found where the grown band's end meets the still underside at the same arc length
(one bisection a column, about half the crease's travel, the rolling diaphragm's rule). Measured first on the Warden:
the crease travels up to 10.8 mm at shut, the pocket is 5.7 to 7.7 mm deep across the lid, so it holds in 94 of 95
columns. Rolled in 86 columns (pocket at least `ROLL_DEPTH` 2.5 mm deep): e 4.55 mm median, 6.12 most, short nowhere.
At shut the free skin's stretch is 0.2 % at the 90th percentile (2.0 % with the fold left to the solve), and the lip is
gone: the lid is one smooth dome with the crease as a groove round its top (rejection 792). Left: a notch where the
groove meets the medial corner, the inner-corner lining, and the share of free edges over 50 % rose from 1.0 to 2.0 %
(at the corners, where rolled columns meet the solved ones).

Round 2 (rejection 793, John: "why is it a triangle"): with the loop at the crease the groove rose to 15.6 mm above the
shut lashes mid-lid and 9.5 at the corners. The crease is bound to the levator (PMC4536062) and is marked 8 to 10 mm
above the lashes (AAO), so `roll` now rolls the fold's edge instead: the underside rides with the crease, the front is
held at the brow (EyeWiki: at least 20 mm of skin between margin and brow), the loop goes down at half the crease's
speed. The crease then stays at its open height above the lashes in every column, but the underside runs short in 19
columns by up to 2.3 mm, and the render tears: a sawtooth along the groove and the fold standing up to 3 mm off the lid
in the side cut. Cause: each column is placed alone, the underside in the band's turning frame and the loop moved down
the lid in the world's frame; at shut the lid has turned 67 degrees, so the two frames disagree and neighbouring
columns disagree where e changes fast. Stopped here (the stopping rule: this round is worse in the render).

Round 3 on: the rolled fold is only the skin solve's starting shape (`PENCIL_ROLL = 2`, lid_skin's per-pose `guess_i`,
`guess_x`). The crease then sits level, but ragged with holes: the solve has no skin-on-skin contact and the fold
passed up to 1.6 mm through the lid. Contact (`contact`, `contact_on`, GAP 0.2 mm, stiffened over 8 rounds) stopped
that (0.18 mm at most) but brought vertical wrinkles and an 11 min solve (`PENCIL_CONTACT`, off by default). The
wrinkles and John's tent fold are one thing: at shut the rows by the crease shorten up to 9.4 % along the lid (each row
is a parallel of the lash line; open the lash line is an arched small circle, shut it lies nearly on a great circle, and
the parallels of a great circle are shorter), and a skin with its open shape as rest must buckle to shorten. Real skin
is pre-stretched in the body: cut out it shrinks 9 % along its tension lines and 5 % across (Ridge and Wright, via
Destrade et al.), and on the lid the lines run along it. `SKIN_SLACK = 1` gives lid_skin each grid point's direction
along the lid (`lid_dir`), and a strut may shorten by 9 % along it, 5 % across, for nothing (tension field theory,
Stein and Hedgepeth 1961). With it, at shut: the holes and wrinkles are gone, the crease is a soft roll at its open
height above the lashes, free skin p90 stretch 0.6 %. Left: the inner corner (the band rides the margin's frame and
swings up to 4 mm there) and 1.4 mm of fold still through the lid in places.

The inner corner. The 4 mm swing was a projection: the margin there moves down and back, as it should. Two real faults:
each lash took its points' own nearest columns and kinked (now carried whole by its root's column), and the lacrimal
part of the upper margin (canthus to punctum, `MEDIAL_HOLD`, no tarsus, off the ball) was thrown about by the turn,
+41 % and -55 % between neighbours, and back into the head, a wall of skin at the corner. `LACRIMAL_RULE = 1` lays it
evenly from the canthus to the punctum, onto its lower partner by `PUNCTA_MEET` (0.5, Doane: the lids meet from the
puncta medially at about half closure), and takes the margin's nasal slide (34.2 to 31.7 mm) there as shortening, 40 %
at shut: the lacrimal orbicularis draws the lids' lacrimal ends toward the nose and presses them on the ball (Gray's),
the pretarsal orbicularis squeezes the puncta and canaliculi shut (AAO) (the amount INFERRED, not measured). The wall
softened; free edges over 50 % at shut 0.97 to 0.70 %. Left: small bumps along the crease's inner half, where the fold
still passes up to 1.4 mm through the lid (contact off), and the band's rows by the crease shorten 10 to 11 % mid-lid,
past the 9 % slack.

### The lid's fold as a rolling loop: `face/lid_fold.py` (EXPERIMENTAL, not yet usable)

    python3 tools/solvers/face/blink_render.py POSES.json OUT --face GEO.json --skin --roll

The fold of a face built with `eye_region.py pocket=1` moved in closed form, per slice of the lid: the pretarsal skin
rides the plate (PMC4536062: skin, orbicularis and tarsus lift as one unit up to the crease), skin keeps its length
(Bergou 2006), the fold rolls without slipping like a rolling diaphragm (the loop keeps its shape and moves at about half
the crease's speed), and the skin above it stays put. Every point keeps its arc length from the crease. About 10 ms a
pose for 180 slices, exact at the open pose, nothing to cache; the fold's points are then held there and the skin
round them solved by `lid_skin`. Not usable yet (rejection 789): the blink's plates are not a rigid turn, so slices roll
by different amounts and tear the ring between them. `lid_skin` also takes `bend=hinge` (discrete shells, stalls),
`bend=quad` (Bergou's quadratic bending with a flat rest: unrolls the fold even in the open eye) and `sub=N`.

### Eyelashes on the solved lids: `face/lashes.py` (EXPERIMENTAL)

    python3 tools/solvers/face/lashes.py GEO.json OUTDIR [key=value ...] [--full]

A root field on the lid margin's front edge (no lashes medial of the punctum, a ramp past it and to the outer corner,
lashes in depth across the anterior lamella), each lash a circular-arc rod leaving the margin straight out of the eye,
lifted away from the opening and curled, fanned toward the temple, with per-lash variation, lifted further where it
would come within 0.3 mm of the eye. Counts and lengths are measured (upper 140, 8 mm at the middle; lower 78, 5.5 mm);
lift, curl, fan and the ramps are GUESSED (Na et al. 2006 found lift and curl larger in Caucasian women but give no
value). Stages cached (scene, grow, one clay render per view); quick mode draws the front and the 3/4 (8 s, then
instant). Writes lashes.npz and lashes.json with every setting's tag. Gauge: `gauges/face/lash_gauge.py`.

`curled=1` grows the lash artists' curled set as a function of the eye's shape (`eye_map`): roundness (fissure height
over width), set (intercanthal distance over width) and tilt move the longest lash (INFERRED shifts from the guides'
words), the guides' length map (0.60, 0.80, 1, 0.84, 0.76 of the peak at the inner corner, inner iris edge, peak, outer
iris edge, outer corner) sets each length, and each curl is solved so the tip points `tipAim` degrees up, in the J to L
range (15 to 90 degrees). Every lash, natural or curled, then takes the nearest pose (less curl, or the lift moved) that
clears the eyeball by `clear` and the skin's real surface (signed distance to its triangles, past `rootZone` from the
root) by `skinClear`. The scene keeps only points that a face uses: the geo file also holds 5,821 faceless points, a
sheet 3 to 9 mm in front of the lash line, that once read as skin. On the Warden's T1 eye the skin above a 3 mm crease
runs forward to a brow 10 mm ahead and is the ceiling: 88 of 140 natural upper lashes went through it before the
surface test, 0 after; grow takes about 40 s.

## Faces: the traced eye

### The eye as optics, ray traced: `face/eye_trace.py`

**What it is for.** Finding what a real catchlight is before any change to the creator's eye: the bare eyeball traced as
optics (tear film, clear cornea, aqueous, recessed iris, soft limbus, the key's light refracted onto the iris), beside
the creator's opaque painted shell under the same light and exposure.

**In and out.** No input files: the eye's numbers are in `EYE` (each with its source), the creator's shell in
`CURRENT`, the lights in `LIGHTS`. Out: `catchlight-compare.png` (front, three-quarter, side; two lights),
`catchlight-closeup.png`, `iris-caustic.png`, `cornea-section.png` (the contour sheet, with rays), `eye_trace.json`.

**Run.** `python3 tools/solvers/face/eye_trace.py OUT [--cache DIR] [--quick] [--lids]`. Stages cached on their own
inputs: the iris texture (22 s), the caustic per light (6 s), each view (3 to 8 s). First run 84 s, a second run 1 s.
`--quick` draws the front view only. `--lids` adds the eye in its lids (below): the caustic behind the lids 30 s per
light, each lid view 30 to 47 s, 2 min 47 s in all the first time.

**Trouble looks like.** `paraxial.back_focus_traced_mm` off the thick-lens value; the catchlight's centre off
`mirror_centre_mm` by more than a pixel or two; `share_of_entering_flux_on_iris_plane` under 0.9.

**Use it when.** Any change to the eye's highlight, cornea, limbus, iris depth or tear film.

**Grounded in.** Nishino and Nayar 2006 (cornea as a mirror, its ellipsoid); Escudero-Sanz and Navarro 1999 (radii,
thickness, indices); Berard et al. 2014 (the limbus, measured indices). Full table: `docs/face/eye-catchlight-study.md`.

### Eyelids on the ball: `face/eye_lids.py`

**What it is for.** The lids for the traced eye, solved in 3D. The bed is the ball (with its cornea) and, past it, the
tight surface from the ball to each corner (the cone of the corner's tangents, so the bed is convex). Each margin is
the bed cut by a plane through the two corners, its tilt solved so the margin passes MRD1 over (MRD2 under) the pupil:
the upper an upward arc, the lower a downward one, both wrapping back round the ball. The lid is a solid standing off
the bed along the ball's normal (margin 2 mm, rounded lip, crease at 8 mm).

**In and out.** `Lids(EYE, geometry(EYE))`; `march(o, d, tmax)` for rays, `solid(p)`, `margin_points(top)`. As a
script: `python3 tools/solvers/face/eye_lids.py OUT` writes `lids.json` (the gauges) and `lid-sections.png` (front,
from above, a vertical cut through the pupil, a level cut along the corner line). Under a second.

**Trouble looks like.** `upper_bends_down_share` or `lower_bends_up_share` under 0.95 (a wrong-way bend: the bed has a
valley, as the first two beds did); a plateau in the from-above panel; a margin wall that is not square to the ball.

**Use it when.** Anything about the lids in the traced eye: shadow on the ball, lids in the catchlight, the corners.

**Grounded in.** Norms in `docs/faces/eye-shape.md` section 2 (fissure, MRD1, MRD2, corner tilt, margin, crease); the
outer corner's depth from `docs/face/eye-socket-seating.md`. PROVISIONAL numbers are marked in `LID`.

### The iris's shading as an eclipse: `face/iris_eclipse.py`

**What it is for.** The shadow of the upper lid and lashes on the iris, solved as an eclipse: a light of finite size
(a disc with limb darkening) and the occluders make a 3D field of umbra, penumbra and antumbra, and the iris's shading
is that field sampled on the iris through the cornea. V(p) is the share of the light's disc a point sees. Solved with no
noise: the disc is cut into K stratified directions, and each direction's regular beam of rays is traced through the
lids (`eye_lids.py`), 2250 lash segments (`build_lashes`, exact capsule tests binned in the beam's plane) and the
cornea (`eye_trace.py`) to the iris. The cornea's focusing (E) is kept apart from the shadow (V = lit / all).

**In and out.** No input files: lights in `SOURCES`, lashes in `LASH`, each number with its source. Out:
`eclipse-field-cuts.png` (the field in 3D, sagittal cuts, the contour sheet), `eclipse-iris-maps.png` (V on the iris,
lid alone and with lashes), `eclipse-profiles.png` (V up the pupil column against the creator's ramp and the reference
photo), `eclipse-sky.png` (the light's disc as three iris points see it: the eclipse itself), `eclipse-views.png`
(clay, the traced eye lit by the field, with the creator's ramp as the before), `iris_eclipse.json` (the fits).

**Run.** `python3 tools/solvers/face/iris_eclipse.py OUT [--cache DIR] [--quick]`. Stages: lashes (0 s), the beams per
light (point 3 s, sun 50 s, lamp 127 s, softbox 262 s), the fits (2 s), each view (16 to 22 s). First run 11 min 17 s,
a second run (sheets only) about 4 min (the sky sheet is not cached). `--quick` runs the softbox and the sun.

**Trouble looks like.** The point light's V not a step at the lid's edge (a beam or bin fault); `rms` of a column's fit
over 0.07; the 3D cuts' shadow not starting at the lid's tip; speckle in V (the beams' lattice against the bins: the
sheets pool 3 x 3 bins).

**Use it when.** Anything about the light on the iris under the lids: the lid's shadow band, lash shadows, how the
band changes with the light's size; and before giving the creator's iris a lid shadow.

**Grounded in.** Meeus 1989 (eclipse geometry); Fernando 2005, Percentage-Closer Soft Shadows (the same similar
triangles); the linear limb-darkening law (Wikipedia, Limb darkening); lashes: Na et al. 2006, Patel et al.
(StatPearls), Thibaut et al. 2009, Amador et al. 2015. Study: `docs/face/iris-eclipse-study.md`.

### Iris generator: `face/iris_gen.py`

**What it is for.** Making a lit iris from a few numbers, without the eye built: the albedo of `blender/face/iris_tex.py`
(seeded noise) times (the cornea's gain x the eclipse V x the lash band + the room's fill). Closed form for a light of a
few degrees (the lid's solved shadow line, the penumbra's half-width a x W(x), the eclipse law F_u, the lash band's
mean transmittance and streaks); table form for any size (the solved V blended over the log of the light's size).

**In and out.** `--beams DIR` builds `iris_v_table.npz` once from `iris_eclipse.py`'s cache (V per light, the lid
alone, the cornea's gain, the shadow line every 0.25 mm, the streaks' direction from the sun's solve); after that
`--table FILE` is enough. `--params FILE.json` overrides `PARAMS` (`"tex": {"seed": 3}` for another iris). Out:
`iris-gen.png` (solved, generated, difference per light; the painted ramp; 10 degrees from table and closed form),
`iris_gen.json` (rms against the solve), `iris-gen-lamp.npz` (albedo, V, E for a shader). 16 s.

**Trouble looks like.** `closed_rms` over 0.1 for a compact light (the sun's 0.12 is the streaks' random places: its
mean V agrees to 0.005); the closed and table forms apart by more than 0.1 at a size between solves.

**Grounded in.** `docs/face/iris-eclipse-study.md`, sections 5 and 9.

### Crypts as small eclipses: `face/crypt_eclipse.py` (EXPERIMENTAL depths)

**What it is for.** Testing whether a crypt's walls eclipsing the key (a horizon-map shadow on the iris texture's crypt
layer, Max 1988) are worth adding to the iris. Answer from the first run: no (see the study, section 7).

**Run.** `python3 tools/solvers/face/crypt_eclipse.py OUT --cache DIR` with `iris_eclipse.py`'s cache. 4 to 5 min.


### iris_colour (face)
`tools/solvers/face/iris_colour.py`: the iris's albedo from separate pigment populations (eumelanin patches, pheomelanin ring and flecks, bare stroma) over the layered ILIT model, built on iris_tex's layers. Presets blue, grey, green, hazel, amber, brown, dark. `iris_eclipse.py --colour hazel` renders it in the eye. Sources and numbers: docs/face/iris-eclipse-study.md sections 10 to 14.
### The traced eye in the creator's face: `face/eye_face.py`

**What it is for.** The Face Creator's own skin round one eye as a signed distance grid in the eye's frame (mm, the
eyeball's centre at the origin, the nose on +x), with `eye_lids.Lids`'s calls, so `eye_trace.py --face GEO.json` stands
the traced eye in the real face. `Face.gauges` measures the creator's opening from the eyeball's centre (width, heights,
corner tilt, how far the lid edge stands off the eye). `Corner` (`--corner`) sets the inner corner's contents into the head's own pocket (floor across the slit beside the
eyeball, caruncle sized to the pocket, the plica's edge), adding material only. `Loft` (EXPERIMENTAL, `--loft`, built on
the plain Warden and not to be used on the accepted head) rebuilds the lid edge through measured landmarks and draws the
creator's skin in to meet it. Trace the accepted head (the one the latest face retrospective names, for example
`/mnt/project-files/eye-seating/bake/mould_geo_final.json`), not the page's plain dump.

**Run.** `node tools/face-creator/dump-geo.cjs tools/face-creator/face-creator.html DIR Warden`, then
`python3 tools/solvers/face/eye_face.py DIR/geo.json OUT [--loft]` (gauges and section cuts) or
`python3 tools/solvers/face/eye_trace.py OUT --face DIR/geo.json [--loft] [--quick]`. Needs scipy. Stages cached: frame,
grid (33 s at 0.15 mm), opening (90 s), loft maps (15 s), loft grid (18 s); a view 7 to 11 s.

**Trouble looks like.** Shards or fins by the brow and nose wall: the loft cut or moved skin along rays from the centre
where the face overhangs them (see docs/face/eye-catchlight-study.md, round 3). A red wedge inside the eyeball in the
section sheet is the head's inside behind the lids' free edge, not a fault.

**Grounded in.** PMC10371930 (opening width and heights, women); Ericson, Real-Time Collision Detection 5.1.5 (point to
triangle); Messiha 2017 (puncta); Valencia 2019 (caruncle); Wikipedia, Tarsal plate (10 and 5 mm). PROVISIONAL: the
corner angles, hold and blend widths, the bed's reach.

