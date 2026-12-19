# Gauges

A gauge measures a shape and says where it is wrong, in numbers, before a render spends minutes showing it. Read
[`../INDEX.md`](../INDEX.md) first for which ones your project needs. Most are report-only: they never move a garment
or stop a render, they flag the likely rejections early.

Each entry: **what it is for**, **in and out**, **run**, **trouble looks like**, **use it when**, **grounded in**.

---

## Contours

The project rule: after any solver run and before any render, inspect the contours yourself (section cuts at several
heights, side and front profiles, and a bend or strain map on the flat pattern), and include the sheet when you show
John the result. A solve without its contour sheet is not ready to render.

### Contour sheet for folded sheets: `contours/contours.py`

**What it is for.** The inspection of a sheet solved with `folds.py`: is each fold the shape it was pressed to, and
where is the cloth strained or bent.

**In and out.** A `Folds` object after `bake` (and optionally a target). Out: `path.png` and `path.json`: sections
across each fold at five stations along its line (solved cloth dark over the target grey, in the crease's own frame),
sections at five heights, side and front profiles, the angle along each crease hinge by hinge against its target, and
on the flat pattern the strain (each triangle's worst edge against its cut length, blue none to red 3 % or more) and
the bend (grey flat to red 30 degrees or more, the creases' own edges in black).

**Run.** `Folds.bake` writes one every time it converges; by hand, `F.sheet(path)` or
`contours.contour_sheet(F, path)`. Numpy only (labels need PIL, which Blender's Python lacks: its sheets are
unlabelled, panels in the order above).

**Trouble looks like.** A fold section that is not one smooth hairpin; a crease angle that wanders along the line;
red strain away from the creases; a bend line where no fold was asked for; a perfectly round section where the real
thing is not.

**Use it when.** After every `bake`, every time. Compare the json between rounds for the stopping rule.

**Grounded in.** The strain is each edge's length against its length as cut (the first fundamental form compared, as
in the leather gauge); the bend is the dihedral angle at each edge.

### Collar fold contour sheet: `contours/collar_contours.py`

The bodice front's fold under the lapels: level sections up the V, sections square across each roll line (it should be
one smooth hairpin, the lapel lying parallel to the front), side sections, the front outline of the cut edges, and
each hinge's bend on the flat pattern.
```
COLLAR_FOLD_OUT=fold.pkl <the collar build> ; python3 tools/gauges/contours/collar_contours.py fold.pkl sheet.png
```
Use it on every lapel or collar round, with the base check below.

### Boot contours: `contours/boot_dump.py`, `contours/boot_plot.py`

The tall boot's bent pieces after the solver: sections at eight heights seen from above (leg grey, last orange dashes,
panels blue, tongue green), front and side profiles, and a bend map on each flat pattern.
```
CONTOUR_OUT=/tmp/boot.npz python3 tools/gauges/contours/boot_dump.py      (in Blender's Python: builds the boot)
python3 tools/gauges/contours/boot_plot.py /tmp/boot.npz sheet.png
```
**Trouble looks like.** Jagged sections; a crumple on the tongue's bend map (both caught on the laced boots, see
`docs/clothing-solvers/boots-and-hose-retrospective.md`).

### On open PRs

- `blender/base/contours.py` (PR #91): any built figure's level sections and upright profiles, every garment's
  outline over the body's. `python3 blender/base/contours.py FIGURE.blend --out SHEET.png --objects ... --z ...`
- `blender/base/stress.py` (PR #91): a garment's thread stretch and fold sharpness drawn on its flat cloth (white as
  cut, red stretched, blue crushed; dark lines are sharp creases). Linen that folds like paper shows here.
- `tools/render-queue/rq_flow.py` (PR #66, #85): the flow check, the strain and stress field across each garment
  after its build (stretch and squash percentiles, shear on the grain, Green strain, bending energy), with a heatmap.
  Jagged peaks mark dart tips, unequal paired seams, grain errors and missing ease.

---

## Fit

### Ease: `fit/ease.py`

**What it is for.** Setting each layer's ease from the measured body instead of by feel.

**In and out.** The outfit's spec (`blender/shared/riding_habit.json`: every layer under to over, its fabric and cut)
and a built scene with a pose function. It measures girths (a tape round a band of skin: the convex hull of the
band's points) at rest and in the pose strip's extremes, and derives, region by region,
`ease over beneath = standing ease + movement ease + pi * thickness * turn`, and the ease over the body. Out: the
spec's `derived` block, and `radial_u` / `radial_w` (the ease as a stand-off, ease / 2 pi, in units and in w).

**Run.**
```python
import ease
spec = ease.load()
d = ease.derive(spec, apply=pose_fn)    # in a built scene; pose_fn(name) poses the rig
ease.save(spec, d)
```

**Trouble looks like.** A region whose movement ease is large and whose cloth has no stretch (it will pull in that
pose); a layer whose ease over the body is under the thicknesses beneath it.

**Use it when.** Before drafting any layer of an outfit, and again when the body or the stack changes.

**Grounded in.** Tailoring's ease as standing ease plus movement ease; the turn of cloth (the inner face of a thick
cloth is shorter than its outer face by about pi times the thickness); girths read with a tape's convex hull. Every
landmark comes from the base figure (`female.py`), so another body gives other numbers with nothing changed.

### Layer gaps: `fit/layer_gaps.py`

**What it is for.** How far each garment stands off the one under it in every pose, and where a lower layer comes
through (a negative gap). Report-only.

**In and out.** The spec (via `ease.load()`), the poses, and a pose function, in a built scene. From each sampled body
point a ray goes out along the skin's normal through every layer: `gap(L) = inner(L) - outer(lower layer)`. Out:
`DIR/layer_gaps.json` per pose, pair and region (count, smallest gap, 5th percentile in mm, share negative, share under
the spec's ease, worst point), and `show_through`, worst first.

**Run.**
```python
import layer_gaps, ease
rep = layer_gaps.check(ease.load(), poses=('rest', 'arms-up', 'step'), apply=pose_fn, out=DIR)
```
The queue runs it after the build on requests with `--poses` (`tools/render-queue/rq_views.py`).

**Trouble looks like.** Any `show_through` entry; a 5th percentile under the spec's ease in the arms-up or step pose.

**Use it when.** Every layered outfit, every pose strip, before the first render. PR #91's `blender/base/spots.py`
then renders only a crop of each show-through spot instead of a full turn.

---

## Footwear

### Leather gauges: `footwear/leather_gauge.py`

**What it is for.** What a sheet of leather is asked to do, measured on the boot's mesh, so a distortion is traced to
its cause instead of smoothed where it shows. CLAUDE.md: measure before and after every change to a boot's shape,
weights or pose.

**In and out.** A boot figure (`--figure zipboot | heelboot | boot`, `--side`). Out: `DIR/gauge.json` and
`DIR/gauge-<name>.png` (each gauge as a colour map, three views). Six gauges:

| Gauge | Measures | Trouble | Run it when |
| --- | --- | --- | --- |
| `gauss` (angle defect) | how far a piece is from a sheet that lies flat | large total curvature on a piece meant to be one bent sheet | a new piece is cut |
| `strain` (principal stretches) | pull and squeeze, cut to sewn or rest to posed | under 0.9 or over 1.15 | weights, bend bands or the pose change |
| `fold` (dihedral) | creases | a line over 25 deg that is not a seam or an edge | a line shows and you need to know if it is geometry |
| `mean` (cotangent Laplacian) | bumps and dents | isolated spots on a smooth area | after smoothing, or a lumpy toe or heel |
| `symmetry` by station | the draft's evenness side to side | the ridge or middle off the axis | after drafting a toe or vamp |
| `pose_asymmetry` (mirror partner, Kabsch) | whether the two sides bend alike | mean over 0.02 units | a lopsided fit, or any rig change |

**Run.** `python3 tools/gauges/footwear/leather_gauge.py --out DIR [--figure zipboot] [--side R] [--size PX]` (or the old
`python3 blender/zipboot/gauge.py ...`); `--side L` for the left boot (default R). The numpy half runs without
Blender and can go in a test. Compare the boot at rest with the boot posed before blaming the shape: a line that is
only there posed is the rig.

**Misses.** Fit against a neighbour (a sole ledge, a loose heel) and the shape against the photo: use sections of
leather against leg and upper against sole, and refmeasure.

**Grounded in.** Differential geometry of developable surfaces: a flat sheet keeps K = 0 however it bends (Gauss's
theorema egregium), so the integral of |K| is the turning it must be stretched to take; the principal stretches are
the square roots of the eigenvalues of the pulled-back metric; mean curvature from the cotangent Laplacian; the
Kabsch fit for rigid motion. Numbers and the zip boot's history: `docs/clothing-solvers/zip-ankle-boot-retrospective.md`.

### Heel support and tension: `footwear/heel/study.py`, `footwear/heel/sheet.py`

**What it is for.** How a foot is carried on a heel: load shares, peak pressure, the tip, the shank's sag and safety,
the push the upper holds. `study.py` is both the heel's derivation from the foot and the gauge; `sheet.py` draws it.

**In and out.** The feet a build saved (`HEEL_DUMP=PATH`), optionally the built parts. Out: `OUT.png` and `OUT.json`
(sections, plantar pressure with the tread and centres of pressure, load shares against Cavanagh 1987, a sweep over
heel height, the waist's moment and sag), every number marked SOURCED or EXPERIMENTAL.
```
python3 tools/gauges/footwear/heel/sheet.py DUMP.npz OUT.png [--parts PARTS.npz] [--h CM] [--arch 1] [--cup 1]
```

**Trouble looks like.** Midfoot, forefoot or toe shares off Cavanagh's (the gauge is calibrated on the heel's share
and peak only, so the rest is the test); a tip angle or shank safety outside the sweep's safe band.

**Grounded in.** Golding, "The Manufacture of Boots and Shoes" (c. 1902): the seat point 1/6 of the foot's length,
the joint 5/7, the seat 3/4 of the tread at the joint; One & Awl 2024; Dooley 1912; Chen, Li and Wang 2020 (PeerJ
8:e10239: postural control worsens from 3.9 cm); Cavanagh, Rodgers and Iiboshi 1987 (heel 60 %, midfoot 8 %, forefoot
28 % standing barefoot); Broch et al. 2004; Wibowo et al. 2017; Raychoudhury et al. 2014 (the metatarsal line at 73
degrees); ISO 18896 / EN 12959 (shank stiffness); Perry and Burnfield 2010.

### On open PRs

- `blender/shared/drafttopo.py` (PR #87): topology of a draft before anything is sewn: Euler characteristic and genus
  of each piece and of the assembled garment, seams, openings, singular points, flattening limits, anchors and holds,
  buttons. A solve cannot fix a draft that is wrong here (Edelsbrunner and Harer 2010; Botsch et al. 2010).

---

## Tailoring

### Lapel and collar base check: `tailoring/collar_basecheck.py`

**What it is for.** The surface and the joins a lapel and collar are built on, measured before any fold is tuned on
top. Each check prints its number, its limit, where the limit comes from, and PASS or FAIL; exit 1 if any fails.

**In and out.** `FOLD.pkl` and `COLLAR.pkl` (the build's `COLLAR_FOLD_OUT` and `COLLAR_OUT`) and the build's log.
`--json OUT` for the numbers.
```
python3 tools/gauges/tailoring/collar_basecheck.py FOLD.pkl COLLAR.pkl BUILD.log [--json OUT]
```

| Check | Limit | From |
| --- | --- | --- |
| roll bend (normal curvature along the roll) | abs(kn) <= 0.6 per unit (R >= 4.2 cm) | the inner layer of the turned lapel squeezed by t / (2R), held to 10 % |
| roll sideways (geodesic curvature) | abs(kg) <= 0.6 per unit | a straight roll on the pattern is a geodesic on the garment |
| hollow under each lapel | 0.1 units (2.6 mm) | hair canvas cannot follow a hollow (UKY CT-LMH.176, ASG chest shield) |
| gorge held | 60 % | the lapel's edge sewn to the collar |
| gorge length | 5 % | seams pair edge for edge |

**Use it when.** Before tuning any lapel or collar fold, and after any change to the front's surface.

### On open PRs

- `blender/shared/continuity.py` and `tools/joins/` (PR #86): join continuity measured as class-A surfacing measures
  a patch boundary: G0 gap (mm), G1 tangent angle (degrees), G2 curvature deviation |kA - kB| / (|kA| + |kB|)
  (Autodesk Alias, "Continuity 2: Construction Tolerances"), each with its noise and a control station away from the
  join, so a step is told apart as the join's (modelling), the surface's (tuning) or the solver's. Presets for the
  neck into the head, the foot's top line, a lapel's roll. Also the queue's optional pre-render check
  (`rq_views.py --joins`).

---

## Colour

### Colour-map check: `color/colorcheck.py`

**What it is for.** Before a textured render: reads the colours a build will paint (from the materials' own ramps, not
typed hexes) and flags touching pairs that do not separate, or a part that reads black against what it lies on.

**Run.** `python3 tools/gauges/color/colorcheck.py boot [--out DIR]` prints the pairs table and writes
`colour-map.png` (every material's five ramp tones, each pair's gaps). Needs the build's Python modules (bpy).

**Limits (CIE Lab, D65).**
- touching parts: lightness gap 12 or more, or colour distance dE 25 or more;
- under 25 of lightness gap, the hue must differ by 20 degrees (CLAUDE.md: brown beside brown vanishes; separate by
  hue, not value alone);
- grayscale (relative luminance) gap 6 of 100 or more;
- an accent (eyelet rings) stands out from the leather by dE 8 or more but no more than the lace plus 2;
- a cord over a surface is lighter than that surface's shadow tone by 10 L and not darker than its mid tone by more
  than 8 L (a dark cord in a dark opening reads as a black hole).

**Trouble looks like.** `BAD` lines and a `WATCH` verdict. Fix flagged pairs on swatches first; no textured render
with an unresolved flag unless John accepts it (project rule).

**Grounded in.** CIE L*a*b* (D65) and the CIE76 colour difference; relative luminance for the grayscale view.

### Face colour-map check: `color/face_colorcheck.py`

The same limits on a dumped Face Creator face (`tools/face-creator/dump-face.cjs`): skin, eye shadow, liner, brows,
lips, eye white, iris and the hair's base tone.
```
python3 tools/gauges/color/face_colorcheck.py DUMP [--out swatches.png] [--hair 7e4c34]
```
Run it before any textured face render, and with `--hair` whenever cloth framing the hair changes colour.

---

## Hair

### Side density: `hair/side_density.py`

John's rule (2026-12-14): "the side should be almost the same density". Over each scalp point it counts the child
strands within a 1.5 mm spot (under 20 mm off the skin, and the low ones under 3 mm), in 4 mm bands 25 mm either side
of the fringe/pullback seam at the temples. Every band must sit within 10 % (`--tol`) of the section's own median
(John: "all the hairs in that same section should not differ by density by too much"); `--against-head` checks them
against the rest of the head instead. It exits 1 on a failing band and writes the bands with `--json`. Run it on child
lines (`/tmp/zd/childlines.py`-style npz with `side`) before any render of a parted or pulled-back groom. A thin band
shows the scalp first (show-through follows density against the scalp); a dense one reads as a ridge.

    python3 tools/gauges/hair/side_density.py CHILDREN.npz [--tol 0.10] [--json OUT.json]

### Layer ends on the hair beneath: `hair/layer_align.py`

John (2026-12-14, #519's temple: layered ends reading as a shelf): "make this fixes with proper smoothness gauges of how
the fields align". For the laid locks of a `low_pony_bangs` stage file it reads three things. The first is the angle
between each lock's last 20 mm and the pulled-back flow under it (in the head's tangent plane, the flow being the
inverse-square mean of the 8 nearest under-layer tangents): tip p90 must be at most 15 degrees. The second is the bends
over the last 30 mm: nodes under the 17.5 mm set bound are counted for a before and after, and any kink under 5 mm fails
it. A curvature comb along each lock past its root (G2) gives the peak over the median and the spikes (local peaks
over 3 x the median). The last is the stagger, how far each tip ends from its 3 root neighbours' tips along its own direction: a median
under 6 mm is a weight line (Milady: point cutting breaks it). With `--sdf` (the skin field, a `front-sdf-*.pkl` or a
render folder's `sdf.pkl`) it also reads the step: each tip's height over the hair beneath (the median height of the
under-layer's guide nodes within 15 mm), the edge a raised end shades as a dark notch (#523). Pass: p90 at most 1 mm.
Run it before and after any cut, turn or sink of a layer's ends.

    python3 tools/gauges/hair/layer_align.py LINES.npz [--sdf SKIN_FIELD.pkl] [--json OUT.json]

### Growth follows the flow: `hair/growth_follow.py`

Reads how far the grown strands (`photo_render.py --strands`) lie from the flow lines they were grown from, and at what
angle, at 2 to 95% of their length, per fall. Run it after any change to the growth (`photo_render.strands`,
`render.grow_children`) or to the stages laid on it. Target: under 1 mm and under 10 degrees (median) everywhere.
Round 52 it read 57 degrees at the fringe's roots; with the fringe grown along its own flow line it reads 2 to 8.

```
python3 tools/gauges/hair/growth_follow.py HEAD.json.gz CACHE [layers,noise]
```

### Join cover: `hair/join_cover.py`

**What it is for.** The interface between two sets of hair combed opposite ways (a fringe and the hair swept back from
it). Both sets leave the line between them, so cover is thinnest there, and hair that lies under the scalp cap is not
seen at all. A ridge or dark band across the head at a join is usually one of these, not the shading.

**In and out.** A head and a Face Creator strand asset (`bangs_creator_asset.py`). Rows across the join in three slabs,
each with `cover` (layers of hair over the scalp), `outer` (the surface's height, mm) and `buried` (the share of hair
under the cap), then the worst cover and the buried share within `--band-mm` of the join.
```
python3 tools/gauges/hair/join_cover.py HEAD.json.gz ASSET.json [--cap-mm 0.4] [--band-mm 12]
```

**Trouble.** Cover under 1 over more than a few mm; buried over 0.1; a step in `outer` over 2 mm between rows. On the
Warden's swept ponytail: cover 0.30 and buried 0.36 before the join work, 1.10 and 0.001 after.

**Misses.** What the join looks like lit: a covered join can still read as a line if the two directions catch the
light differently. Check the render from above as well.

**Grounded in.** Counting: cover is root density x distance from a line the hair leaves x a hair's width, so it must
fall to nothing at an unblended join. The thresholds are DRAFT.

### Face edge: `hair/face_edge.py`

**What it is for.** Hair that seems to cut the face or change its shape. An under layer of the strand asset (the
coverage layer, the mid layer) is drawn "in" from its strand; beside the face "in" is onto the cheek, so the layer
lies past the top hair as a dark line down each side and the face reads narrower.

**In and out.** Two close-ups of the face from the same camera, the creator's own hair and the groom
(`creator_shots.cjs PAGE PREFIX STYLE FACE creator|strands face=0/4/22/0.42`). The groom's face width against the
creator's, each edge's offset, and the tone of the hair right at the skin against the hair farther out.
```
python3 tools/gauges/hair/face_edge.py CREATOR-face.png GROOM-face.png
```

**Trouble.** Face width more than 1 mm under the creator's; the edge band's ratio well under the creator's. On the
Warden's wavy hair: -2.9 mm before, -0.6 mm after the hair beside the face lost its coverage and mid layers.

**Misses.** Which layer it is: render the layers in false colour for that (swap the strand shader's output per
layer). The skin test is by colour and assumes the creator's lighting. The mm scale is rough.

### Flow smoothness: `hair/flow_smooth.py`

**What it is for.** A hair flow that turns in corners. A flow built from separate eases (back behind the cheek, then
forward to the chest, then onto the body) can join them sharply and read as a zigzag; rank, turning-back and flux
gauges do not see it (John 2026-11-28 on the photo style's front fall).

**In and out.** The field's lines before any wave or curl is laid on them, and for each the node where it leaves the
head. Out: the bend radius read over 10 mm (minimum, 1st percentile, median), the share of nodes under the bound, the
worst lines with their heights, and the count of lines whose course round the body reverses more than once.
```
from flow_smooth import gauge;  gauge(lines, release, 'free')   # or 'set' for a fringe dried on a brush
```

**Trouble.** `ok` False. Free hair: over 1% of nodes under 45 mm (a hair's bending length: Goldstein, Warren, Ball
2012, "about 5 cm"; 45.4 mm from Robbins' modulus in `tail_lock_rods.py`), any node under 25 mm, or a line with more
than one reversal. Set hair: over 1% under 17.5 mm (a 35 mm round brush, ghd). The photo style's field v4: minimum
7 mm, 3.4% under the bound; after fairing: minimum 59 mm, none under.

**Misses.** Bends held by a contact (over an ear, at a tie) are real and will fail the free bound: pass only the free
part. It reads single lines, not whether neighbours stay parallel (that is the rank gauge).

**Grounded in.** The creator's own outline as ground truth (the project's hair rule). Thresholds DRAFT.

### Hair surface check: `hair/hair_check.py`

**What it is for.** Catching creases, seams and ledges in the fused hair, and clothes coming through it, before a
render is requested. It ray-casts; it never renders. About two minutes, no GPU.

**In and out.** A built `.blend` of any figure on the base rig (`warden.py --build-only --out DIR`). For each of the
eight facings an orthographic grid of rays reads the hair's smooth-shaded normal. Out: `hair-check.png` (problems red
and yellow) and exit 1 on failure.
```
python3 tools/gauges/hair/hair_check.py BLEND [--out DIR] [--views 0-7] [--cols 0,2,4,6] [--hair Hair]
```

**Trouble looks like.** `crease` (a fold inward sharper than a fillet of `CREASE_R`: a seam that renders as a dark
line), `ridge` (outward sharper than `RIDGE_R`: a piece's corner), `ledge` (hair stepping over hair by more than
`LEDGE_D` with the nearer side facing sideways: a lock lying on the fall instead of growing out of it), any blob over
`MIN_BLOB` pixels; clothes poking through in the walk frames.

**Use it when.** Any change to hair or to clothes next to it. PR #27 has a newer copy (`tools/render-review/hair_check.py`,
which also reads painted strand textures and runs inside `smoke.py`); take that one when it lands.

### Coverage renderer against the one-pass path: `tools/hair/coverage_lab.cjs`, `hair/coverage_gauge.py`

**What it is for.** Any change to how the Face Creator draws groom strands (`tools/face-creator/hair-fidelity.js`): the
blend, the alphas, the level of detail, a highlight. It shows whether the coverage renderer still gives the colour and
the strand contrast of the one-pass path, per hair colour, from fixed cameras.

**In and out.** A Face Creator page with a groom (`apply-hair-fidelity.py`). The lab steps the page's frames by hand
(one picture is one draw) and reads the canvas; shots are cached on the page's hash and each shot's own settings, so a
second run draws only what changed. The gauge reads the lab's folders and writes a sheet and the numbers.
```
node tools/hair/coverage_lab.cjs PAGE.html DIR [tones=name:#hex,...] [views=profile,back3q] [modes=fast,oit,cov,wsum] [scale=2] [flags=__oitLodPx:0]
python3 tools/gauges/hair/coverage_gauge.py SHEET.png --json OUT.json "one-pass=DIR:fast" "coverage=DIR:oit"
```
Five test tones by default (black, dark brown, ginger, blonde, grey). In the software renderer here a coverage frame
of the 28k-strand low pony takes about 35 s at 540 x 432 (it was 60 s with four strand passes), a one-pass frame 19 s,
the page's load 65 s.

**Trouble looks like.** The tail's `luma` or `sat` moving by more than a tenth between the two paths: the blend is
weighting the wrong hairs. Look at the `wsum` shot (the summed weight over the covered share): white where the weights
are the true transmittances, grey where hair is being left out (0.31 on the tail under the old fixed depth layers,
0.93 with the density volume). `strand` falling to a third: the strands are a few percent of a pixel each and have
been averaged away (`__oitLodPx:0` shows that exact blend).

**Grounded in.** McGuire & Bavoil 2013 (weighted blended order-independent transparency: exact when the weights are
the transmittances); Enderton et al. 2010 (stochastic transparency: the one-pass path's keep-or-drop is exact in the
mean, so its 2x shot averaged down is the reference); Wu et al. 2025 (thick strands under a 2 pixel width).

### On open PRs

- `tools/hair/creator_truth.py` (PR #88), the tracer: the Face Creator's own hair drawn from the groom's cameras, its
  outline in red and flow lines in blue over the groom, magenta where the creator has hair and the groom does not,
  cyan the reverse; `truth.json` gives overlap, missed and added area in cm2, and the outline's mean and 95th
  percentile distance in mm. John's hair rule: comb and cut to this outline, never by eye.
- `tools/render-queue/rq_hair.py`, `rq_bun.py` (PR #85): the hair stress test through walk, run, turn and twist, and
  the bun hold test (sag, drop, swivel, deformation, core and head piercing).
- `blender/shared/hair_bench.py` (PR #47): Blender's render of a hair asset beside the creator's, on the creator's
  cameras and lights, with a difference map.

---

## Faces, heads, measuring

### Cheek colour blend: `face/blush_shots.cjs`, `face/blush_ramp_sheet.py`, `face/blush_blend.py`

**What it is for.** How the blush and the cheek flush fade into the skin round them, before and after a change, on the
Face Creator's own render. `blush_shots.cjs` takes fixed-camera shots (hair hidden, the creator's light) of one face
under several settings in one page load, and skips shots newer than the page (its cache). `blush_ramp_sheet.py` lays
the shots side by side with two lines from the apple (up to the lower lid, in to the nose) and plots CIE L* and a*
along them; `blush_blend.py` maps dE against a plain face (blush and flush off) and gives the fall distance and
steepest fall from the footprint's peak.

**Run.**
```
node tools/gauges/face/blush_shots.cjs face-creator.html OUT Warden '{"plain":{"blush":0,"flushAmt":0},"old":{"blushForm":0},"new":{},"oldmax":{"blushForm":0,"blush":1.4},"newmax":{"blush":1.4}}'
python3 tools/gauges/face/blush_ramp_sheet.py OUT ramps.png
python3 tools/gauges/face/blush_blend.py OUT/plain-front.png OUT/old-front.png OUT/new-front.png --box 60,170,250,340 --nose right
```

**Trouble looks like.** A light bar between the colour and the lid (L* rising to a plateau then dropping: the highlight
sitting on top of the blush's edge); a* falling over less than about 20 px at this camera; pink on the nose's side wall.

**Misses.** L* along the lines is mostly the light's shading, so judge the blush's own fade on a* and on the dE map.
The line ends are set for the Warden at this camera; move them for another face.

### Face flow: `face/face_flow.py`, `face/render_clay.cjs`

**What it is for.** The brow-to-mouth lines a sculptor reads, traced on a reference photo and on a Face Creator head
from the same front orthographic camera, in one unit (the pupils' distance), with every gap listed: the brow-tip line
(the lit front plane's edge from the brow's underside down the bridge's side to the tip-defining point), the outer line
(the lid crease, the nasofacial groove, the wing's crease), the philtrum's columns and the upper lip's line; and the
landmarks between them (inner and outer eye corners, wings, tip-defining points, bow peaks, mouth corners).

**In and out.** `ref <photo> <refmeasure sheet>`: the photo's yellow strokes traced automatically (John marks his
references in yellow) and levelled on the pupils. `model <dump.json>`: a head dumped by `tools/face-check/dump-heads.cjs`
(PR #75). `compare <ref.flow.json> <model.flow.json>...`: `flow-gaps.md`, `flow-gaps.json` and `flow-sheet.png` (the
photo with both sets of lines, and each head's clay front with ours in cyan and the photo's in yellow).
`render_clay.cjs <creator.html> <out> [faces]` renders the cheap clay and raking-key matcap views (front, 3/4, side,
back, and close-ups of the brow-to-mouth region from the front and 3/4) with the hair hidden.

**Run.**
```
python3 tools/gauges/face/face_flow.py ref ref.png ref.measure.json --out flow
node tools/face-check/dump-heads.cjs face-creator.html dump Ranger,Rogue      (PR #75)
python3 tools/gauges/face/face_flow.py model dump/Ranger.json --out flow
python3 tools/gauges/face/face_flow.py compare flow/ref.flow.json flow/Ranger.flow.json --out flow
node tools/gauges/face/render_clay.cjs face-creator.html clay Ranger
```

**Trouble looks like.** The brow-tip line's waist far narrower than the tip-defining points (a fin of a bridge); the
outer line close in at mid-bridge (the side walls do not run out into the cheek); a large brow-to-nose join gap (the
brow's line and the nose's do not meet); many polygon sides at 1 mm or a sharp turn on a line (a step, not a flow);
the mouth's corners off the medial limbus, the wings off the inner corners.

**Use it when.** Any change between the brow and the mouth, before and after, with `face_lines.py` for the profile
angles a front view cannot see.

### Plane breaks: `face/plane_breaks.py`

**What it is for.** It reads the chisel from the tone, the way a draughtsman does, on a reference photo and on Face
Creator heads. Across the shadow trace's line at eight heights it measures where the front of the nose turns into its
side, how wide that turn is (sharp, firm or soft), how far the side turns, and how wide the climb from the shade back
onto the cheek is. Sources: Prokopenko and Hampton on edges (Proko), Horn on image intensities.

**In and out.** `ref <photo> <refmeasure sheet>`, `model <dump.json>` and `compare <ref.breaks.json> <model.breaks.json>...`.
It writes `plane-breaks.md`. Per height: `x_break` (pupil distances), `width`, `rise` and `radius` (mm, pupil distance
63 mm), `core` (the side's tone over the front's) and `turn` (degrees). On a head it adds `turn_geo` and `radius_geo`
from the true normals, a check on the tone reading.

**Run.**
```
python3 tools/gauges/face/plane_breaks.py ref ref.png ref.measure.json --out pb
python3 tools/gauges/face/plane_breaks.py model dump/Rogue.json --out pb
python3 tools/gauges/face/plane_breaks.py compare pb/ref.breaks.json pb/Rogue.breaks.json --out pb
```

**Limits.** The photo's light has more fill than the heads' key, so the photo's `turn` reads low; compare positions and
widths, which do not depend on it. Above the inner corners the brows' hair and the socket's tilt make `turn` unreliable.

### Shadow trace: `face/shadow_trace.py`

**What it is for.** It finds the shade's darkest line from under the brow's head, past the inner corner of the eye,
down the side of the nose and round its wing. It traces this on a reference photo and on Face Creator heads lit the
same way, from the same front camera, in the same unit as `face_flow.py`. It shows whether our shade runs where the
photo's does, as one smooth wave.

How each side is made:

- **The photo:** John's yellow marks are painted out (biharmonic inpainting), the image is levelled on the pupils,
  and its luminance is taken.
- **The heads:** a z-buffer of the head and eyes, with normals from it, lit by a soft frontal key from a little above
  (Lambert's law with a wrap).
- **On both:** the same opening is masked round each eye. The line is the darkest smooth path on each side: dynamic
  programming over rows 0.01 apart, with a penalty for bending.

**In and out.** `ref <photo> <refmeasure sheet>`, `model <dump.json>` and `compare <ref.shadow.json> <model.shadow.json>...`.
They write `shadow-gaps.md` and `shadow-sheet.png`. The sheet shows the photo's line in red, ours in blue, and the photo's
laid over ours in yellow. The measures are the line's x out from the midline at four heights:

- the brow's head (y -0.25);
- the inner corner (0);
- the bridge's side (0.25);
- round the wing (0.5).

From those come the wave (inset and outset against its narrowest point), its curvature's sign changes and its
sharpest turn.

**Run.**
```
python3 tools/gauges/face/shadow_trace.py ref ref.png ref.measure.json --out sh
python3 tools/gauges/face/shadow_trace.py model dump/Ranger.json --out sh
python3 tools/gauges/face/shadow_trace.py compare sh/ref.shadow.json sh/Ranger.shadow.json --out sh
```

**Trouble looks like.**

- The line out at 0.3-0.4 at the brow's head: the shade sits in the socket under the brow, not beside the bridge.
- The line out past 0.2 at the inner corner: the side of the bridge is lit down to the eyes.
- A sharp turn per 0.05 well above the photo's 27 degrees: a kink where one shade hands over to another.

**Use it when.** Any change to the nose's side, the socket's inner corner or the brow's head. Use it together with
`face_flow.py`.

**Grounded in.** Park 2011 (doi 10.3342/ceo.2011.4.2.55); Brito, Avashia and Rohrich 2020 (PMC7159929); Cangello and
Hilinski nasal analysis; plasticsurgerykey, Nasal analysis and anatomy; Bridgman, Constructive Anatomy; Proko, Planes
and forms of the head; Anatomy for Sculptors, Forming the head. The 35 degree edge of the lit plane is this gauge's own
choice (EXPERIMENTAL), between face_lines' 30 (tip-defining points) and 45 (dorsal lines). The numbers and the first
use: `docs/faces/face-flow.md`.

### Eye shape: `face/eye_measure.cjs`, `face/eye_views.cjs`

**Purpose.** Measures a creator head's eye openings in millimetres (from the head's own scale, 219 mm chin to crown)
and compares each with published adult female norms: the opening's outline (fissure width and height, MRD1 and MRD2,
intercanthal and outer canthal distances, canthal rise and tilt, the upper lid's peak and the lower lid's low point
across the pupil, the corner angles) and the lids' fit on the ball in 3D (the margin's thickness from the lash line to
the wet line, its width as the front view shows it, the lash line's depth and the canthi's depth behind the corneal
apex). `eye_views.cjs` draws one eye close in clay and a raking key from five fixed cameras (front, 3/4, profile,
from below, from above), centred on the eyeball, so before and after line up pixel for pixel.

**Run.**

```bash
node tools/gauges/face/eye_measure.cjs face-creator.html out.json Ranger,Warden,Sorceress
node tools/gauges/face/eye_views.cjs face-creator.html outdir Ranger - 0.2     # "-": no settings; 0.2: half-size in IPDs
```

**Trouble looks like.** A row flagged more than 1 sd off its norm. A margin width far from 2 mm (a wall or a knife
edge), a front-view margin width of 0 (the margin running straight back along the view axis: a beak in profile), a
canthus in front of the lash line's depth.

**Use it when.** Any change to the lids, the canthi, the crease, the socket or the eyeball, and any new face preset.

**Grounded in.** Rana et al. 2023 (PMC10371930); van den Bosch et al. 1999 (Br J Ophthalmol 83:347); Vaca et al. 2021
(PMC8830303); Jayaratne et al. 2013 (PMC3730197); PMC3482776; PMC5586704 (crease 7.98 mm in women); Entokey, Anatomy of
the Eyelids (margin about 2 mm; fissure 30-31 by 8-10 mm); StatPearls, Blepharoplasty (MRD1 4 mm). The norms and the
first use: `docs/faces/eye-shape.md`.

### On open PRs

All on open PRs; they land here under `gauges/face/` and `gauges/measuring/`.

- `tools/refmeasure/` (PR #89): comparative measurement of a reference image and of a render against it, the
  atelier method made repeatable: one unit, plumb and level lines, size, position and angle as ratios, the whole before
  the parts, one viewing position (`compare` warns when cameras differ). CLI plus a click-and-drag page. The project's
  standing rule: measure every reference with it before cutting, and the model after building.
- `tools/face-check/face_lines.py` (PR #75): Farkas' landmarks found on the head mesh, the standard soft-tissue
  profile and nasal analysis lines drawn on clay front, profile and base views, each measure against a published
  range.
- `blender/facecheck/facecheck.py` (PR #26): a figure's face built from its own Python without Blender, drawn and
  measured (lids against the eyeball, iris showing, paint on the lips, symmetry), in seconds.
- `tools/render-queue/rq_topo.py` (PR #69): the head mesh's topology (poles, edge loops round each feature, contour
  roughness) in zones measured from the head (H, IPD, the canon's eye width).
- `tools/face-creator/check-face.py` (PR #31): how closely Blender's lookup of a creator export lands on the
  creator's points.
- `tools/face-creator/skin-noise-check.py` (PR #48): the creator's GLSL noise against Blender's own (all under 1e-4).

## Game cloth (open PR #83)

- `tools/fabric-bench/bench.mjs`: fixed sheets on fixed bodies (hang, drape, fold, boot shaft, tasset), timed and
  measured the same way every run; `--cantilever` checks each material's bending length against its target.
- `tools/cape-lab/check.mjs`: the cape's loop drift, swing, settle time, frame-rate dependence, clearance, cloth in
  the body and jitter, without a browser.

---

## Render pipeline (stays in `tools/render-review/` and `tools/render-queue/`)

- `review.py check`: the reviewer's gate before the queue (shape, commit, merge, view flags, pitfalls, smoke, cache).
- `smoke.py`: runs a render script headless up to its first render. Exit 77 reached a render (good), 0 finished
  without rendering (good only if that was the intent, such as a .glb export), anything else is the script's failure.
- `rq_compare.py` (PR #53, #83): before and after on a fixed camera from cached results; refuses pairs whose cameras
  differ.
- `rq_flags.py` (PR #57): post-render artifact flags on every finished job.
- `rq_reject.py`: log every rejection before fixing it (project rule).

### Part cleft and bang seam: `hair/part_profile.py`, `hair/crown_step.py`

**Measures.** `part_profile.py`: the 95th percentile of the hair's height over the skull (mm) in 4 mm bands of distance
from the centre part, on top of the head and behind it. A cleft shows as a low first band. `crown_step.py`: where a
bang hair and a hair of the falls lie within 4 mm of each other on top of the head, the difference in their heights
over the skull (median, 10th and 90th percentile, mm). A seam shows as a step.

**Run.** `python3 tools/gauges/hair/part_profile.py HEAD.json.gz CACHE_DIR` and
`python3 tools/gauges/hair/crown_step.py HEAD.json.gz CACHE_DIR` (the photo field, `photo_waves.field2`, 16,000 lines).

**Read.** 2026-11-29, wavy photo hair: the cleft was 8 mm at the part against 25 mm 24 mm away (17 mm deep, two humps
in the front and back outlines); with the roots stood up at the part (`photo_waves._stand_at_part`) 17.7 against 24 mm.
The bang seam: 9.5 mm median once the bang's root lift used the falls' arc and envelope. Look at the crown as well
(`photo_render.py --crown`): the numbers do not show a ragged edge.

### Under-eye cuts: `face/under_eye_cuts.py`

Vertical sections from the lower lid down the cheek, read as the lid-cheek S: the lid fat's roll (convex), the seam
where the tear trough ligament and the ORL tie the skin to the rim (concave), the cheek's mound (convex) (Rohrich and
Pessa 2007; Wong et al. 2012). Run it after any change to the eye build, the lids, the face solve or the cheek, with the
creator's own head as `--ref`.

```
python3 tools/gauges/face/under_eye_cuts.py OUT_DIR HEAD.json [HEAD.json ...] --ref REST.json [--x 14,18,22,30,38]
```

| Reading | Pass | Source |
|---|---|---|
| `s_profile` per cut (from the canthus out, x 17 mm and more) | a seam 3 mm or longer centred 8 to 24 mm below the eyes, a convex run above, the cheek's mound (5 mm or longer, within 6 mm) below | anatomy above; lengths E |
| `dz` against the reference at 8 to 32 mm below, every 3 mm | within 1.5 mm (E) | the reference head |

Writes `cuts.png` (each cut with its straight trend taken off) and `report.json`. It caught what the renders did not
on the constrained midface: the flat cheek of the one-solve head (S fails), the outer seam 2.5 mm too deep and the
inner corner 2 mm proud (`dz`). See `docs/clothing-solvers/face-midface-constraints-retrospective.md`.

### Eye depth: `face/eye_depth_gauge.py`

How deep the eyeball sits in the face, on the final surface, against published numbers. Run it before and after any change
to the eye, the lids, the brow or the cheek.

```
node tools/face-creator/face-structure/scripts/dump_face.cjs ...   # the head as {v, f}; the eye meshes the same way
python3 tools/gauges/face/eye_depth_gauge.py HEAD.json EYES.json [--json OUT.json]
```

| Reading | Source value | Source |
|---|---|---|
| Brow's soft tissue in front of the cornea | 10 mm | Yaremchuk, Infraorbital rim (Plastic Surgery Key) |
| Under-eye rim's soft tissue behind the cornea | 3 mm | same |
| Outer rim behind the cornea | 15.4 mm (women), normal 12 to 21 | EyeWiki, Exophthalmometry (Hertel) |
| Globe across | 24.2 mm | Bekerman et al. 2014 |

`depth error` is the mean of the brow and under-eye errors, positive when the eye sits too deep; it flags over 1 mm.
The Warden at PR #112 reads +2.7 mm (brow 13.0, under-eye 0.6, outer rim 12.4 to 14.6): open, see
`tools/face-creator/apply-eye-depth.py` for why moving the globe alone does not fix it.

### Plane breaks on the face: `face/plane_breaks.py`

**Checks**: narrow bands of curvature on the skin (a ridge and a groove a few mm wide) that light picks up as a line, for
example a straight crease from the nose wing through the mouth corner to the jaw.
**Input**: `GUIDE_FACE.npz` (V, F; `--key V0` for the head before the warp), optional `OUT.png` (the curvature map, the
mask's outside dimmed).
**Method**: the head rasterised from the front at 5 px/mm with its vertex normals; curvature is the divergence of the
normal in the image plane; the band is the curvature minus its Gaussian mean (sigma 4 mm). Reported inside
`blender/face/cheek_fair.py`'s mask: band median, p90 and p99 (1/mm), and the broad form's RMS, which a fix should leave.
**Numbers (Warden, 2026-12-12)**: before the fairing, band median 0.0106, p99 0.143; after (K 1000), 0.0063 and 0.113; broad
0.0273 to 0.0268; the skin moves 0.86 mm at most.
**Run**: `python3 tools/gauges/face/plane_breaks.py /tmp/wf/gf13/guide_face.npz out.png` (about 30 s).

### Brow on the bone: `face/brow_shots.cjs`, `face/brow_bone.py`

**Purpose.** `brow_shots.cjs` shoots one brow close (front, 3/4, side, from below) with the scalp hair hidden and
writes the brow's hairs (points, length, height above the skin), the brow frame's grid carried onto the skin and the
head's dump. `brow_bone.py` sets that head on the measured skull (the guide head of `guide_face.py`, one similarity),
traces the orbital margin radially, cuts sections every millimetre along the brow through bone, skin and hairs, and
measures the brow's anchors: the lower edge over the margin, whether the brow straddles the skin's crest, the turn of
the skin's facing across the brow band, the peak against the limbus-to-canthus band, the tail against the head.

**Run.**

```bash
node tools/gauges/face/brow_shots.cjs face-creator.html out Warden
BROW_FRAME=old/current-frame.json node tools/gauges/face/brow_shots.cjs face-creator.html new Warden   # same camera
python3 tools/gauges/face/brow_bone.py out current SKULL_DIR GUIDE_DIR FLOW_JSON out/bone
```

**Trouble looks like.** `crest_in_brow` false over the ridge (x 15 to 42): the brow sits wholly on one plane and reads
flat. A lower edge more than about 4 mm over the margin, a peak outside the limbus-to-canthus band, a tail below the
head. Hair heights all equal, or over about 0.5 mm (a canopy).

**Use it when.** Any change to the brows, the brow ridge, the head under the faces or the eyes' seat.

**Grounded in.** Kashkouli et al. 2017 (PMC5587258); De Greef et al. 2006; Rufer et al. 2005; PMC8719974; PMC5561712;
PMC9870835. First use and numbers: `docs/faces/brow-study.md`.

### Brow rim cuts: `face/brow_rim_cuts.py`

**Purpose.** Sagittal cuts through the head at six brow stations (medial canthus to tail). Each cut marks the brow's
hair band, a target line, the most forward point of the ridge, and where the skin turns 30, 45 and 60 degrees down
into the socket. It shows whether the ridge's turn runs inside the brow (the plane break) or under it.

```
python3 tools/gauges/face/brow_rim_cuts.py OUT/current-brow_geo.json probe/geo.json field_lines.json cuts.png
```

**Trouble looks like.** The 30-degree turn lies more than about 1 mm under the brow's lower edge medially, or more
than about 3 mm under it at the apex: the brow sits on the front plane only and never crosses the break.

**Use it when.** Any change to the brow's height or the sculpt of the ridge.

**Grounded in.** PMC5587258 (a woman's brow 0.5–1 mm over the rim medially, about 3 mm at the apex). The 30-degree
turn as the mark of the rim is an assumption. First use: `docs/faces/brow-solver-params.md`.

### Eyeshadow ramp: `face/eyeshadow_dump.cjs`, `face/eyeshadow_ramp.py`

**Purpose.** Dumps the painted face around one eye (bare and with each make-up variant) with the lid wash's own frame
per pixel, and measures the wash per column: the lash line, crease and brow-bone turn from the normals, TPS, BFS, the
strength, its reach and feather, steps, lid against crease and outer against inner, and colour (ΔLab, chroma, hue).

**Run.**

```bash
node tools/gauges/face/eyeshadow_dump.cjs face-creator.html out Warden '{"warden":{}}'
python3 tools/gauges/face/eyeshadow_ramp.py out out/ramp
```

**Trouble looks like.** A plateau with a cliff (reach 50 to 10 % inside 0.15 BFS), the lid as dark as the crease,
max_step over 0.05 (marbling), chroma falling under the wash (an alpha mix greys the skin).

**Use it when.** Any change to eyeshadow, liner wash or the lid's paint.

**Grounded in.** Evans et al. 2021 (TPS, BFS); Temptalia, e.l.f. and Charlotte Tilbury placement guides; Kubelka-Munk
(Pang et al. 2025). Numbers: `docs/faces/brow-study.md`.
### Lid stand-off and lid section cuts: `face/lid_standoff.py`

How far the lid edge stands off the eyeball round the whole ring (36 meridians from the eye's centre), and six section
cuts through the lids, before against after. Run it before and after any change to the lids or the eyeball.

```
node tools/face-creator/dump-geo.cjs PAGE DIR                      # once per page state
python3 tools/gauges/face/lid_standoff.py OUT before=A/geo.json after=B/geo.json
```

| Reading | Source value | Source |
|---|---|---|
| Lid margin thickness on the globe | about 2 mm (pass line 2.5 mm) | Entokey, Anatomy of the Eyelids |
| Margin lies on the globe | contact, about 0.1 mm of tear film | Knop 2011 (PMC3077527) |

Stations 160 to 210 degrees are the inner corner and are left out. The Warden before the lid seat: p50 4.5 mm, 0 of 30
stations inside 2.5 mm; after: p50 2.3 mm, 20 of 30. Read the cuts for skin through the ball, a shelf at the lid edge,
and kinks where the fold returns to the face.



### Moulding gauge: `face/mould_gauge.py`

**What it is for.** Whether the skin round the eye reads as one moulded surface. 24 meridian section cuts per eye
(every 15 degrees, from the opening to 34 mm). Flags: a *cliff* (an inward turn tighter than 2.7 mm, the thinnest
skin, fat and muscle over the rim, PMC11748098), a *wall* (steeper than 70 degrees for over 0.6 mm), a *ring*
(cliffs at one distance on 40% of the meridians). The first inward turn above the opening is the crease, and the
first within 6 mm below it the lower lid's crease; those are allowed. Landmarks: brow ahead of the cornea (10 mm,
Yaremchuk), crease above the margin (8 to 11 mm in women of European descent, PMC5330792), inner corner forward of
the outer (Proko).

**Run.** `python3 tools/gauges/face/mould_gauge.py GEO.json OUTDIR [--compare OLD.json]`: gauge.json and gauge.png
(cuts with flags; the old head grey under the new). About 5 s.


## Lid contour gauge (`face/lid_contour_gauge.py`)

The eye opening's outline (`lid_seat.outline`) measured as oculoplastic surgeons measure lids: radial midpupil-to-lid
distances every 15 degrees over MRD1, the upper lid's peak and the lower lid's lowest point across from the pupil,
and the canthal tilt, against published norms (Br J Ophthalmol 2023 107:6; PMC12132956; PMC5330800; van den Bosch
1999). `python3 tools/gauges/face/lid_contour_gauge.py OUT.png [k=v]` writes the sheet and OUT.json. The ends of the
radial table (0-30 and 150-180 degrees) follow the corners, which come from van den Bosch; judge the shape on 45-135.

## Face flows (`face/face_flows.py`) and line flow (`face/line_flow_gauge.py`)

**What it is for.** The five flows a sculptor, a modeller and a facial surgeon read on a head, each cut from the mesh
and given a pass or fail: the front OUTLINE against an egg (straight runs and dents: a V lower face is "almost straight
lines from the zygoma arch to a narrow chin", PMC7605391); the OGEE in the three-quarter view (out at the brow, in at
the outer corner, out on the cheek, in toward the mouth; the cheek apex's height); the BROW-TO-TIP lines (the nose's
front plane edge each side: widths at root, mid-bridge and tip, kinks, and the step where the brow's line joins); the
PROFILE (nasofrontal, nasolabial and mentolabial angles, lips against Ricketts' E line, glabella ahead of the root);
and the SURFACE (plane breaks outside the lids, nostrils and lips). `line_flow_gauge.py` is the close check round
the eyes: reflection lines (zebra) and plane breaks in a ring 11 to 34 mm off each pupil, by sector.

Flow 6, the front-to-side edge: per height, where the skin has turned 45 and 60 degrees from the front; pass is no step
over 2 mm in 3 mm of height and no second bend deeper than 0.5 mm (a C has one bend). Warden before `face_planes.py`:
step 5.5 mm, a second bend 1.3 mm deep.

**Run.** `python3 tools/gauges/face/face_flows.py OUT.png GEO.json [GEO2.json ...]` and
`python3 tools/gauges/face/line_flow_gauge.py OUT.png GEO.json --ref OLD.json` (eye_mould's geo.json). Each writes its
sheet and OUT.json.

**Limits.** The profile's angle limits are the commonly quoted ones (Powell and Humphreys 1984) and were not re-read;
the outline's classes (egg within 2.5 mm and no straight run over 30 mm) and the ogee's apex band are this gauge's own
(E). The brow-to-tip line is found from the normal alone (30 degrees off the front), so a soft bridge reads wide.

## Perioral lines (`face/perioral_lines.py`)

Places the nasolabial fold (nose-wing crease top to the modiolus), the modiolus (10 to 20 mm outside the corner, 0 to
10 mm below it: Hur et al., KoreaMed 2283199) and the labiomandibular line (the depressor anguli oris's medial border,
29.95 mm off the midline below the lower lip and 14.85 mm at the jaw: Hur et al. 2008) on the head from anatomy, and
measures each: crease along it, step across it (cheek side forward of the lip side), and the angle at the modiolus.
`python3 tools/gauges/face/perioral_lines.py OUT.png GEO.json [GEO2 ...]`. Known limit: the relief is read on the front
depth map, so near the jaw's steep side the step reads high and the crease is hidden.

### Blink strain: `face/blink_strain.py`

    python3 tools/gauges/face/blink_strain.py POSES.json OUT.png [--json OUT.json]

Poses come from `solvers/face/eye_generative.mjs --blink` or `solvers/face/blink_turn.py`: each lid's stiff plate as a
grid of its own material points, the same points in every pose. Per pose and lid it reads each triangle's two
principal stretches against the open eye (the first fundamental form compared, as `contours.py` and `rq_flow.py` do),
the shear between the grid's directions, the share of the plate over 3 %, the edge's length, the soft part's length
from the inner corner, the best strain-free turn about the ball's centre with what it leaves over, and the gaps at the
puncta; it draws five poses coloured by strain and three charts. **Fail** when any of the plate is over 3 %.
On build T1: closing by redrawing the edges puts 99 % of the upper plate over 3 % (p95 stretch 1.43, p5 squash 0.46):
an edge is not a material. The rigid turn reads 0 % by construction and moves the strain into the soft part.

### Lashes: `face/lash_gauge.py`

    python3 tools/gauges/face/lash_gauge.py OUTDIR/lashes.npz [--json OUT.json]

Per lid: count against 90 to 160 upper and 75 to 80 lower (PMC6147748), length at the middle third and at the ends
(upper 7 to 8 mm, lower 5 to 6, longest at the middle), lashes medial of the punctum (must be none), the nearest any
lash comes to the eye (at least 0.3 mm), the mean lift and curl-up angle (Na et al. 2006's definition) and how many
lashes were lifted to clear the eye.

