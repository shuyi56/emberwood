# Solvers and gauges: the index

**Start every project and every thread here.** Read the decision guide for your kind of work, take the solvers and
gauges it names, and read their entries before you build anything. A gauge you have not run cannot catch the problem
it was written for, and every one of these was written after a problem cost rounds.

- **Solvers** find a shape: a fold, a drape, a strand's fall, a heel's height, a lacing's proportions.
  Docs: [`solvers/README.md`](solvers/README.md).
- **Gauges** measure a shape and say pass, fail or where it hurts: contours, strain, curvature, gaps, colour.
  Docs: [`gauges/README.md`](gauges/README.md).

Each entry gives the tool's purpose, inputs and outputs, how to run it, what trouble looks like, when to use it, and
the research it is grounded in.

## Layout

```
tools/
  INDEX.md                  this file
  solvers/
    folds/                  authored folds baked into the local fabric solver (folds.py)
    footwear/heel/          the heel's height and shape by gradient descent, and its stylized body
    hair/                   a ponytail's locks as hanging elastic rods (tail_lock_rods.py)
    tests/                  the solvers' regression tests (numpy and scipy, no Blender)
  gauges/
    contours/               contour sheets: sections, profiles, strain and bend maps after a solve
    fit/                    ease from the measured body, and the gap between worn layers
    footwear/               differential-geometric leather gauges; the heel's support and tension gauge
    tailoring/              the lapel and collar base check
    color/                  the colour-map checks (garments and faces)
    face/                   the face flow gauge (brow-to-mouth lines against a reference) and clay views of creator heads
    hair/                   the pre-render hair surface check
```

The old paths still work. Each moved file left a shim at its old path that runs the real file under the old module
name, so `import folds` with `blender/shared` on `sys.path`, and `python3 blender/zipboot/gauge.py ...`, behave exactly
as before (the shim is the Python documentation's "importing a source file directly" recipe:
`importlib.util.spec_from_file_location` plus `module_from_spec`, with the module put in `sys.modules` under the old
name before it runs). Edit the real file under `tools/`, never the shim. New code should use the new paths.

`folds.py` was moved byte for byte: its fold cache key hashes its own source (`folds.cache_key`), so any edit to it,
even a path line, would throw away every cached fold John approved. The key and a test bake were checked equal before
and after the move.

## Decision guide

Find your kind of project, then take everything in its row in order. "Every project" applies on top of all of them.

### Every project

1. **Reference measured first.** Any photo or reference image: `refmeasure` (PR #89, `tools/refmeasure/`) before any
   cut or model, and again on the render from the same camera, listing every gap.
2. **Head measured first** for any body, head, hair or clothing work: the head sets the ratios (project rule). The
   anatomy sources are in `blender/base/female.py`; for faces use the face checks below.
3. **Contours after every solve, before every render**: [`gauges/contours`](gauges/README.md#contours). A solve
   without its contour sheet is not ready to render.
4. **Colour map before any textured render**: [`gauges/color/colorcheck.py`](gauges/README.md#colour-map-check).
5. **Before the queue**: `tools/render-review/review.py check` and `smoke.py` (exit 77 means it reached a render,
   0 means it rendered nothing). After the render: `rq_compare.py` for before and after on a fixed camera (PR #53/#83),
   and log every rejection with `rq_reject.py`.
6. **Stopping rule**: track the gauge numbers each round; two small gains, a worse round, a returning flaw or five
   rounds means stop and report.

### By kind of project

| Project | Solvers | Gauges | Then read |
| --- | --- | --- | --- |
| **Soft garment** (cloak, cape, petticoat, skirt, sheet) | local fabric solver `blender/shared/fabric.py` (game twin `src/world/fabric-core.js`, PR #83); `folds` for any authored fold | `fit/ease.py` before drafting; `contours`; `fit/layer_gaps.py` per pose; flow check `rq_flow.py` (PR #66/#85); `colorcheck` | `docs/clothing-solvers/solver-issues.md` |
| **Structured garment for a final render** (chemise, bodice) | Blender cloth, as `blender/chemise/solver.py` and `blender/petticoat/cloth.py` drive it; cloth hand set on the swatch bench (`blender/chemise/swatch.py`, PR #91) | `contours`; `blender/base/stress.py` and `spots.py` (PR #91); `layer_gaps`; draft topology `drafttopo.py` (PR #87) before sewing | `solver-issues.md` S3 (armpit creases) |
| **Tailoring** (lapels, collars, rolls, pressed hems) | `folds` (pressed and rolled creases to a measured angle, with the fold cache) | `tailoring/collar_basecheck.py` first (the base before any fold is tuned); `contours/collar_contours.py`; join continuity G0/G1/G2 (PR #86) | `docs/clothing-solvers/lapel-and-collar-retrospective.md` |
| **Footwear** (boots, shoes, heels) | `blender/boot/last.py` (the last and the cut pieces); `solvers/footwear/heel` (heel height and shape); lace tension solver (PR #76) | `footwear/leather_gauge.py` before and after every shape, weight or pose change; `footwear/heel/study.py` and `sheet.py`; `contours/boot_*`; `colorcheck boot`; `drafttopo` (PR #87) | `zip-ankle-boot-retrospective.md`, `boots-and-hose-retrospective.md` |
| **Laces and pleats** | lace study on the game solver (PR #79, `tools/lace-study/`); lace tension solver (PR #76) | the study's own contour flags; `colorcheck` (lace against eyelets) | `docs/clothing-solvers/lace-and-pleating.md` (PR #79) |
| **Hair** | the head and body from the one mannequin, `tools/mannequin/` (the creator head on the Blender body; never a copied table); hair foundations (PR #88, `tools/hair/`): `scalp_field.py`, `groom.py` (rod model), `cards.py` for game cards; `solvers/hair/tail_lock_rods.py` for a tail's locks (3D rod statics); `wavy_flow.py` for loose long waves (wave locks as rods) | the tracer `tools/hair/creator_truth.py` (the creator's outline as ground truth, every gap marked); `hair/hair_check.py`; hair stress and bun hold tests (`rq_hair.py`, `rq_bun.py`, PR #85); `hair_bench.py` (PR #47); `colorcheck` cloth against hair; `tools/hair/coverage_lab.cjs` with `hair/coverage_gauge.py` for any change to how the Face Creator draws strands (colour and strand contrast per hair colour, coverage renderer against the one-pass path) | `docs/hair/blender-hair-tools.md` for any groom built with Blender's hair node tools (Interpolate, Clump, Noise, saving); `docs/hair/ponytail-recipe.md` for any tied style (ponytail: field, bangs, asset, tail locks); `docs/hair/low-ponytail.md` to pull the standard hair back into a tie in Blender; `docs/hair/root-patterns-and-guide-compression.md` for any part other than straight, a cowlick or double crown, or to test a style on a few guides first; `/mnt/project-files/hair-rebuild/ranger-foundations.md`; `docs/hair/rust-solvers.md` to build the Rust rod solvers (10x on a tail hang) |
| **Face, head, skin** | (none: faces come only from the Face Creator) | `face/face_flow.py` against the reference (the brow-to-mouth lines, same camera), `face/shadow_trace.py` (the shade from brow to wing), `face/plane_breaks.py` (the chisel read from tone), `face/eye_measure.cjs` and `face/eye_views.cjs` for any eye or lid change, the eye ray tracer `solvers/face/eye_rt` (Rust) for how a change reads under real optics (catchlights, the iris through the cornea, lid shadows), `face/brow_shots.cjs` with `face/brow_bone.py` for any brow change (and `solvers/face/brow_place.py` whenever the head under the faces changes), `face/blush_shots.cjs` with `face/blush_ramp_sheet.py` for any blush, flush or highlight change, `face/sculpt_compare/` against a reference sculpt (same cameras, 219 mm; nose and eye gauge, clay sheet, sections), with `face/render_clay.cjs` clay and key views; `face_lines.py` (PR #75); `facecheck.py` (PR #26); face topology `rq_topo.py` (PR #69); `check-face.py` (PR #31); `color/face_colorcheck.py`; `skin-noise-check.py` (PR #48); neck-into-head joins (PR #86) | `tools/face-creator/README.md` |
| **Anatomy and body proportions** | (built in `blender/base/female.py` from the measured head) | `refmeasure` against references; join continuity at the neck, shoulders and instep (PR #86); `contours` on the bare figure (`blender/base/contours.py`, PR #91) | `/mnt/project-files/anatomy/` |
| **Accessories** (chains, pendants) | the chain's Verlet drop in `blender/shared/accessories.py` | `contours`; `layer_gaps` (the chain over the clothes) | the module's docstring |
| **Game runtime cloth and capes** | `src/world/fabric-core.js`, `fabric-stiff.js` (PR #83) | fabric bench `tools/fabric-bench/bench.mjs` (bending length against target); cape checks `tools/cape-lab/check.mjs` (loop drift, clearance, jitter) | `tools/fabric-bench/README.md` (PR #83) |

### A new hairstyle

Start from a style file, not from code: `tools/hair/pipeline/README.md`. Copy the nearest `styles/*.yaml` (tied to a
tie: `warden-ponytail`; loose: `warden-photo-waves`), measure the reference into it, flag every number, and run
`python3 tools/hair/pipeline/run.py STYLE.yaml OUT`. The runner runs the Hair row's tools and gauges in the recipe's
order and stops at the field gate until John has seen the field.

## Catalogue

Status: **main** is on main in this folder; **main (stays)** is on main outside this folder, for the reason given;
**PR #N** is on an open draft PR and moves here when it lands (the PR's own path is given).

| Tool | Kind | Domain | Runs on | Status and path |
| --- | --- | --- | --- | --- |
| Authored folds | solver | cloth, tailoring | numpy | main: `solvers/folds/folds.py` |
| Heel optimizer | solver | footwear | numpy | main: `solvers/footwear/heel/optimize.py` |
| Stylized heel | solver | footwear | numpy | main: `solvers/footwear/heel/stylize.py` |
| Endpoint flow (the smoothest line from a set root to a set end, kept off the head; the photo hair's fringe) and the flow diagrams (`tools/hair/overlays/`: roots only, the head, the whole field over the photo) | solver, gauge | hair | numpy, pillow | PR #99: `solvers/hair/endpoint_flow.py`, `tools/hair/overlays/` |
| Sheet flow (a styled section solved as one surface in 3D, its hairs as lines on it, held off the body along the normal only; the photo hair's fringe) | solver | hair | numpy | PR #99: `solvers/hair/sheet_flow.py` |
| Hang rods (where hair comes to rest: every strand a rod under gravity, on the body with friction, among the other hair; a comb step; use it instead of drawing a section's path) | solver | hair | numpy, scipy | PR #99: `solvers/hair/hang_rods.py` |
| Clamped rods (hair hung from a tie or band with a rod's fourth-order bending, the hair's 5 cm bending length, so the clamp's direction is carried into the hair; hang rods' fill, body and lengths) | solver | hair | numpy, scipy | `solvers/hair/clamped_rods.py` (cantilever gauge: run the file) |
| Tail lock rods | solver | hair | numpy, scipy | PR #97: `solvers/hair/tail_lock_rods.py` |
| Rod solvers in Rust (`hang_rods`, `clamped_rods` and `tail_lock_rods` loops, pony_joint's walk; native for Python, WASM for the browser; `HAIR_RODS_BACKEND` picks, auto = Rust when built; checked against the Python reference) | solver | hair | Rust (pyo3, wasm32) | this branch: `solvers/hair/rods_rs/`; docs `docs/hair/rust-solvers.md`; test `solvers/tests/test_rods_rust.py` |
| Growth follows the flow (grown strands against their flow lines: distance and angle along the length) | gauge | hair | numpy, scipy | PR #99: `gauges/hair/growth_follow.py` |
| Root solve for tied hair (exit in the growth direction at the scalp's exit angle, turn over the tension's bend length, settled on skin and stack) | solver, gauge | hair | numpy, scipy | this branch: `tools/hair/root_solve.py` on `solvers/hair/hang_rods.py` (PR #99's, identical); asset flag `--root-solve`; overlays `hair/overlays/pony_roots.py`, clay `hair/pony_roots_render.py`, `hair/pony_asset_compare.py` |
| Stage cache keyed on a stage's own inputs and code syntax tree | tool | any | numpy | this branch: `tools/hair/stage_cache.py` (from `photo_waves._cached`, PR #99); asset flag `--cache DIR` |
| Fringe comb and cut (headings combed to neighbours, tip flick out, grown to the cut line, umbrella cut with a point cut) | solver, gauge | hair | numpy, scipy | this branch: `tools/hair/bang_comb.py`; asset flag `--bang-comb` |
| Unbound hair for face-framing locks (left out of the tie, hung from its roots as curls) and per-hair reuse of the root solve | solver | hair | numpy, scipy | this branch: `tools/hair/front_locks.py`, `root_solve.hang_free` and `root_solve._reuse`; `stage_cache.unit_hash` for draws tied to a root; asset flag `--front-locks` |
| Join cover (hair combed opposite ways: cover, height, hair under the cap) | gauge | hair | numpy | PR #97: `gauges/hair/join_cover.py` |
| Side density (the sides of the head within 10 % of the rest of the head's hair density, in 4 mm bands across a part or seam; John's rule) | gauge | hair | numpy, scipy | this branch: `gauges/hair/side_density.py` |
| Layer ends (a layer's ends against the flow beneath: tip angle, kinks, stagger along the flow; weight lines) | gauge | hair | numpy, scipy | this branch: `gauges/hair/layer_align.py` |
| Face edge (an under layer of the hair drawn onto the cheek: face width and edge tone against the creator's) | gauge | hair | numpy, pillow | PR #99: `gauges/hair/face_edge.py` |
| Flow smoothness (bend radius of a hair flow against a hair's bending length; reversals) | gauge | hair | numpy | PR #99: `gauges/hair/flow_smooth.py` |
| Part cleft (the hair's height over the skull by distance from the part) and bang seam (height step between bang hairs and the hair beside them) | gauge | hair | numpy, scipy | PR #99: `gauges/hair/part_profile.py`, `gauges/hair/crown_step.py` |
| Root patterns and guide compression (growth as charges: whorls, cowlicks and saddles with index sum +1; parts as curves; settles hung with hang_rods; guides by QR on a part- and whorl-aware graph, filled by a band-limited fit; hang only the guides; Hodge split and two Poisson solves of the growth field) | solver, gauge | hair | numpy, scipy, matplotlib | this branch: `tools/hair/root_patterns/study.py`, `hodge_fit.py`; write-up `docs/hair/root-patterns-and-guide-compression.md` |
| Hair from a reference photo (combed lines lifted onto one outer surface, falls as a flow field, bangs as one S sheet, locks in the falls; render beside the photo) | solver | hair | numpy, scipy, pillow | PR #99: `tools/hair/photo_waves.py`, `tools/hair/photo_render.py` |
| Solver regression tests | test | cloth | numpy, scipy | main: `solvers/tests/` |
| Local fabric solver (Python) | solver | cloth | numpy (scipy for MeshBody) | main (stays): `blender/shared/fabric.py`; PR #85 edits it, moves after it lands |
| Local fabric solver (game) | solver | cloth, hair | node, browser | PR #83: `src/world/fabric-core.js`, `fabric-stiff.js` |
| Blender cloth drivers | solver | cloth | Blender | main (stays, per garment): `blender/chemise/solver.py`, `blender/petticoat/cloth.py`; PR #91 `blender/skirt/settle.py` |
| Boot last and pieces | builder | footwear | Blender | main (stays, the boot is built from it): `blender/boot/last.py` |
| Chain drop | solver | accessories | Blender | main (stays, inside the module): `blender/shared/accessories.py` |
| Lace tension solver | solver | footwear, laces | numpy | PR #76: `blender/shared/lace_tension.py` |
| Lace and pleating study | solver | laces | node | PR #79: `tools/lace-study/` |
| Scalp field, groom, cards | solver | hair | numpy | PR #88: `tools/hair/` |
| Bangs flow (B/D blend over the ponytail's side flow) | solver, gauge | hair | numpy, scipy | this PR: `tools/hair/bangs_flow.py`, `bangs_draw.py`, `bangs_render.py`; `bangs_join.py` (continuous G0/G1 join to the side hair, and its one-sided-fit gauge with an in-family control) |
| Wavy hair as wave locks (the Warden's long waves: rods with the creator's wave, the ponytail's finish), creator shots | solver, gauge | hair | numpy, scipy; node, Playwright | main: `tools/hair/wavy_flow.py`, `tools/hair/creator_shots.cjs` |
| Full groom as the creator's wavyFull asset (wave set plus swept bangs, baked: depth, light, iso, dye, cap, part) | solver | hair | numpy, scipy | `tools/hair/groom_creator_asset.py` (then apply-hair-fidelity.py wavyFull=OUT/asset-wavyFull.json) |
| Updo groom (blender/hair/updo guides.npz, all four layers) as a creator strands asset for the wavy hair's strand renderer (baked: depth, light, iso, dye, cap, part) | solver | hair | numpy, scipy | `tools/hair/updo3d/updo_creator_asset.py` (then apply-hair-fidelity.py messyLowBun=OUT/asset-messyLowBun.json, shots with creator_shots.cjs) |
| Updo groom (guides.npz, all four layers) on the clay mannequin with the wavy groom's fibre renderer (render.py, groom_full_render's light), hairs per curve from build.py REF | renderer | hair rendering | numpy | `tools/hair/updo3d/updo_fibre_render.py` |
| The full groom in motion (wave set plus swept bangs through rq_hair.py's settle and five motions, then animated front and side) | gauge | hair | numpy, scipy | `tools/hair/groom_motion.py` (rq_hair.py and its fabric in `tools/render-queue/`, `hair_fabric/`) |
| Hair dye: balayage strips and lowlights painted per point on a groom (top layer only, heaviest round the face), read by the creator's strand shader | solver | hair | numpy | `tools/hair/hair_dye.py` (wavy_flow.py writes it into the asset, hair-fidelity.js `strands.dye`, `look.dye`) |
| Stylist blonde dye: a natural level 3 lightened through its underlying pigment (melanin model fitted to the chart), shadow root melted, golden lowlights, blue-violet gloss solved to natural-blonde chroma; per point colour and porosity, read by the creator's strand shader | solver | hair | numpy, scipy, pillow | `tools/hair/hair_blonde.py` (`strands.col`, `strands.por`, `look.cap_col`, `look.por_spec` in hair-fidelity.js); write-up `docs/hair/blonde-dye.md` |
| Renderer colour gauge: a thick hair swatch of one known colour rendered by render.py under a driver's light should come back at its own chroma and hue (grey shadow strips 40-50%; the forward-scattering tint keeps it) | gauge | hair rendering | numpy, pillow | `tools/hair/render_swatch.py` |
| Dyed groom in Blender as cheap locks (colour check): the recipe colour per point exported with the mannequin head and body (`tools/hair/blonde_blender_prep.py`, cached stages), drawn as Cycles hair curves in the Principled Hair colour parametrisation under the mannequin light | renderer | hair rendering | Blender (bpy), numpy | `blender/hair/blonde_locks.py` |
| Inner layer of a groom: section-cut gauge (root density against LS20, height over the skin, stacking by root height) and new hair grown where the scalp is short, laid under the top layer along the hair over it; adds `strands.tier` | solver + gauge | hair | numpy, scipy | `tools/hair/inner_layer.py` (layer pass: `blonde_render.py --mode layers`) |
| Mannequin light in the creator: the rig of blender/base/views.py look_3d (key, rim, fill, floor bounce, grey world, AgX) as creator lights by irradiance at the head, and the hair's baked light re-baked toward it; `LIGHT_RIG=` in creator_shots.cjs | tool | hair, any creator shot | numpy | `tools/face-creator/mannequin_light.py` |
| Blender head in the creator: the Blender face build (blender/face/guide_face.py) as per-vertex offsets on every creator face, and the creator's bare skin paint read back per vertex for Blender | solver | face | numpy, node | `tools/face-creator/blender_head.py`, `apply-blender-head.py`, `export-skin-paint.cjs`, `skin_paint_table.py`, `build_page.sh` |
| Hair depth shade: per point, the hair over each strand point (deep-opacity falloff), so covered layers sit darker than the top one; read by the creator's strand shader | solver | hair | numpy, scipy | `tools/hair/hair_depth.py` (wavy_flow.py photo-field writes it as `strands.ao` with `look.depth_dark`; re-shade a written asset with its CLI) |
| Raised roots reused: the natural part's solved roots (part and lift, the 20 to 45 mm set) laid over another groom's root solve, no re-solve | solver | hair | numpy, scipy | `tools/hair/raised_roots.py` (data `tools/hair/data/raised_roots.npz` from part_lift.py --natural's stage cache; photo_waves.RAISED_ROOTS) |
| Wave set: loose long hair cut (over-directed to a face guide and a long-layer guide), sectioned in rows from the nape up with the face frame first, curled by section (face frame away from the face, then alternating, 2 in ends out, a few sections skipped), sprayed sections held together (hang_rods `cohere`) or hung as lock rods (wavy_flow.hang_locks `hand`) | solver | hair | numpy, scipy | `tools/solvers/hair/wave_set.py` |
| Standard hair profile: standard roots (scalp field, guides 4.6 mm apart by hair count) and standard lift (h = T(1-(1-s/L)^2); natural, half off base, on base from salon base control), drawn as guide hairs with section cuts; cached stages, `--quick` | solver, gauge | hair | numpy, scipy, matplotlib | `tools/hair/standard_profile.py`; guidelines `docs/hair/standard-profile.md` |
| Low ponytail tail hang with the cheap rod solver: the drawn head held as a fixed fill, each tail pinned at the band and hung with clamped_rods (a rod's bending from the band's launch cone, gravity, the head, neck and back as one field, hair on hair), the rest fill calibrated to the photo's tail width | solver | hair | numpy, scipy | `tools/hair/pony_hang.py` (on `solvers/hair/clamped_rods.py`; after `low_pony.py`) |
| Blender hair settle: the drawn lines settled with Blender 5.3's bundled Hair Dynamics (XPBD rods), roots on the skin, ears and body capped as colliders, 7.5 mm points, 100 substeps; `--hold-z`, `--set`, `--no-ears` for tests; cached. Gauges against the drawn lines: `settle_sheet.py`; a hand declump: `declump.py` | solver, gauge | hair | Blender (bpy 5.3), numpy, scipy | `tools/hair/blender_settle.py`, `tools/hair/settle_sheet.py`, `tools/hair/declump.py`; `docs/hair/standard-profile.md` section 6 |
| Low ponytail from the standard hair: tie placed at the nape from the head's back profile (band on the nape hairline, radius from packing), every guide brushed back along a great arc round a pole at the front hairline's centre, layered by travel, draped over the ear, cubic into the band; the head held as brushed and the tail hung in Blender (`blender_settle.py --hold-len`); section cuts and a groom for render.py | solver, gauge | hair | numpy, scipy, matplotlib; Blender (bpy 5.3) | `tools/hair/low_pony.py`; method `docs/hair/low-ponytail.md` |
| Ponytail pull as a flow of hair: Poisson continuity on the scalp (every root a source, the tie the sink), the part a barrier with line sources, a crown whorl as a vortex with its counter-vortex at the tie, ears as holes; and a tie map scoring where a tail wants to go (heat-method geodesic pull against growth) | solver, gauge | hair | numpy, scipy, matplotlib | `tools/hair/pull_field.py` (`low_pony.py --pull flow`), `tools/hair/tie_map.py`; method `docs/hair/low-ponytail.md` (The pull as a flow of hair) |
| Parting line: where the hair parts, measured on the strands, marked on the scalp cap; the creator paints it as a line of scalp with hair tone either side (look.part) | solver | hair | numpy | `tools/hair/part_line.py` (wavy_flow.py writes `cap.part`; re-mark a written asset with its CLI; shader in `face-creator/hair-fidelity.js`) |
| Eye as optics, ray traced (tear film mirror, clear conicoid cornea, aqueous, recessed iris, soft limbus, the key's caustic on the iris), beside the creator's opaque shell; gauges for the catchlight's size, place and brightness, the pupil's shift, the caustic's gain | solver, gauge | face, eye | numpy, pillow | `solvers/face/eye_trace.py`; study `docs/face/eye-catchlight-study.md` |
| Eyelids solved on the eyeball for the traced eye (a convex bed from ball to corners, each margin a plane cut through the corners with its tilt solved to MRD1 and MRD2; gauges for the arcs, the peak, the wrap in depth) | solver, gauge | face, eye | numpy, pillow | `solvers/face/eye_lids.py`; `eye_trace.py --lids` |
| The eye's inner corner as a generative model (parameters in, lid lines, puncta gaps, lid edges, menisci and caruncle out; the tangent and cone relations of build T1; runs in the browser) | solver | face | node (no packages) | `solvers/face/eye_generative.mjs` |
| A blink as a turn of each lid's stiff plate about the eye's centre, pinned at the outer corner (what the soft inner part must do: slack, bend, puncta gaps, the shut edges' misfit) | solver | face | numpy | `solvers/face/blink_turn.py` |
| Blink strain (each lid plate's principal stretches, shear and share over 3 % against the open eye, pose by pose; the strain-free turn left over; a strain map) | gauge | face | numpy, matplotlib | `gauges/face/blink_strain.py` |
| Elastic blink: the tarsal plates as spring shells on the ball, sealed at shut, strain where the forces put it (Rust; Python reference) | solver | face | rust (serde_json); numpy, scipy for the reference | `solvers/face/blink_rs` |
| The lids as circles through both corners; a blink as their plane turning about the corner-to-corner line, the margin sliding nasally (EXPERIMENTAL) | solver | face | numpy | `solvers/face/lid_pencil.py` |
| The lid's fold in a blink as a rolling loop, per slice, closed form (EXPERIMENTAL, not yet usable: rejection 789) | solver | face | numpy | `solvers/face/lid_fold.py` |
| Eyelashes grown on the solved lid margins (root field, curled rods, clearance from the eye, clay render) | solver | face | numpy, scipy, trimesh, pillow | `solvers/face/lashes.py` |
| Lash gauge (counts, lengths, none medial of the punctum, clearance from the eye, lift and curl) | gauge | face | numpy | `gauges/face/lash_gauge.py` |
| Iris shading as an eclipse: the lid's and lashes' umbra, penumbra and antumbra solved in 3D for a light of finite size (limb darkened), sampled on the iris through the cornea; fits of the edge and penumbra width per column; the eclipse as each iris point sees it | solver, gauge | face, eye | numpy, pillow | `solvers/face/iris_eclipse.py`; study `docs/face/iris-eclipse-study.md` |
| Iris generator: albedo (seeded noise) x (cornea gain x eclipse V x lash band + fill), closed form for compact lights and a solved table for any size, checked against the solve | solver, gauge | face, eye | numpy, pillow | `solvers/face/iris_gen.py` |
| Iris colour from separate pigment populations over the layered iris (ILIT), with the lit relief and two pigment depths; presets blue to dark and violet | solver | face, eye | numpy, pillow | `solvers/face/iris_colour.py`; `iris_eclipse.py --colour --relief` |
| Crypts as small eclipses (crypt walls shadowing the floor, horizon map on the iris texture; EXPERIMENTAL depths) | solver | face, eye | numpy, pillow | `solvers/face/crypt_eclipse.py` |
| The traced eye seated in the Face Creator's own head (the skin as a signed grid; the opening measured from the eyeball's centre; lids through landmarks lofted in, EXPERIMENTAL) | solver | face | numpy, scipy, node | this branch: `solvers/face/eye_face.py` |
| Eyelashes as rods with the follicle's curvature (lift and curl arcs in rows on the lid edge), drawn as flat fibres over the traced eye to check geometry. EXPERIMENTAL; brows are PR 132's (`docs/faces/brow-study.md`) | solver | face, hair | numpy, scipy, pillow | this branch: `tools/solvers/face/eye_lashes.py` (`eye_trace.py --lashes`) |
| Contour sheet (folds) | gauge | cloth | numpy (PIL for labels) | main: `gauges/contours/contours.py` |
| Collar fold contour sheet | gauge | tailoring | numpy, matplotlib | main: `gauges/contours/collar_contours.py` |
| Boot contour dump and plot | gauge | footwear | Blender, then matplotlib | main: `gauges/contours/boot_dump.py`, `boot_plot.py` |
| Figure contours | gauge | any garment | Blender | PR #91: `blender/base/contours.py` |
| Leather gauges | gauge | footwear | Blender (numpy half without) | main: `gauges/footwear/leather_gauge.py` |
| Heel support and tension | gauge | footwear | numpy | main: `gauges/footwear/heel/study.py`, `sheet.py` |
| Ease | gauge | fit | Blender | main: `gauges/fit/ease.py` |
| Layer gaps | gauge | fit | Blender | main: `gauges/fit/layer_gaps.py` |
| Lapel and collar base check | gauge | tailoring | numpy, scipy, shapely | main: `gauges/tailoring/collar_basecheck.py` |
| Colour-map check | gauge | colour | Blender's Python modules (reads the ramps) | main: `gauges/color/colorcheck.py` |
| Face solve in Rust (face_rs: sparse Cholesky with the pattern analysed once, parallel ray casts for depth maps, face_planes' fits; native and WASM) and fast.py, which the face chain uses when it is installed | solver | face | rust (faer, pyo3, rayon), numpy, scipy | this branch: `solvers/face/face_rs/`, `solvers/face/fast.py`; `docs/face/face-solve-speed.md` (lid change 98 s to 39 s) |
| The eye build (eye_region's mould path: outline, columns, rows, conjunctiva's sheet, caruncle, moulding, carve) and face_solve's solve in Rust, in face_rs (`eye_build`, `face_solve`), stages cached; the same parameters and constants, checked against Python | solver | face | rust (faer, pyo3) | this branch: `solvers/face/face_rs/src/eye.rs`, `src/solve.rs`, `check_eye.py`; `docs/face/eye-rust-port.md` (both eyes 47 s to 6.2 s); test `solvers/tests/test_eye_rs.py` |
| Face colour-map check | gauge | colour, face | numpy, PIL | main: `gauges/color/face_colorcheck.py` |
| Face Creator slider speed (time a slider move per stage with the CPU profiler; check a page change gives the same head, eyes and paint bit for bit, before and after times per slider) | gauge | face | node, playwright | this branch: `face-creator/profile-sliders.cjs`, `face-creator/compare-sliders.cjs`; `docs/face/slider-speed.md` |
| Face flow (brow-to-mouth lines against a reference) | gauge | face | numpy, scipy, PIL, scikit-image | main: `gauges/face/face_flow.py` |
| Shadow trace (the shade's line from brow to wing against a reference) | gauge | face | numpy, scipy, PIL, scikit-image | main: `gauges/face/shadow_trace.py` |
| Eye seat (the creator's eyeball against Blender's: lid crossings, opening and pupil height in front projection) | gauge | face | numpy | this branch: `gauges/face/eye_seat.py` |
| Plane breaks (narrow curvature bands on the face that light picks up as lines; band strength inside the cheek mask) | gauge | face | numpy, scipy, PIL | this branch: `gauges/face/plane_breaks.py` |
| Sclera reds (tint and vessel cover per ring, photo against map) | gauge | face | numpy, scipy, PIL | this branch: `gauges/face/sclera_reds.py` |
| Lid junction (gap between the eyeball and the lining edge behind the lids, across the eye) | gauge | face | numpy | this branch: `gauges/face/lid_junction.py` |
| Brow band (the brow's lower line walked square to the solved top line, faired, field rebuilt between the two) | solver | face | numpy, scipy | this branch: `solvers/face/brow_band.py` |
| Brow on the bone (the creator head set on the measured skull; the orbital margin traced radially; sections of bone, skin and brow; the anchors against Kashkouli 2017) | gauge | face | numpy, scipy, matplotlib | this branch: `gauges/face/brow_bone.py` |
| Brow shots (fixed-camera brow close-ups with the scalp hair hidden; the brow hairs, the brow frame's grid on the skin, the head dump) | gauge | face | node, Playwright | this branch: `gauges/face/brow_shots.cjs` |
| Brow place (the creator's brow table solved on the bone: lower edge to the margin, apex, tail) | solver | face | numpy, scipy | this branch: `solvers/face/brow_place.py` |
| Eyeshadow ramp (the lid wash per column: TPS, BFS, reach, feather, steps, lid against crease, colour) | gauge | face | node, Playwright, numpy, PIL | this branch: `gauges/face/eyeshadow_dump.cjs`, `eyeshadow_ramp.py` |
| Lid seat (the lids rebuilt as a shell on the eyeball in its spherical coordinates, seven bounded parameters fitted to the face; EXPERIMENTAL preview) | solver | face | numpy, scipy, trimesh, node | this branch: `solvers/face/lid_seat.py`, `tools/face-creator/dump-geo.cjs`, `apply-lid-seat.py` |
| Eye hollow curves: the orbit rim's outline and depth, tissue over it, the brow's line and the under-brow fat pad as parameters with sourced ranges; draws its curves | solver | face | numpy, matplotlib | this branch: `solvers/face/eye_hollow.py` |
| Lid shell: a sheet of skin as one least-bending surface, pinned along curves, hinged at a crease, with contact against the eyeball, cornea and rim tissue (library, used by the eye region) | solver | face | numpy, scipy | this branch: `solvers/face/lid_shell.py` |
| Eye region generated from its parameters (new lid ring on the eyeball from the opening's outline and the lid profile, lacus at the inner corner, stitched to the face; EXPERIMENTAL, one eye, clay) | solver | face | numpy, scipy, trimesh | this branch: `solvers/face/eye_region.py` |
| Clay views of a mesh dump (five views of one eye, flat grey) | gauge | face | node, playwright | this branch: `gauges/face/mesh_clay.cjs` |
| Eye region in a sculptor's order: armature, masses, one moulded skin, the crease carved; both eyes, every stage cached, gauge and clay in one run (EXPERIMENTAL, clay) | solver | face | numpy, scipy, trimesh, node | this branch: `solvers/face/eye_mould.py` |
| Moulding gauge: 24 section cuts per eye; creases, cliffs tighter than the skin's thickness, walls, a carved ring, brow ahead of cornea, crease height, inner corner forward | gauge | face | numpy, trimesh, matplotlib | this branch: `gauges/face/mould_gauge.py` |
| Lid contour gauge: the eye opening's outline against clinical lid-contour norms (radial MPLD per 15 degrees over MRD1, upper peak and lower low point across from the pupil, canthal tilt) | gauge | face | numpy, matplotlib | this branch: `gauges/face/lid_contour_gauge.py` |
| Face flows: front outline against an egg, the ogee in three-quarter view, the brow-to-tip lines, the profile's angles and E line, plane breaks over the whole face, the front-to-side edge from cheekbone to chin; each with a pass or fail | gauge | face | numpy, scipy, trimesh, matplotlib | this branch: `gauges/face/face_flows.py` |
| Face outline filled to an egg (cheekbone to chin), one sideways warp | solver | face | numpy, trimesh | this branch: `solvers/face/face_outline.py` |
| Face planes: lower cheek and chin sides refitted as one form (moving least squares over each point's tangent plane) so the front-to-side edge is one C; stages cached | solver | face | numpy, scipy, trimesh | this branch: `solvers/face/face_planes.py` |
| Nose patch: the nose base re-meshed with loops round each nostril, stitched to the face's own points (EXPERIMENTAL; shape unchanged in this stage) | solver | face | numpy, scipy, trimesh, triangle | this branch: `solvers/face/nose_patch.py` |
| Face carve: the whole face reshaped in a carver's order (saddle, front-to-side edge, cheek plane beside the nose, mouth barrel, wing and nostrils last), one cut a cached stage, each sized from a face_flows gap (EXPERIMENTAL; cut 1 built) | solver | face | numpy | this branch: `solvers/face/face_carve.py` |
| Perioral lines gauge: corner, nose-wing crease, modiolus (Hur's box), nasolabial fold and labiomandibular line placed from anatomy, crease and step along each, break angle | gauge | face | numpy, scipy, trimesh, matplotlib | this branch: `gauges/face/perioral_lines.py` |
| Perioral fat: cheek and jowl fat pads set forward of the tied-down lip and chin along the anatomical lines, crease at each septum (EXPERIMENTAL sizes) | solver | face | numpy, scipy | this branch: `solvers/face/perioral_fat.py` |
| Face solve: the whole face in one solve; the passes' moves are soft targets, the lids held over the tarsal plates, bilaplacian smoothness on the displacement removes the lines each pass left at its zone's edge | solver | face | numpy, scipy | this branch: `solvers/face/face_solve.py` |
| Line flow: reflection lines (zebra) and plane breaks in a ring round each eye, by sector, against a reference head | gauge | face | numpy, scipy, PIL | this branch: `gauges/face/line_flow_gauge.py` |
| Lid stand-off (lid edge off the eyeball round the ring, and lid section cuts before against after) | gauge | face | numpy, trimesh, matplotlib | this branch: `gauges/face/lid_standoff.py` |
| Face in eyeball units (landmark distances as multiples of the 24.2 mm globe, against Howells, Yaremchuk and Stephan) | gauge | face | numpy, trimesh | this branch: `gauges/face/eyeball_units.py` |
| Plane breaks (the chisel read from tone: corner place, edge width, climb onto the cheek) | gauge | face | numpy, scipy, PIL, scikit-image | main: `gauges/face/plane_breaks.py` |
| Under-eye cuts: vertical sections from the lower lid down the cheek, the lid-cheek S (lid roll, rim seam, cheek mound) passed or failed per cut, and depth against a reference head | gauge | face | numpy, scipy, matplotlib | main: `gauges/face/under_eye_cuts.py` |
| Eye depth (cornea against the brow, the under-eye rim and the outer rim, with the published soft-tissue numbers; globe size) | gauge | face | numpy, scipy | PR #112: `gauges/face/eye_depth_gauge.py` |
| Clay and key matcap views of creator heads | gauge | face | node, Playwright | main: `gauges/face/render_clay.cjs` |
| Eye shape (the opening and the lids' fit on the ball, in mm against norms; close eye views) | gauge | face | node, Playwright | main: `gauges/face/eye_measure.cjs`, `eye_views.cjs` |
| Eye ray tracer: the solved eye's skin and lashes in a BVH, the cornea (conicoid fit to the build), chamber and iris as analytic optics, the iris lit by light traced forward through lids, lashes and cornea (catchlights, the limbus's shadow, lid and lash shadows, bounce light into the eye, nasal focusing of light from the temple, the pupil by Watson and Yellott); cached stages, `--quick`; its Cycles twin and the benchmark against it | renderer, gauge | face | Rust (rayon); Blender (bpy) for the benchmark | this branch: `solvers/face/eye_rt/` (`scene.py`, `src/`, `bench.py`, `pupil.py`), `blender/face/eye_rt_cycles.py`; docs `docs/face/eye-ray-tracer.md` |
| Hair surface check | gauge | hair | Blender | main: `gauges/hair/hair_check.py`; PR #27 has a newer copy in `tools/render-review/hair_check.py` |
| Hair pipeline (one runner: a style is a parameter file; graph of stages, gauges and the field gate; the shared wave model and gauge) | runner, gauge | hair | numpy, scipy, PyYAML | this PR: `tools/hair/pipeline/` (`run.py`, `styles/*.yaml`, `wave.py`) |
| Reference measuring (refmeasure) | gauge | measuring | numpy, PIL, browser page | PR #89: `tools/refmeasure/` |
| Join continuity (G0/G1/G2) | gauge | anatomy, any join | numpy | PR #86: `blender/shared/continuity.py`, `tools/joins/` |
| Draft topology | gauge | patterns | numpy, PIL | PR #87: `blender/shared/drafttopo.py`, `tools/render-queue/rq_drafttopo.py` |
| Flow check (strain field) | gauge | cloth | Blender | PR #66 and #85: `tools/render-queue/rq_flow.py` |
| Stress and bend on the flat | gauge | cloth | Blender | PR #91: `blender/base/stress.py` |
| Show-through spots | gauge | layering | Blender | PR #91: `blender/base/spots.py` |
| Skirt checks | gauge | cloth | Blender | PR #91: `blender/skirt/check.py` |
| Swatch benches | gauge | cloth | Blender | PR #91: `blender/chemise/swatch.py`, `blender/redingote/bench.py`; main `blender/petticoat/swatch.py` |
| Fabric bench | gauge | cloth (game) | node | PR #83: `tools/fabric-bench/` |
| Cape checks | gauge | cloth (game) | node | PR #83: `tools/cape-lab/check.mjs` |
| Creator hair tracer | gauge | hair | numpy | PR #88: `tools/hair/creator_truth.py` |
| Hair stress and bun hold | gauge | hair | Blender, node | PR #85: `tools/render-queue/rq_hair.py`, `rq_bun.py` |
| Hair bench | gauge | hair | Blender | PR #47: `blender/shared/hair_bench.py` |
| Face lines | gauge | face | numpy, PIL | PR #75: `tools/face-check/face_lines.py` |
| Face check without Blender | gauge | face | numpy, PIL | PR #26: `blender/facecheck/facecheck.py` |
| Face topology | gauge | face | Blender | PR #69: `tools/render-queue/rq_topo.py` |
| Creator export check | gauge | face | numpy | PR #31: `tools/face-creator/check-face.py` |
| Skin noise check | gauge | skin | Blender, node | PR #48: `tools/face-creator/skin-noise-check.py` |
| Render request review, smoke test | gate | render pipeline | Python | main (stays, run by the reviewer): `tools/render-review/review.py`, `smoke.py` |
| Before and after compare | gauge | render pipeline | PIL | PR #53 and #83: `tools/render-queue/rq_compare.py` |
| Post-render flags | gauge | render pipeline | PIL, numpy | PR #57: `tools/render-queue/rq_flags.py` |
| Rejection log | log | render pipeline | Python | main (stays, the queue's copy runs from `/mnt/project-files/render-queue/`): `tools/render-queue/rq_reject.py` |

The render queue and the reviewer stay in `tools/render-queue/` and `tools/render-review/`: they are the pipeline
that runs the gauges, the queue's live copy runs from `/mnt/project-files/render-queue/`, and most open PRs edit them.

## Adding a solver or a gauge

- Put it in `tools/solvers/<domain>/` or `tools/gauges/<domain>/`, and add its entry to the README there and a row
  here (catalogue, and the decision guide if it changes what a kind of project should run).
- Write its docstring in the same shape as the entries: purpose, inputs and outputs, how to run, what trouble looks
  like, when to use it, and the sources its numbers come from (EXPERIMENTAL where none was found).
- Numpy-only where it can be, so it runs outside Blender and in a test.
- When a PR listed above lands, move its tool here with `git mv` in its own commit (so `git log --follow` keeps its
  history), leave a shim at the old path if anything imports it, and update its row.
