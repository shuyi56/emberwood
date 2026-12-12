# Curtain bangs: the lifted hair rebuilt from one volume field (v01, v02)

John, 2026-12-09: "Start a new rebuild for the hair redo foundations of how we draw the curves for the lifted hair,
read extensively sources on how you get a full groom in hair nodes." Branch `claude/project-thread-clgtrp`, from h83
(9eef819). Files for the runs: `/mnt/project-files/hair-rebuild/curtain-bangs/foundations-v/`.

## What the groomers and the papers do

| Source | What it says | What we take |
| --- | --- | --- |
| Blender Studio, "Procedural hair nodes" (studio.blender.org/blog/procedural-hair-nodes) | Edit the guides by hand; children, noise and clumps are node operations stacked on them, the guides kept intact. Several clump layers, each with its own guide map. | The guides carry all the styling; nodes only grow and break it up (as `docs/hair/blender-hair-tools.md`). |
| Blender manual, Interpolate Hair Curves | `Follow Surface Normal` aligns the interpolated curves to the surface normal at their own root. | Our core Interpolate Curves node gets Guide Up and Point Up as (0, 0, 1), so children are pure translations. Measured: the angle between a child's scalp normal and its nearest guide's is 2 deg median, 5.4 deg at the 90th percentile, so with this guide density it is not what breaks the hair. Kept as is. |
| Houdini, Hair Generate (`Blend in Skin Space`, `Influence Radius`, `Max Guide Angle`) | At 1, generated curves are rotated relative to the skin normal at their root. | Same conclusion as above. |
| SideFX, "Crash course in character grooming" | Guides in three levels: tentpole guides for the flow, the outline of each element, then guides planted at even density inside it. Three clump layers: big with crossover, middle with strays, small. | The guide set must cover the whole scalp evenly, and every guide must be drawn by the same rule. |
| SideFX, groom workflow and Guide Process | `Lift Guides` lifts curves off the skin or flattens them: lift is one operation on all guides, not drawn per guide. | The lift becomes one field. |
| Epic, MetaHuman Groom Builder | Primary, secondary and tertiary clumps; flyaways, frizz and `Lift Spread` as separate guide processes. | Flyaways stay a process on the finished groom (h83's), lifted from the outer surface of the mass. |
| Yuksel, Schaefer and Keyser 2009, "Hair Meshes" (SIGGRAPH Asia) | The hair is a volume of layers extruded from the scalp; every strand is traced through the layers by its root's coordinates, so strands never cross between layers. Flyaways are a separate strand group from the same volume. | The volume and its layer order come first; a guide is a path through it. |
| Lee and Ko 2001, "Natural hairstyle modeling and animation" | Head-hull layers: hair from higher roots lies on the outer hulls, so the strands stack without crossing. | The stack order rule below. |
| Choe and Ko 2005, statistical wisp model (US 7418371) | Volume from a density field: a joint that would overfill the field is bent out along its gradient; lower threshold, bigger volume. | The same idea, solved directly for the combed-from-a-part case. |
| Cosmetology base control (state board study guides) | On-base 135 deg (most volume), half-base 90 deg (medium), off-base 45 deg below perpendicular (least). | The cap on how steeply a root may be lifted. |

## The diagnosis of h83 (section cuts and gauges, `diag_lift.py`, `stack_order.py`)

1. **The stack order is broken.** Wherever two long guides pass within 5 mm on the head, the one rooted nearer the
   part should lie over the other. In h83, 18% of those pairs are the wrong way round (16% long against long, 43%
   with a bang), 22% between z 150 and 230 mm. Interpolated children between two such guides are blends of a high
   and a low line. That is the blown-up, layered look and why the seam patches (h72 to h77) kept moving the flaw.
2. **No common lift.** Each guide family drew its own root arc: exit angles 0 to 62 deg (median 43), the peak
   height anywhere from 16 to 59 mm along the guide, and the height wanders up and down over the first 90 mm
   (`diag_h83.png`, third panel). Turn rates reach 58 deg per mm at the 90th percentile: kinks.
3. **10% of the long guides start 10 mm or more off the skin**, away from their recorded root.
4. The front outline sits 8 to 17 mm inside curtain.jpg's hair outline from the temple to the top (John chose the
   medium lift at h38 and h39, so that gap is partly intended).

## The new foundation: one lift field for every guide (`lift_field.py`)

Each long guide keeps its root, its path over the scalp and everything below the head. Its height over the scalp
while it lies on the head is redrawn by one rule:

- **Stack order:** a hair rooted d0 from the part (geodesic over the skin), at a point d from the part, lies at the
  fraction (d - d0) / d of the mass's thickness: `h_t = T(z) (1 - d0 / d)`. The part's own hair is the outer
  surface; a hair rooted 60 mm out rises gently. DRAFT: the flow lines' spread over the dome is left out.
- **Thickness T(z):** the medium lift John chose at h39 (`layers.shell_mm`), unchanged.
- **Root exit:** the follicle's angle off the skin, 15 deg at the front hairline, 12.5 at the sides, 35 mid-scalp
  (ranger-foundations.md 2). SOURCED.
- **Base control caps the lift:** at most 90 deg off the skin (half-base, medium volume); within 12 mm of the part at
  most 45 deg (off-base: hair at a part is directed away from it). Endpoints SOURCED, the 12 mm ramp EXPERIMENTAL.
- **Brush radius:** the turn from the rise onto the layer is never tighter than a 1.5 in round brush (19 mm).
  SOURCED. The height is steered along the guide with curvature bounded by 1/19 mm, so every guide is one smooth curve.
- The guide hands back to its old line over its last 25 mm on the head, and is trimmed to its old length (the
  layered cut is unchanged). EXPERIMENTAL lengths.

Stages cached: head, collider, `part_dist` (the geodesic distance from the part, built once), `field`. Cold 12 s,
the field alone 9 s. Gauges: `stack_order.py` (pairs the wrong way round), `diag_lift.py` (outline against the photo,
vertex cut, lift profiles).

## Rounds

| Round | Change | Inverted pairs (long/long) | Exit deg p10/50/90 | Turn deg/mm p50/p90 | Seen on the renders |
| --- | --- | --- | --- | --- | --- |
| h83 | (baseline) | 18.0% (16.4%) | 0 / 43 / 62 | 9.4 / 58.4 | layered, puffed top |
| v01 | lift field, half-base cap everywhere | 11.4% (9.5%) | 15 / 32 / 56 | 3.9 / 8.8 | a crest along the part and a tuft at the crown (rejection 598) |
| v02 | part roots off-base, 45 deg | 11.4% (9.5%) | 15 / 32 / 55 | 3.9 / 8.8 | a round dome with a V groove at the part; a step at the crown in the side view (rejection 599) |

Stopped after two rounds (stopping rule): the crown step is not a tuning fault. The field covers the top of the head;
behind the crown and below the ear the guides are still h83's hang, a vertical column from the crown, so the redrawn
top sits on it with a step. The 39% of inverted pairs that involve a bang are the bang guides, which v01 and v02 leave
as they were.

## Next

1. The outer surface over the occiput from side_024b.jpg (refmeasure), and the back guides redrawn through the same
   field, so the side view is one curve from brow over crown to nape.
2. The bangs as the top layer of the front in the same field (the seam beside the bang).
3. Flyaways lifted off the field's outer surface (`h_t` at d0 = 0) instead of each hair's own path.

# Curves that agree: one flow field (v03, v04)

John, 2026-12-09: "Read up more on modelling hair curves and how you get a set of curves that all agree so you can
have no ridges like presently."

## What the literature does

| Source | Rule | Taken |
| --- | --- | --- |
| Yu 2001, "Modeling realistic virtual hairstyles" (Pacific Graphics) | The flow is one static 3D vector field (summed primitives); each strand is traced from its root along the field in small steps (about 1 mm segments), pushed out of the scalp by a depth map. One direction per point, so curves "usually do not cross each other and they form nonintersecting layers", and nearby strands "form a cluster and deform in the same way". | Strands as streamlines of one field; 1 mm steps; push out of the head and body. |
| Fu, Wei, Tai and Quan 2007, "Sketching hairstyles" (SBIM) | The field lives on a grid round the head and is solved by least squares: a smoothness (Laplacian) term plus soft constraints from the drawn stream curves (w = 100); a dividing curve at the part makes the two sides' flows separate; near the scalp, a direction pointing inward is turned into the tangent plane. Strands are traced in steps of half a cell. | The grid field, the stream-curve constraints, the scalp fix, one field per side of the part. |
| Luo, Li and Rusinkiewicz 2013, "Structure-aware hair capture" (SIGGRAPH) | Strands are grown along a 3D orientation field and smoothed with a bending term; neighbouring pieces are joined only where their directions are compatible (dot product over 0.9, about 25 deg). | The agreement test: neighbours within 4 mm, angle between them. |
| Yuksel 2009 (Hair Meshes), SideFX groom workflow, Blender group IDs | Styled pieces are their own strand groups. | v04's groups. |

## Measured (`agree.py`)

| | Neighbours over 20 deg apart, on the head | below the head | Ridge RMS / p95 (mm) | Front tips moved over 60 mm |
| --- | --- | --- | --- | --- |
| h83 | 19.2% | 12.3% | 5.7 / 12.5 | |
| v02 | 15.5% | 12.3% | 6.3 / 14.2 | (baseline) |
| v03, one field per side | 6.5% | 0.8% | 4.9 / 10.5 | 268 of 1460 |
| v04, per side and group | 6.6% | 0.7% | 4.8 / 10.6 | 231 |

v02's ridge map (`agree_v02_v03.png`) shows the back of the head striped, guide families 10 and 35 mm deep side by
side, and gaps at the temples. In v03 the back is one sheet.

## What it costs

A smooth field averages away any shape finer than its smoothing length (9 mm) where neighbours differ. The face-frame
flicks, the inward ends of the front tiers and the tiered lengths are deliberate differences, so v03 straightened
them (rejection 600). Splitting the field into front and back groups (v04) barely changed that. The stack order did
not improve either (13% of pairs inverted against v02's 11%): separate fields overlap, and the push out of the body
moves points across.

## Stopped (two rounds)

The cause is in the model, not the tuning. One field is right for the mass, and wrong for styled pieces. The groomers'
answer is layers: the flow field for the mass (no ridges), and each styled piece (face frame, front tiers) as its own
layer of guides lying on top of the mass, kept as approved, with the stack order between the layers.

# v05: the mass from the field, the styled pieces as their own layer (John's choice)

`compose.py`: a guide is a styled piece where its approved (v02) shape runs against the field's direction by more than
26 deg (Luo 2013's compatibility test, |t . o| < 0.9) for 18 mm or more, past its first 35 mm (the root lift). 641
of 1460 long guides, leaving the flow 12 to 34 cm down (p10 to p90). Every guide follows the field on the head; a
styled piece hands over to its approved shape over 20 mm where it leaves the flow, so its approved end is where it was
(tips within 1 mm). In Blender each guide and root carries `layer`, wired to Interpolate Curves' group IDs, so no
child is a blend of a styled piece and the mass. (Lifting whole styled pieces over the mass on the head was tried
first: 32 mm median lift, dropped.)

| | Over 20 deg apart, on the head | below | Ridge RMS / p95 (mm) |
| --- | --- | --- | --- |
| v02 | 15.5% | 12.3% | 6.3 / 14.2 |
| v03 | 6.5% | 0.8% | 4.9 / 10.5 |
| v05 (same layer only) | 13.1% | 8.4% | 5.0 / 11.0 |

The on-head share counts the cheek (z over 98 mm), where the face-frame flicks leave the mass on purpose. Renders
(`cmp_v02_v03_v05.png`): the back stays one sheet as in v03, the front pieces turn in again at the chest, but the hair
in front of the shoulders reads thinner than v02's, and the top of the head still bulges forward in the side view
(present in v02 and v03 too).

## v07 attempt (John: "Problem in the middle"), reverted

- Read as the trench along the part. Two rounds, both reverted:
  1. Part cap 45° -> 90°: no change (the cap was not binding; the follicle exit of 35° and the 19 mm brush turn set the rise).
  2. Part roots start at the brush-derived lift angle, arccos(1 - T/R) = 68°: the coronal dip went 10 -> 13 mm (the
     whole mass rose, the part line itself cannot).
- Upstream check: the "2-6 mm" target was wrong. Measured column by column on curtain.jpg's head top (0.575 mm/px),
  the notch at the part is 7-11 mm deep and about 9 mm wide, highs at -17 and +19 mm. v06's cuts near the vertex
  (y -15..15) give 9.8-10.4 mm, highs at ±21-25: inside the photo's range. Tool: `part_cuts.py`.
- Cache fix: `smooth_sketch.py`'s stage key now includes lift_field's and layers' source, so a constant change re-runs it.

## v08g: root curves from base control (John: "Root curves looks wrong")

- Cause (`root_curves.py`, sheet `root-curves-v08f-vs-v08g.png`): v08f's roots came from `LF.steer`, a steering trace
  that left at the follicle exit (15-35°) and eased up to the lift, an S-ramp that took 30-50 mm to reach 80 % of it.
- Reference: base control (Milady; Pivot Point): on-base 135° (maximum volume, top and crown), half-off-base 90°,
  off-base 45°; the hair then rounds over the brush. With a 1.5 in round brush (R 19.05 mm) on-base rises
  R (1 - cos 135°) = 32.5 mm, the photo's 28-34 mm.
- Change: each root is a straight rise at its base angle plus one circular arc of radius `BRUSH_R_MM`, then the lift.
  Where the arc alone would overshoot the root's lift the angle drops to arccos(1 - H / R). `base_angle()` picks the
  region: part zone 90°, more than 25 mm above the trichion 135°, down to 40 mm below it 90°, below that 45°.
  Region bounds EXPERIMENTAL.
- Result: top roots follow the 135° curve (10.6 mm high 10 mm along the hair, which is the arc's own 8.5 mm plus the scalp's curve),
  80 % of lift after 24-30 mm on the top and crown (was 30-50). The sides still plateau at 20-25 mm: their lift target
  T(z) - BUDGET * d0 sits below the photo's 28-34 mm there. Next fix, not this one.
- `resample_guides.py SRC REF OUT` resamples a sketch to the reference guides' point counts (Blender memory).

## v08h: sharp lock ends; diagnosis of the puff at the part (John: "Why is the hair puffy", "fix the sharp locks")

- Sharp locks (fixed, `build.py` v08h): with HAIR_PLAIN the cut was skipped, so every 24 mm lock met in one 0.8 mm
  point at one length. Now under HAIR_LOCKS the h32 stagger (0.35 of the free 90 mm, r^2) is on and the lock's tip
  spread is 4.75 mm (curtain.jpg piece width at the ends, h76). Sheet `lock-ends-v08g-vs-v08h.png`.
- Puff (diagnosed, not changed): the overall outline is inside the photo's (front half-width gaps -1.4 to -17 mm,
  top 31.6 vs 37.9 mm over the skull), so the hair is not too big. The puff is two lobes either side of the part:
  v08g's part-zone roots rise at 90° (25 mm high 2 mm sideways), so the coronal dip at y -15 went 19.9 -> 29.1 mm
  against the photo's 7-11 mm. The photo needs 9-13 mm at 3 mm from the part: atan(11 / 3) = 72-77°, not 90°.
  Sheets `puff-part-cuts-v08g.png`, `puff-lift-v08g.png`.
- 72° at the part (John chose it, `PART_DEG`): the part roots now pass through the photo's 9-13 mm at 3 mm band, but
  the front silhouette's notch is unchanged (projected over all y: 14.9 -> 14.4 mm deep at x 0; photo 7-11). The
  coronal cuts were the wrong comparison: the photo's notch is a silhouette, the projection of every row. Stopped here
  (two rounds, no gain on the key number).
- Upstream cause: every guide is lifted to one target height T(z), so the hair is a single shell with air under it
  (vertex cut, `puff-lift-v08g.png`). Grooms are built in layers from the nape up so the scalp is covered, with each
  curve at a different distance from the scalp: "there's lots of hair behind the strands you see" (Mike Cauchi,
  Beginner's guide to grooming; 80.lv). Next: rebuild the volume as stacked layers.

## v09: stacked layers (John chose "Rebuild as stacked layers")

- Each hair's height is T * s / (d0 + s), capped by its root's brush arc: hair from the part lies on top at the
  photo's outline, hair rooted further out starts on the scalp and rises over the roots below it. The vertex cut now
  has layers all the way down, ordered (0 inversions in 28 pairs), not one shell with air under it
  (`layers-cuts-v09b.png`, clay render `render-v09b-clay.png`).
- New flaw: behind the part's end the back is 11-17 mm thick (v08g 25-29, photo 28-34) with a crown dip to 8 mm at
  z 230. d0 is the distance from the part, but behind the vertex the flow starts at the crown, so no hair there is at
  the top of the stack. Next: measure the stack from each point's own flow source (the outermost hair passing it),
  a second pass over the built paths.
- v09c tried (`stack_fill.py`, a second pass that scales each point's height by T / local top of the stack): back
  midline at z 200 went 15.0 -> 20.5 -> 20.8 mm over two passes (photo 28-34), then stopped (stop rule). The local
  top already holds a hair at the outline every ~15 mm; what is short is the coverage between them. A continuous
  ramp T * s / (d0 + s) spreads the guides over every height, so only the few rooted nearest upstream reach the
  outline. Next: quantised sections (nape, occipital, crown/top, as in the plan), every hair in a section at its
  section's height, so the top section covers the outline completely.

## v10: each lock filled through its depth (John chose "Fill depth per lock")

- Grounding: hair meshes (Yuksel, Schaefer & Keyser 2009): a bundle grows from the scalp (layer 0) to its tip layer and
  its strands fill its whole cross-section; the outer surface is set and the inner layers lie between it and the scalp.
- Guides back on the outline (`smooth_sketch.STACK_RAMP = False`, T - BUDGET * d0, part roots 72°). `build.py`
  `HAIR_DEPTH=1` (`depth_fill`): each interpolated hair gets a depth w, uniform in [0, 1], and moves toward the head by
  (1 - w) * min(height over the scalp, 30 mm), horizontal toward the body's axis below the head centre, never within
  2 mm of the body.
- Rendered-hair cuts (`export_hair_points.py` on the cached scene, `depth_cuts.py`; sheet `depth-cuts-v08h-vs-v10.png`):
  top-of-head hair by height over the scalp went from a shell (p10/p50/p90 6.4 / 22.4 / 29.0 mm, piled at 22-29) to
  filled (2.7 / 10.3 / 19.8 mm, spread from the scalp up). The z 200 cut is solid from the scalp out.
- Run: `HAIR_PLAIN=1 HAIR_LOCKS=1 HAIR_DEPTH=1 build.py ...` (no --hair-color: clay, John: no colour renders).

## v10 diagnosis (John: "Read more on proper blowouts and curves and the proper field, the hair looks weird")

- Field compared on the photo and the v10 front (structure tensor, `field_compare.py`, sheet
  `field-photo-vs-v10.png`). Photo: the locks leave the cheek outward, turn back in through the mid-lengths and roll
  under at the ends (40-90° of turn from cheek to tip, measured on curtain.jpg's left half); the hem flares to the
  shoulders. v10: the hanging side guides turn 2° (median, 218 side guides, front view): straight down.
- Cause: the fall is traced by gravity alone, with no set curvature and no volume from the hair itself. A blowout sets
  a bend with the round brush (2 in brush through the mid-lengths, 1.5 in at the crown and fringe, crown over-directed
  45°: ABP bouncy blowout); a water/heat set keeps about 40-77 % of the former's curvature (Biophys J perm-hair study,
  12 mm roller, recovery 0.225-0.6); gravity straightens the loaded upper length and the last ~5 cm keeps its curl
  (elastogravity length about 5 cm, Goldstein et al. 2012 ponytail).
- Proper field (Yu 2001; Choe & Ko 2005): one continuous styling field (styling primitives plus gravity) traced from
  root to tip with a bending term toward each strand's rest (set) shape, E = E_F + λ E_B, and volume from a hair
  density field: where density passes τ the strand turns along the density gradient, so hair occupies a larger volume
  (smaller τ, more volume). Our heights and depth fill are hand offsets standing in for that.

## v11 (stopped by John mid-build): `blowout_hang.py`

- Blowout as rods on `hang_rods`: the v10 combed path held as the set to the leave point, then the brush roll
  (RETAIN 0.6 / 25.4 mm) under at the back and away from the face at the front, gravity and stiffness calibrated on one
  strand (`blowout_calib.py`: gravity 0.01, bend_tip 0.6 keep 43 deg in the last 50 mm). Full solve: 989 passes,
  moved 0.05 mm, last-50 mm turn median 41 deg (v10: 0), but 458 nodes inside, stretch worst 26 %, and the backs
  hang as S-waves (hang_rods' rest bend is in world axes). Not rendered.

## Root arch diagnosis (John: "the roots are curving forward and horizontal, that's what gives the arch")

- Photo (side_024b.jpg, structure tensor, sheet `root-arch-photo-vs-ours.png`): ahead of the apex (x 300-360 px,
  y 25-55) the strands run forward and down at 14-43° below horizontal, then turn down (67-93°) at the forehead;
  behind it (x 240-270) they run back and down (100-150°). The flow splits at the apex, about x 285 px.
- Ours (v10, 280 front-top roots): the plan heading is 49° forward over the first 10 mm, then 16°, -8°, -13° (back);
  the hair gets only 9.6 mm ahead of its root and in the side view rises leaning back.
- Cause: the heading table (`BACK_DEG` 25° "back" at the front of the top) came from the same photo's strand angle,
  which is a line with no sign: 25° off horizontal was read as back-and-up, and it is forward-and-down. The on-base
  135° root adds to it, starting each root backwards.
- Grounding for the fix: curtain bangs are dried forward, "toward your nose, not straight down", rolled under for
  lift, then directed "away from your face, while still pulling forward slightly to maintain volume at the roots"
  (TYME); "pulling forward before rolling back away from your face" (ipsy). The arch is forward and up, then out.

## v12: forward arch from the apex (John chose it)

- `smooth_sketch.py`: a root ahead of the apex (APEX_Y_MM -20) is combed FWD_DEG 40 ahead of sideways and turns to the
  old heading over ARCH_MM 50; its base angle is 90 (fringe half off base, ABP), not the over-directed 135.
- `arch_sheet.py` (sheet `root-arch-v10-vs-v12.png`), 280 front-top roots: plan heading over 0-10 / 10-30 / 30-60 /
  60-90 mm went 49 / 16 / -8 / -13 deg to 61 / 44 / 13 / -16; forward reach 9.7 -> 24.6 mm (photo about 50); no guide
  across the face; bare top-of-head scalp vertices 2550 -> 2085 of 12783 (`crown_diag.py`).
- Render: `render-v12-clay.png` (HAIR_PLAIN, HAIR_LOCKS, HAIR_DEPTH, clay).

## S-curve and diagonal fall: reading (John: "Read more on it first to confirm")

- End bend: a hanging rod with set curvature kn is straight under its own weight and curls only within
  s = 1 / (kn * w_bar * C_bar) of its free end, w_bar = w / (B kn^3), C_bar = 2/3 (Miller, Lazarus, Audoly & Reis,
  "Shapes of a Suspended Curly Hair", PRL 2014). For a hair (r 40 um, E 4 GPa: B 8e-9 N m^2, w 6.4e-5 N/m) set at
  0.6 / 25.4 mm: w_bar 0.61, curled length 104 mm. w_bar > 0.239, so a lone hair's curl goes helical; a lock holds it
  planar.
- Diagonal: it is cut in, not a direction the hair leaves the head in. Over-directing back when cutting leaves the
  front shorter and the back longer (face framing), and 90 deg+ elevation leaves the top layers shorter, lifted off
  the hair below (Red Seal layering guide). The ends then line up on a diagonal from cheek to hem.
- Layers: "the bottom layers flip out and the top layers curl in" with a round brush (hairfinder, flipped layers).

## v13: the end roll (John: "Build it now")

- Photo layer ends (ref-curtain.measure.json, chin z 0): bang tip +54, flick +33, shoulder flick -64, tiers -119 and
  -188, hem -263 mm. Our guides' tips already step the same way (front top +37, back top -52, nape -104 to -243), so
  the cut stays; what was missing is the bend at each layer's end.
- `end_roll.py IN OUT --cache DIR`: the last 104.6 mm of each strand (Miller et al. 2014, numbers in the file) bent in
  its own plane, curvature 0 to 0.6 / 25.4 mm at the tip; tips above z -90 roll out, below roll in (the photo's own
  directions: its upper layers flick out, the long ones curl in to the chest; hairfinder's rule is the other way
  round and the photo wins). Flicks get no forward part. End turn p25/50/75: 28.6 / 54.5 / 67.3 deg (v12: 0; photo
  40-90). Sheet `end-roll-v13-guides.png`, clay render `render-v13-clay.png`.
- Open: 1075 guide points inside the body field (477 before the roll); the first flick sits at z about +70, the
  photo's at +33 to +54; the fall between root arch and end roll is still plumb.

## Field diagnosis below the temple (John, second time: "mostly a straight fall", "a full field problem")

- `field_angles.py` (sheet `field-angles-photo-vs-ours.png`): strand angle from vertical, + down-and-out, - down-and-in,
  every hair pixel / guide segment below the temple and outside the face, by height above the chin.
  photo  150..100: +17  100..50: +31  50..0: +20  0..-50: -4  -50..-100: -8  -100..-150: -25  -150..-200: -39  -200..-260: -43
  v12    0 0 0 0 +11 -3 0 0      v13 (end roll)  +10 +23 +5 0 +2 -7 -17 -11
- The photo's field is one S through every height: out from the temple to the chin, through vertical at the chin,
  then in, steepening to -40 deg toward the hem. Ours is plumb at every height: `smooth_sketch.draw` falls by gravity
  alone below the leave point, so the field there is vertical by construction. v13's end roll only bent the last
  104 mm of each strand, which colours the tips but leaves the field vertical between them.
- Width follows from it: the photo's hair spreads to |x| 150-200 mm over the shoulders and closes in toward the hem;
  ours stays in two columns at |x| 60-140.

## v14: the fall follows the photo's S field (John: "redo the entire field with proper S curves")

- `smooth_sketch.fall_dir`: below the head each strand steps along the measured field (FALL_Z_MM / FALL_DEG from
  `field_angles.py`, out from the body's axis above the chin, in below), not gravity alone; body contact as before.
  No end roll. Guides `guides-v14.png`, field `field-angles-v14.png`.
- By height above the chin, photo / v14 (deg): +17/+16, +31/+22, +20/+14, -4/-4, -8/-8, -25/-9, -39/-33, -43/-29.
  Short where the hair lies on the shoulder (-100..-150: contact turns it along the body) and at the hem. The photo's
  hair also spreads to |x| 180-200 over the shoulders and crosses the chest's centre; ours reaches |x| 150.

## v15–v16: smooth arch into the descent (contours only, no render)

John: "No bends, a smooth curve from the arch to the diagonal descent."
- v15: the strand leaves the scalp at the tangent where the fall field first points away from it, and the offset holds
  the leave-point normal (no 20 mm normal-to-horizontal blend). Kinked guides (bend radius < 19 mm brush) 34 -> 27 of 506.
- v16: the free fall's lean may only fall from the top down (`FALL_MONO`): the photo's top band (+17) is hair still
  lying on the temple, so above the steepest band (+31) the lean holds there. Re-flare (lean turning back out above the
  chin, `reflare.py`): v14 467/626 side guides, median 17 deg; v15 436, 10.6 deg; v16 10, 0 deg. Kinks 0/506.
  Band angles v16: +23, +20, +9, -4, -10, -20, -32, -27 (photo +17, +31, +20, -4, -8, -25, -39, -43). EXPERIMENTAL.
- Fan check (`fan.py`, top view, root azimuth about the apex vs strand azimuth): overall ratio 0.93–0.95, but the bang
  roots from 0 to 60 deg all end between 35 and 60 deg, and the sides step in plateaus. The fall field depends on height
  only, so strands at one height get one lean whatever their root: the hair goes parallel and reads as falling straight.
  John stopped the tuning here ("read how you get roots that fan out properly, stop experimenting").

## v17: the fall as a solved fan (Fu et al. 2007), first build, NOT accepted

John chose "Rebuild as a solved fan". `fan_field.py`: an 8 mm grid in a 40 mm band around the v16 hair (87,246
variables), E = |Lap t|^2 + (100/2)|t - c|^2 on the constrained voxels (Fu 2007), splu per component, then strands
traced from the end of their root curves (RK2, 2 mm, no fold-back, scalp projection). Stages cached: sdf 42 s,
constraints 2 s, solve 90 s, trace 26 s.
Numbers vs v16: fan ratio 0.93 -> 0.94 (tip 0.95 -> 0.97); re-flare 10 -> 9; kinks 0 -> 136/506 (all on the shoulders,
z -50 to -300, strands sliding along the shoulder); hem band -26.5 -> +3.6 (photo -42.7).
Diagnosis: the roots leave the scalp within 26 mm (median) at 41 deg from vertical, so the root constraints already fan.
The outline constraint was the photo's height-only lean put on 205,758 points of the outer shell, and this hair is a thin
shell, so it set nearly every voxel by height again: the same rule that made the hair fall straight. Fu's strokes are a
few sparse curves. The shoulder kinks come from the trace projecting onto the body instead of falling over the shoulder.
Next: outline constraints from the photo's 2D orientation map (angle by x and height, so the lean changes across the
width) on a few traced stream curves only, and v16's shoulder fall front/back.

## v18: the bald band behind the apex (contours only)

John: "What is that bald section at the middle" / "some lines go forward, some go back and the field has no way of
figuring out what to do in the middle". Measured on v16: 66 of 453 top-scalp points (z > 205 mm) had no strand within
8 mm, at y -28..10, |x| up to 56 mm. Two causes, both upstream of the fall:
1. The band's hair rose to the outline 26-33 mm up (the on-base lift) with nothing under it, and hair rooted there shot
   up at 55-65 deg. John chose "Lay band hair low (stacked)": inside `CROWN_BAND_MM` the height is the v09 stack
   T s / (d0 + s) (hair rooted lower lies lower), blended over 10 mm. Alone: 66 -> 54 bare.
2. h83's roots had a hole there: 115 of 1020 top-scalp points had no root within 9 mm (y -27..13, |x| 21..63), beside
   the midline strip v08b respaced. `respace_box` evens out the long-guide roots in that box (Lloyd, ring held).
Together: 0 bare top-scalp points, 0 roots more than 9 mm away; kinks 0/506; re-flare 18/636 (v16 10/626); fan ratio
0.93/0.95 unchanged. Sheet: crown-cover-v16-v18.png.

## v19: the fan pulled back to the photo's outline (John: "Fan is way too much", with the sides and side view circled)

Measured (outline-photo-v14-v18.png): v18's half-width above the chin was 146-179 mm vs curtain.jpg's 124-143, and its
side depth 253-386 mm vs v14's 229-313. v16's 31 deg lean came from the strand texture's median; the photo's outline
itself widens at 15, 15, 7 deg in the three bands above the chin (MEASURED from its silhouette). `FALL_DEG_OUTLINE`.
v19 half-width (z 170..-50 above the chin, every 20 mm): 103 109 115 120 125 130 134 135 133 130 129 127, photo
105 113 120 125 129 132 139 142 146 141 137 135 (within 2-13 mm; narrowest at the chin). Side depth 229-289.
Costs: 24/506 guides kink again (the front bangs' root arc, 16-19 mm radius, 18-20 mm from the root, as v14/v15), and
112 side guides re-flare by more than 8 deg (median turn -2.5 -> +10 deg at z ~158: they run down the temple before
leaving, the bend v15/v16 removed with a 31 deg lean). Clay render: render-v19-clay.png.

## v20: the crown ridge and the front locks (John: "Locks clump too much still", "mainly the ones in the front",
## "Diagnose this ridge and fix", the crown circled in the side view)

- Ridge: the render's side outline dipped to 240 mm at y -20 (248-258 around it), 10-17 mm deep. In the guides the top
  at y -20, |x| 20-40 fell to 218-223 mm (v16 250-257): v18's band stack laid the apex hair low while the hair either
  side runs away from it (forward ahead, back behind), so nothing tall crossed. The v16 "hollow" was a guides-only
  reading: build.py's depth_fill fills under the outline at render. `CROWN_STACK = False`; v18's root respacing stays.
  v20: side outline 248 250 252 252 256 257 258 257 (y -50..20), no dip; 0 bare top-scalp points in the render.
- Front locks: build.py's 24 mm lock was h52's, measured on layered2.png. curtain.jpg's front hair below the chin has
  creases every 10-16 mm (median 13 over ten rows, |x| 70-160, z 40..-120) and no background between locks below z -80.
  `PLAIN_LOCK_MM = 13` (MEASURED), `FRONT_LOCK = 0.6` (EXPERIMENTAL). Clay: render-v20-clay.png.

## v21: the bang section as a triangle (John: "Still a slight ridge", "it's where you divide the bangs and from the back")

Repeat correction, so cuts first (ridge-cuts-v20.png): the top layer's flow flipped from forward (-0.24) to back (+0.13)
within 5 mm at y -20, and the rendered top thinned to 15-25 mm there against 27-37 either side. Cause: the forward arch
went to every root ahead of y -20 across the whole width, a band with an ear-to-ear dividing line. John chose
"Triangle bang section": `tri_w`, apex y -40 (the midline top is flat to y -40 and drops 32 deg by -45, MEASURED),
base to the eye meshes' outer edge |x| 43 mm (hairline y -67 there), soft edge 8 mm (EXPERIMENTAL); Curl Centric's
sectioning rule. Results: top flow now turns over ~30 mm (-0.13, 0.00, -0.01, 0.00, 0.08, 0.12, 0.15 from y -50 to -20);
guide top thickness at x 25: 30-35 mm along the head (v20 27-36). Rendered side outline y -70..40: 239 239 245 243 248
246 251 251 251 249 253 254 255 256 257 258 258 257 257 258 258 256 255 (a 2 mm wobble left at y -25, where the scalp
itself is 2.7 mm higher than at y -35). Kinks 25 -> 20/506. Clay: render-v21-clay.png.

## v23: the groom built by sections (John: "Properly style and section now"; chose "Build by these sections")

`sections/section_map.py`: BANG (triangle), TOP (above the parietal ridge z 155, ahead of the ear line y 12), CROWN
(above the ridge, behind), SIDE / face frame (ahead of the ear line below the ridge, plus front roots within 20 mm of the
front hairline), BACK (behind, ridge to occipital z 120), NAPE (below). Landmarks MEASURED on the creator head; sources
Sam Villa (long layering), Salon Today (long layered blow-dry), Curl Centric (curtain bangs), Pivot Point / Milady.
Roots: 194 / 78 / 462 / 278 / 260 / 244. Sheet: sections-v23.png.
- smooth_sketch: base control by section (`SEC_BASE_DEG`: 90 / 135 / 90 / 90 / 45 / 45); the face frame combed at
  least `SIDE_BACK_DEG` 45 back ("away from the face"). d['section'] saved with the guides. Kinks 20 -> 17/506.
- build.py: each section its own guide group (Interpolate Curves' group IDs); `push_out` after the clumps moves hair
  inside the body out along its normal to 1.5 mm (the guides' own clearance). Hair inside the body: in front of the
  shoulders (|x| 70-150, z -60..-200) 2858 -> 1020 of ~16,900 sampled points; whole groom 8716 -> 3961 of 738k.
  (v22's front/back grouping alone: 2858 -> 2635, reverted.)
- Not yet: end rolls per section (under at the back, away at the face frame); v13's tip roll was rejected, so they wait
  for John. Clay: render-v23-clay.png.

## v24: front lengths as a face frame and the updo's under layer (John: "Shoulder still not fixed, weird cutting, read the
## updo hair and see how that hair gets volume and replicate"; chose "Both: lengths and under layer")

Diagnosis (shoulder-diag-v23.png): rendered hair crossing each 25 mm band in front of the body (|x| 40-140, y < -30)
fell from 4,528 at z -25 to 3,080 at z -50..-75, then 15,533 below: a waist at the shoulder top. h83's front lengths
ran backwards (tips: median z -51 at the hairline, +32 10-20 mm back, +47 20-40 mm back). The updo
(blender/hair/updo/build.py, tools/hair/updo3d/front_guides.py) gets volume from a separate under layer, guides spread
through the volume (the bun's sunflower) and each guide's own lift.
- smooth_sketch: front non-bang lengths are cut to a tip height from Z_FRAME 55 mm (halfway between the eye meshes'
  lower edge and the chin: "between the cheekbone and the jawline", Sam Villa) at the hairline to Z_PERIM -220 by 10 mm
  back. Every guide is also drawn at 0.67 and 0.33 of its height (`UNDER_F`): 4,548 guides, d['depth_layer'], d['src'].
- build.py: group = section + 10 x depth layer; each child takes its nearest outer guide's section and a random layer;
  locks gather within their own group. Rendered with HAIR_DEPTH=0 (the under layer replaces the random depth push).
- resample_guides keeps h83's point spacing on longer guides.
Numbers, v23 -> v24: front bands z 0..-200 (per 25 mm) 5978 4528 3080 6547 15533 -> 12830 10294 9867 17349 43671
(the shoulder band is now 0.96 of the band above, was 0.68); hair inside the body in front of the shoulders 1020 of
16,901 sampled -> 418 of 45,444; side-of-head layer at z 150 spans x 78-98 -> 79-104 mm. Clay: render-v24-clay.png.

### v25 (John: "Fix these clumping problems"; chose "Updo locks plus soft seams") and the cache split

- build.py: the lock is the updo cap's (8 mm, gathered 0.35); guide groups by depth layer only, not by section (the
  hard section groups left a tuft at the bang / face-frame line and a sheet at the side / back line); under-layer roots
  doubled within 1.2 mm (the updo's under layer). Outer-skin gap fraction 0.245 -> 0.196. John: "Clumping still not
  fixed" (rejection 620).
- smooth_sketch is three cached stages: `walk` (per guide, keyed on the root, length, section and side and on the
  file's source without lift() and main(); only missing guides walk), `lift` (heights, base control, brush arc, under
  layers) and the cheap cut. Cold run 9 min 59 s; same output as v24 (max difference 0.0 mm).

### v26 (John, second time on clumping: diagnosis first; then "Back flow looks wrong", "You need a forward curve from the sides", "the side field needs more curvature so you don't end up bending the hair all at once")

Diagnosis, section cuts on the v25 render (foundations-v/diag-v25-*.png, scripts and numbers in foundations-v/diag-v25/):
- Front of the chest (z -110): guides rooted over a 73 x 44 mm patch of scalp cross in one 22 x 10 mm knot; the rendered
  hair's median distance to a guide is 0.30 of an even fill's. Not the lock settings: the fall field had nothing that
  laid the front hair across the chest.
- Far cheek (z 40): the three depth layers (v24's copies at 1.0 / 0.67 / 0.33 lift) are three sheets 6 and 11 mm apart.
  The updo's under layer is its own guides, 4 to 5 times its cap's count at a cut.
- Back, midline: the outline leaned out 13-20 deg from the crown to ear level, 78 mm off the nape and 118 mm off the
  neck. `fall_dir` applied curtain.jpg's front-view lean out from the body's axis in every direction.
  (Correction to the report in the thread: a 14x squeeze from scalp to bundle is not itself wrong, loose hair fills a
  few percent of its cross-section against under 1% on the scalp; the fault is the knot's shape, a bundle, not a sheet.)

Changes (smooth_sketch):
- `LEAN_ACROSS_ONLY`: the photo's lean acts across (x) only, full at the sides, none at the midline; front to back the
  fall is plumb from the occipital. Back outline now y 124 from z 130 to -50 (was 131 -> 153 -> 133).
- `FWD_CURVE`: roots within 2 in (51 mm) behind the side hairline fall in one sine ease, from where they leave the head
  to the body's top line, forward and in: Sam Villa, blow dry in 6 steps ("for the side area below the parietal ridge,
  place the brush ... 2 to 3 inches back from the hairline. Push the brush forward"; "push the back parietal-ridge hair
  forward") and long layering (sections over-directed "all the way forward so that it wraps around the head shape").
  The root nearest the face lands by the neck (x 60), the furthest back keeps the free fall's x and comes down onto the
  shoulder's top (forward travel tapers by rank squared), then plumb. Landing range and taper EXPERIMENTAL.
- Under layers: each under guide takes its own depth, +/- 0.25 about its layer's centre, seeded from its root. At the
  cheek the layer-2 guides now lie 5 to 17 mm (p10-p90) under the outer ones, not all at 11.
- The walk and the lift run on every core (fork pool): cold run 10 min 33 s -> about 2 min (walk 85 s, lift 35 s).

Rounds (guides only, no render): 1 smoothstep to a fixed landing, photo lean after: chest knot 33 x 12 mm. 2 plumb
after landing. 3 sine ease, landing x by root order: bottom half-width fell to 30 mm (the photo's lean in, applied
again after the curve, drew the sheet to the midline). 4 forward travel tapered: 57 guides ran through the shoulder (an
unpushed point was accepted). 5 that fixed (deepest 13 mm, v24 had 12). 6 plumb after the curve: half-width 106 / 103 /
91 at z -130 / -170 / -210 (v24: 150 / 125 / 78). Stopped at six rounds (the five-round rule) and rendered.

### v27 (John: "In complete carry over of the curves"; chose "One spread curve (clothoid)"; "Show guidelines no more renders")

Diagnosis (diag-v26-curve-carry.png, diag/carry2.py, diag/curv.py): the render follows its guides (forward travel at z
-60 within 1-5 mm, 87% of their turn). The guides bent in the wrong places: middle side roots turned 39 deg from the
temple to the neck and 136 deg below z -60 (the shoulder's contact slide), front roots bent twice, back side roots
stopped on the shoulder top. v26's ease ran only to the shoulder's height.

Change: `clothoid_fall` builds a forward-set root's whole fall in one go: the tangent is the local fall field turned
forward by phi(s) = TURN (s / Ls)^2 (curvature linear in arc length, 0 at the leave point: a clothoid, McCrae & Singh
2008; Bertails-Descoubes 2012), then moved out of the body by a displacement spread along the strand (Gaussian 25 mm,
12 passes). Guide sheets only (diag/guide_sheet.py), no renders.

Rounds: 1 turn off the last scalp step: side roots leave while combed sideways, so the hair looped out at ear level.
2 turn off the fall at the leave point: the 15 deg lean out held all the way down, the sides flared over the arms.
3 turn off the local fall field (keeps the photo's width): a clear C over the shoulders, but with 30 deg in on top of
the field's own lean in the tips met at the sternum. 4 forward only, back roots 70 deg: the C reads in front, but the
tips stand off the chest (the turn keeps growing to 90 deg below the shoulder, the chest never stops it). Middle roots'
turn below z -60 is 89 / 58 / 63 / 27 deg per band against 39 / 34 / 23 / 42 in v26. Stopped after round 4 (the curve
needs the chest as its end condition, not more tuning). Turn values EXPERIMENTAL.

### v28 (John chose "End the curve on the chest"; "Fix bend and curve backwards the front bangs")

- Side fall: the clothoid's forward turn grows only until the hair is in front of the shoulder's front face and below
  its top, then returns to the fall field over CHEST_EASE_MM (80, EXPERIMENTAL) by a cubic Hermite that keeps the
  turn and curvature it had (G2 at both joins). Forward tips off the chest: median 23 -> 3 mm, p90 82 -> 20 mm.
- Bang: its fall is the same clothoid turned back and out (BANG_TURN_DEG 60 at the tip, BANG_OUT_DEG 45, both
  EXPERIMENTAL): dried "toward your nose ... then away from your face" (TYME; ipsy), the face frame "flowing away from
  the face" (Sam Villa). Bang tips: heading 0 -> 24 deg back of straight down (median), 30 mm further back (y -86 ->
  -56), 24 mm further out (|x| 97 -> 121). Sheet: foundations-v/guidelines-v28.png.

### v29 (John: "less frontal bend more to the side"; "did not consider how grazing the shoulder bends here")

Diagnosis on v28 (diag/graze.py, foundations-v/diag-v28-shoulder-graze.png): of 108 side guides reaching the chest none
touched the body below the shoulder's top (median gap 20 mm), and they leaned in 44 deg (median) to the sternum: the
photo's front-view lean in below the chin is the outline of hair lying on the body, used as a free direction.
Changes: below the shoulder's top (blended over 40 mm) the side fall is plumb; the chest ease starts early by the
forward travel it will still make; the bang bends 80 deg out from straight back (was 45).
Rounds: 1 lean in 44 -> 7 deg, but the gap 20 -> 36 mm. 2 gap 28 mm, lean 8 deg; outer guides slide over the
shoulder and S back. Stopped: the gap is worse than v28 and no rule drawn here makes hair graze a shoulder.
`tools/solvers/hair/hang_rods.py` (PR #99) is the tool for this (where hair comes to rest on the body under gravity,
with friction, the styled shape as rest shape); its README entry records the same failure for a drawn forward section.
Next: hang the side guides with it, the clothoid as rest shape.

### v30 (John chose "Hang with hang_rods" and "Leave at the hairline"; "apply the curve depending on longitude and latitude ... the blue falls straight because it does not graze the shoulder")

- Bangs: v29's bang walks ran 60 mm down the forehead (leaving at z 149, the hairline is at 184) and copied its
  profile into a side-view S (diag/bangstage.py, foundations-v/diag-v29-bang-forehead.png). Every front root now leaves
  the head at the hairline (`LEAVE_AT_HAIRLINE`; the hairline by longitude from the roots, lowest root per 5 deg band).
- Side bend direction by the root's longitude: forward at the ear, in toward the chest's middle by 90 - lon nearer the
  face. `GRAZE_PLUMB` off: plumb by height had turned hair that never touched the shoulder straight.
- Hang stage (`HANG_SIDES`, `hang_sides`, cached as 'hang'): the forward-set guides, all three depth layers in one
  `tools/solvers/hair/hang_rods.py` solve, the drawn clothoid as rest shape and as the set (held to the leave point,
  fading over 45 mm), photo_waves.ON_TOP_HANG's settings. Round 1 (sides only): 449 x 3 strands, 323 s, at rest
  (moved 0.42 mm), stretch 0.2%; guide points under the skin 708 -> 0; the min gap to the body p50 11 -> 3.4 mm.
  Bangs, not hung, stood out at ear level as wings. Round 2 (bangs hung too, 466 s): the wings are gone but the bangs
  hang plumb over the face and their curves are sharper (sharpest turn per 2 mm p50 6.1 -> 10.9 deg, S reversals p90
  3 -> 5). Stopped: hang_rods' README says it of hair leaving at the forehead ("hangs plumb in front of the face ...
  what takes it off the face is the SET ... lay that much as a curve on the head to beside the cheekbone and hang from
  there", ON_TOP_HANG['sweep']); the bang's set here is only 45 mm off the hairline.

## v31: bang set to the cheekbone (stopped after 2 rounds)

John: "Fix bangs now". Plan from photo_waves ON_TOP_HANG['sweep']: hold each bang out to beside the cheekbone as its
set (Hermite from the hairline leave to Q, arriving plumb), hang only the length past it with hang_rods.

- Round 1: Q at the face's widest point. That is beside the ear, so every bang was pulled back across the cheek into
  one knot at z 90. Total turn p50 183 -> 271 deg, side-view S reversals p50/p90 2/5 -> 4/6. Rejected (self).
- Round 2: Q at the cheekbone corner (contour normal 45 deg from the front), spread as a 24 mm ribbon. Knot gone,
  turn 201 deg, but reversals still 4/6 and now sit at z 0-140 (the set's joins) instead of z 140-180. Tips come back
  inside the sweep (x p50 85 -> 64 mm) and hang plumb over the cheek.
- Diagnosis: modelling, not tuning. The bang is three joined pieces (scalp walk, Hermite to Q, plumb tail), and each
  join adds a bend reversal. Forcing a plumb arrival at Q is also wrong for a curtain bang, which leaves the cheekbone
  still heading out and back into the side layers. Next: one curve for the bang, the clothoid fall the sides use,
  with its turn aimed through Q instead of a separate set and tail.
- Cache gap: bangs and sides hang in one stage, so a bang change re-hangs all 643 guides (430 s). Split it.

## v32: curtain bangs as a brushed set and a cross-over cut

John: "Read how it's actually modeled"; chose "Brushed set, cut to the guide". Sources and numbers are in
smooth_sketch.py above BANG_BRUSH_R_MM: triangle section 50-75 mm (ours 57 mm, MEASURED), forward pull then a
1-1.5 in round brush away from the face (radius 16 mm), cross-over cut at the nose bridge (sellion z 120, MEASURED),
heading to the cheekbone (orbit centre z 117 less half the 35 mm orbit: z 100; face side |x| 63, MEASURED).

- Each bang is one curve past the hairline: pure pursuit toward the cheekbone at curvature <= 1/16 mm, its length
  the run combed to the cut point, then hung by hang_rods with that curve as its rest shape, lying on the sides.
- Round 1: every tip on a line from the eye's corner to the cheekbone (z 104..118): a blunt fringe, no opening.
- Round 2: length from the cross-over cut, heading to the cheekbone. The forehead opens in a V at the part; tips run
  from z ~120 inside to z ~75 at the edge (longer outward). Bang S reversals p50/p90 2/6 (v30 2/5), total turn 168
  deg (v30 183), 0 points inside the body, face gap below z 170 p10/p50 2.1/12.8 mm.
- Stages: hang_sides and hang_bangs are separate and keyed on their own input strands, so a bang change re-hangs only
  the bangs (55 s, sides from disk). Walk and lift are still keyed on the whole file (75 s on any edit).

## v33: forward push behind the bangs (the bare temple)

John circled a bare patch at the temple in the side view: "That hair is curving back straight behind". Measured: bang
roots left 42 deg forward of sideways, the top and side roots beside them left out and 13-45 deg back (BACK_DEG,
SIDE_BACK_DEG): a 59 deg split, 246 scalp points with no hair within 6 mm. Sam Villa's push forward starts 2-3 in
behind the hairline, so roots from y -47 (full) to -22 (none) now leave like the bangs and turn out to sideways,
never back (FWD_PUSH, fwd_push_w).

- Temple bare points 246 -> 22; split between bang and side root headings 59 -> 20 deg.
- 0 points inside the body; outer guides over the arm 18 -> 13. Front band side-view outline steadier (9 mm at the top,
  under 2 mm below the chin, was 20 and 3-4 mm).
- Run 7.5 min (walk and lift re-run on any edit; sides 317 s; bangs 55 s).

## v34: flair and comb on the bangs (stopped after 3 rounds)

John: "Add the flair and comb the front bangs". Flair: last 25 mm turns out and back at the 16 mm brush curvature
(TYME: flicked "outward and back", released before a full curl). Comb: the strand is steered to a standoff instead of
running on along its leaving tangent.

- Round 1 (bangs hung): the solve undid both. Ends plumb (0 deg), strands 19 mm off the forehead.
- Round 2 (bangs not solved, CLAUDE.md: styled hair is not solved; contact push only): ends 66 deg off plumb, out and
  back. Comb held each layer at its hairline standoff, which is 25 mm for the outer layer: no gain.
- Round 3 (comb toward the bang's own thickness, 6.6 mm from 97 guides x 80 hairs at fill 0.05): outer layer 25 -> 19
  mm, but total turn 175 -> 288 deg and S reversals p50 2 -> 4, and the ends gather to one spot at the cheek.
- Diagnosis (modelling): the standoff the bang leaves the hairline with comes from the lift stage, sized for the
  crown's volume, so the comb fights a 25 mm dome and bends the strand back hard below it. The ends gather because
  every bang heads for one cheekbone point (only the depth is spread). Next: give the bang section its own root lift
  in the lift stage (the bang's thickness, not the crown's), and spread the heading point along the cheek by root order.

## v35: subtle bend (set relaxation) and the centre strays cut

John: "Bad curve too much bend it should be subtle read more"; "Also probably cut the center strays".
- The 16 mm brush radius is the curl ON the brush. Diaz and Wong 1983 (J. Soc. Cosmet. Chem. 34): heat-set curls on a
  1.5 cm roller keep 26 % of their set after an hour at 65 % RH (Y = 26 T^-0.349). Worn bend radius 16 / 0.26 = 62 mm;
  the 25 mm flick turns 23 deg (was 90).
- Min bend radius below the hairline 16 -> 62 mm; sharpest turn per 2 mm p50 14.2 -> 11.1 deg; total turn 288 -> 213
  deg; end tilt 66 -> 18 deg. Outer layer stands 27 mm off the forehead again (the weaker bend cannot comb it down:
  the lift-stage dome, still open). S reversals p50/p90 4/6.
- Centre strays: each bang is cut where it first enters the curtain's opening, an arch from the part at the hairline
  (z 184) to the eye's outer corner at nose-bridge height (|x| 43, z 120), widening as the square root of the drop
  (round 1, a straight V, left the thin inner edge over the brow).

## v36: hair under the bangs flowing with them (stopped after 3 rounds)

John (front34L, both bangs circled): "Hair right below the bangs should also flow with the bangs".
- Measured: steered at the cheekbone point, the outer bangs (already past it) turned IN 5.7 mm between z 170 and 110,
  while the hair under them went out 3-12 mm and was 29 deg off the bangs' end heading.
- Change A: bangs turn into the side's fall field (BANG_HEAD_FALL), comb on the forehead only (skin facing within 45
  deg of the front, above z 129). Bangs now sweep out 16.5 mm; total turn 213 -> 164 deg, S reversals 4/7 -> 2/4.
- Change B: the hair within 25 mm of the bang roots takes the bang's sweep down to the bang tips' height (z 100) and
  is SET there with it (round 2 without the set: the hang swung it plumb again, since a lean is not a bend). Its angle
  to the bang ends 29 -> 20 deg.
- Regression: with the fall field's 31 deg lean from the hairline the bangs leave the forehead for the face's edge
  (|x| 67 at z 150): the curtain no longer covers the outer forehead in the front view.
- Diagnosis: A was the wrong way round. John asked for the hair under to follow the bangs; A made the bangs follow
  the side field. Next: keep the bang's cheekbone heading (never inward: no pursuit back toward E once outside it),
  and give the hair under the bangs that same heading.

## v37: the bald middle (bang comb toward the nose first)

John: "looks nearly correct but ... why the bald spot in the middle". The scalp was covered (0 bare points above the
hairline in v33-v36); the bare middle was the forehead between the bangs' inner edges, |x| 44-53 mm from z 170 to
130, because the bang roots were combed 40 deg forward of sideways from the part (the top's FWD_DEG), and v35's
opening cut removed hair inside its arch.
- Bang comb starts toward the nose (TYME), then turns out over ARCH_MM; opening cut off.
- Round 1 at 90 deg (straight forward): inner edge |x| 20/24/32 at z 170/150/130, but the centre hung plumb as a
  blunt fringe.
- Round 2 at 65 deg (EXPERIMENTAL, between): inner edge 32/38/44, a centre-parted V opening and the curtain over the
  outer brow. Kept. Bang total turn 173 deg, S reversals 2/4, 0 points inside the body. Sides from cache (2 min run).

## v38: centre bangs curve into the curtain (3 rounds)

John (centre crop): "more curves and attraction towards the bangs in the center". The loose centre lines were the bangs
at the part's front: they left the hairline standing straight out (the part's 72 deg root, PART_DEG) and ended 40-50
mm proud of the forehead (tip y down to -148; the nose tip is at -115), apart from the rest of the bang.
- Round 1: full side lean at the part (BANG_PART_SPLIT): no change, the lean was already full there.
- Round 2: comb without its 30 mm range: no change; at the worn 62 mm radius the strand cannot turn down in its length.
- Round 3: the root bend keeps the brush's 16 mm radius over the root lift (BANG_LIFT_MM 15), the worn radius below.
  Centre tips y min -148 -> -110, turn below the hairline 45 -> 69 deg, max gap below the hairline p50 37 -> 30 mm.
  Their travel out toward the curtain fell 21 -> 13 mm. Stopped here.
- Cache gap: hang_sides is keyed on brush_bang's source (the face-frame blend calls it), so a bang edit re-hangs the
  sides (5 min). Next: key it on the frame branch only.

## v39-v40: the bangs' forward hook and the temple strands following the bangs

John: "the bend is the problem ... the forward curve is the problem"; "a smoother curve would likely push both more to
the sides"; "figure out what causes the clump and forward move for these strands". Section cuts
(diag/forward_curve.py, diag-v38-forward-curve.png): the hook was on the scalp, 10-30 mm from the root, a 16-18 mm
radius, rising 30 mm (p90 41) off the skin, the same in v35-v38.
- v39: the bang section's lift is its own hair's thickness, 6.6 mm (not curtain.jpg's 28-34 mm), rounded over the
  bang brush's worn 62 mm radius (not the 19 mm brush). Standoff 30 -> 15 mm (p90 41 -> 21); turn in the first 20 mm
  45 -> 35 deg; tightest bend moves from 16 to 27 mm from the root (still 16-20 mm radius: the walk's own arch).
- v40: v33's push started the temple roots (|x| 40-62, y -62..-44) at the bang's 40 deg forward: they ran 16-17 mm
  forward between z 200 and 110 (1 mm before v33) and only 27-41 mm out (51 before), packing against the bang's edge.
  They now leave sideways (FWD_PUSH_START_DEG 0) and never back. Forward run 15.6 -> 4.3 mm, outward 38.5 -> 46.5 mm.
  Temple scalp with no hair within 6 mm (both sides, |x| > 25) rose 211 -> 291: watch.

## v41 (tried, off): bang lift by depth in the triangle

John: "how do the bangs more curves now its so linear now". v39's low lift straightened the bangs seen from the front
(heading range along a bang 146 -> 31 deg, bow 0.17 -> 0.08). Lift growing from 6.6 mm at the hairline row to the
top's thickness at the apex (BANG_LIFT_BY_DEPTH) gave only 36 deg and a 13 mm root bend, so it is off. The front arch
and the side hook are the same root rise seen from two views; next is to point that rise up and out instead of along
the forward-facing scalp normal.

## v42: bang root rise up and out, not forward

John chose "Rise up and out, not forward". v38's lift is back (top thickness over the 19 mm brush) with the offset's
forward part dropped (BANG_RISE_UP), so the root rises up and out from the part.
- Front view: heading range along a bang 31 -> 123 deg (v38 146), bow 0.08 -> 0.20 (v38 0.17): the arch is back.
- Side view: bangs stand 8-14 mm forward of the face at z 140-200 (v38 11-31, v40 -2-5).
- Cost: a tight bend at the root (radius 9-12 mm, within 3 mm of the root) where the forward-running scalp path meets
  the upward offset. Next if it shows: blend the offset's direction in over the first few mm.

## v43: V face frame and point-cut finish (John chose "V face frame, asymmetry in finish")

- Reference measured with refmeasure: `ref/layered2.measure.json` (unit hairline to chin = 176 mm). Face-frame tiers at z 50 (jaw), -84 (collarbone), -182 (chest), -262 (perimeter); side-to-side tier gaps 5-9 mm.
- Cut (FRAME_V_CUT): tip height falls on one straight line from Z_FRAME_MM 50 at the front hairline to the perimeter over FRAME_V_DEPTH_MM behind it (Sam Villa V face frame and long layering). Round 1 ran it over the depth to the ear line (too short), round 2 over 50 mm (every front lock above -182), round 3 over the 20 mm face-frame band.
- Finish (FRAME_FINISH, stage `finish_frame`, 1.5 s, cached): each face-frame lock loses 0-13 mm (point cutting, shallower than notching's 13-25 mm), then gets the bangs' flick at 0.5-1.5 times its angle, seeded by its root.
- Result: front tips spread 55 to -280 (v42 bunched at -240), 0 guide points inside the body. The locks hang at |x| 80-150, outside the neck, while layered2 stacks them on the inner edge at |x| 20-60: the V cannot read until the fall brings the inner edge in (diag-v43-tiers.png).

v43 reverted (John: "revert I mean the bangs"): FRAME_V_CUT and FRAME_FINISH off; the output matches v42 exactly.

## v44: the layer under the bangs, longer and curving in (John, front34L light blue)

- layered2 (refmeasure): the layer under the bangs wraps the jaw, inner edge |x| 59 at z 50, |x| 42 at the neck, tip z -12.
- Stage `under_bang` (2 s, cached after the hang): from z 120 (the bang cut height) the 30 short face-frame locks lean in 15.3 deg (atan 17/62, measured), combed onto the face at their thickness share, turning at the worn 62 mm radius, to z -12. Not solved.
- Measured: |x| at z 50 / 25 / 0 / -12 = 65 / 52 / 42 / 39 (photo 59 / - / - / 42; v42 105 / 106 / 107 / none). Min bend radius 56 mm. 0 points inside the body.
- Round 1 took all 122 roots within 10 mm of the hairline and cut the longer ones back; round 2 takes only the 30 that were shorter than the layer.
- Round 3 (John: "bad curves starts too early it needs to fanout and curve inwards at the shoulders"): re-measured on layered2, the layer turns in at z -39 (R) / -74 (L), leaning 29 / 35 deg, tips z -88 / -106. Now the hung lock keeps its fall (fall field) and is lengthened to UNDER_TURN_MM -56, then turns in at the worn radius to 32 deg, combed onto the chest, to z -97. 67 locks, tips |x| 64-95 (photo 8-24): the layer hangs at |x| ~105 where the photo's turns at 35-46 (diag-v44b-under-layer.png).
- Round 4 (John drew the locks on layered2: "build those inner layer curving locks now", "the hair right below the bangs"): his three lines digitised off diag-v44b's mm axis (UNDER_TRACE_L, _RO, _RI; the right side has the S and an inner lock to the neck, the left only the S: his asymmetry). Stage `under_trace`: each lock eases in from its hung path over UNDER_LEAD_MM 100 and is laid on its trace (natural cubic spline through his points, |x| scaled 63/56 to this face, +/- 6 mm seeded fan), relaxed 200 passes off the skin. A pursuit at the worn radius lagged the trace by 30-40 mm and was dropped; straight segments between his points kinked (radius 1.5-5 mm), hence the spline. Result: 46 locks on the traces (deviation p50 4.6 mm), min bend radius at a 5 mm baseline 17-29 mm, 0 points inside the body (diag-v44c-traced-layer.png).

## v45: the layer under the bangs curled with an iron (John: "Use a proper curling tool to make the curves more natural"; "My lines are for reference they are not the only ones")

- How it is made (Sam Villa, "How to curl your hair, 6 different ways", flat wrap: 1 in iron, 1.5-2 in sections, wound
  toward or away from the face, the last 2 in left out; tymestyle.com: 1.25 in for face framing). Stage `curl_set`
  (UNDER_CURL, 0.7 s, cached after the hang): every lock of the layer is its own section, seeded per root: barrel 1 to
  1.25 in, clamp at z 120 +/- 8 (the bangs' cut height), tip z -64 to -106 (John's lines and layered2).
- Worn curl: curvature kept after release is BANG_SET_RETENTION 0.26, so a worn radius of 49-61 mm; hanging, the curl
  is the steepest helix of that curvature (a = c = R_worn / 2: front swing +/- 24-31 mm, wave 154-191 mm). John's left
  line measures a = 28, c = 27 (radius of curvature 55 mm): the same helix. Wound away from the face: in at the top, in
  front on the way out, widest out, behind on the way back. Depth 0.85 of the width (the creator's wavy mass). It
  grows in over half a turn below the clamp and stops turning over the 2 in left out, so the end hangs on.
- Round 0: the same set hung as Kirchhoff rods (`tail_lock_rods.solve`, Lb 45 mm) fell straight: front swing p50
  1.0 mm. Styled hair is not solved (CLAUDE.md), so the worn curl is drawn directly, as the bangs are.
- Rounds on the bends (tightest bend at a 5 mm baseline, p0 / p10 / p50; v44c 14.3 / 17.4 / 19.9): round 1, skin
  pushes spread along the lock (Gaussian 12 mm) 5.2 / 8.1 / 16.9 -> 5.8 / 15.2 / 17.4; round 2, the curl grows in over
  half a turn (a quarter turn bent it at 11 mm by itself) -> 6.1 / 17.4 / 30.9; round 3, the push spread padded at the
  tip (tips on the shoulder hooked up) -> 11.1 / 21.3 / 31.1. Stopped there.
- Against John's lines (reference, |x| p50 left / right): z 60 72 / 72 (lines 75 / 77), z 20 105 / 104 (106 / 121),
  z -20 121 / 121 (109 / 129), z -60 96 / 99 (84 / 86), z -90 83 / 78 (left line 47). Gap: the lines lean in at the
  shoulder (the left one ends 47 mm out); the curl hangs about its own hung path and ends 78-83 mm out. The right
  inner lock to the neck has no counterpart yet. 0 guide points inside the body (diag/curl_layer.py,
  diag-v45-curl-layer.png).

## v45b: the curl carries on from the bang ends, one oval bulge (John: "Curve has to align with bangs"; "There should be only noticeable bend the subtler bend at the shoulder should be gone get that full oval silhouette")

- Measured on v45: the bangs end at z 81-109, |x| 67-105, heading out 18 deg (and a little back). v45's curl started
  at z 120 swinging in toward the face: against the bangs. And the 2 in ends left out hung straight below the curl:
  the second, subtler bend at the shoulder.
- Now each lock takes a bang end of its side (CURL_BANG_Q 0-0.5 of the ends by |x|, seeded), joins that bang's path
  over CURL_LEAD_MM 90 above its end, held BANG_THICK_MM behind it (under the bang), and curls on from the bang's place
  with the curl's phase set where its outward slope equals the bang's (21 deg past toward-the-face). Its depth swing is
  eased in from the bang's own heading over a quarter turn (the bang ends heading back; a 6 mm bend at the join before).
- One bulge: the ends are wound in, not left out, and the lock is cut where the curl has turned to 320-350 deg, its tip
  still turning in. No hang below it, so no shoulder bend.
- Barrel 1.25-1.5 in (paulmitchell.com, Curling irons 101: 1.5 in for loose waves on medium to long hair): worn radius
  61-73 mm, wave 192-230 mm, so the oval reaches the lines' length: tips z -92 / -72 / -56 (p10 / 50 / 90).
- Rounds: 1, oval cut by phase on the 1-1.25 in barrel: tips only reached z -25..-63, widest 122 mm. 2, the 1.25-1.5 in
  barrel, the inner bang ends, a 90 mm join: bends 14.1 / 20.8 / 26.5, but 50 of 192 strands with roots below the join's
  top were left uncurled. 3, those join from just below their root: all 192 curled; bends p0 / p10 / p50 5.7 / 15.6 /
  23.9 mm (v44c 14.3 / 17.4 / 19.9; the tight ones are the low-root joins at z 110-125, under the bang ends). Stopped.
- Width |x| p50 left / right: z 60 106 / 105, z 20 130 / 129 (lines 106 / 121), z -20 112 / 110, z -60 82 / 81
  (lines 84 / 86). The oval runs 10-25 mm wider than the lines at the chin. Side view: the curl's front swing stands
  out to y -110 at z 85. 0 guide points inside the body (diag-v45b-curl-from-bangs.png).

## v45c: the curl kept inside the outer hair (John: "Fan out too wide"; "Bounded by the green")

- The green in the guide sheet is the outer hair from the mid scalp. v45b's oval stood 10-25 mm outside it at the chin
  (front and back views, guidelines-v45b.png).
- The outline is measured all round: every outer-layer guide that is neither a bang nor in this layer, radius about
  the head's axis (the middle of the hair's depth at z 150, y 25), p99 per 5 mm of height and 10 deg of angle. The
  curl's swing away from its bang end (sideways and in depth) is scaled down until every point is CURL_INSIDE_MM
  (BANG_THICK_MM 6.6) inside that outline, eased in over a quarter turn so the join keeps the bang's slope. In front of
  the face, where no outer hair stands, nothing bounds it; a bang end already past the line bounds its own curl at its
  own radius.
- Round 1 bounded |x| only: front and back inside, but the depth swing still stood out in the 3/4 view. Round 2 is the
  all-round bound. Swing kept p10 / 50 / 90: 0.20 / 0.44 / 0.78. Width |x| p50 at z 20: left 100, right 87 (v45b 130 /
  129; the outline 124). Front swing p50 8.5 mm (v45b 20). Bends 5.7 / 15.6 / 23.4 mm. 0 points inside the body.
- Cost: the oval is shallower. The full oval John asked for and the outline cannot both hold at the bang ends' width:
  a fuller oval inside the green needs the curl to start further in (under the inner bang ends or at the cheek).

## v45d-e: the inward turn carried on into the chest (John: "Subtle adjustments to the chest for a more inward bend that follows the curves of the locks"; "I mean the curve of the lock we just built"; "We want continuity of that inward bend")

- v45d: the curl's lower half is drawn in by CURL_CHEST_IN_MM 24 (John's left line ends 24 mm further in than it
  starts, MEASURED), growing from the widest point to the tip: tips |x| p50 77-79 -> 51-54 at z -60.
- v45e, stage `chest_follow` (0.5 s, cached after the curl): the curl layer's inward travel from its widest point is
  measured by height (median: left 35 / 55 mm, right 27 / 46 mm at z -40 / -80, held below the tips), and the front hair
  on the chest takes CHEST_FOLLOW 0.5 of it, weighted per point by nearness to the curls (Gaussian 25 mm, smoothed
  along the strand), never in past the neck's side (60 mm). Round 1 weighted whole strands by their closest approach:
  the outer side hair came in 23-28 mm and bared the hair behind it. Round 2: shift p50 / p90 / max 11.9 / 17.2 / 22.2
  mm on 1127 strands; their tightest bends p0 / p10 / p50 3.4 / 10.0 / 21.1 mm (before 3.3 / 13.0 / 27.7). 0 points
  inside the body. CHEST_FOLLOW and its sigma are EXPERIMENTAL ("subtle").

## v45f-g: the V kept, and the grey under layers take the curls' turn (John: "Curves should preserve that V shape of the locks"; "is mainly the flat lines on the gray"; "Grey should follow the blue locks same curves but extended")

- v45f: weighted by nearness, v45e's shift faded below the curls and the front hair went back out (|x| p50 94 at z -40,
  111 at z -120). Now a strand's shift only grows down it (running maximum), so the V carries on to the tips (p50 93 /
  96 / 101 / 100 / 93 / 92 at z -40 to -240).
- v45g: a guide's under layers (grey in the guide sheet) take its outer layer's shift by height, at
  CHEST_FOLLOW_LAYER 2x (the curls' turn in full); the turn runs on below the curls' median tip at its last slope,
  eased out over CHEST_EXTEND_MM 80. Round 1 moved the side hair beside the curls too and bared the back hair in the
  front view; round 2 moves only hair in front of the body (y < CHEST_FRONT_Y_MM -30, eased over 30 mm): 675 strands,
  shift p50 / p90 / max 8.3 / 18.1 / 23.3 mm. 0 points inside the body.

## v45h: the under layers cut shorter than the outer layer (John: "Cut grey ends for that layer effect should be shorter than blue")

- Measured on v45g: on the 306 front guides the under layers ended level with or below the outer one (under minus
  outer tip, p10 / 50 / 90: -17 / -1 / +5 mm for layer 1).
- Stage `layer_cut` (cached, after chest_follow): each under layer ends LAYER_CUT_STEP_MM 40 above the layer over it
  (half layered2's 80 mm tier spacing, MEASURED), less a seeded point cut of 0-13 mm (FRAME_POINT_MM). 508 strands cut,
  43 / 74 / 105 mm removed (p10 / 50 / 90). Research note: a long layered cut usually puts the shorter layers on top and
  the under hair at the perimeter (Sam Villa, long layering); this is John's direct instruction, the other way round.

## v45i-j: grey ends turn in like the curls, and fall slightly inside the blue (John: "let the grey ends follow the inward curve of blue"; "It should fall slightly inside blue")

- v45i: each cut under-layer end turns in on the curls' worn radius (1.25-1.5 in barrel at the bangs' set, 61-73 mm)
  to the angle a curl's tip heads in at its cut (theta_end 320-350 deg: 13 / 25 / 37 deg, p10 / 50 / 90), seeded.
- v45j: v45i's grey lay a median 11 / 23 mm inside the blue (layers 1 / 2; up to 40). Each under layer is moved as a
  whole below the shoulder (eased in from z 40 to -20) so its median sits k x LAYER_INSIDE_MM (BANG_THICK_MM 6.6) inside
  the outer layer: now 6.7 / 13.2 mm (p10 9.6 / 16.9). 0 points inside the body.

## v45k: more grey falls inward (John: "Let more grey fall inwards")

- The under layers' share of the curls' turn reaches further than the outer layer's: nearness sigma 25 -> 40 mm and
  the front gate -30 -> -5 (CHEST_UNDER_SIGMA_MM, CHEST_UNDER_FRONT_Y_MM); layer_cut's front gate -30 -> -5. 924 strands
  move (v45j 675), 546 under ends cut and turned (508).
- The inset fix only ever moves grey in: round 1 moved side grey out by up to 22 mm to sit 6.6 / 13.2 mm inside the
  blue, and it stood past the outline in the front view.
- Grey on the front guides, median inset below the shoulder against the blue over it, p10 / 50 / 90: -42.5 / -25.6 /
  -8.2 mm (v45j -15.0 / -10.2 / -6.6). 0 points inside the body.

## v45l: the grey passes under the blue at the collar, smoother (John: "Gray can go underneath blue on the collar so you can smoother continuity")

- Section of the problem: the grey's tightest bends (radius 6-9 mm) sat at the collar, z -30..0, |x| 70-80, where v45c's
  strands were straight. The cause was chest_follow's hard limit at the neck (min(dx, 0.5 (|x| - 60))): it cut in there.
- Now a soft limit (c tanh(dx / c)), and the shift smoothed along the strand (Gaussian 25 mm). The sideways inset
  (LAYER_INSET_X) is off; where the grey comes within 12 mm of the blue sideways it is put k x 6.6 mm behind it
  (LAYER_UNDER_DEPTH), so it can run under the blue instead of being bent to stay beside it.
- Tightest bends z 40..-130, p10 / p50: grey 12.6 / 18.5 -> 14.1 / 35.7 mm, blue 24.4 / 43.8 -> 24.7 / 54.5 mm. Grey inset
  unchanged (p50 -24.6 mm). 0 points inside the body.

## v45m: the grey follows John's drawn line

John drew a line on guidelines-v45l's front view ("Follow the lines", "of the blue there"): down beside the neck at
|x| 87-89 mm from z 78 to z -10, then in over the collar to |x| 39 at z -118, the path the blue strands there take.
It is digitised in `john_line_v45l.json` (calibrated on the sheet's panel titles, 1.2053 px/mm).

`line_follow` (cached stage after `layer_cut`): each grey under-layer strand in front of the shoulder (y < -5) with
|x| up to 95 mm at z -10 (fading over 15 mm beyond) keeps its place in the fan: its distance from a 20 mm floor off
the middle is scaled by the line's at each height (ratio 0.93 at z -40, 0.70 at -80, 0.25 at -120), so a strand on
the line follows it and none cross. Below the line's end the turn eases to straight down over 20 mm (EXPERIMENTAL).
Only ever in (soft max, 8 mm), mirrored to the left side. Skin pushes spread along the strand as in `curl_set`.

Numbers, v45l -> v45m: grey bends under 12 mm 64 -> 61, grey bend p10/p50 12.1/29.0 -> 12.3/31.2 mm (a hard max
and a pointwise push in round 1 had made it 106 and 10.8/19.0); front width |x| p50 at z -90 72 -> 61 (R); 0 points
inside the body. The remaining tight bends (30) are at the collarbone, z -120..-80, and were there in v45l.

## Rebuilding the input, foundations-v/h83-guides.npz

This file is the build's live input. If it goes missing, rebuild it from h83 (commit 9eef819) with the curtain folder's
own scripts. Use the files in `/mnt/project-files/hair-rebuild/curtain-bangs/` and `pip install trimesh rtree`:

    git worktree add /tmp/h83wt 9eef819 && cd /tmp/h83wt
    R=blender/hair/curtain; C=/mnt/project-files/hair-rebuild/curtain-bangs
    python3 $R/nested.py $C/headmesh.json.gz $C/body.npz $R/ref-curtain.measure.json $R/ref/traced_lines_g09.json /tmp/h83n --cache /tmp/h83c
    python3 $R/layers.py $C/headmesh.json.gz $C/body.npz $R/ref-curtain.measure.json $R/ref/traced_lines_g09.json /tmp/h83n/guides.npz /tmp/h83l --cache /tmp/h83c
    cp /tmp/h83l/guides.npz $C/foundations-v/h83-guides.npz

This takes about 2.5 min. Checked on 2026-12-11, after a cleanup deleted the file: with the rebuilt input,
`smooth_sketch.py` hit the cache on every stage and its v45m output matched the original exactly (largest difference 0).

## v45n: the grey band keeps its trapezoid and curves in

John on v45m: "revert changes to the gray keep that trapezoidal shape but let it curve inwards". v45m's scaled copies
of the line drew the grey to a V at the middle. `LINE_MODE = 'shift'` moves the whole band in by one shift per height
instead, so its width and outline stay as in v45l. The shift is what the band's median strand needs, on top of its own
inward travel, to take the drawn line's path. A soft limit 20 mm off the middle touches only the band's inner edge.
The grey's shift is p50 27 mm and at most 39 mm.

## v45o: the bang ends no longer sit on one line

John on v45m: the bangs "form a line and not smooth curves" (red lines along the bang ends, front and front34L).
Measured: the cross-over cut put every outer bang tip on one straight line (|x| 60-120, z 110-60), with a spread of
2.6 mm sd about it and 59% of the tips in one 10 mm band. `BANG_POINT_MM` 43 is a point cut: each bang's length moves
by -21..+21 mm, drawn from its root, so the mean length is kept. 43 mm is the spread of the bang's ends on curtain.jpg
(measured in h75). After the cut the spread is 8.4 mm sd (p10/p90 -11/+12) and at most 39% of the tips fall in one band.
Grey bends under 12 mm went 60 -> 50, with 0 points inside the body.

## v45p: very slightly more hold on the grey

John: "very slightly more hold". A set lock rests on a thin cushion instead of lying flat. Below the collar the grey
now stands GREY_HOLD_MM = 4 mm further off the chest than the clearance. That is a little over half a hair layer
(BANG_THICK_MM 6.6). The extra standoff eases in over the set length (HANG set_mm, 45 mm) and the push is spread along
the strand. Results: grey on the chest moved 3.9 mm forward (y p50 -73.6 -> -77.8), tight bends went 50 -> 47, and
0 points are inside the body. EXPERIMENTAL value.

## v45q: the rows behind the curl locks repeat their sweep

John: "repeat the pattern so farther layers hide the wisp", "the blue and marine and green all follow the same idea".
The wisps are the curl locks (blue roots), which sweep in across the neck front (|x| 25-60, z -20..-80) alone. Every
other hair was held 60 mm or more off the middle by chest_follow's neck limit. `tier_follow` gives the marine
(roots y -55..-35) and green (-35..-10) rows the curl locks' inward travel (`curl_travel`, the median from the curls'
widest point at z 10-12), only ever in, with a 20 mm floor.

Three rounds:
- Round 1, outer and under layers: the front chest hair's |x| p50 at z -150 went 106 -> 71, inside John's green outline.
- Round 2, outer layer only near the curls (15 mm): still 78, and the outer layer over the neck front was unchanged.
- Round 3 (kept): only the farther (grey) layers follow. The outline is unchanged (106). Grey over the neck front went
  232 -> 324 strands (marine 165 -> 219, green 37 -> 78), the outer layer stayed at 48, 0 points are inside the body,
  and tight bends went 47 -> 46.

## v45r: the coloured front lock on the chest, slightly up and in

John drew a loop round the coloured front lock on the chest (|x| 82-127, z -25 to -255): "this entire section needs
to be slightly more up and in". `front_nudge` takes the outer layer of the 152 guides whose strand lies in that section
(in front of the chest, |x| 80-128 at z -150). It moves them in by 10 mm, eased in over the shoulder (smoothstep from
z -20 to -100), and cuts 12 mm off their tips, both EXPERIMENTAL for "slightly". The grey is unchanged.
Results: section |x| p50 at z -150 went 106 -> 99, min bend p0/p10 went 5.1/9.1 -> 7.0/10.0 mm, and 0 points are
inside the body. (GREY_UP_MM and GREY_IN_MM moved the grey by mistake before the marked sheet came. They are set to
0 and kept only for the record.)

## v45s: more of the same

John: "yes more". NUDGE_IN_MM is now 20 (was 10) and NUDGE_UP_MM 25 (was 12). 0 points are inside the body.
Min bend p0/p10 went 7.0/10.0 -> 4.8/10.5 mm; the tightest bend is at the shoulder ease.

## v46: the front cut to one layered-cut line

John chose "Rebuild from one cut line" and approved the line on cutline-proposal.png. The flick on curtain.jpg is at
z 40, the hem at -251; hair top to chin is 461 px, which is 253 mm on the model. `front_cut` cuts every strand that
falls in front (y < -20 at z -50). The cut height runs along one line by root depth: z 40 for a root at the front
hairline (y -75), down to -251 by the ear (y +10). A guide's under layer k is cut k x 12 mm lower, and each end is
point cut within +-6.5 mm. The old length sources are off: layer_cut's step under the outer layer (FRONT_CUT) and the
front nudge's 12 mm.
Results: 570 strands cut (median 106 mm removed), and 65 were already shorter than their line and left. Tip minus line
p10/50/90 is -13/0/+23 mm, with 74% within 10 mm.
Consequence (measured): front strands by height went 858 -> 894 at z 0, 579 -> 409 at -120, 170 -> 95 at -200, and
42 -> 10 at -240. The chest's front hair came from roots at the front hairline, and the line cuts those at the cheek
and jaw. In a real cut the chest hair is rooted further back and directed forward. The flow does not do that yet.

## v46b-c: the hair behind the face frame worn forward, and grown to its line

John: "yes" (bring hair rooted further back forward onto the chest).
- v46b, `forward_over`: of the guides rooted y -25..+10, the 67 that hung side or back are blended into a
  front-falling strand's path between z 20 and -60, one bang thickness behind it, and capped at their own length.
  The front at z -200 went 95 -> 74: they were too short to reach their line (186 strands left short).
- v46c, FRONT_CUT_GROW: a cut starts from uncut hair, so a front strand ending above its line is first grown on down
  to it, along the nearest front-falling strand's path, then cut. 182 strands were grown (median 45 mm) and 4 are
  left short.
Front strands by height (z 0 / -80 / -120 / -160 / -200 / -240):

| Version | z 0 | -80 | -120 | -160 | -200 | -240 |
|---|---|---|---|---|---|---|
| v45r | 858 | 709 | 579 | 361 | 170 | 42 |
| v46 | 894 | 652 | 409 | 210 | 95 | 10 |
| v46c | 914 | 765 | 508 | 288 | 112 | 35 |

There are 0 points inside the body, but min bend p0 is 1.7 mm (a kink, at a grow or forward splice, still to find).

## v46d-e: the grown hair's join, and the green worn forward from higher up

John: "fix the growth and kink", then "its the green" (sideL: the green hair draped diagonally over the shoulder top).
- v46d: the kinks (bend 1.5-2.6 mm at z -245..-251) were the templates' tip flicks copied onto the grown hair. The
  templates now leave out their last GROW_TRIM_MM (40) and carry on straight. A grown strand leaves its tip on its
  own heading and eases into the path over GROW_EASE_MM (20). Min bend p0 went 1.5 -> 4.0 mm.
- v46e: the forward blend ran from z 20 to -60, so the green crossed the shoulder top on a 45 deg diagonal. It now
  runs from the ear lobe (z 70) to above the shoulder top (MEASURED -63 at |x| 60, -85..-101 at 80-120): z 70 to -40.
  0 points inside the body. Front strands at z -200 / -240 went 112/35 -> 119/38.

## v46f-g: the front combed through

John: "fronts are messy now". Measured: 16% of the front strands turned sideways 3 or more times below the jaw
(v45r 2%). Nearly all were under layers rooted y -30..+15 at z -160..-80, where three stages each move that hair in by
their own profile (tier_follow, line_follow, forward_over) and stack into an in-out-in.
- v46f, no gain (15 -> 16%): forward_over keeps the front's order (rank-mapped templates, outer layer only), and
  spliced or grown parts are smoothed over SPLICE_SMOOTH_MM 15.
- v46g, kept: a comb-through after the stacked stages. Every front strand below the jaw is smoothed sideways and in
  depth (Gaussian, 25 mm of arc) and held off the body. Wiggly strands went 16% -> 5%; min bend p0/p10/p50 went
  4.0/... -> 5.8/15.2/45.2 mm; 0 points inside the body.
Upstream: the three inward stages should become one. They are kept for now because each answered one of John's asks.

## Clay render settings (v46g)

John: "fix the renderer too much clump". The v46g render had been made without the v-series settings, so it used the
h-series lock clump (LAYERS: 24 mm locks gathered fully to a point). The v-series render settings (v25) are
`HAIR_PLAIN=1 HAIR_LOCKS=1 HAIR_DEPTH=0`: the updo cap's 8 mm lock, gathered 0.35. On this 15 GB session the full hair
count runs out of memory, so drafts add `HAIR_FRAC=0.5` (a seeded half of the child roots, each hair drawn the same).
Render: clay-v46g-locks.png, 43 s a view.

## v46h: hybrid clay look (John: "old defined lines for the crown up to the shoulder, the fronts this new one")

`HAIR_HYBRID=1` in `build.py` switches the strand look by height instead of by root. Above z −50 mm the
h-series look is kept (h82 comb bands, h52's 24 mm lock with h67's lockw); below z −110 mm the v-series
8 mm lock and plain strands; linear blend between. The band sits on the measured shoulder top (−63 at |x| 60,
−85..−101 at |x| 80–120), the line John circled. Render (half-density draft):

    HAIR_HYBRID=1 python3 blender/hair/curtain/build.py /tmp/v46g/guides.npz OUT --mode hair --size 640 --samples 16

Round 3 (John: "the previous render is far sharper", the shadow by her cheek read as hair): round 2 built the old
look on the PLAIN path at half count, which is not the old render. The hybrid now runs the old render's own path at the
full count (2 min 32 s for four views) and only fades its 24 mm lock and comb bands out below the shoulder line, where
the v25 8 mm soft lock (gathered FRONT_LOCK at the front) fades in. Output: foundations-v/clay-v46h-hybrid-r3.png.

## v46i: trapezoid chest ends and crescents (John: "work on the trapezoidal cuts", "read how you get crescents")

Diagnosis (diag-v46h-ends.png): the chest ends were an inverted wedge. The front cut keyed length on the root, so the
long hair from behind the ear lay on the outside of the panel and the inner hair ended at z -120..-150; tips spread
over 180 mm. curtain.jpg: outer edge |x| 145 at z -150 to 55 at the hem -252, concave, longest hair toward the middle.

- `front_cut` cuts hair whose root line is below CHEST_FROM_Z_MM (-100) where it crosses `chest_z(|x|)` in the front
  view (the photo's line, x scaled 127/145 to our panel). The deepest layer ends on the line, each layer above 12 mm
  shorter. Short strands are grown to it (their own end turn trimmed first: a flicked tip grown on made a hairpin).
- `crescent`: the ends roll in toward the middle over the last 40 mm, turn growing as t^2 to 21 / 34 / 62 deg at
  z -165 / -202 / -232 (structure tensor on curtain.jpg 10-25 mm above the line). Concave short-to-long line
  (hairfinder "Basic Concave Layer"), ends rolled on a round brush (Estetica, butterfly layers). The cut is longer by
  the roll's rise so the end shows on the line. The rolled end never goes back toward the body (bridges the hollow).
- Numbers: tip |x| p50 by height -150: 131 (line 127), -210: 88-98, -240: 34-83; inner edge 11-18 (photo 15-30);
  min bend p0/p10/p50 6.9 / 11.9 / 22.1 mm (v46g 5.8 / 13.4 / 26.0); 0 points inside the body.
- Render (`HAIR_HYBRID=1`): the old path interpolated across the three depth layers (they share roots), so the grey's
  chest ends were averaged into the outer layer and the trapezoid vanished. HYBRID now groups by depth layer (no root
  doubling: out of memory at the full count), lays each under-layer guide onto its outer guide above the shoulder band,
  and keeps the old 24 mm lock centres shared across layers. Open: the crown reads a little softer than v46h r3.

## v46j: crescent ends (guides only so far; John: "keep this flow", "pieces side by side in the flow")

- Photo traced along the grain (`diag/photo_flow_trace.py`): chest strands turn a median 94 deg over 112 mm (radius ~72),
  outer long pieces 180 deg over ~200 mm; pieces 10-16 mm wide (creases).
- Blender's Roll Hair Curves (build.py, `HAIR_CRESCENT`) coils from the tip and lifts the ends 60-130 mm: rejected for
  the big sweep (guidelines-v46j-implied*.png). The 112 mm / 72 mm roll gave the flow John kept.
- Locks: pulling the hair onto a few centres lost the outer edge and the neck greys (John: both a must). Chosen:
  `diag/crescent_pieces.py GUIDES OUT 0`: 13 mm pieces in path space (RMS over 8 points of the roll), the outer edge and
  the grey's neck crescent as anchors, each piece's hair eased together over 40 mm to 6.5 mm half-width, then to a
  1.1 mm tip (the tip spread of the lock John circled: the invariant). guidelines-v46j-pieces.png.
