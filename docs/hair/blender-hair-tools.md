# Blender's hair tools: what we learned building the updo

Blender 5.3 (`pip install bpy`), hair Curves objects and the bundled node groups in
`datafiles/assets/nodes/procedural_hair_node_assets.blend`. All of this was learned on the Warden's messy low bun
(`blender/hair/updo/build.py`, `tools/hair/updo3d/front_guides.py`, rounds b01 to b56, PRs #111 and #113). Every
rule below names the round that taught it. Read this before building any groom in Blender.

## The workflow that works

A groom is built the way Blender Studio and XGen grooms are built: a few guide curves give the flow, and the node
groups grow, gather and break up the hair. Never place finished hairs one by one in Python.

1. **Guides.** A few curves for each part (a lock: 5; the front: about 30 for each island). Each guide is the centre
   of one big clump. Draw the styling (lift, sweep, fall) into the guides' own shape.
2. **Interpolate.** The hair between the guides comes from interpolation. Each child is its nearest guides' shapes,
   moved to its own root.
3. **Clump.** Use two levels: big clumps first, then the small wisps inside them.
4. **Noise.** Apply it to all hair at a long wavelength. About 5% of hairs are strays with stronger noise, if the
   style wants them.
5. **Trim.** Random lengths, so a lock's end feathers instead of being cut square.
6. **Profile.** The radius sets the strand's real width.

The order matters: Duplicate or Interpolate first, then Trim, Clump, Noise and Profile, as in `steps_for`.

## Node by node

### Interpolate Curves (the core node) and Interpolate Hair Curves (the group)

- A child copies its nearest guides' shapes, each guide's offset from its own root moved to the child's root and
  averaged over `Max Neighbors`. So **a child is only as good as the guides around its root.**
- **Guides must not cross.** If two guides swap places across a lock, every child between them is a blend of the
  two and the lock twists (b55, d17). Give each guide the root on its own side of the lock: order the roots across
  the lock, along the direction the guides are spread in, and start each guide beside its own root.
- **A guide must not climb from its root.** If a guide's root lies below where its line starts, every child climbs
  and folds back into a hairpin, and children from lower roots cross the ones above (b51 to b52, d15). Join each
  guide to its line at the nearest point *below* its root.
- **Max Neighbors:** 4 averaged a lock's hairs down to its mean line, a 5 mm rope (b51 try 2); 2 kept the lock's
  width. On a smooth sheet (the lifted front hair) 4 is right.
- **Group IDs part the hair.** Give guides and points the same integer attribute (`side` of the part) and wire it
  to Guide Group ID and Point Group ID, and no child takes a guide from across the part. The group node's
  `Part by Mesh Islands` was not enough: hairs by the part still took guides from across it (b31 to b33, 584 hairs
  hung straight down inside the curtain's opening). One curves object for each island fixed that, and so do group IDs.
- **Two interpolations can be blended along the length.** b52's locks: interpolate the lock roots once from the
  lifted front hair and once from the lock guides. Then sample the first along each child by length
  (`Sample Curve`, mode Length, `Curve Index` from the index on the curve domain), and mix the two positions with
  a smoothstep `Map Range` on the spline parameter's length. The hair is the lifted shape at the root (27.5 mm,
  the round brush's quarter circle) and passes to the lock's line by 75 mm. This is how to "interpolate the lifted
  hair forward and build the locks from it" (John). Drop guides shorter than the blend first (`Spline Length` over
  110 mm), or a short guide's end stops the child there.
- **Interpolate keeps the points' roots.** Use it to restyle hair that already exists (no new hair) by passing the
  existing roots as the points.

- **Group by lock, not only by part** (curtain bangs v46j, `docs/hair/curtain-bangs-lessons.md` section 4). When the guides
  carry locks that end in different places, a child blended from its 4 nearest roots ends between locks (tips a median
  80 mm apart there). Give each guide its lock (tips within 3 mm, at least 5) as the Group ID, and give each child the
  lock of one guide at its root.
- **Diagnose on evaluated hair**: build the scene and read the evaluated curves (`curtain/volume/diag/ends/export_eval.py`),
  then compare the rendered tips and section cuts against the guides.

### Clump Hair Curves

- `Guide Distance` is the clump size. `Factor` is how far hairs pull in: two levels together should pull about 0.65
  at the tip. 0.6 then 0.5 made one 5 mm strand (b51); 0.35 then 0.45 at 12 mm and 4.5 mm worked.
- `Shape` 0.5 or more keeps roots loose and gathers toward the tip.
- `Tip Spread` keeps a clump's tips from meeting at one point.
- **Lock ends (curtain bangs V3):** Tip Spread 1.1 mm, Shape 1.0, Distance Falloff 6.5 mm and Threshold 3 mm, one clump
  centre per guide lock, factor raised only below the shoulder. This gives pointed pieces with soft edges and sides.
- **`Preserve Length` off.** On, a hair pulled sideways buckles into a zigzag, which read as braids at the temple
  (b04 to b06).
- **`Existing Guide Map` on after Interpolate.** It clumps to the interpolation's own guides, which respect the
  part. A fresh guide map clumped hairs at the part to guides across it and closed the curtain (b30).
- Measured clump sizes: the reference's cap ribbons are 7 to 11 mm wide, and its wisps 1.1 to 1.9 mm wide and
  4 to 5.6 mm apart. Dense layers clumped at 8 mm and 0.35 read as fuzz at the cheek; the loose 5 mm, 0.6 clumps
  read as wisps (b54).
- On the smooth lifted front layer, clump 0.35 split it into 8 mm strings with dark gaps. 0.2 keeps it smooth (b44).

### Hair Curves Noise

- Use a long wavelength only: `Scale` 18 per metre, about 55 mm. That is the only disorder a hair's body should get.
- **`Preserve Length` swings long hairs.** On a 250 mm lock it swung the tip 33 mm (b25). Use Preserve Length off
  for long locks, or no noise on them.
- **`Cumulative Offset` swings strays.** It moved strays 80 mm off at the tips (b51 try 1). Keep it off.
- Noise also drifts long styled hair off its line (b25). Use no noise on the interpolated front.

### Frizz Hair Curves

- Frizz offsets every point at random, which kinked every hair 0.3 mm (up to 0.7 mm) at each 2 mm point (b01). A
  real hair is smooth at that scale: a lone hair holds a shape over 4.5 cm. **Keep Frizz off** for the body of the
  hair.

### Duplicate Hair Curves

- Use only a few copies inside a small radius. 90 copies of a guide inside 2 mm drew solid rods with square ends
  (b08); 4 to 5 copies inside 0.8 to 1.2 mm read as hair.
- It swings copies of long guides: copies of a 250 mm lock went up to 48 mm off it (b24). Draw long locks one guide
  for each hair instead, or interpolate them.
- Count the hairs from what a card stands for (its alpha area divided by the drawn width times the length, about 13
  a strand), not a fixed number (`card_hairs`).

### Trim Hair Curves

- Use `Random Offset` (25 mm on locks), or every copy ends where its guide ends and the lock is cut square (the
  stepped blocks in b04).

### Set Hair Curve Profile

- Use a real shaft: 80 um, radius 0.04 mm. At 0.11 mm (b43 to b46) locks read as paper; at 0.09 mm an 80k-hair
  inner layer covered the side of the head 2.25 times over (b12). Loose wisps and the bun at 0.09 mm are fine.

### Roll Hair Curves

- It coils each hair from the tip, and it lifted chest ends 60 to 130 mm (curtain bangs v46j). A 200 mm / 65 mm roll
  curled the hair back up to the shoulder. It makes curls, not crescents: draw crescents into the guides. With
  Subdivision 1 it ran out of memory, so use 0, and roll only the selected curves (Separate Geometry first).

### Other bundled groups we have not needed yet

Blend, Displace, Shrinkwrap, Smooth, Straighten, Curl, Braid, Rotate, Redistribute Curve Points, Restore
Curve Segment Length, Attach Hair Curves to Surface and Generate Hair Curves. List them, with their inputs, from
the asset file:

```
with bpy.data.libraries.load(lib) as (f, t): t.node_groups = list(f.node_groups)
for g in bpy.data.node_groups: print(g.name, [s.name for s in g.interface.items_tree if s.item_type == 'SOCKET'])
```

## Building, rendering and saving

- **Seed every random source.** `trimesh.sample.sample_surface` draws from its own generator, not `np.random`, so
  every rebuild moved the locks up to 23 mm and one side changed while the other was edited (b54, d16). Pass
  `seed=`. Prove it by building twice from scratch and comparing (0.0 mm).
- **Cycles, no denoiser.** The denoiser fuses sub-pixel hairs into ribbons (b02). Use ribbons as the curve shape,
  48 samples for drafts, and `Standard` view transform.
- **Read the hair back for section cuts.** Read the evaluated curves from the depsgraph (`evaluated_points`) and
  cache them for each part. Cut planes through them show which layer makes a fault, where a render cannot. The fuzz
  in b53 and b54 was the inner layer, not the cap hair that was removed (d16).
- **Render each part alone** (`--parts free,under,cap,capfront,locks,bun`) before changing anything. The layer that
  makes a fault is rarely the one it looks like.
- **Cache by stage.** The scene .blend is keyed on the guides and every settings dict, each evaluated part and each
  render on the scene key. A render-only change costs about 25 s for each view, and a front-guides change about 40 s.
- **Saving a groom.** `bpy.ops.object.convert(target='CURVES')` on each Curves object applies the node stack, and
  the hairs are saved as rendered. Two updos are saved in `hair-rebuild/updo-3dref/saved/`, each as hair and bun
  apart, with its editable scene (node trees kept) and its guides:
  - **b56, with the lifted front and framing locks:** `updo-b56-hair.blend` (132,483 hairs), `updo-b56-bun.blend`
    (7,592), `updo-b56-scene-procedural.blend`, `updo-b56-guides.npz`. Built from commit 30c2ed0.
  - **The original finished updo, no front locks** (the b19 groom John preferred, with the renderer fix): built from
    commit a376d6b with `guides.py` and `build.py` as they were there, no `--front`. `updo-original-hair.blend` (cap
    31,036, free 3,750, under 98,094), `updo-original-bun.blend` (7,592), `updo-original-scene-procedural.blend`,
    `updo-original-guides.npz`, and its clay check `updo-original-clay.png`.
  To rebuild one, check out its commit in a worktree and run the two scripts; the bun is the same in both.

## How to judge a groom

- **Measure before you change, and say which side** in the viewer's terms as well as hers (screen left is her right).
- **Flow against the neighbours:** the median angle between a lock hair and the hair next to it, at 5, 15, 30 and
  50 mm from the root. b51's locks were 61°, 44°, 37° and 40° off the lifted hair; grown from it in b52 they were
  8°, 26°, 6° and 18°.
- **Guide plots in front view** (roots, guide roots, guide lines; d15 and d17) find hairpins and crossings in
  seconds.
- **Turn radius** of a lock's line, read over a 10 mm chord. Smoothing alone could not widen a turn held 6 mm off the
  skin: the push off the skin put the corner back. A different line is the fix, not more smoothing.
