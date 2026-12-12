# Curtain bangs and layered fronts: the lessons, technique by technique

What the curtain bangs groom (PR #117, `blender/hair/curtain/`) taught, cut down to what to do next time. The
reference is `hair-rebuild/curtain-bangs/ref/curtain.jpg` (0.55 mm/px at the chest). The final guides are
`foundations-v/guides-v46m.npz` and the final clay is `clay-v46m.png`. Blender node details are in
`blender-hair-tools.md`.

## 1. Measure the photo before shaping ends

- The chest ends on curtain.jpg turn a median **94° inward over their last 112 mm (radius about 72 mm)**. The long
  outer pieces turn about 180° over 200 mm (radius about 65). The last 30 mm turns tighter (about 48°). Pieces are
  **10 to 16 mm wide (median 13)**. Use these numbers, not adjectives like "crescent" or "sweep".
- Trace the photo along the hair's grain (structure-tensor streamlines, `diag/photo_flow_trace.py`) to get turn and
  radius. A flat render can't tell you these.

## 2. Shape ends in the guides, not with render-time deformers

- **Roll Hair Curves** coils from the tip and lifted the ends 60 to 130 mm. A 200 mm / 65 mm roll curled hair back up
  to the shoulder. It can't make a crescent that sweeps and closes; it makes a curl. Rejected.
- **Trapezoid cut lines** on the ends "barely mattered" (John), because the render's blending erased them (see 4).
- What worked was drawing the locks into the guides and then making the render respect them (see 4).

## 3. Guide locks: the tools that worked

All of these are in `blender/hair/curtain/volume/diag/`. Each one reads guides.npz and writes guides.npz, and
`guide_sheet.py` checks the result in seconds. Show John lines first, and render only when he says go.

- **Comb onto a drawn line** (`john_locks.py`):
  - Digitise John's stroke by registering his image on the guide sheet (NCC, FFT matching) and fit a smooth curve to
    it with Schneider's least-squares Bezier fit with reparametrisation.
  - Members are guides that run within 10 mm of the line for at least a third of its length, and only from the
    line's own side. Guides from across the centre made a triangle.
  - Lay each member's hair **from where it joins to its tip** along the line, so every hair ends at the tip. If a tail
    runs past the line's end, it hooks.
  - Smooth the displacement along the hair (Gaussian, 8 mm), never the positions. This took sharp bends from 127 to 21.
- **Crescent from two lines** (`crescent_lock.py`):
  - The upper and lower lines become the lock's two edges and close on one tip.
  - Members are spread across the width by rank: lime (outer layer) on the convex edge, greys inside.
  - Width narrows over the last 40 mm to the **1.1 mm tip invariant**.
  - For "sharper inward", turn the *edges* more and close them again (`EDGE_CURL`). Turning each hair separately
    broke the tip into a 20 mm fan.
- **Gather greys under greens** (`gather_locks.py`): each under-layer guide follows its nearest outer guide by path,
  2 mm behind it and on the curl-centre side, so the lime stays the outer edge.
- **Mirror** (`mirror_locks.py`): copy the good side's chest shape to the other side, guide by guide, pairing each guide with the
  one whose mirrored root is nearest.
- **Merge two locks** (`merge_pair.py`): seat the merged lock on the lower one and size it as the gap plus one piece.
  **Fall** = scale the curl and keep the length (0.7 cleared the other lock by 9 mm).
- **Gentler curve** (`gentle.py`): scale the turn below the shoulder, with one value per lock so its tip stays together.
- **Lone edge strands** (`edge_locks.py`): a guide in no lock shows in the render as a few stray hairs. Group lone
  outer guides by path into locks of at least 5.
- **Back V to U** (`back_u.py`):
  - The V came from the back hair sweeping to the centre: 1693 of 2687 back guides ended within 15 mm of the centre
    line. Lengths alone couldn't fix that.
  - Let the back fall straight below z −70 mm, then cut a U hem: z = centre + (side − centre)(|x|/110 mm)^2.5. Only
    cut hair, never lengthen it.

## 4. Why ends didn't hold in the render (the big one)

- **Diagnose on the hair Blender actually renders.** `diag/ends/export_eval.py` builds the scene and reads the
  evaluated curves. Then compare tips, section cuts at five heights, and how many of each lock's root neighbours are
  in the same lock (`cmp.py`, `sect.py`, `interp.py`). A flat render hid all of this for many rounds.
- **The cause:**
  - The three depth layers share roots: 4528 of 4548 guides share a root with a guide from another layer, and their
    tips are a median 41 mm apart.
  - Interpolate Curves blends each child from its 4 nearest guides **by root**. For chest hair those 4 tips were a
    median 80 mm apart, and only 28% of a lock's root neighbours were in that lock.
  - So the hairs were blended by where they grow while the locks were defined by where they end. Every end shape
    smeared into one sheet.
- **The fix** (`build.py`, `HAIR_BAKED=1`):
  - Lock ID = guides whose tips lie within 3 mm, chained, at least 5 of them. It is wired as Interpolate's Guide
    Group ID and Point Group ID.
  - Each child picks one guide at its root spot at random and takes that guide's lock.
  - Locks clump to one centre per lock, only below the shoulder.
  - Making every lone guide its own lock (option C) drew hard lines along the face. John chose B (locks of 5 or more).
- Turn off the render-time roll and re-clump once the guides carry the shapes. Either would reshape them.

## 5. Lock ends with Blender's Clump Hair Curves (V3, John's pick)

Settings: `LOCK_TIP_MM=1.1 LOCK_SHAPE=1.0 LOCK_FALLOFF_MM=6.5 LOCK_THRESH_MM=3`, on B.

- **Tip Spread 1.1 mm** (the guides' tip invariant) makes pointed pieces. 4.75 mm made fuzzy blobs.
- **Shape 1.0** keeps the root loose and gathers the end. This reads as soft sides with defined ends.
- **Distance Falloff 6.5 mm (half a piece) with Threshold 3 mm** clumps hairs at a lock's edge less, which gives
  soft edges and a firm core.
- **Point cut** (Trim Hair Curves with a staggered length per hair; the centre hair keeps full length) tapers the
  ends further. This was V4, which John didn't pick.
- **Soft sides:** hold the old 24 mm lock down to BACK_LOCK (0.3) on all front chest hair. Otherwise the hair beside
  the neck clumps early, from the jaw down.

## 6. Process lessons

- **Read John's drawing literally, but not his exact strokes.** When he says "the idea, not my exact shape", build
  the structure (two edges and one tip), not the stroke.
- **Ask which arc he means.** A guessed "the one above" deleted the neck arcs he wanted.
- **Two small-gain rounds, then stop and show the numbers.** The ends problem took many rounds of surface tuning
  (trapezoids, roll, thickness, doubling) before the interpolation diagnosis. When a fix "barely matters", look
  upstream first.
- **Count sharp bends** (a bend radius under 5 mm, `chest_kinks.py`) after every guide edit. Every comb or merge
  added some, and smoothing the displacement removed most.
- **Cache:** the render scene is about 37 s and each view about 33 s. A camera-only change reuses the scene
  (`--frame`, `--aspect` for close-ups).

## Rebuild chain (guides v46m)

The scripts are in `blender/hair/curtain/volume/diag/`. The inputs are `/tmp/v46g/guides.npz` from `smooth_sketch.py`
on `foundations-v/h83-guides.npz`, and John's lines in `volume/john_locks_v46j.json` (lines 1–2 left neck, 3–4 right
neck).

1. `crescent_pieces.py SRC pieces1.npz 0 nomid 0`: the roll and the 13 mm pieces.
2. `ONLY_SIDE=-1 john_locks.py pieces1.npz lines12.json jl12.npz`, then `crescent_lock.py jl12.npz lines34.json ...`:
   the right crescent.
3. `gather_locks.py` (greys under greens), then `mirror_locks.py` (left chest copied to the right).
4. `merge_pair.py ... '[[-10,2,-100,-90],[5,15,-100,-90]]' 1 0.7` with `EXTRA=` the right strands from the left
   locks: the fallen grey lock.
5. `gentle.py ... 0.6 1.0`: a gentler outer edge. `edge_locks.py`: lone edge strands made into locks.
6. `EDGE_CURL=1.45 crescent_lock.py ... lines12.json`: the left crescent.
7. `back_u.py ... 0.25 2.5`: the back U.
8. Render: `HAIR_HYBRID=1 HAIR_BAKED=1 LOCK_TIP_MM=1.1 LOCK_SHAPE=1.0 LOCK_FALLOFF_MM=6.5 LOCK_THRESH_MM=3 python3
   blender/hair/curtain/build.py guides-v46m.npz OUT --mode hair --views front,front34L,sideL,back,front34R`.

The intermediate guide files were deleted. `foundations-v/guides-v46m.npz` is the result to start from.
