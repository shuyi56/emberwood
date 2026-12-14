# Low pony with bangs: framing locks, side offset and even gather (techniques)

From the thread "Tuck ponytail side locks into hair" (rounds 34 to 63c, 2026-12-13/14, PR #129). Scripts:
`tools/hair/low_pony_bangs.py` (stages), `tools/hair/lpb_longlock/` (long locks, curve tool), the render
`tools/hair/lpb_blender_render.py`. Data: `/mnt/project-files/hair-rebuild/low-ponytail/bangs-rNN/`.

## 1. Show the lines before any render

John reads the field lines (`lpb_longlock/cfig.py`: front and side, one colour per interpolation group) and asks for
the render himself. Every change to guides gets a line sheet first; a render follows only on "render". A
see-through front plot hides what passes behind the jaw: draw a shaded mannequin with head-depth occlusion
(`mannequin_front2.py`) when depth matters.

## 2. Touch only the part named

Three rejections in this thread came from changing more than was asked (#532 reshaped the whole side for "hide the
ear"; #534 regrew every outer lock for "this outer lock"). Revert to the last accepted round and change only the
named locks (r40d: r38c plus the 6 outermost bangs a side regrown).

## 3. Shape a lock by turning points and an ease per segment

A lock's front-view path below the cheek is a list of turning points (height, |x|) with a generalized logistic ease
between each pair (Richards 1959: r(t) = (1 + e^(-k(t - t0)))^(-1/nu), normalised to 0..1). k sets how sharp the
turn is, nu skews it to one end, t0 moves its middle. It replaced Gaussian smoothing and amplitude scaling (r47-r53),
whose crests all repeated one rhythm. The **Lock curve tool** artifact (`lpb_longlock/curve-tool/`) edits the points
in 3D on the mannequin and exports the settings as JSON (`settings/*.json`).

## 4. Rebuild a curve, do not add the difference of two curves

r61 moved each strand by T(new ring) - T(old ring). The strands carried r54's own S, whose in-turn sat 4 mm higher
than the ring's, so the difference landed where the strand was mid-swing and left a notch at the jaw. Keep-out and
smoothing did not move it (it was not a collision). Fix: below the first key, set the strand to the ring's curve
plus its own offset from its side's mean (the spread), eased in over 10 mm. Same rule in the tool and in `r61.py`.

## 5. Offset one side in time, not in shape

For a slight asymmetry (John: "phase shift only the big curve", "slight offsets"), slide the points of one side's
locks down by phase * w(z): w eases in over 20 mm below the first key, is 1 over the big S, and eases out to the
last key (`r62.py`, 3 mm). The curve keeps its shape; the stretch is under 6 %. A uniform shift over every segment
(r59, 6 mm) moved the crest too; a warp that fades out over one short segment (r60) squeezed it.

## 6. Uneven gather: check the children, not the guides

The +x lock rendered wispy (#537 back view) while its guides matched the -x side's within 1 mm. The children did not:
238 against 194, |x| p5-p95 16 mm against 10 at z -10 mm. Uniform roots are drawn per root triangle, and the +x
scalp around those roots has sparser neighbouring guides (larger triangles), so more children with larger root
offsets, which Interpolate Hair Curves carries down the lock. Mirroring the guides (#538) changed nothing; scaling the
children's spread per height (#539) closed half the gap. Mirroring the accepted side's children with the same side
offset (`lock_mirror.json`, #540) matched them. Measure the children per label (`interp-*/lpb.npz` lab, the stage
files' P) before touching guides. The guide picks were asymmetric too ("outermost 6 by |x| at z 100" picked a
root at 22 mm on one side and 38 mm on the other); pick by mirrored roots.

## 7. Into the Face Creator

`WISP_CURVES=0 PONY_DEPTH=beer GUIDE_FRAC=0.25 BODY_SDF=DIR/sdf.pkl LIGHT_FLOOR=0.4 pony_creator_asset.py
DIR/interp-*/cut-*.npz DIR/tie.npz DIR/guides.npz CAPSRC OUT.json --cache C` (3 min, cached), then
`apply-hair-fidelity.py PAGE OUT.html ponytail=OUT.json --open ponytail=strands`. CAPSRC needs a scalp cap
(`wavy-photo/creator/asset-wavyFull.json`; the pony's latest asset has none). Headless shots: `OIT=0
SHOT_TIMEOUT=300000 creator_shots.cjs` (the coverage renderer times out in the software renderer at 28k strands;
the page draws it on a GPU once the camera is still for 180 ms).

## 8. Render queue habits

The queue caches on command and sha, so each render gets its own folder. Its serve loop stalled four times in this
thread: when a request waits over a minute on an idle queue, ask the queue thread to restart it.
