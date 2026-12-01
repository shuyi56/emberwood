"""The raised roots of the natural part (part_lift.py --natural, PR #102) laid into another groom's root solve.

    python3 tools/hair/raised_roots.py NATHANG.pkl NATSTART.pkl OUT.npz      # take the solved roots out of the stage cache
    import raised_roots as RR; Xr, rep = RR.graft(Xr, n, roots, sg, sdf)    # in photo_waves.field2's root solve

John 2026-12-01: "swap to the ponytail branch with the new raised roots and rework from there", "ReUse the same solved
roots". The natural part's hang (part_lift.natural) holds each root to its styled place, fully over the first
NAT_SET_MM[0] (20 mm) and not at all past NAT_SET_MM[1] (45 mm): the parting and the lift live in that first stretch.
Those solved strands are reused as they are, not solved again: each root of the groom takes the shape of the NEAR nearest
solved root on its own side of the part (moved onto its own root), fully up to HELD_MM and blended into its own solved
strand by GONE_MM, the same set the hang used. Past GONE_MM the groom's own comb and volume stand.

MEASURED before the graft (top of the head, root z > 0.7, median height off the skin at 5/10/20/45 mm): the natural
part's solved roots 3.2/5.1/6.6/2.5 mm (shoulder length, unstyled, lying down by 45 mm), the wavy's own 3.3/5.2/10.0/12.5
mm (blow-dried, the photo's volume). So past the set the wavy's height is kept; only the part and the lift at the root
are taken.
"""
import os
import pickle
import sys

import numpy as np
from scipy.spatial import cKDTree

HH_MM = 219.0
MM = 1.0 / HH_MM
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'raised_roots.npz')
SEG_MM = 2.5                # the natural hang's step (part_lift.NAT_SEG_MM)
KEEP_MM = 110.0             # kept of each solved strand (past GONE_MM, so the blend has the strand's own course)
HELD_MM, GONE_MM = 35.0, 80.0   # the root set the hang used (WAVY_LIFT's set), full to here and gone by here
# The solve these roots come from: part_lift.natural with these in place of NAT_LIFT, NAT_SET_MM and NAT_SET_W. John
# 2026-12-01 "redo the roots very big curves from the roots and steep lift" over his photo (lift/reference-lift.jpg:
# 15 to 20 mm over the scalp beside the part, about 30 at the temple), tried on 132 strands first, picked "A" (B:
# 28 mm at 80 degrees, set 45 to 100, stood over the photo's crown)
WAVY_LIFT = dict(lift_mm=22.0, elev_deg=75.0, drop=0.0, drop_mm=(30.0, 90.0))
WAVY_SET_MM, WAVY_SET_W = (35.0, 80.0), 0.5
AXIS_X = 0.0                # the part's x (scalp_field.AXIS[0])
CLEAR_MM = 1.0              # no node nearer the skin than this
NEAR = 4                    # solved roots mixed for each root


def extract(hang, start, out):
    X = pickle.load(open(hang, 'rb'))[0]
    n = pickle.load(open(start, 'rb'))[1]
    k = int(KEEP_MM / SEG_MM) + 1
    np.savez_compressed(out, X=X[:, :k].astype(np.float32), n=np.minimum(n, k).astype(np.int32), seg_mm=np.float32(SEG_MM))
    return X.shape[0], k


def _sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def graft(Xr, n, roots, sg, sdf=None, path=DATA, sample=None):
    """Xr (m, N, 3) solved strands at step sg (HH) from roots (m, 3); n their node counts. Returns the grafted strands
    and a report. sample(sdf, pts) -> (distance, gradient) keeps nodes off the skin."""
    D = np.load(path)
    P, pn, ps = D['X'].astype(float), D['n'], float(D['seg_mm']) * MM
    side = [np.where(P[:, 0, 0] >= AXIS_X)[0], np.where(P[:, 0, 0] < AXIS_X)[0]]
    kd = [cKDTree(P[s, 0]) for s in side]
    Xg = Xr.copy()
    gap, ang = [], []
    N = Xr.shape[1]
    s = np.arange(N) * sg
    w = (1 - _sm(HELD_MM * MM, GONE_MM * MM, s))[:, None]
    tp = np.arange(P.shape[1]) * ps
    for k in range(len(Xr)):
        sd = int(roots[k, 0] < AXIS_X)
        dd, jj = kd[sd].query(roots[k], k=NEAR); jj = side[sd][jj]
        # (the NEAR nearest solved roots, by inverse distance: with the one nearest, neighbouring roots took different
        # solved shapes and the part read as a stitched seam, top view 2026-12-01)
        ww = 1.0 / np.maximum(dd, 1.5 * MM); ww = ww / ww.sum(); dd = dd[0]
        m = int(min(pn[jj].min(), P.shape[1]))
        Q = sum(w_ * (P[j, :m] - P[j, 0]) for w_, j in zip(ww, jj)) + roots[k]   # (the solved strands, moved onto this root)
        on = s <= tp[m - 1]
        Qs = np.c_[[np.interp(s[on], tp[:m], Q[:, c]) for c in range(3)]].T
        Xg[k, on] = w[on] * Qs + (1 - w[on]) * Xr[k, on]
        Xg[k, 0] = roots[k]
        gap.append(dd / MM)
        i30 = int(round(30 * MM / sg))
        a, b = Xr[k, i30] - Xr[k, 0], Qs[min(i30, len(Qs) - 1)] - roots[k]
        ang.append(np.degrees(np.arccos(np.clip(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12), -1, 1))))
    pushed = 0
    if sdf is not None and sample is not None:
        for _ in range(2):
            d, g = sample(sdf, Xg.reshape(-1, 3))
            g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
            push = np.maximum(CLEAR_MM * MM - d, 0)
            push = push.reshape(Xg.shape[:2]); push[:, 0] = 0
            pushed += int((push > 0).sum())
            Xg += (g * push.reshape(-1)[:, None]).reshape(Xg.shape)
    rep = dict(source=os.path.basename(path), strands=int(len(Xr)), solved=int(len(P)), held_mm=HELD_MM, gone_mm=GONE_MM,
               root_gap_mm_p50_p95=[round(float(v), 1) for v in np.percentile(gap, [50, 95])],
               turn_at_30mm_deg_p50_p90=[round(float(v), 0) for v in np.percentile(ang, [50, 90])], pushed_off_skin=pushed)
    if sdf is not None and sample is not None:
        H = sample(sdf, Xg.reshape(-1, 3))[0].reshape(Xg.shape[:2]) / MM
        top = roots[:, 2] > 0.7
        rep['off_skin_mm_top_at_5_10_20_45'] = [round(float(np.median(H[top, int(round(v * MM / sg))])), 1) for v in (5, 10, 20, 45)]
    return Xg, rep


if __name__ == '__main__':
    a = sys.argv[1:]
    os.makedirs(os.path.dirname(os.path.abspath(a[2])), exist_ok=True)
    print('%d strands, %d nodes kept' % extract(*a[:3]))
