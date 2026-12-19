"""How the ends of a loose hang of locks sit: fanned, roped into clumps, or following the hair around them.

Why: John 2026-12-19 (thick waves, round 11): the waves read right "until the end"; drawn-in ribbons then pulled the
ends into pointed clumps ("tune so you can get rid of these clumps now", "get the proper gauge"). The criteria come from
the repo's own gauges and solvers, applied to every lock of a settle:

  spacing  each lock's median distance to its K_NB nearest locks by root (same part side), at the root, at mid-length and
           over the last END_MM (lock_cohesion.py's check: "gauge it with the neighbour spacing at the root, mid-length
           and tip"). tip / mid over FAN (1.4, lock_cohesion.FAN) is a fan; under ROPE is a rope or clump: neighbours
           pulled together at the tips that were apart above.
  angle    the angle between a lock's last END_MM and the flow of the other locks around it there (the inverse-square
           mean of the ALIGN_K nearest other locks' tangents within ALIGN_R_MM; layer_align.py's tip angle).
           Pass: p90 <= TIP_DEG (layer_align.TIP_DEG).
  comb     the curvature comb over the last COMB_MM: locks with a spike (a local peak over SPIKE x the lock's median
           curvature, layer_align.SPIKE) and nodes bent tighter than KINK_MM (layer_align.KINK_MM).
  stagger  how far each tip ends from its root neighbours' tips along its own direction (layer_align.py): a blunt line
           reads near 0. Reported, not passed: a one-length cut is meant to be blunt.

    python3 tools/gauges/hair/lock_ends.py SETTLE.npz [SECTIONS.npy] [--json OUT.json] [--group 0]

SETTLE.npz: X (locks, nodes, 3) in head heights (219 mm), as the thick-waves and curly-roots settles. SECTIONS.npy: a
group per lock; --group reads one group only (the thick waves' back is 0). The part side is the sign of the root's x
for locks rooted in front of the crown, none behind.
"""
import argparse
import json

import numpy as np
from scipy.spatial import cKDTree

MM = 1 / 219.0
K_NB = 4              # lock_cohesion.K_NB
FAN = 1.4             # lock_cohesion.FAN: more than this x the mid spacing at the tips is a fan
ROPE = 0.7            # DRAFT: under this x the mid spacing at the tips is a rope (neighbours pulled together)
END_MM = 20.0         # layer_align.END_MM
ALIGN_K = 8           # layer_align.ALIGN_K
ALIGN_R_MM = 20.0     # layer_align.ALIGN_R_MM
TIP_DEG = 15.0        # layer_align.TIP_DEG
COMB_MM = 30.0        # layer_align: the bends over the last 30 mm
SPIKE = 3.0           # layer_align.SPIKE
KINK_MM = 5.0         # layer_align.KINK_MM
MATCH = 'arc'         # neighbours compared at the same arc from the root (layers); --match index for the old reading


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def gauge(X, sel=None):
    """X (n, m, 3) in mm. sel: the locks read (all by default); the others still count as the flow around them."""
    n, m, _ = X.shape
    sel = np.arange(n) if sel is None else np.asarray(sel)
    S = np.concatenate([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=2), 1)], 1)
    L = S[:, -1]
    T = unit(np.gradient(X, axis=1))
    R = X[:, 0]
    side = np.where(R[:, 1] < np.median(R[:, 1]), np.sign(R[:, 0]), 0)
    d, nb = cKDTree(R).query(R, K_NB + 5)

    def at(i, s):
        return np.array([np.interp(s, S[i], X[i, :, k]) for k in range(3)])

    def gap(i, j, s):
        # MATCH 'arc': the neighbour's point at the same arc from the root (none past its end: a layer's short lock
        # is compared with the hair beside it, not with its long neighbour's tip); 'index': each at its own share of
        # its length (round 11-14 readings)
        if MATCH == 'arc':
            return np.linalg.norm(at(j, s) - at(i, s)) if s <= L[j] else np.nan
        return np.linalg.norm(at(j, s / L[i] * L[j]) - at(i, s))
    sp = {'root': [], 'mid': [], 'tip': []}
    for i in sel:
        js = [j for j in nb[i, 1:] if side[i] == 0 or side[j] == 0 or side[j] == side[i]][:K_NB]
        sp['root'].append(np.median([np.linalg.norm(R[j] - R[i]) for j in js]))
        sp['mid'].append(np.nanmedian([gap(i, j, 0.5 * L[i]) for j in js] + [np.nan]))
        sp['tip'].append(np.nanmedian([gap(i, j, L[i] - END_MM / 2) for j in js] + [np.nan]))
    sp = {k: np.array(v) for k, v in sp.items()}
    ok = ~np.isnan(sp['tip']) & ~np.isnan(sp['mid'])
    sp = {k: v[ok] if k != 'root' else v for k, v in sp.items()}
    ratio = sp['tip'] / np.maximum(sp['mid'], 1e-6)
    # the flow of the other locks around each end
    lock = np.repeat(np.arange(n), m)
    tree = cKDTree(X.reshape(-1, 3)); Tf = T.reshape(-1, 3)
    ang, spikes, kinks, stag = [], 0, 0, []
    for i in sel:
        e = S[i] >= L[i] - END_MM
        te = unit(T[i, e].mean(0))
        dd, jj = tree.query(X[i, e].mean(0), ALIGN_K * 6)
        keep = (lock[jj] != i) & (dd < ALIGN_R_MM)
        if keep.sum() >= 2:
            w = 1.0 / np.maximum(dd[keep], 0.5) ** 2
            f = unit((Tf[jj[keep]] * w[:, None]).sum(0))
            ang.append(float(np.degrees(np.arccos(np.clip(abs(te @ f), -1, 1)))))
        c = S[i] >= L[i] - COMB_MM
        k = np.linalg.norm(np.gradient(T[i], axis=0), axis=1) / np.maximum(np.gradient(S[i]), 1e-9)
        kc = k[c]
        med = max(np.median(k[S[i] > 6.0]), 1e-9)
        if len(kc) > 2:
            pk = (kc[1:-1] > kc[:-2]) & (kc[1:-1] >= kc[2:]) & (kc[1:-1] > SPIKE * med)
            spikes += int(pk.any())
        kinks += int((1.0 / np.maximum(kc, 1e-9) < KINK_MM).sum())
        js = [j for j in nb[i, 1:] if side[i] == 0 or side[j] == 0 or side[j] == side[i]][:3]
        stag.append(float(np.median([abs((X[j, -1] - X[i, -1]) @ te) for j in js])))
    ang = np.array(ang)
    pct = lambda v: [round(float(x), 1) for x in np.percentile(v, [50, 90])]
    G = dict(locks=int(len(sel)),
             spacing_mm_root_mid_tip=[round(float(np.median(sp[k])), 1) for k in ('root', 'mid', 'tip')],
             tip_over_mid_p10_p50_p90=[round(float(x), 2) for x in np.percentile(ratio, [10, 50, 90])],
             fanned_share=round(float((ratio > FAN).mean()), 3), roped_share=round(float((ratio < ROPE).mean()), 3),
             tip_angle_to_flow_deg_p50_p90=pct(ang), comb_spike_share=round(spikes / len(sel), 3), kinks=int(kinks),
             stagger_mm_p50_p90=pct(stag))
    G['pass'] = dict(angle=bool(G['tip_angle_to_flow_deg_p50_p90'][1] <= TIP_DEG),
                     no_fan=bool(G['fanned_share'] <= 0.1), no_rope=bool(G['roped_share'] <= 0.1), no_kinks=kinks == 0)
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('settle'); ap.add_argument('sections', nargs='?')
    ap.add_argument('--group', type=int, default=None); ap.add_argument('--json', default=None)
    ap.add_argument('--match', default='arc', choices=('arc', 'index'))
    a = ap.parse_args()
    global MATCH
    MATCH = a.match
    X = np.load(a.settle)['X'] / MM
    sel = None
    if a.sections and a.group is not None:
        sel = np.where(np.load(a.sections) == a.group)[0]
    G = gauge(X, sel)
    print(json.dumps(G))
    if a.json:
        json.dump(G, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
