"""Quick filter: score every lock of a settle for tangles and knots, and cut the worst out of the hang.

John 2026-12-19: "do a quick filter and cut some of the most tangled lines and knots". A post-solve cleanup, as a
groomer removes stray guides: nothing is re-solved. Per lock (EXPERIMENTAL thresholds, from the round 12 settle):

  loop    the most the lock turns within LOOP_MM of arc (deg). A brushed wave of 103 mm at 6 mm half-amplitude turns
          about 40 deg in 60 mm (2 x atan(2 pi A / lambda)); a full loop is 360. Over LOOP_DEG is a knot.
  cross   the angle of the lock against the flow of the other locks around it (lock_ends.py's tip angle, taken along
          the whole lock past ROOT_SKIP_MM), p90 over the lock's nodes. Over CROSS_DEG crosses the hair around it.
  kink    nodes bent tighter than KINK_MM (layer_align.KINK_MM).

A lock is cut when any score passes its bound, worst first, at most MAX_CUT of the locks.

    python3 tools/hair/thick_waves/tangle_filter.py SETTLE.npz OUT.npz [--report OUT.json]
OUT.npz keeps the settle format with the cut locks removed, plus `kept` (the kept locks' indices).
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

MM = 1 / 219.0
LOOP_MM = 60.0
LOOP_DEG = 150.0       # EXPERIMENTAL: under half a loop in 60 mm is a tight wave crest; more is a knot
CROSS_DEG = 35.0       # EXPERIMENTAL: the wave itself swings about 20 deg off the mean flow
KINK_MM = 5.0          # layer_align.KINK_MM
ROOT_SKIP_MM = 30.0    # the root's turn off the scalp is not read
ALIGN_K, ALIGN_R_MM = 8, 20.0   # lock_ends / layer_align
MAX_CUT = 0.04         # EXPERIMENTAL: a quick filter, not a regroom


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def scores(X):
    n, m, _ = X.shape
    seg = np.linalg.norm(np.diff(X, axis=1), axis=2)
    S = np.concatenate([np.zeros((n, 1)), np.cumsum(seg, 1)], 1)
    T = unit(np.diff(X, axis=1))
    turn = np.degrees(np.arccos(np.clip((T[:, 1:] * T[:, :-1]).sum(2), -1, 1)))
    w = max(2, int(round(LOOP_MM / np.median(seg))))
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(turn, 1)], 1)
    loop = (cs[:, w:] - cs[:, :-w]).max(1) if cs.shape[1] > w else cs[:, -1]
    rad = np.median(seg) / np.maximum(np.radians(turn), 1e-9)
    kink = (rad < KINK_MM).sum(1)
    Tn = unit(np.gradient(X, axis=1)); lock = np.repeat(np.arange(n), m)
    tree = cKDTree(X.reshape(-1, 3)); Tf = Tn.reshape(-1, 3)
    cross = np.zeros(n)
    for i in range(n):
        idx = np.where(S[i] > ROOT_SKIP_MM)[0][::2]
        if len(idx) < 3:
            continue
        dd, jj = tree.query(X[i, idx], ALIGN_K * 4)
        keep = (lock[jj] != i) & (dd < ALIGN_R_MM)
        wgt = np.where(keep, 1.0 / np.maximum(dd, 0.5) ** 2, 0.0)
        f = unit((Tf[jj] * wgt[..., None]).sum(1))
        ok = keep.sum(1) >= 2
        a = np.degrees(np.arccos(np.clip(np.abs((Tn[i, idx] * f).sum(1)), -1, 1)))[ok]
        cross[i] = np.percentile(a, 90) if len(a) else 0.0
    return dict(loop=loop, cross=cross, kink=kink)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('settle'); ap.add_argument('out'); ap.add_argument('--report', default=None)
    a = ap.parse_args()
    d = np.load(a.settle)
    X = d['X'] / MM
    sc = scores(X)
    bad = np.maximum.reduce([sc['loop'] / LOOP_DEG, sc['cross'] / CROSS_DEG, (sc['kink'] > 0) * 1.01])
    order = np.argsort(-bad)
    cut = [i for i in order[:int(MAX_CUT * len(X))] if bad[i] > 1.0]
    kept = np.setdiff1d(np.arange(len(X)), cut)
    np.savez_compressed(a.out, X=d['X'][kept], P=d['P'][kept], seg=d['seg'], lock_radius=d['lock_radius'], kept=kept)
    rep = dict(locks=len(X), cut=len(cut), over_bound=int((bad > 1).sum()),
               loop_deg_p50_p99_max=[round(float(v), 0) for v in np.percentile(sc['loop'], [50, 99, 100])],
               cross_deg_p50_p99_max=[round(float(v), 0) for v in np.percentile(sc['cross'], [50, 99, 100])],
               kinked_locks=int((sc['kink'] > 0).sum()),
               cut_locks=[dict(i=int(i), loop=round(float(sc['loop'][i])), cross=round(float(sc['cross'][i])),
                               kink=int(sc['kink'][i])) for i in cut])
    print(json.dumps({k: v for k, v in rep.items() if k != 'cut_locks'}))
    if a.report:
        json.dump(rep, open(a.report, 'w'), indent=1)


if __name__ == '__main__':
    main()
