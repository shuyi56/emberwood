"""Clump stage for a thick-waves settle: gather the solved locks into ribbons, then add a small fibre noise last.

Round 11 (John 2026-12-19, "too much noise ... it looks almost correct until the ends"; diagnosis in the shared folder
hair-rebuild/thick-waves/round11/ends-diagnosis.md). Production grooms layer variation in this order: guides,
interpolation, clumping with a clumpiness ramped from base to tip, then a small noise last that is correlated between
neighbours (Pixar, US7348973: "ramped linearly from the base clumpiness value to the tip clumpiness value", noise
applied after clumping; MetaHuman Groom Builder: clumps carry the curl; XGen Noise: Correlation). Real hair forms
these bundles by capillarity, sebum and product (elastocapillary coalescence, Bico et al., Nature 2004), and a brushed
set is smoothed into ribbons. The solve (barrel_set.py) carries only the set's per-section variation. The per-fibre
variation (diameter SD 11%, Cottington 1977; curvature along a hair, Lasisi 2016) is added here as texture inside a
ribbon, rising toward the weathered ends (lipids and tensile strength fall from root to tip: pubmed 18492187).

    python3 tools/hair/thick_waves/clumps.py SETTLE.npz SECTIONS.npy OUT.npz [--cache DIR]

Writes OUT.npz in the settle format (X in HH, P, seg, lock_radius) and OUT.json with the clump numbers.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import barrel_set as BS  # noqa: E402
import stage_cache as SC  # noqa: E402

RIBBON_MM = 13.5        # MEASURED: the photo's ribbons are 12-15 mm wide (round 1 measure sheet)
CLUMP_REF_MM = -100.0   # DRAFT: the height (mm from the shoulder) where locks are sorted into ribbons, in the waves
LEN_BAND_MM = 40.0      # DRAFT: locks in one ribbon differ in length by less than this
CLUMP_BASE = 0.0        # round 11b (John 2026-12-19 "the new waves are wrong"): 0.3 from the set start pulled the body's
                        # waves into narrow vertical ripples. The body is held in step by the weight below it; only the
                        # end, where that weight runs out, needs the ribbon to hold it
END_ZONE_MM = 90.0      # DERIVED: two bending lengths (45 mm, the solve's report) from the tip, where the tip angle climbs
                        # (round 11 ends sheet: from 44 to 68 deg over the last 50 mm); clumping and fibre noise act here only
CLUMP_TIP = 0.8         # DRAFT: clumpiness at the tip (the ramp's direction is the source's; the values are not)
CLUMP_LEAD_MM = 60.0    # DRAFT: clumpiness grows in over this arc above the set start, from 0 on the smooth top
FIBRE_MM = 0.8          # EXPERIMENTAL: fibre noise half amplitude at the set start, under a tenth of a ribbon
FIBRE_TIP = 2.0         # EXPERIMENTAL: the noise at the tip is this many times that (weathered ends frizz first)
FIBRE_LAM_MM = 35.0     # EXPERIMENTAL: the noise's wavelength along the hair (a third of the set's wave)
FIBRE_SHARED = 0.5      # EXPERIMENTAL: the share of the noise common to a ribbon (XGen Noise: Correlation)
STRAY_FRAC = 0.02       # EXPERIMENTAL: locks that stay out of their ribbon's tip, with twice the noise


def arcs(X):
    d = np.linalg.norm(np.diff(X, axis=1), axis=2)
    return np.concatenate([np.zeros((len(X), 1)), np.cumsum(d, 1)], 1)


def assign(X, g):
    """Each lock's ribbon: the locks of one section crossing CLUMP_REF_MM, gridded by RIBBON_MM across the sheet, and of
    one length band (the face frame is cut short to long, so a ribbon there takes locks cut alike: round 11 first pass
    pulled 140 mm framing locks 190 mm toward the tips of 600 mm ones)."""
    z = BS.SHOULDER_Z * BS.HH_MM + CLUMP_REF_MM
    Q = np.array([f[min(np.searchsorted(-f[:, 2], -z), len(f) - 1)] for f in X])
    cell = np.floor(Q[:, :2] / RIBBON_MM).astype(int)
    L = arcs(X)[:, -1]
    lb = np.where(g == 1, np.floor(L / LEN_BAND_MM), 0).astype(int)     # (the back and top are cut level)
    keys = (cell[:, 0] * 100003 + cell[:, 1] * 101 + g) * 1009 + lb
    _, lab = np.unique(keys, return_inverse=True)
    return lab


def clump(X, P, g):
    t0 = time.time()
    n, N, _ = X.shape
    lab = assign(X, g)
    A = arcs(X)
    L = A[:, -1]
    z_set = np.where(g == 1, BS.FRAME_SET_Z * BS.HH_MM, BS.SHOULDER_Z * BS.HH_MM + BS.SET_ABOVE_SHOULDER_MM)
    s_set = np.array([A[i, min(np.searchsorted(-X[i, :, 2], -z_set[i]), N - 1)] for i in range(n)])
    # arc from the tip: the cut is level, so a ribbon's locks end together and are matched from the tip up
    fromtip = L[:, None] - A
    keys = SC.point_keys(P)
    stray = SC.unit_hash(keys, 91) < STRAY_FRAC
    Y = X.copy()
    for c in np.unique(lab):
        m = np.where(lab == c)[0]
        if len(m) < 2:
            continue
        grid = np.linspace(0, L[m].min(), N)
        C = np.zeros((N, 3))
        for i in m:
            for k in range(3):
                C[:, k] += np.interp(grid, fromtip[i][::-1], X[i, ::-1, k])
        C /= len(m)
        for i in m:
            u = np.clip((A[i] - (L[i] - END_ZONE_MM)) / END_ZONE_MM, 0, 1)
            u = u * u * (3 - 2 * u)
            cl = CLUMP_BASE + (CLUMP_TIP - CLUMP_BASE) * u
            if stray[i]:
                cl = cl * (1 - u)                       # (a stray leaves its ribbon toward the tip)
            Ci = np.stack([np.interp(fromtip[i], grid, C[:, k]) for k in range(3)], 1)
            ok = fromtip[i] <= grid[-1]
            Y[i, ok] += cl[ok, None] * (Ci[ok] - X[i, ok])
    # fibre noise, last: two directions across the hair, part shared by the ribbon, rising to the tip
    T = np.gradient(Y, axis=1); T /= np.maximum(np.linalg.norm(T, axis=2, keepdims=True), 1e-9)
    side = np.cross(T, np.array([0.0, 0.0, 1.0])); side /= np.maximum(np.linalg.norm(side, axis=2, keepdims=True), 1e-9)
    deep = np.cross(T, side)
    ck = lab.astype(np.int64) * 7919 + 13
    out = Y.copy()
    for j, (dirn, salt) in enumerate(((side, 40), (deep, 50))):
        def wave(kk, sa):
            ph1, ph2 = 2 * np.pi * SC.unit_hash(kk, sa), 2 * np.pi * SC.unit_hash(kk, sa + 1)
            return (np.sin(2 * np.pi * A / FIBRE_LAM_MM + ph1[:, None])
                    + 0.5 * np.sin(2 * np.pi * A / (0.53 * FIBRE_LAM_MM) + ph2[:, None])) / 1.5
        w = FIBRE_SHARED * wave(ck, salt) + (1 - FIBRE_SHARED) * wave(keys, salt + 2)
        u = np.clip((A - (L - END_ZONE_MM)[:, None]) / END_ZONE_MM, 0, 1)
        amp = FIBRE_MM * FIBRE_TIP * u * np.where(stray, 2.0, 1.0)[:, None]
        out += (amp * w)[:, :, None] * dirn
    sizes = np.bincount(lab)
    rep = dict(ribbons=int(len(sizes)), locks_per_ribbon_median=float(np.median(sizes)),
               single_lock_ribbons=int((sizes == 1).sum()), strays=int(stray.sum()), seconds=round(time.time() - t0, 1))
    return out, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('settle'); ap.add_argument('sections'); ap.add_argument('out')
    ap.add_argument('--cache', default=None)
    a = ap.parse_args()
    d = np.load(a.settle)
    g = np.load(a.sections)
    X = d['X'] / BS.MM
    key = (SC.arr_key(X), SC.arr_key(g), SC.fn_key(clump), SC.fn_key(assign), RIBBON_MM, LEN_BAND_MM, CLUMP_REF_MM, CLUMP_BASE,
           CLUMP_TIP, END_ZONE_MM, FIBRE_MM, FIBRE_TIP, FIBRE_LAM_MM, FIBRE_SHARED, STRAY_FRAC)
    Y, rep = SC.cached(a.cache, 'clumps', key, lambda: clump(X, d['P'] / BS.MM, g))
    np.savez_compressed(a.out, X=Y * BS.MM, P=d['P'], seg=d['seg'], lock_radius=d['lock_radius'])
    json.dump(rep, open(os.path.splitext(a.out)[0] + '.json', 'w'), indent=1)
    print(json.dumps(rep))


if __name__ == '__main__':
    main()
