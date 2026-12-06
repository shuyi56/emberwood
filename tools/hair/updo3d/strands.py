"""Strands grown into the approved-shape blockout: every hair from its root along its cap line to the tie, then twisted
into the tail and wound with it round the coil, ending where its own length runs out; the fringe, the left lock and
the wisps from their hung paths. Rendered with render.py's fibre shading (clay and full) from the reference's cameras.

    python3 tools/hair/updo3d/strands.py HEAD RATIOS REF_VIEWS OUT [--quick] [--cache DIR] [--size 600]

The tail is a twisted rope wound flat: a hair's place across the rope (its bearing round the tie, its depth in the
bundle) turns round the rope's middle line as the twist runs, so the hairs lie on helices round the ribbon.
  - Helix geometry: at radius r a fibre of a rope twisted T turns per length leans tan(theta) = 2 pi r T from the axis
    (yarn mechanics, e.g. arXiv 2110.04206 "twist-controlled force amplification", the reduced pitch p = 1/(2 pi T)).
  - TWIST_DEG, the surface helix angle of a hand-twisted tail: EXPERIMENTAL 30 deg, inside the 20 to 35 deg usually
    quoted for twisted yarns; not measured on hair.
  - Each hair's tail length: the derived tail length L (bun_form) times a spread, so the ends are staggered through the
    last part of the coil and the tuck, as uneven ends are (EXPERIMENTAL spread 0.75 to 1.0).
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import updo3d as U  # noqa: E402
import stage_cache as SC  # noqa: E402
import scalp_field as SF  # noqa: E402

TWIST_DEG = 30.0
END_SPREAD = (0.75, 1.0)
STEP_MM = 2.5
COLUMN = 0.85                 # EXPERIMENTAL: how far the tied column stands out, as a share of the coil's depth
CHILDREN_FREE = 4             # drawn children per hung free strand (fringe, lock, wisps)


def coil_frame(bun):
    X = bun['X']
    T = U.unit(np.gradient(X, axis=0))
    rdir = U.unit(np.cross(T, bun['axis']))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))] * U.HH_MM
    return X, T, rdir, s


def grow(cap, bun, pl, seed=11):
    lines = cap['lines']
    G, axis, e1, e2 = pl['G'], bun['axis'], bun['e1'], bun['e2']
    X, T, rdir, s = coil_frame(bun)
    a_r, b_r = bun['a'], bun['b']
    r_rope = math.sqrt(bun['info']['a'] * bun['info']['b'])          # the rope's radius before it flattens
    twist = math.tan(math.radians(TWIST_DEG)) / (2 * math.pi * r_rope)   # turns per mm
    n = len(lines)
    key = SC.point_keys(cap['roots'])
    rho = np.sqrt(SC.unit_hash(key, 1)) * 0.92                       # depth in the bundle (even over the section)
    endf = END_SPREAD[0] + (END_SPREAD[1] - END_SPREAD[0]) * SC.unit_hash(key, 2)
    # bearing: where the hair comes into the tie, round the tie's axis (keeps the order round the bundle)
    d = lines[:, -1] - lines[:, -6]
    psi = np.arctan2(d @ e2, d @ e1)
    # the hairs fill the tied bundle evenly: keep each hair's ORDER round the tie (its bearing) but space the bearings
    # evenly (ponytail recipe step 7: a line keeps its bearing order, the density across the tie stays continuous).
    # Raw bearings bunch where most hair arrives (from above), and a twisted rope with its hairs bunched on one side
    # turned the coil's section into a rotating slab: the bun read as a pinched bow from the side (section cuts, s03)
    psi = psi.min() + 2 * math.pi * np.argsort(np.argsort(psi)) / len(psi)
    # the bridge from the tie to the coil's start: the tail leaves the tie along the axis, then turns into the coil
    c0 = X[0]
    out = []
    for i in range(n):
        L = lines[i]
        # coil part, sampled every STEP_MM, to this hair's own end
        s_end = s[-1] * endf[i]
        q = np.arange(0, s_end, STEP_MM)
        k = np.clip(np.searchsorted(s, q), 1, len(s) - 1)
        w = ((q - s[k - 1]) / np.maximum(s[k] - s[k - 1], 1e-9))[:, None]
        Xc = X[k - 1] * (1 - w) + X[k] * w
        Rd = U.unit(rdir[k - 1] * (1 - w) + rdir[k] * w)
        aa = a_r[k - 1] * (1 - w[:, 0]) + a_r[k] * w[:, 0]
        bb = b_r[k - 1] * (1 - w[:, 0]) + b_r[k] * w[:, 0]
        ph = psi[i] + 2 * math.pi * twist * q
        off = (Rd * (rho[i] * aa * np.cos(ph))[:, None] + axis[None] * (rho[i] * bb * np.sin(ph))[:, None]) * U.MM
        coil = Xc + off
        # the tail leaves the tie as a round twisted bundle (radius r_tie) standing out along the axis to the coil's
        # back face, which fills the coil's middle, then folds over into the first turn
        r_tie = bun['info']['r_tie']
        Dc = COLUMN * 2 * bun['info']['b']
        zc = np.arange(0, Dc, STEP_MM)
        phc = psi[i] - 2 * math.pi * twist * (Dc - zc)            # the same twist, run back to the tie
        col = G[None] + axis[None] * zc[:, None] * U.MM + (np.outer(np.cos(phc), e1) + np.outer(np.sin(phc), e2)) * (rho[i] * r_tie * U.MM)
        t = np.linspace(0, 1, 8)[1:, None]
        p0, p2 = L[-1], col[0]
        br0 = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * (0.5 * (p0 + p2)) + t ** 2 * p2
        p0, p2 = col[-1], coil[0]
        p1 = p0 + (p2 - p0) * 0.5 + axis * 0.004
        br1 = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
        br = np.r_[br0, col, br1]
        out.append(np.r_[L, br, coil])
    return out


def children(paths, k=CHILDREN_FREE, spread_mm=1.6, seed=5):
    """Each hung strand drawn as k hairs: offsets across it growing from nothing at the root to spread_mm at the tip
    (the strands of a lock part a little toward their ends)."""
    rng = np.random.default_rng(seed)
    out = []
    for p in paths:
        p = np.asarray(p); L = len(p)
        T = U.unit(np.gradient(p, axis=0))
        a = U.unit(np.cross(T, [0.3, 0.1, 1.0])); b = np.cross(T, a)
        u = (np.arange(L) / max(L - 1, 1))[:, None]
        for _ in range(k):
            o = rng.normal(size=2) * spread_mm * U.MM
            out.append(p + u * (a * o[0] + b * o[1]))
    return out


def pad(paths, m=None):
    """Every path resampled to the same number of points by arc length (render.py wants one array; padding a short
    path with its last point gave zero-length segments, NaN tangents and black splotches)."""
    m = m or max(len(p) for p in paths)
    A = np.zeros((len(paths), m, 3))
    for i, p in enumerate(paths):
        p = np.asarray(p, float)
        keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9]
        p = p[keep]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = np.linspace(0, s[-1], m)
        A[i] = np.c_[[np.interp(t, s, p[:, c]) for c in range(3)]].T
    return A


def main():
    import argparse
    import gzip
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('ratios'); ap.add_argument('refviews'); ap.add_argument('out')
    ap.add_argument('--quick', action='store_true'); ap.add_argument('--cache', default=None)
    ap.add_argument('--size', type=int, default=600)
    a = ap.parse_args()
    os.environ['UPDO_STAGES_ONLY'] = '1'
    sys.argv = [sys.argv[0], a.head, a.ratios, a.refviews, a.out, '--cache', a.cache or os.path.join(a.out, 'cache')]
    U.main()
    S = U.LAST
    cache = S['cache']
    body_paths = SC.cached(cache, 'strands_body', [SC.fn_key(grow), SC.arr_key(S['cap']['lines'], S['bun']['X'])],
                           lambda: grow(S['cap'], S['bun'], S['pl']))
    free = SC.cached(cache, 'strands_free', [SC.fn_key(children), SC.arr_key(*S['fringe'], *S['locks'], *S['wisps'])],
                     lambda: children(list(S['fringe']) + list(S['locks']) + list(S['wisps'])))
    import render as RD
    RD.HEAD_CLOUD = S['cloud']; RD.SCALP_F = S['F']
    RD.FILL_SRGB = (0x36, 0x25, 0x1c)        # the Warden's hairTone in the creator
    hpc_body = U.N_HAIRS * (1 - U.LEFT_OUT) / len(body_paths)
    n_free = len(free)
    hpc_free = U.N_HAIRS * U.LEFT_OUT / max(n_free, 1)
    paths = pad(body_paths + [np.asarray(p) for p in free])
    hpc = np.r_[np.full(len(body_paths), hpc_body), np.full(n_free, hpc_free)]
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'strands.npz'), paths=paths.astype(np.float32), hpc=hpc)
    from PIL import Image
    views = U.QUICK if a.quick else tuple(U.VIEWS)
    import time
    t0 = time.time()
    for mode in ('clay', 'full'):
        for v in views:
            cv = RD.Canvas(a.size, U.VIEWS[v], box=(-0.75, 0.75, -0.55, 1.2))
            bg, zb = RD.clay_backdrop(cv, S['surf'], S['body'], mode)
            img = RD.render_hair(cv, paths, mode, bg, zb, hpc)
            Image.fromarray((RD.to_srgb(img) * 255).astype(np.uint8)).save(os.path.join(a.out, 'strands-%s-%s.png' % (mode, v)))
    rep = dict(strands=len(paths), body=len(body_paths), free=n_free, hairs_per_strand=round(hpc_body, 1),
               twist_turns_per_100mm=None, render_s=round(time.time() - t0, 1), stages=SC.report())
    json.dump(rep, open(os.path.join(a.out, 'strands.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
