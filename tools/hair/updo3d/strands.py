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
COLUMN = 0.25                 # EXPERIMENTAL: how far the tied column stands out, as a share of the coil's depth
FREE_SMOOTH_MM = 15.0          # the smoothing's sd along a loose strand (a third of the bending length)
CHILDREN_FREE = 4             # drawn children per hung free strand (fringe, lock, wisps)


def coil_frame(bun):
    X = bun['X']
    T = U.unit(np.gradient(X, axis=0))
    n = U.unit(X - bun['Cb']); n = U.unit(n - T * (n * T).sum(1, keepdims=True))
    rdir = n
    mdir = np.cross(T, n)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))] * U.HH_MM
    return X, T, rdir, mdir, s


RIBBONS = 26                  # DERIVED: hair brushed back with the fingers gathers into ribbons a finger wide. Finger
                              # breadth about 16 mm (index finger, distal joint, adult women: anthropometric surveys
                              # give 15-17 mm; EXPERIMENTAL as the ribbon width); the cap's girth 90 mm from the tie
                              # is about 420 mm, so 420 / 16 = 26 ribbons, each an equal share of the hair
RIB_CLUMP = 0.45              # how far a hair is drawn to its ribbon's middle (the creator's clump profile is 0.55 at
                              # a free tip; held hair less: EXPERIMENTAL)
RIB_LIFT_MM = 1.0             # EXPERIMENTAL: a ribbon's height over its neighbours (sd), correlated along the ribbon
                              # (the grooming tools' noise "correlation": XGen Noise modifier, Autodesk docs)
STRAY_PCT = 0.02              # MEASURED on the reference: strays are 0.4 to 1.4% of the outline's area at the crown
                              # (side and back views), reaching 7 mm (p95), 8 mm (max). 2% of strands lifted
STRAY_MM = (2.0, 8.0)         # MEASURED: the strays' reach above the cap
                              # (the tools' "flyaway percent / strength": 3ds Max Hair and Fur, Autodesk docs)


def comb_cap(lines, psi, key):
    """The cap combed into finger-width ribbons, with a few strays lifted. lines [n, m, 3] root to tie; psi each
    hair's bearing round the tie (evenly spaced); key a fixed integer per hair for its random draws."""
    n, m, _ = lines.shape
    seg = np.linalg.norm(np.diff(lines, axis=1), axis=2) * U.HH_MM
    from_root = np.c_[np.zeros(n), np.cumsum(seg, 1)]
    to_tie = from_root[:, -1:] - from_root
    rib = np.minimum((np.argsort(np.argsort(psi)) * RIBBONS // n), RIBBONS - 1)
    ramp = np.clip(from_root / 25.0, 0, 1); ramp = ramp * ramp * (3 - 2 * ramp)       # nothing at the root
    fade = np.clip(to_tie / 20.0, 0, 1)                                              # gathered anyway at the tie
    out = lines.copy()
    bins = np.arange(0, to_tie.max() + 6.0, 6.0)
    rng = np.random.default_rng(31)
    for r_ in range(RIBBONS):
        g = np.flatnonzero(rib == r_)
        if len(g) < 3:
            continue
        P = lines[g].reshape(-1, 3); D = to_tie[g].ravel()
        b = np.clip(np.digitize(D, bins) - 1, 0, len(bins) - 2)
        cnt = np.bincount(b, minlength=len(bins) - 1).astype(float)
        cen = np.stack([np.bincount(b, weights=P[:, c], minlength=len(bins) - 1) for c in range(3)], 1) / np.maximum(cnt, 1)[:, None]
        ok = cnt >= 3
        if ok.sum() < 2:
            continue
        mid = 0.5 * (bins[:-1] + bins[1:])
        tgt = np.stack([np.interp(D, mid[ok], cen[ok, c]) for c in range(3)], 1)
        mv = (tgt - P) * RIB_CLUMP
        ln = np.linalg.norm(mv, axis=1, keepdims=True) * U.HH_MM
        mv = mv * np.minimum(1.0, 5.0 / np.maximum(ln, 1e-9))                         # never more than 5 mm (two routes
        w = (ramp[g] * fade[g]).reshape(-1, 1)                                        #  sharing a bearing stay apart)
        lift = rng.normal() * RIB_LIFT_MM * U.MM
        up = U.unit(P - SF.CENTRE)
        out[g] = (P + mv * w + up * (lift * w)).reshape(len(g), m, 3)
    # strays: a share of the hairs arches up off the cap over a stretch of its length
    u = SC.unit_hash(key, 7)
    stray = u < STRAY_PCT
    for i in np.flatnonzero(stray):
        h1, h2, h3 = SC.unit_hash(np.array([key[i]]), 8)[0], SC.unit_hash(np.array([key[i]]), 9)[0], SC.unit_hash(np.array([key[i]]), 10)[0]
        amp = (STRAY_MM[0] + (STRAY_MM[1] - STRAY_MM[0]) * h1) * U.MM
        L = from_root[i, -1]
        a0 = h2 * 0.5 * L; a1 = a0 + (0.3 + 0.4 * h3) * L
        x = np.clip((from_root[i] - a0) / max(a1 - a0, 1e-6), 0, 1)
        out[i] = out[i] + U.unit(out[i] - SF.CENTRE) * (amp * np.sin(np.pi * x) ** 2)[:, None]
    return out, stray


def grow(cap, bun, pl, seed=11):
    lines = cap['lines']
    G, axis = pl['G'], pl['axis']
    e1 = U.unit(np.array([0, 0, -1.0]) - axis * axis[2] * -1.0); e2 = np.cross(axis, e1)
    X, T, rdir, mdir, s = coil_frame(bun)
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
    lines, stray = comb_cap(lines, psi, key)
    c0 = X[0]
    out = []
    for i in range(n):
        L = lines[i]
        # coil part, sampled every STEP_MM, to this hair's own end
        s_end = s[-1] * endf[i]
        q = np.arange(0, s_end, STEP_MM)
        k = np.clip(np.searchsorted(s, q), 1, len(s) - 1)
        w = ((q - s[k - 1]) / np.maximum(s[k] - s[k - 1], 1e-9))[:, None]
        w1 = w[:, 0]
        ip = lambda v: v[k - 1] * (1 - w1) + v[k] * w1
        # a wide band is combed flat, not twisted: each hair keeps its place across the band (the reference's dome
        # shows clean circles round the axis). u through the band, v across it
        coil = U.bun_map(bun, ip(bun['Rr']), ip(bun['th']), ip(bun['ph']), ip(a_r), ip(b_r),
                         rho[i] * np.cos(psi[i]) * np.ones(len(q)), rho[i] * np.sin(psi[i]) * np.ones(len(q)))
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
    return out, stray


def children(paths, k=CHILDREN_FREE, spread_mm=1.6, seed=5):
    """Each hung strand drawn as k hairs: offsets across it growing from nothing at the root to spread_mm at the tip
    (the strands of a lock part a little toward their ends)."""
    rng = np.random.default_rng(seed)
    out = []
    from scipy.ndimage import gaussian_filter1d
    for p in paths:
        p = np.asarray(p, float); L = len(p)
        # a straight hair cannot hold a wave shorter than its bending length (about 45 mm, ranger-foundations.md 3):
        # the rod solve's short buckles (20 mm waves down the loose strands) are smoothed out over that length,
        # the root and the tip kept
        step = max(np.linalg.norm(np.diff(p, axis=0), axis=1).mean() * U.HH_MM, 1e-6)
        ps = gaussian_filter1d(p, FREE_SMOOTH_MM / step, axis=0, mode='nearest')
        wgt = np.minimum(np.arange(L), 6)[:, None] / 6.0
        p = p * (1 - wgt) + ps * wgt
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


SHADOW_BIAS = (1.0, 1.5, 6.0)  # texels of depth a hair's own layer is let off, plus this much of the first surface's
                               # depth step across a texel, capped (texels). Slope-scaled depth bias, the standard cure
                               # for shadow acne on a surface seen by the light at a slant (Williams 1978 shadow maps;
                               # every rasteriser's "slope-scaled depth bias"). render.py ranks the samples of one light
                               # texel by depth with no bias: on a smooth combed cap each texel holds one tilted
                               # layer, the deeper half of it was shadowed by the nearer half, and the cap showed
                               # rings a texel apart (John 2026-12-07, "strands are still wrong"; diag-s07)


def biased_shadow(P, texel, hairs_per_child, light=None):
    """render.deep_shadow with a slope-scaled depth bias."""
    import render as RD
    L = RD.unit(RD.LIGHT if light is None else light)
    up = np.array([0, 0, 1.0]) if abs(L[2]) < 0.95 else np.array([0, 1.0, 0]); r = RD.unit(np.cross(up, L)); u2 = np.cross(L, r)
    i = np.floor((P @ r) / texel).astype(np.int64); j = np.floor((P @ u2) / texel).astype(np.int64)
    ii = i - i.min(); jj = j - j.min()
    z = -(P @ L); zz = z - z.min(); span = zz.max() + 1.0
    key = ii * (jj.max() + 1) + jj
    comp = key * span + zz
    o = np.argsort(comp); cs_ = comp[o]
    cover = np.asarray(hairs_per_child, float) * np.ones(len(P)) * 80e-6 / (texel * SF.HH_MM / 1000)
    cs = np.r_[0, np.cumsum(cover[o])]
    shp = (ii.max() + 3, jj.max() + 3)
    m = np.full(shp[0] * shp[1], np.inf); np.minimum.at(m, (ii + 1) * shp[1] + (jj + 1), zz); m[np.isinf(m)] = np.nan
    z0 = m.reshape(shp); c = z0[1:-1, 1:-1]; g = np.zeros_like(c)
    for sl in (z0[2:, 1:-1], z0[:-2, 1:-1], z0[1:-1, 2:], z0[1:-1, :-2]):
        dd = np.abs(sl - c); dd[np.isnan(dd)] = 0; g = np.maximum(g, dd)
    bias = SHADOW_BIAS[0] * texel + SHADOW_BIAS[1] * np.minimum(g, SHADOW_BIAS[2] * texel)[ii, jj]
    lo = np.searchsorted(cs_, key * span, 'left')
    hi = np.searchsorted(cs_, np.maximum(comp - bias, key * span), 'left')
    return np.exp(-(cs[hi] - cs[lo]) * 0.6)


def fill_rows(P, N, copies=7):
    """The creator's face points lie in rows several pixels apart: points and normals filled in between each point and
    its nearest neighbour in the next row (a neighbour more than 45 deg off the point's own row)."""
    from scipy.spatial import cKDTree
    d, i = cKDTree(P).query(P, k=40)
    row = U.unit(P[i[:, 1]] - P)
    v = P[i[:, 1:]] - P[:, None, :]
    vn = np.linalg.norm(v, axis=2)
    cosr = np.abs((v * row[:, None, :]).sum(2)) / np.maximum(vn, 1e-12)
    dist = np.where(cosr < 0.7, vn, np.inf)
    j = dist.argmin(1); ok = np.isfinite(dist.min(1)) & (dist.min(1) < 0.06)
    Q = P[i[np.arange(len(P)), j + 1]]; QN = N[i[np.arange(len(P)), j + 1]]
    ts = (np.arange(copies) + 0.5) / copies
    Pn = np.concatenate([P[ok] + (Q[ok] - P[ok]) * t for t in ts])
    Nn = U.unit(np.concatenate([N[ok] + (QN[ok] - N[ok]) * t for t in ts]))
    return np.r_[P, Pn], np.r_[N, Nn]


def backdrop(cv, S, look):
    """The head and the body as clay under the hair, z-buffered splats. render.clay_backdrop draws the head from a
    radius map (no nose, no ears), the jaw from the export's bare points with sideways normals, and the mannequin's
    neck carried up to the mouth: at this framing the face read as stripes and blocks (rounds s06-s13). Here: the
    smooth skull, the creator's own face and ear points filled between their rows, the export's jaw and neck stub
    with its own normals, the mannequin below; faces turned away are culled so no far side shows through a gap."""
    import render as RD
    from scipy.spatial import cKDTree
    L = S['layers']
    cloud = S['cloud']; nrm = S['normals']
    low = cloud[:, 2] <= 0.12
    fp, fn = fill_rows(np.r_[L[1][0], cloud[low]], np.r_[L[1][1], nrm[low]])
    sk, skn = L[0][0], L[0][1]
    F = S['F']
    hairy = F['mask'][cKDTree(F['P']).query(sk)[1]] > 0.5
    tr = F['landmarks']['trichion']
    hairy &= ~((np.abs(sk[:, 0] - S['cap']['part_x']) < RD.PART_HALF_HH) & (sk[:, 1] < 0.25) & (sk[:, 2] > tr[2] - 0.01))
    Pb, Nb = RD.body_points(S['body'])
    kb = Pb[:, 2] < -0.10
    P = np.r_[sk, fp, Pb[kb]]; N = np.r_[skn, fn, Nb[kb]]
    good = np.isfinite(N).all(1) & (np.linalg.norm(N, axis=1) > 0.5)        # (a few export normals are zero: they drew black)
    hairy = np.r_[hairy, np.zeros(len(P) - len(hairy), bool)][good]; P, N = P[good], N[good]
    i, j, z, ok = cv.project(P)
    ok &= (N @ cv.fwd) < 0.25
    sh = 0.25 + 0.75 * np.clip(N @ RD.unit(RD.LIGHT), 0, 1)
    clay = np.array([0.72, 0.70, 0.68]) * (1.45 if look != 'warden' else 1.0)
    if look == 'warden':
        clay = (np.array([0xef, 0xcf, 0xb9]) / 255.0) ** 2.2
    root = (np.array(RD.FILL_SRGB) / 255.0) ** 2.2 * RD.SCALP_SHADE
    c = np.where(hairy[:, None], root, clay) * sh[:, None]
    zb = np.full((cv.H, cv.W), np.inf)
    col = np.ones((cv.H, cv.W, 3)) * (np.array([0.52, 0.49, 0.49]) ** 2.2 if look != 'warden' else np.array([0.93, 0.93, 0.95]))
    offs = [(di, dj) for di in (-2, -1, 0, 1, 2) for dj in (-2, -1, 0, 1, 2)]
    for di, dj in offs:
        ii, jj = np.clip(i + di, 0, cv.W - 1), np.clip(j + dj, 0, cv.H - 1)
        np.minimum.at(zb, (jj[ok], ii[ok]), z[ok])
    for di, dj in offs:
        ii, jj = np.clip(i + di, 0, cv.W - 1), np.clip(j + dj, 0, cv.H - 1)
        win = ok & (z <= zb[jj, ii] + 1e-9)
        col[jj[win], ii[win]] = np.clip(c[win], 0, 1)
    return col, zb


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
    body_paths, stray = SC.cached(cache, 'strands_body', [SC.fn_key(grow), SC.fn_key(comb_cap), SC.fn_key(coil_frame), SC.fn_key(U.bun_map),
                                                         SC.arr_key(S['cap']['lines'], S['bun']['X'], S['bun']['a'], S['bun']['b'])],
                                  lambda: grow(S['cap'], S['bun'], S['pl']))
    free = SC.cached(cache, 'strands_free', [SC.fn_key(children), SC.arr_key(*S['fringe'], *S['locks'], *S['wisps'])],
                     lambda: children(list(S['fringe']) + list(S['locks']) + list(S['wisps'])))
    import render as RD
    RD.HEAD_CLOUD = S['cloud']; RD.SCALP_F = S['F']; RD.deep_shadow = biased_shadow
    # two looks. 'ref' (default): the reference's own, to compare like with like -- white clay skin, near-black hair,
    # grey ground (the reference's viewer). 'warden': the character's tones from the creator
    look = os.environ.get('STRAND_LOOK', 'ref')
    if look == 'warden':
        RD.FILL_SRGB = (0x36, 0x25, 0x1c); RD.SKIN_SRGB = (0xef, 0xcf, 0xb9)
    else:
        RD.FILL_SRGB = (0x24, 0x22, 0x22); RD.SKIN_SRGB = None
        RD.CE, RD.CP = 8.0, 0.0           # black hair: eumelanin about 8, no pheomelanin (PBRT 4 hair model's table)
    hpc_body = U.N_HAIRS * (1 - U.LEFT_OUT) / len(body_paths)
    n_free = len(free)
    hpc_free = U.N_HAIRS * U.LEFT_OUT / max(n_free, 1)
    paths = pad(body_paths + [np.asarray(p) for p in free])
    hpc = np.r_[np.where(stray, 1.0, hpc_body), np.full(n_free, hpc_free)]      # a stray is one hair
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'strands.npz'), paths=paths.astype(np.float32), hpc=hpc)
    from PIL import Image
    views = U.QUICK if a.quick else tuple(U.VIEWS)
    import time
    t0 = time.time()
    for mode in os.environ.get('STRAND_MODES', 'clay,full').split(','):
        for v in views:
            cv = RD.Canvas(a.size, U.VIEWS[v], box=(-0.75, 0.75, -0.55, 1.2))
            bg, zb = backdrop(cv, S, look)
            img = RD.render_hair(cv, paths, mode, bg, zb, hpc)
            Image.fromarray((RD.to_srgb(img) * 255).astype(np.uint8)).save(os.path.join(a.out, 'strands-%s-%s.png' % (mode, v)))
    rep = dict(strands=len(paths), body=len(body_paths), free=n_free, hairs_per_strand=round(hpc_body, 1),
               twist_turns_per_100mm=None, render_s=round(time.time() - t0, 1), stages=SC.report())
    json.dump(rep, open(os.path.join(a.out, 'strands.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
