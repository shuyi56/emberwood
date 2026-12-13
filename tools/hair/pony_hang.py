"""Hang a low ponytail's tail with our cheap rod solver (hang_rods.py), not Blender.

John 2026-12-13: "do it with our cheap solver we built a while ago for free hang first". Blender's Hair Dynamics hung
the tail as a 31 mm rod standing off the back: every tail strand left the band parallel, and Hair Dynamics has no
hair-on-hair contact, so nothing spread them. hang_rods.py (PR #99) has the contact Blender lacks: the hair's fill of
space is held under a rest fill, so a bundle swells below its tie as real hair does (Goldstein, Warren & Ball 2012,
"Shape of a ponytail and the statistical physics of hair fiber bundles", PRL 108: the swell is the fibres' own
repulsion against the tie and gravity).

The head stays as drawn (low_pony.py's lines up to each strand's 'hold' length: the brushed head) and is a fixed fill
the tail lies on. The tail is each strand's remaining length, a rod pinned at the band (its last two held points: the
place and the direction the tie gives it), hung under gravity against the head, the neck and the back.

    python3 tools/hair/pony_hang.py LINES HEADMESH BODY OUT [--every K] [--fill F] [--cache DIR]

  LINES     low_pony.py's pony-lines.npz (P, n, hold)
  HEADMESH  the Blender head (hair-rebuild/curtain-bangs/headmesh.json.gz), BODY its body.npz
  --every   quick mode: every K-th strand, each standing for K times the hairs (the fill is the same)
  --fill    the rest fill (hair volume per volume): DRAFT, calibrated against the photo's measured tail width

Out: settled.npz (X, n, X0 in the Blender settle's layout, head and tail joined), hang.json, hang.png (side, back,
top), tail-sections.png (cuts of the tail at 0, 25, 50, 100, 150 mm below the band: its width and depth).
Stages cached (stage_cache): bodysdf (the head and body field; never changes), tails (the start), hang (the solve).
"""
import argparse
import gzip
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'solvers', 'hair'))
import stage_cache as SC  # noqa: E402
import hang_rods as HR  # noqa: E402

M_PER_HH = 0.219
MM = 1.0 / 219.0
TOTAL_HAIRS = 90826            # the standard profile's hair count (docs/hair/standard-profile.md)
SEG_MM = 2.5                   # root_solve.FREE['seg_mm']
VOXEL_MM = 1.5                 # the body field (root_solve.SOLVE's head field is 1.5 mm)
# the solve: root_solve.FREE's settings (the free hang of the photo hair), the rest fill calibrated below
HANG = dict(passes=4000, gravity=0.05, bend=0.6, bend_tip=0.1, clear_mm=1.5, friction=0.6, fill_voxel_mm=4.0)
# The photo (docs/hair/low-ponytail.md, "the photo"): the bundle 0.15 head wide at the tie and 0.37 head wide 0.25 head
# below it. FILL_REST is set so the hung tail matches that width (hang_rods.py's own doc: 0.03 lays a 26 mm rope, 0.016
# a 65 mm section; the fill is calibrated to the photo per style, as photo_waves did against 0.62 head). Quick runs
# (every 8th strand, 2000 to 4000 passes), width 55 mm below the band: 0.016 -> 0.66 head, 0.05 -> 0.41, 0.06 -> 0.38,
# 0.12 -> 0.27; the photo 0.37. DRAFT, calibrated.
FILL_REST = 0.06
PHOTO_W_HH = (0.15, 0.37, 0.25)     # width at the tie, width, at this depth below the tie (head heights)
BOX = ((-0.50131, -0.35, -1.00077), (0.5, 1.0, 0.8))   # the field's box (HH): the back of the head, the neck, the upper back
# (the corner off the round numbers: a grid column exactly on the mirror plane x = 0 or on a row of quad edges counted
# its crossings twice or not at all, and the parity left the body hollow)


def load_meshes(headmesh, body):
    d = json.load(gzip.open(headmesh))
    parts = [(np.array(o['p'], float).reshape(-1, 3), np.array(o['f'], int).reshape(-1, 3)) for o in d['parts']]
    B = np.load(body)
    V = B['body_v'] / M_PER_HH; F = B['body_f']
    T = np.r_[F[:, [0, 1, 2]], F[:, [0, 2, 3]]]
    return [parts[0], (V, T)]


def parity_mask(V, T, lo, shape, vox):
    """Inside by ray parity along y (front to back): the body's holes (neck, arms, waist) face up, down and sideways,
    so a y ray never passes through one."""
    A, Bv, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    cnt = np.zeros(shape, np.int32)
    xz = lambda P: np.c_[P[:, 0], P[:, 2]]
    a, b, c = xz(A), xz(Bv), xz(C)
    mn = np.floor((np.minimum(np.minimum(a, b), c) - [lo[0], lo[2]]) / vox).astype(int)
    mx = np.floor((np.maximum(np.maximum(a, b), c) - [lo[0], lo[2]]) / vox).astype(int)
    K = int(max((mx - mn).max(), 0)) + 1
    for di in range(K):
        for dk in range(K):
            ix = mn[:, 0] + 1 + di; iz = mn[:, 1] + 1 + dk
            ok = (ix <= mx[:, 0]) & (iz <= mx[:, 1]) & (ix >= 0) & (iz >= 0) & (ix < shape[0]) & (iz < shape[2])
            if not ok.any():
                continue
            p = np.c_[lo[0] + ix * vox, lo[2] + iz * vox][ok]
            aa, bb, cc = a[ok], b[ok], c[ok]
            v0, v1, v2 = bb - aa, cc - aa, p - aa
            den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            good = np.abs(den) > 1e-14
            den = np.where(good, den, 1.0)
            u = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
            w = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
            hit = good & (u >= 0) & (w >= 0) & (u + w < 1)       # (half-open: a column through a shared edge counts once)
            y = (A[ok, 1] + u * (Bv[ok, 1] - A[ok, 1]) + w * (C[ok, 1] - A[ok, 1]))[hit]
            iy = np.clip(np.ceil((y - lo[1]) / vox).astype(int), 0, shape[1] - 1)
            np.add.at(cnt, (ix[ok][hit], iy, iz[ok][hit]), 1)
    return (np.cumsum(cnt, axis=1) % 2).astype(bool)


def stage_field(meshes):
    from scipy import ndimage as ndi
    vox = VOXEL_MM * MM
    lo = np.array(BOX[0]); hi = np.array(BOX[1])
    shape = tuple((((hi - lo) / vox).astype(int) + 1).tolist())
    m = np.zeros(shape, bool)
    for V, T in meshes:
        m |= parity_mask(V, T, lo, shape, vox)
    d = (ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)) * vox
    d = ndi.gaussian_filter(d - np.sign(d) * 0.5 * vox, 0.7)
    return dict(d=d.astype(np.float32), lo=lo, voxel=float(vox))


def _arc(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def stage_tails(P, n, hold, idx):
    """Each chosen strand's tail at SEG_MM steps: node 0 one step before its hold length, node 1 at it (the band: the
    place and the direction the tie pins), then the drawn tail to the strand's end. And the held heads of ALL strands
    (the fixed fill the tail lies on)."""
    o = np.r_[0, np.cumsum(n)]
    sg = SEG_MM * MM
    tails, heads = [], []
    for i in range(len(n)):
        p = P[o[i]:o[i + 1]]; s = _arc(p)
        h = min(hold[i], s[-1])
        if i in idx:
            t = np.arange(h - sg, s[-1] + 1e-9, sg)
            tails.append(np.c_[[np.interp(t, s, p[:, c]) for c in range(3)]].T)
        heads.append(p[s <= h - sg])
    N = max(len(q) for q in tails)
    X0 = np.full((len(tails), N, 3), np.nan); nn = np.array([len(q) for q in tails])
    for k, q in enumerate(tails):
        X0[k, :len(q)] = q; X0[k, len(q):] = q[-1]
    return X0, nn, heads


def under_fill(heads, hairs_per):
    pts, vol = [], []
    for q in heads:
        if len(q) < 2:
            continue
        sl = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1)] / MM
        pts.append(q); vol.append(hairs_per * HR.HAIR_AREA_MM2 * sl)
    pts = np.concatenate(pts); vol = np.concatenate(vol)
    lo = np.array(BOX[0]) + 0.02; hi = np.array(BOX[1]) - 0.02
    ok = np.all((pts > lo) & (pts < hi), axis=1)        # (outside the box the fill's grid would pile it at the edge)
    return pts[ok], vol[ok]


def tail_cuts(X, n, band, axis):
    """Cuts across the tail at depths below the band along gravity: width (x) and depth (front to back), mm."""
    out = {}
    pts = np.concatenate([X[k, 1:n[k]] for k in range(len(n))])
    for dmm in (0, 25, 55, 100, 150, 200):
        z = band[2] - dmm * MM
        m = np.abs(pts[:, 2] - z) < 1.5 * MM
        if m.sum() < 8:
            continue
        q = pts[m]
        w = np.percentile(q[:, 0], 98) - np.percentile(q[:, 0], 2)
        dpt = np.percentile(q[:, 1], 98) - np.percentile(q[:, 1], 2)
        out[dmm] = dict(points=int(m.sum()), width_mm=round(float(w) / MM, 1), depth_mm=round(float(dpt) / MM, 1),
                        width_hh=round(float(w), 3), q=q)
    return out


def sheets(X, X0, n, heads, cuts, sdf, out, every):
    import matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(18, 7))
    H = [h for h in heads[::max(1, 8 // every)] if len(h) > 1]
    for a, (i, j), t in zip(ax, [(1, 2), (0, 2), (0, 1)], ['side (y back, z up)', 'back (x, z)', 'top (x, y)']):
        for h in H:
            a.plot(h[:, i], h[:, j], c='0.75', lw=.3)
        for k in range(0, len(n), max(1, 4 // every)):
            a.plot(X0[k, :n[k], i], X0[k, :n[k], j], c='#e0b0b0', lw=.3)
            a.plot(X[k, :n[k], i], X[k, :n[k], j], c='C0', lw=.35)
        a.set_aspect('equal'); a.set_title(t + ': head grey, tail drawn pink, hung blue')
    # the back of the neck and body: the field's zero contour on the midline (side view)
    ix = int(round((0 - sdf['lo'][0]) / sdf['voxel']))
    ys = sdf['lo'][1] + np.arange(sdf['d'].shape[1]) * sdf['voxel']; zs = sdf['lo'][2] + np.arange(sdf['d'].shape[2]) * sdf['voxel']
    ax[0].contour(ys, zs, sdf['d'][ix].T, [0], colors='k', linewidths=.8)
    plt.tight_layout(); plt.savefig(os.path.join(out, 'hang.png'), dpi=80); plt.close()
    ks = sorted(cuts)
    fig, ax = plt.subplots(1, len(ks), figsize=(3.4 * len(ks), 3.6))
    for a, k in zip(np.atleast_1d(ax), ks):
        c = cuts[k]; a.scatter(c['q'][:, 0] / MM, c['q'][:, 1] / MM, s=1)
        a.set_aspect('equal'); a.set_xlim(-70, 70)
        a.set_title('%d mm below band\nw %.0f  d %.0f mm' % (k, c['width_mm'], c['depth_mm']), fontsize=9)
        a.set_xlabel('x mm'); a.set_ylabel('y mm (back)')
    plt.tight_layout(); plt.savefig(os.path.join(out, 'tail-sections.png'), dpi=80); plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('lines'); ap.add_argument('headmesh'); ap.add_argument('body'); ap.add_argument('out')
    ap.add_argument('--every', type=int, default=1); ap.add_argument('--fill', type=float, default=FILL_REST)
    ap.add_argument('--passes', type=int, default=HANG['passes'])
    ap.add_argument('--cache', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'cache')
    st = {}; t0 = time.time()
    L = np.load(a.lines); P, n, hold = L['P'], L['n'], L['hold']
    src = SC.src_key(open(__file__).read())
    meshes = load_meshes(a.headmesh, a.body)
    sdf = SC.cached(cache, 'bodysdf', (SC.arr_key(*[x for m in meshes for x in m]), VOXEL_MM, BOX,
                                       SC.src_key('def parity_mask' + open(__file__).read().split('def parity_mask')[1].split('def _arc')[0])),
                    lambda: stage_field(meshes), keep=1)
    st['bodysdf'] = round(time.time() - t0, 1); t1 = time.time()
    idx = set(range(0, len(n), a.every))
    X0, nn, heads = SC.cached(cache, 'tails', (SC.arr_key(P, n, hold), a.every, SEG_MM),
                              lambda: stage_tails(P, n, hold, idx), keep=4)
    st['tails'] = round(time.time() - t1, 1); t1 = time.time()
    hp = TOTAL_HAIRS / len(n)
    under = under_fill(heads, hp)
    hairs = np.full(len(nn), hp * a.every)
    kw = dict(HANG); kw['passes'] = a.passes
    key = (SC.arr_key(X0, nn, hairs, under[0], under[1]), sorted(kw.items()), a.fill, SC.src_key(open(HR.__file__).read()),
           sdf['d'].shape, float(sdf['d'].sum()))
    X, rep = SC.cached(cache, 'hang', key, lambda: HR.solve(
        X0, nn, sdf, SEG_MM * MM, hairs=hairs, under=under, passes=kw['passes'], gravity=kw['gravity'], bend=kw['bend'],
        bend_tip=kw['bend_tip'], clear=kw['clear_mm'] * MM, friction=kw['friction'], fill_rest=a.fill,
        fill_voxel=kw['fill_voxel_mm'] * MM, mm=MM), keep=8)
    st['hang'] = round(time.time() - t1, 1)
    band = np.mean(X0[:, 1], axis=0); axis = np.mean(X0[:, 2] - X0[:, 1], axis=0); axis /= np.linalg.norm(axis)
    cuts = tail_cuts(X, nn, band, axis)
    sheets(X, X0, nn, heads, cuts, sdf, a.out, a.every)
    # head and tail joined, in the Blender settle's layout (X, n, X0) for low_pony.py groom and sections
    sel = sorted(idx); o = np.r_[0, np.cumsum(n)]
    J, J0, jn = [], [], []
    for k, i in enumerate(sel):
        h = heads[i]; t = X[k, 1:nn[k]]; ta = X0[k, 1:nn[k]]
        J.append(np.r_[h, t]); J0.append(np.r_[h, ta]); jn.append(len(h) + len(t))
    np.savez_compressed(os.path.join(a.out, 'settled.npz'), X=np.concatenate(J), X0=np.concatenate(J0), n=np.array(jn))
    tw = PHOTO_W_HH
    rep_out = dict(strands=len(sel), every=a.every, fill_rest=a.fill, passes=kw['passes'],
                   report={k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in rep.items()},
                   tail_cuts={k: {kk: vv for kk, vv in v.items() if kk != 'q'} for k, v in cuts.items()},
                   photo=dict(width_at_tie_hh=tw[0], width_hh=tw[1], at_below_tie_hh=tw[2],
                              width_at_mm=round(tw[2] / MM, 0)),
                   stages_s=st, seconds=round(time.time() - t0, 1))
    json.dump(rep_out, open(os.path.join(a.out, 'hang.json'), 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in rep_out.items()}, default=float))


if __name__ == '__main__':
    main()
