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
import clamped_rods as CR  # noqa: E402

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
FILL_REST = 0.052
PHOTO_W_HH = (0.15, 0.37, 0.25)     # width at the tie, width, at this depth below the tie (head heights)
# The joint: how the tail field leaves the band the head field ends in (John 2026-12-13: "solve the 3d joint properly
# that connects the 2 fields"). Round 1 pinned two nodes on the band's axis and left the rest to the fill: the hair
# turned 33 deg (median; 71 worst) in its first 2.5 mm, a kink, and stood 30 mm off the axis by 20 mm down. A tie is a
# clamp, and Goldstein, Warren & Ball 2012 (PRL 108, 078101; arXiv 1204.0371) give its boundary condition: R(0) = R_c,
# R_s(0) = tan(theta_c), the outermost fibres launching at about 17 deg (16 to 17 measured); for s under about 2 cm
# elasticity and pressure balance, below that weight and pressure. So each hair leaves the band along the cone of its
# own place in the band (tan(theta) = (r / R_c) tan 17 deg: the axis hair straight, the rim hair at 17 deg), is the
# clamp's over LAUNCH_MM (held to that line, the hold falling to nothing at 20 mm: Iben et al. 2019's soft hold to a
# groom, hang_rods `styled`), and is the fill's and gravity's below. BAND_MM, the elastic's own width along the hair
# over which the hair runs parallel, is DRAFT (a wrapped hair elastic, about 7.5 mm).
LAUNCH_DEG = 17.0
LAUNCH_MM = 20.0
BAND_MM = 7.5
MERGE_MM = 25.0                # see the merge in main: the laid curve from the band into the hung tail
BOX = ((-0.50131, -0.35, -1.00077), (0.5, 1.0, 0.8))   # the field's box (HH): the back of the head, the neck, the upper back
# (the corner off the round numbers: a grid column exactly on the mirror plane x = 0 or on a row of quad edges counted
# its crossings twice or not at all, and the parity left the body hollow)


def load_meshes(headmesh, body):
    d = json.load(gzip.open(headmesh))
    parts = [(np.array(o['p'], float).reshape(-1, 3), np.array(o['f'], int).reshape(-1, 3)) for o in d['parts']]
    B = np.load(body)
    V = B['body_v'] / M_PER_HH; F = B['body_f']
    # quads (the old curtain-bangs body.npz) or triangles (the one mannequin's body-mesh.npz, tools/mannequin)
    T = F if F.shape[1] == 3 else np.r_[F[:, [0, 1, 2]], F[:, [0, 2, 3]]]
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


def joint(X0, nn, sdf, clear, launch_deg=LAUNCH_DEG):
    """Each tail's launch line from the band (see LAUNCH_DEG) and its hold along the strand. Returns (target [S, N, 3],
    weight [S, N], the start: the launch line carried on straight)."""
    S, N, _ = X0.shape; sg = SEG_MM * MM
    ax = np.mean(X0[:, 1] - X0[:, 0], axis=0); ax /= np.linalg.norm(ax)
    c = X0[:, 1].mean(0)
    rv = X0[:, 1] - c; rv -= (rv @ ax)[:, None] * ax
    r = np.linalg.norm(rv, axis=1); rh = rv / np.maximum(r, 1e-9)[:, None]
    Rc = np.percentile(r, 98)
    th = np.arctan(np.minimum(r / Rc, 1.0) * np.tan(np.radians(launch_deg)))
    s = (np.arange(N) - 1) * sg                                   # (arc length from the band: node 1 is s = 0)
    kL = int(LAUNCH_MM / SEG_MM) + 2

    def line(th_):
        T_ = X0.copy()
        for k in range(2, N):
            a = th_ * np.clip((s[k] - 0.5 * sg) / (BAND_MM * MM), 0.0, 1.0)  # (the turn made across the band's width)
            T_[:, k] = T_[:, k - 1] + sg * (np.cos(a)[:, None] * ax + np.sin(a)[:, None] * rh)
        return T_
    # a hair on the neck's side of the band cannot launch into the neck: its angle is cut (to the far side of the axis
    # if need be) until its launch line clears the skin. Round 1 of the joint held it to a line through the skin, and
    # the contact kinked it 45 to 67 deg a step
    T = line(th); done = np.zeros(S, bool); cut = np.ones(S)
    for fct in (1.0, 0.75, 0.5, 0.25, 0.0, -0.5, -1.0, -1.5, -2.0):
        Tf = line(th * fct) if fct != 1.0 else T
        d_, _ = HR._sample(sdf, Tf[:, :kL].reshape(-1, 3))
        ok = (d_.reshape(S, -1).min(1) > clear) & ~done
        T[ok] = Tf[ok]; cut[ok] = fct; done |= ok
    T[~done] = Tf[~done]; cut[~done] = -2.0
    w = np.clip((LAUNCH_MM * MM - s) / (LAUNCH_MM * MM - BAND_MM * MM), 0.0, 1.0)
    W = np.repeat(w[None], S, 0)
    return T, W, dict(Rc_mm=round(float(Rc / MM), 1), launch_cut_for_skin=int((cut < 1).sum()), not_cleared=int((~done).sum()))


def clamp_allowance(Tj, nn, hairs, rest):
    """The tie's own packing is not overcrowding. hang_rods holds the fill under ONE rest fill, so at the band (0.44
    of space is hair, against a loose rest of 0.06) it read seven times too much hair and threw every tail outward at
    its first free node: the kink, whatever held the hair (two rounds: a soft hold to the launch line, then the launch
    angle pinned: 13 and 24 deg at 2.5 mm). In Goldstein's bundle the pressure is bounded (Pi0 (1 - R/R*)) and under
    2 cm it is the fibres' elasticity that balances it. So over the launch zone the rest fill is the launch cone's own
    packing (the band's, thinning as the cone opens), handed over to the loose rest by LAUNCH_MM. The solver takes a
    fixed fill `under`; a rest fill raised by A(x) is the same as a fixed fill of -A(x), so the allowance goes in
    there: the launch lines' own hair volume, less the rest's share, weighted 1 through the band and down to 0 at
    LAUNCH_MM. Returns (points, volumes <= 0)."""
    sg = SEG_MM * MM
    kL = int(LAUNCH_MM / SEG_MM) + 2
    P = Tj[:, :kL]
    s = (np.arange(kL) - 1) * sg
    w = np.clip((LAUNCH_MM * MM - s) / (LAUNCH_MM * MM - BAND_MM * MM), 0.0, 1.0)
    vol = hairs[:, None] * HR.HAIR_AREA_MM2 * SEG_MM * w[None]
    # the cone's packing at each station (hair area over the launch lines' disc), so the rest's share can be left in
    c = P.mean(0); r = np.linalg.norm(P - c[None], axis=2)
    R = np.percentile(r, 98, axis=0) / MM
    phi = hairs.sum() * HR.HAIR_AREA_MM2 / (np.pi * R ** 2)
    keep = np.clip(1.0 - rest / phi, 0.0, 1.0)
    return P.reshape(-1, 3), -(vol * keep[None]).reshape(-1), dict(band_packing=round(float(phi[1]), 3),
                                                                  packing_at_launch_end=round(float(phi[-1]), 3))


CURL_R_MM = 9.0                # DRAFT: the coil's radius. Behind the Chair's classification: 3A "large loose curls ... ringlet
CURL_PITCH_MM = 45.0           # diameter ~chalk size" (no number given; chalk ~ 2 cm across), 3B "marker-sized spirals" (1.3 cm)
CURL_IN_MM = (20.0, 60.0)      # the root left straight, then the coil grown in (as root_solve.FREE_CURL: curled below the hairline)


def curl_rest(X0, nn, radius_mm, pitch_mm, phase):
    """Each tail's rest shape: a helix about its own straight line (X0, the launch line carried on), radius ramped in over
    CURL_IN_MM, one phase per strand (`phase`: neighbours coil together). Nodes keep the chain's step, so the rest is
    inextensible too."""
    S, N, _ = X0.shape; sg = SEG_MM * MM
    R = X0.copy()
    for i in range(S):
        d = X0[i, 1] - X0[i, 0]; d /= np.linalg.norm(d)
        e1 = np.cross(d, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
        w = 2 * np.pi / (pitch_mm * MM)
        zs = np.linspace(0, nn[i] * sg, 20 * nn[i]); t = zs                     # (height along d, fine)
        rr = radius_mm * MM * np.clip((t - CURL_IN_MM[0] * MM) / ((CURL_IN_MM[1] - CURL_IN_MM[0]) * MM), 0, 1)
        P = X0[i, 1][None] + np.outer(t, d) + rr[:, None] * (np.cos(w * t + phase[i])[:, None] * e1 + np.sin(w * t + phase[i])[:, None] * e2)
        P = P - rr[0] * 0
        seglen = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        arc = np.arange(nn[i] - 1) * sg
        Q = np.c_[[np.interp(arc, seglen, P[:, c]) for c in range(3)]].T
        R[i, 1:nn[i]] = Q[:nn[i] - 1]; R[i, nn[i]:] = Q[-1]
    return R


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
    ap.add_argument('--every', type=int, default=1); ap.add_argument('--guides', default=None, help='npy of strand indices: hang only these (tail_spectral.py)'); ap.add_argument('--fill', type=float, default=FILL_REST)
    ap.add_argument('--passes', type=int, default=HANG['passes'])
    ap.add_argument('--cache', default=None); ap.add_argument('--soft', type=float, default=0.0); ap.add_argument('--allowance', action='store_true')
    ap.add_argument('--chain', action='store_true'); ap.add_argument('--merge', action='store_true'); ap.add_argument('--curl', type=float, default=0.0, help='curl size, 1 = loose 3A (radius 9 mm, pitch 45 mm)'); ap.add_argument('--launch-deg', type=float, default=LAUNCH_DEG); ap.add_argument('--bend-len', type=float, default=CR.BEND_LEN_MM)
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
    idx = set(range(0, len(n), a.every)) if a.guides is None else set(int(i) for i in np.load(a.guides))
    X0, nn, heads = SC.cached(cache, 'tails', (SC.arr_key(P, n, hold), a.every, None if a.guides is None else SC.arr_key(np.load(a.guides)), SEG_MM),
                              lambda: stage_tails(P, n, hold, idx), keep=4)
    st['tails'] = round(time.time() - t1, 1); t1 = time.time()
    hp = TOTAL_HAIRS / len(n)
    under = under_fill(heads, hp)
    hairs = np.full(len(nn), hp * len(n) / len(idx))                 # (each hung rod carries the hair of the strands it stands for)
    kw = dict(HANG); kw['passes'] = a.passes
    Tj, Wj, jn_ = joint(X0, nn, sdf, HANG['clear_mm'] * MM, a.launch_deg)
    if a.allowance:      # (EXPERIMENTAL, off: with the rod's bending it changes nothing, 0.347 against 0.344 head at 55 mm)
        ap_, av_, ja = clamp_allowance(Tj, nn, hairs, a.fill); jn_.update(ja)
        # (and the head hair run into the band is the clamp's too: within one launch length above the band it is not
        # a fill the tail is pushed off)
        ax_ = np.mean(Tj[:, 1] - Tj[:, 0], axis=0); ax_ /= np.linalg.norm(ax_); c_ = Tj[:, 1].mean(0)
        far = np.linalg.norm(under[0] - c_, axis=1) > LAUNCH_MM * MM
        under = (np.r_[under[0][far], ap_], np.r_[under[1][far], av_])
    # The solver pins a rod's first two nodes and nothing else (its tension solve moves a node that `styled` holds: the
    # first joint held 7.5 mm at weight 1 and the hair still left at 13 deg, 2.5 mm down). So the band's own width is
    # laid, not solved (the hair's run through the elastic, turning to its launch angle), and the rod that is hung
    # starts at the band's lower edge: its two pinned nodes ARE the clamp's boundary condition, R(0) = R_c and
    # R_s(0) = tan(theta). `soft` adds Iben's soft hold to the launch line below that (0: the rod's own bending only)
    kb = int(round(BAND_MM / SEG_MM))
    band_part = Tj[:, 1:kb + 1].copy()                               # (s = 0 .. BAND_MM - one step)
    X0 = Tj[:, kb:].copy(); nn = nn - kb; Tj = X0; Wj = Wj[:, kb:] * a.soft
    # The rod: clamped_rods.py (hang_rods' rest state with a rod's fourth-order bending, the hair's own bending length
    # of 5 cm: Goldstein et al. 2012), so the launch direction pinned at the band is carried into the tail.
    # --chain: the first hang's solver (hang_rods, a chain at the root), kept for the comparison
    if a.chain:
        key = (SC.arr_key(X0, nn, hairs, under[0], under[1], Wj), sorted(kw.items()), a.fill, SC.src_key(open(HR.__file__).read()),
               sdf['d'].shape, float(sdf['d'].sum()))
        X, rep = SC.cached(cache, 'hang', key, lambda: HR.solve(
            X0, nn, sdf, SEG_MM * MM, hairs=hairs, under=under, passes=kw['passes'], gravity=kw['gravity'], bend=kw['bend'],
            bend_tip=kw['bend_tip'], clear=kw['clear_mm'] * MM, friction=kw['friction'], fill_rest=a.fill,
            fill_voxel=kw['fill_voxel_mm'] * MM, mm=MM, styled=(Tj, Wj)), keep=8)
    else:
        key = (SC.arr_key(X0, nn, hairs, under[0], under[1]), sorted(kw.items()), a.fill, a.bend_len,
               SC.src_key(open(HR.__file__).read()), SC.src_key(open(CR.__file__).read()), sdf['d'].shape, float(sdf['d'].sum()),
               CR._backend(None))
        X, rep = SC.cached(cache, 'rodhang', key, lambda: CR.solve(
            X0, nn, sdf, SEG_MM * MM, hairs=hairs, under=under, passes=kw['passes'], gravity=kw['gravity'],
            bend_len=a.bend_len * MM, clear=kw['clear_mm'] * MM, friction=kw['friction'], fill_rest=a.fill,
            fill_voxel=kw['fill_voxel_mm'] * MM, mm=MM), keep=8)
    st['hang'] = round(time.time() - t1, 1)
    # The merge (John 2026-12-13: "how do we merge properly ... the beautiful curves implied by inner hair"). The joint
    # gauge on the hang above: the head's lines close on the axis from -31 deg to 0 over 80 mm, turning 1 to 3 deg a
    # step; the tail then opens to +16 deg (median) inside 8 mm, 9.5 deg of it on one node, and runs straight. One
    # curve through the band keeps the head's turning: the same sense (closing, parallel, opening), the same rate
    # where they meet, then easing off. So the tail's first MERGE_MM is laid as that curve: from the hair's own
    # direction in the band it turns to the direction the hung tail itself took (its mean over 20 to 40 mm below the
    # band, from the hang above: the solve's answer, not a drawn angle), the turning rate falling in a line to zero
    # (a clothoid's end). Over 25 mm to the median 15 deg that starts at 3 deg a step, the rate the head arrives
    # with, and 2 cm is where Goldstein et al. put the clamp's elastic zone. The rod is then hung again from the end
    # of that curve, pinned in the direction it already wanted, so no moment is left to turn it on one node.
    if a.merge and not a.chain:
        t2 = time.time(); sg = SEG_MM * MM
        k1, k2 = int(20 / SEG_MM), int(40 / SEG_MM)
        want = X[:, k2] - X[:, k1]; short = nn <= k2
        want[short] = (X0[:, 1] - X0[:, 0])[short]
        want /= np.linalg.norm(want, axis=1, keepdims=True)
        d0 = band_part[:, 1] - band_part[:, 0]; d0 /= np.linalg.norm(d0, axis=1, keepdims=True)
        kM = int(round(MERGE_MM / SEG_MM)); S_ = len(nn)
        om = np.arccos(np.clip((d0 * want).sum(1), -1, 1))
        M = np.zeros((S_, kM + 1, 3)); M[:, 0] = band_part[:, 0]
        for k in range(1, kM + 1):
            u = (k - 0.5) / kM; fr = 1 - (1 - u) ** 2                   # (the turning rate falls in a line to zero)
            so = np.maximum(np.sin(om), 1e-9)
            dk = (np.sin((1 - fr) * om) / so)[:, None] * d0 + (np.sin(fr * om) / so)[:, None] * want
            dk = np.where((om < 1e-6)[:, None], d0, dk); dk /= np.linalg.norm(dk, axis=1, keepdims=True)
            M[:, k] = M[:, k - 1] + sg * dk
        nn0 = nn + kb                                                   # (nodes from one step above the band)
        nn = np.maximum(nn0 - kM, 3); N2 = int(nn.max())
        X0 = np.zeros((S_, N2, 3)); X0[:, 0] = M[:, kM - 1]; X0[:, 1] = M[:, kM]
        for k in range(2, N2):
            X0[:, k] = X0[:, k - 1] + sg * want
        band_part = M[:, :kM]
        Rc = None
        if a.curl > 0:
            # one phase per strand from its bearing round the band's axis, in order: neighbours coil together
            # (a lock), not each its own (a column of separate springs: root_solve.FREE_CURL round 1)
            e1_ = np.cross(want.mean(0), [1.0, 0, 0]); e1_ /= np.linalg.norm(e1_); e2_ = np.cross(want.mean(0), e1_)
            rb = X0[:, 1] - X0[:, 1].mean(0)
            Rc = curl_rest(X0, nn, CURL_R_MM * a.curl, CURL_PITCH_MM, np.arctan2(rb @ e2_, rb @ e1_) * 3.0)
        key = (SC.arr_key(X0, nn, hairs, under[0], under[1], *( [] if Rc is None else [Rc])), sorted(kw.items()), a.fill, a.bend_len, a.curl,
               SC.src_key(open(HR.__file__).read()), SC.src_key(open(CR.__file__).read()), sdf['d'].shape, float(sdf['d'].sum()),
               CR._backend(None))
        X, rep = SC.cached(cache, 'rodhang', key, lambda: CR.solve(
            X0, nn, sdf, SEG_MM * MM, hairs=hairs, under=under, passes=kw['passes'], gravity=kw['gravity'],
            bend_len=a.bend_len * MM, clear=kw['clear_mm'] * MM, friction=kw['friction'], fill_rest=a.fill,
            fill_voxel=kw['fill_voxel_mm'] * MM, mm=MM, rest=Rc), keep=8)
        st['merge_hang'] = round(time.time() - t2, 1)
        jn_['merge_turn_deg_p50_p90'] = [round(float(v), 1) for v in np.degrees(np.percentile(om, [50, 90]))]
    band = np.mean(band_part[:, 0], axis=0); axis = np.mean(band_part[:, 1] - band_part[:, 0], axis=0); axis /= np.linalg.norm(axis)
    cuts = tail_cuts(X, nn, band, axis)
    jg = {}
    for smm in (2.5, 5, 10, 20, 30, 50):
        k = int(round(smm / SEG_MM)) + 1
        ok = nn > k + 1
        d = X[ok, k] - X[ok, k - 1]; d /= np.linalg.norm(d, axis=1, keepdims=True)
        ang = np.degrees(np.arccos(np.clip(d @ axis, -1, 1)))
        rr = X[ok, k] - band; rr -= (rr @ axis)[:, None] * axis
        turn = np.degrees(np.arccos(np.clip(((X[ok, k + 1] - X[ok, k]) * d).sum(1) / (SEG_MM * MM), -1, 1)))
        jg[smm] = dict(angle_deg_p50_p90_max=[round(float(v), 1) for v in np.percentile(ang, [50, 90, 100])],
                       radius_mm_p90=round(float(np.percentile(np.linalg.norm(rr, axis=1), 90)) / MM, 1),
                       turn_per_step_deg_max=round(float(turn.max()), 1))
    sheets(X, X0, nn, heads, cuts, sdf, a.out, a.every)
    # head and tail joined, in the Blender settle's layout (X, n, X0) for low_pony.py groom and sections
    sel = sorted(idx); o = np.r_[0, np.cumsum(n)]
    J, J0, jn = [], [], []
    for k, i in enumerate(sel):
        h = np.r_[heads[i], band_part[k]]; t = X[k, 1:nn[k]]; ta = X0[k, 1:nn[k]]
        J.append(np.r_[h, t]); J0.append(np.r_[h, ta]); jn.append(len(h) + len(t))
    np.savez_compressed(os.path.join(a.out, 'settled.npz'), X=np.concatenate(J), X0=np.concatenate(J0), n=np.array(jn))
    tw = PHOTO_W_HH
    rep_out = dict(strands=len(sel), every=a.every, fill_rest=a.fill, passes=kw['passes'],
                   report={k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in rep.items()},
                   joint=jg, joint_build=jn_, tail_cuts={k: {kk: vv for kk, vv in v.items() if kk != 'q'} for k, v in cuts.items()},
                   photo=dict(width_at_tie_hh=tw[0], width_hh=tw[1], at_below_tie_hh=tw[2],
                              width_at_mm=round(tw[2] / MM, 0)),
                   stages_s=st, seconds=round(time.time() - t0, 1))
    json.dump(rep_out, open(os.path.join(a.out, 'hang.json'), 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in rep_out.items()}, default=float))


if __name__ == '__main__':
    main()
