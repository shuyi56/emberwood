"""The sleeve cap's ease gauge: how much longer must the cap's edge be than the armhole, stretch by stretch, and what
can carry that much (ease, steamed ease, placed pleats or darts, gathers)?

The same gauge as lapel_gorge.py. The sleeve's cloth leaves the armhole seam and lies over the arm's skin (offset by
the sleeve's radial ease and its layers, lapel_net.SLEEVE_OFF). Rows of the sleeve at distance d from the seam are
found as geodesic level sets (heat method). Where the arm under the seam is fuller than the seam (the deltoid over the
crown), the row at d is longer than the seam it hangs from; flat cloth has rows of one length, so the cap's edge must
be cut that much longer and its excess pushed into the seam. The excess per 2 cm of armhole is the largest over the
rows d <= 4 cm.

Sorting the excess (each band from a source):
  <= 6%    the wool's own set takes it (hygral 2-6%, Smithsonian MCI "More on moisture")            -> plain ease
  <= 20%   a tailor's steamed ease over the crown: 1/8 in per inch, "slightly more" from the notch
           to the shoulder point (Threads, "The sleeve-cap seam and the armscye", 2013)              -> eased + sleeve head
  < 50%    more than easing carries, less than the lightest gather (1.5:1, Heather Handmade)         -> placed pleats or darts
  >= 50%   gathers 1.5:1 to 3:1; touching knife pleats 3:1 (Minerva, drafting pleats)                -> gathers or pleats
The 20-50% band's edges are the two sources' limits; what a tailor does inside it is INFERRED.

python3 sleeve_cap_gauge.py RP_OUT OUT        (stages are seconds; the surface is cached in OUT/cache)

STATUS (2026-12-19): NOT TRUSTWORTHY YET. The armhole checks out (44.0 cm smoothed; spec 40.6 beneath + 4.7 ease = 45.3),
and its seam runs along the arm-trunk junction under the arm. But with the arm hanging, the arm's skin is only 2.4-4.4 mm
from the side at z -16 to -20 cm, while the sleeve stack is 9.9 mm: the arm's and the side's offset surfaces cross in
the armpit, the seam's projection and the rows hop between the two sheets, and the per-2 cm excess swings -100% to
+230% between neighbouring bins. Next: gauge the crown with the arm hanging and the underarm with the armpit opened.
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lapel_net as LN                                     # noqa: E402

RP, FN = LN.RP, LN.FN
D_ROWS = (0.01, 0.02, 0.03, 0.04)
BIN = 0.02
BANDS = [(0.06, 'plain ease (wool set)'), (0.20, 'steamed ease + sleeve head'), (0.50, 'placed pleats or darts'),
         (np.inf, 'gathers or pleats')]


def armhole(X, T):
    """Her right armhole: the shell's boundary loop with x < -9 cm, ordered, starting at the shoulder point (its top),
    running down the front first."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    u, c = np.unique(E, axis=0, return_counts=True); BE = u[c == 1]
    G = sp.coo_matrix((np.ones(len(BE)), (BE[:, 0], BE[:, 1])), shape=(len(X), len(X)))
    _, lab = connected_components(G, directed=False)
    best = None
    for l in np.unique(lab[BE[:, 0]]):
        vs = np.unique(BE[lab[BE[:, 0]] == l])
        if X[vs, 0].max() < -0.09:
            best = l
    BE = BE[lab[BE[:, 0]] == best]
    nb = {}
    for a, b in BE:
        nb.setdefault(a, []).append(b); nb.setdefault(b, []).append(a)
    start = max(nb, key=lambda v: X[v, 2])
    loop, prev = [start], None
    cur = start
    while True:
        nxt = [v for v in nb[cur] if v != prev]
        if not nxt or nxt[0] == start:
            break
        prev, cur = cur, nxt[0]
        loop.append(cur)
    L = X[loop]
    if L[min(5, len(L) - 1), 1] > L[0, 1]:          # run down the front (y < cy) first
        L = np.vstack([L[:1], L[1:][::-1]])
    # the shell's boundary is the mesh's staircase round the cut (60.8 cm raw, about sqrt 2 times the seam): resample
    # at 2 mm and smooth it as a closed curve over +-1 cm before it is used as the seam
    C = np.vstack([L, L[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    q = np.arange(0, s[-1], 0.002)
    L = np.stack([np.interp(q, s, C[:, k]) for k in range(3)], 1)
    k = 5
    for _ in range(20):
        L = np.mean([np.roll(L, j, axis=0) for j in range(-k, k + 1)], axis=0)
    return L


def sleeve_surface(V, F, Xs, Ts):
    """The arm's skin round the armhole and down the upper arm, offset by SLEEVE_OFF, and which of it lies outside
    the bodice (the sleeve's side of the seam)."""
    from scipy.spatial import cKDTree
    N = RP.vertex_normals(V, F)
    region = (V[:, 0] < -0.09) & (V[:, 2] < -0.04) & (V[:, 2] > -0.40)
    faces = F[region[F].all(1)]
    used = np.unique(faces)
    remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    P = V[used] + LN.SLEEVE_OFF * N[used]
    sh = FN.Surface(Xs, Ts)
    d, _ = cKDTree(sh.c).query(V[used])
    out = np.ones(len(P), bool)
    for i in np.where(d < 0.025)[0]:
        q, f = sh.project(V[used][i])
        if not (sh.border[sh.T[f]].any() and sh.off_edge(f, q)):
            out[i] = False
    return P, remap[faces], out


def profile(P, Fs, out_side, loop):
    sf = FN.Surface(P, Fs)
    loop = np.array([sf.project(p)[0] for p in loop])
    R = np.vstack([loop, loop[:1]])
    # the sleeve's side of the seam: the surface normal x the seam's tangent, turned toward the elbow (a point 20 cm
    # down and 3 cm out from the seam's centre) and carried continuously round the loop. (A mask from the bodice's
    # cover was tried first: ragged at the shell's edge, it dropped a third of the first row.)
    elbow = R.mean(0) + np.array([-0.03, 0.0, -0.20])
    Pk, Fk, phi, s_ext, side, sq, Rq, sr, src, t = LN.geodesic_field(P, Fs, R, elbow, 0.09)
    edges = np.arange(0, sr[-1] + 1e-9, BIN)
    if edges[-1] < sr[-1]:
        edges = np.append(edges, sr[-1])
    rows = {}
    for dd in D_ROWS:
        acc = np.zeros(len(edges) - 1)
        for f in np.where(side[Fk].all(1))[0]:
            tri = Fk[f]; ph = phi[tri] - dd
            if (ph > 0).all() or (ph < 0).all():
                continue
            pts, ss = [], []
            for k in range(3):
                i, j = tri[k], tri[(k + 1) % 3]
                if (ph[k] > 0) != (ph[(k + 1) % 3] > 0):
                    w = ph[k] / (ph[k] - ph[(k + 1) % 3])
                    pts.append(Pk[i] + w * (Pk[j] - Pk[i])); ss.append(s_ext[i] + w * (s_ext[j] - s_ext[i]))
            if len(pts) != 2:
                continue
            L = np.linalg.norm(pts[1] - pts[0]); lo, hi = min(ss), max(ss)
            if hi - lo > 0.5 * sr[-1]:          # a segment across the loop's start: skip (one segment, < 0.5 mm of row)
                continue
            if hi - lo < 1e-9:
                acc[int(np.clip(np.searchsorted(edges, lo) - 1, 0, len(acc) - 1))] += L
                continue
            for bi in range(len(acc)):
                ov = min(hi, edges[bi + 1]) - max(lo, edges[bi])
                if ov > 0:
                    acc[bi] += L * ov / (hi - lo)
        rows['%.0f' % (dd * 100)] = (acc / np.diff(edges) - 1)
    ex = np.max(np.array(list(rows.values())), axis=0)
    mid = 0.5 * (edges[:-1] + edges[1:])
    where = [Rq[int(np.argmin(np.abs(sq - m)))] for m in mid]
    band = [next(name for lim, name in BANDS if e <= lim) for e in ex]
    return dict(armhole_cm=sr[-1] * 100, s_cm=(mid * 100).tolist(), at_cm=(np.array(where) * 100).round(1).tolist(),
                excess_by_row={k: v.tolist() for k, v in rows.items()}, excess=ex.tolist(), band=band,
                cap_edge_needed_cm=float((np.maximum(ex, 0) * np.diff(edges)).sum() * 100),
                phi_err_mm=float(np.abs(phi[src]).max() * 1000))


def main():
    rp_out, out = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.join(out, 'cache'), exist_ok=True)
    d = np.load(RP.MESH)
    V, F = d['body_v'].astype(float), d['body_f'].astype(int)
    kmesh = RP._key(V, F)
    m, _, _ = RP.cached(rp_out, 'measure', RP._key(kmesh, RP._code(RP.measure_trunk)), lambda: RP.measure_trunk(V, F))
    ease, fabrics = RP.spec_ease()
    S, _, _ = RP.cached(rp_out, 'shell', RP._key(kmesh, m['R'], ease, RP.CUT, RP._code(RP.build_shell, RP.landmarks, RP.corset)),
                        lambda: RP.build_shell(V, F, m, ease, fabrics))
    X, T = S['X'], S['T']
    loop = armhole(X, T)
    surf, _, _ = RP.cached(os.path.join(out, 'cache'), 'sleeve', RP._key(kmesh, X, T, LN.SLEEVE_OFF, RP._code(sleeve_surface)),
                           lambda: dict(zip(('P', 'F', 'out'), sleeve_surface(V, F, X, T))))
    rep = profile(surf['P'], surf['F'], surf['out'].astype(bool), loop)
    rep.update(units='excess as a fraction of each 2 cm of armhole; s from the shoulder point, down the front first',
               bands=[(lim, name) for lim, name in BANDS[:-1]], sleeve_off_mm=LN.SLEEVE_OFF * 1000,
               flags='bands sourced (wool set, Threads, gather and pleat ratios); 20-50% action INFERRED; hanging arm; '
                     'EXPERIMENTAL')
    json.dump(rep, open(os.path.join(out, 'sleeve_cap.json'), 'w'), indent=1)
    draw(S, loop, rep, out)
    print(json.dumps({k: rep[k] for k in ('armhole_cm', 'cap_edge_needed_cm', 'phi_err_mm')}, indent=1))
    for s, e, b, at in zip(rep['s_cm'], rep['excess'], rep['band'], rep['at_cm']):
        print('%5.1f cm  %+6.1f%%  %-28s  at %s' % (s, e * 100, b, at))


def draw(S, loop, rep, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    a = ax[0]
    X = S['X']
    a.scatter(X[:, 1] * 100, X[:, 2] * 100, s=0.3, c='0.85')
    cols = ['#2e86c1', '#1b7f3b', '#d68910', '#c0392b']
    names = [n for _, n in BANDS]
    at = np.array(rep['at_cm'])
    for (y, z), b in zip(at[:, 1:], rep['band']):
        a.scatter(y, z, s=120, c=cols[names.index(b)], zorder=3)
    a.plot(loop[:, 1] * 100, loop[:, 2] * 100, c='k', lw=1)
    for k, n in enumerate(names):
        a.scatter([], [], c=cols[k], label=n)
    a.set_aspect('equal'); a.legend(fontsize=8); a.set_title('her right armhole, side view (y front to back, z cm)')
    a = ax[1]
    s = np.array(rep['s_cm'])
    for k, e in rep['excess_by_row'].items():
        a.plot(s, np.array(e) * 100, label='row %s cm below the seam' % k, lw=1)
    a.plot(s, np.array(rep['excess']) * 100, c='k', lw=2, label='largest (what the cap edge must take in)')
    for lim, c in zip((6, 20, 50), cols[1:]):
        a.axhline(lim, c=c, ls='--', lw=0.8)
    a.axhline(0, c='k', lw=0.5)
    a.set_xlabel('along the armhole from the shoulder point, front first (cm)'); a.set_ylabel('excess (%)')
    a.set_title('how much longer the sleeve must be than the seam, per 2 cm'); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'sleeve_cap.png'), dpi=90)


if __name__ == '__main__':
    main()
