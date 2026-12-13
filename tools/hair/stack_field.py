"""Inner layers from the outer hair: the stack (density) field under a standard profile, and its stacking gauge.

    python3 tools/hair/stack_field.py HEAD.json.gz PROFILE_OUT [--level half_off_base]

Reads the guides standard_profile.py cached in PROFILE_OUT/cache. The model (conservation of hair count):
  - every guide carries its hairs (hairs_per_guide) along its course over the skin;
  - at a scalp point the hair lying over it is the flux: the hairs whose course passes it, per mm of width across the
    flow (counted in a disk of radius R: sum of hairs of courses through it / 2R);
  - the stack's thickness there is T = flux x A_hair / PACKING, A_hair the section of an 80 um shaft [LS20],
    PACKING 0.165 (groom.py, CALIBRATED);
  - order through the stack (the inner layers): a hair at a point lies over the hairs rooted between its own root and
    that point, and under the hairs rooted upstream of its root (a 0 deg cut: every section falls over the one below
    it, cosmetology; Lee and Ko 2001 head-hull layers, roots higher on the head on outer layers). So a hair's depth
    fraction is lambda = 1 - (flux rooted upstream of it) / (flux there).
Writes stack-field.png (map and meridian cuts) and stack-field.json.
"""
import argparse, glob, json, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa
MM = SF.MM
A_HAIR_MM2 = np.pi * 0.040 ** 2
PACKING = 0.165
R_MM = 6.0


def load(out, level):
    cache = os.path.join(out, 'cache')
    newest = lambda n: max(glob.glob(os.path.join(cache, n + '-*.pkl')), key=os.path.getmtime)
    F = pickle.load(open(newest('scalp'), 'rb')); R = pickle.load(open(newest('roots'), 'rb'))
    rep = json.load(open(os.path.join(out, 'profile-%s.json' % level)))
    if rep.get('solved') and glob.glob(os.path.join(cache, 'solve-*.pkl')):
        G, M, _ = pickle.load(open(newest('solve'), 'rb'))
        return F, R, G, M, rep['hairs_per_guide']
    if rep.get('lay') == 'stack' and glob.glob(os.path.join(cache, 'stack-*.pkl')):
        G, M = pickle.load(open(newest('stack'), 'rb'))
        return F, R, G, M, rep['hairs_per_guide']
    # the guides cache holding this level: pick the one whose top lift matches the report
    best = None
    for f in glob.glob(os.path.join(cache, 'guides-*.pkl')):
        G, M = pickle.load(open(f, 'rb'))
        top = np.median([m['T'] for m, n in zip(M, R['N']) if n[2] > 0.5])
        want = rep['region_top']['lift_curve_mm_at_5_10_20_40'][-1]
        if best is None or abs(top - want) < best[0]:
            best = (abs(top - want), G, M)
    return F, R, best[1], best[2], rep['hairs_per_guide']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('head'); ap.add_argument('out'); ap.add_argument('--level', default='half_off_base')
    a = ap.parse_args()
    from scipy.spatial import cKDTree
    from scipy.stats import spearmanr
    F, R, G, M, hpg = load(a.out, a.level)
    surf = SF.Surface(SF.load_head(a.head))
    # each guide's course on the skin (radially down), resampled 1 mm, with arc from the root
    C, gid, arc = [], [], []
    for k, g in enumerate(G):
        g = g[g[:, 2] > 0.2]
        if len(g) < 2:
            continue
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
        t = np.arange(0, sl[-1], MM)
        q = np.c_[[np.interp(t, sl, g[:, c]) for c in range(3)]].T
        U = SF.unit(q - SF.CENTRE); q = surf.point(U)
        C.append(q); gid.append(np.full(len(q), k)); arc.append(t / MM)
    C, gid, arc = np.concatenate(C), np.concatenate(gid), np.concatenate(arc)
    tree = cKDTree(C)
    m = np.where(F['mask'])[0]
    P = F['P'][m]
    flux = np.zeros(len(P)); n_under = []
    for i, p in enumerate(P):
        j = tree.query_ball_point(p, R_MM * MM)
        flux[i] = len(set(gid[j])) * hpg / (2 * R_MM)          # hairs per mm of width
    T = flux * A_HAIR_MM2 / PACKING
    # the guides' own heights against the stack: at each guide node over the scalp, its height off the skin and its
    # depth fraction lambda by the order rule (hairs rooted between its root and here lie under it)
    gtree = cKDTree(P)
    H, LAM, TT, Z = [], [], [], []
    for k, (g, mt) in enumerate(zip(G, M)):
        g2 = g[(g[:, 2] > 0.35)]
        if len(g2) < 4:
            continue
        h = -surf.depth(g2) / MM
        _, ii = gtree.query(g2)
        # hairs under it: courses through here whose arc at here is shorter than this guide's own arc here
        for p, hh, i_ in zip(g2[::4], h[::4], ii[::4]):
            j = tree.query_ball_point(surf.point(SF.unit((p - SF.CENTRE)[None]))[0], R_MM * MM)
            if not j:
                continue
            own = arc[j][gid[j] == k]
            if not len(own):
                continue
            others = {}
            for gg, aa in zip(gid[j], arc[j]):
                if gg != k:
                    others[gg] = min(others.get(gg, 1e9), aa)
            if not others:
                continue
            under = np.mean(np.array(list(others.values())) < own.min())   # shorter course here: rooted nearer: under
            H.append(hh); LAM.append(under); TT.append(T[i_]); Z.append(p[2])
    H, LAM, TT, Z = map(np.array, (H, LAM, TT, Z))
    rho = spearmanr(H, LAM).correlation
    want = LAM * TT                                                   # height the order rule asks for
    rep = dict(level=a.level, packing=PACKING, a_hair_mm2=round(A_HAIR_MM2, 5), hairs_per_guide=hpg,
               stack_T_mm_p5_50_95=np.round(np.percentile(T, [5, 50, 95]), 1).tolist(),
               stack_T_mm_by_z={'%.1f' % z0: round(float(np.median(T[(P[:, 2] >= z0) & (P[:, 2] < z0 + 0.1)])), 1)
                                for z0 in np.arange(0.4, 1.0, 0.1) if ((P[:, 2] >= z0) & (P[:, 2] < z0 + 0.1)).any()},
               guides_order_spearman=round(float(rho), 2),
               guide_height_mm_median=round(float(np.median(H)), 1),
               order_rule_height_mm_median=round(float(np.median(want)), 1),
               guides_off_order_by_over_5mm=round(float(np.mean(np.abs(H - want) > 5)), 2))
    json.dump(rep, open(os.path.join(a.out, 'stack-field.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(22, 5.6), dpi=110)
    for ax, (nm, i, j, vis, fl) in zip(axs[:3], (('side (her right)', 1, 2, P[:, 0] < 0, 1), ('back', 0, 2, P[:, 1] > 0.05, -1), ('top', 0, 1, P[:, 2] > 0.7, 1))):
        sc = ax.scatter(fl * P[vis][:, i], P[vis][:, j], c=T[vis], s=5, cmap='magma', vmin=0, vmax=np.percentile(T, 98))
        ax.set_aspect('equal'); ax.axis('off'); ax.set_title('stack thickness T (mm): ' + nm)
    fig.colorbar(sc, ax=axs[:3], shrink=0.6, label='mm of hair over the skin (flux x A / packing)')
    ax = axs[3]
    ax.scatter(LAM, H, s=2, alpha=0.3, c='#2f6fb3', label='guides now (height off skin)')
    o = np.argsort(LAM); ax.plot(LAM[o], np.convolve(want[o], np.ones(51) / 51, 'same'), color='#c2337a', lw=2, label='order rule: lambda x T')
    ax.set_xlabel('lambda: share of the hair here rooted nearer than this one (0 = innermost)'); ax.set_ylabel('mm off the skin')
    ax.set_ylim(0, 45); ax.grid(alpha=.3); ax.legend(fontsize=8); ax.set_title('stacking: Spearman %.2f (want near +1)' % rho)
    fig.savefig(os.path.join(a.out, 'stack-field.png'), bbox_inches='tight')


if __name__ == '__main__':
    main()
