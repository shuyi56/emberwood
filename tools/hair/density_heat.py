"""The hair's density field as a heat map over the guide lines (John 2026-12-12).

    python3 tools/hair/density_heat.py HEAD.json.gz PROFILE_OUT [--level natural] [--quick]

Density at every guide node: the hairs passing there per mm of width across the flow (distinct guides within R_MM in
3D, times hairs per guide, over 2 R), shown as the stack it makes, T = flux x A_hair / PACKING (mm of hair). The scalp
under the lines is painted with the same field (the flux over each scalp point), so the lines and the skin read on one
scale. Cached: the per-node density (keyed on the guides).
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF, stage_cache as SC, stack_field as SFD  # noqa
MM = SF.MM


def flatten(X, surf, hang):
    """Nodes moved onto the surface the hair lies on, so hair stacked at any height over a place counts there. Nodes on
    the head go radially onto the skin. Hanging nodes (hang True: the guide's course is plumb from there on) go onto
    the hang's own sheet: the median radius round the head's axis of all hanging nodes at that angle (0.1 rad bins).
    (Round 1 cut the two at z 0.3 instead: hair hanging 0.43 HH out was pressed onto the 0.34 HH neck just above the
    cut, which read 20% denser, a hot band at the jaw that is not in the hair; John 2026-12-12.)"""
    Q = surf.point(SF.unit(X - SF.CENTRE))
    v = X[:, :2] - np.array(SF.AXIS); rho = np.linalg.norm(v, axis=1); v /= np.maximum(rho, 1e-9)[:, None]
    th = SF.theta(X); b = np.floor((th + np.pi) / 0.1).astype(int)
    rmed = np.zeros(b.max() + 2)
    for k in np.unique(b[hang]):
        rmed[k] = np.median(rho[hang & (b == k)])
    h = hang
    Q[h] = np.c_[SF.AXIS[0] + rmed[b[h]] * v[h, 0], SF.AXIS[1] + rmed[b[h]] * v[h, 1], X[h, 2]]
    return Q


def hanging(G, cos_plumb=0.97):
    """Per node: True from where the guide's course stays plumb to its end."""
    out = []
    for g in G:
        t = np.diff(g, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        down = np.r_[t[:, 2] < -cos_plumb, True]
        tail = np.flip(np.cumprod(np.flip(down))).astype(bool)
        out.append(tail)
    return np.concatenate(out)


def node_density(G, hpg, surf):
    from scipy.spatial import cKDTree
    X = np.concatenate(G); gid = np.concatenate([np.full(len(g), k) for k, g in enumerate(G)])
    t = cKDTree(flatten(X, surf, hanging(G)))
    out = np.zeros(len(X))
    for i, nb in enumerate(t.query_ball_point(t.data, SFD.R_MM * MM)):
        out[i] = len(set(gid[nb])) * hpg / (2 * SFD.R_MM)
    return out * SFD.A_HAIR_MM2 / SFD.PACKING, gid


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('head'); ap.add_argument('out')
    ap.add_argument('--level', default='natural'); ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    F, R, G, M, hpg = SFD.load(a.out, a.level)
    surf = SF.Surface(SF.load_head(a.head))
    D, gid = SC.cached(os.path.join(a.out, 'cache'), 'density-' + a.level, (SC.arr_key(*G), hpg, SFD.R_MM, SFD.PACKING, SC.src_key(open(__file__).read())),
                       lambda: node_density(G, hpg, surf))
    # scalp painted by the flux over it: nearest node within 8 mm, else 0
    from scipy.spatial import cKDTree
    X = np.concatenate(G)
    Xs = surf.point(SF.unit(X - SF.CENTRE))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    import ponytail_flow as PF
    Pc = SF.load_head(a.head); Pc = Pc[Pc[:, 2] > 0.05]
    d, j = cKDTree(Xs).query(Pc)
    skinT = np.where((d < 8 * MM) & (Pc[:, 2] > 0.3), D[j], np.nan)
    vmax = float(np.percentile(D, 98))
    cmap = plt.get_cmap('inferno')
    views = [('front', 0, 8), ('side (her right)', -90, 8), ('back', 180, 8)]
    if not a.quick:
        views += [('3/4 front', -40, 15), ('3/4 back', -140, 15), ('top', 0, 80)]
    fig, axs = plt.subplots(1, len(views), figsize=(5 * len(views), 6.0), dpi=120)
    starts = np.r_[0, np.cumsum([len(g) for g in G])]
    for ax, (title, az, el) in zip(axs, views):
        right, up, fwd = PF.camera(az, el)
        nrm = SF.unit(Pc - SF.CENTRE)
        vis = (nrm @ fwd) > -0.15
        o = np.argsort(Pc @ fwd); o = o[vis[o]]
        L = SF.unit(fwd + 0.5 * up - 0.4 * right)
        sh = np.clip(0.72 + 0.28 * (nrm @ L), 0.5, 1.0)
        col = np.c_[sh, sh, sh] * [0.86, 0.84, 0.82]
        hot = ~np.isnan(skinT)
        col[hot] = 0.45 * col[hot] + 0.55 * np.array(cmap(np.clip(skinT[hot] / vmax, 0, 1)))[:, :3]
        ax.scatter((Pc @ right)[o], (Pc @ up)[o], c=col[o], s=14, linewidths=0, zorder=1)
        segs, cols, zs = [], [], []
        for k, g in enumerate(G):
            hid = PF.hidden(surf, g, fwd)
            x, y = g @ right, g @ up
            ok = np.where(~(hid[:-1] | hid[1:]))[0]
            if not len(ok):
                continue
            dd = D[starts[k]:starts[k + 1]]
            segs.extend(np.stack([np.c_[x[ok], y[ok]], np.c_[x[ok + 1], y[ok + 1]]], axis=1))
            cols.extend(cmap(np.clip(0.5 * (dd[ok] + dd[ok + 1]) / vmax, 0, 1)))
            zs.extend(0.5 * (g[ok] + g[ok + 1]) @ fwd)
        oo = np.argsort(zs)
        ax.add_collection(LineCollection([segs[i] for i in oo], colors=[cols[i] for i in oo], linewidths=0.6, alpha=0.85, zorder=3))
        ax.set_aspect('equal'); ax.set_xlim(-0.62, 0.62)
        ax.set_ylim(-0.45, 1.2) if el < 60 else ax.set_ylim(-0.75, 0.85)
        ax.set_facecolor('#2a2a2a'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=12)
    smp = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
    cb = fig.colorbar(smp, ax=axs, shrink=0.55)
    cb.set_label('density: mm of hair stacked here (hairs per mm across the flow x %.4f mm2 / %.3f)' % (SFD.A_HAIR_MM2, SFD.PACKING))
    fig.suptitle('Hair density over the guide lines, %s level (%d guides, %.0f hairs each)' % (a.level.replace('_', ' '), len(G), hpg), fontsize=12)
    fig.savefig(os.path.join(a.out, 'density-heat-%s.png' % a.level), bbox_inches='tight', facecolor='white')
    rep = dict(level=a.level, density_T_mm_p5_50_95=np.round(np.percentile(D, [5, 50, 95]), 1).tolist(),
               by_z={'%.1f' % z: round(float(np.median(D[(X[:, 2] >= z) & (X[:, 2] < z + 0.1)])), 1) for z in np.arange(-0.4, 1.05, 0.1)
                     if ((X[:, 2] >= z) & (X[:, 2] < z + 0.1)).any()}, stages=SC.report())
    json.dump(rep, open(os.path.join(a.out, 'density-heat-%s.json' % a.level), 'w'), indent=1); print(json.dumps(rep))


if __name__ == '__main__':
    main()
