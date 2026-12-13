"""Diagnose how a guide set's lifted hair sits on the head: section cuts and measured ratios against curtain.jpg.

    python3 blender/hair/curtain/volume/diag_lift.py GUIDES.npz HEADMESH OUT_PREFIX [--label h83]

Writes OUT_PREFIX.png (sheet) and OUT_PREFIX.json (numbers). Measures, on the guides (the clump centres):
  1. Front silhouette of the hair over the head (max |x| per height, and the top) against the photo's hair outline,
     the photo mapped onto the head by hairline-to-chin (nested.to_hh).
  2. Coronal cut at the vertex (|y - y_vertex| < 4 mm) and sagittal cut 25 mm off the midline: every guide point in
     the slab, coloured by its root's distance from the part, with the scalp and the photo's outline.
  3. Per guide on the top of the head: its height over the scalp along its arc length (the lift profile): exit angle
     off the scalp, the peak height and where along it the peak falls, and the depth order: a hair rooted nearer the
     part is combed over the hairs rooted further out, so at any point its height must be greater (Lee & Ko 2001
     head-hull layers; Yuksel 2009 hair meshes: strands never cross between layers). Inversions are counted.
"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__)); CUR = os.path.dirname(HERE)
sys.path.insert(0, CUR)
import guides as GD  # noqa: E402

MM = GD.MM


def photo_outline(sheet, tr, img_path):
    from PIL import Image
    im = np.asarray(Image.open(img_path).convert('L'), float)
    L = sheet['landmarks']; u = sheet['unit']; H = abs(L[u['b']][1] - L[u['a']][1])
    yap, ych, x0 = L['bang_apex'][1], L['chin'][1], L['chin'][0]; k = tr / ((ych - yap) / H)
    hair = im < 200                                  # backdrop ~ 230+, hair 90 to 190
    rows = []
    for py in range(int(L['hair_top'][1]) - 5, int(L['chin'][1])):
        xs = np.where(hair[py])[0]
        xs = xs[(xs > 20) & (xs < im.shape[1] - 20)]
        if len(xs) < 4:
            continue
        z = tr - (py - yap) / H * k
        rows.append((z, (xs.min() - x0) / H * k, (xs.max() - x0) / H * k))
    return np.array(rows), dict(H=H, k=k, x0=x0, yap=yap)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('guides'); ap.add_argument('headmesh'); ap.add_argument('out')
    ap.add_argument('--label', default=''); ap.add_argument('--ref', default=os.path.join(CUR, 'ref-curtain.measure.json'))
    ap.add_argument('--img', default='/mnt/project-files/hair-rebuild/curtain-bangs/ref/curtain.jpg')
    a = ap.parse_args()
    d = np.load(a.guides)
    parts = GD.load_head(a.headmesh); V = parts[0][0]
    head = GD.measure_head(parts[0]); tr = head['trichion']
    G = d['guides'] / GD.M_PER_HH; R = d['roots'] / GD.M_PER_HH; side = d['side']; part = d['part']
    tree = cKDTree(V)
    sheet = json.load(open(a.ref))
    OL, mp = photo_outline(sheet, tr, a.img)

    # scalp normal by nearest skin point (outward from the head centre, refined)
    def height(P):
        dd, ii = tree.query(P)
        out = np.einsum('ij,ij->i', P - V[ii], (V[ii] - GD.HC)) >= 0
        return np.where(out, dd, -dd)

    res = {'label': a.label, 'guides': int(len(G))}
    # 1. silhouette over the head, z > tr - 0.1
    P = G[~np.isnan(G[..., 0])]
    zb = np.arange(tr - 0.25, P[:, 2].max() + 0.01, 0.01)
    sil = []
    for z in zb:
        s = P[np.abs(P[:, 2] - z) < 0.005]
        ph = OL[np.abs(OL[:, 0] - z) < 0.005]
        sk = V[np.abs(V[:, 2] - z) < 0.004]
        sil.append((z, np.abs(s[:, 0]).max() if len(s) else np.nan,
                    0.5 * (ph[:, 2] - ph[:, 1]).mean() if len(ph) else np.nan,
                    np.abs(sk[:, 0]).max() if len(sk) else np.nan))
    sil = np.array(sil)
    top_g = P[:, 2].max(); top_p = OL[:, 0].max(); top_s = V[:, 2].max()
    res['top_over_skull_mm'] = {'guides': round((top_g - top_s) * 219, 1), 'photo': round((top_p - top_s) * 219, 1)}
    res['halfwidth_gap_mm'] = [[round(z * 219, 0), round((g - p) * 219, 1)] for z, g, p, _ in sil if not np.isnan(g + p)][::3]

    # 3. lift profiles of guides rooted on the top of the head (root z > tr)
    top = [i for i in range(len(G)) if R[i, 2] > tr - 0.02]
    prof = []
    for i in top:
        g = G[i][~np.isnan(G[i][:, 0])]
        if len(g) < 5:
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
        h = height(g)
        on = s < 60 * MM
        if on.sum() < 4:
            continue
        k = np.argmax(h[on])
        t0 = g[min(2, len(g) - 1)] - g[0]; t0 /= np.linalg.norm(t0) + 1e-12
        n0 = g[0] - GD.HC; n0 /= np.linalg.norm(n0)
        exit_deg = np.degrees(np.arcsin(np.clip(np.dot(t0, n0), -1, 1)))
        # curvature over the first 60 mm: max turn per mm
        tt = np.diff(g[on], axis=0); tt /= np.linalg.norm(tt, axis=1)[:, None] + 1e-12
        ang = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', tt[1:], tt[:-1]), -1, 1)))
        ds = np.diff(s[on])[1:] * 219
        prof.append(dict(i=i, part=int(part[i]), dpart_mm=round(abs(R[i, 0]) * 219, 1), exit_deg=round(float(exit_deg), 1),
                         peak_mm=round(float(h[on][k] * 219), 1), peak_at_mm=round(float(s[on][k] * 219), 1),
                         turn_deg_per_mm_max=round(float((ang / np.maximum(ds, 1e-3)).max()), 2),
                         h30_mm=round(float(np.interp(30 * MM, s, h) * 219), 1), h60_mm=round(float(np.interp(60 * MM, s, h) * 219), 1)))
    res['lift'] = {k: [round(float(np.percentile([p[k] for p in prof], q)), 1) for q in (10, 50, 90)]
                   for k in ('exit_deg', 'peak_mm', 'peak_at_mm', 'h30_mm', 'h60_mm', 'turn_deg_per_mm_max')}
    res['lift_n'] = len(prof)

    # 2. coronal cut at the vertex: order inversions. Each guide crossing the plane y = y0 (above z tr): its height
    # over the scalp there, against its root's distance from the part
    y0 = V[np.argmax(V[:, 2]), 1]
    cuts = []
    for i in range(len(G)):
        g = G[i][~np.isnan(G[i][:, 0])]
        if len(g) < 3 or R[i, 2] < tr - 0.05:
            continue
        sy = np.sign(g[:, 1] - y0); j = np.where(sy[:-1] * sy[1:] < 0)[0]
        for jj in j[:1]:
            t = (y0 - g[jj, 1]) / (g[jj + 1, 1] - g[jj, 1]); q = g[jj] + t * (g[jj + 1] - g[jj])
            if q[2] > tr:
                cuts.append((i, q[0], q[2], float(height(q[None])[0]), abs(R[i, 0]), side[i]))
    cuts = np.array(cuts)
    inv, tot = 0, 0
    if len(cuts):
        for sd in (-1, 1):
            C = cuts[cuts[:, 5] == sd]
            for a_ in range(len(C)):
                for b_ in range(len(C)):
                    # a rooted nearer the part, both crossing the cut within 8 mm of each other across: a must be higher
                    if C[a_, 4] + 3 * MM < C[b_, 4] and abs(C[a_, 1] - C[b_, 1]) < 8 * MM:
                        tot += 1; inv += C[a_, 3] < C[b_, 3] - 1 * MM
    res['coronal_order'] = {'pairs': tot, 'inversions': int(inv), 'share': round(inv / max(tot, 1), 3)}
    json.dump(res, open(a.out + '.json', 'w'), indent=1)

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(22, 6.5))
    # front silhouette
    sk = V[np.abs(V[:, 1] - y0) < 0.01]
    ax[0].scatter(sk[:, 0] * 219, sk[:, 2] * 219, s=0.3, c='0.6')
    ax[0].plot(OL[:, 1] * 219, OL[:, 0] * 219, 'r-', lw=1, label='photo outline')
    ax[0].plot(OL[:, 2] * 219, OL[:, 0] * 219, 'r-', lw=1)
    ax[0].plot(sil[:, 1] * 219, sil[:, 0] * 219, 'b-', lw=1.5, label='guides max |x|'); ax[0].plot(-sil[:, 1] * 219, sil[:, 0] * 219, 'b-', lw=1.5)
    ax[0].set_aspect('equal'); ax[0].set_ylim((tr - 0.3) * 219, (top_p + 0.05) * 219); ax[0].legend(fontsize=8)
    ax[0].set_title(f'{a.label} front outline vs photo (mm)')
    # coronal cut
    sl = V[np.abs(V[:, 1] - y0) < 0.003]
    ax[1].scatter(sl[:, 0] * 219, sl[:, 2] * 219, s=0.5, c='0.5')
    Pc = [];
    for i in range(len(G)):
        g = G[i][~np.isnan(G[i][:, 0])]; m = np.abs(g[:, 1] - y0) < 4 * MM
        if m.any(): Pc.append(np.c_[g[m], np.full(m.sum(), abs(R[i, 0]) * 219)])
    if Pc:
        Pc = np.concatenate(Pc); sc = ax[1].scatter(Pc[:, 0] * 219, Pc[:, 2] * 219, s=4, c=Pc[:, 3], cmap='viridis_r')
        plt.colorbar(sc, ax=ax[1], label='root distance from part (mm)')
    ax[1].plot(OL[:, 1] * 219, OL[:, 0] * 219, 'r-', lw=1); ax[1].plot(OL[:, 2] * 219, OL[:, 0] * 219, 'r-', lw=1)
    ax[1].set_aspect('equal'); ax[1].set_ylim((tr - 0.1) * 219, (top_p + 0.04) * 219); ax[1].set_xlim(-110, 110)
    ax[1].set_title(f'coronal cut at the vertex; inversions {inv}/{tot}')
    # lift profiles
    for i in top[::max(1, len(top) // 60)]:
        g = G[i][~np.isnan(G[i][:, 0])]
        if len(g) < 5: continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]; m = s < 90 * MM
        ax[2].plot(s[m] * 219, height(g[m]) * 219, lw=0.7, c=plt.cm.viridis_r(min(abs(R[i, 0]) * 219 / 60, 1)))
    zz = np.linspace(tr, top_s, 5)
    ax[2].set_title('height over scalp along the guide (first 90 mm)'); ax[2].set_xlabel('mm from root'); ax[2].set_ylabel('mm')
    ax[2].axhline(GD.shell_mm(1.0), c='r', ls='--', lw=0.8, label='photo shell at vertex'); ax[2].legend(fontsize=8)
    # sagittal side outline
    ax[3].scatter(V[np.abs(V[:, 0] - 0.11) < 0.004][:, 1] * 219, V[np.abs(V[:, 0] - 0.11) < 0.004][:, 2] * 219, s=0.4, c='0.5')
    Ps = P[np.abs(P[:, 0] - 0.11) < 0.02]
    ax[3].scatter(Ps[:, 1] * 219, Ps[:, 2] * 219, s=1, c='b')
    ax[3].set_aspect('equal'); ax[3].set_ylim((tr - 0.3) * 219, (top_p + 0.04) * 219); ax[3].set_title('sagittal cut 24 mm off the midline')
    fig.tight_layout(); fig.savefig(a.out + '.png', dpi=80)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
