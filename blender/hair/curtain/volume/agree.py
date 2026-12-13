"""Agreement gauge: do neighbouring guides agree, so the hair grown between them has no ridges?

    python3 blender/hair/curtain/volume/agree.py GUIDES.npz HEADMESH OUT_PREFIX [--parts 1] [--label v02]

Two measures, on the long hair (part 1) unless --parts says otherwise:
  1. Direction disagreement: every pair of points on different guides of the same side that lie within 4 mm of each
     other, the angle between their tangents (a smooth field gives near-parallel neighbours: Yu 2001, Fu 2007). Split
     on the head (height over the skin < 45 mm) and below it. p50 and p90 in degrees, and the share over 20 deg.
     Guides of different layers (the npz's `layer`, compose.py) are grown apart in Blender, so only pairs in the same
     layer count.
  2. Ridges on the head: the hair's outer surface (the largest height over the skin per 3 deg x 3 deg bin of
     azimuth and elevation round the head's centre) less the same surface smoothed over 4 bins (about 15 mm). RMS and
     p95 in mm, and a map (OUT_PREFIX.png).
"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import guides as GD  # noqa: E402
MM = GD.MM


def gauge(G, side, part, V, parts_used=(1,), layer=None):
    tree = cKDTree(V)
    P, Tn, S, I = [], [], [], []
    for i, g in enumerate(G):
        if part[i] not in parts_used:
            continue
        g = g[~np.isnan(g[:, 0])]
        if len(g) < 4:
            continue
        g = GD.resample(g, 2 * MM)
        t = np.gradient(g, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
        P.append(g[1:]); Tn.append(t[1:]); S.append(np.full(len(g) - 1, side[i] * 10 + (0 if layer is None else layer[i]))); I.append(np.full(len(g) - 1, i))
    P, Tn, S, I = map(np.concatenate, (P, Tn, S, I))
    dd, kk = tree.query(P)
    h = np.einsum('ij,ij->i', P - V[kk], (V[kk] - GD.HC) / np.linalg.norm(V[kk] - GD.HC, axis=1)[:, None])
    onhead = (h < 45 * MM) & (P[:, 2] > 0.45)
    T = cKDTree(P); pr = T.query_pairs(4 * MM, output_type='ndarray')
    a, b = pr[:, 0], pr[:, 1]
    ok = (I[a] != I[b]) & (S[a] == S[b])
    a, b = a[ok], b[ok]
    ang = np.degrees(np.arccos(np.clip(np.abs(np.einsum('ij,ij->i', Tn[a], Tn[b])), 0, 1)))
    res = {}
    for nm, m in (('on_head', onhead[a] & onhead[b]), ('below_head', ~onhead[a] & ~onhead[b])):
        x = ang[m]
        res['dir_' + nm] = dict(pairs=int(len(x)), p50=round(float(np.percentile(x, 50)), 1), p90=round(float(np.percentile(x, 90)), 1),
                               over20=round(float((x > 20).mean()), 3))
    # ridge map on the head
    D = P[onhead] - GD.HC
    az = np.degrees(np.arctan2(D[:, 0], -D[:, 1])); el = np.degrees(np.arctan2(D[:, 2], np.hypot(D[:, 0], D[:, 1])))
    ab = np.arange(-180, 181, 3); eb = np.arange(-40, 91, 3)
    ia = np.clip(np.digitize(az, ab) - 1, 0, len(ab) - 2); ie = np.clip(np.digitize(el, eb) - 1, 0, len(eb) - 2)
    H = np.full((len(eb) - 1, len(ab) - 1), np.nan)
    np.fmax.at(H, (ie, ia), h[onhead] * 219)
    known = ~np.isnan(H)
    Hf = np.where(known, H, 0.0); w = gaussian_filter(known.astype(float), 4, mode='wrap'); Hs = gaussian_filter(Hf, 4, mode='wrap') / np.maximum(w, 1e-6)
    R = np.where(known, H - Hs, np.nan)
    r = R[known]
    res['ridge_mm'] = dict(bins=int(known.sum()), rms=round(float(np.sqrt(np.mean(r ** 2))), 2), p95=round(float(np.percentile(np.abs(r), 95)), 2))
    return res, (ab, eb, H, R)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('guides'); ap.add_argument('headmesh'); ap.add_argument('out')
    ap.add_argument('--parts', default='1'); ap.add_argument('--label', default='')
    a = ap.parse_args()
    d = np.load(a.guides); parts = GD.load_head(a.headmesh); V = parts[0][0]
    res, (ab, eb, H, R) = gauge(d['guides'] / GD.M_PER_HH, d['side'], d['part'], V, tuple(int(v) for v in a.parts.split(',')), d['layer'] if 'layer' in d.files else None)
    res['label'] = a.label
    json.dump(res, open(a.out + '.json', 'w'), indent=1); print(json.dumps(res))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(16, 5))
    ex = [ab[0], ab[-1], eb[0], eb[-1]]
    im = ax[0].imshow(H, origin='lower', extent=ex, aspect='auto', cmap='viridis'); plt.colorbar(im, ax=ax[0], label='outer height over skin (mm)')
    im = ax[1].imshow(R, origin='lower', extent=ex, aspect='auto', cmap='RdBu_r', vmin=-8, vmax=8); plt.colorbar(im, ax=ax[1], label='ridge: height less smoothed (mm)')
    for x in ax:
        x.set_xlabel('azimuth (deg, 0 = face, + her left)'); x.set_ylabel('elevation (deg)')
    ax[0].set_title(f'{a.label} outer surface of the guides on the head')
    ax[1].set_title(f'{a.label} ridges: RMS {res["ridge_mm"]["rms"]} mm, p95 {res["ridge_mm"]["p95"]} mm')
    fig.tight_layout(); fig.savefig(a.out + '.png', dpi=80)


if __name__ == '__main__':
    main()
