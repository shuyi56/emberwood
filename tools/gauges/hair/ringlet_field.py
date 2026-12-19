"""Ringlet field of a groom: the local helix each lock traces (radius, pitch, handedness) from its curvature and torsion.

    python3 tools/gauges/hair/ringlet_field.py GROOM.npz OUT.png [--locks 1,2] [--json OUT.json] [--below Z_HH]

A space curve with curvature k and torsion t is locally a helix of radius k/(k^2+t^2) and pitch 2*pi*t/(k^2+t^2),
right-handed where t > 0 (do Carmo, Differential Geometry of Curves and Surfaces, 1.5; the same reading as the hair
fibre helix in Bertails et al. 2006, "Super-helices"). Curvature and torsion come from discrete derivatives over a
window of WIN_MM, so the strand's own wave reads, not the node noise. A planar wave has t near 0 (an infinite pitch):
it reads as an S-wave; a ringlet has a steady t of one sign.
"""
import argparse, json
import numpy as np

MM = 1 / 219.0
WIN_MM = 12.0


def frames(P, win_mm):
    """Curvature and torsion (1/mm) along P (HH units), smoothed over win_mm."""
    Q = P / MM
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    t = np.linspace(0, s[-1], len(Q))
    Q = np.stack([np.interp(t, s, Q[:, d]) for d in range(3)], 1)
    ds = t[1] - t[0]
    w = max(1, int(round(win_mm / ds / 2)))
    ker = np.ones(2 * w + 1) / (2 * w + 1)
    Q = np.stack([np.convolve(np.pad(Q[:, d], w, mode='edge'), ker, 'valid') for d in range(3)], 1)
    d1 = np.gradient(Q, ds, axis=0); d2 = np.gradient(d1, ds, axis=0); d3 = np.gradient(d2, ds, axis=0)
    c = np.cross(d1, d2)
    k = np.linalg.norm(c, axis=1) / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-18)
    tau = np.einsum('ij,ij->i', c, d3) / np.maximum(np.linalg.norm(c, axis=1) ** 2, 1e-18)
    e = 3 * w
    return k[e:-e], tau[e:-e], Q[e:-e] * MM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('groom'); ap.add_argument('out')
    ap.add_argument('--locks', default='1,2'); ap.add_argument('--json', default=None)
    ap.add_argument('--below', type=float, default=0.036, help='only below this height (HH), default the jaw')
    a = ap.parse_args()
    g = np.load(a.groom); X = g['X']; lock = g['lock']
    sel = np.isin(lock, [int(s) for s in a.locks.split(',')])
    rows = []
    pts, col = [], []
    for i in np.where(sel)[0]:
        k, t, Pq = frames(X[i], WIN_MM)
        z = Pq[:, 2]
        m = z < a.below
        if m.sum() < 5:
            continue
        den = k ** 2 + t ** 2 + 1e-18
        r = k / den; pitch = 2 * np.pi * t / den
        rows.append(dict(lock=int(lock[i]), r=np.median(r[m]), pitch=np.median(np.abs(pitch[m])),
                         hand=float(np.mean(np.sign(t[m]))), kappa=np.median(k[m])))
        pts.append(Pq[m]); col.append(np.sign(t[m]) * np.minimum(1, np.abs(t[m]) / (k[m] + 1e-9)))
    out = {}
    for L in sorted(set(r['lock'] for r in rows)):
        R = [r for r in rows if r['lock'] == L]
        f = lambda key: [round(float(v), 1) for v in np.percentile([r[key] for r in R], [10, 50, 90])]
        out[L] = dict(locks=len(R), radius_mm=f('r'), pitch_mm=f('pitch'), handedness_mean=round(float(np.mean([r['hand'] for r in R])), 2),
                      steady_hand_share=round(float(np.mean([abs(r['hand']) > 0.5 for r in R])), 2),
                      curvature_per_mm=[round(float(v), 4) for v in np.percentile([r['kappa'] for r in R], [10, 50, 90])])
    print(json.dumps(out, indent=1))
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 7))
    for P, c in zip(pts, col):
        ax[0].scatter(P[:, 0] / MM, P[:, 2] / MM, c=c, cmap='coolwarm', vmin=-1, vmax=1, s=1)
        ax[1].scatter(P[:, 1] / MM, P[:, 2] / MM, c=c, cmap='coolwarm', vmin=-1, vmax=1, s=1)
    ax[0].set_title('front: twist t/k (red right-handed, blue left, white planar)'); ax[0].set_aspect('equal')
    ax[1].set_title('side'); ax[1].set_aspect('equal')
    for L, c in zip(out, ['C0', 'C1']):
        R = [r for r in rows if r['lock'] == L]
        ax[2].scatter([r['r'] for r in R], [r['pitch'] for r in R], s=8, c=c, label=f'lock {L}')
    ax[2].set_xlabel('local helix radius mm'); ax[2].set_ylabel('pitch mm'); ax[2].set_xlim(0, 60); ax[2].set_ylim(0, 400); ax[2].legend()
    ax[2].set_title('per strand (median below the jaw)')
    fig.tight_layout(); fig.savefig(a.out, dpi=90)


if __name__ == '__main__':
    main()
