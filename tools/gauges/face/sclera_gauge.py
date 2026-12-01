"""Sclera gauge: measures a front view of an eye (photo or render) in units of the iris radius.

  python3 sclera_gauge.py IMAGE cx cy R nasal_x nasal_y temporal_x temporal_y [--out sheet.png]

  - limbus: mean L* along rays 0..35 deg below horizontal on both sides (the lids hide the top), from 0.5R to 1.6R.
    The edge is refined to the steepest rise; width is the 10-90 % rise in R units; ring = how far the ring's darkest
    L* falls below the iris body (0.55-0.75R).
  - bands: L*, a*, b* of the white along the line limbus -> corner, at t 0-0.2, 0.4-0.6, 0.75-0.9 (75th percentile of L
    in a small window, so lashes and vessels do not drag it), each side. L is also given relative to the brightest band.
  - vessels: in the white (L* > 60 and outside 1.08R, inside the eye's corner line box), the std of L* high-pass (minus a
    Gaussian of sigma 0.05R) and the share of pixels whose a* is 6 or more above the local mean (red streaks).
  - clip: share of the white at L* >= 99 (a clipped photo cannot show the white's real tone).
"""
import json, sys, math
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def srgb_to_lab(rgb):
    c = rgb / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    return np.stack([L, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def gauge(path, cx, cy, R, nas, tem):
    rgb = np.asarray(Image.open(path).convert('RGB')).astype(float)
    lab = srgb_to_lab(rgb)
    L = lab[..., 0]
    H, W = L.shape
    rs = np.linspace(0.5, 1.6, 111)
    prof = []
    for side in (-1, 1):
        for ang in np.radians(np.arange(0, 36, 5)):
            xs = cx + side * rs * R * math.cos(ang)
            ys = cy + rs * R * math.sin(ang)
            prof.append(ndi.map_coordinates(L, [ys, xs], order=1, mode='nearest'))
    p = np.median(np.array(prof), 0)
    ps = ndi.gaussian_filter1d(p, 1.0)
    win = (rs > 0.85) & (rs < 1.25)
    gi = np.gradient(ps)
    k = np.argmax(np.where(win, gi, -1e9))
    edge = rs[k]
    body = np.median(p[(rs > 0.55) & (rs < 0.75)])
    ring = p[(rs > 0.8) & (rs < edge + 0.02)].min()
    white = np.median(p[(rs > edge + 0.12) & (rs < edge + 0.35)])
    lo = ring + 0.1 * (white - ring)
    hi = ring + 0.9 * (white - ring)
    i0 = k
    while i0 > 0 and ps[i0] > lo: i0 -= 1
    i1 = k
    while i1 < len(rs) - 1 and ps[i1] < hi: i1 += 1
    out = {'image': path, 'R_px': R, 'limbus': {'edge_R': round(float(edge), 3), 'width_10_90_R': round(float(rs[i1] - rs[i0]), 3),
           'iris_body_L': round(float(body), 1), 'ring_L': round(float(ring), 1), 'ring_below_body_L': round(float(body - ring), 1),
           'white_near_L': round(float(white), 1)}, 'profile': {'r': rs.round(3).tolist(), 'L': p.round(2).tolist()}}
    bands = {}
    for nm, (qx, qy) in (('nasal', nas), ('temporal', tem)):
        side = 1 if qx > cx else -1
        sx, sy = cx + side * edge * R * 1.05, cy
        res = {}
        for bn, (t0, t1) in (('near', (0.0, 0.2)), ('mid', (0.4, 0.6)), ('corner', (0.75, 0.9))):
            vals = []
            for t in np.linspace(t0, t1, 9):
                x, y = sx + (qx - sx) * t, sy + (qy - sy) * t
                w = max(2, int(0.04 * R))
                patch = lab[int(y) - w:int(y) + w + 1, int(x) - w:int(x) + w + 1].reshape(-1, 3)
                pl = np.percentile(patch[:, 0], 75)
                sel = patch[np.abs(patch[:, 0] - pl) < 4]
                vals.append(sel.mean(0))
            v = np.mean(vals, 0)
            res[bn] = [round(float(z), 1) for z in v]
        bands[nm] = res
    Lmax = max(b[0] for s in bands.values() for b in s.values())
    for s in bands.values():
        for b in s.values():
            b.append(round(b[0] - Lmax, 1))
    out['bands_Lab_dLrel'] = bands
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.hypot(xx - cx, yy - cy) / R
    xl, xr = min(nas[0], tem[0]), max(nas[0], tem[0])
    m = (L > 60) & (rr > edge + 0.08) & (xx > xl + 0.15 * R) & (xx < xr - 0.15 * R) & (np.abs(yy - cy) < 0.9 * R)
    hp = L - ndi.gaussian_filter(L, 0.05 * R)
    ahp = lab[..., 1] - ndi.gaussian_filter(lab[..., 1], 0.15 * R)
    out['vessels'] = {'hp_std_L': round(float(hp[m].std()), 2), 'red_streak_share': round(float((ahp[m] > 6).mean()), 4), 'n_px': int(m.sum())}
    out['clip_share'] = round(float((L[m] >= 99).mean()), 3)
    return out


if __name__ == '__main__':
    a = sys.argv[1:]
    path = a[0]
    cx, cy, R, nx, ny, tx, ty = map(float, a[1:8])
    o = gauge(path, cx, cy, R, (nx, ny), (tx, ty))
    js = path.rsplit('.', 1)[0] + '.sclera.json'
    json.dump(o, open(js, 'w'), indent=1)
    o.pop('profile')
    print(json.dumps(o))
