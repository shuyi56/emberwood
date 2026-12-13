#!/usr/bin/env python3
"""Plane breaks on the face: narrow bands of curvature that light picks up as lines (John 2026-12-12, the nasolabial folds).

The head is rasterised from the front (orthographic, S pixels per mm) with its vertex normals; the curvature is the
divergence of the normal in the image plane (1/mm, + convex). A plane break is curvature that changes over a few mm:
the band strength is the curvature minus its own Gaussian mean (sigma BROAD mm). Reported inside cheek_fair's mask:
the band's median, 90th and 99th percentile (1/mm), and the broad form's RMS (which a fix should leave alone).

    python3 tools/gauges/face/plane_breaks.py GUIDE_FACE.npz [OUT.png] [--key V0]
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'blender', 'face'))
S = 5; BOX = (-55.0, 55.0, -88.0, -8.0); BROAD = 4.0


def vnormals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for t in range(3): np.add.at(N, F[:, t], fn)
    return N / np.linalg.norm(N, axis=1)[:, None].clip(1e-9)


def raster(V, F, val, box=BOX, s=S):
    x0, x1, y0, y1 = box; W = int((x1 - x0) * s); H = int((y1 - y0) * s); img = np.full((H, W, val.shape[1]), np.nan); zb = np.full((H, W), -1e9)
    c = V[F].mean(1); m = (c[:, 0] > x0 - 2) & (c[:, 0] < x1 + 2) & (c[:, 1] > y0 - 2) & (c[:, 1] < y1 + 2) & (c[:, 2] > 50)
    for f in F[m]:
        p = V[f]; px = (p[:, 0] - x0) * s; py = (y1 - p[:, 1]) * s
        a0 = int(max(np.floor(px.min()), 0)); a1 = int(min(np.ceil(px.max()), W - 1)); b0 = int(max(np.floor(py.min()), 0)); b1 = int(min(np.ceil(py.max()), H - 1))
        if a1 < a0 or b1 < b0: continue
        d = (py[1] - py[2]) * (px[0] - px[2]) + (px[2] - px[1]) * (py[0] - py[2])
        if abs(d) < 1e-12: continue
        gx, gy = np.meshgrid(np.arange(a0, a1 + 1) + 0.5, np.arange(b0, b1 + 1) + 0.5)
        w0 = ((py[1] - py[2]) * (gx - px[2]) + (px[2] - px[1]) * (gy - py[2])) / d; w1 = ((py[2] - py[0]) * (gx - px[2]) + (px[0] - px[2]) * (gy - py[2])) / d; w2 = 1 - w0 - w1
        z = w0 * p[0, 2] + w1 * p[1, 2] + w2 * p[2, 2]; sub = zb[b0:b1 + 1, a0:a1 + 1]; ok = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6) & (z > sub); sub[ok] = z[ok]
        v = w0[..., None] * val[f[0]] + w1[..., None] * val[f[1]] + w2[..., None] * val[f[2]]; img[b0:b1 + 1, a0:a1 + 1][ok] = v[ok]
    return img


def gauge(V, F, mask=None):
    from scipy.ndimage import gaussian_filter
    import cheek_fair as CF
    im = raster(V, F, np.c_[vnormals(V, F), CF.mask(V)]); ok = ~np.isnan(im[..., 0]); a = np.nan_to_num(im)
    curv = (np.gradient(a[..., 0], axis=1) - np.gradient(a[..., 1], axis=0)) * S
    from scipy.ndimage import binary_erosion
    broad = gaussian_filter(curv, BROAD * S); band = curv - broad; m = binary_erosion(ok, iterations=3 * S) & (a[..., 3] > 0.3) if mask is None else mask      # (3 mm in from the outline)
    q = np.abs(band[m]); return dict(band_median=round(float(np.median(q)), 4), band_p90=round(float(np.percentile(q, 90)), 4), band_p99=round(float(np.percentile(q, 99)), 4),
                broad_rms=round(float(np.sqrt((broad[m] ** 2).mean())), 4), pixels=int(m.sum())), curv, band, m


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; key = sys.argv[sys.argv.index('--key') + 1] if '--key' in sys.argv else 'V'
    g = np.load(a[0]); r, curv, band, m = gauge(np.asarray(g[key], float), g['F']); print(r)
    if len(a) > 1:
        from PIL import Image
        c = np.clip(curv / 0.12, -1, 1) * 0.5 + 0.5; rgb = np.stack([c, c, c], -1); rgb[~m] *= 0.75
        Image.fromarray((rgb * 255).astype(np.uint8)).save(a[1])
