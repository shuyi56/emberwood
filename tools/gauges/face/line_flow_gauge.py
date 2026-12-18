#!/usr/bin/env python3
"""Line flow gauge: do the face's lines read as one? (John 2026-12-14: "Everything must connect ... all the lines of
the face read as one"; "a proper face: the skin follows the cheeks".)

    python3 tools/gauges/face/line_flow_gauge.py OUT.png GEO.json [GEO2.json ...] [--ref GEO0.json]

For each head (eye_mould's geo.json), seen from the front (orthographic, S px per mm) over the eyes and cheeks:
  * zebra: reflection lines (stripes of the normal's direction), the surfacing check for continuity: a stripe that
    kinks is a crease (tangent break), one that jumps sideways is a step.
  * band: plane breaks (plane_breaks.py's measure): the curvature less its own 4 mm mean, 1/mm. Lines the light
    picks up. Real faces have them at the lid crease and the lash line and nowhere else in this box.
Numbers, in a mask round each eye from RING_IN to RING_OUT mm off the pupil's axis (the lids and opening left out):
band p90 and p99 (1/mm) and, per sector (up, ear, down, nose), the p95. --ref prints each head's numbers over the
reference's. The eyelid itself is inside RING_IN, so a clean ring is the socket's surround reading as one surface.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plane_breaks as PB

K = 219 / 8.6; S = 5; BROAD = 4.0; RING_IN, RING_OUT = 11.0, 34.0


def load(p):
    d = json.load(open(p)); V = np.array(d['nt']['v'], float).reshape(-1, 3) * K; F = np.array(d['nt']['f']).reshape(-1, 3)
    cs = []
    for e in d['eyes']:
        E = np.array(e['v'], float).reshape(-1, 3) * K; cs.append((E.min(0) + E.max(0)) / 2)
    return V, F, np.array(cs)


def measure(V, F, cs):
    from scipy.ndimage import gaussian_filter
    cy = cs[:, 1].mean(); box = (-78.0, 78.0, cy - 62.0, cy + 40.0); x0, x1, y0, y1 = box
    im = PB.raster(V, F, PB.vnormals(V, F), box=box, s=S); ok = ~np.isnan(im[..., 0]); a = np.nan_to_num(im)
    curv = (np.gradient(a[..., 0], axis=1) - np.gradient(a[..., 1], axis=0)) * S
    band = curv - gaussian_filter(curv, BROAD * S)
    H, W = ok.shape; X = x0 + (np.arange(W) + 0.5) / S; Y = y1 - (np.arange(H) + 0.5) / S; X, Y = np.meshgrid(X, Y)
    out = dict(); ring = np.zeros_like(ok)
    for c in cs:
        side = np.sign(c[0]); rho = np.hypot(X - c[0], Y - c[1]); th = np.degrees(np.arctan2(Y - c[1], side * (X - c[0]))) % 360
        m = ok & (rho > RING_IN) & (rho < RING_OUT) & (side * X > 3.0); ring |= m; q = np.abs(band[m])
        r = dict(p90=round(float(np.percentile(q, 90)), 4), p99=round(float(np.percentile(q, 99)), 4))
        for nm, lo, hi in (('ear', 315, 45), ('up', 45, 135), ('nose', 135, 225), ('down', 225, 315)):
            s_ = m & (((th >= lo) & (th < hi)) if lo < hi else ((th >= lo) | (th < hi))); r[nm] = round(float(np.percentile(np.abs(band[s_]), 95)), 4) if s_.any() else None
        out['right' if side < 0 else 'left'] = r
    zeb = 0.5 + 0.5 * np.sign(np.sin(40.0 * np.arctan2(a[..., 1] + 0.35, a[..., 2] + 1e-9)) * np.sin(40.0 * np.arctan2(a[..., 0], a[..., 2] + 1e-9) + 1.0))
    zeb = np.where(ok, 0.5 + 0.5 * np.sin(55.0 * (a[..., 1] * 0.8 + a[..., 0] * 0.6)), 0.3)
    return out, band, zeb, ok, ring


def main(a):
    ref = a[a.index('--ref') + 1] if '--ref' in a else None; a = [x for x in a if x != '--ref' and x != ref]; out, geos = a[0], a[1:]
    if ref: geos = [ref] + geos
    from PIL import Image, ImageDraw
    rows = []; res = {}
    for g in geos:
        r, band, zeb, ok, ring = measure(*load(g)); res[g] = r
        b = np.clip(band / 0.10, -1, 1); rgb = np.stack([1 - np.maximum(-b, 0), 1 - np.abs(b), 1 - np.maximum(b, 0)], -1); rgb[~ok] = 0.3; rgb[ok & ~ring] *= 0.8
        z = np.stack([zeb] * 3, -1); row = np.concatenate([z, np.full((z.shape[0], 8, 3), 1.0), rgb], 1); im = Image.fromarray((row * 255).astype(np.uint8))
        ImageDraw.Draw(im).text((8, 6), '%s   left eye: p90 %.3f p99 %.3f | up %.3f ear %.3f down %.3f nose %.3f' % (g, r['left']['p90'], r['left']['p99'], r['left']['up'], r['left']['ear'], r['left']['down'], r['left']['nose']), fill=(255, 40, 40))
        rows.append(im)
    W = max(i.size[0] for i in rows); sheet = Image.new('RGB', (W, sum(i.size[1] for i in rows) + 6 * (len(rows) - 1)), 'white'); y = 0
    for i in rows: sheet.paste(i, (0, y)); y += i.size[1] + 6
    sheet.save(out); json.dump(res, open(os.path.splitext(out)[0] + '.json', 'w'), indent=1)
    for g in geos: print(g, json.dumps(res[g]['left']))


if __name__ == '__main__':
    main(sys.argv[1:])
