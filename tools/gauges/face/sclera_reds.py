"""The eye white's reds measured the same way on the reference photo and on the sclera map (sclera_tex.py): the white's
tint (CIELAB a*, b*) and the share of it covered by vessels in 1 mm rings of front-view distance from the pupil's axis, nose
and temple sides, and the vessels' widths and contrast. John's rule: measure the reference, build, measure the model the
same way, list the gaps.

    python3 tools/gauges/face/sclera_reds.py photo PHOTO.png CX CY IRIS_R_PX POLY_JSON     (the reference)
    python3 tools/gauges/face/sclera_reds.py model [CACHE]                                  (the map, drawn front-on at 49 px/mm)
"""
import json, sys, os
import numpy as np
from scipy import ndimage as nd

PX_MM = 49.1          # the photo's scale (iris 11.7 mm across = 574 px)
RINGS = [(6.2, 7), (7, 8), (8, 9), (9, 10), (10, 11)]


def lab(rgb_lin):
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]); X = rgb_lin @ M.T / np.array([0.9505, 1, 1.089])
    f = np.where(X > 0.008856, np.cbrt(X), 7.787 * X + 16 / 116); return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def measure(Lb, dx, rr, scl, mm=PX_MM):
    a = Lb[..., 1]; bg = nd.median_filter(a, size=int(0.6 * mm)); ves = scl & (a - bg > 4); out = {}
    for side, sg in (('nasal', 1), ('temporal', -1)):
        for r0, r1 in RINGS:
            k = scl & (sg * dx > 0) & (rr >= r0) & (rr < r1)
            if k.sum() < 200: continue
            kv = k & ves
            dd = a[k] - bg[k]
            out['%s %.0f-%.0f' % (side, r0, r1)] = dict(faint=round(100 * float(((dd > 1.5) & (dd <= 4)).mean()), 1), a=round(float(np.median(bg[k])), 1), b=round(float(np.median(Lb[k & ~ves, 2])), 1), cover=round(100 * float(ves[k].mean()), 1),
                                                        dL=round(float(np.median(Lb[kv, 0]) - np.median(Lb[k & ~ves, 0])), 1) if kv.sum() > 20 else None,
                                                        da=round(float(np.median(a[kv] - bg[kv])), 1) if kv.sum() > 20 else None)
    from skimage.morphology import skeletonize
    sk = skeletonize(ves); dt = nd.distance_transform_edt(ves); w = 2 * dt[sk] / mm * 1000
    out['width_um'] = dict(p50=round(float(np.percentile(w, 50))), p90=round(float(np.percentile(w, 90)))) if len(w) else None
    return out, ves


def photo(path, cx, cy, rpx, poly):
    from PIL import Image
    from matplotlib.path import Path
    im = np.asarray(Image.open(path).convert('RGB')).astype(float) / 255; li = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)
    mm = rpx / 5.85; H, W = im.shape[:2]; yy, xx = np.mgrid[:H, :W]; dx = (xx - cx) / mm; dy = (cy - yy) / mm; rr = np.hypot(dx, dy)
    inside = Path(poly).contains_points(np.c_[xx.ravel(), yy.ravel()]).reshape(H, W); Lb = lab(li); scl = inside & (rr > 6.15) & (Lb[..., 0] > 45)
    return measure(Lb, dx, rr, scl, mm)


def model(cache=None, blur_px=1.2):
    """the map seen front-on at the photo's scale, slightly blurred as the photo's optics are (EXPERIMENTAL 1.2 px)"""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'blender', 'face'))
    import sclera_tex as ST
    b = ST.cached(cache)[0] if cache else ST.build(); A = b['albedo']; n = A.shape[0]
    half = 12.5; g = np.arange(-half, half, 1 / PX_MM); X, Y = np.meshgrid(g, -g); rr = np.hypot(X, Y); ok = rr < ST.R * 0.995
    th = np.arcsin(np.clip(rr / ST.R, 0, 1)); ph = np.arctan2(Y, X); r = th / (np.pi / 2)
    u = ((0.5 + 0.5 * r * np.cos(ph)) * n).astype(int).clip(0, n - 1); v = ((0.5 + 0.5 * r * np.sin(ph)) * n).astype(int).clip(0, n - 1)
    img = A[v, u]
    if blur_px: img = np.stack([nd.gaussian_filter(img[..., c], blur_px) for c in range(3)], -1)
    Lb = lab(img); scl = ok & (rr > 6.15) & (np.abs(Y) < 4.5)      # (the white an opening of about 10 mm shows)
    return measure(Lb, X, rr, scl)


if __name__ == '__main__':
    if sys.argv[1] == 'photo':
        o, _ = photo(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), json.load(open(sys.argv[6])))
    else:
        o, _ = model(sys.argv[2] if len(sys.argv) > 2 else None)
    print(json.dumps(o, indent=0))
