#!/usr/bin/env python3
"""Eye fit: the lid settings that best reproduce a given eye curve (John 2026-12-18: "Work on a solver that finds the
best fit for some eye curve").

    python3 tools/solvers/face/eye_fit.py curve  TARGET.json OUT_DIR      a traced curve: {"points": [[x, y], ...]}, mm
    python3 tools/solvers/face/eye_fit.py geo    GEO.json    OUT_DIR      the wet line of a solved face (both eyes' frame
                                                                          from its info: centre c, radius r, side)
    python3 tools/solvers/face/eye_fit.py photo  IMAGE       OUT_DIR  --iris CX,CY,R  --side ear|left|right
    any mode: --free (the eye's limits opened to 6 sd), --brow [--tps MM] [--base GEO] (layer 2: the brow moved the least the eye needs)
                                                                          the opening traced from a front photo, scaled by
                                                                          the iris (11.7 mm across); optional
                                                                          --corners IX,IY,OX,OY: the canthi in px

The curve is the eye opening seen from the front, about the pupil's centre, x toward the ear, y up, in mm: the same
frame and the same model as lid_seat.outline(), which eye_mould builds the eye from. The fit's answer is therefore a
key=value line that eye_mould.py takes as it is (then the full face resolve).

The model (lid_seat.outline): the corners (enIn, enDown; openW, exUp) and each lid a cubic off the corner line through
MRD1 over the pupil (MRD2 under it) with its extreme at peakUp (lowLo) across from the pupil. Eight numbers.

The fit: least squares (scipy trust region reflective) of
  - the symmetric distance between the curves: every target point to the model's outline and every model point to the
    target's polyline, both densely sampled, so the corners must meet as well as the lids;
  - (robust: soft L1 past LOSS_MM, so a stray traced point does not drag a corner)
  - a weak pull of each number to the population mean, (x - mean) / sd x PRIOR mm, so a number the curve does not
    decide (a lid peak on a flat lid) stays typical instead of wandering;
inside hard bounds of 3 sd about the means (lid_seat.FREE gives each mean and one sd, with sources: van den Bosch 1999,
Rana 2023, Vaca 2021, Br J Ophthalmol 2023 107:6, PMC9029890).
OUT_DIR gets fit.json (the numbers, the key=value line, rms and worst distance, the error along each lid) and
overlay.png (target black, fit red, the corners and the pupil).
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lid_seat  # noqa: E402

KEYS = ('mrd1', 'mrd2', 'openW', 'enIn', 'enDown', 'exUp', 'peakUp', 'lowLo')
SD_BOUND = 3.0        # hard bounds, in sd about the mean
PRIOR = 0.05          # mm of residual per sd off the mean (E: chosen on synthetic curves: 0.15 pulled a 2 sd shape 0.6 mm back to the mean, 0.05 recovers every number within 0.25 mm under 0.15 mm noise)
CORNER_W = 5.0       # weight of a measured canthus against the curve's rms (E: a canthus read by eye on a gridded zoom is surer than the colour mask, which loses the shaded corners; at 1 the mask's short corners won and the width came out 2.6 mm narrow)
FREE_SD, FREE_PRIOR = 6.0, 0.005      # --free (John: "Let the eye vary as much as it can and then adjust brow to accommodate"): bounds at 6 sd, the mean only a tie-breaker
LOSS_MM = 0.5        # mm: past this a point's distance counts linearly, not squared (robust to a traced spike, E)
IRIS_MM = 11.7        # mm, the iris's diameter (horizontal visible iris, white to white: 11.71 +/- 0.42 mm, Ruefer et al. 2005)
K = 219.0 / 8.6       # mm per page unit


def stats():
    """mean and sd of each number, from lid_seat.FREE's (mean, mean - sd, mean + sd) (peakUp's range is not symmetric:
    its sd is the stated 0.45)"""
    m, s = {}, {}
    for k in KEYS:
        v = lid_seat.FREE[k]; m[k] = v[0]; s[k] = 0.45 if k == 'peakUp' else (v[2] - v[1]) / 2
    return m, s


def model_xy(pr, n=6):
    a, r = lid_seat.outline(pr); a = np.radians(np.asarray(a)); P = np.c_[r * np.cos(a), r * np.sin(a)]
    return densify(np.r_[P, P[:1]], n)


def densify(P, n):
    f = np.linspace(0, len(P) - 1, (len(P) - 1) * n + 1); i = np.minimum(f.astype(int), len(P) - 2); t = (f - i)[:, None]
    return P[i] * (1 - t) + P[i + 1] * t


def seg_dist(Q, P):
    """distance from each point Q to the polyline P (closed: P[-1] == P[0])"""
    from scipy.spatial import cKDTree
    A, B = P[:-1], P[1:]; tree = cKDTree((A + B) / 2); _, j = tree.query(Q, k=min(8, len(A)))
    a, b = A[j], B[j]; ab = b - a; t = np.clip(((Q[:, None] - a) * ab).sum(2) / np.maximum((ab * ab).sum(2), 1e-12), 0, 1)
    return np.linalg.norm(Q[:, None] - (a + ab * t[..., None]), axis=2).min(1)


def fit(T, shift=False, corners=None, free=False):
    """T: target curve points (N, 2), mm about the pupil, x to the ear. corners: ((x, y) inner, (x, y) outer), the
    measured canthi in the same frame, each held with weight CORNER_W. Returns the numbers and the residual info"""
    from scipy.optimize import least_squares
    m, s = stats(); T = np.asarray(T, float); sdb, prior = (FREE_SD, FREE_PRIOR) if free else (SD_BOUND, PRIOR)
    Tc = densify(np.r_[T, T[:1]], 4) if len(T) < 400 else np.r_[T, T[:1]]
    x0 = np.array([m[k] for k in KEYS] + ([0.0, 0.0] if shift else []))
    lo = np.array([m[k] - sdb * s[k] for k in KEYS] + ([-1.5, -1.5] if shift else []))
    hi = np.array([m[k] + sdb * s[k] for k in KEYS] + ([1.5, 1.5] if shift else []))
    sd = np.array([s[k] for k in KEYS]); xr = (Tc[:, 0].min() - 0.5, Tc[:, 0].max() + 0.5)
    if corners is not None: corners = np.asarray(corners, float)

    def res(x):
        pr = dict(zip(KEYS, x[:8])); off = x[8:10] if shift else np.zeros(2)
        try:
            M = model_xy(pr) + off
        except np.linalg.LinAlgError:
            return np.full(len(Tc) + 400 + 8, 10.0)
        d1 = seg_dist(Tc, M); Ms = M[::max(1, len(M) // 400)]
        d2 = seg_dist(Ms, Tc) * ((Ms[:, 0] > xr[0]) & (Ms[:, 0] < xr[1]))      # (only where the trace reaches: a trace that stops short of a corner says nothing past it)
        cr = []
        if corners is not None:
            ci = np.array([-pr['enIn'], -pr['enDown']]) + off; co = ci + np.array([pr['openW'], pr['exUp']])
            cr = CORNER_W * np.r_[ci - corners[0], co - corners[1]]
        return np.r_[d1 / math.sqrt(len(d1)), d2 / math.sqrt(len(d2)), cr, prior * (x[:8] - x0[:8]) / sd]
    t0 = time.time()
    r = least_squares(res, x0, bounds=(lo, hi), diff_step=1e-3, loss='soft_l1', f_scale=LOSS_MM / math.sqrt(len(Tc)), x_scale=np.r_[sd, [0.5, 0.5]] if shift else sd)
    pr = dict(zip(KEYS, [round(float(v), 3) for v in r.x[:8]])); off = r.x[8:10] if shift else np.zeros(2)
    M = model_xy(pr) + off; d1 = seg_dist(Tc, M)
    ang = np.degrees(np.arctan2(Tc[:, 1], Tc[:, 0]))
    info = dict(rms_mm=round(float(np.sqrt((d1 ** 2).mean())), 3), worst_mm=round(float(d1.max()), 3),
                upper_rms=round(float(np.sqrt((d1[Tc[:, 1] > 0] ** 2).mean())), 3) if (Tc[:, 1] > 0).any() else None,
                lower_rms=round(float(np.sqrt((d1[Tc[:, 1] <= 0] ** 2).mean())), 3) if (Tc[:, 1] <= 0).any() else None,
                worst_at_deg=round(float(ang[np.argmax(d1)]), 1), sd_off={k: round((pr[k] - m[k]) / s[k], 2) for k in KEYS},
                at_bound=[k for i, k in enumerate(KEYS) if r.x[i] <= lo[i] + 1e-6 or r.x[i] >= hi[i] - 1e-6],
                pupil_shift_mm=[round(float(v), 3) for v in off], seconds=round(time.time() - t0, 2), evaluations=int(r.nfev))
    return pr, info, M


# ---- layer 2: the brow, moved as the eye needs ----
# John 2026-12-18: "Let the eye vary for best fit and then adjust brow to accommodate". The eye's fit is free; the brow
# then follows the eye from where it is on the face the eye goes on (--base GEO's info.params):
#   over the pupil, pupil to the brow's lower border = MRD1 + TPS + BFS (upper lid platform show, brow fat span). MRD1
#   and TPS belong to the eye (the levator and the fold); BFS is the brow's own soft tissue, the fat pad and skin
#   between fold and brow, so it is kept and the brow moves by the eye's change in MRD1 + TPS, the whole brow at once
#   so its shape is kept;
#   its peak keeps its place against the outer corner (2.6 +/- 2.3 mm inside it, Vaca et al. 2021, PMC8830303), so a
#   wider or narrower eye carries the peak with its corner;
#   TPS:BFS is reported against women's 0.31 (men 0.20; UW Ophthalmology 2021, aesthetic eyelid measurements) but not
#   enforced: a band from it lifted the Warden's brow 6 mm for John's frontal photo, whose own brow sits at TPS:BFS 0.87;
#   eye_hollow's brow settings are the ridge's most forward line, half a 9.5 mm brow over the hair's lower border
#   (eye_region.BROW_UP: 15.8 + 4.75 = 20.5): lower border = ridge - 4.75.
BROW_HALF = 4.75; TPS_BFS_WOMEN = 0.31


def brow_for(pr, tps, base):
    """pr: the fitted eye; tps: its platform show (mm); base: the face's own params (eye and brow) the eye goes on"""
    import eye_hollow as EH
    b0 = {k: float(base[k]) for k in ('browEnds', 'browPeak', 'browPeakX')}
    ex0 = -base['enIn'] + base['openW']; ex1 = -pr['enIn'] + pr['openW']
    lower0 = float(EH.brow_up(0.0, b0)) - BROW_HALF; tps0 = float(base.get('lidShowUp', 3.71))
    bfs = lower0 - base['mrd1'] - tps0; shift = (pr['mrd1'] + tps) - (base['mrd1'] + tps0)
    out = dict(browEnds=round(b0['browEnds'] + shift, 2), browPeak=round(b0['browPeak'] + shift, 2), browPeakX=round(b0['browPeakX'] + ex1 - ex0, 2))
    rng = {k: EH.PARAMS[k][1:3] for k in out}
    return out, dict(tps=round(tps, 2), tps_before=round(tps0, 2), bfs_kept=round(bfs, 2), brow_shift_mm=round(shift, 2),
                     brow_lower_over_pupil_before=round(lower0, 2), brow_lower_over_pupil=round(lower0 + shift, 2),
                     tps_bfs=round(tps / max(bfs, 1e-6), 3), tps_bfs_women_mean=TPS_BFS_WOMEN,
                     peak_moved_with_corner_mm=round(ex1 - ex0, 2), outside_eye_hollow_range={k: rng[k] for k in out if not rng[k][0] <= out[k] <= rng[k][1]})


BASE_GEO = '/mnt/project-files/eye-catchlight/face-carved-geo.json'      # (the accepted Warden, carved: the face the eye goes on by default)


def fold_from_photo(A, cx, cy, rad, es, M):
    """the platform show over the pupil's middle third: the lid's fold (crease) is the deepest local minimum of the
    photo's grey, smoothed along x (thin lashes wash out, the long crease stays), 2.5 to 12 mm over the fitted margin"""
    from scipy import ndimage as nd
    S = nd.gaussian_filter(A, (1.2, 7)); mm = IRIS_MM / 2 / rad; up = M[M[:, 1] > 0]; t = []
    for xm in np.arange(-3, 3.5, 0.5):
        ym = up[np.argmin(abs(up[:, 0] - xm)), 1]; ys = np.arange(cy - (ym + 2.5) / mm, cy - (ym + 12) / mm, -1).astype(int)
        pf = S[ys, int(cx + es * xm / mm)]; w = int(1.5 / mm); best = (0, None)
        for i in range(w, len(pf) - w):
            if pf[i] <= pf[i - 1] and pf[i] <= pf[i + 1]:
                dep = min(pf[i - w:i].max(), pf[i + 1:i + w + 1].max()) - pf[i]
                if dep > best[0]: best = (dep, (cy - ys[i]) * mm - ym)
        if best[1] is not None: t.append(best[1])
    return float(np.median(t)) if t else None, t


def from_geo(geo):
    """the opening of a solved face as the front view sees it: round the pupil in 1 degree steps, the nearest skin point
    that covers the eyeball (lies on it or in front of it: z at least the ball's own z at that x, y, less 0.3 mm), then
    a 9 degree running median against stray points (the lining under a lid can come forward of the ball in one bin)"""
    from scipy.ndimage import median_filter
    G = json.load(open(geo)); V = np.array(G['nt']['v']).reshape(-1, 3) * K; I = G['info']
    c = np.array(I['c']); r = I['r']; s = I['side']; q = V - c
    x = s * q[:, 0]; y = q[:, 1]; p = np.hypot(x, y)
    zb = np.sqrt(np.maximum(r * r - np.minimum(p, r) ** 2, 0))
    m = (p < 20) & (q[:, 2] > 0) & (q[:, 2] >= zb - 0.3) & (np.abs(q[:, 0] + c[0] - s * 0) < 1e9)
    x, y, p = x[m], y[m], p[m]; t = np.degrees(np.arctan2(y, x)); A = np.arange(-180, 180, 1.0); R = np.full(len(A), np.nan)
    b = np.floor(t - A[0]).astype(int) % len(A)
    np.minimum.at(R, b, p) if False else None
    R = np.full(len(A), np.inf); np.minimum.at(R, b, p); R[~np.isfinite(R)] = np.nan
    ok = np.isfinite(R); R = np.interp(A, A[ok], R[ok], period=360); R = median_filter(R, 9, mode='wrap')
    a = np.radians(A + 0.5); return np.c_[R * np.cos(a), R * np.sin(a)], I.get('params')


def from_photo(img, cx, cy, rad, ear_sign):
    """the opening traced in a front photo: the eye's open area is the iris disc plus the sclera (bright and low in
    colour against skin) connected to it; its outer contour is the curve. Scale: the iris's radius rad px is 5.85 mm"""
    from PIL import Image
    from scipy import ndimage as nd
    A = np.asarray(Image.open(img).convert('RGB')).astype(float) / 255; H, W, _ = A.shape
    mx, mn = A.max(2), A.min(2); sat = (mx - mn) / np.maximum(mx, 1e-6)
    yy, xx = np.mgrid[0:H, 0:W]; d = np.hypot(xx - cx, yy - cy)
    roi = d < rad * 3.2
    skin_sat = np.median(sat[roi & (d > rad * 2.6)]); skin_v = np.median(mx[roi & (d > rad * 2.6)])
    # the eye is low in colour against the skin (the sclera white, the iris blue, grey or brown but greyer than skin,
    # the pupil dark inside it); the lid's skin and the pink waterline are high in colour, the lashes dark
    low = roi & (sat < 0.45 * skin_sat)
    sclera = low & (mx > 0.42 * skin_v)      # (the corners' sclera is in the lids' shade: 0.6 lost both corners, John's frontal photo)
    iris = (d < rad * 0.98) & (sat < 0.7 * skin_sat)
    mask = sclera | iris
    mask = nd.binary_opening(mask, iterations=1); lab, n = nd.label(mask); mask = lab == lab[int(cy), int(cx)]
    mask = nd.binary_closing(mask, iterations=3); mask = nd.binary_fill_holes(mask)
    # the contour, ordered round the pupil: the outermost mask pixel along rays every 1 degree
    mm = IRIS_MM / 2 / rad; pts = []
    for a in np.radians(np.arange(0, 360, 1.0)):
        rr = np.arange(0, rad * 3.2, 0.5); px = cx + ear_sign * rr * np.cos(a); py = cy - rr * np.sin(a)
        ok = (px >= 0) & (px < W - 1) & (py >= 0) & (py < H - 1); inside = mask[py[ok].astype(int), px[ok].astype(int)]
        if inside.any():
            k = np.where(inside)[0]; run = k[:np.argmax(np.diff(np.r_[k, 10 ** 9]) > 3) + 1][-1]; pts.append([rr[ok][run] * math.cos(a) * mm, rr[ok][run] * math.sin(a) * mm])
    return np.array(pts), mask


def overlay(T, M, pr, info, path, title=''):
    from PIL import Image, ImageDraw
    S, W, H = 22.0, 760, 460; ox, oy = W / 2 + 0.0 * S, H / 2 - 10
    im = Image.new('RGB', (W, H), 'white'); d = ImageDraw.Draw(im)
    f = lambda P: [(ox + p[0] * S, oy - p[1] * S) for p in P]
    for g in range(-16, 17, 2): d.line(f([[g, -11], [g, 11]]), fill=(236, 236, 236))
    for g in range(-10, 11, 2): d.line(f([[-17, g], [17, g]]), fill=(236, 236, 236))
    d.line(f(np.r_[T, T[:1]]), fill='black', width=3); d.line(f(M), fill=(220, 30, 30), width=2)
    d.ellipse([ox - 4, oy - 4, ox + 4, oy + 4], outline='black')
    d.ellipse([ox - IRIS_MM / 2 * S, oy - IRIS_MM / 2 * S, ox + IRIS_MM / 2 * S, oy + IRIS_MM / 2 * S], outline=(150, 150, 220))
    d.text((8, 6), title + '  (black: target, red: fit; grid 2 mm; ear to the right)', fill='black')
    d.text((8, H - 40), '  '.join('%s %.2f' % (k, pr[k]) for k in KEYS), fill='black')
    d.text((8, H - 22), 'rms %.2f mm, worst %.2f mm at %.0f deg, upper %s, lower %s' % (info['rms_mm'], info['worst_mm'], info['worst_at_deg'], info['upper_rms'], info['lower_rms']), fill='black')
    im.save(path)


def main(argv):
    mode, src, out = argv[:3]; os.makedirs(out, exist_ok=True); corners = None
    shift = '--shift' in argv
    if mode == 'curve':
        T = np.array(json.load(open(src))['points'], float); known = None
    elif mode == 'geo':
        T, known = from_geo(src)
    elif mode == 'photo':
        cx, cy, rad = map(float, argv[argv.index('--iris') + 1].split(',')); side = argv[argv.index('--side') + 1]
        es = -1 if side in ('left', '-1') else 1
        T, mask = from_photo(src, cx, cy, rad, es); known = None; shift = True
        if '--corners' in argv:      # (inner x, y, outer x, y in pixels: the canthi read off a gridded zoom of the photo)
            v = list(map(float, argv[argv.index('--corners') + 1].split(','))); mm = IRIS_MM / 2 / rad
            corners = [[es * (v[0] - cx) * mm, -(v[1] - cy) * mm], [es * (v[2] - cx) * mm, -(v[3] - cy) * mm]]
        from PIL import Image
        Image.fromarray((mask * 255).astype(np.uint8)).save(os.path.join(out, 'mask.png'))
    else:
        sys.exit('mode: curve, geo or photo')
    free = '--free' in argv
    pr, info, M = fit(T, shift=shift, corners=corners, free=free)
    brow = None
    if '--brow' in argv:      # (layer 2)
        tps = float(argv[argv.index('--tps') + 1]) if '--tps' in argv else None
        if tps is None and mode == 'photo':
            from PIL import Image
            A = np.asarray(Image.open(src).convert('L')).astype(float); tps, tl = fold_from_photo(A, cx, cy, rad, es, M)
        base = json.load(open(argv[argv.index('--base') + 1]))['info']['params'] if '--base' in argv else dict(json.load(open(BASE_GEO))['info']['params'])
        if tps is None: tps = float(base.get('lidShowUp', lid_seat.FREE['lidShowUp'][0]))
        bp, binfo = brow_for(pr, tps, base); brow = dict(params=bp, lidShowUp=round(tps, 2), **binfo)
    res = dict(params=pr, eye_mould_args=' '.join('%s=%s' % (k, pr[k]) for k in KEYS), fit=info, target_points=len(T), free=free)
    if brow: res['brow'] = brow; res['eye_mould_args'] += ' lidShowUp=%s ' % brow['lidShowUp'] + ' '.join('%s=%s' % kv for kv in brow['params'].items())
    if known: res['built_with'] = {k: known[k] for k in KEYS if k in known}
    if mode == 'photo':      # (the fit drawn on the photo itself: the check that matters)
        from PIL import Image, ImageDraw
        im = Image.open(src).convert('RGB'); dr = ImageDraw.Draw(im); mm = IRIS_MM / 2 / rad
        px = [(cx + es * p[0] / mm, cy - p[1] / mm) for p in M]; dr.line(px, fill=(255, 40, 40), width=2)
        if corners is not None:
            for c_ in corners: q = (cx + es * c_[0] / mm, cy - c_[1] / mm); dr.ellipse([q[0] - 4, q[1] - 4, q[0] + 4, q[1] + 4], outline=(40, 255, 40), width=2)
        if brow:
            import eye_hollow as EH
            xs = np.linspace(-15, 18, 60); q = dict(brow['params']); lowb = EH.brow_up(xs, q) - BROW_HALF
            dr.line([(cx + es * x_ / mm, cy - y_ / mm) for x_, y_ in zip(xs, lowb)], fill=(255, 220, 0), width=2)
            up = M[M[:, 1] > 0]; fx = up[:, 0]; tt = np.clip(np.minimum(fx - fx.min(), fx.max() - fx) / 5.0, 0, 1); fy = up[:, 1] + brow['lidShowUp'] * (0.1 + 0.9 * tt * tt * (3 - 2 * tt))      # (eye_region: the show tapers to 0.1 at the corners)
            dr.line([(cx + es * a_ / mm, cy - b_ / mm) for a_, b_ in zip(fx, fy)], fill=(0, 200, 255), width=2)
        x0, y0 = int(cx - 3.4 * rad), int(cy - 3.4 * rad); im.crop((x0, y0, int(cx + 3.4 * rad), int(cy + 2.0 * rad))).save(os.path.join(out, 'on_photo.png'))
    json.dump(res, open(os.path.join(out, 'fit.json'), 'w'), indent=1)
    np.save(os.path.join(out, 'target.npy'), T)
    overlay(T, M, pr, info, os.path.join(out, 'overlay.png'), title=os.path.basename(src))
    print(json.dumps(res))


if __name__ == '__main__':
    main(sys.argv[1:])
