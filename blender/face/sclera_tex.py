"""The eye white's reds: a tint map and the conjunctival vessels, as one albedo texture for the eyeball (John 2026-12-12,
"proper shader map for reds in the eye"). Blender reads it (skull_build.py); the creator maps the same texture.

Chart: azimuthal equidistant about the gaze axis. Pixel (u, v) in [0, 1]^2; X = 2u - 1 toward the NOSE, Y = 2v - 1 up;
the angle off the gaze axis is theta = 90 deg * hypot(X, Y). On the ball, the front-view distance from the pupil's axis is
rr = R sin(theta) (R = 12.1 mm), the distance the reference photo is measured in.

What it is built from (docs/face/eye-reds.md has the numbers and the measuring script):
  - the reference photo John gave (Wikipedia, Human eye, close-up), measured with tools/gauges/face/sclera_reds.py:
    the white's tint (CIELAB a*, b*) and the share of the white covered by vessels, in 1 mm rings from the limbus, nose
    and temple sides. The tint rises outward (nose a* 3.3 at the limbus, 9.8 at 9 to 10 mm) and the vessels sit on the
    nose side (cover 0.8, 1.7, 3.7, 4.4 % at 6 to 10 mm; temple side under 0.3 %); none within 0.8 mm of the limbus.
  - Murphy et al. 2007 (Eye 21, "Limbal and bulbar hyperaemia in normal eyes", 121 eyes): nasal 2.3, temporal 2.1,
    inferior 1.7, superior 1.6 (CCLRU grades): the photo's sides agree in order; the upper and lower quadrants, which the
    photo's lids hide, take the temporal profile scaled by 1.6 / 2.1 and 1.7 / 2.1.
  - the vessels' calibre: 5 to 70 um, mean venule 30.4 um (PMC4591084, conjunctival microvessels); arterioles to venules
    about 1 : 2. Widths at a fork follow Murray's law (radius cubed adds).
  - their course: the posterior conjunctival vessels come in from the lids' circulation at the fornix and run toward the
    limbus, where the anterior ones meet them (PMC5811746): trees rooted past the visible white, growing toward the limbus.
"""
import hashlib, inspect, json, math, os
import numpy as np

R = 12.1                    # the ball's radius, mm (Bekerman 2014)
LIMBUS_R = 5.85             # mm
N = 2048                    # chart pixels: 0.0186 mm a pixel along the surface
BASE = (0.80, 0.77, 0.72)   # the white's sRGB at the limbus (the accepted cream, skull_build.ball_colours)
# the photo's tint by front-view distance from the pupil's axis (mm), CIELAB a*, b* (sclera_reds.py on the reference)
RR = [6.6, 7.5, 8.5, 9.5, 10.5, 11.5]
NASAL_A = [3.3, 4.0, 6.3, 9.8, 18.3, 17.8]; NASAL_B = [3.1, 5.8, 8.1, 10.1, 16.2, 14.4]
TEMP_A = [2.3, 2.2, 3.7, 11.1, 11.1, 11.1]; TEMP_B = [0.7, 1.1, 3.3, 7.7, 7.7, 7.7]
NASAL_COVER = [0.8, 1.7, 3.7, 4.4, 1.1, 0.4]; TEMP_COVER = [0.0, 0.3, 0.3, 0.3, 0.3, 0.3]     # vessel share of the white, %
QUAD = dict(nasal=2.3, temporal=2.1, inferior=1.7, superior=1.6)      # Murphy 2007
VESSEL = dict(
    root_d=0.075,           # stem diameter, mm (the largest conjunctival vessels, 70 um, PMC4591084)
    tip_d=0.012,            # twigs end here, mm
    step=0.04,              # growth step along the surface, mm
    meander=0.35,           # radians: how far the heading wanders over 1 mm (EXPERIMENTAL, matched by eye to the photo's waviness)
    fork_per_mm=0.45,       # forks per mm of vessel (EXPERIMENTAL)
    wiggle=0.4, wiggle_mm=(0.6, 1.2),    # the tortuous course the photo shows: heading swings 0.4 rad over a 0.6 to 1.2 mm wave (EXPERIMENTAL, by eye)
    stop_rr=6.8,            # vessels stop this far from the axis at the nearest (the photo: none within 0.8 mm of the limbus)
    stop_spread=3.0,        # and up to this much further out, uniformly (matched to the photo's cover rising outward)
    dL=-24.0, da=24.0, db=10.0,    # a vessel's core against its white, CIELAB (calibrated: see calibrate())
)
# the fine network: thin, faint vessels over the whole white, to the limbus (the photo: a* 1.5 to 4 over the white on
# 7.3, 9.8, 12.2, 14.0 % of the nose side's rings from 6.2 mm, 0.7, 4.1, 8.4 % on the temple side; sclera_reds.py faint)
FINE = dict(VESSEL, root_d=0.035, tip_d=0.010, stop_rr=6.0, stop_spread=1.0, fork_per_mm=0.6, k=0.3)      # (k: its contrast against a full vessel's; a* up to 3.6, the photo's faint band)
FINE_NASAL = [7.3, 9.8, 12.2, 14.0, 14.0, 14.0]; FINE_TEMP = [0.7, 4.1, 8.4, 8.4, 8.4, 8.4]
SEED = 7


def lab2lin(L, a, b):
    fy = (L + 16) / 116; fx = fy + a / 500; fz = fy - b / 200
    f = lambda t: np.where(t > 0.206893, t ** 3, (t - 16 / 116) / 7.787)
    X = f(fx) * 0.9505; Y = f(fy); Z = f(fz) * 1.089
    M = np.linalg.inv(np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]))
    return np.clip(np.stack([X, Y, Z], -1) @ M.T, 0, 1)


def lin2lab(rgb):
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]); X = rgb @ M.T / np.array([0.9505, 1, 1.089])
    f = np.where(X > 0.008856, np.cbrt(X), 7.787 * X + 16 / 116)
    return 116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])


def srgb2lin(c): c = np.asarray(c, float); return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def chart():
    u = (np.arange(N) + 0.5) / N; X, Y = np.meshgrid(2 * u - 1, 2 * u - 1)      # (row index = v: Y up as v grows)
    th = np.hypot(X, Y) * np.pi / 2; ph = np.arctan2(Y, X); return X, Y, th, ph


def quadrant_weight(ph, nasal, temporal):
    """a profile by azimuth: nose (phi 0) and temple (phi pi) from the photo, up and down from Murphy's ratios"""
    c, s = np.cos(ph), np.sin(ph); up = temporal * QUAD['superior'] / QUAD['temporal']; dn = temporal * QUAD['inferior'] / QUAD['temporal']
    side = np.where(c >= 0, nasal, temporal) * c * c; vert = np.where(s >= 0, up, dn) * s * s; return side + vert


def tint(th, ph):
    rr = R * np.sin(np.minimum(th, np.pi / 2))
    ia = lambda T: np.interp(rr, RR, np.array(T) - T[0]); a0 = quadrant_weight(ph, ia(NASAL_A), ia(TEMP_A)); b0 = quadrant_weight(ph, ia(NASAL_B), ia(TEMP_B))
    L, a, b = lin2lab(srgb2lin(np.array(BASE))); return L + 0 * rr, a + a0, b + b0


def cover_target(rr, ph):
    return quadrant_weight(ph, np.interp(rr, RR, NASAL_COVER), np.interp(rr, RR, TEMP_COVER)) / 100.0


def grow(rng, p):
    """vessel trees rooted past the visible white (theta 75 deg, the fornix side), each growing toward the limbus;
    returns segments (theta0, phi0, theta1, phi1, diameter) on the ball"""
    segs = []
    def walk(th, ph, head, d, depth):
        stop = p['stop_rr'] + rng.uniform(0, p['stop_spread'])      # (each branch ends at its own distance: the photo's cover rises outward)
        # head: the heading on the surface, 0 = straight toward the limbus (theta falling), + = turning toward +phi
        lam = rng.uniform(*p['wiggle_mm']); lam2 = lam * rng.uniform(1.6, 2.6); ph0, ph1 = rng.uniform(0, 2 * math.pi, 2); s_ = 0.0; h0 = head; head = 0.0
        while d > p['tip_d']:
            ds = p['step']; s_ += ds; hw = h0 + head + p['wiggle'] * (0.65 * math.sin(2 * math.pi * s_ / lam + ph0) + 0.35 * math.sin(2 * math.pi * s_ / lam2 + ph1))
            dth = -ds / R * math.cos(hw); dph = ds / (R * max(math.sin(th), 0.05)) * math.sin(hw)
            th1, ph1 = th + dth, ph + dph
            if R * math.sin(th1) < stop: break
            segs.append((th, ph, th1, ph1, d)); th, ph = th1, ph1
            head += rng.normal(0, p['meander'] * math.sqrt(ds)); head = max(-0.6, min(0.6, head)); head *= 0.97; h0 *= 0.995      # (each branch keeps the heading it forked into, slowly turning back toward the limbus)
            if rng.random() < p['fork_per_mm'] * ds:
                f = rng.uniform(0.35, 0.65); d1 = d * f ** (1 / 3); d2 = d * (1 - f) ** (1 / 3)      # (Murray: d1^3 + d2^3 = d^3)
                if depth < 9: walk(th, ph, h0 + head + rng.uniform(0.5, 1.0) * rng.choice([-1, 1]), d2, depth + 1)
                d = d1
            d *= 0.9985
    return segs, walk


def raster(segs, n=N):
    """each segment drawn with its coverage profile (a vessel thinner than a pixel covers part of it)"""
    img = np.zeros((n, n), np.float32); px = 2 * (math.pi / 2 * R) / n       # mm per pixel at the chart's scale
    for th0, ph0, th1, ph1, d in segs:
        x0, y0 = th0 / (math.pi / 2) * math.cos(ph0), th0 / (math.pi / 2) * math.sin(ph0); x1, y1 = th1 / (math.pi / 2) * math.cos(ph1), th1 / (math.pi / 2) * math.sin(ph1)
        cx, cy = ((x0 + x1) / 2 + 1) / 2 * n, ((y0 + y1) / 2 + 1) / 2 * n; w = d / px; sig = max(w / 2.355, 0.42)
        L = math.hypot(x1 - x0, y1 - y0) / 2 * n; ux, uy = (x1 - x0) / 2 * n / max(L, 1e-9), (y1 - y0) / 2 * n / max(L, 1e-9)
        r = int(math.ceil(3 * sig + L / 2 + 1)); i0, i1 = max(int(cy) - r, 0), min(int(cy) + r + 1, n); j0, j1 = max(int(cx) - r, 0), min(int(cx) + r + 1, n)
        if i0 >= i1 or j0 >= j1: continue
        yy, xx = np.mgrid[i0:i1, j0:j1] + 0.5; dx, dy = xx - cx, yy - cy; t = np.clip(dx * ux + dy * uy, -L / 2, L / 2)
        q = np.hypot(dx - t * ux, dy - t * uy); prof = np.exp(-0.5 * (q / sig) ** 2) * min(1.0, w / (2.507 * sig))      # (peak scaled so the area is the vessel's width)
        img[i0:i1, j0:j1] = np.maximum(img[i0:i1, j0:j1], prof)
    return img


def vessels(p, seed=SEED, nasal=None, temporal=None, thr=0.3, tries=25, r0=1):
    """grow trees sector by sector until each sector's ring cover reaches the photo's (greedy, measured on the chart)"""
    rng = np.random.default_rng(seed); X, Y, th, ph = chart(); rr = R * np.sin(np.minimum(th, np.pi / 2)); ring = np.clip(((rr - 6.2) // 1).astype(int), -1, 5); ring[rr < 6.2] = -1
    sect = ((ph + np.pi / 12) // (np.pi / 6)).astype(int) % 12; img = np.zeros((N, N), np.float32); segs_all = []
    tgt = np.zeros((12, 6)); vis = (th < np.radians(72))
    for s in range(12):
        phc = s * np.pi / 6
        for k in range(6): tgt[s, k] = quadrant_weight(phc, np.interp(6.7 + k, RR, nasal or NASAL_COVER), np.interp(6.7 + k, RR, temporal or TEMP_COVER)) / 100.0
    for s in range(12):
        phc = s * np.pi / 6
        for _ in range(tries):
            m = (sect == s) & vis & (ring >= 0); cov = np.array([(img[m & (ring == k)] > thr).mean() if (m & (ring == k)).any() else 0 for k in range(6)])
            if np.all(cov[r0:4] >= tgt[s, r0:4] * 0.9) or tgt[s, 1:4].max() < 1e-4: break      # (the 7 to 10 mm rings: the white an opening shows)
            if tgt[s, 1:4].max() < 0.01 and rng.random() > tgt[s, 1:4].max() / 0.01: break      # (a sparse side: one tree covers more than its share, so it grows one only that often)
            segs, walk = grow(rng, p); walk(np.radians(75), phc + rng.uniform(-np.pi / 12, np.pi / 12), rng.normal(0, 0.25), p['root_d'] * rng.uniform(0.6, 1.0), 0)
            img = np.maximum(img, raster(segs)); segs_all += segs
    return img, segs_all


def build(p=None):
    p = dict(VESSEL, **(p or {})); X, Y, th, ph = chart(); L, a, b = tint(th, ph); v, segs = vessels(p)
    vf, _ = vessels(FINE, SEED + 1, FINE_NASAL, FINE_TEMP, thr=0.42, tries=60, r0=0); vf = vf * FINE['k']      # (the fine layer at its own, fainter contrast)
    v = np.maximum(v, vf)
    col = lab2lin(L + p['dL'] * v, a + p['da'] * v, b + p['db'] * v)
    lim = math.degrees(math.asin(LIMBUS_R / R)); ring = np.exp(-((np.degrees(th) - lim) / 1.2) ** 2)[..., None]      # (the limbal ring, as ball_colours)
    col = col * (1 - 0.6 * ring) + srgb2lin(np.array([0.30, 0.26, 0.30]))[None, None] * 0.6 * ring
    return dict(albedo=col.astype(np.float32), vessels=v, segments=len(segs))


def gain(albedo, g, g_tint=None):
    """a check view: every departure from the plain white made stronger in CIELAB, away from the limbal ring (left as
    built): the vessels g times and the background tint g_tint times (g when not given)"""
    X, Y, th, ph = chart(); lim = math.asin(LIMBUS_R / R); m = np.clip((th - lim - np.radians(3)) / np.radians(2), 0, 1)
    gt = g if g_tint is None else g_tint
    L0, a0, b0 = lin2lab(srgb2lin(np.array(BASE))); L, a, b = lin2lab(albedo.astype(float)); Lt, at, bt = tint(th, ph)
    f = lambda v, v0, vt: v0 + (gt * (vt - v0) + g * (v - vt)) * m + (v - v0) * (1 - m)
    out = lab2lin(f(L, L0, Lt), f(a, a0, at), f(b, b0, bt))
    return np.clip(out, 0, 1).astype(np.float32)


def key(p=None):
    src = inspect.getsource(inspect.getmodule(key)); return hashlib.sha1(json.dumps([dict(VESSEL, **(p or {})), FINE, FINE_NASAL, FINE_TEMP, N, SEED], sort_keys=True).encode() + src.encode()).hexdigest()[:12]


def cached(cache, p=None):
    f = os.path.join(cache, 'sclera_%s.npz' % key(p))
    if os.path.exists(f): d = np.load(f); return dict(albedo=d['albedo'], vessels=d['vessels']), True
    b = build(p); os.makedirs(cache, exist_ok=True); np.savez_compressed(f, albedo=b['albedo'], vessels=b['vessels'].astype(np.float16)); return b, False


def uv(V, side):
    """the chart's uv for ball vertices (object frame: x across, -y the gaze, z up); side +1 for the eye on +x"""
    d = V / np.linalg.norm(V, axis=1)[:, None]; th = np.arccos(np.clip(-d[:, 1], -1, 1)); X = -side * d[:, 0]; Y = d[:, 2]; h = np.hypot(X, Y) + 1e-12
    r = np.minimum(th / (np.pi / 2), 1.0); return np.c_[0.5 + 0.5 * r * X / h, 0.5 + 0.5 * r * Y / h]


if __name__ == '__main__':      # python3 blender/face/sclera_tex.py OUT.png [CACHE]: the chart, its vessel layer and a front view
    import sys, time
    from PIL import Image
    t = time.time(); b = cached(sys.argv[2])[0] if len(sys.argv) > 2 else build(); print('built in %.1f s' % (time.time() - t))
    srgb = lambda c: np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)
    Image.fromarray((np.clip(srgb(b['albedo'][::-1]), 0, 1) * 255).astype(np.uint8)).save(sys.argv[1])
