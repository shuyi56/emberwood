"""Iris colour from separate pigment populations over the layered iris (the generator page's model, in numpy).

An iris is three layers (ILIT: Lam and Baranoski 2006; layer data in Kravchenko 2016): the anterior border layer (ABL,
57 um) over the stroma (286 um) over the black pigment epithelium. The ABL holds 10 % of the melanin in a light iris,
50 % in a medium one, 90 % in a dark one. Colour = stroma scatter (flat white plus Rayleigh 0.30 (l/450)^-4), seen
through the stroma's and the ABL's melanin twice, plus the melanins' own reflectance. Eumelanin absorbs as (l/500)^-3.33
(Jacques 2013), pheomelanin as (l/500)^-4.75 (PROVISIONAL). R, G, B stand for 610, 550, 465 nm.

The melanins are not an even tint (John 2026-12-18, "it's one flat color"; Wollstein et al. 2017, Sci Rep 7:43359,
measure iris colour as areas of no pigment, pheomelanin and eumelanin). Each has its own map:
  eumelanin   border-layer patches, heavier at the pupillary zone and the root (where the ABL is thickest, Remington)
              and at crypt rims
  pheomelanin the ring round the pupil (iris_tex's ring layer: along Schwalbe's folds), flecks along the collarette,
              sparse patches
  both        kept off the collagen trabeculae, which stay pale
The texture gives the structure: stroma thickness (height map), crypts, trabeculae, the ring, and the fine fibre
detail of its luminance. Field shapes and amounts are PROVISIONAL; the melanin reflectances and presets were fitted to
brown a* 22, b* 16 (Research Square rs-5379311), blue a*, b* < 0 (Edwards et al. 2016) and a light intermediate iris's
hue 78, chroma/L 0.14. See docs/face/iris-eclipse-study.md sections 10 to 14.
"""
import hashlib
import inspect
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'blender', 'face'))
import iris_tex      # noqa: E402

LAM = np.array([610.0, 550.0, 465.0])
RmE = np.array([0.05, 0.018, 0.012]); RmP = np.array([0.12, 0.06, 0.035])      # melanins' own reflectance (fitted, PROVISIONAL)
KS, CRYPT_ABL = 0.6, 0.5       # PROVISIONAL: the stroma's scatter depth at normal thickness; the share of the ABL a crypt lacks
NORM = 0.75 * (1 - math.exp(-2 * KS))
PRESETS = {      # eumelanin, pheomelanin, ring round the pupil, stroma whiteness (optical depths at 500 nm)
    'blue': (0.16, 0.0, 0.3, 0.05), 'grey': (0.08, 0.0, 0.2, 0.20), 'green': (0.1, 0.4, 0.5, 0.05),
    'hazel': (0.4, 0.28, 1.0, 0.05), 'amber': (0.125, 1.75, 0.4, 0.10), 'brown': (2.4, 0.32, 0.5, 0.10),
    'dark': (3.5, 0.1, 0.5, 0.02),
    # violet: the blue scatter of a nearly unpigmented iris mixed with the red of the stroma's blood (Wikipedia, Eye color:
    # violet eyes in albinism, red reflection from blood vessels with blue). Fifth number: blood's optical depth at 550 nm
    # (PROVISIONAL, set for a violet hue)
    'violet': (0.03, 0.0, 0.1, 0.05, 0.3)}      # (blood 0.3: hue -55, a* 11, b* -16, at normal stroma thickness)
HB = np.array([0.035, 1.0, 0.77])      # oxyhaemoglobin's absorption at 610, 550, 465 nm relative to 550 (Prahl, OMLC tabulated
                                       # molar extinction: about 1500, 43000 and 33000 per cm per M)


def mel(me, mp, w, h, crypt, me_d=None, mp_d=None, blood=0.0):
    """the layered model per pixel: me, mp, h, crypt are (n, n) arrays; returns (n, n, 3) linear reflectance. me_d, mp_d:
    the stroma's (deep) melanin maps, blurred by the stroma's scatter, against the border layer's sharp me, mp: the
    ocularists' depth, sharp opaque layers over cloudy ones (Lefohn et al. 2003)"""
    me_d = me if me_d is None else me_d; mp_d = mp if mp_d is None else mp_d
    lme = np.log(np.clip(me, 0.1, 3.5))
    fa = np.where(lme < math.log(1.5), 0.1 + 0.4 * (lme - math.log(0.1)) / math.log(15), 0.5 + 0.4 * (lme - math.log(1.5)) / math.log(3.5 / 1.5))
    f = mp / (me + mp + 1e-6); out = np.zeros(me.shape + (3,))
    for k, l in enumerate(LAM):
        tau = me * (l / 500) ** -3.33 + mp * (l / 500) ** -4.75; tau_d = me_d * (l / 500) ** -3.33 + mp_d * (l / 500) ** -4.75
        rm = RmE[k] * (1 - f) + RmP[k] * f
        TS2 = np.exp(-2 * ((1 - fa) * tau_d + blood * HB[k]) * h); TA2 = np.exp(-2 * fa * tau * (1 - CRYPT_ABL * crypt))
        Rst = (w + 0.30 * (l / 450) ** -4) * (1 - np.exp(-2 * KS * h)) * TS2 + rm * (1 - TS2)
        out[..., k] = (Rst * TA2 + rm * (1 - TA2)) / NORM
    return out


RELIEF_MM = 0.25      # PROVISIONAL: the height map's full range in mm (crypt floor to trabecula crest; the stroma is 0.29 mm
                      # thick, Kravchenko 2016, and crypts lack the 57 um border layer and part of the stroma; no published depth)
DEEP_BLUR_MM = 0.08   # PROVISIONAL: how far the stroma's scatter spreads the deep pigment (bounded by its 0.29 mm thickness)


def blur(a, sig):
    """separable Gaussian blur, sig in pixels"""
    if sig < 0.3: return a
    R = int(math.ceil(3 * sig)); w = np.exp(-0.5 * (np.arange(-R, R + 1) / sig) ** 2); w /= w.sum()
    p = np.pad(a, R, mode='edge'); t = sum(w[k] * p[:, k:k + a.shape[1]] for k in range(2 * R + 1))[R:-R]
    p = np.pad(t, ((R, R), (0, 0)), mode='edge'); return sum(w[k] * p[k:k + a.shape[0]] for k in range(2 * R + 1))


def light_in_eye(key, n_aq=1.336):
    """the key's direction inside the aqueous (toward the light), refracted at the cornea taken as flat over the iris"""
    k = np.asarray(key, float) / np.linalg.norm(key); t = k[:2] / n_aq; return np.array([t[0], t[1], math.sqrt(max(0.0, 1 - t @ t))])


def relief(height, half, L, alpha_deg, amp=RELIEF_MM, reach=0.8):
    """the iris surface's own shading under a light from direction L (inside the eye), as a factor on the flat iris's
    irradiance: n.L over the flat n0.L (Lambert on the relief normal, as eye shaders' separate iris normal map), times
    self-shadow from a horizon march toward the light (Max 1988), softened by the light's angular radius in the eye"""
    n = height.shape[0]; px = 2 * half / (n - 1); H = height * amp
    gy, gx = np.gradient(H, px); N = np.stack([-gx, -gy, np.ones_like(H)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True)
    lam = np.clip(N @ L, 0, None) / max(L[2], 1e-3)
    lxy = math.hypot(L[0], L[1]); tan_l = L[2] / max(lxy, 1e-6); ux, uy = L[0] / max(lxy, 1e-6), L[1] / max(lxy, 1e-6)
    slope = np.full(H.shape, -1e9)
    for st in range(1, int(reach / px)):
        dx, dy = int(round(st * ux)), int(round(st * uy)); s = st * px
        Hs = np.roll(np.roll(H, -dy, 0), -dx, 1); slope = np.maximum(slope, (Hs - H) / s)
    w = math.tan(math.radians(max(alpha_deg, 0.05)) / 1.336) + 1e-3
    vis = sstep(-w, w, tan_l - slope)
    return np.clip(lam * vis, 0, 3).astype(np.float32)


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def flecks(n, half, seed, count=14):
    """orange flecks along the collarette: radially long soft ovals, 0.3 by 0.15 mm (PROVISIONAL)"""
    rng = np.random.default_rng(4241 + seed); ax = np.linspace(-half, half, n); X, Z = np.meshgrid(ax, ax); a = np.zeros((n, n))
    for _ in range(count):
        th = rng.uniform(0, 2 * np.pi); rr = rng.uniform(3.1, 4.3); cx, cz = rr * math.cos(th), rr * math.sin(th)
        A = 0.15 * rng.uniform(0.7, 1.3); B = 0.075 * rng.uniform(0.7, 1.3); amp = rng.uniform(0.6, 1.4)
        dx, dz = X - cx, Z - cz; pr = (dx * math.cos(th) + dz * math.sin(th)) / A; pt = (-dx * math.sin(th) + dz * math.cos(th)) / B
        a += amp * np.exp(-(pr * pr + pt * pt))
    return a


def key(preset, tex_p=None):
    return hashlib.sha1((json.dumps([preset, tex_p], sort_keys=True) + iris_tex.key(tex_p) + inspect.getsource(sys.modules[__name__])).encode()).hexdigest()[:12]


def build(preset='hazel', tex_p=None):
    """albedo (n, n, 3, linear) and half-width, for a preset name or a (me, mp, ring, w) tuple"""
    pr = PRESETS[preset] if isinstance(preset, str) else preset; me0, mp0, ring0, w = pr[:4]; blood = pr[4] if len(pr) > 4 else 0.0
    p = dict(iris_tex.P, **(tex_p or {})); b = iris_tex.build(p); n = p['size']; half = p['half']; rng = np.random.default_rng(p['seed'] + 977)
    ax = np.linspace(-half, half, n); X, Z = np.meshgrid(ax, ax); r = np.hypot(X, Z); pu, li = p['pupil'], p['limbus']
    alb = b['albedo']; lum = alb @ np.array([0.2126, 0.7152, 0.0722]); L = b['layers']
    iris = (r > pu + 0.2) & (r < li - 0.3); tone = lum / lum[iris].mean()
    # the ring means of the tone (its zone ramp), and the fine detail over it
    bins = np.minimum((r / 0.05).astype(int), int(6.3 / 0.05)); cnt = np.bincount(bins.ravel()); zs = np.bincount(bins.ravel(), tone.ravel()) / np.maximum(cnt, 1)
    z = np.where(cnt[bins] > 0, zs[bins], 1.0); g = z * (tone / np.maximum(z, 1e-4)) ** 0.8
    zc = np.where((r > li - 0.35) | (r < pu + 0.35), g, g * np.clip(np.maximum(z, 1e-4) ** -0.65, 0.4, 2.5))      # the dark root compressed, the limbal ring kept
    h = np.clip(1 + 2 * (b['height'] - 0.5) + 0.6 * b['white'], 0.25, 1.8); crypt = L['crypt']; white = b['white']
    off = 1 - 0.75 * white; u = np.clip((r - pu) / (li - pu), 0, 1)
    prof = 0.8 + 0.5 * sstep(0.35, 0.0, u) + 0.4 * sstep(0.8, 1.0, u); rim = 4 * crypt * (1 - crypt)
    pat = np.clip((iris_tex.value_fbm(n, half, rng, cell=1.1, octaves=2) * 0.5 + 0.5 - 0.5) * 1.8 + 0.5, 0, 1)
    pat2 = np.clip((iris_tex.value_fbm(n, half, rng, cell=1.1, octaves=2) * 0.5 + 0.5 - 0.5) * 1.8 + 0.5, 0, 1)
    fl = flecks(n, half, p['seed']); ringm = np.minimum(1, L['ring'] * 1.4)
    Em = off * prof * (0.25 + 1.5 * pat) + 0.8 * rim; Pm = off * 1.6 * np.maximum(0, pat2 - 0.35) + fl
    me_s = me0 * Em + 0.7 * ring0 * ringm; mp_s = mp0 * Pm + 0.5 * ring0 * ringm + 0.6 * fl
    sig = DEEP_BLUR_MM / (2 * half / (n - 1))
    c = mel(me_s, mp_s, w, h, crypt, blur(me_s, sig), blur(mp_s, sig), blood) * zc[..., None]
    dk = sstep(0.02, 0.25, g)[..., None]      # the pupil and the ruff keep the texture's near-black
    return dict(albedo=np.clip(c * dk + alb * (1 - dk), 0, 1).astype(np.float32), half=half, height=b['height'].astype(np.float32))


if __name__ == '__main__':      # python3 iris_colour.py OUT.png [preset ...]: flat albedo swatches
    from PIL import Image
    names = sys.argv[2:] or list(PRESETS); tiles = []
    for nm in names:
        a = build(nm, {'size': 512})['albedo']; s = np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)
        tiles.append(Image.fromarray((np.clip(s, 0, 1) * 255).astype(np.uint8)[::-1]))
    sheet = Image.new('RGB', (512 * len(tiles), 512))
    for i, t in enumerate(tiles): sheet.paste(t, (512 * i, 0))
    sheet.save(sys.argv[1])
