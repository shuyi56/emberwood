"""The iris's surface as textures, from proper noise algorithms (John 2026-12-11, "proper noise algorithms for the
patterns"). Numpy only, so it runs inside Blender and can be checked without it.

The iris is painted in layers over a base, the way an ocularist paints a prosthetic iris (Lefohn, Budge, Shirley,
Caruso and Reinhard 2003, "An ocularist's approach to human iris synthesis", IEEE CG&A 23(6)). Each anatomical layer
(Wikipedia, Iris (anatomy)) is made with the noise that fits its shape:

  stroma base   the Warden's violet ramp by distance from the pupil, paler in the pupillary zone, dark at the root
  trabeculae    sparse Gabor convolution noise (Lagae, Lefebvre, Drettakis and Dutre 2009, "Procedural noise using sparse
                Gabor convolution", SIGGRAPH): Poisson impulses, each a Gaussian envelope times a cosine. The cosine
                runs round the iris and the envelope is long along the radius, so the noise is a mesh of wavy radial
                strands. Orientation is set per impulse (the local tangent), as Lagae allows
  Schwalbe      the same Gabor noise, finer and shorter, inside the collarette (radial folds from margin to collarette)
  collarette    a ridge about 1.5 mm out from the pupil margin whose radius swings in and out by a periodic fBm of the
                angle (a sum of octaves at 1/f amplitudes with random phases: no seam): the zigzag ring
  crypts        diamond-to-lens pits (Edwards et al. 2016: "diamond-shaped lacunae"): small ones centred on the
                collarette, a few large ones running from it into over half the ciliary zone (Edwards' grade 3), small
                ones at the root. The collarette bulges out over each large crypt's mouth, and the trabeculae are read
                on coordinates pulled toward each crypt's centre line, so they part round it (2026-12-18 rebuild)
  furrows       circular contraction folds in the outer ciliary zone: concentric cosines whose phase wanders by a
                periodic fBm, broken into arcs by a second fBm
  ruff          the dark pupillary ruff at the margin, its outer edge scalloped by a high-frequency periodic fBm
  flecks        a few small pigment spots (naevi), Worley F1 with a hard threshold

Every layer also writes into a height map (strands and the collarette up, crypts and furrows down) for the bump.
Distances are mm in the iris's own plane. Sizes the literature does not give are PROVISIONAL (P below).
"""
import hashlib
import json
import math
import os

import numpy as np

P = dict(
    size=1536, half=6.2,      # texture pixels across and the half-width it covers, mm (the iris is 5.85 mm in radius)
    pupil=2.0, limbus=5.85,   # pupil radius (skull_build PUPIL_R) and the limbus (corneal diameter 11.7 mm)
    collarette=1.5,           # out from the pupil margin: "approximately 1.5 mm", its trabeculae at 1.6 (Remington, Clinical
                              # anatomy of the visual system, ch. Uveal tract, via entokey.com "Anatomy of the uveal tract")
    collar_wobble=0.28, collar_w=0.3,           # the ridge is 0.6 mm thick (Remington), so a 0.3 mm half-width;
                                                # PROVISIONAL: the zigzag's own swing, mm
    collar_light=0.10,                          # PROVISIONAL: how much lighter the collarette's ridge reads
    lobe_push=0.45,                             # PROVISIONAL: how far a large crypt drags the collarette out with it, mm
    fibre_octaves=4, fibre_lac=1.87, fibre_gain=0.8,   # PROVISIONAL: the stroma strands as fBm of Gabor noise (octave 0 the coarsest)
    fibre_wave=0.5, fibre_len=2.4, fibre_wid=0.55, fibre_density=8.0,   # PROVISIONAL: Gabor wavelength, envelope length
                                                # along and across the radius (mm), impulses per mm2 (slit-lamp photos
                                                # show strands 0.1 to 0.2 mm wide; no published norm found)
    fold_wave=0.12, fold_len=0.7, fold_wid=0.18,  # PROVISIONAL: Schwalbe's radial folds, finer
    crypt_n=34, crypt_len=0.95, crypt_wid=0.42, crypt_band=0.55,  # PROVISIONAL: number of small crypts, size along and
                                                # across the radius (mm), and how far either side of the collarette they
                                                # lie (Edwards 2016: "small crypts centred on the collarette")
    crypt_large=3, crypt_large_reach=0.6,       # Edwards et al. 2016 (R Soc Open Sci 3:150424, iris surface grading):
                                                # a large crypt runs from the collarette into over half the ciliary zone;
                                                # grade 3 (one or more large crypts) is the commonest European grade
                                                # with crypts (31 %); 3 crypts and a reach of 0.6 of the zone are PROVISIONAL
    crypt_base=8,                               # PROVISIONAL: small crypts at the root (Remington: crypts lie both sides
                                                # of the collarette and in the periphery)
    furrow_wave=0.38, furrow_from=0.62, furrow_to=0.92,          # PROVISIONAL: spacing (mm) and the zone (0 margin, 1 root)
    pupil_shape=0.06,                           # PROVISIONAL: the outline's low-order swing, mm (3 % of the radius; Wyatt's amplitudes not read)
    ruff_w=0.16, ruff_scallop=0.07,             # PROVISIONAL: the ruff's width and its scallop, mm
    fleck_n=6, fleck_r=0.09,                    # PROVISIONAL: a few pigment spots
    limbus_wobble=0.12, zone_warp=0.035,        # PROVISIONAL: how far the limbal ring's radius wanders (mm) and the zones' warp (of s)
    crypt_dark=0.45, furrow_dark=0.22, fleck_dark=0.0,   # John 2026-12-18 "fix the textures" (the sunburst): crypts and furrows
                                                # back on. A crypt has no anterior border layer, so the darker deep stroma
                                                # shows (Remington); the darkness is PROVISIONAL. Furrows: Edwards 2016
                                                # grades them by arc, and they rarely run past one quadrant
    inner_veil=0.0,                             # (an even pale veil over the pupillary zone; off since John 2026-12-18,
                                                # "inner section should feel darker")
    ring_dark=0.6, ring_tint=[96, 62, 120],    # the peripupillary pigmented ring (Larsson et al. 2011, Hum Mol Genet 20,
                                                # PMC3155193: "the amount of melanin that surrounds the pupil", rated absent,
                                                # uneven over 18-348 deg, or even over 348 deg; 91 % of green and hazel eyes
                                                # have one; Liu et al. 2010 PLoS Genet: an inner brown ring round the pupil).
                                                # It fills the pupillary zone out to the collarette, where the ABL is
                                                # thickest (Remington). PROVISIONAL: its darkness and its tint (sRGB, a
                                                # deeper violet for the Warden)
    ring_cover=0.8,                             # PROVISIONAL: how much of the circle the ring covers (1 = even)
    fibre_amp=0.12,                             # stroma strand contrast: render 474 measured 2.7 to 5 % round the iris, 476 6 to 10 %
    white_amt=0.55, white_in=0.0,               # PROVISIONAL: how white a trabecula's crest turns in the ciliary zone, and the
                                                # share of that in the pupillary zone. Radial collagen trabeculae show in
                                                # light irises in the ciliary zone and branch round the crypts; the
                                                # pupillary zone is covered by the thick border layer (Remington)
    fold_amp=0.35,                              # PROVISIONAL: Schwalbe's fine folds' contrast against the strands' (they are
                                                # "very fine", Wikipedia, and mostly on the back surface, Remington)
    white_tone=[228, 218, 242],                 # PROVISIONAL: the trabeculae's pale lavender-white (sRGB)
    warp=0.18, crypt_warp=0.16,                 # PROVISIONAL: domain-warp amplitudes, mm (strands 0.12 -> 0.18 2026-12-18: wavier, less ray-like)
    seed=11,
)
PALETTE = [[30, 20, 48], [58, 40, 96], [92, 66, 146], [132, 102, 188], [176, 150, 214]]   # the Warden's violet, root to pupil (sRGB)


def key(p=None, palette=None):
    return hashlib.sha1((json.dumps(p or P, sort_keys=True) + json.dumps(palette or PALETTE) + open(__file__).read()).encode()).hexdigest()[:12]


def periodic_fbm(theta, rng, octaves=5, base=3, gain=0.55):
    """fBm of the angle that wraps without a seam: octaves of whole-number frequency, 1/f-like amplitudes, random phases"""
    out = np.zeros_like(theta); amp = 1.0; tot = 0.0
    for o in range(octaves):
        f = base * 2 ** o
        for k in (f, f + 1):
            out += amp * np.cos(k * theta + rng.uniform(0, 2 * np.pi)) * 0.5; tot += amp * 0.5
        amp *= gain
    return out / tot


def gabor(X, Z, rng, lam, wave, length, width, region, jitter=0.0):
    """sparse Gabor convolution (Lagae et al. 2009): Poisson impulses of random weight, each kernel
    exp(-pi((x.r/length)^2 + (x.t/width)^2)) * cos(2 pi (x.t) / wave), with r the radial and t the tangential direction at
    the impulse, so the cosine runs round the iris and the strands run along the radius. Normalised to unit variance."""
    h = X[0, 1] - X[0, 0]; x0 = X[0, 0]; n = X.shape[0]; out = np.zeros_like(X)
    lo, hi = region; area = np.pi * (hi * hi - lo * lo); N = rng.poisson(lam * area)
    rr = np.sqrt(rng.uniform(lo * lo, hi * hi, N)); th = rng.uniform(0, 2 * np.pi, N); w = rng.choice([-1.0, 1.0], N)
    wv = wave * np.exp(rng.uniform(-jitter, jitter, N))      # (each impulse its own wavelength: Lagae's random frequency, a broader band)
    R = max(length, width) * 1.6; m = int(math.ceil(R / h))
    for k in range(N):
        cx, cz = rr[k] * math.cos(th[k]), rr[k] * math.sin(th[k]); i0 = int(round((cz - x0) / h)); j0 = int(round((cx - x0) / h))
        a0, a1, b0, b1 = max(i0 - m, 0), min(i0 + m + 1, n), max(j0 - m, 0), min(j0 + m + 1, n)
        if a0 >= a1 or b0 >= b1: continue
        dx = X[a0:a1, b0:b1] - cx; dz = Z[a0:a1, b0:b1] - cz
        ur, uz = math.cos(th[k]), math.sin(th[k]); pr = dx * ur + dz * uz; pt = -dx * uz + dz * ur
        out[a0:a1, b0:b1] += w[k] * np.exp(-np.pi * ((pr / length) ** 2 + (pt / width) ** 2)) * np.cos(2 * np.pi * pt / wv[k])
    s = out.std(); return out / (s if s > 0 else 1.0)


def gabor_fbm(X, Z, rng, lam, wave, length, width, region, octaves, lac, gain, patch=None, jitter=0.3):
    """multi-octave sparse Gabor noise (fBm of Lagae's noise; John 2026-12-12, "the outermost pattern is too regular, you
    need multi-octave noise"): octave k has its wavelength and envelope divided by lac^k, its impulse density multiplied
    by lac^2k (the same coverage), and amplitude gain^k, each octave normalised first. A non-integer lacunarity keeps the
    octaves from lining up. `patch` (a list of fields) lets each octave's strength wander over the iris on its own."""
    out = np.zeros_like(X); tot = 0.0
    for k in range(octaves):
        s_ = lac ** k; g = gabor(X, Z, rng, lam * s_ * s_, wave / s_, length / s_, width / s_, region, jitter)
        a = gain ** k; out += a * g * (patch[k] if patch is not None else 1.0); tot += a * a
    o = out / math.sqrt(tot); return o / (o.std() or 1.0)


def worley_f1(X, Z, pts, along, across):
    """Worley F1 in a metric stretched along the radius: the distance to the nearest feature point, measured in each
    point's own frame (along the radius in units of `along`, across it in units of `across`)"""
    f1 = np.full(X.shape, 1e9); idx = np.full(X.shape, -1)
    h = X[0, 1] - X[0, 0]; x0 = X[0, 0]; n = X.shape[0]; m = int(math.ceil(2.5 * max(along, across) / h))
    for k, (cx, cz) in enumerate(pts):
        r = math.hypot(cx, cz); ur, uz = cx / r, cz / r; i0 = int(round((cz - x0) / h)); j0 = int(round((cx - x0) / h))
        a0, a1, b0, b1 = max(i0 - m, 0), min(i0 + m + 1, n), max(j0 - m, 0), min(j0 + m + 1, n)
        dx = X[a0:a1, b0:b1] - cx; dz = Z[a0:a1, b0:b1] - cz
        d = np.sqrt(((dx * ur + dz * uz) / along) ** 2 + ((-dx * uz + dz * ur) / across) ** 2)
        sub = f1[a0:a1, b0:b1]; better = d < sub; sub[better] = d[better]; idx[a0:a1, b0:b1][better] = k
    return f1, idx


def value_fbm(n, half, rng, cell=1.0, octaves=4, gain=0.5):
    """2D value-noise fBm on the texture's grid (random values on a lattice of `cell` mm, smoothly interpolated, octaves
    at half the cell and 1/2 the amplitude): the field the domain warps read (Quilez, "Domain warping")"""
    out = np.zeros((n, n)); amp = 1.0; tot = 0.0; ax = np.linspace(-half, half, n)
    for o in range(octaves):
        c = cell / 2 ** o; m = int(math.ceil(2 * half / c)) + 3; g = rng.uniform(-1, 1, (m, m))
        f = (ax + half) / c; i = np.floor(f).astype(int); t = f - i; t = t * t * (3 - 2 * t)
        A = g[i][:, i]; B = g[i][:, i + 1]; C = g[i + 1][:, i]; D = g[i + 1][:, i + 1]
        tz = t[:, None]; tx = t[None, :]
        out += amp * ((A * (1 - tx) + B * tx) * (1 - tz) + (C * (1 - tx) + D * tx) * tz); tot += amp; amp *= gain
    return out / tot


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def srgb_to_lin(c):
    c = np.asarray(c, float); return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def build(p=None, palette=None):
    """returns albedo (H, W, 3, scene-linear), height (H, W, 0 to 1), and the layers for checking"""
    p = dict(P, **(p or {})); pal = srgb_to_lin(np.array(palette or PALETTE) / 255.0); rng = np.random.default_rng(p['seed'])
    n = p['size']; ax = np.linspace(-p['half'], p['half'], n); X, Z = np.meshgrid(ax, ax)
    r = np.hypot(X, Z); th = np.arctan2(Z, X); pu, li = p['pupil'], p['limbus']; u = np.clip((r - pu) / (li - pu), 0, 1)
    # domain warps: the strands and crypts are read on coordinates pushed about by fBm, so they curve and fray
    Xw = X + p['warp'] * value_fbm(n, p['half'], rng, cell=1.2); Zw = Z + p['warp'] * value_fbm(n, p['half'], rng, cell=1.2)
    Xc = X + p['crypt_warp'] * value_fbm(n, p['half'], rng, cell=0.5); Zc = Z + p['crypt_warp'] * value_fbm(n, p['half'], rng, cell=0.5)
    patchy = 0.6 + 0.4 * value_fbm(n, p['half'], rng, cell=2.0, octaves=2)      # some areas smoother, some more fibrous
    # the crypts are placed first: the collarette bends out where a large crypt opens from it, and the trabeculae part
    # round every crypt (Remington: "thicker branching trabeculae encircle" the crypts), so both read the crypts
    rc0 = pu + p['collarette'] + p['collar_wobble'] * periodic_fbm(th, rng, octaves=4, base=5)      # the zigzag ring
    crypts = []      # (centre radius, angle, half-length along the radius, half-width, large)
    for k in range(p['crypt_large']):      # Edwards 2016: from the collarette into over half the ciliary zone
        t = rng.uniform(0, 2 * np.pi); L = p['crypt_large_reach'] * (li - pu - p['collarette']) * rng.uniform(0.85, 1.15)
        crypts.append((pu + p['collarette'] + 0.5 * L - 0.15, t, 0.5 * L, p['crypt_wid'] * rng.uniform(0.8, 1.1), True))
    while len(crypts) < p['crypt_large'] + p['crypt_n']:      # small crypts centred on the collarette
        t = rng.uniform(0, 2 * np.pi); sz = rng.uniform(0.5, 1.2)
        crypts.append((pu + p['collarette'] + rng.uniform(-p['crypt_band'], p['crypt_band']), t, 0.5 * p['crypt_len'] * sz, 0.5 * p['crypt_wid'] * sz, False))
    for k in range(p['crypt_base']):      # small crypts at the root
        sz = rng.uniform(0.35, 0.7)
        crypts.append((rng.uniform(li - 0.85, li - 0.45), rng.uniform(0, 2 * np.pi), 0.5 * p['crypt_len'] * sz, 0.5 * p['crypt_wid'] * sz, False))
    # the collarette's lobes: it bulges out over each large crypt's mouth
    lobe = np.zeros_like(th)
    for (cr, t, a_, b_, big) in crypts:
        if big: dth = np.angle(np.exp(1j * (th - t))); lobe = np.maximum(lobe, np.exp(-(dth * (pu + p['collarette']) / (2.2 * b_)) ** 2))
    rc = rc0 + p['lobe_push'] * lobe
    dcol = r - rc; collar = np.exp(-(dcol / p['collar_w']) ** 2); inner = 1 - sstep(-0.15, 0.15, dcol)
    # flow round the crypts: the strands are read at points pulled toward each crypt's centre line, so a strand that
    # would run through a crypt bows round its edge instead
    Xf, Zf = Xw.copy(), Zw.copy()
    for (cr, t, a_, b_, big) in crypts:
        cx, cz = cr * math.cos(t), cr * math.sin(t); ur, uz = math.cos(t), math.sin(t)
        dx = Xw - cx; dz = Zw - cz; pr = dx * ur + dz * uz; pt = -dx * uz + dz * ur
        g = np.exp(-(pr / (1.2 * a_)) ** 2) * np.exp(-(np.maximum(np.abs(pt) - b_, 0) / (1.5 * b_)) ** 2)
        sh = 1.1 * b_ * np.sign(pt) * np.minimum(np.abs(pt) / b_, 1.0) * g      # (tangential: the strand moves sideways)
        Xf -= sh * -uz; Zf -= sh * ur
    # trabeculae and Schwalbe's folds
    oct_patch = [0.5 + 0.5 * (1 + value_fbm(n, p['half'], rng, cell=1.6 / p['fibre_lac'] ** k, octaves=3)) for k in range(p['fibre_octaves'])]
    fib = gabor_fbm(Xf, Zf, rng, p['fibre_density'], p['fibre_wave'], p['fibre_len'], p['fibre_wid'], (pu + 0.3, li + 0.2),
                    p['fibre_octaves'], p['fibre_lac'], p['fibre_gain'], oct_patch)
    fold = gabor(Xw, Zw, rng, p['fibre_density'] * 1.6, p['fold_wave'], p['fold_len'], p['fold_wid'], (pu, pu + p['collarette'] + 0.6))
    strands = (fib * (1 - inner) + p['fold_amp'] * fold * inner) * patchy
    # the pale trabeculae (John 2026-12-18, the sunburst: every crest was whitened, most of all in the fine folds at the
    # pupil, so straight white rays ran out from the pupil). Now only the ciliary zone's strands whiten: there the
    # collagen trabeculae show, while the pupillary zone lies under the thick border layer (Remington)
    crest = np.clip(strands, 0, None) / 2.0
    white = np.clip(crest * (p['white_in'] + (1 - p['white_in']) * (1 - inner)) * sstep(0.0, 0.35, dcol + 0.1 * (1 - inner)), 0, 1) ** 1.1
    # crypts: diamond-shaped (Edwards 2016: "diamond-shaped lacunae"), an L1.4 distance in each crypt's own frame
    white = white * (0.35 + 0.65 * (1 - sstep(0.55, 0.95, u)))      # the border layer thickens again at the root (Remington)
    crypt = np.zeros_like(r)
    for (cr, t, a_, b_, big) in crypts:
        cx, cz = cr * math.cos(t), cr * math.sin(t); ur, uz = math.cos(t), math.sin(t)
        dx = Xc - cx; dz = Zc - cz; d = ((np.abs(dx * ur + dz * uz) / a_) ** 1.4 + (np.abs(-dx * uz + dz * ur) / b_) ** 1.4) ** (1 / 1.4)      # (between a diamond and a lens)
        crypt = np.maximum(crypt, 1 - sstep(0.55, 1.0, d))
    crypt *= (r > pu + 0.35) & (r < li - 0.1)
    crypt = crypt * (1 - 0.35 * np.clip(fib, 0, 2) / 2)      # strands cross the deeper crypts
    # circular contraction furrows, broken into arcs
    ph = 2 * np.pi * (r / p['furrow_wave']) + 2.5 * periodic_fbm(th, rng, octaves=4, base=3)
    arcs = sstep(0.0, 0.5, periodic_fbm(th, rng, octaves=3, base=4) + 0.15)
    zone = sstep(p['furrow_from'], p['furrow_from'] + 0.06, u) * (1 - sstep(p['furrow_to'] - 0.05, p['furrow_to'], u))
    furrow = np.clip(np.cos(ph), 0, 1) ** 4 * arcs * zone
    # ruff
    # the pupil's outline (John 2026-12-12, "now the round black spot as well"): not a circle. Wyatt 1995 ("The form of the
    # human pupil", Vision Research 35) describes the pupil's edge as a circular Fourier series: low orders give its
    # slight oval and lopsidedness, and the high orders come from the ruff, scalloped by Schwalbe's radial folds
    # (Wikipedia, Iris (anatomy)). Here: a Fourier series of orders 2 to 6 for the shape, and the ruff's own scallop
    pe = pu + p['pupil_shape'] * periodic_fbm(th, rng, octaves=3, base=2, gain=0.6)
    rw = p['ruff_w'] + p['ruff_scallop'] * periodic_fbm(th, rng, octaves=3, base=40)
    pe = pe + 0.5 * p['ruff_scallop'] * periodic_fbm(th, rng, octaves=2, base=48)      # (the margin follows the folds' ends)
    ruff = (1 - sstep(0.6, 1.0, (r - pe) / rw)) * (r >= pe)
    # flecks
    fl = [(rr * math.cos(t), rr * math.sin(t)) for rr, t in zip(rng.uniform(pu + 1.0, li - 0.6, p['fleck_n']), rng.uniform(0, 2 * np.pi, p['fleck_n']))]
    ff, _ = worley_f1(X, Z, fl, p['fleck_r'], p['fleck_r'] * 1.4); fleck = 1 - sstep(0.7, 1.0, ff)
    # the layers, base first (Lefohn: semi-transparent layers over a base)
    # the zones' coordinate s (John 2026-12-12, "fix the circles"): the colour zones are not circles round the pupil. The
    # pupillary zone ends at the collarette, so inside it s runs from the margin to the collarette's own zigzag radius;
    # outside it runs from the collarette to a limbus whose radius wanders by its own periodic fBm; and the whole of s
    # is domain-warped by value fBm, so no zone boundary is a circle
    rl = li + p['limbus_wobble'] * periodic_fbm(th, rng, octaves=4, base=7)
    sc = p['collarette'] / (li - pu)
    zs = np.where(r < rc, sc * (r - pu) / (rc - pu), sc + (1 - sc) * (r - rc) / (rl - rc))
    zs = np.clip(zs + p['zone_warp'] * value_fbm(n, p['half'], rng, cell=0.9, octaves=3), 0, 1)
    k = np.array([0.0, sc, 0.55, 0.8, 0.93, 1.0]); cols = np.array([pal[3], pal[3] * 0.85 + pal[4] * 0.15, pal[2] * 0.5 + pal[3] * 0.5, pal[2], pal[1], pal[0] * 0.5])      # (no pale band: a smooth fall from pupil to root)
    c = np.stack([np.interp(zs, k, cols[:, j]) for j in range(3)], -1)
    c = c * (1 + p['collar_light'] * collar[..., None])                                          # the ridge, the iris's thickest part, catches the light
    c = c * (1 + p['fibre_amp'] * np.clip(strands, -2, 2)[..., None])                         # stroma strands: lighter ridges, darker valleys
    W = srgb_to_lin(np.array(p['white_tone']) / 255.0)
    a = np.clip(p['white_amt'] * white, 0, 0.9)[..., None]; c = c * (1 - a) + W[None, None] * a      # the white fibres
    v = (p['inner_veil'] * inner)[..., None]; c = c * (1 - v) + W[None, None] * v                 # the pupillary zone's even pale veil
    cover = sstep(-0.25, 0.25, periodic_fbm(th, rng, octaves=3, base=2) + 2 * p['ring_cover'] - 1)      # an uneven ring: gaps round the circle
    # the ring's pigment lies along the pupillary zone's radial folds (Schwalbe's), densest at the pupil and ragged out to
    # the collarette's zigzag (Liu et al. 2010: "an inner brown ring around the pupil"), not an even fill (John
    # 2026-12-18, "wrong shading for the radial part"). PROVISIONAL: the streak contrast and the fall to 0.6 at the collarette
    rad = np.clip(1 - (r - pu) / np.maximum(rc - pu, 0.3), 0, 1)
    ring2 = inner * cover * (0.6 + 0.4 * rad) * np.clip(0.55 + 0.45 * fold / 1.5, 0.1, 1.0)
    ring = ring2[..., None]
    RT = srgb_to_lin(np.array(p['ring_tint']) / 255.0)
    c = c * (1 - p['ring_dark'] * ring) + RT[None, None] * (p['ring_dark'] * 0.35) * ring          # darker and toward the ring's own pigment
    c = c * (1 - p['furrow_dark'] * furrow[..., None]) + pal[0][None, None] * p['furrow_dark'] * furrow[..., None]
    c = c * (1 - p['crypt_dark'] * crypt[..., None]) + (pal[0] * 0.3)[None, None] * p['crypt_dark'] * crypt[..., None]
    c = c * (1 - p['fleck_dark'] * fleck[..., None]) + np.array([0.09, 0.05, 0.03])[None, None] * p['fleck_dark'] * fleck[..., None]
    c = c * (1 - ruff[..., None]) + np.array([0.04, 0.025, 0.02])[None, None] * ruff[..., None]
    c = np.where((r < pe)[..., None], 0.004, c)
    height = 0.5 + 0.1 * np.clip(strands, -2, 2) + 0.25 * white - 0.45 * crypt * (p['crypt_dark'] > 0) - 0.15 * furrow * (p['furrow_dark'] > 0) + 0.1 * ruff
    return dict(albedo=np.clip(c, 0, 1), height=np.clip(height, 0, 1), white=white, pupil_edge=pe, zones=zs, rc=rc, rl=rl, layers=dict(ring=ring2, strands=strands, collar=collar, crypt=crypt, furrow=furrow, ruff=ruff, fleck=fleck), half=p['half'])


def cached(cache, p=None, palette=None):
    """the textures from the disk cache, keyed on the parameters, the palette and this file"""
    f = os.path.join(cache, 'iris_%s.npz' % key(p, palette))
    if os.path.exists(f): d = np.load(f); return dict(albedo=d['albedo'], height=d['height'], half=float(d['half'])), True
    b = build(p, palette); os.makedirs(cache, exist_ok=True)
    np.savez_compressed(f, albedo=b['albedo'].astype(np.float32), height=b['height'].astype(np.float32), half=b['half']); return b, False


if __name__ == '__main__':      # python3 blender/face/iris_tex.py OUT.png : a check sheet of the layers and the result
    import sys, time
    from PIL import Image
    t = time.time(); b = build(); print('built in %.1f s' % (time.time() - t))
    to8 = lambda a: (np.clip(a, 0, 1) * 255).astype(np.uint8)
    srgb = lambda c: np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)
    L = b['layers']; tiles = [srgb(b['albedo']), np.repeat(b['height'][..., None], 3, -1)] + [np.repeat(((v - v.min()) / (np.ptp(v) + 1e-9))[..., None], 3, -1) for v in (L['strands'], L['collar'], L['crypt'], L['furrow'])]
    s = 512; ims = [Image.fromarray(to8(a)).resize((s, s)) for a in tiles]; sheet = Image.new('RGB', (s * 3, s * 2))
    for i, im in enumerate(ims): sheet.paste(im, ((i % 3) * s, (i // 3) * s))
    sheet.save(sys.argv[1]); Image.fromarray(to8(srgb(b['albedo']))).save(sys.argv[1].replace('.png', '_full.png'))
