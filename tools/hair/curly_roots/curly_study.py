"""Curly hair with lifted roots: a study (John 2026-12-18, "tests curly lifted roots").

Two inputs, swept together on the house head and its accepted roots:
  - ROOT LIFT: the angle at which a hair leaves the scalp, measured off the scalp's tangent plane, in the direction the
    hair is combed (the part-aware comb of root_patterns/study.py). Natural is the follicle's own exit angle
    (scalp_field: 12.5 deg sides, 15 deg front hairline, 35 deg mid-scalp; Park 2023 citing Unger 2004, Wu 2025).
    Lifted is a styled root: salon base control puts it at 45 deg (off base), 90 deg (half off base) and 135 deg
    (on base, past the normal, i.e. leaning back over its base) (Zoltan, eHair College lesson 5, as standard_profile).
    The root is CLAMPED in that direction (the follicle anchors the shaft about 4 mm deep at its angle): the step the
    root-pattern study named as missing ("a follicle-length clamp", section 6 there).
  - CURL: each hair's natural shape is a helix of radius R and pitch p, i.e. a rod with natural curvature
    kappa0 = R / (R^2 + c^2) and torsion tau0 = c / (R^2 + c^2), c = p / 2 pi (Bertails et al. 2006, Super-Helices).
    R from measured curvature: Lasisi et al. 2016 (AMNH), mean curvature 0.042 (European), 0.395 (African), per mm
    as curve diameter halved (units inferred, see the doc); the curl meter of De La Mettrie et al. 2007 and Loussouarn
    et al. 2007 splits types V-VI from VII-VIII at a 9.8 mm curve diameter. Pitch from the curl index (relaxed over
    extended length, Loussouarn 2007's definition): a helix's index is p / sqrt((2 pi R)^2 + p^2).

Each guide is a lock (a ringlet: hairs that curl together) solved as ONE Kirchhoff rod with tools/solvers/hair/
tail_lock_rods.py (clamped root frame, natural curl and twist, gravity, lock-on-lock contact at the lock's packed
radius, the head and body as a signed distance field). The prediction it is checked against: Miller, Lazarus, Audoly
and Reis 2014 (PRL 112, 068103, "Shapes of a suspended curly hair"): a hanging naturally curved rod keeps its helix only
over the last s_LH = 3 / (2 w_bar) kappa0^-1 = 1.5 Lb^3 kappa0^2 of its length (w_bar = w / (B kappa0^3), nu = 0.5),
straight above that, Lb = (EI / w)^(1/3) the bending length.

    python3 tools/hair/curly_roots/curly_study.py HEAD.json.gz OUT [--cache DIR] [--quick] [--full-check CASE]

Stages (each cached on its own inputs, tools/hair/stage_cache.py): scalp, roots, sdf, walk (the straight pattern's
drawn lines: the prior for the part- and whorl-aware graph), guides (graph QR), then one rod hang per case
(K guides; or every root for --full-check), gauges, figures. --quick: K = 64 and three cases.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '../root_patterns'))
sys.path.insert(0, os.path.join(HERE, '../../solvers/hair'))
import scalp_field as SF  # noqa: E402
import stage_cache as SC  # noqa: E402
import hang_rods as HR  # noqa: E402
import tail_lock_rods as TR  # noqa: E402
import study as RP  # noqa: E402  (root_patterns/study.py)

MM = SF.MM
SHORTEN = None                       # --shorten FILE.npy: mm off each root's length (length_field.py, a bevel grown from the roots)
COHESION = False                     # --cohesion: lock_cohesion's friction between neighbouring locks
PATTERN = 'straight'                 # the root pattern the roots are combed by (--pattern)
LENGTH_MM = RP.LENGTH_MM            # 200 mm, as the root-pattern study (STYLE)
PACKING = 0.165                     # standard_profile: hair volume share in a packed lock (rod solve of the natural part)
CLEAR_MM = 1.0                      # standard_profile: no node nearer the skin than this
CURL_FROM_MM = 3.0                  # EXPERIMENTAL: a curly hair is curved from the bulb (Thibaut et al. 2005, "Human hair
#                                     shape is programmed from the bulb"), so its curl starts at the skin; 3 mm ease-in
SEGS_PER_TURN = 12                  # TOOL: rod segments per turn of the helix (and no longer than 4 mm)
ITERS, RAMP = 3000, 900             # TOOL: tail_lock_rods iterations and load ramp for this study (its own: 4000, 1000)

# curls: (R mm, curl index i = relaxed / extended length). Flags in CURLS_SRC
CURLS = {
    'straight': (0.0, 1.0),
    'wavy': (20.0, 0.85),
    'curly': (10.0, 0.60),
    'ringlet': (5.0, 0.45),
}
CURLS_SRC = {
    'straight': 'reference',
    'wavy': 'SOURCED R: Lasisi 2016 European mean curvature 0.042/mm -> R 24 mm (rounded to 20); i EXPERIMENTAL',
    'curly': 'EXPERIMENTAL R between the European and African means (Lasisi 2016); i EXPERIMENTAL',
    'ringlet': 'SOURCED R: curve diameter 10 mm, the curl meter boundary of types VI/VII (De La Mettrie 2007); '
               'i EXPERIMENTAL (4C hair shrinks over 70%: i under 0.3, blog-level, not used)',
}
# Slight waves (John 2026-12-18: "too much curly, slight wavy hair"): the Face Creator's own wave as ground truth
# (main.js wavyMass, as tools/hair/wavy_flow.py reads it: an elliptical helix 0.034 HH out and 0.040 HH sideways, mean
# radius 8.1 mm; wavelength 0.5 + 0.08 x section HH = 110 to 180 mm, 140 mm used here; grown in by depth from z 0.30 to
# -0.05 HH; the last inch straight, END_STRAIGHT_MM), and a slighter one at half its height (EXPERIMENTAL).
# A wave this loose is far past Miller et al.'s helical length (1.5 Lb^3 kappa^2 = 29 mm for the creator's), so
# gravity would pull it out: the rest wave is preloaded by 1 + h / (Lb^3 k^2), h the hair hanging below (wavy_flow's
# small-amplitude Kirchhoff rod result, checked there against a free rod to 0.2 mm).
WAVES = {'creator_wave': (0.5 * (0.034 + 0.040) / MM, 140.0), 'slight_wave': (0.25 * (0.034 + 0.040) / MM, 140.0)}
WAVE_Z = (0.30, -0.05)              # SOURCED (creator wavyMass): the wave grows in over this depth (HH)
WAVE_END_MM = 25.0                  # wavy_flow END_STRAIGHT_MM (stylists leave about an inch)
WAVE_LENGTH_MM = 300.0              # STYLE: past the shoulder, so the creator's wave (from jaw level) is on the hair
for _k, (_r, _p) in WAVES.items():
    CURLS[_k] = (_r, _p / math.sqrt((2 * math.pi * _r) ** 2 + _p * _p))
    CURLS_SRC[_k] = 'SOURCED (creator wavyMass) amplitude and wavelength' if _k == 'creator_wave' else \
        'EXPERIMENTAL: half the creator wave height, same wavelength'
# Noisy waves (John 2026-12-18: "add some noise, too regular waves"): (1) SOURCED, the creator's own variation: each
# section round the head has its own wavelength, 0.5 + 0.08 x section HH (110 to 180 mm), and phase (wavy_flow
# creator_wave); (2) EXPERIMENTAL, per lock: height x U(1 -/+ WAVE_NOISE['amp']), wavelength x U(1 -/+ 'lam'); along
# each lock the bend is modulated by a smooth random field (+/- 'along', correlation 'corr' wavelengths), since a real
# hair's curvature varies along it (Lasisi 2016 measure each hair's largest and smallest curve diameter; values not
# printed, so the size is a guess)
WAVES['creator_wave_noisy'] = WAVES['creator_wave']
CURLS['creator_wave_noisy'] = CURLS['creator_wave']
CURLS_SRC['creator_wave_noisy'] = 'creator wave with its per-section wavelength and phase (SOURCED) and lock noise (EXPERIMENTAL)'
WAVE_NOISE = dict(amp=0.3, lam=0.15, along=0.3, corr=1.0, length=0.1)
# 'length' (John 2026-12-18: "change our root noising", for the lock ends): each lock's length x U(1 -/+ length),
# keyed on its root like the rest of the lock noise, so the ends of a layered, point-cut head fall lock by lock instead
# of on one line (EXPERIMENTAL: +/- 30 mm on the 300 mm study hair; the curtain's cut still grades the front)
CASES_WAVE = [(l, w) for w in WAVES for l in ('natural', 'off_base', 'half_off', 'on_base')]


def length_of(curl):
    return WAVE_LENGTH_MM if curl in WAVES else LENGTH_MM


LIFTS = {'natural': None, 'off_base': 45.0, 'half_off': 90.0, 'on_base': 135.0}   # deg off the tangent plane
CASES_QUICK = [('natural', 'straight'), ('natural', 'curly'), ('half_off', 'curly')]


def helix(R, i):
    """Curvature, torsion (per mm) and pitch (mm) of a helix of radius R with curl index i (p / turn arc)."""
    if R <= 0:
        return 0.0, 0.0, 0.0
    p = 2 * math.pi * R * i / math.sqrt(max(1 - i * i, 1e-9))
    c = p / (2 * math.pi)
    return R / (R * R + c * c), c / (R * R + c * c), p


def miller_helix_mm(kappa, hairs):
    """Miller et al. 2014: the length at the tip that stays helical, 1.5 B kappa^2 / w (nu = 0.5)."""
    EI, w = hairs * TR.EI_HAIR, hairs * TR.W_HAIR
    return 1.5 * EI * kappa * kappa / w


# ------------------------------------------------------------------------------------------------ roots and frames
def root_frames(R, lift_deg):
    """Each root's clamped frame (columns d1, d2, t) in mm. t leaves at lift_deg off the tangent plane toward the comb
    direction (natural: the follicle's own exit angle). Past 90 deg it leans back over its base (on base)."""
    P, N = R['P'], R['N']
    pat = RP.PATTERNS[PATTERN]
    g = RP.growth(P, N, pat)
    h, _ = RP.comb(P, N, pat, g)
    h = h - (h * N).sum(1, keepdims=True) * N
    h = h / np.linalg.norm(h, axis=1, keepdims=True)
    a = np.radians(R['exit'] if lift_deg is None else np.full(len(P), float(lift_deg)))[:, None]
    t = np.cos(a) * h + np.sin(a) * N
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    d1 = np.cross(t, h); d1 /= np.linalg.norm(d1, axis=1, keepdims=True)     # (across the comb)
    d2 = np.cross(t, d1)
    return np.stack([d1, d2, t], 2)


def head_fn(sdf):
    """tail_lock_rods' head contact from the body field: depth inside (mm, lock radius and clearance included) and
    the outward normal."""
    def head(pts_mm, rad):
        d, g = HR._sample(sdf, pts_mm * MM)
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
        return rad + CLEAR_MM - d / MM, g
    return head


GUIDE_ENVELOPE = 0.0               # EXPERIMENTAL (being tested): a guide's contact radius is at least this share of its
#                                     curl radius R, so K guides fill the space of the curls they stand for


FILL_PROFILE = False                # the fill field's rest follows the hair's length (fill_field.REST_PROFILE); --fill-profile


def hang_rods_case(R, sel, sdf, lift, curl, hairs_each, seed_keys, envelope=0.0, fill_k=0.0):
    """One case: the guides `sel` as Kirchhoff locks. Returns X (K, M+1, 3) in HH and the solver's report."""
    Rc, ic = CURLS[curl]
    kap, tau, pitch = helix(Rc, ic)
    P = R['P'][sel] / MM
    fr = root_frames(dict(P=R['P'][sel], N=R['N'][sel], exit=R['exit'][sel]), LIFTS[lift])
    n = len(sel)
    turn = 2 * math.pi * math.sqrt(Rc ** 2 + (pitch / 2 / math.pi) ** 2) if Rc > 0 else 1e9
    TR.SEG_MM = min(4.0, turn / SEGS_PER_TURN)
    TR.ITERS, TR.RAMP = ITERS, RAMP
    hand = np.where(SC.unit_hash(seed_keys, 21) < 0.5, -1.0, 1.0)         # EXPERIMENTAL: either hand, half each
    phase = 2 * np.pi * SC.unit_hash(seed_keys, 22)                       # ringlets curl out of step with each other

    Lh = length_of(curl)
    Ls = np.full(n, float(Lh))
    if curl.endswith('_noisy') and WAVE_NOISE.get('length', 0) > 0:
        Ls = Lh * (1 + WAVE_NOISE['length'] * (2 * SC.unit_hash(seed_keys, 36) - 1))
    if SHORTEN is not None:            # the length field (length_field.py): the root noise stays on top of it
        Ls = np.maximum(Ls - SHORTEN[sel], 4 * TR.SEG_MM)

    if curl.endswith('_noisy'):
        th = np.arctan2(P[:, 0], -(P[:, 1] - SF.CENTRE[1] / MM))              # (round the head, 0 at the front)
        a_ = np.abs(th)
        sec = np.minimum(4, np.floor((a_ + 0.2) / 0.75)).astype(int)
        lam = (0.5 + 0.08 * sec) / MM * (1 + WAVE_NOISE['lam'] * (2 * SC.unit_hash(seed_keys, 31) - 1))
        phase = np.array([0.0, 1.9, 3.6, 5.1, 0.8])[sec] + np.where(th > 0, 0.6, 0.0) + 0.6 * (SC.unit_hash(seed_keys, 34) - 0.5)
        Rn = Rc * (1 + WAVE_NOISE['amp'] * (2 * SC.unit_hash(seed_keys, 32) - 1))
        cn = lam / (2 * np.pi)
        kap = (Rn / (Rn ** 2 + cn ** 2))[:, None]
        tau = cn / (Rn ** 2 + cn ** 2)
        ws = [np.stack([SC.unit_hash(seed_keys, 40 + j), SC.unit_hash(seed_keys, 50 + j)], 1) for j in range(3)]

        def along(s):                                                    # smooth noise along each lock, unit-ish RMS
            out = 0.0
            for j, (f, amp) in enumerate(((1.0, 1.0), (1.7, 0.5), (2.9, 0.25))):
                out = out + amp * np.sin(2 * np.pi * f * s / (WAVE_NOISE['corr'] * lam[:, None]) + 2 * np.pi * ws[j][:, :1])
            return out / 0.8
    else:
        lam = np.full(n, WAVES[curl][1] if curl in WAVES else 1.0)

    def rest(s):
        if curl in WAVES:
            z = P[:, 2:3] * MM - s * MM                                  # (the depth the hair reaches, hanging)
            Lc = Ls[:, None]
            grow = SF.sm(WAVE_Z[0], WAVE_Z[1], z) * SF.sm(Lc, Lc - WAVE_END_MM, s)
            k = 2 * math.pi / lam[:, None]
            pre = 1.0 + np.maximum(Lc - s, 0.0) / (TR.EI_HAIR / TR.W_HAIR * k * k)
            mod = 1.0 + WAVE_NOISE['along'] * np.clip(along(s), -1.5, 1.5) if curl.endswith('_noisy') else 1.0
            return kap * grow * pre * mod, hand * tau, phase
        grow = np.clip(s / CURL_FROM_MM, 0, 1); grow = grow * grow * (3 - 2 * grow)
        return kap * grow, hand * tau, phase
    rad = np.full(n, max(math.sqrt(hairs_each * HR.HAIR_AREA_MM2 / (math.pi * PACKING)), envelope * Rc))
    t0 = time.time()
    head = head_fn(sdf)
    ff = None
    if fill_k > 0:
        # the fill field (fill_field.py): each guide carries the hair it stands for as volume
        import fill_field as FF
        M = int(np.ceil(Lh / TR.SEG_MM)); seg = Lh / M
        lo = sdf['lo'] / MM; hi = lo + (np.array(sdf['d'].shape) - 1) * sdf['voxel'] / MM
        spacing = RP.GUIDE_MM * math.sqrt(len(R['P']) / n)
        ff = FF.FillField(head, lo, hi, hairs_each * FF.HAIR_AREA_MM2 * seg, spacing, k=fill_k,
                          head_k=TR.HEAD_K, seg_s=np.tile(np.arange(M + 1) * seg, n),
                          profile=FILL_PROFILE)
        head = ff
    coh = None
    if COHESION:
        import lock_cohesion as LC
        cx, cy = RP.chart(R['P'][sel])
        side = np.where(cy < RP.PART_END_Y, np.sign(cx), 0)
        Mseg = int(np.ceil(Ls.max() / TR.SEG_MM))
        coh = LC.Cohesion(P, side, Ls / Mseg, hairs_each)
    out = TR.solve(P, fr, Ls, np.full(n, float(hairs_each)), rad, head=head, rest=rest, force=coh,
                   log=lambda m: print('   ', m, file=sys.stderr))
    rep = dict(out['report'], cohesion=None if coh is None else coh.stats, seconds=round(time.time() - t0, 1), seg_mm=round(TR.SEG_MM, 2), kappa=kap, tau=tau,
               pitch_mm=pitch, lock_radius_mm=float(rad[0]), fill=None if ff is None else ff.report())
    return out['x'] * MM, rep


# ------------------------------------------------------------------------------------------------ gauges
def axis_of(X, win_mm, seg_mm):
    """The strand's axis: a running mean over one turn of its curl (box window, ends shrunk)."""
    if win_mm <= 0:
        return X.copy()
    w = max(1, int(round(win_mm / seg_mm)))
    S, N, _ = X.shape
    C = np.concatenate([np.zeros((S, 1, 3)), np.cumsum(X, 1)], 1)
    A = np.empty_like(X)
    for k in range(N):
        a, b = max(0, k - w // 2), min(N, k + w // 2 + 1)
        A[:, k] = (C[:, b] - C[:, a]) / (b - a)
    return A


def gauges(X, R, sel, sdf, curl, rep):
    """Numbers for one settle (X in HH). Lengths in mm."""
    Rc, ic = CURLS[curl]
    kap, tau, pitch = helix(Rc, ic)
    seg = rep['seg_mm']
    turn = 2 * math.pi * math.sqrt(Rc ** 2 + (pitch / 2 / math.pi) ** 2) if Rc > 0 else 0.0
    A = axis_of(X, turn, seg)
    Xm, Am = X / MM, A / MM
    S, N, _ = X.shape
    s = np.arange(N) * seg
    LEN = length_of(curl)
    out = {}
    # height of the axis off the skin at 10 / 20 / 40 mm along the hair, for roots on top of the head
    d = HR._sample(sdf, A.reshape(-1, 3))[0].reshape(S, N) / MM
    top = np.hypot(*RP.chart(R['P'][sel])) < 110
    for at in (10, 20, 40, 80):
        k = min(N - 1, int(round(at / seg)))
        out['axis_height_top_mm_at%d' % at] = round(float(np.median(d[top, k])), 1)
    # curl kept along the hair: mean distance of the strand from its own axis, by quarter
    r = np.linalg.norm(Xm - Am, axis=2)
    q = {}
    for lo_, hi_ in ((0.05, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.95)):
        m = (s >= lo_ * LEN) & (s < hi_ * LEN)
        q['%d-%d%%' % (lo_ * 100, hi_ * 100)] = round(float(np.median(r[:, m])), 2)
    out['curl_radius_mm_by_quarter'] = q
    # (the running mean is exact only where its window lies wholly on the hair: half a turn in from each end. Waves are
    # gauged there, past the creator's onset depth, against the rest height)
    if Rc > 0:
        hw = 0.5 * turn
        ok = (s >= hw) & (s <= s[-1] - hw)
        lower = ok & (s >= 0.5 * LEN)
        out['wave_height_mm_lower_half'] = round(float(np.median(r[:, lower])), 2) if lower.any() else -1.0
    out['curl_radius_rest_mm'] = Rc                              # (a helix is R from its axis everywhere)
    # the settle: tip drop below the root, hang ratio (root to tip straight distance over the length: 1 - shrinkage)
    out['tip_drop_mm_median'] = round(float(np.median((X[:, 0, 2] - X[:, -1, 2]) / MM)), 1)
    out['hang_ratio_median'] = round(float(np.median(np.linalg.norm(Xm[:, -1] - Xm[:, 0], axis=1) / LEN)), 3)
    # volume: silhouette area of the hair outside the head, front and side (2 mm pixels, each node a disc of the
    # lock's radius); and the hair's width at chin height (front view)
    out.update(silhouettes(Xm, rep['lock_radius_mm'], sdf))
    # crossings: neighbouring roots (within 1.6 x the guide spacing) whose order across the fall swaps root to tip
    out['order_swaps_share'] = round(order_swaps(X, R['P'][sel], R['N'][sel]), 3)
    # the part: how many top guides end their first 60 mm on the other side of the midline, and the open part width
    out.update(part_gauge(Xm, R['P'][sel] / MM, rep['lock_radius_mm'], LEN))
    out['miller_helix_mm'] = round(miller_helix_mm(kap, 1.0), 0) if kap else 0.0
    return out


def _raster(P2, rad, lo, px, shape):
    img = np.zeros(shape, bool)
    ij = np.floor((P2 - lo) / px).astype(int)
    rr = max(0, int(math.ceil(rad / px)))
    for di in range(-rr, rr + 1):
        for dj in range(-rr, rr + 1):
            if di * di + dj * dj <= (rr + 0.5) ** 2:
                a, b = ij[:, 0] + di, ij[:, 1] + dj
                ok = (a >= 0) & (a < shape[0]) & (b >= 0) & (b < shape[1])
                img[a[ok], b[ok]] = True
    return img


_HEAD_SIL = {}


def silhouettes(Xm, rad, sdf):
    px = 2.0
    lo = np.array([-200.0, -200.0]); shape = (200, 220)
    pts = Xm.reshape(-1, 3)
    if 'front' not in _HEAD_SIL:
        # the head and body's own silhouette from the field (any voxel inside), so hair area is hair beyond the body
        dd = sdf['d']; L0 = sdf['lo'] / MM; v = sdf['voxel'] / MM
        ins = np.argwhere(dd < 0) * v + L0
        _HEAD_SIL['front'] = _raster(ins[:, [0, 2]], v / 2, lo, px, shape)
        _HEAD_SIL['side'] = _raster(ins[:, [1, 2]], v / 2, lo, px, shape)
    res = {}
    for name, ax in (('front', [0, 2]), ('side', [1, 2])):
        h = _raster(pts[:, ax], rad, lo, px, shape)
        res['hair_area_cm2_%s' % name] = round(float((h & ~_HEAD_SIL[name]).sum()) * px * px / 100, 1)
    # width of the hair at the chin (z of the lowest head point plus 20 mm is about the chin on the creator head)
    zc = 0.30 / MM
    band = np.abs(pts[:, 2] - zc) < 5
    res['width_mm_at_chin'] = round(float(np.ptp(pts[band, 0])) if band.any() else 0.0, 1)
    zt = 0.62 / MM
    band = np.abs(pts[:, 2] - zt) < 5
    res['width_mm_at_temple'] = round(float(np.ptp(pts[band, 0])) if band.any() else 0.0, 1)
    return res


def order_swaps(X, P, N):
    from scipy.spatial import cKDTree
    t = cKDTree(P)
    pairs = t.query_pairs(1.6 * RP.GUIDE_MM * MM * max(1.0, (len(RP_ROOTS_N) / len(P)) ** 0.5), output_type='ndarray')
    if not len(pairs):
        return 0.0
    i, j = pairs[:, 0], pairs[:, 1]
    # across the fall: the horizontal direction perpendicular to the mean root-to-tip direction of the pair
    f = (X[i, -1] - X[i, 0]) + (X[j, -1] - X[j, 0])
    side = np.cross(f, [0, 0, 1.0]); side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-12)
    a = ((X[j, 0] - X[i, 0]) * side).sum(1)
    k = X.shape[1] - 1
    b = ((X[j, k] - X[i, k]) * side).sum(1)
    ok = np.abs(a) > 0.3 * MM
    return float((np.sign(a[ok]) != np.sign(b[ok])).mean())


RP_ROOTS_N = []


def part_gauge(Xm, Pm, rad, length=LENGTH_MM):
    """The centre part between the front hairline and the crown (chart y -120..0 mm). crossing: share of guides rooted
    within 25 mm of the part whose first 60 mm reach the other side of the midline (x = 0) by more than a lock radius.
    open_mm: the median width of the bare band at the part, seen from above, in the part's zone."""
    x, y = RP.chart(Pm * MM)
    zone = (y > -120) & (y < 0) & (np.abs(x) < 25)
    k60 = max(1, int(round((Xm.shape[1] - 1) * 60.0 / length)))
    if zone.any():
        sgn = np.sign(Pm[zone, 0])
        reach = (Xm[zone, :k60, 0] * -sgn[:, None]).max(1)
        cross = float((reach > rad).mean())
    else:
        cross = 0.0
    # open band: top view, nodes above the head's top region, at 1 mm pixels along x for rows of y across the zone
    pts = Xm.reshape(-1, 3)
    widths = []
    for yy in np.linspace(-40, 40, 9):           # world y (mm) rows over the top of the head, front to crown
        band = (np.abs(pts[:, 1] - yy) < 3) & (pts[:, 2] > 0.80 / MM)
        xs = np.sort(pts[band, 0])
        if len(xs) < 4:
            continue
        lo_ = xs[xs < 0]; hi_ = xs[xs >= 0]
        if not len(lo_) or not len(hi_):
            continue
        widths.append(max(0.0, hi_.min() - lo_.max() - 2 * rad))
    return dict(part_cross_share=round(cross, 3), part_open_mm=round(float(np.median(widths)) if widths else -1.0, 2))


# ------------------------------------------------------------------------------------------------ guides and fill
def pick_guides(R, Xd, K):
    prior = RP.strand_signal(Xd, near_mm=40.0)
    _, L1 = RP.graph(R['P'], prior=prior, tau=25.0)
    _, V1 = RP.eig(L1, K)
    return RP.select('graph_qr', K, R['P'], V=V1), L1


def resample(X, n_out):
    """Strands at a new node count, same length, by arc length (linear)."""
    S, N, _ = X.shape
    t = np.linspace(0, N - 1, n_out)
    i = np.clip(np.floor(t).astype(int), 0, N - 2); f = (t - i)[None, :, None]
    return X[:, i] * (1 - f) + X[:, i + 1] * f


def fill(method, sel, Xk, Pall, L, curl, seg, seed_keys):
    """Every root's strand from the guides' settle. 'naive': harmonic fill of each node relative to its root (what
    the root-pattern study does). 'axis_curl': the guides' axes (one turn's running mean) filled harmonically, and
    each strand's curl regrown about its filled axis: its own hand and phase, the guides' curl radius and turn rate
    along the axis filled harmonically too (the curl is high frequency along the hair: Perm, He et al. 2024, keeps it
    in the high DFT coefficients, apart from the low-frequency shape)."""
    n = len(Pall)
    Rc, ic = CURLS[curl]
    kap, tau, pitch = helix(Rc, ic)
    Y = (Xk - Xk[:, :1]).reshape(len(sel), -1)

    def harm(Ysel):
        u = np.setdiff1d(np.arange(n), sel)
        Yf = np.zeros((n, Ysel.shape[1])); Yf[sel] = Ysel
        Yf[u] = np.linalg.solve(L[np.ix_(u, u)] + 1e-9 * np.eye(len(u)), -L[np.ix_(u, sel)] @ Ysel)
        return Yf
    if method == 'naive' or Rc <= 0:
        return Pall[:, None] + harm(Y).reshape(n, Xk.shape[1], 3)
    turn = 2 * math.pi * math.sqrt(Rc ** 2 + (pitch / 2 / math.pi) ** 2)
    A = axis_of(Xk, turn, seg)
    D = Xk - A                                                  # the curl about the axis
    M1 = Xk.shape[1]
    # each guide's curl in the axis' own frame: radius and angle about the axis (Bishop frame along the axis)
    T, N1, B1 = bishop(A)
    rr = np.linalg.norm(D, axis=2)
    ang = np.unwrap(np.arctan2((D * B1).sum(2), (D * N1).sum(2)), axis=1)
    rate = np.gradient(ang, axis=1)                             # radians per node, signed by hand
    hand_g = np.sign(np.median(rate, 1)); hand_g[hand_g == 0] = 1
    Af = Pall[:, None] + harm((A - Xk[:, :1]).reshape(len(sel), -1)).reshape(n, M1, 3)
    rf = harm(rr)
    ratef = harm(np.abs(rate))
    Tf, Nf, Bf = bishop(Af)
    hand = np.where(SC.unit_hash(seed_keys, 21) < 0.5, -1.0, 1.0)
    phase = 2 * np.pi * SC.unit_hash(seed_keys, 22)
    th = phase[:, None] + hand[:, None] * np.cumsum(ratef, 1)
    return Af + rf[..., None] * (np.cos(th)[..., None] * Nf + np.sin(th)[..., None] * Bf)


def bishop(A):
    """A twist-free frame along polylines A (S, N, 3): tangent, normal, binormal by parallel transport."""
    S, N, _ = A.shape
    T = np.gradient(A, axis=1); T /= np.maximum(np.linalg.norm(T, axis=2, keepdims=True), 1e-12)
    Nn = np.zeros_like(A); Bn = np.zeros_like(A)
    ref = np.where(np.abs(T[:, 0, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
    n0 = ref - (ref * T[:, 0]).sum(1, keepdims=True) * T[:, 0]
    Nn[:, 0] = n0 / np.linalg.norm(n0, axis=1, keepdims=True)
    for k in range(1, N):
        v = Nn[:, k - 1] - (Nn[:, k - 1] * T[:, k]).sum(1, keepdims=True) * T[:, k]
        Nn[:, k] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    Bn = np.cross(T, Nn)
    return T, Nn, Bn


def compare(Xf, Xr, curl, seg):
    """Reconstruction against the full solve (mm): node error, axis error, curl radius error."""
    Rc, ic = CURLS[curl]
    kap, tau, pitch = helix(Rc, ic)
    turn = 2 * math.pi * math.sqrt(Rc ** 2 + (pitch / 2 / math.pi) ** 2) if Rc > 0 else 0.0
    e = np.linalg.norm(Xf - Xr, axis=2).mean(1) / MM
    Af, Ar = axis_of(Xf, turn, seg), axis_of(Xr, turn, seg)
    ea = np.linalg.norm(Af - Ar, axis=2).mean(1) / MM
    rf = np.linalg.norm(Xf - Af, axis=2).mean(1) / MM
    rr = np.linalg.norm(Xr - Ar, axis=2).mean(1) / MM
    return dict(node_mean=round(float(e.mean()), 2), node_p95=round(float(np.percentile(e, 95)), 1),
                axis_mean=round(float(ea.mean()), 2), axis_p95=round(float(np.percentile(ea, 95)), 1),
                curl_radius_full=round(float(rf.mean()), 2), curl_radius_fill=round(float(rr.mean()), 2))


# ------------------------------------------------------------------------------------------------ figures
def draw_cases(res, out, Pall):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = list(res)
    views = [('front', (0, 2), 1), ('side', (1, 2), 1), ('back', (0, 2), -1)]
    fig, axs = plt.subplots(len(names), 3, figsize=(10, 3.4 * len(names)), squeeze=False)
    for r, nm in enumerate(names):
        X = res[nm]['X'] / MM
        for c, (vn, (a, b), fl) in enumerate(views):
            ax = axs[r, c]
            key = {'front': X[:, 0, 1], 'back': -X[:, 0, 1], 'side': -X[:, 0, 0]}[vn]
            for k in np.argsort(key):
                ax.plot(fl * X[k, :, a], X[k, :, b], lw=0.5, color=plt.cm.twilight((X[k, 0, 0] / 219 + 0.5) % 1.0))
            ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(-170, 170); ax.set_ylim(-130, 260)
            if r == 0:
                ax.set_title(vn)
        axs[r, 0].set_ylabel(nm.replace('|', '\n'), fontsize=10)
    fig.tight_layout(); fig.savefig(out, dpi=80); plt.close(fig)


def draw_field(R, fr, out):
    """The root field: the clamped root direction for each lift, top view of the chart (arrows' length = the share of
    the direction lying along the scalp), colour = the lift angle."""
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P, N = R['P'], R['N']
    x, y = RP.chart(P)
    trc, tbc = RP.frame(P, N)
    xb = np.arctan2(y, x)
    fig, axs = plt.subplots(1, len(fr), figsize=(5.0 * len(fr), 5.6))
    for ax, (nm, F) in zip(axs, fr.items()):
        t = F[:, :, 2]
        tang = t - (t * N).sum(1, keepdims=True) * N
        a = np.arctan2((tang * tbc).sum(1), (tang * trc).sum(1)) + xb
        ln = np.linalg.norm(tang, axis=1)
        el = np.degrees(np.arcsin(np.clip((t * N).sum(1), -1, 1)))
        el = np.where((tang * RP.comb(P, N, RP.PATTERNS['straight'], RP.growth(P, N, RP.PATTERNS['straight']))[0]).sum(1) < 0, 180 - el, el)
        sc = ax.quiver(x, -y, ln * np.cos(a), -ln * np.sin(a), el, cmap='viridis', clim=(0, 135), scale=22, width=0.006, headwidth=3.5)
        ax.set_title('%s: root leaves at %s' % (nm, 'its follicle angle' if LIFTS[nm] is None else '%d deg' % LIFTS[nm]))
        ax.set_aspect('equal'); ax.set_xlim(-150, 150); ax.set_ylim(-170, 150); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(sc, ax=axs, shrink=0.7, label='lift: angle off the scalp toward the comb (deg)')
    fig.suptitle('Root lift field, top view (front at the top). Arrow: the root direction projected on the scalp; '
                 'short arrows stand up')
    fig.savefig(out, dpi=85); plt.close(fig)


def _js(o):
    """JSON for numpy values (a noisy wave's per-lock curvature is an array)."""
    a = np.asarray(o)
    return float(np.median(a)) if a.ndim else float(a)


# ------------------------------------------------------------------------------------------------ main
def main():
    global ITERS
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('out')
    ap.add_argument('--cache', default=None)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--K', type=int, default=128)
    ap.add_argument('--cases', default=None, help='lift:curl,lift:curl (default: the full sweep, or the quick set)')
    ap.add_argument('--iters', type=int, default=ITERS, help='rod iterations (the noise-floor check runs a second count)')
    ap.add_argument('--waves', action='store_true', help='the slight-wave sweep (creator wave and half of it)')
    ap.add_argument('--fill-profile', action='store_true', help='the fill rest follows the length (fill_field.py)')
    ap.add_argument('--fill', type=float, default=0.0, help='fill field strength K (fill_field.py); 0 off')
    ap.add_argument('--envelope', type=float, default=GUIDE_ENVELOPE)
    ap.add_argument('--root-profile', default=None, help='import a saved root profile (root_profile.py): its pattern and length field')
    ap.add_argument('--shorten', default=None, help="mm off each root's length, .npy in root order (length_field.py)")
    ap.add_argument('--cohesion', action='store_true', help='friction between neighbouring locks (lock_cohesion.py)')
    ap.add_argument('--pattern', default='straight', help='root pattern for the root frames (root_patterns PATTERNS)')
    ap.add_argument('--full-check', default=None, help='lift:curl to hang on every root and compare with the guides')
    a = ap.parse_args()
    ITERS = a.iters
    global FILL_PROFILE, PATTERN, COHESION, SHORTEN
    SHORTEN = np.load(a.shorten).astype(float) if a.shorten else None
    if a.root_profile:                 # the saved roots (root_profile.py): the pattern and the length field come from it
        import root_profile as RPF
        prof = RPF.load(a.root_profile, head=a.head)
        a.pattern = prof['meta']['pattern']
        SHORTEN = prof['shorten_mm'].astype(float) if prof['shorten_mm'].any() else None
    LEN_TAG = '_lenfield' if SHORTEN is not None else ''
    PATTERN = a.pattern
    FILL_PROFILE = a.fill_profile
    COHESION = a.cohesion
    os.makedirs(a.out, exist_ok=True)
    cache = a.cache or os.path.join(a.out, 'cache')
    t0 = time.time()
    hk = SC.arr_key(SF.load_head(a.head))
    F = SC.cached(cache, 'scalp', (hk, SC.file_key(SF.__file__)), lambda: RP.stage_scalp(a.head))
    R = SC.cached(cache, 'roots', (SC.arr_key(F['P'], F['density']), SC.fn_key(RP.stage_roots), RP.GUIDE_MM),
                  lambda: RP.stage_roots(F))
    RP_ROOTS_N[:] = [len(R['P'])]
    sdf = SC.cached(cache, 'sdf', (hk, SC.fn_key(RP.stage_sdf)), lambda: RP.stage_sdf(a.head))
    pat = RP.PATTERNS['straight']
    code = [SC.fn_key(f) for f in (RP.growth, RP.comb, RP.chart, RP.frame, RP.to3d, RP.part_x, RP._noise, RP.stage_walk)]
    Xd = SC.cached(cache, 'walk_straight', (SC.arr_key(R['P']), repr(pat), code), lambda: RP.stage_walk(a.head, R, pat))
    hpg = RP.HAIRS / len(R['P'])
    K = 64 if a.quick else a.K
    sel, L1 = SC.cached(cache, 'guides', (SC.arr_key(Xd), K, SC.fn_key(pick_guides), SC.fn_key(RP.graph)),
                        lambda: pick_guides(R, Xd, K))
    keys = SC.point_keys(R['P'])
    if a.cases:
        cases = [tuple(c.split(':')) for c in a.cases.split(',')]
    elif a.quick:
        cases = CASES_QUICK
    elif a.waves:
        cases = CASES_WAVE
    else:
        cases = [(l, c) for c in CURLS for l in LIFTS]
    draw_field(R, {nm: root_frames(R, LIFTS[nm]) for nm in LIFTS}, os.path.join(a.out, 'field.png'))
    tr_key = SC.file_key(TR.__file__)
    res = {}
    for lift, curl in cases:
        key = (SC.arr_key(R['P'][sel]), K, lift, curl, LIFTS[lift], CURLS[curl], SC.fn_key(hang_rods_case), WAVE_NOISE,
               SC.fn_key(root_frames), SC.fn_key(head_fn), tr_key, SC.arr_key(sdf['d']), a.envelope) + \
            ((a.fill, SC.file_key(os.path.join(HERE, 'fill_field.py'))) if a.fill else ()) + \
            ((PATTERN, repr(RP.PATTERNS[PATTERN]), SC.fn_key(RP.comb), SC.fn_key(RP.growth)) if PATTERN != 'straight' else ()) + \
            (('cohesion', SC.file_key(os.path.join(HERE, '../../solvers/hair/lock_cohesion.py'))) if COHESION else ()) + \
            (('shorten', SC.arr_key(SHORTEN)) if SHORTEN is not None else ())
        X, rep = SC.cached(cache, 'hang_%s_%s_K%d_e%g%s%s%s%s' % (lift, curl, K, a.envelope, ('_f%g' % a.fill + ('p' if a.fill_profile else '')) if a.fill else '', '' if PATTERN == 'straight' else '_' + PATTERN, '_coh' if COHESION else '', LEN_TAG), key,
                           lambda: hang_rods_case(R, sel, sdf, lift, curl, hpg * len(R['P']) / K, keys[sel],
                                                  envelope=a.envelope, fill_k=a.fill), keep=3)
        g = gauges(X, R, sel, sdf, curl, rep)
        nm = '%s|%s' % (lift, curl)
        res[nm] = dict(X=X, rep=rep, gauges=g)
        print(nm, json.dumps(dict(g, seconds=rep['seconds'], residual=rep['residual_mm'])), file=sys.stderr)
    draw_cases(res, os.path.join(a.out, 'settle.png'), R['P'])
    full = None
    if a.full_check:
        lift, curl = a.full_check.split(':')
        alls = np.arange(len(R['P']))
        key = (SC.arr_key(R['P']), lift, curl, LIFTS[lift], CURLS[curl], SC.fn_key(hang_rods_case),
               SC.fn_key(root_frames), SC.fn_key(head_fn), tr_key, SC.arr_key(sdf['d']))
        if PATTERN != 'straight':           # the straight key stays as it was, so its cached solves still load
            key += (PATTERN, repr(RP.PATTERNS[PATTERN]), SC.fn_key(RP.comb), SC.fn_key(RP.growth))
        if COHESION:
            key += ('cohesion', SC.file_key(os.path.join(HERE, '../../solvers/hair/lock_cohesion.py')))
        if SHORTEN is not None:
            key += ('shorten', SC.arr_key(SHORTEN))
        Xf, repf = SC.cached(cache, 'full_%s_%s%s%s%s' % (lift, curl, '' if PATTERN == 'straight' else '_' + PATTERN, '_coh' if COHESION else '', LEN_TAG), key,
                             lambda: hang_rods_case(R, alls, sdf, lift, curl, hpg, keys), keep=2)
        nm = '%s|%s' % (lift, curl)
        Xk = res[nm]['X'] if nm in res else None
        if Xk is None:
            raise SystemExit('--full-check needs its case among --cases')
        if Xk.shape[1] != Xf.shape[1]:
            Xk = resample(Xk, Xf.shape[1])
        gf = gauges(Xf, R, alls, sdf, curl, repf)
        rec = {}
        for meth in ('naive', 'axis_curl'):
            Xr = fill(meth, sel, Xk, R['P'], L1, curl, repf['seg_mm'], keys)
            rec[meth] = compare(Xf, Xr, curl, repf['seg_mm'])
        guides_in_full = compare(Xf[sel], Xk, curl, repf['seg_mm'])
        full = dict(case=nm, seconds_full=repf['seconds'], seconds_guides=res[nm]['rep']['seconds'], report=repf,
                    gauges_full=gf, gauges_guides=res[nm]['gauges'], fill=rec, guides_vs_full=guides_in_full)
        print('FULL', json.dumps(full, default=_js), file=sys.stderr)
        draw_cases({'full ' + nm: dict(X=Xf), 'guides+%s %s' % ('axis_curl', nm):
                    dict(X=fill('axis_curl', sel, Xk, R['P'], L1, curl, repf['seg_mm'], keys)),
                    'guides+naive ' + nm: dict(X=fill('naive', sel, Xk, R['P'], L1, curl, repf['seg_mm'], keys))},
                   os.path.join(a.out, 'full_check.png'), R['P'])
    rep = dict(guides=int(K), roots=len(R['P']), hairs_per_root_guide=round(hpg, 1), stages=SC.report(),
               seconds=round(time.time() - t0, 1), curls={c: dict(R_mm=CURLS[c][0], index=CURLS[c][1],
                                                                  pitch_mm=round(helix(*CURLS[c])[2], 1),
                                                                  source=CURLS_SRC[c]) for c in CURLS},
               lifts=LIFTS, cases={nm: dict(gauges=v['gauges'], solver=v['rep']) for nm, v in res.items()}, full=full)
    json.dump(rep, open(os.path.join(a.out, 'study.json'), 'w'), indent=1, default=_js)
    print(json.dumps(rep['stages']), file=sys.stderr)


if __name__ == '__main__':
    main()
