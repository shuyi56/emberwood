"""The skull's landmarks worked out from measured skulls, for blender/face/skull_build.py (no Blender needed here).

Source of every number in HOWELLS: W. W. Howells' craniometric data set (Howells 1973, 1989, 1995; the file Howell.csv
from web.utk.edu/~auerbach/HOWL.htm), the mean of its 153 European women (Norse 55, Zalavar 45, Berg 53). Radii
(the names ending in R) are perpendicular distances from the transmeatal axis, the line through the two ear openings,
so for a point on the midline they are plain distances from that axis's midpoint P.

    python3 blender/face/skull_landmarks.py [--plot OUT.png]      prints the landmarks and how well the solve closes

Frame of the solve: origin P, y up, z forward, the Frankfurt plane (ear opening to the orbit's lower rim) level.
"""
import json
import math
import sys

import numpy as np

HOWELLS = dict(      # mm (angles in degrees); mean of 153 European women (BRR, LAR, OSR, BAR: n 98)
    GOL=175.7, NOL=173.9, BNL=95.6, BBH=126.3, XCB=137.9, XFB=116.2, ZYB=125.4, AUB=118.9, ASB=107.5, BPL=92.0, NPH=63.7, NLH=48.6,
    JUB=110.2, NLB=24.6, MAB=60.5, OBH=32.7, OBB=38.8, DKB=21.1, NDS=10.8, WNB=9.1, SIS=3.9, ZMB=89.9, SSS=21.9, FMB=94.8, NAS=17.0,
    EKB=95.1, DKS=10.2, IML=33.1, XML=49.6, MLS=10.0, WMH=21.5, SOS=5.3, GLS=2.2, STB=114.3, FRC=107.2, FRS=26.2, FRF=47.4, PAC=108.4, PAS=23.4, PAF=56.5,
    OCC=93.6, OCS=28.8, OCF=45.4, FOL=35.4, NAR=90.0, SSR=89.8, PRR=95.0, DKR=78.6, ZOR=77.0, FMR=73.6, EKR=68.1, ZMR=68.5, AVR=75.6,
    BRR=114.2, VRR=117.1, LAR=101.1, OSR=39.7, BAR=12.9, NBA=76.8, BBA=55.8, BRA=47.4,
)
OTHER = dict(
    ban_fh=27.0,          # the basion to nasion line against the Frankfurt plane, degrees (Ricketts' cranial deflection, 27 +- 3)
    hertel=15.4,          # the lateral orbital rim to the corneal apex, white women (EyeWiki, "Exophthalmometry")
    globe_off=1.5,        # the globe lies 1 to 2 mm closer to the roof and the lateral wall (Stephan and Davidson 2008)
    porion_up=4.5,        # the Frankfurt plane passes through porion, the ear opening's top, half an ear canal (about 9 mm high) above the axis
    wfb=94.0,             # PROVISIONAL: the forehead's least breadth between the temporal lines (not in Howells' set)
    orbit_depth=45.0,     # the orbit's depth, rim to apex, 40 to 45 mm (EyeWiki, "Bony anatomy of the orbit")
    orbit_axis=23.0,      # the orbit's axis turns 23 degrees toward the midline going back (the lateral walls 45 degrees, the medial walls parallel; ibid.)
    nasal_len=24.0,       # PROVISIONAL: the nasal bone's length, nasion to rhinion (no table found yet)
    nasal_slope=33.0,     # PROVISIONAL: the nasal bones' slope forward of the nasion to prosthion line, degrees
)


def _cspline(x, Y, xq, periodic=False):
    """a cubic spline through (x, Y) read at xq, natural or periodic (numpy only: Blender's Python has no scipy)"""
    x = np.asarray(x, float); Y = np.asarray(Y, float); one = Y.ndim == 1; Y = Y[:, None] if one else Y; n = len(x) - 1; h = np.diff(x)
    if periodic:      # Y[0] equals Y[-1]; unknown second derivatives M[0..n-1]
        A = np.zeros((n, n)); B = np.zeros((n, Y.shape[1]))
        for i in range(n):
            hm, hp = h[i - 1], h[i]; A[i, (i - 1) % n] += hm; A[i, i] += 2 * (hm + hp); A[i, (i + 1) % n] += hp
            B[i] = 6 * ((Y[i + 1] - Y[i]) / hp - (Y[i] - Y[i - 1 if i else n - 1]) / hm)
        M = np.linalg.solve(A, B); M = np.r_[M, M[:1]]
    else:
        A = np.zeros((n + 1, n + 1)); B = np.zeros((n + 1, Y.shape[1])); A[0, 0] = A[n, n] = 1
        for i in range(1, n):
            A[i, i - 1] = h[i - 1]; A[i, i] = 2 * (h[i - 1] + h[i]); A[i, i + 1] = h[i]; B[i] = 6 * ((Y[i + 1] - Y[i]) / h[i] - (Y[i] - Y[i - 1]) / h[i - 1])
        M = np.linalg.solve(A, B)
    xq = np.asarray(xq, float); i = np.clip(np.searchsorted(x, xq, side='right') - 1, 0, n - 1); t0 = (x[i + 1] - xq)[:, None]; t1 = (xq - x[i])[:, None]; hi = h[i][:, None]
    out = (M[i] * t0 ** 3 + M[i + 1] * t1 ** 3) / (6 * hi) + (Y[i] / hi - M[i] * hi / 6) * t0 + (Y[i + 1] / hi - M[i + 1] * hi / 6) * t1
    return out[:, 0] if one else out


def _lsq(res, x, it=200):
    """Levenberg-Marquardt with a numeric Jacobian (numpy only)"""
    lam = 1e-2; r = res(x); c = r @ r
    for _ in range(it):
        J = np.array([(res(x + e) - r) / 1e-5 for e in np.eye(len(x)) * 1e-5]).T
        dx = np.linalg.solve(J.T @ J + lam * np.eye(len(x)), -J.T @ r); r2 = res(x + dx); c2 = r2 @ r2
        if c2 < c:
            x = x + dx; r = r2; lam *= 0.3
            if c - c2 < 1e-14: break
            c = c2
        else:
            lam *= 5
    return x


def _circ2(c0, r0, c1, r1):
    """the two points at r0 from c0 and r1 from c1 (in the sagittal plane)"""
    c0 = np.asarray(c0, float); c1 = np.asarray(c1, float); d = np.linalg.norm(c1 - c0)
    a = (r0 * r0 - r1 * r1 + d * d) / (2 * d); h = math.sqrt(max(r0 * r0 - a * a, 0.0)); e = (c1 - c0) / d; n = np.array([-e[1], e[0]])
    return c0 + a * e + h * n, c0 + a * e - h * n


def sagittal(H=HOWELLS, O=OTHER):
    """the midline landmarks (y, z) by least squares on every chord and radius that ties them, then turned so the basion
    to nasion line makes its measured angle with the Frankfurt plane. Returns (landmarks, residuals in mm)."""
    names = ['n', 'ba', 'br', 'la', 'op', 'pr']
    rad = dict(n='NAR', ba='BAR', br='BRR', la='LAR', op='OSR', pr='PRR')
    chord = [('n', 'ba', 'BNL'), ('ba', 'br', 'BBH'), ('n', 'br', 'FRC'), ('br', 'la', 'PAC'), ('la', 'op', 'OCC'), ('ba', 'op', 'FOL'), ('ba', 'pr', 'BPL'), ('n', 'pr', 'NPH')]

    def res(v):
        P = dict(zip(names, v.reshape(-1, 2)))
        return np.array([np.linalg.norm(P[k]) - H[rad[k]] for k in names] + [np.linalg.norm(P[a] - P[b]) - H[c] for a, b, c in chord])
    x0 = np.array([[25, 86], [-12, -3], [110, 15], [60, -80], [-25, -35], [-38, 87]], float).ravel()      # (y, z) first guesses
    sx = _lsq(res, x0)
    P = dict(zip(names, sx.reshape(-1, 2)))
    d = P['n'] - P['ba']; turn = math.radians(O['ban_fh']) - math.atan2(d[0], d[1]); c, sn = math.cos(turn), math.sin(turn)
    R = lambda p: np.array([p[0] * c + p[1] * sn, -p[0] * sn + p[1] * c])
    P = {k: R(v) for k, v in P.items()}
    r = res(sx); lab = [rad[k] for k in names] + [c_ for _, _, c_ in chord]
    return P, dict(zip(lab, np.round(r, 2)))


def _bulge(a, b, frac, sub, out):
    """the point of the arc from a to b that stands `sub` off the chord at `frac` along it, on the side `out` points to"""
    e = (b - a) / np.linalg.norm(b - a); n = np.array([-e[1], e[0]])
    if n @ out < 0: n = -n
    return a + e * frac + n * sub


def landmarks(H=HOWELLS, O=OTHER):
    """every landmark as (x, y, z), mm, in the Frankfurt frame at the ear axis; x is the +side's, mirror for the other"""
    S, resid = sagittal(H, O); L = {}
    for k, v in S.items(): L[k] = np.array([0.0, v[0], v[1]])
    up = np.array([1.0, 0.0]); fwd = np.array([0.0, 1.0]); back = -fwd
    n, br, la, op, ba, pr = (S[k] for k in ('n', 'br', 'la', 'op', 'ba', 'pr'))
    # the vault's arcs: the frontal, parietal and occipital bones' highest points off their chords
    for name, a, b, frac, sub, out in (('frontal_arc', n, br, 'FRF', 'FRS', fwd + up), ('parietal_arc', br, la, 'PAF', 'PAS', up + back), ('occipital_arc', la, op, 'OCF', 'OCS', back - up)):
        p = _bulge(a, b, H[frac], H[sub], out); L[name] = np.array([0.0, p[0], p[1]])
    # glabella: GOL less NOL in front of nasion along the skull's length, a brow-ridge's height above it
    L['g'] = np.array([0.0, n[0] + 8.0, n[1] + (H['GOL'] - H['NOL'])])      # (8 mm above nasion: PROVISIONAL)
    # the orbit: its lower rim on the Frankfurt plane, its height above that, dacryon and ectoconchion on its mid height
    fh = O['porion_up']; yc = fh + H['OBH'] / 2; L['fh_y'] = fh; L['orbit_centre_y'] = yc
    zd = math.sqrt(H['DKR'] ** 2 - yc ** 2); ze = math.sqrt(H['EKR'] ** 2 - yc ** 2)
    L['d'] = np.array([H['DKB'] / 2, yc, zd]); L['ek'] = np.array([H['EKB'] / 2, yc, ze])
    L['zo'] = np.array([(H['DKB'] + H['EKB']) / 4 + 3.0, fh, math.sqrt(H['ZOR'] ** 2 - fh ** 2)])      # zygoorbitale on the lower rim (3 mm lateral of the middle: PROVISIONAL)
    # frontomalare: on its radius, NAS behind nasion in the plane of the three points
    a, b = _circ2((0, 0), H['FMR'], n, H['NAS']); fm = a if a[1] < b[1] else b      # (the one behind nasion)
    L['fm'] = np.array([H['FMB'] / 2, fm[0], fm[1]])
    # subspinale: on its radius, at the foot of the nose's opening (NLH from nasion, plus 1.5 mm to the bone under the spine)
    a, b = _circ2((0, 0), H['SSR'], n, H['NLH'] + 1.5); ss = a if a[0] < b[0] else b; L['ss'] = np.array([0.0, ss[0], ss[1]])
    # zygomaxillare: on its radius, SSS behind subspinale
    a, b = _circ2((0, 0), H['ZMR'], ss, H['SSS']); zm = a if a[1] < b[1] else b; L['zm'] = np.array([H['ZMB'] / 2, zm[0], zm[1]])
    # the nasal bones: from nasion down and forward to rhinion
    e = (pr - n) / np.linalg.norm(pr - n); t = math.radians(O['nasal_slope']); c, s_ = math.cos(t), math.sin(t)
    dirn = np.array([e[0] * c - e[1] * s_, e[0] * s_ + e[1] * c])
    if dirn[1] < e[1]: dirn = np.array([e[0] * c + e[1] * s_, -e[0] * s_ + e[1] * c])
    rh = n + dirn * O['nasal_len']; L['rh'] = np.array([0.0, rh[0], rh[1]])
    L['na'] = np.array([0.0, n[0] + e[0] * H['NLH'], n[1] + e[1] * H['NLH']])      # the opening's lower edge on the nasion to prosthion line
    # the eye: Hertel's distance in front of the lateral rim, the globe 1.5 mm up and out from the opening's centre
    L['cornea'] = np.array([(H['DKB'] + H['EKB']) / 4 + O['globe_off'], yc + O['globe_off'], ze + O['hertel']])
    # breadths, each at its landmark's place (half breadth, y, z)
    L['ft'] = np.array([O['wfb'] / 2, 45.0, 62.0])      # frontotemporale (place PROVISIONAL)
    L['eu'] = np.array([H['XCB'] / 2, 55.0, -15.0])      # euryon: the widest point, on the parietal above and behind the ear (place PROVISIONAL)
    L['co'] = np.array([H['XFB'] / 2, br[0] * 0.55, br[1] + 5.0])      # the frontal's widest point, on the coronal suture (place PROVISIONAL)
    L['ast'] = np.array([H['ASB'] / 2, 10.0, la[1] + 20.0])      # asterion (place PROVISIONAL)
    L['au'] = np.array([H['AUB'] / 2, 3.0, 2.0])      # the root of the cheekbone's arch above the ear opening
    L['zy'] = np.array([H['ZYB'] / 2, -2.0, 28.0])      # zygion, the arch's widest point (place PROVISIONAL)
    L['ju'] = np.array([H['JUB'] / 2, 4.0, 52.0])      # jugale (height and depth PROVISIONAL: on the posterior border, behind the lateral rim)
    L['zt'] = np.array([56.0, -10.0, 36.0])      # the lower end of the zygotemporal suture: IML 33.1 from zygomaxillare and XML 49.6 from zygoorbitale (Howells); x and the height PROVISIONAL, the two lengths fix the rest
    return L, resid


def checks(L, H=HOWELLS):
    """measurements NOT used in the solve, read back off the landmarks"""
    S = {k: v[1:] for k, v in L.items() if isinstance(v, np.ndarray)}
    def ang(a, b, c):
        u = S[a] - S[b]; v = S[c] - S[b]; return math.degrees(math.acos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))
    pts = np.array([S[k] for k in ('n', 'g', 'frontal_arc', 'br', 'parietal_arc', 'la', 'occipital_arc', 'op')])
    d_ek = L['d'] - L['ek']
    return {
        'NBA (angle at nasion)': (round(ang('ba', 'n', 'br'), 1), H['NBA']), 'BBA (angle at basion)': (round(ang('n', 'ba', 'br'), 1), H['BBA']), 'BRA (angle at bregma)': (round(ang('n', 'br', 'ba'), 1), H['BRA']),
        'OBB (dacryon to ectoconchion)': (round(float(np.linalg.norm(d_ek)), 1), H['OBB']),
        'DKS (dacryon in front of ectoconchion)': (round(float(L['d'][2] - L['ek'][2]), 1), H['DKS']),
        'VRR (vertex above the ear axis)': (round(float(np.linalg.norm(pts, axis=1).max()), 1), H['VRR']),
        'GOL (length, landmark points only)': (round(float(L['g'][2] - pts[:, 1].min()), 1), H['GOL']),
        'nasion above Frankfurt': (round(float(L['n'][1] - L['fh_y']), 1), 'about 25 to 28'),
        'cornea behind nasion (bone)': (round(float(L['n'][2] - L['cornea'][2]), 1), None),
        'lower rim behind cornea': (round(float(L['cornea'][2] - L['zo'][2]), 1), None),
        'medial rim (dacryon) behind cornea': (round(float(L['cornea'][2] - L['d'][2]), 1), None),
        'frontomalare behind cornea': (round(float(L['cornea'][2] - L['fm'][2]), 1), None),
        'pupils apart': (round(float(2 * L['cornea'][0]), 1), '61.7 (women, Dodgson 2004)'),
    }


# ---------------------------------------------------------------------------------------------------------------
# surfaces over the landmarks (still no Blender): the vault, the orbit's rim and cavity, the face's bone plates


def _polar(pts, c, n=2000):
    """a closed outline through the points in the order given (a periodic cubic along the chord length), returned as
    radius by angle about c; the outline must be seen whole from c (checked)"""
    p = np.asarray(pts, float) - np.asarray(c, float); p = np.r_[p, p[:1]]; d = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(p, axis=0), axis=1)))]
    q = _cspline(d, p, np.linspace(0, d[-1], n, endpoint=False), periodic=True); a = np.unwrap(np.arctan2(q[:, 1], q[:, 0])); r = np.hypot(q[:, 0], q[:, 1])
    if a[-1] < a[0]: q = q[::-1]; a = np.unwrap(np.arctan2(q[:, 1], q[:, 0])); r = np.hypot(q[:, 0], q[:, 1])
    assert (np.diff(a) > 0).all(), 'outline folds back as seen from its centre'
    return lambda t: np.interp((np.asarray(t, float) - a[0]) % (2 * np.pi) + a[0], np.r_[a, a[0] + 2 * np.pi], np.r_[r, r[0]])


ORBIT_E = 2.3      # the opening's squareness (superellipse exponent; 2 is an ellipse). EXPERIMENTAL: women's orbits are rounder (Anatomy4Sculptors)
VAULT_C = (0.0, 45.0, -15.0)      # the centre the vault's three outlines are drawn about (inside the brain case)


def vault(L, nu=144, nv=96, sharp=2):
    """the brain case as one closed surface through three measured outlines: the side outline (nasion, glabella, the
    frontal, parietal and occipital arcs, opisthion, basion), the outline from above (the breadths at their landmarks)
    and the outline from the front. Between the outlines the surface is a mean of the three weighted by nearness to each one's plane: EXPERIMENTAL
    interpolation, the outlines themselves are the measurements. Returns (V, F, the three outline functions)."""
    C = np.array(VAULT_C); yz = lambda k: (L[k][2] - C[2], L[k][1] - C[1])      # side outline: angle from forward toward up
    base = [(43.0, -27.0), (77.0, -17.0)]      # under the sella and the orbits' roofs, between basion and nasion (hidden inside the face; PROVISIONAL)
    side = _polar([yz(k) for k in ('n', 'g', 'frontal_arc', 'br', 'parietal_arc', 'la', 'occipital_arc', 'op', 'ba')] + base, (0, 0))
    rf, rb, rt, rd = float(side(0.0)), float(side(np.pi)), float(side(np.pi / 2)), float(side(-np.pi / 2))
    xz = lambda k: (L[k][2] - C[2], L[k][0])      # outline from above: angle from forward toward +x
    pl = [(rf, 0.0), xz('ft'), xz('co'), xz('eu'), (L['ast'][2] - C[2], L['ast'][0] + 4.0), (-rb, 0.0)]      # (at this height the skull is about 4 mm wider than at asterion: PROVISIONAL)
    top = _polar(pl + [(z, -x) for z, x in pl[-2:0:-1]], (0, 0)); rs = float(top(np.pi / 2))
    e = 2.4; q = np.pi / 4; r45 = ((math.cos(q) / rs) ** e + (math.sin(q) / rt) ** e) ** (-1 / e)      # the parietal's roundness between the side and the top
    fr = [(0.0, -rd), (L['au'][0], L['au'][1] - C[1]), (rs, 0.0), (r45 * math.cos(q), r45 * math.sin(q)), (0.0, rt)]      # outline from the front: angle from +x toward up
    front = _polar(fr + [(-x, y) for x, y in fr[-2:0:-1]], (0, 0))
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False); v = np.linspace(0, np.pi, nv + 1)[1:-1]
    D = np.array([[math.sin(b) * math.cos(a), math.cos(b), math.sin(b) * math.sin(a)] for b in v for a in u] + [[0, 1, 0], [0, -1, 0]])      # (x, y, z) directions
    w = lambda c: 1.0 / (np.abs(c) ** sharp + 1e-6)      # (each outline rules on its own plane: there the surface IS the measured outline)
    rad = lambda D: (w(D[:, 0]) * side(np.arctan2(D[:, 1], D[:, 2])) + w(D[:, 1]) * top(np.arctan2(D[:, 0], D[:, 2])) + w(D[:, 2]) * front(np.arctan2(D[:, 1], D[:, 0]))) / (w(D[:, 0]) + w(D[:, 1]) + w(D[:, 2]))
    def onto(P, inset=0.0):
        """the vault's surface point on the line from its centre through each P, pulled in by `inset`"""
        d = np.asarray(P, float) - C; d = d / np.linalg.norm(d, axis=1)[:, None]; return C + d * (rad(d) - inset)[:, None]
    V = C + D * rad(D)[:, None]; F = []; m = nv - 1; N, Sp = m * nu, m * nu + 1
    for j in range(m - 1):
        for i in range(nu):
            a, b = j * nu + i, j * nu + (i + 1) % nu; F += [(a, b, b + nu), (a, b + nu, a + nu)]
    for i in range(nu):
        F += [(N, (i + 1) % nu, i), (Sp, (m - 1) * nu + i, (m - 1) * nu + (i + 1) % nu)]
    return V, np.array(F), dict(side=side, top=top, front=front, onto=onto, rad=rad)


def orbit(L, H=HOWELLS, O=OTHER, n=48, rim_r=3.0, sup_front=4.6):
    """the orbit's rim (the centre line of a round bar whose inner face is the measured opening) and the cavity to cut
    behind it. The opening is a rounded rectangle from dacryon to ectoconchion and OBH high; the rim's depth by angle
    runs through the landmarks: ectoconchion (lateral), frontomalare (up and out), dacryon (medial), zygoorbitale (down).
    sup_front: the upper rim's front against the cornea: the brow's skin 10 mm in front (Yaremchuk) less 5.4 mm tissue
    (De Greef 2006), PROVISIONAL until the frontal bone gives it. rim_r: the bar's roundness, EXPERIMENTAL."""
    cx = (L['d'][0] + L['ek'][0]) / 2; cy = L['orbit_centre_y']; a = (L['ek'][0] - L['d'][0]) / 2; b = H['OBH'] / 2; e = ORBIT_E
    th = np.linspace(0, 2 * np.pi, n, endpoint=False); c, s = np.cos(th), np.sin(th)
    ux = np.sign(c) * np.abs(c) ** (2 / e); uy = np.sign(s) * np.abs(s) ** (2 / e)
    fm_a = math.degrees(math.atan2(L['fm'][1] - cy, L['fm'][0] - cx))
    ks = [0.0, fm_a, 90.0, 180.0, 270.0, 360.0]; zs = [L['ek'][2] - rim_r, L['fm'][2] - rim_r, L['cornea'][2] + sup_front - rim_r, L['d'][2] - rim_r, L['zo'][2] - rim_r, L['ek'][2] - rim_r]      # (the landmarks lie on the rim's front edge)
    z = _cspline(np.radians(ks), zs, th, periodic=True)
    inner = np.c_[cx + a * ux, cy + b * uy, z]; rim = np.c_[cx + (a + rim_r) * ux, cy + (b + rim_r) * uy, z]
    # the cavity: the opening carried 14 mm forward (to clear whatever stands in front), widest 10 mm behind the rim, to the apex
    t = math.radians(O['orbit_axis']); apex = np.array([cx - O['orbit_depth'] * math.sin(t), cy, z.mean() - O['orbit_depth'] * math.cos(t)])
    r0 = inner + [0, 0, 14.0]; r1 = inner + [0, 0, 0.0]; r2 = np.c_[cx + 1.1 * a * ux - 10 * math.sin(t), cy + 1.1 * b * uy, z - 10.0]
    V = np.r_[r0, r1, r2, [apex], [[cx, cy, z.mean() + 14.0]]]; F = []
    for k in range(2):
        for i in range(n):
            p, q_ = k * n + i, k * n + (i + 1) % n; F += [(p, q_, q_ + n), (p, q_ + n, p + n)]
    for i in range(n):
        F += [(2 * n + i, 2 * n + (i + 1) % n, 3 * n), (3 * n + 1, (i + 1) % n, i)]
    return dict(rim=rim, rim_r=rim_r, inner=inner, cut=(V, np.array(F)), centre=(cx, cy), half=(a, b), apex=apex)


def _loft(A, B, nv, r0, r1, skip=None, step=1.6):
    """a plate of bone between two curves, as overlapping balls (centres, radii)"""
    P = []; R = []
    for j in range(nv + 1):
        t = j / nv
        for a, b in zip(A, B):
            p = a * (1 - t) + b * t
            if skip is not None and skip(p): continue
            P.append(p); R.append(r0 * (1 - t) + r1 * t)
    return np.array(P), np.array(R)


def _curve(pts, n):
    p = np.asarray(pts, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return _cspline(d, p, np.linspace(0, d[-1], n))


def face_plates(L, Ob, onto=None, H=HOWELLS):
    """the face's bone as plates and bars over the landmarks, each a list of (centres, radii): the nasal bones, the
    upper jaw from the orbit's lower rim to the tooth row with the nose's opening left open, the cheekbone and its arch"""
    out = {}; n, rh, na, ss, pr, d, zo, zm, ek, fm = (L[k] for k in ('n', 'rh', 'na', 'ss', 'pr', 'd', 'zo', 'zm', 'ek', 'fm'))
    # nasal bones: a ridge from nasion to rhinion, as wide as the simotic chord at the top (WNB), widening below
    c = _curve([n, (n + rh) / 2 + [0, 0, -1.0], rh], 14); out['nasal bones'] = (np.r_[c + [1.5, 0, -1.5], c * [1, 1, 1] + [-1.5, 0, -1.5]], np.tile(np.linspace(H['WNB'] / 2 - 1.0, 4.5, 14), 2))
    out['nose side'] = _loft(c + [2.0, 0, -2.0], _curve([d + [-2.0, -3.0, -3.0], [H['NLB'] / 2 * 0.55 + 3.0, rh[1], zo[2] - 2.0]], 14), 8, 2.5, 3.0)      # the upper jaw's frontal process, from the nasal bones out to the orbit's inner rim
    # the nose's opening: pear shaped, NLB wide low down, closing to the nasal bones at rhinion
    def half_w(y):
        t = np.clip((y - na[1]) / (rh[1] - na[1]), 0, 1); return H['NLB'] / 2 * np.where(t < 0.3, np.sqrt(np.clip(1 - ((0.3 - t) / 0.3) ** 2 * 0.35, 0, 1)), 1 - 0.72 * (np.clip(t - 0.3, 0, 1) / 0.7) ** 1.6)
    hole = lambda p: (na[1] < p[1] < rh[1] + 1) and abs(p[0]) < half_w(p[1])
    # the upper jaw's front: from the orbit's medial and lower rim down to the tooth row
    m1 = np.array([26.0, pr[1] + 3.0, math.sqrt(H['AVR'] ** 2 - (pr[1] + 3.0) ** 2)])      # the first molar's socket, on its radius (AVR); x PROVISIONAL
    m2 = np.array([H['MAB'] / 2, pr[1] + 4.0, m1[2] - 11.0])      # the second molar: the palate's outer breadth (MAB)
    topc = _curve([n * [0, 1, 1] + [0, -4, -3.0], d + [-2.0, -6.0, -3.0], (d + zo) / 2 + [0, -14.0, -3.0], zo + [0, -3.0, -3.0], zm + [-3.0, 14.0, -2.0]], 36)
    botc = _curve([pr + [0, 2.0, -3.0], [9.0, pr[1] + 2.0, pr[2] - 4.5], [17.0, pr[1] + 2.5, pr[2] - 9.5], m1 + [0, 0, -3.0], m2 + [0, 0, -3.0]], 36)
    out['upper jaw'] = _loft(topc, botc, 30, 3.0, 4.0, skip=hole)
    out['tooth row'] = (_curve([pr + [0, 3.5, -3.5], [9.0, pr[1] + 3.5, pr[2] - 5.0], [17.0, pr[1] + 3.5, pr[2] - 10.0], m1 + [0, 0.5, -3.5], m2 + [0, 0.5, -3.5]], 30), np.full(30, 4.5))      # (the alveolar ridge ends at prosthion: the crowns hang below it)
    out['nose sill'] = (_curve([ss + [0, 1.0, -3.5], na + [H['NLB'] / 2 - 2, 1.0, -7.5]], 8), np.full(8, 2.5))
    zg = zygoma(L, Ob, H); out['cheekbone'] = zg['cheekbone']; out['cheek arch'] = zg['cheek arch']
    if onto is not None:
        # the frontal bone's lower edge: from the upper rim up onto the vault (the brow), and the orbit's outer wall
        # EXPERIMENTAL joins: flat plates, no brow ridge of their own yet.
        m = len(Ob['rim']); up = Ob['rim'][[i for i in range(m) if Ob['rim'][i, 1] >= Ob['centre'][1] + Ob['half'][1] * 0.55]]
        up = up[np.argsort(up[:, 0])]; up = up[up[:, 0] <= L['fm'][0] + 0.5]      # (above frontomalare the bone narrows to the temple, it does not rise straight)
        up = _curve(up, 70)      # (dense, so the balls leave no ridges)
        out['brow'] = _loft(up, onto(up + [0, 16.0, 0.0], 3.0), 24, 3.0, 3.0)
        mid = _curve([n + [0, -1.0, -3.0], up[0]], 20); out['root of the nose'] = _loft(mid, onto(mid + [0, 14.0, 0.0], 3.0), 20, 3.0, 3.0)
    return out



ZYG = dict(
    r_plate=2.4,      # the malar plate's half thickness, mm (EXPERIMENTAL: the body is a 4 to 8 mm plate, thick at the eminence)
    r_frontal=3.2,    # the frontal process (the lateral orbital pillar)
    arch_r=1.8,       # the arch: a flat bar 3.6 mm thick ...
    arch_h=(8.0, 6.0),   # ... 8 mm tall where it leaves the cheekbone, 6 at its root over the ear (EXPERIMENTAL)
    out=(1.0, 0.0, 0.55),  # the malar surface faces outward and forward (Gray's Anatomy, via theodora.com)
)


def zygoma(L, Ob, H=HOWELLS, Z=ZYG):
    """the cheekbone from its measured corners, as a convex quadrangular plate (Gray's Anatomy: "small and
    quadrangular", the malar surface "convex", facing outward and forward): its orbital border is the rim from
    zygoorbitale round to frontomalare; its outer border runs zygomaxillare, the zygotemporal suture's lower end,
    jugale and back up to frontomalare. The plate bulges out of the flat loft until its farthest point stands MLS
    (10.0 mm) off the zygoorbitale to zygotemporal chord (Howells' malar subtense). Then the temporal process continues
    as the arch, a flat bar, to its root over the ear; its outer face at zygion makes ZYB."""
    zo, zm, zt, ju, fm, zy, au = (L[k] for k in ('zo', 'zm', 'zt', 'ju', 'fm', 'zy', 'au'))
    cx, cy = Ob['centre']; rim = Ob['rim']; th = np.arctan2(rim[:, 1] - cy, rim[:, 0] - cx)
    a0 = math.atan2(zo[1] - cy, zo[0] - cx); a1 = math.atan2(fm[1] - cy, fm[0] - cx)
    sel = (th >= a0 - 1e-6) & (th <= a1 + 1e-6); I = rim[sel][np.argsort(th[sel])]
    I = _curve(np.r_[[zo + [0, 0, -2.0]], I, [fm + [-1.0, 0, -2.0]]], 60)
    n = np.array(Z['out'], float); n /= np.linalg.norm(n); rp = Z['r_plate']
    O = _curve([zm + [-1.0, 1.5, -rp], zt + [-rp, 1.5, 0.0], ju + [-rp, 0, 0], fm + [-1.0, 0, -3.0]], 60)
    def loft(b):
        P = []; R = []
        for j in range(21):
            t = j / 20
            for i, (p, q) in enumerate(zip(I, O)):
                s = i / (len(I) - 1); w = math.sin(math.pi * min(1.0, s / 0.75)) if s < 0.75 else 0.0      # (the bulge is the body's, not the frontal process's)
                P.append(p * (1 - t) + q * t + n * b * 4 * t * (1 - t) * w); R.append(rp + (Z['r_frontal'] - rp) * (s > 0.7) * min(1.0, (s - 0.7) / 0.2) if s > 0.7 else rp)
        return np.array(P), np.array(R)
    e = (zt - zo) / np.linalg.norm(zt - zo)
    def subtense(P, R):
        q = P - zo; t = q @ e; perp = q - np.outer(t, e); d = (perp @ n) + R      # (the outer face, measured along the facing direction)
        ok = (t > 0) & (t < np.linalg.norm(zt - zo)) & (P[:, 1] < zo[1] + 6.0); return float(d[ok].max())      # (the body's convexity, not the frontal process above it)
    lo, hi = 0.0, 20.0
    for _ in range(30):      # the bulge that gives the measured subtense
        b = 0.5 * (lo + hi); P, R = loft(b)
        if subtense(P, R) < H['MLS']: lo = b
        else: hi = b
    P, R = loft(b)
    # the body's back: in front of the temporal fossa the cheekbone is not a free flange, it sits on the maxilla's
    # zygomatic process (Gray's: the maxillary process and the rough triangular area of the temporal surface join
    # the maxilla). Fill straight inward from the plate to the face's core; behind z = 50 leave the fossa open for the
    # temporalis (the guides: a gap under the arch). EXPERIMENTAL: the 50 mm cut-off and the straight inward fill.
    S_ = np.tile(np.linspace(0, 1, len(I)), 21); keep = (S_ < 0.6) & (P[:, 2] > 50.0) & (P[:, 1] < zo[1] + 4.0)
    F_ = []
    for p in P[keep][::2]:
        for x in np.arange(p[0] - 1.5, 30.0, -1.6): F_.append([x, p[1], p[2] - 0.15 * (p[0] - x)])
    F_ = np.array(F_); P = np.r_[P, F_]; R = np.r_[R, np.full(len(F_), rp)]
    ar = Z['arch_r']; h0, h1 = Z['arch_h']; zyc = zy - [ar, 0, 0]
    up = _curve([ju + [-ar, 0.0, 0.0], zyc + [0, h0 / 2 - 0.5, 0], au + [-ar, h1 / 2, 6.0], au + [-ar - 2.0, h1 / 2, 0.0]], 40)
    dn = _curve([zt + [-ar + 0.5, 0.0, 0.0], zyc + [0, -h0 / 2 + 0.5, 0], au + [-ar, -h1 / 2, 6.0], au + [-ar - 2.0, -h1 / 2, 0.0]], 40)
    A, Ra = _loft(up, dn, 8, ar, ar)
    return {'cheekbone': (P, R), 'cheek arch': (A, Ra), '_bulge': b}


if __name__ == '__main__':
    L, resid = landmarks()
    print('solve residuals, mm:', json.dumps({k: float(v) for k, v in resid.items()}))
    for k, v in L.items(): print('%-14s' % k, np.round(v, 1))
    for k, v in checks(L).items(): print('%-42s built %s   measured %s' % (k, v[0], v[1]))
    if '--plot' in sys.argv:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(14, 7))
        for k, v in L.items():
            if not isinstance(v, np.ndarray): continue
            ax[0].plot(v[2], v[1], 'ko', ms=3); ax[0].annotate(k, (v[2], v[1]), fontsize=7)
            ax[1].plot(v[0], v[1], 'ko', ms=3); ax[1].annotate(k, (v[0], v[1]), fontsize=7)
        ax[0].set_title('side (z forward, y up), mm, Frankfurt level, origin the ear axis'); ax[1].set_title('front (x across)')
        V, F, out = vault(L); Ob = orbit(L); t = np.linspace(0, 2 * np.pi, 400); C = VAULT_C
        ax[0].plot(C[2] + out['side'](t) * np.cos(t), C[1] + out['side'](t) * np.sin(t), 'b-', lw=0.8); ax[1].plot(out['front'](t) * np.cos(t), C[1] + out['front'](t) * np.sin(t), 'b-', lw=0.8)
        ax[1].plot(np.r_[Ob['inner'][:, 0], Ob['inner'][0, 0]], np.r_[Ob['inner'][:, 1], Ob['inner'][0, 1]], 'r-'); ax[0].plot(Ob['inner'][:, 2], Ob['inner'][:, 1], 'r-')
        for nm, (P, R) in face_plates(L, Ob, out['onto']).items(): ax[0].plot(P[:, 2], P[:, 1], '.', ms=1.5); ax[1].plot(P[:, 0], P[:, 1], '.', ms=1.5)
        zz = C[2] + out['side'](t) * np.cos(t); yy = C[1] + out['side'](t) * np.sin(t)
        print('vault outline: length', round(float(zz.max() - zz.min()), 1), '(GOL %.1f)' % HOWELLS['GOL'], ' vertex radius', round(float(np.hypot(zz, yy).max()), 1), '(VRR %.1f)' % HOWELLS['VRR'], ' breadth', round(float(2 * V[:, 0].max()), 1), '(XCB %.1f)' % HOWELLS['XCB'])
        for a in ax: a.set_aspect('equal'); a.grid(alpha=0.3)
        fig.savefig(sys.argv[sys.argv.index('--plot') + 1], dpi=90)
