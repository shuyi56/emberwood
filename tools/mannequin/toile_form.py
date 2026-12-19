"""An idealized dress form for toiles, built from the few numbers that matter (EXPERIMENTAL).

Which numbers: ANSUR II (US Army anthropometric survey 2012, Gordon et al. 2014; the public table as calmcode's
ergonomics.csv), 1,986 women, 26 torso dimensions. A PCA of their logs needs 2 components for 76% of the variance and
4 for 85% (median error 11.5 mm). The tailor's five, stature, bust, waist, hip and shoulder width (biacromial), predict
the other 21 by a log-linear fit to a median 12.3 mm (worst: trochanterion height 22.8 mm), as well as 4-5 PCA scores,
and are themselves exact and measurable with a tape. More measurements buy almost nothing (6: 11.7 mm, 7: 12.2 mm).
So the form takes those five; every other dimension comes from the fit, stored in ansur_female_fit.json.

The form, all from those dimensions:
  - horizontal sections, each a superellipse |x/a|^n + |y/b|^n = 1 with its breadth 2a and depth 2b, the exponent n
    solved so its perimeter is the measured girth: hip (hip breadth, buttock depth, buttock girth) at the buttock
    height, waist (omphalion: waist breadth, depth, girth), chest (chest breadth, depth, girth) at the chest height and
    again at the axilla (INFERRED: the same section); lofted between by monotone cubics;
  - above the axilla the breadth grows to the biacromial at the acromial height (INFERRED: linearly), capped by the
    shoulder's slope from the neck to the acromion: the slope is measured, (cervicale height - acromial height) over
    (half biacromial - neck radius);
  - the neck, a cylinder of the neck-base girth, from the suprasternale up 8 cm;
  - each shoulder's deltoid cap (as ideal_shoulder.py: a ball of the flexed biceps girth whose outer side is at half
    the bideltoid breadth, top at the acromion) cut flat at the axilla, as a dress form's arm plate;
  - joined by a smooth union of radius FOLD_K (INFERRED, 2 cm), meshed by marching cubes and Taubin-smoothed.
Sections are centred on one axis (INFERRED: ANSUR gives no front-back offsets, so the bust and seat do not lean).

After the build the form is measured like a body (girths of horizontal slices, breadths, heights) and compared with
its targets; the table is in form.json.

python3 tools/mannequin/toile_form.py OUT [--fit ANSUR_CSV] [--body]     (--body: her five, measured on the Blender body)

STATUS (2026-12-19, v2): the breasts come from SizeUSA scan numbers (not solved), the ribcage's depth and squareness
are solved to ANSUR's chest girth and depth exactly, the high bust sets the armpit's breadth. ANSUR's chest girth is
0.92 of its breadth-and-depth box, so the bust-level section comes out a rounded rectangle (exponent 5-6): forms are
boxy there because the measurements are. Left: faint terraces from the 4 mm grid, the bust girth on the built form
3.8% over (the fill-in), the deltoid caps joined bluntly.
"""
import hashlib, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIT_JSON = os.path.join(HERE, 'ansur_female_fit.json')
FIVE = ['stature', 'chestcircumference', 'waistcircumference', 'buttockcircumference', 'biacromialbreadth']
DERIVED = ['cervicaleheight', 'suprasternaleheight', 'acromialheight', 'axillaheight', 'chestheight',
           'waistheightomphalion', 'buttockheight', 'neckcircumferencebase', 'bideltoidbreadth', 'chestbreadth',
           'chestdepth', 'waistbreadth', 'waistdepth', 'hipbreadth', 'buttockdepth', 'bicepscircumferenceflexed',
           'shoulderlength', 'interscyeii', 'waistbacklength', 'trochanterionheight', 'iliocristaleheight']
GRID = 0.004
FOLD_K = 0.02
NECK_UP = 0.07          # INFERRED: a dress form's neck stands 7 cm over the cervicale
SKIRT = 0.10          # the form runs this far below the buttock height


# ---------- the fit ----------

def build_fit(csv):
    import pandas as pd
    d = pd.read_csv(csv)
    f = d[d.gender == 'Female']
    X = np.log(f[FIVE].values.astype(float))
    Y = np.log(f[DERIVED].values.astype(float))
    A = np.c_[np.ones(len(X)), X]
    C = np.linalg.lstsq(A, Y, rcond=None)[0]
    rms = np.sqrt(((np.exp(A @ C) - np.exp(Y)) ** 2).mean(0))
    fit = dict(source='ANSUR II women (n=%d), calmcode ergonomics.csv' % len(f), units='mm', inputs=FIVE, outputs=DERIVED,
               coef=C.tolist(), rms_mm=dict(zip(DERIVED, rms.round(1).tolist())),
               mean=dict(zip(FIVE + DERIVED, np.r_[np.exp(X).mean(0), np.exp(Y).mean(0)].round(1).tolist())),
               sd=dict(zip(FIVE, np.exp(X).std(0).round(1).tolist())))
    json.dump(fit, open(FIT_JSON, 'w'), indent=1)
    return fit


def dims(five_mm):
    fit = json.load(open(FIT_JSON))
    x = np.log([five_mm[k] for k in FIVE])
    y = np.exp(np.r_[1.0, x] @ np.array(fit['coef']))
    D = dict(zip(DERIVED, y)); D.update(five_mm)
    return {k: v / 1000.0 for k, v in D.items()}          # metres


# ---------- sections ----------

def se_perimeter(a, b, n, m=720):
    t = np.linspace(0, 2 * math.pi, m, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    x = a * np.sign(c) * np.abs(c) ** (2 / n); y = b * np.sign(s) * np.abs(s) ** (2 / n)
    return float(np.hypot(np.diff(np.r_[x, x[:1]]), np.diff(np.r_[y, y[:1]])).sum())


def se_exponent(a, b, girth):
    lo, hi = 1.2, 12.0
    if girth <= se_perimeter(a, b, lo):
        return lo
    if girth >= se_perimeter(a, b, hi):
        return hi
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if se_perimeter(a, b, mid) < girth:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


BUST_SPACING = (8.0 / 36.0 + 8.25 / 37.5) / 2    # MEASURED: ASTM D5585, misses 10 and 12, bust point spacing / bust
NECK_TO_BP = (10.25 / 36.0 + 10.625 / 37.5) / 2  # MEASURED: ASTM D5585, neck to bust point / bust (a check only)
SIGMA_BP = 0.33                # the bump's Gaussian width: a start only, solved so the bust points land at the spacing
# The breast's shape, MEASURED: SizeUSA scans of 156 women (bust girth 99.2 cm), cluster means weighted by cluster size
# (Applied Sciences 12(17):8578, 2022, Table 6): depth (projection) 61.9 mm, upper height 90.4, lower height 59.7, inner
# width 64.7, outer width 78.4 mm; scaled to the form's bust girth.
BREAST = dict(girth=992.3, depth=61.9, up=90.4, low=59.7, inner=64.7, outer=78.4)
CUP_IN = 2.0                   # MEASURED: misses patterns are drafted for a B cup, bust - high bust = 2 in (Simplicity)
SIGMA_Z = 0.6                  # INFERRED: its height, 0.6 of its width (the fold under the breast is close below the point)


def se_front(a, b, n, x):
    return b * (1 - np.clip(np.abs(x / a), 0, 1) ** n) ** (1 / n)


def breast(x, z, x_bp, z_bp, k):
    """The two breasts' projection field (fraction of the depth): a raised cosine reaching zero at each measured edge,
    upper and lower, inner and outer (k scales the SizeUSA lengths to the form's bust)."""
    out = 0.0
    for sg in (-1, 1):
        dx = sg * x - x_bp                              # + outward
        w = np.where(dx >= 0, BREAST['outer'], BREAST['inner']) * k / 1000
        dz = z - z_bp
        h = np.where(dz >= 0, BREAST['up'], BREAST['low']) * k / 1000
        t = np.sqrt((dx / w) ** 2 + (dz / h) ** 2)
        out = out + np.where(t < 1, np.cos(0.5 * math.pi * np.clip(t, 0, 1)) ** 2, 0.0)
    return out


def half_se(a, b, n, t):
    return a * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / n), b * np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / n)


def bust_solve(D):
    """The chest at the bust: a ribcage superellipse, half-depth b_r and exponent n (one for front and back: an ellipse
    front, FRONT_N, threw the girth onto the back and asked for a square back, exponent 8-12), with the breasts laid on its front from the SizeUSA scan numbers
    (nothing about the breast is solved). b_r and the back's exponent are solved to two conditions at the bust:
      - with the breasts, the tape's girth (the convex hull) is ANSUR's chest girth;
      - back to bust point is ANSUR's chest depth.
    The high bust (the bust less 2 in: B cup, Simplicity) is a tape round the trunk at the armpit, over the shoulder
    blades and the folds of the armpit, so it sets the armpit's section, not the bust's: its breadth is solved so the
    ribcage's shape there has that girth. (Setting the high bust at the bust's breadth asked for a 6 cm deep, square
    back: residuals of 9-13 mm and an exponent at its bound.)"""
    from scipy.spatial import ConvexHull
    from scipy.optimize import least_squares
    a, b, G = D['chestbreadth'] / 2, D['chestdepth'] / 2, D['chestcircumference']
    G_hb = G - CUP_IN * 0.0254
    k = G / (BREAST['girth'] / 1000)
    Pd = BREAST['depth'] * k / 1000
    s_bp = BUST_SPACING * G; x_bp = s_bp / 2
    tf = np.linspace(math.pi, 2 * math.pi, 721); tb = np.linspace(0, math.pi, 721)

    def section(aa, br, nb, with_breast):
        xf, yf = half_se(aa, br, nb, tf)
        if with_breast:
            yf = yf - Pd * breast(xf, 0.0, x_bp, 0.0, k)
        xb, yb = half_se(aa, br, nb, tb)
        return np.r_[xf, xb], np.r_[yf, yb]

    def res(q):
        br, nb = q
        x, y = section(a, br, nb, True)
        return [(ConvexHull(np.c_[x, y]).area - G) / G, (float(np.ptp(y)) - 2 * b) / G]

    r = least_squares(res, [0.8 * b, 2.5], bounds=([0.3 * b, 1.5], [1.5 * b, 12.0]))
    b_r, nb = r.x
    rr = np.array(res(r.x)) * G
    x, y = section(a, b_r, nb, True)
    c = float(-b - y.min())                              # centre the depth: the bust point at -b, the back at +b

    def hb(aa):
        x, y = section(aa, b_r, nb, False)
        return float(np.hypot(np.diff(np.r_[x, x[:1]]), np.diff(np.r_[y, y[:1]])).sum())
    lo, hi = 0.6 * a, 1.6 * a
    for _ in range(50):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if hb(m) < G_hb else (lo, m)
    a_ax = 0.5 * (lo + hi)
    return dict(a=a, b_front=b_r, b_back=b_r, n_back=nb, n_front=nb, c=c, P=Pd, k=k, spacing=s_bp,
                high_bust=G_hb, a_axilla=a_ax, resid_girth_mm=rr[0] * 1000, resid_depth_mm=rr[1] * 1000)


def sections(D, bust):
    """(z, a, b_front, b_back, n_front, n_back, c): hip and waist symmetric front to back, the ribcage at the bust and
    again at the armpit (the breasts are laid on separately); c is the section's centre, front-back."""
    S = []
    for z, br, dp, g in [(D['buttockheight'], D['hipbreadth'], D['buttockdepth'], D['buttockcircumference']),
                         (D['waistheightomphalion'], D['waistbreadth'], D['waistdepth'], D['waistcircumference'])]:
        a, b = br / 2, dp / 2
        n = se_exponent(a, b, g)
        S.append((z, a, b, b, n, n, 0.0))
    S.append((D['chestheight'], bust['a'], bust['b_front'], bust['b_back'], bust['n_front'], bust['n_back'], bust['c']))
    S.append((D['axillaheight'], bust['a_axilla'], bust['b_front'], bust['b_back'], bust['n_front'], bust['n_back'], bust['c']))
    S.sort()
    return np.array(S)


def field(D):
    from scipy.interpolate import PchipInterpolator
    bust = bust_solve(D)
    S = sections(D, bust)
    zb = D['buttockheight'] - SKIRT
    zt = D['cervicaleheight'] + NECK_UP                   # the neck's top, NECK_UP over the cervicale
    B = D['biacromialbreadth']
    r_neck = D['neckcircumferencebase'] / (2 * math.pi)
    R_d = D['bicepscircumferenceflexed'] / (2 * math.pi)
    xs = np.arange(-0.30, 0.30 + 1e-9, GRID); ys = np.arange(-0.22, 0.22 + 1e-9, GRID)
    zs = np.arange(zb - 0.02, zt + 0.02, GRID)
    Xg, Yg, Zg = np.meshgrid(xs, ys, zs, indexing='ij')
    zc = np.clip(Zg, S[0, 0], S[-1, 0])
    a, bf, bb, nf, nb, c = [PchipInterpolator(S[:, 0], S[:, k])(zc) for k in (1, 2, 3, 4, 5, 6)]
    zA, zS = D['axillaheight'], D['acromialheight']
    up = np.clip((Zg - zA) / (zS - zA), 0, 1)
    # the girdle: wider to the acromion, and thinner front to back, from the ribcage's depth at the armpit to the
    # deltoid's (INFERRED: the shoulder is as deep as the arm's ball under it); centred as the neck is
    a = np.where(Zg > zA, a + (B / 2 - a) * up, a)
    bf = np.where(Zg > zA, bf + (R_d - bf) * up, bf); bb = np.where(Zg > zA, bb + (R_d - bb) * up, bb)
    nf = np.where(Zg > zA, nf + (2.0 - nf) * up, nf); nb = np.where(Zg > zA, nb + (2.0 - nb) * up, nb)
    c = np.where(Zg > zA, c * (1 - up), c)
    # the breasts carry the front forward (along -y only)
    Yb = Yg - c
    lift = bust['P'] * breast(Xg, Zg, bust['spacing'] / 2, D['chestheight'], bust['k'])
    Yb = np.where(Yb < 0, np.minimum(Yb + lift, 0.0), Yb)
    front = Yb < 0
    b_ = np.where(front, bf, bb); n_ = np.where(front, nf, nb)
    r = (np.abs(Xg / a) ** n_ + np.abs(Yb / b_) ** n_) ** (1 / n_)
    f_t = (r - 1) * np.minimum(a, b_)
    slope = (D['cervicaleheight'] - zS) / max(B / 2 - r_neck, 1e-3)
    ztop = zS + slope * (B / 2 - np.abs(Xg))
    f_t = np.maximum.reduce([f_t, Zg - ztop, zb - Zg])
    # neck
    f_n = np.maximum.reduce([np.hypot(Xg, Yg) - r_neck, Zg - zt, (zS - 0.02) - Zg])
    # deltoid caps, cut at the axilla
    xc = D['bideltoidbreadth'] / 2 - R_d
    fs = []
    for s in (-1, 1):
        ball = np.sqrt((Xg - s * xc) ** 2 + Yg ** 2 + (Zg - (zS - R_d)) ** 2) - R_d
        fs.append(np.maximum(ball, zA - Zg))
    f = f_t
    for g in [f_n] + fs:
        h = np.clip(FOLD_K - np.abs(f - g), 0, None) / FOLD_K
        f = np.minimum(f, g) - h * h * FOLD_K / 4
    return f, (xs, ys, zs), dict(bust={k: float(v) for k, v in bust.items()}, sections=S.tolist(), shoulder_slope_deg=math.degrees(math.atan(slope)), neck_r=r_neck,
                                 deltoid_R=R_d, deltoid_x=xc)


def mesh(D):
    from skimage.measure import marching_cubes
    sys.path.insert(0, os.path.join(HERE, '..', 'solvers', 'cloth'))
    import ideal_shoulder as IS
    f, (xs, ys, zs), info = field(D)
    f = closed_field(f, BRIDGE_R)                              # filled where a toile bridges
    info['bridge_r_mm'] = BRIDGE_R * 1000
    v, F, _, _ = marching_cubes(f, 0.0, spacing=(GRID,) * 3)
    v += np.array([xs[0], ys[0], zs[0]]); F = F.astype(np.int64)
    v = IS.taubin(v, F, iters=10)
    return v, F, info


# ---------- measuring the form ----------

def slice_girth(v, F, z):
    """The girth of the horizontal slice at z: the longest closed loop's length (the torso's, not a cap's)."""
    g = v[:, 2] - z
    segs = []
    for tri in F[((g[F] > 0).any(1)) & ((g[F] < 0).any(1))]:
        p = []
        for k in range(3):
            i, j = tri[k], tri[(k + 1) % 3]
            if (g[i] > 0) != (g[j] > 0):
                w = g[i] / (g[i] - g[j]); p.append(v[i] + w * (v[j] - v[i]))
        if len(p) == 2:
            segs.append(p)
    if not segs:
        return 0.0, 0.0
    P = np.array(segs)
    # the torso's loop: segments whose midpoint is within the central body (|x| < the inner edge of a cap)
    mid = P.mean(1)
    keep = np.abs(mid[:, 0]) < 0.6 * np.abs(mid[:, 0]).max() + 1e-9 if z > 0 else np.ones(len(P), bool)
    L = float(np.linalg.norm(P[:, 1] - P[:, 0], axis=1).sum())
    br = float(P[:, :, 0].max() - P[:, :, 0].min())
    return L, br


def measure(v, F, D):
    rows = []
    for name, z, g_key, b_key in [('hip', D['buttockheight'], 'buttockcircumference', 'hipbreadth'),
                                  ('waist', D['waistheightomphalion'], 'waistcircumference', 'waistbreadth'),
                                  ('bust', D['chestheight'], 'chestcircumference', 'chestbreadth')]:
        L, br = slice_girth(v, F, z)
        rows.append(dict(what=name, girth_target_mm=D[g_key] * 1000, girth_form_mm=L * 1000,
                         breadth_target_mm=D[b_key] * 1000, breadth_form_mm=br * 1000))
    zn = D['cervicaleheight'] + 0.03                      # above the shoulders' slope at the back of the neck
    sel = (np.abs(v[:, 2] - zn) < GRID)
    rows.append(dict(what='neck (3 cm over cervicale)', girth_target_mm=D['neckcircumferencebase'] * 1000,
                     girth_form_mm=slice_girth(v, F, zn)[0] * 1000))
    zd = D['acromialheight'] - D['bicepscircumferenceflexed'] / (2 * math.pi)
    band = v[np.abs(v[:, 2] - zd) < 0.01]
    rows.append(dict(what='bideltoid', breadth_target_mm=D['bideltoidbreadth'] * 1000,
                     breadth_form_mm=float(band[:, 0].max() - band[:, 0].min()) * 1000))
    band = v[(np.abs(v[:, 2] - D['chestheight']) < 0.004) & (v[:, 1] < 0)]
    rows.append(dict(what='chest depth', depth_target_mm=D['chestdepth'] * 1000,
                     depth_form_mm=float(np.ptp(v[np.abs(v[:, 2] - D['chestheight']) < 0.004][:, 1])) * 1000))
    # the bust points: the most forward point on each side at the bust height
    l = band[band[:, 0] < 0]; r = band[band[:, 0] > 0]
    bp = [l[np.argmin(l[:, 1])], r[np.argmin(r[:, 1])]]
    rows.append(dict(what='bust point spacing', target_mm=BUST_SPACING * D['chestcircumference'] * 1000,
                     form_mm=float(abs(bp[1][0] - bp[0][0])) * 1000))
    rows.append(dict(what='acromial height', height_target_mm=D['acromialheight'] * 1000))
    return rows


# ---------- her five, from the Blender body ----------

def body_five():
    sys.path.insert(0, os.path.join(HERE, '..', 'solvers', 'cloth'))
    import repattern as RP
    d = np.load(RP.MESH)
    V, F = d['body_v'].astype(float), d['body_f'].astype(int)
    floor = V[:, 2].min()
    m = RP.measure_trunk(V, F)
    zs, g = np.asarray(m['zs']), np.asarray(m['girth'])
    zw = float(m['z_waist'])
    above, below = zs > zw, zs < zw
    bust = float(g[above].max()); hip = float(g[below].max())
    waist = float(np.interp(zw, zs, g))
    half_sh = 0.187                                        # MEASURED earlier: the shoulder point at x = 18.7 cm
    return dict(stature=(V[:, 2].max() - floor) * 1000, chestcircumference=bust * 1000, waistcircumference=waist * 1000,
                buttockcircumference=hip * 1000, biacromialbreadth=2 * half_sh * 1000)


# ---------- what cloth bridges, and the strain map that sets the detail ----------
# Peirce's bending length c = (B / w)^(1/3) (Peirce 1930, the cantilever test): the habit's wool, B 6.15 uN m (warp,
# Kocic 2008 FAST) and 138 g/m2, gives c = 1.66 cm. A toile pulled over the form spans a hollow narrower than its
# bridging radius instead of following it down; the form is closed (rolling-ball closing) with BRIDGE_R = 2 c
# (INFERRED: the factor 2 for the pull of the fitted toile). This is what dress forms do by hand: cleavage, the small
# of the back and the armpit are filled.
WOOL_B, WOOL_W = 6.15e-6, 0.138 * 9.81
BRIDGE_R = 2 * (WOOL_B / WOOL_W) ** (1 / 3)
# The detail a region needs: a patch of size h on a surface of Gaussian curvature K forces K h^2 / 2 of strain into flat
# cloth (Gauss-Bonnet, as in ideal_shoulder.py). The mesh may hide strain up to EPS (INFERRED: a quarter of the wool's
# smallest set, 2%), so h = sqrt(2 EPS / |K|), kept between H_MIN and H_MAX.
EPS, H_MIN, H_MAX = 0.005, 0.004, 0.064


def closed_field(f, r):
    """Rolling-ball closing of the solid f < 0 by radius r, used only where it adds material.

    A binary closing blurred over 1.5 voxels was used everywhere before (v2), and it left the waist and hip rippled in
    4 mm terraces: the binary step throws away the field's sub-voxel position. The closing only changes the surface where
    it fills a hollow (cleavage, the small of the back, the armpit), so the smooth field is kept everywhere else, as an
    approximate distance f / |grad f|, and the blurred closing is blended in only within BLEND voxels of filled
    material. The blurred step reads as a distance through its slope at the half level: a Gaussian of sigma s voxels
    has slope 1 / (s sqrt(2 pi)) per voxel there. MEASURED on the ANSUR mean form (2026-12-19): median |K| on the waist
    and hip fell from 9.9 to 6.2 1/m^2 (the raw field: 2.8), the strain-led mesh from 14,532 to 13,819 vertices."""
    from scipy.ndimage import distance_transform_edt as edt, gaussian_filter
    solid = f < 0
    grown = edt(~solid) * GRID <= r
    closed = (edt(grown) * GRID >= r) | solid
    sb = (0.5 - gaussian_filter(closed.astype(float), SIGMA_CLOSE)) * SIGMA_CLOSE * math.sqrt(2 * math.pi) * GRID
    g = f / np.maximum(np.linalg.norm(np.gradient(f, GRID), axis=0), 1e-9)
    w = np.clip((edt(~(closed & ~solid)) * GRID - BLEND[0] * GRID) / ((BLEND[1] - BLEND[0]) * GRID), 0, 1)
    w = w * w * (3 - 2 * w)
    return w * g + (1 - w) * sb


SIGMA_CLOSE = 1.5            # voxels: the blur that takes the terraces off the closing (v2)
BLEND = (2, 6)               # GUESSED: voxels from filled material where the closing hands over to the smooth field


def strain_lod(v, F):
    sys.path.insert(0, os.path.join(HERE, '..', 'solvers', 'cloth'))
    import codesign_spectral as CS
    Kd = CS.angle_defect(v, F); _, m = CS.cotan_laplacian(v, F)
    K = Kd / np.maximum(m, 1e-12)
    # smooth K over about 1 cm (the per-vertex defect of a 4 mm marching-cubes mesh is noisy)
    import scipy.sparse as sp
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(v), len(v))).tocsr()
    A = ((A + A.T) > 0).astype(float); W = sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    Ks = K.copy()
    for _ in range(6):
        Ks = W @ Ks
    h = np.clip(np.sqrt(2 * EPS / np.maximum(np.abs(Ks), 1e-9)), H_MIN, H_MAX)
    return Ks, h


def decimate(v, F, h):
    """Vertex clustering with the cell size each vertex's h asks for (levels of 2x): fine where the strain is, coarse
    where the form is flat or developable."""
    levels = H_MIN * 2 ** np.arange(0, int(round(math.log2(H_MAX / H_MIN))) + 1)
    L = np.clip(np.searchsorted(levels, h, side='right') - 1, 0, len(levels) - 1)
    keys = np.c_[L, np.floor(v / levels[L][:, None]).astype(np.int64)]
    _, cid, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    cid = cid.ravel()
    nv = np.zeros((cid.max() + 1, 3)); np.add.at(nv, cid, v); nv /= np.bincount(cid)[:, None]
    nF = cid[F]
    nF = nF[(nF[:, 0] != nF[:, 1]) & (nF[:, 1] != nF[:, 2]) & (nF[:, 0] != nF[:, 2])]
    _, first = np.unique(np.sort(nF, axis=1), axis=0, return_index=True)
    return nv, nF[np.sort(first)]


QEM_DIR = os.path.join(HERE, 'qem_rs')


def decimate_qem(v, F, h):
    """Quadric edge collapse (Garland & Heckbert 1997) with the strain map as a hard cap on edge length: a collapse is
    refused when an edge it leaves is longer than h at either end. Compiled in Rust (qem_rs/, built on first use)."""
    import subprocess
    exe = os.path.join(QEM_DIR, 'target', 'release', 'qem_lod')
    if not os.path.exists(exe):
        subprocess.run(['cargo', 'build', '--release', '--quiet'], cwd=QEM_DIR, check=True)
    buf = (np.array([len(v), len(F)], '<u8').tobytes() + np.asarray(v, '<f8').tobytes()
           + np.asarray(h, '<f8').tobytes() + np.asarray(F, '<u4').tobytes())
    o = subprocess.run([exe], input=buf, capture_output=True, check=True).stdout
    nv, nf = np.frombuffer(o[:16], '<u8')
    a = 16 + 24 * int(nv)
    V = np.frombuffer(o[16:a], '<f8').reshape(-1, 3).copy()
    T = np.frombuffer(o[a:a + 12 * int(nf)], '<u4').reshape(-1, 3).astype(np.int64)
    return V, T


def tri_q(v, F):
    """Triangle quality 4 sqrt(3) A / sum(l^2): 1 for equilateral, 0 for a sliver."""
    e = [v[F[:, (k + 1) % 3]] - v[F[:, k]] for k in range(3)]
    A = np.linalg.norm(np.cross(e[0], -e[2]), axis=1) / 2
    return 4 * math.sqrt(3) * A / np.maximum(sum((x * x).sum(1) for x in e), 1e-18)


def lod_measure(v, F, Ks, nv, nF, idx):
    """Measure a LOD against the full form: surface error (full points projected onto it) and the strain it really
    hides, |K| L^2 / 2 with L the longest LOD edge at the LOD vertex nearest each point (not the h asked for)."""
    from scipy.spatial import cKDTree
    sys.path.insert(0, os.path.join(HERE, '..', 'solvers', 'cloth'))
    import fishnet as FN
    S = FN.Surface(nv, nF)
    d = np.array([np.linalg.norm(S.project(v[i])[0] - v[i]) for i in idx])
    E = np.concatenate([nF[:, [0, 1]], nF[:, [1, 2]], nF[:, [2, 0]]])
    L = np.linalg.norm(nv[E[:, 0]] - nv[E[:, 1]], axis=1)
    Lmax = np.zeros(len(nv)); np.maximum.at(Lmax, E[:, 0], L); np.maximum.at(Lmax, E[:, 1], L)
    near = cKDTree(nv).query(v[idx])[1]
    hidden = np.abs(Ks[idx]) * Lmax[near] ** 2 / 2
    q = tri_q(nv, nF)
    return dict(verts=int(len(nv)), faces=int(len(nF)),
                surface_err_mm_p50=float(np.percentile(d, 50) * 1000), surface_err_mm_p99=float(np.percentile(d, 99) * 1000),
                surface_err_mm_max=float(d.max() * 1000),
                hidden_strain_p50=float(np.percentile(hidden, 50)), hidden_strain_p99=float(np.percentile(hidden, 99)),
                tri_q_min=float(q.min()), tri_q_p1=float(np.percentile(q, 1)))


def lod_report(v, F, path):
    import time
    Ks, h = strain_lod(v, F)
    idx = np.random.default_rng(0).choice(len(v), min(4000, len(v)), replace=False)
    t0 = time.time(); cv, cF = decimate(v, F, h); t1 = time.time(); qv, qF = decimate_qem(v, F, h); t2 = time.time()
    rep = dict(cluster=dict(lod_measure(v, F, Ks, cv, cF, idx), seconds=t1 - t0),
               qem=dict(lod_measure(v, F, Ks, qv, qF, idx), seconds=t2 - t1))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(20, 7))
    for a, (vals, lab, cm, lim) in zip(ax[:2], [(Ks, 'Gaussian curvature K (1/m^2): the strain map', 'coolwarm', 300),
                                                (h * 1000, 'detail it asks for: edge length h (mm)', 'viridis_r', None)]):
        for sgn, off in ((1, 0), (-1, 0.45)):
            sel = v[:, 1] < 1e-9 if sgn == 1 else v[:, 1] > 0
            sc = a.scatter(v[sel, 0] * 100 + off * 100, v[sel, 2] * 100, c=vals[sel], s=0.3, cmap=cm,
                           vmin=(-lim if lim else H_MIN * 1000), vmax=(lim if lim else H_MAX * 1000))
        a.set_aspect('equal'); a.set_title(lab + '\n(front | back)'); a.axis('off'); fig.colorbar(sc, ax=a, shrink=0.6)
    for a, (nv, nF, nm) in zip(ax[2:], [(cv, cF, 'cluster'), (qv, qF, 'qem')]):
        a.triplot(nv[:, 0] * 100, nv[:, 2] * 100, nF[(nv[nF][:, :, 1] < 0).all(1)], lw=0.2, c='k')
        a.set_aspect('equal'); a.axis('off'); r = rep[nm]
        a.set_title('%s: %d vertices, front half\nerror p99 %.1f mm, hidden strain p99 %.2f%%, min tri q %.2f'
                    % (nm, r['verts'], r['surface_err_mm_p99'], 100 * r['hidden_strain_p99'], r['tri_q_min']))
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)
    rep.update(verts_full=int(len(v)), K_p99=float(np.percentile(np.abs(Ks), 99)),
               h_mm_share={'%d' % (x * 1000): float((np.abs(h - x) < 1e-9).mean()) for x in (H_MIN, H_MAX)})
    return rep, (qv, qF)


# ---------- views ----------

def clay(v, F, path, title):
    """Orthographic clay views (front, side, back, 3/4): the triangles painted back to front, shaded by their normal."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fn = np.cross(v[F[:, 1]] - v[F[:, 0]], v[F[:, 2]] - v[F[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-12)[:, None]
    Lt = np.array([-0.35, -0.8, 0.5]); Lt /= np.linalg.norm(Lt)
    fig, ax = plt.subplots(1, 4, figsize=(16, 7))
    for a, (name, deg) in zip(ax, [('front', 0), ('side', 90), ('back', 180), ('3/4', 45)]):
        t = math.radians(deg)
        Rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
        P = v @ Rz.T; N = fn @ Rz.T
        vis = N[:, 1] < 0                                   # facing the camera (looking along +y)
        Fv = F[vis]; o = np.argsort(-P[Fv].mean(1)[:, 1])
        sh = np.clip(N[vis] @ Lt, 0, 1)[o] * 0.7 + 0.25          # the light turns with the camera
        pc = PolyCollection(P[Fv[o]][:, :, [0, 2]], facecolors=plt.cm.gray(sh), edgecolors='none', antialiased=False)
        a.add_collection(pc); a.autoscale(); a.set_aspect('equal'); a.set_title(name); a.axis('off')
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)


def cached(out, name, key, fn):
    p = os.path.join(out, 'cache', '%s-%s.npz' % (name, key))
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        return z['v'], z['F'], z['info'].item()
    v, F, info = fn()
    np.savez(p, v=v, F=F, info=np.array(info, dtype=object))
    return v, F, info


def main():
    out = sys.argv[1]
    os.makedirs(os.path.join(out, 'cache'), exist_ok=True)
    if '--fit' in sys.argv:
        build_fit(sys.argv[sys.argv.index('--fit') + 1])
    fit = json.load(open(FIT_JSON))
    cases = {'ansur_mean': {k: fit['mean'][k] for k in FIVE}}
    if '--body' in sys.argv:
        cases['her_body'] = body_five()
    code = hashlib.sha1(open(__file__, 'rb').read()).hexdigest()[:10]
    rep = {}
    for name, five in cases.items():
        D = dims(five)
        key = hashlib.sha1(json.dumps([five, code, GRID, FOLD_K], sort_keys=True).encode()).hexdigest()[:16]
        v, F, info = cached(out, 'form-' + name, key, lambda: mesh(D))
        lod, (qv, qF) = lod_report(v, F, os.path.join(out, 'lod-%s.png' % name))
        np.savez(os.path.join(out, 'form-%s-lod.npz' % name), v=qv, F=qF)
        clay(qv, qF, os.path.join(out, 'form-%s-lod.png' % name), 'toile form LOD (strain-capped QEM): %s, %d vertices'
             % (name, len(qv)))
        rep[name] = dict(lod=lod, five_mm=five, derived_mm={k: round(D[k] * 1000, 1) for k in DERIVED}, form=info,
                         check=measure(v, F, D), verts=int(len(v)))
        np.savez(os.path.join(out, 'form-%s.npz' % name), v=v, F=F)
        clay(v, F, os.path.join(out, 'form-%s.png' % name), 'toile form: %s  (stature %.0f, bust %.0f, waist %.0f, '
             'hip %.0f, shoulder %.0f mm)' % ((name,) + tuple(five[k] for k in FIVE)))
    rep['fit'] = dict(source=fit['source'], rms_mm=fit['rms_mm'])
    json.dump(rep, open(os.path.join(out, 'form.json'), 'w'), indent=1, default=float)
    for name in cases:
        print(name)
        for r in rep[name]['check']:
            print('  ', {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == '__main__':
    main()
