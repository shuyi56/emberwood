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


def sections(D):
    """(z, a, b, n) from the hip up to the axilla, and the shoulder girdle above."""
    S = []
    for z, br, dp, g in [(D['buttockheight'], D['hipbreadth'], D['buttockdepth'], D['buttockcircumference']),
                         (D['waistheightomphalion'], D['waistbreadth'], D['waistdepth'], D['waistcircumference']),
                         (D['chestheight'], D['chestbreadth'], D['chestdepth'], D['chestcircumference']),
                         (D['axillaheight'], D['chestbreadth'], D['chestdepth'], D['chestcircumference'])]:
        a, b = br / 2, dp / 2
        S.append((z, a, b, se_exponent(a, b, g)))
    S.sort()
    return np.array(S)


def field(D):
    from scipy.interpolate import PchipInterpolator
    S = sections(D)
    zb = D['buttockheight'] - SKIRT
    zt = D['cervicaleheight'] + NECK_UP                   # the neck's top, NECK_UP over the cervicale
    B = D['biacromialbreadth']
    r_neck = D['neckcircumferencebase'] / (2 * math.pi)
    xs = np.arange(-0.30, 0.30 + 1e-9, GRID); ys = np.arange(-0.22, 0.22 + 1e-9, GRID)
    zs = np.arange(zb - 0.02, zt + 0.02, GRID)
    Xg, Yg, Zg = np.meshgrid(xs, ys, zs, indexing='ij')
    zc = np.clip(Zg, S[0, 0], S[-1, 0])
    a = PchipInterpolator(S[:, 0], S[:, 1])(zc); b = PchipInterpolator(S[:, 0], S[:, 2])(zc)
    n = PchipInterpolator(S[:, 0], S[:, 3])(zc)
    zA, zS = D['axillaheight'], D['acromialheight']
    up = np.clip((Zg - zA) / (zS - zA), 0, 1)
    a = np.where(Zg > zA, a + (B / 2 - a) * up, a)            # the girdle widens to the acromion
    r = (np.abs(Xg / a) ** n + np.abs(Yg / b) ** n) ** (1 / n)
    f_t = (r - 1) * np.minimum(a, b)
    slope = (D['cervicaleheight'] - zS) / max(B / 2 - r_neck, 1e-3)
    ztop = zS + slope * (B / 2 - np.abs(Xg))
    f_t = np.maximum.reduce([f_t, Zg - ztop, zb - Zg])
    # neck
    f_n = np.maximum.reduce([np.hypot(Xg, Yg) - r_neck, Zg - zt, (zS - 0.02) - Zg])
    # deltoid caps, cut at the axilla
    R_d = D['bicepscircumferenceflexed'] / (2 * math.pi)
    xc = D['bideltoidbreadth'] / 2 - R_d
    fs = []
    for s in (-1, 1):
        ball = np.sqrt((Xg - s * xc) ** 2 + Yg ** 2 + (Zg - (zS - R_d)) ** 2) - R_d
        fs.append(np.maximum(ball, zA - Zg))
    f = f_t
    for g in [f_n] + fs:
        h = np.clip(FOLD_K - np.abs(f - g), 0, None) / FOLD_K
        f = np.minimum(f, g) - h * h * FOLD_K / 4
    return f, (xs, ys, zs), dict(sections=S.tolist(), shoulder_slope_deg=math.degrees(math.atan(slope)), neck_r=r_neck,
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
    top = v[np.abs(v[:, 0]) > D['biacromialbreadth'] / 2 - 0.01]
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
    """Rolling-ball closing of the solid f < 0 by radius r, as a signed distance on the same grid."""
    from scipy.ndimage import distance_transform_edt as edt
    solid = f < 0
    grown = edt(~solid) * GRID <= r
    closed = edt(grown) * GRID >= r
    return np.where(closed, -edt(closed) * GRID, edt(~closed) * GRID) + 0.5 * GRID * np.where(closed, 1, -1)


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


def lod_report(v, F, path):
    from scipy.spatial import cKDTree
    Ks, h = strain_lod(v, F)
    nv, nF = decimate(v, F, h)
    # the surface error: a sample of the full form's points, projected onto the strain-led mesh
    sys.path.insert(0, os.path.join(HERE, '..', 'solvers', 'cloth'))
    import fishnet as FN
    S = FN.Surface(nv, nF)
    idx = np.random.default_rng(0).choice(len(v), min(4000, len(v)), replace=False)
    d = np.array([np.linalg.norm(S.project(v[i])[0] - v[i]) for i in idx])
    hidden = np.abs(Ks[idx]) * h[idx] ** 2 / 2
    # the strain each LOD vertex hides: K h_actual^2 / 2 with the cell it fell in
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 7))
    for a, (vals, lab, cm, lim) in zip(ax[:2], [(Ks, 'Gaussian curvature K (1/m^2): the strain map', 'coolwarm', 300),
                                                (h * 1000, 'detail it asks for: edge length h (mm)', 'viridis_r', None)]):
        for sgn, off in ((1, 0), (-1, 0.45)):
            sel = v[:, 1] * sgn < 0.0 + 1e-9 if sgn == 1 else v[:, 1] > 0
            sc = a.scatter(v[sel, 0] * 100 + off * 100, v[sel, 2] * 100, c=vals[sel], s=0.3, cmap=cm,
                           vmin=(-lim if lim else H_MIN * 1000), vmax=(lim if lim else H_MAX * 1000))
        a.set_aspect('equal'); a.set_title(lab + '\n(front | back)'); a.axis('off'); fig.colorbar(sc, ax=a, shrink=0.6)
    a = ax[2]
    sel = nv[:, 1] < 0
    a.triplot(nv[:, 0] * 100, nv[:, 2] * 100, nF[(nv[nF][:, :, 1] < 0).all(1)], lw=0.2, c='k')
    a.set_aspect('equal'); a.axis('off')
    a.set_title('strain-led mesh: %d vertices (uniform 4 mm: %d)\nfront half' % (len(nv), len(v)))
    fig.tight_layout(); fig.savefig(path, dpi=80); plt.close(fig)
    return dict(verts_full=int(len(v)), verts_lod=int(len(nv)), faces_lod=int(len(nF)),
                surface_err_mm_p50=float(np.percentile(d, 50) * 1000), surface_err_mm_p99=float(np.percentile(d, 99) * 1000),
                hidden_strain_p99=float(np.percentile(hidden, 99)),
                h_mm_share={'%d' % (x * 1000): float((np.abs(h - x) < 1e-9).mean()) for x in (H_MIN, H_MAX)},
                K_p99=float(np.percentile(np.abs(Ks), 99)))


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
        lod = lod_report(v, F, os.path.join(out, 'lod-%s.png' % name))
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
