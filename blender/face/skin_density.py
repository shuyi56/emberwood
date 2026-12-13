"""The skin's red (blood) and blue (thin skin over the veins) density by face region, as a per-vertex CIELAB correction of
the creator's bare skin paint (John 2026-12-12: "work more on the skin shader, fix some density maps for reds and blues").

The paint's regional colours are measured (region masks below, on the Blender head, eye frame from skull_landmarks) and
moved toward the measured differences between regions, relative to the mean over the measured regions (the paint's own
overall colour is kept). Sources, all differences against the cheek:
  - Xiao et al. 2017, Skin Res Technol (Caucasian, spectrophotometer): forehead L* -0.4, a* -0.2, b* +0.5.
  - Chinese women, PMC7732761 (Table 2): chin L* -4.1, a* -0.4, b* +0.7 ("the darkest area of the face").
  - PMC3317612 (Mexameter): erythema index nasolabial fold 480 against cheek 400: a* +20 % of the cheek's (Xiao's 11.8:
    +2.4); its L* and b* are left as painted (no source).
  - PMC6927230 (VISIA, Caucasian women without dark circles), lower lid against cheek: inner zone L* -23.7, a* +1.0,
    b* -1.8; middle L* -8.7, a* -3.3, b* -2.5; outer L* -3.7, a* -3.4, b* -1.7. The darkest is the inner corner; it
    fades toward the cheek. Its L* is halved here (EXPERIMENTAL): a photo's L* holds the lid's own shading, which the
    renderer adds again.
Regions with no source (nose, lips, temples, jaw) are held where painted. The correction is spread by normalised Gaussian
weights about each region's centre (sigma by region), so it has no edges.
"""
import numpy as np

# region: (centre in the eye frame (x from the eye's centre toward the temple, y up, z forward; mm, mirrored), sigma mm,
#          target (dL, da, db) against the cheek, or None to hold)
REGIONS = {
    'cheek':       ((4.0, -30.0, 2.0), 9.0, (0.0, 0.0, 0.0)),
    'forehead':    ((-30.6, 35.0, 8.0), 14.0, (-0.4, -0.2, 0.5)),
    'chin':        ((-30.6, -96.0, 25.0), 9.0, (-4.1, -0.4, 0.7)),
    'nasolabial':  ((-10.0, -49.0, 18.0), 6.0, (None, 2.4, None)),
    'lid_inner':   ((-10.0, -11.0, 5.0), 3.5, (-11.85, 1.0, -1.8)),
    'lid_mid':     ((0.0, -12.5, 5.0), 3.5, (-4.35, -3.3, -2.5)),
    'lid_outer':   ((10.0, -11.0, 2.0), 3.5, (-1.85, -3.4, -1.7)),
    'nose':        ((-30.6, -27.0, 49.0), 8.0, (None, None, None)),
    'lips':        ((-30.6, -62.0, 35.0), 9.0, (None, None, None)),
    'temple':      ((24.0, 10.0, -10.0), 8.0, (None, None, None)),
    'jaw':         ((18.0, -70.0, -20.0), 10.0, (None, None, None)),
    'upper_lid':   ((0.0, 9.0, 8.0), 4.0, (None, None, None)),
}
MEASURED = ('cheek', 'forehead', 'chin', 'nasolabial', 'lid_inner', 'lid_mid', 'lid_outer')


def srgb2lin(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def lin2srgb(c): return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)
_M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])


def lab(srgb):
    X = srgb2lin(srgb) @ _M.T / np.array([0.9505, 1, 1.089]); f = np.where(X > 0.008856, np.cbrt(X), 7.787 * X + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def unlab(Lab):
    fy = (Lab[:, 0] + 16) / 116; fx = fy + Lab[:, 1] / 500; fz = fy - Lab[:, 2] / 200
    g = lambda t: np.where(t > 0.206893, t ** 3, (t - 16 / 116) / 7.787)
    X = np.stack([g(fx) * 0.9505, g(fy), g(fz) * 1.089], 1); return np.clip(lin2srgb(np.clip(X @ np.linalg.inv(_M).T, 0, 1)), 0, 1)


def frame(V, ec):
    """eye frame per vertex: x from the eye's centre toward the temple (mirrored), y up, z forward of the eye's centre"""
    return np.c_[np.abs(V[:, 0]) - ec[0], V[:, 1] - ec[1], V[:, 2] - ec[2]]


def weights(P):
    W = {k: np.exp(-0.5 * (np.linalg.norm(P - np.array(c), axis=1) / s) ** 2) for k, (c, s, _) in REGIONS.items()}
    return W


def measure(V, col, ec, front_z=-40.0):
    """each region's mean CIELAB, weighted by its Gaussian (front of the face only)"""
    P = frame(V, ec); Lb = lab(col); W = weights(P); ok = P[:, 2] > front_z
    return {k: (Lb[ok] * W[k][ok, None]).sum(0) / W[k][ok].sum() for k in REGIONS}


# The inner orbit's hollow, shaded (John 2026-12-12: "hide some of the awkward lines on the face creator mesh with a good
# shadow tone"; "the triangle ones where the eye meets the nose"). The skin between the inner corner of the eye and the
# nose is a hollow; the lid crease, the lower lid's groove and the nose's side meet there in a small triangle of flat
# planes, and each plane's edge catches the light as a line. Real skin there is darker and a little violet (the inner
# zone of the lower lid against the cheek, L* -23.7, a* +1.0, b* -1.8: PMC6927230; halved for L* as the lids above,
# EXPERIMENTAL, since the render adds its own shade). The shade follows the hollow's depth, not its facets: the
# cavity (how far the skin lies below a heavily smoothed copy of itself, CAV_SMOOTH) is itself smooth, so the darkening
# is one gradient that the facet lines sit inside, and the lines lose their contrast.
HOLLOW = dict(target=(-11.85, 1.0, -1.8), cav_full=4.0, x=(-24.0, -6.0, 4.0), y=(-4.0, 12.0, 4.0))      # (y from -4: below it the lower lid's own inner zone, lid_inner, already holds that shade)      # x, y: eye frame, (from, to, fade) mm
CAV_SMOOTH = 300.0
HOLLOW_ON = False      # rejected (John 2026-12-12, rejection 692: "you made the creases far darker than the blender render"): the creator's lines were its own baked cavity shade, which more shade made worse (tools/face-creator/apply-cavity-shade.py)


def cavity(V, F):
    """mm the skin lies below its heavily smoothed self (+ in a hollow), per vertex"""
    from scipy.sparse import coo_matrix, diags, identity
    from scipy.sparse.linalg import spsolve
    n = len(V); e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; e = np.r_[e, e[:, ::-1]]
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(); A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel(); L = diags(1.0 / np.maximum(deg, 1)) @ A - diags((deg > 0).astype(float))
    Vs = spsolve((identity(n) - CAV_SMOOTH * L).tocsc(), V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for t in range(3): np.add.at(N, F[:, t], fn)
    N /= np.linalg.norm(N, axis=1)[:, None].clip(1e-9); return ((Vs - V) * N).sum(1)


def hollow_shift(V, F, ec):
    P = frame(V, ec); h = HOLLOW
    def band(v, a, b, f): return np.clip((v - (a - f)) / f, 0, 1) * np.clip(((b + f) - v) / f, 0, 1)
    w = band(P[:, 0], *h['x']) * band(P[:, 1], *h['y']) * (P[:, 2] > -10)
    c = np.clip(cavity(V, F) / h['cav_full'], 0, 1); c = c * c * (3 - 2 * c)
    return (w * c)[:, None] * np.array(h['target'])[None]


def correct(V, col, ec, report=None, F=None):
    """col: sRGB 0..1 per vertex. Returns the corrected paint and the per-vertex shift (dL, da, db)"""
    P = frame(V, ec); Lb = lab(col); m = measure(V, col, ec); W = weights(P)
    tgt = {k: REGIONS[k][2] for k in REGIONS}
    shift = {}
    for c in range(3):      # the measured regions' targets about their own mean, against the paint's regions about theirs
        have = [k for k in MEASURED if tgt[k][c] is not None]
        tm = np.mean([tgt[k][c] for k in have]); pm = np.mean([m[k][c] for k in have])
        for k in REGIONS:
            shift.setdefault(k, [0.0, 0.0, 0.0])
            if k in have: shift[k][c] = (tgt[k][c] - tm) - (m[k][c] - pm)
    num = np.zeros((len(V), 3)); den = np.full(len(V), 1e-3)      # (far from every region: no shift)
    for k in REGIONS: num += W[k][:, None] * np.array(shift[k])[None]; den += W[k]
    d = num / den[:, None]
    if report is not None: report.update(before={k: [round(float(v), 1) for v in m[k]] for k in REGIONS}, shift={k: [round(v, 1) for v in shift[k]] for k in REGIONS})
    if F is not None and HOLLOW_ON: d = d + hollow_shift(V, np.asarray(F), ec)      # (the inner orbit's hollow: needs the faces)
    return unlab(Lb + d), d


# Specks: John's standing rule for Blender renders is smooth skin only, with no makeup or dirt (2026-12-11). The creator's
# bare paint holds a few small dark marks (the nose bridge and one side of the nose, render 488). A speck here is a patch
# of vertices darker than the median luminance within SPECK_R by more than SPECK_DL, whose connected patch spans less than
# SPECK_SPAN; the features that are small and dark by design (the eyes and lids, the lip line, the brow band) are left
# alone. A speck takes the median colour of its surroundings. Thresholds are a cleanup rule, not a measurement.
SPECK_R, SPECK_DL, SPECK_SPAN = 3.0, 0.02, 2.0


def despeckle(V, F, col, ec, report=None):
    """col: sRGB 0..1 per vertex. Returns the paint with small isolated dark marks replaced by their surroundings' median"""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    V = np.asarray(V, float); F = np.asarray(F); col = np.asarray(col, float)
    Y = col @ np.array([0.2126, 0.7152, 0.0722]); nb = cKDTree(V).query_ball_point(V, SPECK_R)
    med = np.array([np.median(Y[j]) for j in nb]); fl = Y < med - SPECK_DL
    P = frame(V, ec)
    keep = (np.linalg.norm(P, axis=1) < 18.0) \
        | ((np.abs(P[:, 0] + 30.6) < 24.0) & (P[:, 1] > -80.0) & (P[:, 1] < -52.0)) \
        | ((P[:, 1] > 12.0) & (P[:, 1] < 32.0) & (np.abs(P[:, 0]) < 22.0))
    fl &= ~keep
    e = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; e = e[fl[e[:, 0]] & fl[e[:, 1]]]
    _, lab_ = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2), directed=False)
    ids = np.where(fl)[0]; out = col.copy(); n = 0
    for l in np.unique(lab_[ids]):
        m = ids[lab_[ids] == l]
        if len(m) > 1 and np.ptp(V[m], axis=0).max() >= SPECK_SPAN: continue
        for i in m:
            j = [k for k in nb[i] if not fl[k]]
            if j: out[i] = np.median(col[j], axis=0); n += 1
    if report is not None: report.update(specks=int(n))
    return out
