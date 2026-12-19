"""Hair rebuild, foundation 7 (shading from the fibre) and the sample renders: children grown between the guides,
drawn as real-width fibres, shaded by a Marschner-type model with colour from melanin, over the clay head and body.

    python3 tools/hair/render.py HEAD.json.gz GROOM_DIR OUT_DIR [--children 24000] [--size 900]

Writes clay and shaded turnarounds (front, 3/4, side, back 3/4, back), close-ups of the parting and the hairline, and
the contour sheet (sections at several heights, front and side silhouettes) with its numbers in contours.json.

Sources:
  [MJC03] Marschner et al. 2003, "Light scattering from human hair fibers": three lobes R (surface), TT (through),
         TRT (through and back), each shifted along the hair by the cuticle's scale tilt and widened by roughness.
  [PBR4]  Pharr, Jakob & Humphreys, Physically Based Rendering, 4th ed., 9.9 "Scattering from hair" (the Chiang et
         al. 2016 model): index of refraction 1.55; scale tilt alpha about 2 deg; longitudinal variance
         v0 = (0.726 b + 0.812 b^2 + 3.7 b^20)^2 with v1 = v0 / 4 (TT) and v2 = 4 v0 (TRT); absorption from the two
         melanins, sigma_a = ce (0.419, 0.697, 1.37) + cp (0.187, 0.4, 1.05) per diameter; eumelanin about 1.3 for
         brown hair.
  Simplified here (DRAFT, not a full Marschner evaluation): Gaussian longitudinal lobes, the azimuthal parts as
  smooth weights (R toward the mirror, TT toward the back light, TRT broad), Fresnel at normal incidence, straight
  path lengths of 2 and 4 radii through the fibre for TT and TRT, a multiple-scattering fill and self-shadowing by
  counting the hair between each point and the light (deep opacity).
  [ZINKE08] Zinke, Yuksel, Weber & Keyser 2008, "Dual scattering approximation for fast multiple scattering in
         hair": light through a hair mass is dominated by forward scattering, so the multiply scattered part is shadowed
         far more softly than the single-scattered part.
  Coverage: each drawn child stands for (hairs / children) real hairs of 80 um; its alpha in a pixel is the share of
  the pixel those hairs cover, so the hair's density on screen comes from the budget, not a slider.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
from groom import SPLIT, PART_HALF as PART_HALF_HH  # noqa: E402

ETA = 1.55                         # [PBR4]
ALPHA_DEG = 2.0                    # [PBR4] cuticle scale tilt
BETA_M = 0.3                       # [PBR4] longitudinal roughness (mid of the range shown; EXPERIMENTAL choice)
EU_SIG = np.array([0.419, 0.697, 1.37])      # [PBR4] eumelanin absorption per diameter
PHEO_SIG = np.array([0.187, 0.4, 1.05])      # [PBR4] pheomelanin
CE, CP = 1.3, 0.6                  # [PBR4] eumelanin about 1.3 for brown; CP set warmer toward the Ranger's tone (#7e4c34)
F0 = ((ETA - 1) / (ETA + 1)) ** 2  # Fresnel at normal incidence
CLUMP = 0.55                       # the creator's clump profile: children gather to 55% of the way to their guide at
                                   # the tip (hair-building-guide.md, "Drape" 5), EXPERIMENTAL
HEAD_CLOUD = None
FRONT_BOOST = 4.0                  # children per hair at the front against the back (drawing density only)
LIGHT0 = np.array([-0.45, -0.55, 0.70])     # key light for the front view: front, high, from the character's right
LIGHT = LIGHT0.copy()                       # turntable: the light turns with the camera (set by each Canvas), so every
                                            # view is lit the same way and the back is judged lit, not in silhouette
FILL_SRGB = (0x7e, 0x4c, 0x34)              # the Ranger's hairTone in the Face Creator (main.js): the hair's colour in the
                                            # game comes only from the creator, so the multiple-scattering albedo is set
                                            # to it; the melanin model still drives the single-scattering lobes
MS_SOFT = 0.2                               # [ZINKE08] dual scattering: light scattered forward through the mass is cut
                                            # far less than the single-scattering shadow; this share of the deep-opacity
                                            # density dims the fill (EXPERIMENTAL)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


PART = None     # a part line (part_line.py's part.json): set it and children take their side from it, not from their
                # nearest guide, and blend only guides on their own side (a nearest-guide side drew the part as the
                # boundary of the left and right guides' cells: a sawtooth)


def grow_children(F, Gm, n, seed=5):
    """Children: roots spread by the scalp's density; each path the root-space blend of its three nearest guides,
    gathered toward its nearest guide along the length (clumping), its length its nearest guide's within a 10% cut
    jitter (a layered cut's soft ends)."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    per = SF.point_area(F)
    p = F['density'] * per
    p = p / p.sum()
    # more, finer children where the face is framed: the front locks and the bangs are drawn with FRONT_BOOST times
    # the children per hair, each carrying that much less hair, so the coverage stays the budget's
    b = np.ones(len(p))
    if 'lock' in Gm:
        gl = Gm['lock'].astype(int)
        near = gl[cKDTree(Gm['roots']).query(F['P'])[1]]
        b[near >= 1] = FRONT_BOOST
    q = p * b / (p * b).sum()
    idx = rng.choice(len(p), size=n, p=q)
    hairs = (p[idx] / q[idx]) / n                    # share of all the hairs each child carries (sums to about 1)
    root = F['P'][idx] + (rng.random((n, 3)) - 0.5) * 0.004
    R, X = Gm['roots'], Gm['X']
    # blend only guides of the same lock: the face-framing hair (in front of the split) on each side of the part, and
    # the hair tucked behind the ears. A child blended across the split hangs halfway, in front of the neck.
    def lock(Q):
        th = SF.theta(Q)
        return np.where(np.abs(th) < SPLIT, np.where(Q[:, 0] < SF.AXIS[0], 1, 2), 0)
    gl, cl = lock(R), lock(root)
    if 'lock' in Gm:                      # the groom's own locks (with the bangs): a child takes its nearest guide's
        gl = Gm['lock'].astype(int)
        if 'clump' in Gm and Gm['clump'].max() > 0:      # the wave locks: a child blended across two waves' phases
            gl = gl * 1000 + Gm['clump'].astype(int)    # would hang half as wavy, so it blends within its own
        cl = gl[cKDTree(R).query(root)[1]]
    if PART is not None:
        import part_line as PLN
        gside = np.where(PLN.side(PART, R * SF.HH_MM) != 0, np.sign(PLN.sides(Gm)[1]), 0).astype(int)  # a guide: the side it falls to
        cside = PLN.side(PART, root * SF.HH_MM)                                                  # a child: the side its root is on
        gl2, cl2 = gl * 3 + (gside + 1), cl * 3 + (cside + 1)
        have = set(np.unique(gl2).tolist())
        miss = np.array([c not in have for c in cl2])
        cl2[miss] = cl[miss] * 3 + 1                    # no guide of that lock on that side: the lock's unsided guides
        miss = np.array([c not in have for c in cl2])
        cl2[miss] = gl2[cKDTree(R).query(root[miss])[1]] if miss.any() else cl2[miss]
        gl, cl = gl2, cl2
    d = np.zeros((n, 3)); nb = np.zeros((n, 3), int)
    for g in np.unique(gl):
        gi = np.where(gl == g)[0]; ci = np.where(cl == g)[0]
        if len(ci):
            kq = min(3, len(gi))                 # (a lock of one or two guides: its nearest repeated)
            dd, kk = cKDTree(R[gi]).query(root[ci], k=kq)
            dd, kk = np.atleast_2d(dd.T).T if kq == 1 else dd, np.atleast_2d(kk.T).T if kq == 1 else kk
            d[ci], nb[ci] = dd[:, [0, min(1, kq - 1), kq - 1]], gi[kk[:, [0, min(1, kq - 1), kq - 1]]]
    w = 1.0 / np.maximum(d, 1e-4) ** 2
    w /= w.sum(1, keepdims=True)
    G, S1 = X.shape[:2]
    Xf = np.where(np.isnan(X), np.nan, X)
    # fill each guide's cut tail with its last node so the blend is defined; the child's own length then cuts it
    last = np.array([np.max(np.where(~np.isnan(X[g, :, 0]))[0]) for g in range(G)])
    for g in range(G):
        Xf[g, last[g] + 1:] = X[g, last[g]]
    rel = Xf - R[:, None]
    path = root[:, None] + (rel[nb] * w[:, :, None, None]).sum(1)
    near = nb[:, 0]
    t = np.linspace(0, 1, S1)[None, :, None]
    gpath = Xf[near] - R[near][:, None] + root[:, None]       # the nearest guide carried to this root
    path = path + (Xf[near] - gpath) * 0                       # (root-space offset kept)
    path = path + (Xf[near] - path) * CLUMP * t ** 1.5           # clumping toward the guide
    L = last[near] * (0.9 + 0.1 * rng.random(n))
    keep = np.arange(S1)[None] <= L[:, None]
    path[~keep] = np.nan
    return path, hairs


def view_basis(az_deg):
    """Orthographic camera turned az degrees round the head from the front (0 front, 90 the character's right side)."""
    a = math.radians(az_deg)
    fwd = np.array([math.sin(a) * -1, math.cos(a) * 1, 0.0]) * -1          # from the camera toward the head
    fwd = np.array([-math.sin(a), math.cos(a), 0.0])
    right = np.array([math.cos(a), math.sin(a), 0.0])
    up = np.array([0, 0, 1.0])
    return right, up, fwd


def body_points(body, da=8, dzs=5):
    """The mannequin's skin from its radius table, interpolated between the table's angles and rows; the first row is
    carried up to z 0.2 to close the neck under the head."""
    na = body['na']
    r = np.array(body['r'], float).reshape(-1, na) * 0.001
    nz = r.shape[0]
    zs = np.r_[np.linspace(0.2, body['z0'], 6, endpoint=False), body['z0'] - np.arange(0, nz - 1, 1.0 / dzs) * body['dz']]
    zs = zs[zs > -1.9]
    th = -np.pi + np.arange(na * da) * 2 * np.pi / (na * da)
    fa = (th + np.pi) / (2 * np.pi) * na
    a0 = np.floor(fa).astype(int) % na; u = fa - np.floor(fa); a1 = (a0 + 1) % na
    P, N = [], []
    for z in zs:
        fz = np.clip((body['z0'] - z) / body['dz'], 0, nz - 1.001); r0 = int(fz); v = fz - r0
        rr = (r[r0, a0] * (1 - u) + r[r0, a1] * u) * (1 - v) + (r[r0 + 1, a0] * (1 - u) + r[r0 + 1, a1] * u) * v
        P.append(np.c_[SF.AXIS[0] + rr * np.sin(th), SF.AXIS[1] - rr * np.cos(th), np.full_like(th, z)])
        N.append(np.c_[np.sin(th), -np.cos(th), np.zeros_like(th)])
    P = np.concatenate(P); N = np.concatenate(N)
    # normals from the surface: the outward horizontal is fine for the trunk; the shoulders lean up
    return P, N


class Canvas:
    def __init__(self, size, az, box=(-1.15, 1.15, -1.75, 1.2)):
        self.right, self.up, self.fwd = view_basis(az)
        global LIGHT
        a = math.radians(az)
        LIGHT = np.array([LIGHT0[0] * math.cos(a) - LIGHT0[1] * math.sin(a),
                          LIGHT0[0] * math.sin(a) + LIGHT0[1] * math.cos(a), LIGHT0[2]])
        self.box = box
        self.W = size
        self.H = int(size * (box[3] - box[2]) / (box[1] - box[0]))
        self.px = (box[1] - box[0]) / size            # HH per pixel

    def project(self, X):
        u = X @ self.right; v = X @ self.up; z = X @ self.fwd
        i = ((u - self.box[0]) / self.px).astype(int)
        j = ((self.box[3] - v) / self.px).astype(int)
        ok = (i >= 0) & (i < self.W) & (j >= 0) & (j < self.H)
        return i, j, z, ok


SKIN_SRGB = None                   # the character's skinTone in the creator (--skin), for the head in the full render
SCALP_F = None                     # the scalp field (set in main): where hair grows, the skin is drawn in the root colour
SCALP_FROM = None                  # optional: SCALP_FROM(points) -> (hairy, part) per head point. Without it the scalp and the
                                   # part come from SCALP_F, the wavy groom's field, whose part is a centre part: on another
                                   # groom (the updo, parted 10 to 20 mm to her left) it drew a bare strip where no part is
                                   # (John 2026-12-07, "fix the parting"). A driver sets it from its groom's roots.
SCALP_SHADE = 0.35                 # the root colour against the hair's fill: the scalp under the hair is in its shade


def clay_backdrop(cv, surf, body, mode='clay'):
    """The head and the body as grey clay (Lambert, z-buffered splats). The hair-bearing scalp is drawn in the hair's
    root colour, as the game's scalp cap (cards.py): a real head has about 76,000 hairs over it, the render far fewer,
    wider children, so between them it would show bare skin where a real head shows only more hair. The part line
    itself stays skin."""
    Ph, Nh, _ = surf.sample(260000)
    m = Ph[:, 2] > 0.18
    Ph, Nh = Ph[m], Nh[m]
    hairy = np.zeros(len(Ph), bool)
    if SCALP_F is not None:
        from scipy.spatial import cKDTree
        F = SCALP_F
        hairy = F['mask'][cKDTree(F['P']).query(Ph)[1]] > 0.5
        tr = F['landmarks']['trichion']
        part = (np.abs(Ph[:, 0]) < PART_HALF_HH) & (Ph[:, 1] < 0.25) & (Ph[:, 2] > tr[2] - 0.01)
        if SCALP_FROM is not None:          # the groom's own scalp and part (see SCALP_FROM)
            hairy, part = SCALP_FROM(Ph)
        hairy &= ~part
    else:
        part = np.zeros(len(Ph), bool)
    # the neck and the jaw's underside from the export itself (the radius-by-direction surface only covers the head)
    if HEAD_CLOUD is not None:
        q = HEAD_CLOUD[HEAD_CLOUD[:, 2] <= 0.2]
        nq = unit(np.c_[q[:, 0] - SF.AXIS[0], q[:, 1] - SF.AXIS[1], np.zeros(len(q))])
        Ph = np.r_[Ph, q]; Nh = np.r_[Nh, nq]
    n_head = len(Ph)
    part = np.r_[part, np.zeros(len(Ph) - len(part), bool)]
    Pb, Nb = body_points(body)
    hairy = np.r_[hairy, np.zeros(len(Ph) - len(hairy) + len(Pb), bool)]
    part = np.r_[part, np.zeros(len(Pb), bool)]
    P = np.r_[Ph, Pb]; N = np.r_[Nh, Nb]
    i, j, z, ok = cv.project(P)
    L = unit(LIGHT)
    sh = 0.25 + 0.75 * np.clip(N @ L, 0, 1)
    zb = np.full((cv.H, cv.W), np.inf)
    col = np.ones((cv.H, cv.W, 3)) * np.array([0.93, 0.93, 0.95])
    for di in (-1, 0, 1, 2):
        for dj in (-1, 0, 1, 2):
            ii, jj = np.clip(i + di, 0, cv.W - 1), np.clip(j + dj, 0, cv.H - 1)
            np.minimum.at(zb, (jj[ok], ii[ok]), z[ok])
    for di in (-1, 0, 1, 2):
        for dj in (-1, 0, 1, 2):
            ii, jj = np.clip(i + di, 0, cv.W - 1), np.clip(j + dj, 0, cv.H - 1)
            win = ok & (z <= zb[jj, ii] + 1e-9)
            col[jj[win], ii[win]] = (np.array([0.72, 0.70, 0.68]) * sh[win, None])
            if mode == 'full' and SKIN_SRGB is not None:      # the character's skin on the head and neck
                sw = win & (np.arange(len(P)) < n_head)
                col[jj[sw], ii[sw]] = (np.array(SKIN_SRGB) / 255.0) ** 2.2 * sh[sw, None]
            pw = win & part
            col[jj[pw], ii[pw]] *= PART_SHADE
            hw = win & hairy
            root = (np.array(FILL_SRGB) / 255.0) ** 2.2 * SCALP_SHADE if mode == 'full' else np.array([0.3, 0.29, 0.28])
            col[jj[hw], ii[hw]] = root * sh[hw, None]
    return col, zb


def hair_samples(paths, px, with_len=False):
    """Points along every child, one per pixel of length, with their tangent and their place along the hair.
    Each child's samples start at its own phase (SPLAT_PHASE): with one phase for all, neighbouring parallel children
    put their samples in the same pixel rows and the mass aliased into a woven checker (John 2026-12-07 "handle strands
    better"). with_len: also each sample's length in pixels (its share of its segment)."""
    A = paths[:, :-1]; B = paths[:, 1:]
    ok = ~(np.isnan(A[..., 0]) | np.isnan(B[..., 0]))
    A, B = A[ok], B[ok]
    seg = np.linalg.norm(B - A, axis=1)
    # one point per pixel of each segment's own length (one long segment must not set the count for all of them)
    k = np.maximum(1, np.ceil(seg / px).astype(int))
    rep = np.repeat(np.arange(len(A)), k)
    first = np.cumsum(k) - k
    cid = np.nonzero(ok)[0]
    ph = ((cid * 0.6180339887 + 0.37) % 1.0) if SPLAT_PHASE else np.full(len(cid), 0.5)
    f = (np.arange(len(rep)) - first[rep] + ph[rep]) / k[rep]
    P = A[rep] * (1 - f)[:, None] + B[rep] * f[:, None]
    T = unit(B - A)[rep]
    along = np.nonzero(ok)[1][rep] + f
    child = cid[rep]
    if with_len:
        return P, T, along, child, (seg / k / px)[rep]
    return P, T, along, child


SPLAT = True                       # John 2026-12-07 "improve our renderer to handle strands better". A strand is far thinner
                                   # than a pixel, so its pixel coverage is its width times its length in the pixel, spread
                                   # over the pixels its centre line passes by its distance to their centres, not snapped to
                                   # one pixel (Tafuri 2019, "Strand-based hair rendering in Frostbite", SIGGRAPH Advances:
                                   # analytic coverage of sub-pixel strands; LeBlanc, Turner & Thalmann 1991, "Rendering hair
                                   # using pixel blending and shadow buffers": hair as anti-aliased segments blended by
                                   # coverage). Here a tent (bilinear) footprint one pixel wide on each side: the sum of tents
                                   # at the sample spacing is flat along the line, so a strand reads as an even soft line.
                                   # Snapped (False), every sample hit one pixel and lone strands stair-stepped.
OIT_DEPTH_MM = 4.4                 # the depth over which the blend's weight falls by e (it was 0.02 HH, the same 4.4 mm). Checked
                                   # 2026-12-07 against front-to-back compositing, as Cycles draws it: on the b17 updo's Blender
                                   # hairs the 5th hair from the front of a 0.58 mm pixel lies a median 2.6 mm deep (p25 1.0,
                                   # p75 5.7), so a hair layer is about 0.6 mm; each 80 um hair takes about 14% of what is left,
                                   # a fall of e every 0.6 / 0.15 = 4 mm. 0.3 mm (the d01 plan) would have shown only the front
                                   # hair, which real compositing does not (McGuire & Bavoil 2013, JCGT 2(2): the weight's depth
                                   # scale follows the scene's layer spacing).
SPLAT_PHASE = True                 # each child's samples at its own phase along its segments (see hair_samples)


ROOT_SHADE = (0.42, 11.0)           # John 2026-11-29: "shade properly so hair looks like it's rising from the roots". The root's
                                   # brightness against the length's, and the nodes over which it lifts (about 28 mm): the hair
                                   # comes up out of its own shadow. Was (0.75, 6)
SKY_OCC = (0.55, 0.35)             # the share of the fill that comes from above and is cut by the hair over it (the part's cleft
                                   # and the underside of the lift go dark, the crest of the lift stays lit), and its softness
STRAND_VAR = 0.14                  # each child's brightness varies by this share, so strands read as strands from root to tip
AO_DIRS = ((0.0, -0.15, 1.0), (0.7, -0.1, 0.7), (-0.7, -0.1, 0.7), (0.0, -0.7, 0.7), (0.0, 0.7, 0.7))
                                   # John 2026-11-30: "shading root line", "make the hair look like it's rising". The sky term is
                                   # the mean over these directions (an ambient-occlusion estimate), so the part's cleft is shaded
                                   # by the hair on both sides of it, not only by hair straight above it. Was one direction
AO_TEXEL = 5                       # the occlusion's texel in image pixels: wide enough to read the mass, not each lock
SHADOW_TEXEL = 4                   # the key light's shadow texel in image pixels. John 2026-11-30: "dark shading on some locks
                                   # make them too tubular": at 2 the shadow map resolved each lock as a lit rod with dark flanks.
                                   # Was 2
SHADOW_AREA = False                # True: a sample's shadow cover is its projected area over the texel's (deep_shadow). The updo
                                   # driver sets it (John 2026-12-07, "black lock"); the wavy renders keep the old count until
                                   # John has seen them with it
SHADOW_SOFT = 0.5                  # the key light's transmittance is raised to this power (an extinction of 0.3 per covered texel,
                                   # not 0.6): light hair scatters most light forward through a lock, so its far side is not black
CLEFT = (0.4, 0.03, 1.5)           # the roots beside the part: how much darker at the part, the half-width of that band (HH,
                                   # about 6.5 mm) and how far along the hair it reaches (in ROOT_SHADE lengths). The roots stand up
                                   # out of the part and shade each other; the solved roots lie flat, so the deep shadow misses it
SPEC_GAIN = 1.7                    # the fibre highlights' gain against the fill. John 2026-11-30 "keep iterating": the photo's
                                   # waves read by a bright band on each crest and a dark trough; ours were flat. Tested 1.0,
                                   # 2.0 and 1.8 against the photo's front locks (contrast.py); was 1.0
DIFF_FLOOR = 0.16                  # the fill's share that does not turn with the hair against the light (was 0.3: the troughs
                                   # stayed as light as the crests)
TOP_LAYER = None                   # per path: True for a layer that lies over the rest (the bangs); set by the driver
TOP_SHADE = (0.65, 1.10, 2)        # John 2026-11-30: "change the shading so the lifted bangs read as layered on top". The
                                   # bangs stand off the side hair but shaded with it as one mass, so nothing told them apart.
                                   # The top layer now casts its own shadow on the hair under it at full strength (the general
                                   # shadow is softened by SHADOW_SOFT and blurred over 4 px, which washed out this one), on a
                                   # fine texel (px), and is itself lifted by the second share: (shadow strength, lift, texel)
DYE = None                         # optional: DYE(child, along) -> (sigma_a per sample (N, 3), fill per sample (N, 3), linear):
                                   # a dyed groom's colour per point (hair_blonde.py, blonde_render.py), in place of CE, CP and
                                   # FILL_SRGB
LAYER_TINT = None                  # optional: per path, an RGB multiplier in 'clay' mode (the colour-coded layer pass:
                                   # top, inner, bangs each one flat colour, blonde_render.py --mode layers)
COLOUR_SHADOW = False              # light that reaches a point through other hairs has been filtered by them: each crossing
                                   # passes the fibre's own colour, so the shadowed light is tinted by the hair, not grey
                                   # (dual scattering's forward transmittance, Zinke et al. 2008, sect. 4; the colour per
                                   # crossing is the fibre's albedo, Chiang et al. 2016). As a power per channel of the
                                   # grey shadow: s_c = s ** (ln a_c / ln Y(a)), the same luminance, the hair's hue. Off by
                                   # default (the approved brunette renders); blonde_render.py turns it on
TRT_GAIN = 6.0                     # the TRT lobe's energy against Marschner's (1 - F0)^2 F0 exp(-4 sigma): a caustic boost, DRAFT
COLOUR_SHADOW_K = 1.0              # the share of the shadow's darkening that is tinted by the hair (1: all of it, as written above).
                                   # The Cycles bake of an 8-layer mat of 2000 traced fibres (curly-roots/blonde/swatch, Chiang
                                   # 2016 fibres, full multiple scattering) keeps its hue as it darkens: fitted on its responses,
                                   # the share is 0.1 at the shadow root and 0 on the lifted lengths (thick_waves/fit_tint.py).
                                   # The rest is light that comes back by short paths (Zinke 2008's backscatter) and occlusion,
                                   # which darken without tinting. Full tint turned the blonde's root red-brown (John
                                   # 2026-12-19). Kept at 1 by default so other threads' approved renders stay as they are
PART_SHADE = 0.45                  # the part's skin is in the shadow of the hair either side of it, not lit clay


def shade(P, T, along, view, mode, shadow, sky=None, child=None):
    """mode 'clay': Kajiya diffuse in grey, to judge the form; 'full': the fibre model with melanin colour."""
    L = unit(LIGHT)
    V = -view
    sin_i = T @ L; sin_r = T @ V
    th_i = np.arcsin(np.clip(sin_i, -1, 1)); th_r = np.arcsin(np.clip(sin_r, -1, 1))
    diff = np.sqrt(np.clip(1 - sin_i ** 2, 0, 1))
    if mode == 'clay':
        c = (0.2 + 0.7 * diff * shadow ** MS_SOFT)[:, None] * np.array([0.78, 0.76, 0.74])
        return c
    th_h = 0.5 * (th_i + th_r)
    b = BETA_M
    v0 = (0.726 * b + 0.812 * b * b + 3.7 * b ** 20) ** 2
    s0 = math.sqrt(v0)
    a = math.radians(ALPHA_DEG)
    g = lambda x, s: np.exp(-0.5 * (x / s) ** 2) / (s * math.sqrt(2 * math.pi))
    M_R = g(th_h + 2 * a, s0)
    M_TT = g(th_h - a, 0.5 * s0)
    M_TRT = g(th_h - 4 * a, 2 * s0)
    # azimuth: the angle between the light and the view, in the plane across the hair
    Lp = unit(L - (T * sin_i[:, None])); Vp = unit(V - (T * sin_r[:, None]))
    cphi = np.clip((Lp * Vp).sum(1), -1, 1)
    phi = np.arccos(cphi)
    N_R = 0.25 * np.cos(0.5 * phi).clip(0)
    N_TT = np.exp(-0.5 * ((np.pi - phi) / 0.35) ** 2) * 0.6
    N_TRT = 0.15 + 0.1 * np.cos(phi)
    sig = CE * EU_SIG + CP * PHEO_SIG
    dye = DYE(child, along) if (DYE is not None and child is not None) else None     # (per sample: absorption, fill)
    if dye is not None:
        sig = dye[0]
    A_R = F0
    A_TT = (1 - F0) ** 2 * np.exp(-2 * sig)
    A_TRT = (1 - F0) ** 2 * F0 * np.exp(-4 * sig) * TRT_GAIN   # (the TRT glints' energy: caustic boost, DRAFT)
    spec = (M_R * N_R * A_R)[:, None] * np.ones(3) + (M_TT * N_TT)[:, None] * A_TT + (M_TRT * N_TRT)[:, None] * A_TRT
    fill = dye[1] if dye is not None else (np.array(FILL_SRGB) / 255.0) ** 2.2 * 1.0           # multiple scattering through the hair mass: the creator's
                                                               # tone, lifted so the lit side reaches it (DRAFT)
    ms = shadow ** MS_SOFT
    if COLOUR_SHADOW:
        # the colour per crossing is the fibre's forward scattering (Zinke's a_f), not its apparent colour: forward,
        # light leaves by the TT lobe, (1 - F0)^2 exp(-2 sigma), and the forward half of R, F0 / 2 (MJC03). Round 3 used
        # the apparent colour (Chiang's c) and over-tinted the hair in shadow (chroma 24 against 14-18 in the photo,
        # John 2026-12-03 "rose pink"; render_swatch.py)
        sg = np.maximum(np.broadcast_to(sig, (len(diff), 3)), 0)
        alb = np.clip(F0 / 2 + (1 - F0) ** 2 * np.exp(-2 * sg), 1e-4, 0.999)
        Ya = np.clip(alb @ np.array([0.2126, 0.7152, 0.0722]), 1e-4, 0.999)
        gam = np.log(alb) / np.log(Ya)[:, None]
        gam = 1 + COLOUR_SHADOW_K * (gam - 1)
        ms = np.maximum(ms, 1e-6)[:, None] ** gam
    else:
        ms = ms[:, None]
    t_ = np.clip(along / ROOT_SHADE[1], 0, 1)
    root_dark = ROOT_SHADE[0] + (1 - ROOT_SHADE[0]) * t_ * t_ * (3 - 2 * t_)   # roots darkest (hair-part-roots-research.md), eased
    skyc = None
    if sky is not None:
        so = 1 - SKY_OCC[0] + SKY_OCC[0] * sky ** SKY_OCC[1]
        if COLOUR_SHADOW:
            skyc = np.maximum(so, 1e-6)[:, None] ** gam / so[:, None]     # (the same tint on the ambient's occlusion)
        root_dark = root_dark * so
    if child is not None:
        root_dark = root_dark * (1 + STRAND_VAR * (((child * 0.6180339887) % 1.0) * 2 - 1))
    c = (SPEC_GAIN * spec * (5.0 / np.maximum(np.cos(th_i), 0.2) * np.cos(th_i))[:, None] * shadow[:, None]
         + fill * (DIFF_FLOOR + (1 - DIFF_FLOOR) * diff[:, None] * ms) * (1 if skyc is None else skyc)) * root_dark[:, None]
    return np.clip(c, 0, 4)


def deep_shadow_ranked(P, cv_light_px, hairs_per_child, light=None):
    """The old shadow (DOM False): points binned in the light's view, ranked by depth; the light reaching a point falls by
    the coverage of each sample in front of it in the same texel. A strand's samples fall in and out of texels, and every
    neighbour's sample in the bin counts as in front by rank, so it shaded a woven checker into the mass."""
    L = unit(LIGHT if light is None else light)
    up = np.array([0, 0, 1.0]) if abs(L[2]) < 0.95 else np.array([0, 1.0, 0]); r = unit(np.cross(up, L)); u2 = np.cross(L, r)
    i = np.floor((P @ r) / cv_light_px).astype(np.int64)
    j = np.floor((P @ u2) / cv_light_px).astype(np.int64)
    z = -(P @ L)                                   # smaller: nearer the light
    key = (i - i.min()) * (j.max() - j.min() + 1) + (j - j.min())
    o = np.lexsort((z, key))
    ks = key[o]
    start = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]
    rank = np.arange(len(o)) - np.repeat(start, np.diff(np.r_[start, len(o)]))
    cover = np.asarray(hairs_per_child, float) * np.ones(len(P)) * 80e-6 / (cv_light_px * SF.HH_MM / 1000)
    # (share of a light texel one sample blocks; each sample stands for one pixel-length of hair) summed over the
    # samples nearer the light in the same texel
    cs = np.cumsum(cover[o])
    before = cs - cover[o] - np.repeat(np.r_[0, cs][start] , np.diff(np.r_[start, len(o)]))
    acc = np.empty(len(o)); acc[o] = before
    return np.exp(-acc * 0.6)


DOM = True                         # John 2026-12-07 "handle strands better": the zoomed mass showed a woven checker, and with
                                   # the key light's shadow off it went (tested on a crop: STRAND_VAR off did nothing). The cause
                                   # was the ranked shadow above. Deep opacity maps (Yuksel & Keyser 2008, "Deep Opacity Maps",
                                   # Computer Graphics Forum 27(2)) fix it: each light texel starts its layers at the first hair
                                   # it meets, the hair's opacity is summed into depth layers, and a point reads the summed
                                   # opacity in front of it interpolated across the texels (bilinear) and within its layer
                                   # (linear), so the shadow is smooth across the strands and along them.
DOM_LAYERS_MM = (0.0, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0)   # layer edges from the first hair (DRAFT; the paper uses a few
                                   # layers growing in size; 1 mm at the front so a strand does not shadow its own neighbours)


def deep_shadow(P, cv_light_px, hairs_per_child, light=None, seg=None):
    """How much hair lies between each point and the light, as a deep opacity map (DOM) or the old ranked bins.
    seg (with SHADOW_AREA): each sample's segment as a vector in HH, so that its cover is its projected area."""
    if not DOM:
        return deep_shadow_ranked(P, cv_light_px, hairs_per_child, light)
    L = unit(LIGHT if light is None else light)
    up = np.array([0, 0, 1.0]) if abs(L[2]) < 0.95 else np.array([0, 1.0, 0]); r = unit(np.cross(up, L)); u2 = np.cross(L, r)
    u = (P @ r) / cv_light_px - 0.5; v = (P @ u2) / cv_light_px - 0.5
    i0 = np.floor(u).astype(np.int64); j0 = np.floor(v).astype(np.int64); fu = u - i0; fv = v - j0
    i0 -= i0.min(); j0 -= j0.min(); nj = int(j0.max()) + 2
    z = -(P @ L)                                   # smaller: nearer the light
    cover = np.asarray(hairs_per_child, float) * np.ones(len(P)) * 80e-6 / (cv_light_px * SF.HH_MM / 1000)
    if SHADOW_AREA and seg is not None:
        # Beer-Lambert in a deep opacity map [YUKSEL08]: a sample's optical depth in a texel is the area its fibres cover
        # there, fibre width x the segment's length across the light, over the texel's area. The line above counts every
        # sample as one texel long, but samples come one per image pixel and a texel is SHADOW_TEXEL (AO_TEXEL) pixels:
        # it counted each fibre 4 to 5 times over, and a few loose hairs over a lock cast a near-black shadow on it.
        sl = np.linalg.norm(seg - np.outer(seg @ L, L), axis=1)
        cover = cover * sl / cv_light_px
    corners = ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)), (0, 1, (1 - fu) * fv), (1, 1, fu * fv))
    keys = [(i0 + di) * nj + (j0 + dj) for di, dj, _ in corners]
    allk = np.concatenate(keys); uk, inv = np.unique(allk, return_inverse=True)
    z0 = np.full(len(uk), np.inf); np.minimum.at(z0, inv, np.tile(z, 4))
    edges = np.asarray(DOM_LAYERS_MM) / SF.HH_MM; nl = len(edges)
    lay = np.zeros((len(uk), nl + 1))             # opacity in each layer (the last: past the deepest edge)
    for c, (di, dj, w) in enumerate(corners):
        t = inv[c * len(P):(c + 1) * len(P)]
        k = np.searchsorted(edges, z - z0[t], side='right')          # 1..nl: between edges k-1 and k (nl: past the last)
        np.add.at(lay, (t, k), cover * w)
    cum = np.cumsum(lay, axis=1)                  # cum[:, k]: opacity up to the end of layer k
    acc = np.zeros(len(P))
    for c, (di, dj, w) in enumerate(corners):
        t = inv[c * len(P):(c + 1) * len(P)]
        d = z - z0[t]
        k = np.clip(np.searchsorted(edges, d, side='right'), 1, nl)
        lo = edges[k - 1]; hi = np.where(k < nl, edges[np.minimum(k, nl - 1)], lo + edges[-1])
        f = np.clip((d - lo) / np.maximum(hi - lo, 1e-9), 0, 1)
        before = cum[t, k - 1]; inside = lay[t, k]
        acc += w * (before + f * inside)
    return np.exp(-acc * 0.6)


def render_hair(cv, paths, mode, backdrop, zb, hairs_per_child, return_cov=False):
    P, T, along, child, slen = hair_samples(paths, cv.px, with_len=True)
    hairs_per_child = np.asarray(hairs_per_child, float) * np.ones(len(paths))
    i, j, z, ok = cv.project(P)
    vis = ok.copy()
    vis[ok] = z[ok] < zb[j[ok], i[ok]] + 0.004
    P, T, along, i, j, z, child, slen = P[vis], T[vis], along[vis], i[vis], j[vis], z[vis], child[vis], slen[vis]
    hpc = hairs_per_child[child]
    seg = T * (slen * cv.px)[:, None] if SHADOW_AREA else None
    sh = deep_shadow(P, cv.px * SHADOW_TEXEL, hpc, seg=seg) ** SHADOW_SOFT
    sky = np.mean([deep_shadow(P, cv.px * AO_TEXEL, hpc, light=np.array(d), seg=seg) for d in AO_DIRS], axis=0)
    c = shade(P, T, along, cv.fwd, mode, sh, sky=sky, child=child)
    if mode == 'clay' and LAYER_TINT is not None:
        c = c * np.asarray(LAYER_TINT, float)[child]
    if TOP_LAYER is not None and mode == 'full' and TOP_SHADE[0] > 0:
        top = np.asarray(TOP_LAYER, bool)[child]
        if top.any():
            cast = deep_shadow(P, cv.px * TOP_SHADE[2], hpc * top)            # (only the top layer covers: its shadow alone)
            c = c * np.where(top, TOP_SHADE[1], 1.0 - TOP_SHADE[0] * (1.0 - cast))[:, None]
    if SCALP_F is not None and CLEFT[0] > 0:
        tz = SCALP_F['landmarks']['trichion'][2]
        u = np.clip(along / (ROOT_SHADE[1] * CLEFT[2]), 0, 1)
        near = (P[:, 2] > tz - 0.01) & (P[:, 1] < 0.25)
        c = c * (1 - CLEFT[0] * near * np.exp(-(P[:, 0] / CLEFT[1]) ** 2) * (1 - u * u * (3 - 2 * u)))[:, None]
    # coverage of a pixel by one child's sample: hairs_per_child fibres 80 um wide over a pixel's width
    a1 = 1 - (1 - min(1.0, 80e-6 / (cv.px * SF.HH_MM / 1000))) ** hpc
    if SPLAT:
        # the sample's footprint: its centre's place in the image, spread over the 2 x 2 pixels round it by a tent; its
        # optical depth is its own length in pixels times the coverage of a pixel-long piece (Beer: depths add)
        u = (P @ cv.right - cv.box[0]) / cv.px - 0.5; v = (cv.box[3] - P @ cv.up) / cv.px - 0.5
        i0 = np.floor(u).astype(int); j0 = np.floor(v).astype(int); fu = u - i0; fv = v - j0
        I = np.concatenate([i0, i0 + 1, i0, i0 + 1]); J = np.concatenate([j0, j0, j0 + 1, j0 + 1])
        bw = np.concatenate([(1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv])
        n = len(P); src = np.tile(np.arange(n), 4)
        keep = (I >= 0) & (I < cv.W) & (J >= 0) & (J < cv.H) & (bw > 1e-4)
        I, J, bw, src = I[keep], J[keep], bw[keep], src[keep]
        tau = -np.log(np.maximum(1 - a1[src], 1e-6)) * slen[src] * bw         # this sample's optical depth in this pixel
        zz = z[src]
    else:
        I, J, src, zz = i, j, np.arange(len(P)), z
        tau = -np.log(np.maximum(1 - a1, 1e-6)) * np.ones(len(P))
    zmin = np.full((cv.H, cv.W), np.inf)
    np.minimum.at(zmin, (J, I), zz)
    w = np.exp(-(zz - zmin[J, I]) / (OIT_DEPTH_MM / SF.HH_MM)) * (1 - np.exp(-tau))   # weighted blended OIT (McGuire 2013)
    acc = np.zeros((cv.H, cv.W, 3)); wsum = np.zeros((cv.H, cv.W)); logT = np.zeros((cv.H, cv.W))
    for k in range(3):
        np.add.at(acc[..., k], (J, I), c[src, k] * w)
    np.add.at(wsum, (J, I), w)
    np.add.at(logT, (J, I), -tau)
    Tr = np.exp(logT)[..., None]
    avg = acc / np.maximum(wsum, 1e-12)[..., None]
    img = backdrop * Tr + avg * (1 - Tr)
    if return_cov:
        return img, 1 - Tr[..., 0]
    return img


def to_srgb(img):
    img = np.clip(img, 0, 1)
    return np.where(img <= 0.0031308, 12.92 * img, 1.055 * img ** (1 / 2.4) - 0.055)


def contours(paths, out_png, out_json):
    """Section cuts of the hair mass at several heights (outer radius by angle round the body's axis, with the smooth
    ring fitted to each), and the front and side silhouettes. Flags a section that is too round (a shell, not hair) or
    has a step (a ledge), and a silhouette that jumps between rows."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    P = paths.reshape(-1, 3); P = P[~np.isnan(P[:, 0])]
    th = np.arctan2(P[:, 0] - SF.AXIS[0], -(P[:, 1] - SF.AXIS[1]))
    r = np.hypot(P[:, 0] - SF.AXIS[0], P[:, 1] - SF.AXIS[1])
    heights = [0.95, 0.8, 0.6, 0.4, 0.1, -0.3, -0.7, -1.1, -1.35]
    nb = 72
    fig = plt.figure(figsize=(20, 9), dpi=100)
    rep = {'sections': []}
    for k, zc in enumerate(heights):
        m = np.abs(P[:, 2] - zc) < 0.012
        ax = fig.add_subplot(2, 7, k + 1, projection='polar')
        if m.sum() < 50:
            ax.set_title('z %.2f: empty' % zc); continue
        b = ((th[m] + np.pi) / (2 * np.pi) * nb).astype(int) % nb
        rmax = np.full(nb, np.nan)
        for q in range(nb):
            s = r[m][b == q]
            if len(s):
                rmax[q] = np.percentile(s, 98)
        a = np.linspace(-np.pi, np.pi, nb, endpoint=False) + np.pi / nb
        ok = ~np.isnan(rmax)
        # the smooth ring: the first 4 Fourier terms of the outline
        A = np.c_[np.ones(ok.sum()), *[f(n * a[ok]) for n in range(1, 5) for f in (np.cos, np.sin)]]
        cfit, *_ = np.linalg.lstsq(A, rmax[ok], rcond=None)
        ring = A @ cfit
        dev = rmax[ok] - ring
        jumps = np.abs(np.diff(rmax[ok]))
        ax.scatter(-a[ok] + np.pi / 2, rmax[ok], s=6, c='#5a3020')
        ax.plot(-a[ok] + np.pi / 2, ring, c='#2b6cb0', lw=0.8)
        ax.set_title('z %.2f' % zc, fontsize=9); ax.set_yticklabels([])
        roundness = float(np.std(rmax[ok]) / np.mean(rmax[ok]))
        rep['sections'].append(dict(z=zc, coverage=round(float(ok.mean()), 2), mean_r=round(float(rmax[ok].mean()), 3),
                                    roundness=round(roundness, 3), dev_rms_mm=round(float(np.sqrt((dev ** 2).mean())) * SF.HH_MM, 1),
                                    max_step_mm=round(float(jumps.max()) * SF.HH_MM, 1) if len(jumps) else None))
    for col, (nm, ax_i) in enumerate((('front silhouette', 0), ('side silhouette', 1))):
        ax = fig.add_subplot(2, 7, 13 + col if col == 0 else 14)
        zs = np.arange(-1.5, 1.05, 0.02)
        lo, hi = [], []
        for zc in zs:
            m = np.abs(P[:, 2] - zc) < 0.01
            if m.sum() > 20:
                q = P[m, ax_i]; lo.append(np.percentile(q, 1)); hi.append(np.percentile(q, 99))
            else:
                lo.append(np.nan); hi.append(np.nan)
        lo, hi = np.array(lo), np.array(hi)
        ax.plot(lo, zs, c='#5a3020'); ax.plot(hi, zs, c='#5a3020'); ax.set_aspect('equal'); ax.set_title(nm, fontsize=9)
        step = np.nanmax(np.abs(np.diff(np.r_[lo, hi].reshape(2, -1), axis=1)))
        rep[nm.replace(' ', '_') + '_max_row_step_mm'] = round(float(step) * SF.HH_MM, 1)
    fig.suptitle('Contour sheet: sections (outer 98th percentile radius by angle, front at the top) with the fitted '
                 'smooth ring, and silhouettes')
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)
    json.dump(rep, open(out_json, 'w'), indent=1)
    return rep


def main():
    import gzip
    a = sys.argv[1:]
    if '--edge-mm' in a:                   # a style's hairline transition (John 2026-12-13, pulled-back styles: a dense edge
        SF.TRANSITION = float(a[a.index('--edge-mm') + 1]) * SF.MM      # like the photo's, 2 mm; default [W25] 20 mm)
        i = a.index('--edge-mm'); a = a[:i] + a[i + 2:]
    head, gdir, out = a[0], a[1], a[2]
    nch = int(a[a.index('--children') + 1]) if '--children' in a else 24000
    size = int(a[a.index('--size') + 1]) if '--size' in a else 900
    os.makedirs(out, exist_ok=True)
    global HEAD_CLOUD, FILL_SRGB, CE, CP
    if '--tone' in a:                      # the character's hairTone in the creator, e.g. 36251c (the Warden)
        h = a[a.index('--tone') + 1].lstrip('#')
        FILL_SRGB = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    global SKIN_SRGB
    if '--skin' in a:                      # the character's skinTone in the creator, e.g. efcfb9 (the Warden)
        h = a[a.index('--skin') + 1].lstrip('#')
        SKIN_SRGB = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    if '--melanin' in a:                   # eumelanin, pheomelanin [PBR4], e.g. 2.4,0.4 for a dark brown
        CE, CP = (float(v) for v in a[a.index('--melanin') + 1].split(','))
    HEAD_CLOUD = SF.load_head(head)
    surf = SF.Surface(HEAD_CLOUD)
    F = SF.build(surf)
    global SCALP_F
    SCALP_F = F
    body = MQ.body_table()
    Gm = dict(np.load(os.path.join(gdir, 'groom.npz')))
    paths, share = grow_children(F, Gm, nch)
    total = float(Gm['total']) if 'total' in Gm else float(Gm['n_hairs'].sum())
    hpc = total * share                    # hairs each child carries
    np.savez_compressed(os.path.join(out, 'children.npz'), paths=paths.astype(np.float32))
    from PIL import Image
    rep = {'children': nch, 'hairs_per_child': round(float(hpc.mean()), 2),
           'hairs_per_child_front': round(float(hpc.min()), 2)}
    for mode in ('clay', 'full'):
        row = []
        for az in (0, 45, 90, 135, 180):
            cv = Canvas(size, az)
            bg, zb = clay_backdrop(cv, surf, body, mode)
            img = render_hair(cv, paths, mode, bg, zb, hpc)
            row.append((to_srgb(img) * 255).astype(np.uint8))
        Image.fromarray(np.concatenate(row, 1)).save(os.path.join(out, 'turn-%s.png' % mode))
    # close-ups: the parting and front hairline from above-front, the side over the ear
    for name, az, box in (('closeup-part', 0, (-0.35, 0.35, 0.55, 1.08)), ('closeup-ear', 90, (-0.45, 0.45, 0.2, 1.08)),
                          ('closeup-back', 180, (-0.55, 0.55, -0.6, 1.08))):
        imgs = []
        for mode in ('clay', 'full'):
            cv = Canvas(size, az, box)
            bg, zb = clay_backdrop(cv, surf, body, mode)
            imgs.append((to_srgb(render_hair(cv, paths, mode, bg, zb, hpc)) * 255).astype(np.uint8))
        Image.fromarray(np.concatenate(imgs, 1)).save(os.path.join(out, name + '.png'))
    rep['contours'] = contours(paths, os.path.join(out, 'contours.png'), os.path.join(out, 'contours.json'))
    json.dump(rep, open(os.path.join(out, 'render.json'), 'w'), indent=1)
    print(json.dumps(rep))


if __name__ == '__main__':
    main()
