"""Curtain bangs with long face-framing layers: the guide curves, from a fresh head (no updo underneath).

    python3 blender/hair/curtain/guides.py HEADMESH.json.gz BODY.npz REF.measure.json OUT_DIR [--cache DIR]

HEADMESH: the Face Creator's skin as a mesh (tools/hair/updo3d/head_mesh_export.cjs, the Warden sculpt base).
BODY: an npz with body_v (metres) and body_f, the mannequin (the updo's saved guides carry it).
REF: the reference photo measured with refmeasure (tools/refmeasure, PR #89).

Writes OUT/guides.npz in metres (1 HH = 0.219 m), z up, face toward -y, x to her left:
  guides (g, n, 3) NaN padded, part (g,) int design part (PARTS), side (g,) -1 her right / +1 her left / 0,
  roots (g, 3), head_v/head_f, body_v/body_f.

Every number is flagged: SOURCED (a cited measurement), REF (measured on John's reference photo), CALIBRATED,
EXPERIMENTAL (a first setting, to be judged on renders), STYLE.

The guides are the centre lines of the big clumps (docs/hair/blender-hair-tools.md, "the workflow that works"):
the styling (lift, sweep, fall, flick) is drawn into their own shape; Blender interpolates and clumps the hair
between them. Styled hair (bangs, face frame) is combed, not solved (CLAUDE.md, hair grooms 2); the long body hair is
hung as inextensible ropes under gravity on the head and body, then cut to the measured layers.

Stages, each cached on its own inputs (tools/hair/stage_cache.py): collider (head and body maps), scalp (roots), and
one stage for each guide set.
"""
import gzip
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'hair')); sys.path.insert(0, HERE)
import stage_cache as SC      # noqa: E402

M_PER_HH = 0.219              # SOURCED: the creator's NOSE_LIFE.head_h, 219 mm (scalp_field.HH_MM)
MM = 1.0 / 219.0              # one millimetre in head heights
SEED = 20261208

PARTS = ['bang', 'frame', 'front', 'back']          # design parts, each its own colour in the guide pass

# ---- the head's landmarks on the sculpt, measured from its midline profile (this file's measure_head) ----------------
# Trichion: tr-n 66.93 mm (Karaca Saygili 2016, 100 women; ranger-foundations.md 1). SOURCED. Nasion found on the
# sculpt as the deepest point of the midline profile between brow and nose, z 0.55 HH.
TR_N_MM = 66.93
NAPE_Z = 0.30                 # nape hairline, ranger-foundations.md 1. EXPERIMENTAL there, kept
# h71: the scalp sampler dropped every face turned more than 20 deg below horizontal (normal z < -0.35), meant for the
# underside of the jaw. Under the occiput the back of the head turns under toward the neck, so it also dropped all the
# scalp from the occiput down to the nape hairline (NAPE_Z, 66 mm): at x 35 mm no root below z 110, and no hair grew
# from the nape at all; the hair hung from the occiput 40 to 70 mm off the neck. Behind NAPE_BACK_Y (the back half of
# the head, where the jaw is not) the turned-under scalp now keeps its roots down to the nape hairline.
NAPE_BACK_Y = 0.10
# Hairline by azimuth (deg from the face's front) as z above the trichion, then absolute at the sides. A woman's
# frontal hairline is round, with no recession corners (Wu 2025, PMC12319885: the temporal point lies on the line from
# the lateral canthus up; the temporal peak sits in front of the ear). EXPERIMENTAL in its in-between values.
HAIRLINE = [(0, 0.0), (30, -0.012), (48, -0.06), (62, -0.15), (78, -0.30), (88, -0.24), (100, -0.25), (125, -0.36),
            (150, -0.48), (180, None)]           # None: the nape, NAPE_Z

# ---- the reference, mapped onto the head --------------------------------------------------------------------------
# The photo's mannequin has a face but no features. Vertical map: its two clear landmarks on the face, the hairline at
# the part (bang_apex) and the chin, onto the sculpt's trichion and menton (z 0). Horizontal: the face width at the
# mouth (face_w) onto the sculpt's front-view width at the same height. Both give 1.17 to 1.22 HH per photo H; the
# vertical value is used for both so shapes keep their angles. REF.
# Bang section: a triangle from the part, 2 in (51 mm) behind the hairline, down to the outer brow arches (the usual
# curtain-bang section: Matrix, Redken education "curtain bang sectioning": apex 1.5 to 2.5 in back on the part,
# corners at the high point of the brow). SOURCED (salon practice), apex depth STYLE inside the range.
BANG_APEX_MM = 51.0
BANG_CORNER_X = 0.20          # HH from the midline: the outer brow arch on the sculpt (brow ends at x 0.2). measured
BANG_N = 7                    # angular bins per side, two guides each (14 a side) (a lock: 5; a styled island 20 to 30, the updo doc); EXPERIMENTAL
BANG_LIFT_MM = 9.0            # root lift off the scalp: the round brush's lift at the part (updo b52 used 27.5 mm for
                              # a lifted updo front; curtain bangs are blow-dried flatter, 10 to 15 mm). EXPERIMENTAL
BANG_GAP_MM = (7.0, 3.0)      # clearance off the forehead at the hairline and at the tip. EXPERIMENTAL
FLICK_MM = 18.0               # the end turned away from the face over its last 18 mm (round-brush flick). EXPERIMENTAL

# ---- the lift (John on g01, "draw the curves properly with the lift") --------------------------------------------------
# The hair's outer shell over the skull, by height: REF. On the photo (hairline-to-chin matched) the hair's top stands
# 0.16 HH (35 mm) over the sculpt's vertex and 11 mm off the skull's side at the hairline's height; less a wig cap's
# 3 to 5 mm, the shell is 30 mm at the vertex. Below the temple the long hair's own layer clearance takes over.
SHELL_Z = [0.55, 0.85, 1.00, 1.06]
SHELL_MM = [6.0, 11.0, 24.0, 30.0]
# Root lift as a blow-dry elevation: on-base (90 deg) gives full volume, half off-base (45) medium (Pivot Point
# Fundamentals, blow-dry and roller placement; the same elevations are taught for round-brush root lift). SOURCED.
# Curtain bangs are dried up off the base and then forward: 70 deg. The crown's 30 mm needs on-base drying: 60 deg
# over the top (z > 0.95), the natural exit angle (exit_dir) elsewhere. Values inside the sourced range: STYLE.
BANG_EXIT_DEG = 70.0
CROWN_EXIT_DEG = 60.0
BANG_CREST_MM = 13.0          # the bang's crest over the hairline: the shell's 11 mm there plus the bang's own lift
ARC_N = 12                    # points on a root arc

FRAME_N = 7                   # face-frame layer guides per side. EXPERIMENTAL
FRONT_N = 26                  # long front hair per side (falls in front of the shoulder). EXPERIMENTAL
BACK_N = 60                   # long back hair. EXPERIMENTAL
SEG = 0.02                    # rope segment, 4.4 mm
LAYER_MM = (5.0, 16.0)        # clearance of the long hair off head and body, inner root to outer root (the hair's own
                              # bulk under it; ranger-foundations.md 5 measured 8.3 mm over the back). CALIBRATED there
FLARE_EXTRA = 0.27            # HH: the hair's stand-off from the skull at the cheek line. REF: hair_out 0.53 H = 0.64 HH
                              # from the midline against the skull's 0.30 there, less the layer clearance. CALIBRATED
TIP_LEN = 0.10                # HH: length of the flick on the long layers' ends (22 mm). EXPERIMENTAL


def load_head(path):
    d = json.load(gzip.open(path))
    out = []
    for o in d['parts']:
        P = np.array(o['p'], float).reshape(-1, 3); F = np.array(o['f'], int).reshape(-1, 3)
        out.append((P, F))
    return out                      # [skin, eye, eye, ear, ear]


def measure_head(skin):
    """Midline profile landmarks of the sculpt (HH): menton, subnasale, nasion, vertex."""
    P = skin[0]
    mid = P[np.abs(P[:, 0]) < 0.006]
    zs = np.arange(0.3, 0.75, 0.005)
    fy = np.array([mid[np.abs(mid[:, 2] - z) < 0.004][:, 1].min() for z in zs])
    tip = zs[np.argmin(fy)]
    up = zs > tip + 0.05
    nasion = float(zs[up][np.argmax(fy[up][:30])])     # deepest (least forward) point above the nose tip
    return dict(menton=0.0, nasion=nasion, vertex=float(P[:, 2].max()), trichion=nasion + TR_N_MM * MM)


# ---- colliders: the head as a radius by direction about a centre, the body as radius by angle in slices -------------
HC = np.array([0.0, 0.0, 0.62])


def head_map(parts, nlat=180, nlon=360):
    P = np.concatenate([parts[0][0], parts[3][0], parts[4][0]])
    d = P - HC; r = np.linalg.norm(d, axis=1)
    lat = np.arcsin(np.clip(d[:, 2] / r, -1, 1)); lon = np.arctan2(d[:, 0], -d[:, 1])
    i = np.clip(((lat + np.pi / 2) / np.pi * nlat).astype(int), 0, nlat - 1); j = ((lon + np.pi) / (2 * np.pi) * nlon).astype(int) % nlon
    R = np.zeros((nlat, nlon)); np.maximum.at(R, (i, j), r)
    for _ in range(6):                    # fill empty bins from their neighbours
        e = R == 0
        if not e.any():
            break
        N = np.stack([np.roll(R, 1, 0), np.roll(R, -1, 0), np.roll(R, 1, 1), np.roll(R, -1, 1)])
        R[e] = N.max(0)[e]
    return R


def body_map(bv, nang=360):
    zs = np.unique(np.round(bv[:, 2], 5)); zs = zs[zs < 0.16]
    C = np.zeros((len(zs), 2)); R = np.zeros((len(zs), nang))
    for k, z in enumerate(zs):
        s = bv[np.abs(bv[:, 2] - z) < 1e-4]
        c = np.array([0.0, (s[:, 1].min() + s[:, 1].max()) / 2]); C[k] = c
        a = np.arctan2(s[:, 0] - c[0], -(s[:, 1] - c[1])); r = np.hypot(s[:, 0] - c[0], s[:, 1] - c[1])
        j = ((a + np.pi) / (2 * np.pi) * nang).astype(int) % nang
        np.maximum.at(R[k], j, r)
        for _ in range(8):
            e = R[k] == 0
            if not e.any():
                break
            R[k][e] = np.maximum(np.roll(R[k], 1), np.roll(R[k], -1))[e]
    return zs, C, R


class Collider:
    def __init__(self, hm, bm):
        self.R = hm; self.bz, self.bc, self.bR = bm

    def head_r(self, D):
        nlat, nlon = self.R.shape
        r = np.linalg.norm(D, axis=-1) + 1e-12
        lat = np.arcsin(np.clip(D[..., 2] / r, -1, 1)); lon = np.arctan2(D[..., 0], -D[..., 1])
        fi = (lat + np.pi / 2) / np.pi * nlat - 0.5; fj = (lon + np.pi) / (2 * np.pi) * nlon - 0.5
        i0 = np.clip(np.floor(fi).astype(int), 0, nlat - 2); ti = np.clip(fi - i0, 0, 1)
        j0 = np.floor(fj).astype(int); tj = fj - j0; j0 %= nlon; j1 = (j0 + 1) % nlon
        R = self.R
        return (R[i0, j0] * (1 - ti) * (1 - tj) + R[i0 + 1, j0] * ti * (1 - tj) + R[i0, j1] * (1 - ti) * tj + R[i0 + 1, j1] * ti * tj), r

    def push(self, P, clear):
        """P (..., 3) moved out of the head and body to `clear` (HH, broadcast)."""
        D = P - HC; Rh, r = self.head_r(D)
        inside = r < Rh + clear
        P = np.where(inside[..., None], HC + D / r[..., None] * (Rh + clear)[..., None] if np.ndim(clear) else HC + D / r[..., None] * (Rh + clear)[..., None], P)
        z = P[..., 2]
        m = z < self.bz[-1]
        if m.any():
            Q = P[m]; c = clear[m] if np.ndim(clear) else np.full(len(Q), clear)
            k = np.clip(np.searchsorted(self.bz, Q[:, 2]), 1, len(self.bz) - 1)
            t = np.clip((Q[:, 2] - self.bz[k - 1]) / (self.bz[k] - self.bz[k - 1]), 0, 1)
            cy = self.bc[k - 1, 1] * (1 - t) + self.bc[k, 1] * t
            dx, dy = Q[:, 0], Q[:, 1] - cy
            a = np.arctan2(dx, -dy); rr = np.hypot(dx, dy) + 1e-12
            nang = self.bR.shape[1]
            fj = (a + np.pi) / (2 * np.pi) * nang - 0.5; j0 = np.floor(fj).astype(int); tj = fj - j0; j0 %= nang; j1 = (j0 + 1) % nang
            Rb = (self.bR[k - 1, j0] * (1 - tj) + self.bR[k - 1, j1] * tj) * (1 - t) + (self.bR[k, j0] * (1 - tj) + self.bR[k, j1] * tj) * t
            ins = rr < Rb + c
            s = (Rb + c) / rr
            Q2 = Q.copy(); Q2[ins, 0] = dx[ins] * s[ins]; Q2[ins, 1] = cy[ins] + dy[ins] * s[ins]
            # h66 (John, h65's back view: "Outer most locks are falling out"). The body is stored as horizontal rings,
            # so its push was only ever sideways: a strand landing on top of the shoulder was shoved out to the ring's
            # edge (x 160 mm) and hung off the arm, the stretch above it pulled into a straight line out from the
            # head. A contact resolves along the shortest way out of the solid (closest-point projection; Bridson,
            # Fedkiw and Anderson 2002, Mueller et al. 2007 position-based dynamics), which on the shoulder's top is
            # up. So where rising by less than the sideways push clears the body, the point rises instead.
            if ins.any():
                side = (s[ins] - 1) * rr[ins]
                Qi = Q[ins]; ci = c[ins]; up = np.full(len(Qi), np.inf)
                for dzs in np.arange(1, 41) * 0.002 / 0.219:         # 2 mm steps up to 80 mm (HH units)
                    zz = Qi[:, 2] + dzs
                    kk = np.clip(np.searchsorted(self.bz, zz), 1, len(self.bz) - 1)
                    tt = np.clip((zz - self.bz[kk - 1]) / (self.bz[kk] - self.bz[kk - 1]), 0, 1)
                    cyy = self.bc[kk - 1, 1] * (1 - tt) + self.bc[kk, 1] * tt
                    ddx, ddy = Qi[:, 0], Qi[:, 1] - cyy
                    aa = np.arctan2(ddx, -ddy); r2 = np.hypot(ddx, ddy)
                    fj2 = (aa + np.pi) / (2 * np.pi) * nang - 0.5; j0b = np.floor(fj2).astype(int); tjb = fj2 - j0b; j0b %= nang; j1b = (j0b + 1) % nang
                    Rbb = (self.bR[kk - 1, j0b] * (1 - tjb) + self.bR[kk - 1, j1b] * tjb) * (1 - tt) + (self.bR[kk, j0b] * (1 - tjb) + self.bR[kk, j1b] * tjb) * tt
                    out = (r2 >= Rbb + ci) | (zz >= self.bz[-1])
                    up = np.where(np.isinf(up) & out, dzs, up)
                rise = up < side
                if rise.any():
                    Qn = Q2[ins]; Qn[rise] = Qi[rise]; Qn[rise, 2] = Qi[rise, 2] + up[rise]; Q2[ins] = Qn
            P = P.copy(); P[m] = Q2
        return P

    def surface(self, D):
        """The head's surface point in direction D from the centre."""
        Rh, r = self.head_r(D)
        return HC + D / r[..., None] * Rh[..., None]


# ---- scalp ----------------------------------------------------------------------------------------------------------
def azimuth(P):
    return np.degrees(np.arctan2(np.abs(P[..., 0]), -P[..., 1]))


def hairline_z(phi, tr):
    a = np.array([h[0] for h in HAIRLINE], float)
    v = np.array([tr + h[1] if h[1] is not None else NAPE_Z for h in HAIRLINE])
    return np.interp(phi, a, v)


def scalp(parts, col, tr, n=9000):
    """Roots: an even sample of the skin above the hairline (seeded), with normals."""
    import trimesh
    P, F = parts[0]
    m = trimesh.Trimesh(P, F, process=False)
    pts, fi = trimesh.sample.sample_surface_even(m, n * 4, seed=SEED)
    nrm = m.face_normals[fi]
    keep = (pts[:, 2] > hairline_z(azimuth(pts), tr)) & ((nrm[:, 2] > -0.35) | (pts[:, 1] > NAPE_BACK_Y))
    return pts[keep], nrm[keep]


# ---- curves ---------------------------------------------------------------------------------------------------------
def resample(C, step=SEG):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    q = np.arange(0, s[-1] + 1e-9, step)
    return np.stack([np.interp(q, s, C[:, k]) for k in range(3)], 1)


def catmull(Pc, n=12):
    """A Catmull-Rom spline through control points (centripetal enough at these spacings), n points per span."""
    Pc = np.asarray(Pc, float)
    G = np.r_[2 * Pc[:1] - Pc[1:2], Pc, 2 * Pc[-1:] - Pc[-2:-1]]
    out = []
    for i in range(1, len(G) - 2):
        p0, p1, p2, p3 = G[i - 1], G[i], G[i + 1], G[i + 2]
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(Pc[-1:])
    return np.concatenate(out)


def ramp(C, over=25 * MM):
    """0 at the root to 1 at `over` along the curve: the hair leaves the scalp at its exit angle and gains its
    clearance over the first 25 mm, instead of being pushed off the skin at the second point (a spike)."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    return np.clip(s / over, 0, 1) ** 2


def smooth_push(C, col, clear, it=12, fix=2):
    """Laplacian smoothing alternated with the collider push, root points held."""
    C = C.copy()
    for _ in range(it):
        C[fix:-1] = 0.5 * C[fix:-1] + 0.25 * (C[fix - 1:-2] + C[fix + 1:])
        C[fix:] = col.push(C[fix:], clear[fix:] if np.ndim(clear) else clear)
    return C


def front_point(col, x, z, gap):
    """The point `gap` in front of the head's surface at (x, z): a ray along +y from in front of the face, its first
    crossing into the head found on the radius map; past the head's outline, its side at that height."""
    ys = np.linspace(-0.75, 0.1, 341)
    P = np.stack([np.full_like(ys, x), ys, np.full_like(ys, z)], 1)
    Rh, r = col.head_r(P - HC)
    f = r - Rh
    hit = np.where((f[:-1] > 0) & (f[1:] <= 0))[0]
    if len(hit):
        k = hit[0]; t = f[k] / (f[k] - f[k + 1])
        best = P[k] + (P[k + 1] - P[k]) * t
        best[1] = min(best[1], -0.18)      # a face-framing point stays in front of the temple (the push moves it out)
    else:                                  # past the outline: the outermost front hit at that height, moved out to x
        best = None
        for xx in np.linspace(x, 0, 120)[1:]:
            P2 = P.copy(); P2[:, 0] = xx
            Rh, r = col.head_r(P2 - HC); f = r - Rh
            hit = np.where((f[:-1] > 0) & (f[1:] <= 0))[0]
            if len(hit):
                k = hit[0]; t = f[k] / (f[k] - f[k + 1]); b = P2[k] + (P2[k + 1] - P2[k]) * t
                if b[1] > -0.15:           # the ear or the head's side behind the face: not the face's outline
                    continue
                best = b; best[0] = x; break
        if best is None:                   # beside the head: its widest point at that height, moved out to x
            ang = np.radians(np.linspace(0, 180, 361))
            D = np.stack([np.sign(x) * np.sin(ang), -np.cos(ang), np.full_like(ang, z - HC[2])], 1)
            S = col.surface(D); best = S[np.argmax(np.abs(S[:, 0]))].copy(); best[0] = x
    D = best - HC; D[2] *= 0.3; D[0] *= 0.5
    return best + D / np.linalg.norm(D) * gap


def exit_dir(r0, n0, toward, tr):
    """The hair's exit from the follicle: tilted toward the combing direction, at the scalp's exit angle above the
    skin: 15 deg at the frontal hairline, 12.5 at the sides, 35 over the mid-scalp (Park 2023 citing Unger 2004;
    Wu 2025; ranger-foundations.md 2). SOURCED. Rising from the hairline to mid-scalp over 0.15 HH (33 mm). EXPERIMENTAL"""
    t = toward - n0 * np.dot(toward, n0); t /= np.linalg.norm(t) + 1e-12
    phi = float(azimuth(r0))
    a_edge = 15.0 if phi < 45 else 12.5
    above = np.clip((r0[2] - hairline_z(phi, tr)) / 0.15, 0, 1)
    a = math.radians(a_edge + (35.0 - a_edge) * above)
    return n0 * math.sin(a) + t * math.cos(a)


def shell_mm(z):
    return np.interp(z, SHELL_Z, SHELL_MM)


def tilt(n0, toward, deg):
    t = toward - n0 * np.dot(toward, n0); t /= np.linalg.norm(t) + 1e-12
    a = math.radians(deg)
    return n0 * math.sin(a) + t * math.cos(a)


def lift_arc(r0, e, land, t_land, n=ARC_N):
    """The root's lift drawn as one cubic: out of the follicle along e (the lifted exit), over, and down on to the
    shell at `land` along t_land. The handles are a third of the span each, so the arc is round and has no corner at
    either end (G1 at the root and at the landing)."""
    span = np.linalg.norm(land - r0)
    P1 = r0 + e * span * 0.45; P2 = land - t_land * span * 0.40
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * r0 + 3 * (1 - t) ** 2 * t * P1 + 3 * (1 - t) * t ** 2 * P2 + t ** 3 * land


def shell_landing(col, r0, comb, dist, T=None):
    """Where a lifted root comes down on the hair's shell: `dist` along the combing direction, at the shell's
    height there (or T), and the shell's tangent along the comb at that point."""
    t = comb - np.dot(comb, r0 - HC) / np.linalg.norm(r0 - HC) ** 2 * (r0 - HC); t /= np.linalg.norm(t) + 1e-12
    D = r0 + t * dist - HC
    S = col.surface(D)
    nL = D / np.linalg.norm(D)
    th = (shell_mm(S[2]) if T is None else T) * MM
    L = S + nL * th
    tL = comb - nL * np.dot(comb, nL); tL /= np.linalg.norm(tL) + 1e-12
    return L, tL


# ---- the reference --------------------------------------------------------------------------------------------------
def ref_map(sheet, head):
    """Photo units (H, plumb at hair_top) to the head: z from the hairline-chin span, x at the same scale."""
    L = sheet['landmarks']; u = sheet['unit']; H = abs(L[u['b']][1] - L[u['a']][1])
    yap, ych = L['bang_apex'][1], L['chin'][1]
    k = head['trichion'] / ((ych - yap) / H)               # HH per photo H
    x0 = L['chin'][0]
    def to(name):
        x, y = L[name]
        return np.array([(x - x0) / H * k, head['trichion'] - (y - yap) / H * k])
    return to, k


# ---- guide sets -----------------------------------------------------------------------------------------------------
def bang_guides(roots, nrm, col, head, to):
    """Curtain bangs. Roots in the triangle section; each guide lifts off the part, crosses the hairline and lies on
    the curtain: a sheet between the measured inner edge (photo bang_apex, bang_*_420, bang_*_492, bang_tip_*) and an
    outer edge at the temple and the face's side, ending in a flick away from the face."""
    tr = head['trichion']
    # section: a triangle in the top view, apex on the part BANG_APEX_MM behind the hairline, corners at the brow arches
    front_y = np.interp(tr, *zip(*sorted((p[2], p[1]) for p in roots[(np.abs(roots[:, 0]) < 0.01) & (roots[:, 1] < 0)])))
    apex_y = front_y + BANG_APEX_MM * MM * 0.85         # 51 mm along the scalp, 0.85 of it in plan at this slope
    inside = (roots[:, 1] < apex_y - (apex_y - front_y) * np.abs(roots[:, 0]) / BANG_CORNER_X) & (np.abs(roots[:, 0]) < BANG_CORNER_X) & (np.abs(roots[:, 0]) > 2 * MM)
    G, S, Rt = [], [], []
    for side in (-1, 1):
        idx = np.where(inside & (np.sign(roots[:, 0]) == side))[0]
        # BANG_N roots spread across the lock: by angle round the apex, from the part to the corner (sorted, so guides
        # never cross where they leave the part: updo b55/b56)
        R = roots[idx]
        ang = np.arctan2(np.abs(R[:, 0]), apex_y - R[:, 1])
        dist = np.hypot(R[:, 0], R[:, 1] - apex_y)
        # two rows: the back of the section (it lies on top, the longer hair) and the front by the hairline
        pick, row = [], []
        edges = np.linspace(ang.min(), ang.max(), BANG_N + 1)
        for b in range(BANG_N):
            w = np.where((ang >= edges[b]) & (ang <= edges[b + 1]))[0]
            if len(w) < 2:
                continue
            lo, hi = dist[w].min(), dist[w].max()
            for rr, q in ((1, 0.30), (0, 0.85)):
                pick.append(w[np.argmin(np.abs(dist[w] - (lo + q * (hi - lo))))]); row.append(rr)
        sel = idx[pick]; row = np.array(row)
        o = np.argsort(np.abs(roots[sel, 0]) + 0.3 * (roots[sel, 1] - apex_y) + 1e-3 * row)
        sel, row = sel[o], row[o]
        nb = len(sel)
        # the inner edge (both sides averaged in |x|; the photo's right bang hangs 0.07 H more closed, a styling accident)
        def edge(nm):
            a, b = to(nm + '_l'), to(nm + '_r')
            return np.array([(abs(a[0]) + abs(b[0])) / 2, (a[1] + b[1]) / 2])
        e420 = np.array([(abs(to('bang_l_420')[0]) + abs(to('bang_r_420')[0])) / 2, to('bang_l_420')[1]])
        e492 = np.array([(abs(to('bang_l_492')[0]) + abs(to('bang_r_492')[0])) / 2, to('bang_l_492')[1]])
        etip = np.array([(abs(to('bang_tip_l')[0]) + abs(to('bang_tip_r')[0])) / 2, (to('bang_tip_l')[1] + to('bang_tip_r')[1]) / 2])
        inner = [np.array([0.012, tr]), e420, e492, etip]
        # outer edge: the outermost bang hair lies over the temple and ends at the face's side, shorter (it is cut on
        # the same diagonal line from the inner tip: curtain bangs are cut on a slide from short at the centre to long at
        # the sides, then blended into the face frame). STYLE / EXPERIMENTAL
        # (kept in front of the temple: x no wider than the forehead's front, y forward of -0.18, see front_point)
        outer = [np.array([BANG_CORNER_X + 0.02, tr - 0.01]), np.array([0.28, tr - 0.17]), np.array([0.31, tr - 0.33]), np.array([0.34, etip[1] + 0.10])]
        uu = np.argsort(np.argsort(np.abs(roots[sel, 0]) + 0.5 * np.abs(roots[sel, 1] - apex_y)))
        for gi, ri in enumerate(sel):
            u = uu[gi] / max(nb - 1, 1)
            pts2 = [(1 - u) * a + u * b for a, b in zip(inner, outer)]
            r0, n0 = roots[ri], nrm[ri]
            gap0, gap1 = (BANG_GAP_MM[0] + 2.5 * row[gi]) * MM, (BANG_GAP_MM[1] + 1.5 * row[gi]) * MM   # the back row lies over the front
            # over the hairline: forward of the trichion, the hair's turn; never above the root (a guide must not climb
            # from its root, updo b51-b52), so the front row's guides go straight over and down
            zo = min(pts2[0][1] + 0.03, r0[2] - 0.012)
            over = front_point(col, side * max(pts2[0][0], abs(r0[0])), zo, gap0 + 4 * MM)
            over = front_point(col, side * max(pts2[0][0], abs(r0[0])), min(pts2[0][1] + 0.02, r0[2] - 0.008), BANG_CREST_MM * MM)
            rest = [over] + [front_point(col, side * x, z, gap0 + (gap1 - gap0) * (k + 1) / 3) for k, (x, z) in enumerate(pts2[1:])]
            tail = catmull(rest, 10)
            tO = tail[3] - tail[0]; tO /= np.linalg.norm(tO)
            e = tilt(n0, over - r0, BANG_EXIT_DEG)
            arc = lift_arc(r0, e, over, tO)
            cps = None
            C = resample(np.r_[arc[:-1], tail], 1 * MM * 2)
            # flick: the last FLICK_MM turned away from the face, outward and forward
            nf = int(FLICK_MM / 2)
            out = np.array([side * 1.0, -0.4, 0.25]); out /= np.linalg.norm(out)
            w = np.linspace(0, 1, nf) ** 2
            C[-nf:] += (w[:, None] * out[None]) * (FLICK_MM * MM * 0.6)
            na = int(np.linalg.norm(np.diff(arc, axis=0), axis=1).sum() / (2 * MM)) + 1    # the arc is held as drawn
            clear = np.r_[np.zeros(na), np.linspace(BANG_CREST_MM * MM, gap1, len(C) - na)]
            C = smooth_push(C, col, clear, it=10, fix=na)
            G.append(C); S.append(side); Rt.append(r0)
    return G, S, Rt


def hang(Pinit, col, clear, fix=2, it=400, bias=None, flare=None, shell=False):
    """Ropes (G, N, 3) under gravity, inextensible, pushed out of head and body; the first `fix` points held.
    bias: (G, 3) a weak pull per rope (combing direction), added to gravity."""
    P = Pinit.copy(); Pp = P.copy()
    g = np.array([0, 0, -1.0]) * 2e-4
    L = np.linalg.norm(np.diff(Pinit, axis=1), axis=2)
    for k in range(it):
        V = (P - Pp) * 0.96; Pp = P.copy()
        acc = g[None, None] + (bias[:, None] * 2e-4 if bias is not None else 0)
        P[:, fix:] += V[:, fix:] + acc
        j = np.arange(P.shape[1] - 1)
        fa = ((j >= fix) & (j + 1 >= fix)).astype(float)                 # both ends free: half each
        fb = np.where(j + 1 < fix, 0.0, np.where(j >= fix, 1.0, 2.0))     # first end held: the second takes it all
        for _ in range(4):
            d = P[:, 1:] - P[:, :-1]; l = np.linalg.norm(d, axis=2) + 1e-12
            corr = d * (0.5 * (l - L) / l)[..., None]
            P[:, :-1] += corr * fa[None, :, None]
            P[:, 1:] -= corr * fb[None, :, None]
        c = clear if flare is None else clear + flare[:, None] * bump(P[..., 2])
        if shell:                          # on the head the hair lies on its lifted shell (SHELL_MM), not on the skin
            c = np.maximum(c, shell_mm(P[..., 2]) * MM * (P[..., 2] > SHELL_Z[0]))
        P = col.push(P, c)
        P[:, :fix] = Pinit[:, :fix]
    return P


def bump(z):
    """The flare's height profile: full from the cheekbone to the mouth (z 0.30 to 0.55, the photo's widest band
    hair_out at photo y 0.70 H = z 0.36), none at the chin and at the hairline; REF: at the brow (z 0.63) the photo's
    hair stands 0.13 HH off the skull, at the cheek 0.34, so the rise is faster than linear (power 1.5)."""
    return np.clip(np.minimum((z - 0.0) / 0.36, (0.85 - z) / 0.49), 0, 1) ** 1.5


def long_guides(roots, nrm, col, head, to, used, kind):
    """Face-frame, front and back long hair, hung as ropes then cut to the measured layers."""
    tr = head['trichion']
    rng = np.random.default_rng(SEED + {'frame': 1, 'front': 2, 'back': 3}[kind])
    phi = azimuth(roots)
    free = ~used
    if kind == 'frame':                  # the band behind the bang section, temple to the ear's front
        m = free & (phi > 25) & (phi < 85) & (roots[:, 2] > hairline_z(phi, tr) + 0.005) & (roots[:, 2] < hairline_z(phi, tr) + 0.10)
        n = FRAME_N * 2
    elif kind == 'front':                # the rest in front of the ear-to-ear line over the crown: falls before the shoulder
        m = free & (phi <= 100) & ~((phi > 25) & (phi < 85) & (roots[:, 2] < hairline_z(phi, tr) + 0.10))
        n = FRONT_N * 2
    else:
        m = free & (phi > 100)
        n = BACK_N
    idx = np.where(m)[0]
    # an even pick: farthest-point sampling from a seeded start
    pick = [idx[rng.integers(len(idx))]]
    dmin = np.linalg.norm(roots[idx] - roots[pick[0]], axis=1)
    while len(pick) < n:
        j = idx[np.argmax(dmin)]; pick.append(j)
        dmin = np.minimum(dmin, np.linalg.norm(roots[idx] - roots[j], axis=1))
    pick = np.array(pick)
    pick = pick[np.lexsort((roots[pick, 2], roots[pick, 0]))]
    R, Nn = roots[pick], nrm[pick]
    side = np.sign(R[:, 0]); side[np.abs(R[:, 0]) < 0.01] = 0
    # cut lengths (z of the end) from the photo's layers, by the root's place in the layering
    zchin = 0.0
    sfl = np.array([(abs(to('sflick_l')[0]) + abs(to('sflick_r')[0])) / 2, to('sflick_l')[1]])
    fl = np.array([(abs(to('flick_l')[0]) + abs(to('flick_r')[0])) / 2, (to('flick_l')[1] + to('flick_r')[1]) / 2]); t1 = to('tier1'); t2 = to('tier2'); hem = (to('hem_l') + to('hem_r')) / 2
    if kind == 'frame':
        # shortest at the temple (the cheek flick), longest by the ear (the shoulder flick): REF flick_*, sflick_*
        u = np.clip((phi[pick] - 25) / 60, 0, 1)
        zend = fl[1] + (sfl[1] - fl[1]) * u
        xend = (np.abs(fl[0]) + (np.abs(sfl[0]) - np.abs(fl[0])) * u)
    elif kind == 'front':
        # long layers: the under hair keeps the length (the hem, REF hem_*) and the top and front hair is cut shorter,
        # stepping up through the photo's layer ends (REF tier2, tier1, sflick). A layered cut at high elevation leaves
        # the top shortest and the under hair longest (Pivot Point / Sassoon long-layer graduation). SOURCED (salon
        # practice); the step heights REF.
        above = np.clip((R[:, 2] - hairline_z(phi[pick], tr)) / 0.35, 0, 1)        # 0 low (under) .. 1 high (top)
        front = np.clip(1 - (phi[pick] - 20) / 80, 0, 1)                           # 1 by the face
        u = np.clip(1 - (0.65 * above + 0.35 * front), 0, 1)
        zend = np.interp(u, [0, 0.3, 0.55, 0.75, 1.0], [sfl[1], t1[1], t2[1], hem[1], hem[1]])
        xend = None
    else:
        # the back: a soft U, centre back longest (STYLE, after the photo's hem: the back is not visible in it)
        zend = hem[1] - 0.06 * np.cos(np.radians(180 - phi[pick])) ** 2
        xend = None
    if kind == 'frame':
        # styled, not hung: from the temple down past the cheek, outside the face, to the photo's flick (REF flick_*,
        # sflick_*), the end turned out and up (a round brush rolled away from the face). Shortest at the temple.
        side = np.where(side == 0, 1.0, side)
        G = []
        for i in range(len(R)):
            r0, n0, sd = R[i], Nn[i], side[i]
            ze, xe = zend[i], xend[i]
            uf = float(np.clip((phi[pick][i] - 25) / 60, 0, 1))     # 0 at the temple, 1 by the ear: its own lane
            # down the outside of the hair mass (the long hair's flare: 0.55 at the brow, 0.62 at the cheek), easing out
            # to the flick's width; below the chin it sits further back, over the collarbone
            yc = -0.28 if ze > 0.1 else -0.16
            xm = 0.60
            comb = np.array([sd * 0.3, -0.5, -1.0])
            land, tL = shell_landing(col, r0, comb, 0.10)
            arc = lift_arc(r0, exit_dir(r0, n0, comb, tr), land, tL)
            cps = [land,
                   col.push(np.array([sd * (0.38 + 0.04 * uf), -0.26 + 0.10 * uf, 0.68 - 0.04 * uf]), 0.07 + 0.02 * uf),
                   np.array([sd * (0.50 + 0.04 * uf), -0.27 + 0.10 * uf, 0.48]),
                   np.array([sd * (xm + 0.4 * (xe - xm)), yc + 0.08 * uf, ze + 0.16]), np.array([sd * (xe - 0.03), yc - 0.02 + 0.08 * uf, ze + 0.03])]
            tail = catmull(cps, 12)
            C = resample(np.r_[arc[:-1], tail])
            nf = max(int(TIP_LEN / SEG), 3)
            w = np.linspace(0, 1, nf) ** 2
            C[-nf:] += (w[:, None] * np.array([sd * 0.6, -0.15, 0.8])) * TIP_LEN * 0.4
            na = int(np.linalg.norm(np.diff(arc, axis=0), axis=1).sum() / SEG) + 1
            cl = np.r_[np.zeros(na), np.full(len(C) - na, LAYER_MM[1] * MM)]
            G.append(smooth_push(C, col, cl, it=8, fix=na))
        return G, list(side), list(R)
    # initial ropes: out along the normal, over the head's side, then in front of the shoulder (front and face frame)
    # or down the back; the hang settles them on the head and body
    side = np.where(side == 0, np.where(np.arange(len(R)) % 2 == 0, 1.0, -1.0), side)
    u_init = np.clip((phi[pick] - 20) / 80, 0, 1) if kind != 'back' else np.zeros(len(R))
    G, arcs = [], []
    for i in range(len(R)):
        r0, n0 = R[i], Nn[i]
        sd = side[i]
        comb = np.array([r0[0] * 0.6, 0.35, -1.0]) if kind == 'back' else np.array([sd * 0.35, -0.25, -1.0])
        top = r0[2] > 0.95
        T = shell_mm(r0[2])
        land, tL = shell_landing(col, r0, comb, max(3.0 * T * MM, 0.06))
        e = tilt(n0, comb, CROWN_EXIT_DEG) if top else exit_dir(r0, n0, comb, tr)
        arcs.append(lift_arc(r0, e, land, tL))
        cps = [land, land + tL * 0.03]
        if kind == 'back':
            xs = np.clip(r0[0] * 1.3, -0.55, 0.55)
            cps += [np.array([r0[0] * 1.15, max(r0[1], 0.0) + 0.12, 0.45]), np.array([xs, 0.30, -0.35]), np.array([xs, 0.30, zend[i] - 0.4])]
        else:
            # in front of the shoulder, spread from the neck to the shoulder's edge (REF: the photo's front hair lies from
            # hem x 0.20 H by the neck out to sflick 0.71 H), the face-side roots inside, the crown roots outside
            xs = 0.24 + 0.40 * u_init[i]
            cps += [np.array([sd * max(abs(r0[0]) + 0.06, 0.43), min(r0[1], 0.0) - 0.05, 0.40]), np.array([sd * xs, -0.36, -0.30]),
                    np.array([sd * xs, -0.46, zend[i] - 0.4])]
        G.append(np.r_[arcs[-1][:-1], resample(catmull(cps, 16))])       # ARC_N points of the arc, then SEG steps
    N = max(len(c) for c in G)
    P = np.stack([np.r_[c, c[-1] + np.outer(np.arange(1, N - len(c) + 1) * SEG, [0, 0, -1])] for c in G])
    # clearance: the hair's own bulk below it; inner (low) roots close, crown roots far
    u_layer = np.clip((R[:, 2] - hairline_z(phi[pick], tr)) / 0.25, 0, 1)
    clear = (LAYER_MM[0] + (LAYER_MM[1] - LAYER_MM[0]) * u_layer) * MM
    clear = np.broadcast_to(clear[:, None], P.shape[:2]).copy()
    # combing bias: front hair forward over the shoulder and out to the photo's flare; the back hair back
    if kind == 'back':
        bias = np.c_[np.zeros(len(R)), np.full(len(R), 0.04), np.zeros(len(R))]
    else:
        bias = np.c_[np.zeros(len(R)), np.full(len(R), -0.06), np.zeros(len(R))]     # combed forward, weak
    flare = None if kind == 'back' else FLARE_EXTRA * (0.4 + 0.6 * u_layer)
    P = hang(P, col, clear, fix=ARC_N, bias=bias, flare=flare, shell=True)
    # cut at zend (the first point below it), then the flick
    out = []
    for i in range(len(P)):
        C = P[i]
        below = np.where(C[:, 2] < zend[i])[0]
        below = below[below > ARC_N]
        C = C[:below[0] + 1] if len(below) else C
        # flick: the last TIP_LEN bent outward (away from the body's axis) and up, 60 deg (round-brush ends). STYLE
        nf = max(int(TIP_LEN / SEG), 3)
        if len(C) > nf + 4:
            o = np.array([C[-1, 0], C[-1, 1] - (0.05 if kind == 'back' else 0.0), 0.0]); o /= np.linalg.norm(o) + 1e-9
            if kind == 'frame' and xend is not None:
                want = xend[i] * side[i]
                o = np.array([np.sign(want) if want != 0 else 1, -0.25, 0]); o /= np.linalg.norm(o)
            w = np.linspace(0, 1, nf) ** 2
            C = C.copy(); C[-nf:] += (w[:, None] * (o[None] * 0.9 + np.array([0, 0, 0.5]))) * TIP_LEN * 0.55
        out.append(C)
    return out, list(side), list(R)


# ---- traced from the photo (John on g01: "trace the lines and then project"; "a bell shape on the forehead") ---------
TRACE_STEP_PX = 2.0
BANG_TIP_GAP_MM = 3.0


def smooth_depth(C, col, g, sig=6):
    """Low-pass the depth (y) along a projected line, then push it back to its height off the skin: the front
    projection's depth jumps where a line crosses the head's outline; the hair's surface does not."""
    C = C.copy()
    C[:, 1] = ndi_gauss(C[:, 1], sig)
    C[1:] = col.push(C[1:], g[1:])
    return C


def ndi_gauss(v, sig):
    from scipy import ndimage as ndi
    return ndi.gaussian_filter1d(v, sig, mode='nearest')


def traced_lines(img_path, dsep=8.0):
    """The photo's strands as evenly spaced streamlines (trace_ref.py), each split at its highest point into halves
    that run downward from there (a line over the bell's top is two strands, one each side of the part)."""
    import trace_ref as TR
    from PIL import Image
    img = Image.open(img_path)
    th, coh = TR.field(img); mask = TR.hair_mask(img)
    box = (20, 150, img.width - 20, 820)
    out = []
    for pts in TR.streamlines(th, coh, mask, box, dsep=dsep):
        P = np.array(pts)
        k = int(np.argmin(P[:, 1]))
        for half in (P[:k + 1][::-1], P[k:]):
            if len(half) * TR.STEP >= 40:
                out.append(half)
    return out


# The bell: the bangs' opening on the forehead, narrow at the part and flaring to the cheekbones (John on g01: "it should
# have a bell shape on the forehead"). The photo's opening is measured on a mannequin with no eyes, so mapped straight
# on to the sculpt it runs across her eyes (decision card: open to the outer eye corner). The traced strands are warped
# sideways so the photo's inner edge (REF bang_apex, bang_*_420, bang_*_492, bang_tip_*) lands on this edge, which keeps
# the photo's shape above the brow and its tip at the face's side and clears the outer canthus (sculpt: x 0.196 at
# z 0.53) by 4 mm. (|x|, z) in HH. REF above the brow, sculpt landmarks below.
BELL_EDGE = [(0.012, 0.85), (0.04, 0.72), (0.064, 0.626), (0.15, 0.575), (0.215, 0.53), (0.27, 0.45), (0.30, 0.35), (0.31, 0.25)]
BELL_OUT = 0.40               # strands past this |x| (beside the face) are not moved


def bell_warp(P2, photo_edge):
    """Warp |x| at each height so the photo's inner edge maps on to BELL_EDGE, linearly out to BELL_OUT."""
    ez_t = np.array([e[1] for e in BELL_EDGE])[::-1]; ex_t = np.array([e[0] for e in BELL_EDGE])[::-1]
    ez_p = np.array([e[1] for e in photo_edge])[::-1]; ex_p = np.array([e[0] for e in photo_edge])[::-1]
    out = P2.copy()
    for i, (x, z) in enumerate(P2):
        ep = np.interp(z, ez_p, ex_p); et = np.interp(z, ez_t, ex_t)
        ax = abs(x)
        if ax < BELL_OUT:
            ax2 = et * ax / max(ep, 1e-6) if ax <= ep else et + (ax - ep) * (BELL_OUT - et) / max(BELL_OUT - ep, 1e-6)
            out[i, 0] = np.sign(x) * min(ax2, BELL_OUT)
    return out


def traced_guides(kind, lines, sheet, head, col, roots_set):
    """Guides whose visible run IS a traced photo strand, projected on to the head from the front camera
    (hairline-to-chin map), and whose root run is the lift arc. The photo shows the bangs and the face frame where
    they lie over the forehead and face; it cannot show where on the scalp each strand grows. So each strand is cut
    where it crosses the hairline (bangs) or the temple (frame), projected at the hair's height off the skin
    (BANG_CREST_MM at the hairline down to BANG_TIP_GAP_MM at a bang's tip; the frame at the layer clearance), and
    joined to a root of the section by the lift arc (BANG_EXIT_DEG / exit_dir), roots and strands matched in order
    across the section (part to corner). Streamlines of one field never cross, so neither do the guides.
    roots_set: (roots, sides) of the section, from the parametric stage."""
    L = sheet['landmarks']; u = sheet['unit']; H = abs(L[u['b']][1] - L[u['a']][1])
    yap, ych = L['bang_apex'][1], L['chin'][1]
    k = head['trichion'] / ((ych - yap) / H); x0 = L['chin'][0]; tr = head['trichion']
    to_hh = lambda P: np.c_[(P[:, 0] - x0) / H * k, tr - (P[:, 1] - yap) / H * k]
    pph = H / k                                        # photo px per HH
    hh = lambda nm: to_hh(np.array([L[nm]]))[0]
    avg = lambda a, b: ((abs(hh(a)[0]) + abs(hh(b)[0])) / 2, (hh(a)[1] + hh(b)[1]) / 2)
    photo_edge = [(0.012, tr), avg('bang_l_420', 'bang_r_420'), avg('bang_l_492', 'bang_r_492'), avg('bang_tip_l', 'bang_tip_r'), (0.31, 0.0)]
    ycut = yap - 6 if kind == 'bang' else yap + 0.05 * pph
    picked = []
    for P in lines:
        Q = P[P[:, 1] >= ycut]
        if len(Q) < 20 or np.any(np.diff(Q[:, 1]) < -1.5):       # only the downward run below the cut
            continue
        e, bot = Q[0], Q[-1]
        dxe, dxb = e[0] - x0, bot[0] - x0
        if abs(dxe) < 2 or np.sign(dxe) != np.sign(dxb):
            continue
        drop = (bot[1] - e[1]) / pph
        if kind == 'bang':
            ok = abs(dxe) <= (BANG_CORNER_X + 0.03) * pph and e[1] <= yap + 0.10 * pph and drop > 0.25 and abs(dxb) >= abs(dxe) - 4
        else:
            ok = (BANG_CORNER_X + 0.03) * pph < abs(dxe) <= 0.50 * pph and e[1] <= yap + 0.35 * pph and drop > 0.35
        if ok:
            picked.append((np.sign(dxe), abs(dxe), Q))
    R0, S0 = np.asarray(roots_set[0]), np.asarray(roots_set[1])
    G, S, R = [], [], []
    for sd in (-1.0, 1.0):
        mine = sorted([t for t in picked if t[0] == sd], key=lambda t: t[1])
        ri = np.where(S0 == sd)[0]
        if not len(mine) or not len(ri):
            continue
        ri = ri[np.argsort(np.abs(R0[ri, 0]) + 0.5 * np.abs(R0[ri, 1] - R0[ri, 1].min()))]
        for j, (_, _, Q) in enumerate(mine):
            r0 = R0[ri[int(round(j / max(len(mine) - 1, 1) * (len(ri) - 1)))]]
            P2 = to_hh(Q)
            # the traced line's pixel-scale wobble off (the orientation field is read at 6 px; a hair holds its shape
            # over 45 mm, ponytail recipe): Gaussian along the line, sigma 5 steps (10 px, 5 mm)
            P2 = np.c_[ndi_gauss(P2[:, 0], 5), ndi_gauss(P2[:, 1], 5)]
            if kind == 'bang':
                P2 = bell_warp(P2, photo_edge)
            s2 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P2, axis=0), axis=1))]
            if kind == 'bang':
                g = BANG_CREST_MM * MM + (BANG_TIP_GAP_MM - BANG_CREST_MM) * MM * s2 / s2[-1]
            else:
                g = np.full(len(s2), LAYER_MM[1] * MM)
            if kind == 'bang':
                C = np.array([front_point(col, xx, zz, gg) for (xx, zz), gg in zip(P2, g)])
            else:                          # the frame lies beside the face, in front of the ear: depth -0.15, pushed out
                C = col.push(np.c_[P2[:, 0], np.full(len(P2), -0.15), P2[:, 1]], g)
            C = smooth_depth(C, col, np.r_[g[0], g[1:]])
            C[0] = col.push(C[0:1], g[0:1])[0]
            t_e = C[min(4, len(C) - 1)] - C[0]; t_e /= np.linalg.norm(t_e)
            n0 = (r0 - HC) / np.linalg.norm(r0 - HC)
            e = tilt(n0, C[0] - r0, BANG_EXIT_DEG) if kind == 'bang' else exit_dir(r0, n0, C[0] - r0, tr)
            arc = lift_arc(r0, e, C[0], t_e, n=16)
            G.append(resample(np.r_[arc[:-1], C], 2 * MM)); S.append(sd); R.append(r0)
    return G, S, R


SHAPE_V = 80                  # points along a bang guide's run, from the hairline to the tip


def shape_guides(shape, sheet, head, col, roots_set):
    """The bangs as the photo's SHAPE projected on to the head (John on g02: "project the shape, not the lines").
    shape: bang_shape.py's outline per side (inner edge = the bell against the face, outer edge = the strand from the
    section's corner). Both curves go to the head's frame (hairline-to-chin map; the inner one through bell_warp so it
    clears the eyes) and are resampled by length to SHAPE_V points. The guides fill the region between them: guide u
    runs along (1 - u) inner + u outer, so the hair follows the shape's own sweep and the guides lie evenly across it.
    Projected from the front camera at the hair's height off the skin (BANG_CREST_MM at the hairline to
    BANG_TIP_GAP_MM at the tip, the back row of roots 2.5 mm higher: it lies on top), depth smoothed. Each guide's
    root is a root of the section matched in order across it (angle round the apex, part to corner), joined by the
    lift arc (BANG_EXIT_DEG). Blends of two curves that do not cross cannot cross each other."""
    L = sheet['landmarks']; uu = sheet['unit']; H = abs(L[uu['b']][1] - L[uu['a']][1])
    yap, ych = L['bang_apex'][1], L['chin'][1]
    k = head['trichion'] / ((ych - yap) / H); x0 = L['chin'][0]; tr = head['trichion']
    to_hh = lambda P: np.c_[(P[:, 0] - x0) / H * k, tr - (P[:, 1] - yap) / H * k]
    hh = lambda nm: to_hh(np.array([L[nm]]))[0]
    avg = lambda a, b: ((abs(hh(a)[0]) + abs(hh(b)[0])) / 2, (hh(a)[1] + hh(b)[1]) / 2)
    photo_edge = [(0.012, tr), avg('bang_l_420', 'bang_r_420'), avg('bang_l_492', 'bang_r_492'), avg('bang_tip_l', 'bang_tip_r'), (0.31, 0.0)]
    def by_len(P, n):
        s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        q = np.linspace(0, s_[-1], n)
        return np.c_[np.interp(q, s_, P[:, 0]), np.interp(q, s_, P[:, 1])]
    R0, S0 = np.asarray(roots_set[0]), np.asarray(roots_set[1])
    G, S, R = [], [], []
    for sd in (-1, 1):
        d = shape[str(sd)] if str(sd) in shape else shape[sd]
        I = np.array(d['inner']); O = np.array(d['outer'])
        I = np.r_[[[L['bang_apex'][0] + sd * 2, yap]], I]          # the bell starts at the part's front
        # the inner edge: the photo's bell on this side mapped through bell_warp with this side's own edge as the
        # reference, which puts it on BELL_EDGE down to this side's tip height (the photo's right bang hangs 0.07 H
        # more closed than its left, a styling accident; both sides take the same bell)
        zt = to_hh(I)[-1, 1]
        Bd = catmull(np.c_[[e[0] for e in BELL_EDGE], np.zeros(len(BELL_EDGE)), [e[1] for e in BELL_EDGE]], 20)  # a smooth bell, no corner at the brow
        bz = Bd[:, 2]; bx = Bd[:, 0]
        zz = np.linspace(tr, max(zt, bz.min()), 60)
        I2 = np.c_[sd * np.interp(zz, bz[::-1], bx[::-1]), zz]
        O2 = to_hh(O)
        I2, O2 = by_len(I2, SHAPE_V), by_len(O2, SHAPE_V)
        ri = np.where(S0 == sd)[0]
        apex = R0[ri][np.argmin(np.abs(R0[ri, 0]) - 0.5 * R0[ri, 1])]
        ang = np.arctan2(np.abs(R0[ri, 0]), np.abs(R0[ri, 1] - (R0[ri, 1].max() + 0.02)))
        ri = ri[np.argsort(ang)]
        back = R0[ri, 2] > np.median(R0[ri, 2])
        for j, r_i in enumerate(ri):
            u = j / max(len(ri) - 1, 1)
            P2 = (1 - u) * I2 + u * O2
            s2 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P2, axis=0), axis=1))]
            lift = 2.5 * MM * back[j]
            g = BANG_CREST_MM * MM + lift + ((BANG_TIP_GAP_MM - BANG_CREST_MM) * MM - lift) * s2 / s2[-1]
            C = np.array([front_point(col, xx, zz, gg) for (xx, zz), gg in zip(P2, g)])
            C = smooth_depth(C, col, g)
            r0 = R0[r_i]
            t_e = C[min(4, len(C) - 1)] - C[0]; t_e /= np.linalg.norm(t_e)
            n0 = (r0 - HC) / np.linalg.norm(r0 - HC)
            arc = lift_arc(r0, tilt(n0, C[0] - r0, BANG_EXIT_DEG), C[0], t_e, n=16)
            G.append(resample(np.r_[arc[:-1], C], 2 * MM)); S.append(float(sd)); R.append(r0)
    return G, S, R


def build(headmesh, bodynpz, sheet, out, cache, ref_image=None):
    parts = SC.cached(cache, 'head', [SC.file_key(__file__) if False else 'v1', os.path.getsize(headmesh), os.path.getmtime(headmesh)], lambda: load_head(headmesh))
    head = measure_head(parts[0])
    B = np.load(bodynpz); bv = B['body_v'] / M_PER_HH; bf = B['body_f']
    col = SC.cached(cache, 'collider', [SC.fn_key(head_map), SC.fn_key(body_map), SC.arr_key(parts[0][0], bv)],
                    lambda: Collider(head_map(parts), body_map(bv)))
    roots, nrm = SC.cached(cache, 'scalp', [SC.fn_key(scalp), SC.fn_key(hairline_z), head['trichion'], SC.arr_key(parts[0][0])],
                           lambda: scalp(parts, col, head['trichion']))
    to, k = ref_map(sheet, head)
    gb = SC.cached(cache, 'bangs', [SC.fn_key(bang_guides), SC.fn_key(catmull), SC.fn_key(smooth_push), SC.fn_key(front_point),
                                    SC.arr_key(roots), json.dumps(sheet['landmarks'], sort_keys=True), head],
                   lambda: bang_guides(roots, nrm, col, head, to))
    used = np.zeros(len(roots), bool)
    # roots inside the bang section are the bangs' (their hair is interpolated from the bang guides)
    for r in gb[2]:
        pass
    tr = head['trichion']
    front_y = np.interp(tr, *zip(*sorted((p[2], p[1]) for p in roots[(np.abs(roots[:, 0]) < 0.01) & (roots[:, 1] < 0)])))
    apex_y = front_y + BANG_APEX_MM * MM * 0.85
    used |= (roots[:, 1] < apex_y - (apex_y - front_y) * np.abs(roots[:, 0]) / BANG_CORNER_X) & (np.abs(roots[:, 0]) < BANG_CORNER_X)
    if ref_image:
        lines = SC.cached(cache, 'traced_lines', [SC.fn_key(traced_lines), SC.file_key(os.path.join(HERE, 'trace_ref.py')), os.path.getsize(ref_image)],
                          lambda: traced_lines(ref_image))
        tkey = [SC.fn_key(traced_guides), SC.fn_key(front_point), SC.fn_key(smooth_depth), SC.arr_key(np.concatenate(lines)),
                json.dumps(sheet['landmarks'], sort_keys=True), head]
        gb0 = gb
        import bang_shape as BS
        from PIL import Image
        shp = SC.cached(cache, 'bang_shape', [SC.file_key(os.path.join(HERE, 'bang_shape.py')), SC.file_key(os.path.join(HERE, 'trace_ref.py')), os.path.getsize(ref_image), k],
                        lambda: BS.shape(Image.open(ref_image), sheet, k))
        gb = SC.cached(cache, 'shape_bang', [SC.fn_key(shape_guides), SC.fn_key(front_point), SC.fn_key(smooth_depth), SC.fn_key(bell_warp), SC.fn_key(lift_arc),
                                             json.dumps(shp, sort_keys=True), SC.arr_key(np.array(gb0[2])), head],
                       lambda: shape_guides(shp, sheet, head, col, (gb0[2], gb0[1])))
    sets = {'bang': gb}
    for kind in ('frame', 'front', 'back'):
        sets[kind] = SC.cached(cache, 'g_' + kind, [SC.fn_key(long_guides), SC.fn_key(hang), SC.arr_key(roots, used), json.dumps(sheet['landmarks'], sort_keys=True), head, kind],
                               lambda kind=kind: long_guides(roots, nrm, col, head, to, used, kind))
        if kind == 'frame' and ref_image:
            gf0 = sets['frame']
            sets['frame'] = SC.cached(cache, 'traced_frame', tkey + [SC.arr_key(np.array(gf0[2]))], lambda: traced_guides('frame', lines, sheet, head, col, (gf0[2], gf0[1])))
        if kind == 'frame':
            # the face-frame band is not the front's
            phi = azimuth(roots)
            used = used | ((phi > 25) & (phi < 85) & (roots[:, 2] < hairline_z(phi, tr) + 0.10))
    G, part, side, rts = [], [], [], []
    for pi, nm in enumerate(PARTS):
        g, s, r = sets[nm]
        G += list(g); part += [pi] * len(g); side += list(s); rts += list(r)
    n = max(len(c) for c in G)
    A = np.full((len(G), n, 3), np.nan)
    for i, c in enumerate(G):
        A[i, :len(c)] = c
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, 'guides.npz'), guides=A * M_PER_HH, part=np.array(part), side=np.array(side), roots=np.array(rts) * M_PER_HH,
                        head_v=parts[0][0] * M_PER_HH, head_f=parts[0][1], ear_v=np.concatenate([parts[3][0], parts[4][0]]) * M_PER_HH,
                        ear_f=np.concatenate([parts[3][1], parts[4][1] + len(parts[3][0])]), eye_v=np.concatenate([parts[1][0], parts[2][0]]) * M_PER_HH,
                        eye_f=np.concatenate([parts[1][1], parts[2][1] + len(parts[1][0])]), body_v=bv * M_PER_HH, body_f=bf, scalp=roots * M_PER_HH)
    info = dict(head=head, photo_H_in_HH=k, guides={nm: len(sets[nm][0]) for nm in PARTS}, times=SC.report())
    json.dump(info, open(os.path.join(out, 'guides.json'), 'w'), indent=1)
    print(json.dumps(info, indent=1))
    return A, part


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('headmesh'); ap.add_argument('body'); ap.add_argument('ref'); ap.add_argument('out'); ap.add_argument('--cache', default=None)
    ap.add_argument('--trace', default=None, help='the reference photo: bangs and face frame combed along its traced strands')
    a = ap.parse_args()
    build(a.headmesh, a.body, json.load(open(a.ref)), a.out, a.cache or os.path.join(a.out, 'cache'), ref_image=a.trace)
