"""A low bun blockout built against a 3D reference (the reference's measured ratios), rendered from the reference's
own cameras and compared with it.

    python3 tools/hair/updo3d/updo3d.py HEAD.json.gz REF_RATIOS.json REF_VIEWS_DIR OUT [--quick] [--cache DIR]

The blockout is the studio first pass: the finished style as solid forms (the cap of hair swept to the tie, the bun as
the twisted tail wound round its base, the face-framing locks left out), judged in clay and in a colour-coded
design-part pass before any strands are grown into it.

Construction (how a low bun is made, StyleCraze "How to do a low bun", 2024, and the messy variant on the same page):
brush the hair back to the nape and tie it "at the very nape of your neck or a couple of inches above it", twist the
tail and wrap it round the base of the ponytail, pin it, then pull out face-framing wisps.

Every size is derived, not drawn:
  - The cap's thickness is the stack of hair that must pass a circle round the tie: all N hairs of section a cross a
    circle of radius d at packing phi, so h(d) = N a / (phi 2 pi d), plus the local layer H_LOCAL. N 76,462 hairs and
    80 um shafts are the scalp field's (scalp_field.py, [LS20]); packing loose 0.165 to tie 0.5 (ponytail recipe,
    tie_funnel.py, [GWB12]).
  - The bun is the tail's volume: tail section A = N a / phi_bun. Its length is what fills the reference's bun:
    L = V_bun / A. The rope flattens to a ribbon as it is wound (a twisted rope under its own wrap tension spreads along
    the axis): radial half-thickness and axial half-width solved so the wound coil fills the measured width, height
    and depth with the ribbon's area A.
  - Places come from the reference's ratios in head units (measure_ref.py): the bun's centre above the chin, its
    offset to the side, how far its back stands behind the back of the head.
Flags: SOURCED (a cited number), MEASURED (from the reference), DERIVED (from those), EXPERIMENTAL (no source yet).
"""
import argparse
import gzip
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import scalp_field as SF  # noqa: E402
import stage_cache as SC  # noqa: E402

HH_MM = SF.HH_MM
MM = 1.0 / HH_MM
N_HAIRS = 76462                       # SOURCED: scalp_field's count over the Warden's scalp [LS20 densities]
SHAFT_MM = SF.SHAFT_UM / 1000.0       # SOURCED [LS20]
A_HAIR = math.pi * SHAFT_MM ** 2 / 4  # mm^2 per hair
LEFT_OUT = 0.04                       # EXPERIMENTAL: share of hair left out of the bun (face locks, nape wisps)
PHI_CAP = 0.30                        # EXPERIMENTAL inside SOURCED range 0.165 loose to 0.5 tight (ponytail recipe)
PHI_TIE = 0.5                         # SOURCED range: a tight band packs to about 0.5 (ponytail recipe, tie_funnel.py)
BUN_TILT_DEG = 12.0                   # MEASURED (side view): the bun's back face, top (200,420) to bottom (250,652)
BUN_PHASE = 2.2                       # MEASURED (back view): where the rope's end comes in, the knob sitting low and to
                                      # the character's right of the ball's middle
DOME = 0.35                           # EXPERIMENTAL: outer turn's depth against the inner turn's
TUCK = 0.15                           # EXPERIMENTAL: share of the tail tucked under the coil's edge
PHI_BUN = 0.35                        # EXPERIMENTAL: a messy bun is looser than a tie (0.5) and tighter than loose hair
H_LOCAL_MM = 2.5                      # EXPERIMENTAL: the layer of a sleek pulled-back cap far from the tie
H_MAX_MM = 14.0                       # cap on the stack next to the tie (the tie itself is inside the bun)
HAIR_OVER_CROWN_MM = 7.0              # as measure_ref.py
ROOT_JITTER_MM = 1.6                  # DERIVED: the scalp lattice's spacing
EAR_DRAPE_Z = 0.62                    # MEASURED (side view): side roots below this height are laid over the ear
EAR_OUT_MM = 6.0                      # MEASURED, overriding the otoplasty norm (16-22 mm, Open Access Atlas of
                                      # Otolaryngology, "Otoplasty"): the reference's hair runs flush past the ear
                                      # (front view: the hair's width at the ear equals its width at the temple, 420 px
                                      # both), pulled tight over a pressed-back ear; 20 mm made a helmet bulge each side
PITCH_DEG = float(os.environ.get('UPDO_PITCH', 0.0))                       # EXPERIMENTAL: the viewer camera's elevation (fitted to the reference's views)
COLOURS = {'skin': (0.80, 0.78, 0.76), 'cap': (0.25, 0.55, 0.95), 'part': (1.0, 1.0, 0.2),
           'bun_wrap': (0.95, 0.35, 0.25), 'bun_tuck': (0.95, 0.75, 0.2), 'tail_base': (0.6, 0.3, 0.9),
           'locks': (0.2, 0.8, 0.4), 'fringe': (0.95, 0.45, 0.75), 'wisps': (0.1, 0.8, 0.8)}
VIEWS = {'front': 0, 'front34L': 315, 'sideL': 270, 'back34L': 225, 'back': 180, 'back34R': 135, 'sideR': 90,
         'front34R': 45}                      # the reference viewer's frames, matched by which way the face points
QUICK = ('front', 'sideL', 'back')


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


# ---------------------------------------------------------------- stage 1: the head as dense skin points
def head_points(cloud, normals, n=260000):
    """The skull from the radius map (dense, even) where it is star-shaped from the centre (the cranium behind the
    face), and the creator's own points and normals for the face (the radius map cannot hold the nose and sockets)."""
    surf = nape_surface(cloud)
    P, N, U = surf.sample(n)
    keep = (P[:, 2] > 0.12) & ((P[:, 1] > -0.05) | (P[:, 2] > 0.88))
    face = (cloud[:, 1] < 0.0) & (cloud[:, 2] > 0.0)
    # the ears: the export's points standing more than 2.5 mm proud of the smooth skull (the radius map flattens them)
    face |= (cloud[:, 2] > 0.25) & (cloud[:, 1] >= 0.0) & (surf.depth(cloud) < -2.5 * MM)
    return np.r_[P[keep], cloud[face]], np.r_[N[keep], normals[face]], np.r_[np.zeros(keep.sum()), np.ones(face.sum())]


def body_points(body, z_top=0.2, dz=0.006, na=900):
    nb = body['na']
    r = np.array(body['r'], float).reshape(-1, nb) * 0.001
    nz = r.shape[0]
    zs = np.arange(z_top, body['z0'] - (nz - 1) * body['dz'], -dz)
    zs = zs[zs > -0.75]
    th = -np.pi + np.arange(na) * 2 * np.pi / na
    fa = (th + np.pi) / (2 * np.pi) * nb
    a0 = np.floor(fa).astype(int) % nb; u = fa - np.floor(fa); a1 = (a0 + 1) % nb
    P, N = [], []
    for z in zs:
        fz = np.clip((body['z0'] - z) / body['dz'], 0, nz - 1.001); r0 = int(fz); v = fz - r0
        rr = (r[r0, a0] * (1 - u) + r[r0, a1] * u) * (1 - v) + (r[r0 + 1, a0] * (1 - u) + r[r0 + 1, a1] * u) * v
        P.append(np.c_[SF.AXIS[0] + rr * np.sin(th), SF.AXIS[1] - rr * np.cos(th), np.full_like(th, z)])
        N.append(np.c_[np.sin(th), -np.cos(th), np.zeros_like(th)])
    return np.concatenate(P), np.concatenate(N)


# ---------------------------------------------------------------- stage 2: places from the reference's ratios
def places(surf, R):
    """The bun's centre, the tie on the skin and the bun's axis, from the reference ratios (head units H = head + hair
    over the crown, so 1 H = (219 + 7) mm)."""
    H = (HH_MM + HAIR_OVER_CROWN_MM) * MM          # one reference H in HH
    zc = R['bun_centre_above_chin'] * H             # MEASURED
    xc = -R['bun_lateral_offset_back'] * H          # MEASURED: the character's right is -x
    # the back of the hair at the reference's measuring height (side view, hair_back_y): the skin's back there plus
    # the cap's local layer; the bun's back stands bun_back_behind_hair_back behind it
    z_back = 1.0 + HAIR_OVER_CROWN_MM * MM - (320 - 88) / 567 * H     # the side-view row the hair's back was read at
    back = SF.on_skin_at(surf, math.pi, z_back)
    y_hair_back = back[1] + H_LOCAL_MM * MM
    y_bun_back = y_hair_back + R['bun_back_behind_hair_back'] * H
    depth = R['bun_depth_side'] * H
    yc = y_bun_back - 0.5 * depth
    C = np.array([xc, yc, zc])
    # the tie: on the skin in front of the bun's centre, along the line from the skull's axis (the ponytail's base is
    # covered by the first wrap, so the tie sits at the bun's front face, a little above its centre: the tail leaves
    # the tie and is wound downward)
    th = math.atan2(xc - SF.AXIS[0], -(yc - SF.AXIS[1]))
    # the coil is wound round the tie and lies flat on the head (bun_form), so the tie is the coil's centre seen from
    # behind: the bun's measured height and side offset, on the skin; the coil's axis is the skin's outward normal there
    # the coil lies on the head with its face tilted as measured (side view: the back face leans BUN_TILT_DEG from
    # vertical, the axis pointing back and down); the tie is the coil's centre moved half the depth back along the axis
    tl = math.radians(BUN_TILT_DEG)
    axis = unit(np.array([math.sin(th) * math.cos(tl), -math.cos(th) * math.cos(tl), -math.sin(tl)]))
    G = C - axis * 0.5 * depth
    g_off_mm = -float(surf.depth(G[None])[0]) * HH_MM      # how far the tie stands off the skin (+ outside)
    return dict(C=C, G=G, axis=axis, depth=depth, tie_off_skin_mm=g_off_mm, z_back=z_back, y_hair_back=y_hair_back, H=H)


# the nape. The shared scalp field stopped at 0.30 HH (PROVISIONAL, unsourced) on a surface cut at 0.2, so the updo
# had no hair behind the ear or at the nape (John 2026-12-07, "strands are still wrong"). Measured on the reference's
# side view (dark share of the columns between the bun and the ear): solid hair to 0.19-0.21, half cover at 0.14,
# wisps to the chin's height. Anatomy agrees: the posterior hairline lies 1 B-cun below GV16, which sits under the
# external occipital protuberance (WHO Standard Acupuncture Point Locations, 2008), about the C2 spinous process, the
# mouth's height.
NAPE_Z = 0.14                 # measured: the nape hairline at the back's midline
NAPE_SIDE_Z = 0.19            # measured: the hairline behind the ear (theta 2.4)
BEHIND_EAR_Z = 0.24           # measured (side view): solid hair to 0.23 from 14 mm behind the ear canal back to the bun
NAPE_BACK_Y = 0.12            # the export's points behind this depth carry the surface down the back of the neck


SKIN_GRID = 150000            # directions the smooth skin is solved at (0.9 mm apart on the skull)
SKIN_SIGMA = 0.8              # the fit's reach, in spacings between the export's point rows there


class SmoothSurface(SF.Surface):
    """The head's skin as a smooth radius map. The export's skull points lie in ROWS: 0.9 mm apart along a row, the
    rows 12 to 15 mm apart (20 at the back; measured, round 31). The shared Surface reads the radius off the 6 nearest
    points, which are always in one row, so between two rows the skin jumps from one row's radius to the next: a
    staircase with treads a row apart and risers up to 60 deg steep. Every strand laid on it carried those steps (the
    cap's ribs) and the backdrop's skin shaded in stripes. Here the radius is fitted across the rows: a weighted
    quadratic in the tangent plane (moving least squares, Levin 1998; Alexa et al. 2003 "Computing and rendering
    point set surfaces"), its reach 0.8 of the local row spacing, solved once on an even set of directions and read
    off that set afterwards."""
    def __init__(self, cloud, keep=None, cache=None):
        super().__init__(cloud, keep)
        import tempfile
        from scipy.spatial import cKDTree
        key = SC.arr_key(self.u, self.r, np.array([SKIN_GRID, SKIN_SIGMA]))
        path = os.path.join(cache or tempfile.gettempdir(), 'updo3d-skin-%s.npy' % str(key)[:16])
        k = np.arange(SKIN_GRID) + 0.5
        z = 1 - 2 * k / SKIN_GRID
        a = np.pi * (1 + 5 ** 0.5) * k
        self.gu = np.c_[np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z]
        if os.path.exists(path):
            self.gr = np.load(path)
        else:
            self.gr = self._solve()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, self.gr)
        self.gtree = cKDTree(self.gu)

    def _solve(self, K=700, chunk=6000):
        u, r, tree = self.u, self.r, self.tree
        # each export point's row spacing: its nearest neighbour that is not along its own row
        d, i = tree.query(u, k=80)
        row = unit(u[i[:, 1]] - u)
        v = u[i[:, 1:]] - u[:, None, :]
        vn = np.linalg.norm(v, axis=2)
        cosr = np.abs((v * row[:, None, :]).sum(2)) / np.maximum(vn, 1e-12)
        sp = np.where(cosr < 0.7, vn, np.inf).min(1)
        sp = np.where(np.isfinite(sp), sp, d[:, -1])
        out = np.empty(len(self.gu))
        rp = np.r_[r, 0.0]
        up = np.r_[u, np.zeros((1, 3))]
        for c0 in range(0, len(self.gu), chunk):
            q = self.gu[c0:c0 + chunk]
            sig = np.clip(SKIN_SIGMA * np.median(sp[tree.query(q, k=8)[1]], axis=1), 0.01, 0.16)
            d, i = tree.query(q, k=K, distance_upper_bound=float(2.5 * sig.max()))
            w = np.where(np.isfinite(d) & (d < 2.5 * sig[:, None]), np.exp(-0.5 * (d / sig[:, None]) ** 2), 0.0)
            t1 = np.cross(q, [0, 0, 1.0]); bad = np.linalg.norm(t1, axis=1) < 1e-6; t1[bad] = [1.0, 0, 0]
            t1 = unit(t1); t2 = np.cross(q, t1)
            dv = up[i] - q[:, None, :]
            xi = (dv * t1[:, None, :]).sum(2) / sig[:, None]; et = (dv * t2[:, None, :]).sum(2) / sig[:, None]
            B = np.stack([np.ones_like(xi), xi, et, xi * xi, xi * et, et * et], axis=2)
            A = np.einsum('nk,nki,nkj->nij', w, B, B) + 1e-6 * np.eye(6)
            y = np.einsum('nk,nki,nk->ni', w, B, rp[i])
            coef = np.linalg.solve(A, y[..., None])[..., 0]
            const = (w * rp[i]).sum(1) / np.maximum(w.sum(1), 1e-12)
            ok = (w > 1e-3).sum(1) >= 12
            out[c0:c0 + chunk] = np.where(ok & (np.abs(coef[:, 0] - const) < 0.03), coef[:, 0], const)
            lone = w.sum(1) < 1e-9                         # nothing in reach (under the chin): the shared map's value
            if lone.any():
                out[c0:c0 + chunk][lone] = SF.Surface.radius(self, q[lone])
        return out

    def radius(self, U_):
        d, i = self.gtree.query(U_, k=4)
        w = 1.0 / np.maximum(d, 1e-7) ** 2
        return (self.gr[i] * w).sum(1) / w.sum(1)


_SURF = {}


def nape_surface(cloud, cache=None):
    """The head's skin, smooth, and carried down the back of the neck (the shared Surface stops at 0.2 HH)."""
    k = id(cloud)
    if k not in _SURF:
        _SURF[k] = SmoothSurface(cloud, keep=(cloud[:, 2] > 0.2) | ((cloud[:, 1] > NAPE_BACK_Y) & (cloud[:, 2] > NAPE_Z - 0.2)),
                                 cache=cache)
    return _SURF[k]


# ---------------------------------------------------------------- stage 3: the cap, swept from the roots to the tie
def cap_strands(surf, F, pl, R, n_roots=int(os.environ.get('UPDO_ROOTS', 5000)), seed=2):
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(F['mask'])
    # the field's points are even in DIRECTION from the skull's centre, not in area: the nape, far from the centre and
    # seen at a slant, got a third of the crown's roots per cm^2. Each point stands for r^2 / cos(slant) of skin
    U_ = unit(F['P'][idx] - SF.CENTRE)
    area = (np.linalg.norm(F['P'][idx] - SF.CENTRE, axis=1) ** 2 / np.clip((F['N'][idx] * U_).sum(1), 0.25, 1))
    idx = rng.choice(idx, size=min(n_roots, idx.size), replace=False, p=area / area.sum())
    roots = F['P'][idx]
    # the scalp field's points lie on a Fibonacci lattice: hair grown from them one for one beats against the
    # renderer's pixels and reads as stripes over the cap (rounds 1-20). Follicles are not on a lattice: each root is
    # moved by up to one lattice spacing along the skin (scalp 564.6 cm^2 over 21,597 points: 2.6 mm^2 each, 1.6 mm
    # apart), a fixed draw per root, as render.py's grow_children scatters its children
    kj = SC.point_keys(roots)
    jit = (np.c_[SC.unit_hash(kj, 21), SC.unit_hash(kj, 22), SC.unit_hash(kj, 23)] - 0.5) * 2 * ROOT_JITTER_MM * MM
    roots = surf.point(unit(roots + jit - SF.CENTRE))
    H = pl['H']
    px_ = R['part_offset_from_centre'] * H
    fr = (roots[:, 1] < -0.18) & (roots[:, 0] < px_) & (roots[:, 0] > px_ - FRINGE_W_MM * MM) & (roots[:, 2] > 0.80)
    fringe_roots = roots[fr]            # the loose face strands start among these; the section itself is swept (below)
    G = pl['G']
    UG = unit(G - SF.CENTRE)
    H = pl['H']
    part_x = R['part_offset_from_centre'] * H       # MEASURED: the part, character's left of centre (+x)
    lines, kinds = [], []
    A_tot = N_HAIRS * A_HAIR * (1 - LEFT_OUT)
    for p in roots:
        U0 = unit(p - SF.CENTRE)
        # hair brushed back: a root in front of the ear goes up and back over the skull first (a waypoint on the top
        # of the head behind it), never the short way down across the face, which the direct arc takes when the root
        # is nearly opposite the tie
        w = float(np.clip((-(U0 @ UG) - 0.55) / 0.35, 0, 1))   # how nearly opposite the tie the root is
        th_r = SF.theta(p[None])[0]
        over_ear = (p[2] < 0.80) and (0.9 < abs(th_r) < 2.3)
        front = (p[1] < -0.18) and (p[2] > 0.78)
        sw = (1 if p[0] > part_x else -1) if front and abs(p[0] - part_x) < (SWEEP_L_MM if p[0] > part_x else SWEEP_R_MM) * MM else 0
        if sw:
            # either side of the part: combed sideways down over the forehead's corner to the temple, then over the
            # ear to the tie like the side hair. MEASURED on the reference's front view (solid hair's lower edge by
            # height): the right of the part crosses 0.75 HH 27 mm from the face's middle and 0.65 at 51 mm; the left
            # is shorter. (Rounds 1-30 hung the right section down the face as a fringe: a curtain to the chin where
            # the reference has a sweep and a few strands 1.5 to 4 mm wide.)
            wid, mid, th_t, z_t = ((SWEEP_L_MM, SWEEP_L_MID, SWEEP_L_TH, SWEEP_L_Z) if sw > 0 else
                                   (SWEEP_R_MM, SWEEP_R_MID, -SWEEP_R_TH, SWEEP_R_Z))
            tl = float(np.clip(abs(p[0] - part_x) / (wid * MM), 0, 1))
            z_E = EAR_EDGE_Z + 0.04 + 0.14 * (1 - tl) ** 2       # the outer hairs lie lowest over the ear (edge at the lobe, measured)
            E = SF.on_skin_at(surf, sw * 1.62, z_E)
            z_t = z_t + 0.12 * (1 - tl) ** 2               # and they cross the temple spread over its height, not through one point
            z_m = mid[1] + 0.10 * (1 - tl) ** 2                    # hair nearer the part dips less; squared, so the bulk
                                                                   # lies low and the temple is covered solid (round s13:
                                                                   # a few lines over a bare temple from both sides)
            th_m = th_at_x(surf, sw * (mid[0] + 0.05 * tl) * pl['H'], z_m)
            p0 = np.array([SF.on_skin_at(surf, th_r + (th_m - th_r) * u, p[2] + (z_m - p[2]) * math.sin(u * math.pi / 2))
                           for u in np.linspace(0, 1, 12)])
            pm = np.array([SF.on_skin_at(surf, th_m + (th_t - th_m) * u, z_m + (z_t - z_m) * u)
                           for u in np.linspace(0, 1, 6)])
            p1 = np.array([SF.on_skin_at(surf, th_t + (sw * 1.62 - th_t) * u, z_t + (z_E - z_t) * u)
                           for u in np.linspace(0, 1, 8)])
            p0 = np.r_[p0, pm[1:]]
            p2, a2 = surf.arc(unit(E - SF.CENTRE), UG, n=40)
            path = np.r_[p0, p1[1:], p2[1:]]
            arcs = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        elif over_ear:
            # the side hair is laid down over the ear and back to the low tie (the reference hides the whole ear, its
            # hair edge at the lobe): through a point on the ear, lower for a lower root, then the arc to the tie
            sd = math.copysign(1.0, th_r)
            fz = (p[2] - 0.30) / 0.50
            th_e = sd * (1.55 + 0.30 * np.clip((abs(th_r) - 0.9) / 1.4, 0, 1))
            z_e = EAR_EDGE_Z + 0.16 * np.clip(fz, 0, 1)
            E = SF.on_skin_at(surf, th_e, z_e)
            nseg = 16
            p1 = np.array([SF.on_skin_at(surf, th_r + (th_e - th_r) * u, p[2] + (z_e - p[2]) * u)
                           for u in np.linspace(0, 1, nseg)])
            UE = unit(E - SF.CENTRE)
            p2, a2 = surf.arc(UE, UG, n=40)
            path = np.r_[p1, p2[1:]]
            arcs = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        elif w > 0:
            Ut = unit(np.array([U0[0] * 0.8, 0.30, 0.85]))
            W = unit(U0 + w * Ut)
            p1, a1 = surf.arc(U0, W, n=25)
            p2, a2 = surf.arc(W, UG, n=36)
            path = np.r_[p1, p2[1:]]
            arcs = np.r_[a1, a1[-1] + a2[1:]]
        else:
            path, arcs = surf.arc(U0, UG, n=60)
        d = (arcs[-1] - arcs) * HH_MM                   # mm to the tie along the skin
        h = np.minimum(A_tot / (PHI_CAP * 2 * math.pi * np.maximum(d, 1.0)), H_MAX_MM) + H_LOCAL_MM
        Nn = unit(path - SF.CENTRE)
        q = path + Nn * (h * MM)[:, None]
        q = q + ear_bump(q)
        if len(q) != 60:                           # one length for every line (resample by arc length)
            ss = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            tt = np.linspace(0, ss[-1], 60)
            q = np.c_[[np.interp(tt, ss, q[:, k]) for k in range(3)]].T
        lines.append(q)
        kinds.append('cap')
    return dict(lines=np.array(lines), roots=roots, part_x=part_x, fringe_roots=fringe_roots)


FRINGE_W_MM = 45.0                    # MEASURED (front view): the fringe section along the hairline, right of the part
FRINGE_LOW_Z = 0.67                   # MEASURED (front view): the fringe's lower edge over the forehead, 0.65 H above chin
SWEEP_L_MM = 50.0                     # MEASURED (front view): the left of the part swept to the temple over this width
SWEEP_L_MID = (0.20, 0.64)            # MEASURED (front view): the sweep's lowest point over the left forehead corner (x in H from the middle, z HH)
SWEEP_R_MM = 70.0                     # MEASURED (front view): the part to the right forehead corner
SWEEP_R_MID = (0.225, 0.65)           # MEASURED (front view): the right sweep's edge, 51 mm from the middle at 0.65 HH
SWEEP_R_TH, SWEEP_R_Z = 1.15, 0.62    # MEASURED (front view): where it meets the right temple
SWEEP_L_TH, SWEEP_L_Z = 1.15, 0.68    # MEASURED (front view): where that sweep meets the left temple
FRINGE_X = (0.175, 0.33)              # MEASURED (front view): the fringe's fall from the face's middle, inner edge over
                                      # the outer eye (0.175 H) to the hair's outer edge (0.33 H)
FRINGE_X_MOUTH = 0.12                 # MEASURED (front view): the fringe's inner edge at the mouth
_THX = {}


def th_at_x(surf, x, z):
    """The angle round the head's axis where the skin at height z is x across (front half, the face's side)."""
    zk = round(z, 2)
    if zk not in _THX:
        ths = np.linspace(-1.6, 1.6, 65)
        _THX[zk] = (ths, np.array([SF.on_skin_at(surf, t_, zk)[0] for t_ in ths]))
    ths, xs = _THX[zk]
    o = np.argsort(xs)
    return float(np.interp(x, xs[o], ths[o]))


FRINGE_TH = (-0.55, -1.00)            # MEASURED (front view): the fringe's fall, inner hair over the outer eye corner,
                                      # outer hair at the temple (theta round the head's axis, 0 at the front)


FRINGE_N = 6                          # MEASURED (front view, dark runs on the skin by height): 4 to 6 loose strands on the
                                      # right of the face, each 1.5 to 4 mm wide; 2 to 3 on the left (lock_strands)


def fringe_strands(surf, pl, R, roots, n=FRINGE_N):
    """The side-swept fringe left out of the tie: roots along the front hairline right of the part, combed across the
    forehead to the character's right temple, then falling in front of the ear to the measured end. The outer hairs
    (further from the part) droop lowest over the brow, as a combed section's lower edge does."""
    H = pl['H']
    z_end = R['lock_bottom_above_chin'] * H
    part_x = R['part_offset_from_centre'] * H
    out = []
    roots = roots[np.random.default_rng(3).permutation(len(roots))[:n]]
    for p in roots:
        # each fringe hair starts at its own root (the section's every root, so no bald patch is left behind it)
        t = float(np.clip((part_x - p[0]) / (FRINGE_W_MM * MM), 0, 1))
        th0 = SF.theta(p[None])[0]
        z0 = p[2]
        z_low = 0.76 - (0.76 - FRINGE_LOW_Z + 0.06) * t      # outer hairs reach the outer brow (0.61)
        short = float(SC.unit_hash(SC.point_keys(p[None]), 31)[0]) * 0.22      # each strand its own length (the reference's
                                                                             # ends are staggered from the cheek to the jaw)
        pts = []
        for s_ in np.linspace(0, 1, 50):
            if s_ < 0.4:
                u = s_ / 0.4
                th_f = th_at_x(surf, -(FRINGE_X[0] + (FRINGE_X[1] - FRINGE_X[0]) * t) * H, z_low)
                th = th0 + (th_f - th0) * (1 - (1 - u) ** 1.6)
                z = z0 + (z_low - z0) * math.sin(u * math.pi / 2) ** 0.8
                off = 2.5 + 2.0 * (1 - t)                       # lying on the forehead
                q = SF.on_skin_at(surf, th, max(z, 0.30))
                q = q + np.array([math.sin(th), -math.cos(th), 0.0]) * off * MM
                q[2] = z
                pts.append(q)
        pts = np.array(pts)
        # the free part: the hair's length to the measured end, laid out STRAIGHT along the direction the sweep leaves
        # in (its rest shape: straight hair), and left to gravity and the face in hang() -- a heavy elastica launched
        # from the set, so it curves from the sweep's diagonal toward the vertical over its bending length (about
        # 4.5 cm for a lock, ranger-foundations.md 3), instead of the drawn vertical curtain of rounds 14-16
        # the free part follows the reference's measured fall: down the face and drifting INWARD across the cheek (front
        # view: inner edge 0.175 H from the middle at the brow, 0.12 H at the mouth), lying 3-8 mm off the skin. The
        # reference's fringe is a set piece (held on the cheek against the face's outward slope, which free hair under
        # gravity slides off: rounds 17-18), so its whole length is the styled shape and hang() only settles it
        fall = []
        for u in np.linspace(0, 1, 31)[1:]:
            z = z_low + (z_end + short + 0.03 * (1 - t) - z_low) * u
            x_in = FRINGE_X[0] + (FRINGE_X_MOUTH - FRINGE_X[0]) * u
            xt = -(x_in + (FRINGE_X[1] - x_in) * t) * H
            th = th_at_x(surf, xt, max(z, 0.30))
            q = SF.on_skin_at(surf, th, max(z, 0.30))
            q = q + np.array([math.sin(th), -math.cos(th), 0.0]) * (3.0 + 5.0 * u) * MM
            q[2] = z
            fall.append(q)
        out.append(np.r_[pts, np.array(fall)])
    return np.array(out)


def wisp_strands(surf, n=18, seed=7):
    """The nape's short hairs that the tie missed: from the nape hairline, hanging down the neck. MEASURED on the
    reference's side and back views: the solid hair ends at 0.14 to 0.19 HH and thin strands reach the chin's height
    (0.0), so 15 to 40 mm long, lying on the neck."""
    rng = np.random.default_rng(seed)
    out = []
    for side in (-1, 1):
        for k in range(n):
            th = side * rng.uniform(2.0, 3.1)
            z0 = NAPE_Z + (NAPE_SIDE_Z - NAPE_Z) * (math.pi - abs(th)) / (math.pi - 2.4) + rng.uniform(0.0, 0.05)
            z1 = z0 - rng.uniform(15, 40) * MM
            flare = rng.uniform(0.0, 4.0)
            pts = []
            for s_ in np.linspace(0, 1, 24):
                z = z0 + (z1 - z0) * s_
                q = SF.on_skin_at(surf, th, z)
                q = q + np.array([math.sin(th), -math.cos(th), 0.0]) * (1.5 + flare * s_) * MM
                pts.append(q)
            out.append(np.array(pts))
    return np.array(out)


EAR_EDGE_Z = 0.36                     # MEASURED (side view): the hair's edge over the ear sits at the lobe
EAR_C = (1.62, 0.45)                  # the ear's middle (theta, z): canal z 0.47 (scalp_field.EAR_CANAL), auricle centre a
                                      # little lower and behind it
EAR_HALF = (0.17, 0.14)               # half width (theta) and half height (HH) of the auricle: about 30 x 60 mm
                                      # (EXPERIMENTAL as a box; adult auricle length 55-65 mm, morphometry literature)


def ear_bump(Q):
    """How far hair lying over the ear stands out: the auricle's protrusion, full over the ear and faded to nothing
    past its edge (EAR_OUT_MM, otoplasty norms: 16-18 mm at the middle, 20-22 mm at the lower rim)."""
    th = SF.theta(Q)
    rr = np.sqrt(((np.abs(th) - EAR_C[0]) / EAR_HALF[0]) ** 2 + ((Q[:, 2] - EAR_C[1]) / EAR_HALF[1]) ** 2)
    # full over the auricle (rr < 0.6), a smooth cosine shoulder out to 1.6 ear-radii: the hair bridges from the ear's
    # rim back onto the head instead of stepping off it (the contour sheet's z 0.50 cut showed a flange at 0.075)
    u = np.clip((rr - 0.6) / 1.0, 0, 1)
    b = 0.5 * (1 + np.cos(np.pi * u)) * EAR_OUT_MM * MM
    return np.c_[np.sin(th), -np.cos(th), np.zeros_like(th)] * b[:, None]


LOCK_N = 8                            # MEASURED (side view, left): 8 to 10 loose strands in front of the ear
LOCK_FWD = (0.05, 0.45)               # MEASURED (side view): their tips fan forward from just in front of the ear to the
                                      # mouth's corner (radians round the head from where they leave the temple)
LOCK_END_Z = (-0.05, 0.28)            # MEASURED (side view): the tips end between the jaw and just under the chin


def lock_strands(surf, F, pl, R, n=LOCK_N, seed=4):
    """Loose strands left out of the tie on the short side of the part: off the swept hair at the temple, falling in
    front of the ear and fanning forward over the cheek, each to its own length."""
    H = pl['H']
    part_x = R['part_offset_from_centre'] * H
    rng = np.random.default_rng(seed)
    out = []
    for side in (1,):
        for k in range(n):
            t = (k + 0.5) / n
            x0 = part_x + side * (0.02 + 0.06 * t)
            th0 = math.asin(np.clip((x0 - SF.AXIS[0]) / 0.40, -1, 1))
            th_t = side * (1.22 + 0.10 * t)          # in front of the ear (the reference's locks fall there)
            fwd = rng.uniform(*LOCK_FWD); z_end = rng.uniform(*LOCK_END_Z); lift = rng.uniform(4.0, 12.0)
            pts = []
            for s_ in np.linspace(0, 1, 44):
                if s_ < 0.35:                         # across the forehead along the hairline to the temple
                    u = s_ / 0.35
                    th = th0 + (th_t - th0) * (1 - (1 - u) ** 2)
                    z = 0.87 - 0.13 * u ** 1.5
                    off = 3.0 + 2.0 * u
                else:                                 # down in front of the ear, drifting forward, to the strand's end
                    u = (s_ - 0.35) / 0.65
                    th = th_t - side * fwd * u ** 1.5
                    z = 0.74 + (z_end - 0.74) * u
                    off = 5.0 + lift * u
                q = SF.on_skin_at(surf, th, max(z, 0.30))
                q = q + np.array([math.sin(th), -math.cos(th), 0.0]) * off * MM
                q[2] = z
                pts.append(q)
            out.append(np.array(pts))
    return np.array(out)


# ---------------------------------------------------------------- stage 4: the bun, the wound tail
PIT_MM = 50.0                 # MEASURED (back 3/4 view, contrast raised): the groove round the knob, rim to rim
KNOB_MM = 40.0                # MEASURED: the back 3/4 view shows a 28 mm knob in shadow, but the side views' outline is one
                              # smooth dome with no notch (both sides), so the knob fills the groove to within the
                              # seam: 40 of the groove's 50 mm (round 32 drew 28 and the outline showed a notch)
KNOB_SINK_MM = 2.0            # EXPERIMENTAL: the knob's top under the ball's pole (the back outline stays one dome)
BASE_DEG = 140.0              # DERIVED: the band's edge against the head; the ball meets the tie's plane at 149 deg
BAND_TURNS = 1.08             # MEASURED: one seam on the dome, so one wrap (the end laps the start)
TRANS_TURNS, KNOB_TURNS, DIVE_TURNS = 0.6, 0.9, 0.3      # EXPERIMENTAL: the end's run into the groove, the knob, the tuck
BUN_POLE = (-0.10, 0.95, -0.19)  # MEASURED (back and back 3/4 views): the wrap's pole, see bun_form
BAND_BOX = 0.4                # EXPERIMENTAL: the band's section between a lens (1.0) and a box (0): how full its edges are


def bun_dir(bun, th, ph):
    return (np.cos(th)[:, None] * bun['axis'] + np.sin(th)[:, None] * (np.cos(ph)[:, None] * bun['e1'] + np.sin(ph)[:, None] * bun['e2']))


def bun_map(bun, Rr, th, ph, a, b, u, v):
    """A point of the band's section: u through the band (-1 inside, 1 outside), v across it along the ball's meridian
    (1 toward the pole). The section is BENT round the ball's centre, so a wide band lies on the ball as a wrap does
    (a flat section 54 mm wide on a 42 mm ball left the dome as a drum, rounds 7-20)."""
    return bun['Cb'] + bun_dir(bun, th - v * b / np.maximum(Rr, 1e-6), ph) * ((Rr + a * u) * MM)[:, None]


def bun_form(pl, R):
    """The tail wrapped once round its base as a wide band lying on a ball, its end run into a groove at the back and
    coiled there as the knob."""
    H = pl['H'] * HH_MM
    W = R['bun_width_back'] * H; Hb = R['bun_height_back'] * H; D = R['bun_depth_side'] * H      # MEASURED, mm
    A = N_HAIRS * A_HAIR * (1 - LEFT_OUT) / PHI_BUN          # DERIVED: the tail's section, mm^2
    # John 2026-12-07 (second correction): "bun is better but still wrong". Read again on the reference with the
    # contrast raised (diag-s07): from every side the hairs run as circles round the back-pointing axis over the WHOLE
    # dome, base to a groove 50 mm across, with one seam, and a 28 mm knob sits in the groove. That is one wide band
    # wrapped once round the base (makeup.com: "wrap the hair around the base where the elastic sits ... hide the
    # ends"), not a round rope climbing a ball in 1.8 turns (rounds 21-27: two fat rings and a knob standing out).
    #   Rs      = (W + Hb) / 4                         the ball (MEASURED)
    #   band    from the groove's rim, asin(PIT / 2 Rs) = 36 deg from the pole, to the base at 140 deg
    #   an, bm  half thickness and half width: pi an bm = A with bm = half that arc on the band's middle (Rs - an)
    #   knob    the end, thinned to KNOB / 2 - ring, coiled once in the groove
    Rs = 0.25 * (W + Hb)
    r_tie = math.sqrt(N_HAIRS * A_HAIR * (1 - LEFT_OUT) / PHI_TIE / math.pi)
    th_rim = math.asin(min(1.0, PIT_MM / 2 / Rs)); th_base = math.radians(BASE_DEG)
    half = 0.5 * (th_base - th_rim)
    an = 0.5 * (Rs - math.sqrt(max(Rs * Rs - 4 * A / (math.pi * half), 0.0)))        # an (Rs - an) half pi = A
    Rm = Rs - an; bm = Rm * half
    th_b = 0.5 * (th_base + th_rim)
    r_k = 9.0                                              # EXPERIMENTAL: the thinned end's radius (a third of the hair)
    ring_k = KNOB_MM / 2 - r_k
    R_k = Rs - KNOB_SINK_MM - r_k
    th_k = math.asin(ring_k / R_k)
    zc = D - Rs
    tB, tC, tD, tE = [2 * math.pi * x for x in np.cumsum([BAND_TURNS, TRANS_TURNS, KNOB_TURNS, DIVE_TURNS])]
    nT = 700
    t = np.linspace(0, tE, nT); f = t / tE
    e = np.clip((t - tB) / (tC - tB), 0, 1); e = e * e * (3 - 2 * e)
    dv = np.clip((t - tD) / (tE - tD), 0, 1)
    th = th_b + (th_k - th_b) * e
    Rr = (Rm + (R_k - Rm) * e) * (1 - 0.7 * dv ** 1.2)
    sec_a = (an + (r_k - an) * e) * (1 - 0.8 * dv ** 1.5)
    sec_b = (bm + (r_k - bm) * e) * (1 - 0.8 * dv ** 1.5)
    # the wrap's pole (where the knob sits) is not the bun's stand-off axis: MEASURED from the knob's place against
    # the ball's middle in two views (back: 4 mm to the character's right, 8 mm down; back 3/4 left: 25 mm toward the
    # back), which gives the pole (-0.10, 0.95, -0.19): almost straight back, a little down. The stand-off axis leans
    # 27 mm to the right with the bun, and the knob sat on the wrong side of the ball from the 3/4 view (round 30).
    axis = unit(np.array(BUN_POLE))
    dn = np.array([0, 0, -1.0])
    e1 = unit(dn - axis * (axis @ dn)); e2 = np.cross(axis, e1)
    Cb = pl['G'] + pl['axis'] * zc * MM
    bun = dict(axis=axis, e1=e1, e2=e2, Cb=Cb, stand=pl['axis'])
    ph = t + BUN_PHASE
    X = Cb + bun_dir(bun, th, ph) * (Rr * MM)[:, None]
    L = float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum() * HH_MM)
    info = dict(W=W, Hb=Hb, D=D, A=A, L=L, a=an, b=bm, R1=Rm, turns=tD / (2 * math.pi), R_out=Rs, r_tie=r_tie, Rs=Rs,
                r=math.sqrt(an * bm), Rm=Rm, zc=zc, th_rim_deg=math.degrees(th_rim), th_band_deg=math.degrees(th_b),
                band_mm=[round(2 * bm, 1), round(2 * an, 1)], knob_ring_mm=ring_k)
    bun.update(X=X, t=t, f=f, a=sec_a, b=sec_b, Rr=Rr, th=th, ph=ph, info=info)
    return bun


def core_points(pl, bun, step_mm=1.2):
    """The tail's base inside the coil: the tied bundle, radius r_tie, from the tie out to the coil's back face,
    rounded at the end (the twisted root the coil is wound on)."""
    r = bun['info']['r_tie'] + 0.5 * bun['info']['a']
    Dp = 2 * bun['info']['b'] * 0.92
    axis, e1, e2 = bun['axis'], bun['e1'], bun['e2']
    P, N = [], []
    for z in np.arange(0, Dp, step_mm):
        rr = r * math.sqrt(max(0.0, 1 - max(0.0, (z - (Dp - r)) / r) ** 2))
        nph = max(12, int(2 * math.pi * rr / step_mm))
        ph = np.linspace(0, 2 * math.pi, nph, endpoint=False)
        d = np.outer(np.cos(ph), e1) + np.outer(np.sin(ph), e2)
        P.append(pl['G'] + axis * z * MM + d * rr * MM); N.append(unit(d + axis * max(0.0, (z - (Dp - r)) / r)))
    return np.concatenate(P), np.concatenate(N)


def bun_points(bun, step_mm=1.2):
    """Points and normals on the band's surface. Sections are spaced by the outer arc (a step on the middle line of
    a tight ring is several steps on its outside: the surface showed as separate hoops, rounds 21-24)."""
    X = bun['X']
    P, N, F = [], [], []
    seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)] * HH_MM
    T_all = unit(np.gradient(X, axis=0))
    kap = np.linalg.norm(np.gradient(T_all, axis=0), axis=1) / np.maximum(np.gradient(s), 1e-9)   # curvature, 1/mm
    q = 0.0
    sc = lambda x: np.sign(x) * np.abs(x) ** BAND_BOX
    while q < s[-1]:
        k = min(int(np.searchsorted(s, q)), len(X) - 1)
        a, b = bun['a'][k], bun['b'][k]
        nphi = max(24, int(2.5 * 2 * math.pi * max(a, b) / step_mm))     # (the boxed section bunches its points)
        al = np.linspace(0, 2 * math.pi, nphi, endpoint=False)
        one = np.ones(nphi)
        pt = lambda aa: bun_map(bun, bun['Rr'][k] * one, bun['th'][k] * one, bun['ph'][k] * one, a * one, b * one,
                                sc(np.cos(aa)), sc(np.sin(aa)))
        p = pt(al)
        nrm = unit(np.cross(pt(al + 0.02) - pt(al - 0.02), T_all[k][None]))
        nrm = nrm * np.sign((nrm * (p - X[k])).sum(1))[:, None]
        P.append(p); N.append(nrm); F.append(np.full(nphi, bun['f'][k]))
        q += step_mm / (1.0 + max(a, b) * kap[k])
    return np.concatenate(P), np.concatenate(N), np.concatenate(F)


def tube_points(lines, radius_mm, step_mm=1.0):
    P, N = [], []
    for L in lines:
        seg = np.linalg.norm(np.diff(L, axis=0), axis=1) * HH_MM
        for k in range(len(L) - 1):
            T = unit(L[k + 1] - L[k])
            a = unit(np.cross(T, [0.3, 0.2, 1.0])); b = np.cross(T, a)
            for u in np.linspace(0, 1, max(1, int(seg[k] / step_mm)), endpoint=False):
                c = L[k] + u * (L[k + 1] - L[k])
                ph = np.linspace(0, 2 * math.pi, 8, endpoint=False)
                d = np.outer(np.cos(ph), a) + np.outer(np.sin(ph), b)
                P.append(c + d * radius_mm * MM); N.append(d)
    return np.concatenate(P), np.concatenate(N)


def cap_surface(lines, part_x):
    """The cap's outer surface as points: the strand lines are dense enough on a sleek cap to read as one surface."""
    P = lines.reshape(-1, 3)
    # normals: from the skull's centre (the cap is a shell over it)
    N = unit(P - SF.CENTRE)
    # densify between neighbouring points along each line
    mid = 0.5 * (lines[:, 1:] + lines[:, :-1])
    P = np.r_[P, mid.reshape(-1, 3)]
    N = np.r_[N, unit(mid.reshape(-1, 3) - SF.CENTRE)]
    return P, N


# ---------------------------------------------------------------- free hair hung as rods (hang_rods.py)
SEG_MM = 2.0                          # rod step
SET_MM = 45.0                         # SOURCED [Iben et al. 2019, as hang_rods.py cites]: a blow-dried set holds about
                                      # the first 45 mm from the root, falling to free


def body_sdf(surf, body):
    """Signed distance of the head and neck on a grid (hang_rods.body_field), for the free hair's contact."""
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), '..', 'solvers', 'hair'))
    import hang_rods as HR
    nb = body['na']; r = np.array(body['r'], float).reshape(-1, nb) * 0.001

    def inside(X):
        out = np.zeros(len(X), bool)
        hi = X[:, 2] > 0.2
        if hi.any():
            out[hi] = surf.depth(X[hi]) > 0
        lo = ~hi
        if lo.any():
            th = np.arctan2(X[lo, 0] - SF.AXIS[0], -(X[lo, 1] - SF.AXIS[1]))
            a = np.round((th + np.pi) / (2 * np.pi) * nb).astype(int) % nb
            zr = np.clip(np.round((body['z0'] - X[lo, 2]) / body['dz']).astype(int), 0, r.shape[0] - 1)
            rad = np.hypot(X[lo, 0] - SF.AXIS[0], X[lo, 1] - SF.AXIS[1])
            out[lo] = rad < r[zr, a]
        return out
    return HR.body_field(inside, (-0.55, -0.62, -0.35), (0.55, 0.72, 1.15), 0.01)


def hang(paths, sdf, set_until_mm=None, passes=4000, seed=0, rest_styled=False):
    """(passes 4000: at 900 the free part had not settled: its ends still 110 mm higher; checked r17)"""
    """Hang strands from their roots: the drawn path is the comb and the set (styled, weight 1 for the set length,
    falling to 0 over the next 20 mm), gravity and the body settle the rest. Returns the settled paths."""
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), '..', 'solvers', 'hair'))
    import hang_rods as HR
    seg = SEG_MM * MM
    res = []
    for P in paths:
        ss = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        k = max(int(ss[-1] / seg), 3)
        t = np.linspace(0, k * seg, k + 1)
        res.append(np.c_[[np.interp(t, ss, P[:, c]) for c in range(3)]].T)
    N = max(len(q) for q in res)
    X0 = np.zeros((len(res), N, 3)); n = np.array([len(q) for q in res])
    for i, q in enumerate(res):
        X0[i, :len(q)] = q; X0[i, len(q):] = q[-1]
    smm = np.arange(N)[None, :] * SEG_MM
    su = np.full((len(res), 1), SET_MM if set_until_mm is None else 0.0)
    if set_until_mm is not None:
        su = np.asarray(set_until_mm, float)[:, None]
    w = np.clip(1 - (smm - su) / 20.0, 0, 1)
    # a styled piece keeps its shape under gravity because its REST shape is the style (Takahashi and Batty 2024,
    # sag-free rest shapes, as hang_rods.py cites); free hair has a straight rest shape and simply hangs
    X, rep = HR.solve(X0, n, sdf, seg, passes=passes, styled=(X0.copy(), w), clear=2.0 * MM, friction=0.6,
                      rest=X0.copy() if rest_styled else None)
    return [X[i, :n[i]] for i in range(len(res))], rep


FRINGE_LOCKS = 6                      # MEASURED (front view): the reference's fringe reads as about 7 locks over the face
CLUMP = 0.55                          # the creator's clump profile: hairs gather 55% of the way to their lock's middle at
                                      # the tip (render.py, hair-building-guide.md "Drape" 5)


def clump(paths, k):
    """Gather a combed section into k locks: each hair is drawn toward its lock's middle line, nothing at the root,
    CLUMP at the tip (smoothstep along the length), so the section reads as a few clear shapes with skin between
    (CLAUDE.md: a hair feature is about 10 px, a few clear shapes, not many fine ones)."""
    n = len(paths)
    starts = np.array([p[0] for p in paths])
    order = np.argsort(starts[:, 0])                 # neighbours along the part side to side
    groups = np.array_split(order, k)
    out = [None] * n
    for g in groups:
        m = min(len(paths[i]) for i in g)
        mid = np.mean([paths[i][:m] for i in g], axis=0)
        for i in g:
            p = paths[i].copy(); L = len(p)
            u = np.clip(np.arange(L) / max(L - 1, 1), 0, 1)
            w = CLUMP * u * u * (3 - 2 * u)
            mm = np.r_[mid, np.repeat(mid[-1:], L - m, 0)] if L > m else mid[:L]
            p = p + w[:, None] * (mm - p)
            out[i] = p
    return out


# ---------------------------------------------------------------- rendering: splats, the viewer's cameras
class Cam:
    def __init__(self, az, size=600, pitch=PITCH_DEG, box=(-0.75, 0.75, -0.55, 1.2)):
        a = math.radians(az); p = math.radians(pitch)
        fwd = np.array([-math.sin(a), math.cos(a), 0.0])            # camera to head, level
        right = np.array([math.cos(a), math.sin(a), 0.0])
        fwd = fwd * math.cos(p) + np.array([0, 0, -1.0]) * math.sin(p)   # looking down by pitch
        up = np.cross(right, fwd)
        self.r, self.u, self.f = right, up, fwd
        self.box, self.W = box, size
        self.H = int(size * (box[3] - box[2]) / (box[1] - box[0]))
        self.px = (box[1] - box[0]) / size
        self.c = np.array([0.0, 0.05, 0.5])

    def project(self, X):
        Q = X - self.c
        u, v, z = Q @ self.r, Q @ self.u, Q @ self.f
        i = np.round((u - self.box[0]) / self.px).astype(int)
        j = np.round((self.box[3] - v) / self.px).astype(int)
        return i, j, z


def render(cam, layers, splat=1, mode='clay'):
    """layers: list of (P, N, part_name, rgb_or_None). Returns rgb image and the part id per pixel."""
    W, H = cam.W, cam.H
    zb = np.full(W * H, np.inf); col = np.zeros((W * H, 3)); pid = np.full(W * H, -1)
    L = unit(-cam.f * 0.8 + cam.u * 0.5 - cam.r * 0.4)
    names = []
    for li, (P, N, name, sp) in enumerate(layers):
        names.append(name)
        sp = splat if sp is None else sp
        i, j, z = cam.project(P)
        lam = np.clip((N @ L), 0, 1)
        facing = (N @ -cam.f)
        if mode == 'clay':
            base = np.array([0.72, 0.70, 0.68]) if name == 'skin' else np.array([0.55, 0.53, 0.52])
        else:
            base = np.array(COLOURS.get(name, (0.5, 0.5, 0.5)))
        c = base[None, :] * (0.35 + 0.65 * lam[:, None])
        c = np.where(facing[:, None] < -0.2, c * 0.6, c)
        for di in range(-sp, sp + 1):
            for dj in range(-sp, sp + 1):
                ii, jj = i + di, j + dj
                ok = (ii >= 0) & (ii < W) & (jj >= 0) & (jj < H)
                k = jj[ok] * W + ii[ok]
                zz = z[ok]
                np.minimum.at(zb, k, zz)
                win = zz <= zb[k] + 1e-9
                col[k[win]] = c[ok][win]
                pid[k[win]] = li
    img = col.reshape(H, W, 3)
    bg = np.isinf(zb).reshape(H, W)
    img[bg] = (0.50, 0.48, 0.48)
    return img, pid.reshape(H, W), names


def save(img, path):
    from PIL import Image
    Image.fromarray((np.clip(img, 0, 1) ** (1 / 1.4) * 255).astype(np.uint8)).save(path)


LAST = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('ratios'); ap.add_argument('refviews'); ap.add_argument('out')
    ap.add_argument('--quick', action='store_true'); ap.add_argument('--cache', default=None)
    ap.add_argument('--size', type=int, default=600)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = a.cache or os.path.join(a.out, 'cache')
    R = json.load(open(a.ratios))
    t0 = time.time()
    cloud = SF.load_head(a.head)
    body = json.load(gzip.open(a.head))['bodies']['mannequin']
    SF.NAPE_Z, SF.NAPE_SIDE_Z, SF.ON_Z, SF.BEHIND_EAR_Z = NAPE_Z, NAPE_SIDE_Z, NAPE_Z - 0.02, BEHIND_EAR_Z
    hk = SC.arr_key(cloud, np.array([NAPE_Z, NAPE_SIDE_Z, NAPE_BACK_Y, SKIN_GRID, SKIN_SIGMA, 1.0, BEHIND_EAR_Z]))
    surf = nape_surface(cloud, cache)
    nrm = np.array(json.load(gzip.open(a.head))['head']['n'], float).reshape(-1, 3)
    head = SC.cached(cache, 'head', [hk, SC.fn_key(head_points)], lambda: head_points(cloud, nrm))
    neck = SC.cached(cache, 'body', [hk, SC.fn_key(body_points)], lambda: body_points(body))
    F = SC.cached(cache, 'scalp', [hk, SC.file_key(SF.__file__)], lambda: SF.build(surf, n=40000))
    pl = SC.cached(cache, 'places', [hk, R, SC.fn_key(places)], lambda: places(surf, R))
    cap = SC.cached(cache, 'cap', [hk, R, SC.fn_key(cap_strands), SC.fn_key(ear_bump), SC.fn_key(th_at_x), SC.arr_key(pl['G'])],
                    lambda: cap_strands(surf, F, pl, R))
    locks = SC.cached(cache, 'locks', [hk, R, SC.fn_key(lock_strands)], lambda: lock_strands(surf, F, pl, R))
    bun = SC.cached(cache, 'bun', [R, SC.fn_key(bun_form), SC.fn_key(bun_map), SC.arr_key(pl['G'], pl['axis'])], lambda: bun_form(pl, R))
    bunp = SC.cached(cache, 'bun_pts', [SC.fn_key(bun_points), SC.arr_key(bun['X'], bun['a'], bun['b'])],
                     lambda: bun_points(bun))
    capp = SC.cached(cache, 'cap_pts', [SC.fn_key(cap_surface), SC.arr_key(cap['lines'])],
                     lambda: cap_surface(cap['lines'], cap['part_x']))
    sdf = SC.cached(cache, 'sdf', [hk, SC.fn_key(body_sdf)], lambda: body_sdf(surf, body))
    fringe0 = SC.cached(cache, 'fringe', [hk, R, SC.fn_key(fringe_strands), SC.arr_key(cap['fringe_roots'])],
                        lambda: fringe_strands(surf, pl, R, cap['fringe_roots']))
    wisps0 = SC.cached(cache, 'wisps', [hk, SC.fn_key(wisp_strands)], lambda: wisp_strands(surf))
    # the fringe's set is the combed sweep across the forehead (40% of its drawn length); the wisps hold nothing
    fl = [np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))][-1] * HH_MM for q in fringe0]
    fringe, fr_rep = SC.cached(cache, 'fringe_hang', [SC.fn_key(hang), SC.arr_key(fringe0), SC.arr_key(sdf['d'])],
                               lambda: hang(fringe0, sdf, set_until_mm=[0.9 * x for x in fl], rest_styled=True))
    wisps, wi_rep = SC.cached(cache, 'wisps_hang', [SC.fn_key(hang), SC.arr_key(wisps0), SC.arr_key(sdf['d'])],
                              lambda: hang(wisps0, sdf, set_until_mm=[4.0] * len(wisps0)))
    fringe = SC.cached(cache, 'fringe_clump', [SC.fn_key(clump), SC.arr_key(*fringe)], lambda: clump(fringe, FRINGE_LOCKS))
    fringep = SC.cached(cache, 'fringe_pts', [SC.fn_key(tube_points), SC.arr_key(*fringe)], lambda: tube_points(fringe, 1.3))
    wispp = SC.cached(cache, 'wisp_pts', [SC.fn_key(tube_points), SC.arr_key(*wisps)], lambda: tube_points(wisps, 0.9))
    lockp = SC.cached(cache, 'lock_pts', [SC.fn_key(tube_points), SC.arr_key(locks)],
                      lambda: tube_points(locks, 1.6))
    locks_h, lk_rep = SC.cached(cache, 'locks_hang', [SC.fn_key(hang), SC.arr_key(locks), SC.arr_key(sdf['d'])], lambda: hang(locks, sdf, set_until_mm=[60.0] * len(locks)))
    lockp = SC.cached(cache, 'lock_pts2', [SC.fn_key(tube_points), SC.arr_key(*locks_h)], lambda: tube_points(locks_h, 1.6))
    tuck = bunp[2] > (BAND_TURNS + TRANS_TURNS) / (BAND_TURNS + TRANS_TURNS + KNOB_TURNS + DIVE_TURNS)   # the knob
    corep = SC.cached(cache, 'core_pts', [SC.fn_key(core_points), SC.arr_key(bun['X'])], lambda: core_points(pl, bun))
    sk = head[2] > 0
    layers = [(head[0][~sk], head[1][~sk], 'skin', 1), (head[0][sk], head[1][sk], 'skin', 4), (neck[0], neck[1], 'skin', None),
              (capp[0], capp[1], 'cap', None),
              (bunp[0][~tuck], bunp[1][~tuck], 'bun_wrap', None), (bunp[0][tuck], bunp[1][tuck], 'bun_tuck', None),
              (lockp[0], lockp[1], 'locks', None), (fringep[0], fringep[1], 'fringe', None),
              (wispp[0], wispp[1], 'wisps', None)]
    global LAST
    LAST = dict(normals=nrm, cloud=cloud, body=body, surf=surf, F=F, pl=pl, cap=cap, bun=bun, fringe=fringe, wisps=wisps,
                locks=locks_h, sdf=sdf, layers=layers, cache=cache, R=R)
    if os.environ.get('UPDO_STAGES_ONLY'):
        return
    views = QUICK if a.quick else tuple(VIEWS)
    t1 = time.time()
    out = {}
    fc = (np.abs(cloud[:, 0]) < 0.02) & (cloud[:, 1] < -0.12) & (cloud[:, 2] > -0.02)
    chin = cloud[fc][np.argmin(cloud[fc][:, 2])]
    chin_px = {}
    for v in views:
        cam = Cam(VIEWS[v], size=a.size)
        chin_px[v] = int(cam.project(chin[None])[1][0])
        for mode in ('clay', 'parts'):
            img, pid, names = render(cam, layers, splat=1, mode=mode)
            save(img, os.path.join(a.out, '%s-%s.png' % (mode, v)))
            if mode == 'parts':
                np.save(os.path.join(a.out, 'pid-%s.npy' % v), pid)
        out[v] = dict(az=VIEWS[v])
    info = dict(bun=bun['info'], places={k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in pl.items()},
                stages=SC.report(), render_s=round(time.time() - t1, 1), total_s=round(time.time() - t0, 1),
                names=names, chin_px=chin_px, chin=chin.tolist(), cam=dict(box=Cam(0).box, size=a.size, pitch=PITCH_DEG))
    json.dump(info, open(os.path.join(a.out, 'build.json'), 'w'), indent=1, default=float)
    print(json.dumps(info, indent=1, default=float))


if __name__ == '__main__':
    main()
