"""The skull as one carved solid (numpy only: it runs inside Blender's Python and on its own).

Why a solid: every skull-modelling guide read on 2026-12-11 starts from one mass and carves into it (Anatomy4Sculptors,
"Forming the head: simple to complex": a ball with the sides sliced off at the temples and cheeks; Gnomon, "Sculpting
the human skull": primitives, then Booleans for the separate bones; Proko, "Planes and forms of the head": the side
plane and the temporal fossa first). The first two drafts fused rows of balls into thin plates, which read as a mask.

The solid is a signed distance field on a grid, in the landmark frame of skull_landmarks.py (mm, ear axis at the
origin, Frankfurt plane level, x across, y up, z forward):

  cranium  = the measured vault with its temporal fossae pressed in under the temporal line
             smooth-joined with the face: a core that fills behind the face, the face's bone plates over the
             landmarks, the cheekbone's body, the orbital margins
             carved: the orbits (sharp upper edge, female: Anatomy4Sculptors), the nose's opening
  mandible = a separate bone (Gnomon: separate bones as separate parts), from measured values

The mesh is drawn from the field by surface nets (one vertex per surface cell, quads across every sign change).

    python3 blender/face/skull_sdf.py OUT_DIR [--h 0.6]      builds both meshes, cuts sections, draws clay previews
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skull_landmarks as SL

# the lower jaw, female means (mm, degrees). Sources:
#   Anatolian dry mandibles, 59 women aged 20 to 55, mean of the seven age groups (Folia Morphologica,
#   "The role of mandibular morphological markers in determining sex and age", journals.viamedica.pl 104230)
#   gonial angle: 124.6 (PMC7479162, control group, 36 women)
JAW = dict(
    BCW=111.4,       # bicondylar breadth (Anatolian)
    BGW=89.1,        # bigonial breadth (Anatolian)
    BMW=43.7,        # bimental breadth, between the mental foramina (Anatolian)
    RH=48.3,         # ramus height, condylion to gonion (Anatolian)
    RW=29.9,         # minimum ramus breadth (Anatolian)
    SH=30.2,         # symphysis height (Anatolian)
    BODY=87.9,       # mandibular body length, gonion to menton (PMC7479162, women)
    GONIAL=124.6,    # gonial angle (PMC7479162, women)
    ramus_tilt=84.0,     # PROVISIONAL: the ramus's posterior border against the Frankfurt plane
    condyle=(4.0, 11.0),     # PROVISIONAL: the condyle's top (y, z), just in front of the ear opening and 0.5 mm under the Frankfurt plane; the height set so the incisors meet with a 1.5 mm overbite (normal 2 to 3)
)
K_JOIN = 4.0         # EXPERIMENTAL: the blend radius where the face's parts meet the vault, mm
K_CARVE = 1.2        # EXPERIMENTAL: the orbit's carve; small, so the upper margin stays a sharp edge (female)


def sm(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0); return t * t * (3 - 2 * t)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0); return b + (a - b) * h - k * h * (1 - h)


def carve(a, b, k):
    """a with b cut out of it, the edge eased over k"""
    return -smin(-a, b, k)


class Grid:
    def __init__(self, lo, hi, h):
        self.lo = np.array(lo, float); self.h = h; self.n = np.ceil((np.array(hi, float) - self.lo) / h).astype(int) + 1
        self.ax = [self.lo[i] + h * np.arange(self.n[i]) for i in range(3)]

    def slabs(self, step=12):
        """the grid's points in slabs across x: (slice, points (m, 3))"""
        Y, Z = np.meshgrid(self.ax[1], self.ax[2], indexing='ij')
        for i0 in range(0, self.n[0], step):
            xs = self.ax[0][i0:i0 + step]
            P = np.stack(np.broadcast_arrays(xs[:, None, None], Y[None], Z[None]), -1).reshape(-1, 3)
            yield slice(i0, i0 + len(xs)), P

    def field(self, fn, dtype=np.float32):
        F = np.empty(tuple(self.n), dtype)
        for s, P in self.slabs():
            F[s] = fn(P).reshape(-1, self.n[1], self.n[2])
        return F

    def splat(self, F, C, R, margin):
        """F = min(F, exact distance to the balls), written only near each ball"""
        h = self.h
        for c, r in zip(C, R):
            a = np.maximum(np.floor((c - r - margin - self.lo) / h).astype(int), 0); b = np.minimum(np.ceil((c + r + margin - self.lo) / h).astype(int) + 1, self.n)
            if (b <= a).any(): continue
            gx, gy, gz = (self.ax[i][a[i]:b[i]] - c[i] for i in range(3))
            d = np.sqrt(gx[:, None, None] ** 2 + gy[None, :, None] ** 2 + gz[None, None, :] ** 2) - r
            sub = F[a[0]:b[0], a[1]:b[1], a[2]:b[2]]; np.minimum(sub, d, out=sub)


def smooth3(F, passes=2):
    """a [1 2 1]/4 blur along each axis, `passes` times: takes out the ripples a row of balls leaves on a plate and the
    grid's steps (the guides' "smooth before you go finer"), about 0.5 grid steps of rounding per pass"""
    F = F.copy()
    for _ in range(passes):
        for ax in range(3):
            a = np.swapaxes(F, 0, ax); b = a.copy(); b[1:-1] = 0.25 * a[:-2] + 0.5 * a[1:-1] + 0.25 * a[2:]; a[...] = b
    return F


def surface_nets(F, lo, h):
    """the zero surface of F (inside < 0) as quads; returns (V, Q) with outward normals"""
    ins = F < 0; nx, ny, nz = F.shape
    cs = np.zeros((nx - 1, ny - 1, nz - 1), np.uint8)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                cs += ins[dx:nx - 1 + dx, dy:ny - 1 + dy, dz:nz - 1 + dz]
    act = (cs > 0) & (cs < 8); idx = np.argwhere(act); vid = -np.ones(act.shape, np.int32); vid[act] = np.arange(len(idx))
    acc = np.zeros((len(idx), 3)); cnt = np.zeros(len(idx))
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    for a in corners:
        for b in corners:
            if sum(x != y for x, y in zip(a, b)) != 1 or a > b: continue
            fa = F[idx[:, 0] + a[0], idx[:, 1] + a[1], idx[:, 2] + a[2]].astype(float); fb = F[idx[:, 0] + b[0], idx[:, 1] + b[1], idx[:, 2] + b[2]].astype(float)
            m = (fa < 0) != (fb < 0); t = fa[m] / (fa[m] - fb[m])
            acc[m] += np.array(a) + t[:, None] * (np.array(b) - np.array(a)); cnt[m] += 1
    V = lo + h * (idx + acc / cnt[:, None])
    Q = []
    for ax in range(3):
        b_, c_ = (ax + 1) % 3, (ax + 2) % 3
        sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3; sl0[ax] = slice(0, -1); sl1[ax] = slice(1, None)
        ch = ins[tuple(sl0)] != ins[tuple(sl1)]; lowin = ins[tuple(sl0)]
        lim = [slice(None)] * 3; lim[b_] = slice(1, -1); lim[c_] = slice(1, -1)
        e = np.argwhere(ch[tuple(lim)]); e[:, b_] += 1; e[:, c_] += 1
        quad = []
        for ob, oc in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            q = e.copy(); q[:, b_] += ob; q[:, c_] += oc; quad.append(vid[q[:, 0], q[:, 1], q[:, 2]])
        quad = np.stack(quad, 1); flip = ~lowin[e[:, 0], e[:, 1], e[:, 2]]; quad[flip] = quad[flip][:, ::-1]
        Q.append(quad)
    Q = np.concatenate(Q); Q = Q[(Q >= 0).all(1)]
    return V, Q


# ------------------------------------------------------------------------------------------------------------------
# the parts

def temporal_depth(P, C):
    """how far the vault is pressed in for the temporal fossa, mm. The superior temporal line is an ellipse in the side
    view (EXPERIMENTAL fit: it starts behind the orbit's outer rim, arches over the parietal and comes down behind the
    ear, Anatomy4Sculptors and the skull-for-artists notes). The fossa is shallow behind and deep at the front and
    under the cheek's arch, where the temporalis passes (Creative Bloq: "the temporal area is deeper")."""
    y, z = P[:, 1], P[:, 2]
    rho = np.sqrt(((y - 34.0) / 56.0) ** 2 + ((z + 2.0) / 67.0) ** 2); inside = (1 - rho) * 56.0
    d = 1.5 + 4.5 * sm(z, -15, 40) * sm(y, 80, 35) + 3.0 * sm(y, 14, 2) * sm(z, 0, 14) * sm(z, 62, 50)
    u = P - C; side = np.abs(u[:, 0]) / (np.linalg.norm(u, axis=1) + 1e-9)
    return d * sm(inside, 0.0, 7.0) * sm(side, 0.3, 0.6) * sm(z, -60, -40)


def vault_field(L):
    _, _, vf = SL.vault(L, nu=8, nv=6); C = np.array(SL.VAULT_C); rad = vf['rad']
    def f(P):
        u = P - C; n = np.linalg.norm(u, axis=1) + 1e-9
        return n - (rad(u / n[:, None]) - temporal_depth(P, C))
    return f


def ellipsoid(c, r):
    c = np.array(c, float); r = np.array(r, float)
    def f(P):
        q = (P - c) / r; k0 = np.linalg.norm(q, axis=1); k1 = np.linalg.norm(q / r, axis=1); return k0 * (k0 - 1) / (k1 + 1e-9)
    return f


def orbit_cut(L, Ob, O=SL.OTHER):
    """the orbit's cavity: the opening's outline carried straight forward, and back along the orbit's axis (23 degrees
    toward the midline, EyeWiki) to the apex at 45 mm, a little wider just behind the rim"""
    cx, cy = Ob['centre']; a, b = Ob['half']; z0 = float(np.mean(Ob['inner'][:, 2])); t = math.radians(O['orbit_axis']); e = SL.ORBIT_E
    back = np.array([-math.sin(t), 0.0, -math.cos(t)]); side = np.array([math.cos(t), 0.0, -math.sin(t)])
    def f(P):
        sgn = np.sign(P[:, 0]); q = np.c_[np.abs(P[:, 0]) - cx, P[:, 1] - cy, P[:, 2] - z0]
        d = q @ back; u = q @ side; v = q[:, 1]
        s = np.where(d < 0, 1.0, np.where(d < 10, 1 + 0.08 * d / 10, 1.08 * np.clip(1 - (d - 10) / (O['orbit_depth'] - 10), 0.02, 1)))
        rho = (np.abs(u / (a * s)) ** e + np.abs(v / (b * s)) ** e) ** (1 / e)
        return np.maximum((rho - 1) * b * s, L['d'][0] - np.abs(P[:, 0]))      # (the medial walls run straight back, parallel: EyeWiki)
    return f


def nose_opening(L, H=SL.HOWELLS):
    na, rh = L['na'], L['rh']
    def hw(y):
        t = np.clip((y - na[1]) / (rh[1] - na[1]), 0, 1)
        return H['NLB'] / 2 * np.where(t < 0.3, np.sqrt(np.clip(1 - ((0.3 - t) / 0.3) ** 2 * 0.35, 0, 1)), 1 - 0.72 * (np.clip(t - 0.3, 0, 1) / 0.7) ** 1.6)
    def f(P):
        return np.maximum.reduce([np.abs(P[:, 0]) - hw(P[:, 1]), na[1] - P[:, 1], P[:, 1] - (rh[1] - 0.5), 48.0 - P[:, 2]])
    return f


def mirror(fn):
    return lambda P: fn(np.c_[np.abs(P[:, 0]), P[:, 1:]])


def cranium(L, h, rim_r=3.0, sup_front=4.6, G=None):
    """the cranium's field on its grid"""
    t0 = time.time(); Ob = SL.orbit(L, rim_r=rim_r, sup_front=sup_front); _, _, vf = SL.vault(L, nu=8, nv=6)
    G = G or Grid((-76, -48, -96), (76, 126, 106), h)
    A = G.field(vault_field(L))
    core = mirror(ellipsoid((0.0, -8.0, 46.0), (42.0, 28.0, 36.0)))      # (fills behind the face's plates, never in front of them)
    lobes = ellipsoid((0.0, 12.0, 12.0), (48.0, 18.0, 32.0))      # the middle cranial fossae (temporal lobes) widen the skull's floor just above the arch: the fossa's floor sits about 45 mm out (EXPERIMENTAL, from ZYB 125.4 less the arch and the temporalis)
    Bf = G.field(lambda P: np.minimum(core(P), lobes(P)))
    T = np.full(tuple(G.n), 1e3, np.float32)
    C = np.array(SL.VAULT_C)
    def onto(P, inset=0.0):      # onto the vault as carved by the temporal fossa
        Q = vf['onto'](P, 0.0); return vf['onto'](P, inset + temporal_depth(Q, C))
    plates = SL.face_plates(L, Ob, onto)
    for sx in (1, -1):
        p, r = SL._curve(np.r_[Ob['rim'], Ob['rim'][:1]], 4 * len(Ob['rim'])), None
        ang = np.arctan2(p[:, 1] - Ob['centre'][1], p[:, 0] - Ob['centre'][0]); r = rim_r - 1.2 * sm(np.sin(ang), 0.5, 0.95)      # (the upper margin thinner: a sharp edge in women)
        G.splat(T, p * [sx, 1, 1], r, K_JOIN + 1)
        for name, (P, R) in plates.items():
            if name.startswith('_'): continue
            G.splat(T, P * [sx, 1, 1], R, K_JOIN + 1)
    F = smin(smin(A, T, K_JOIN), Bf, K_JOIN)
    del A, T, Bf
    F = smooth3(F, max(1, int(round(1.2 / h))))      # (the union smoothed before the carving, so carved edges stay sharp)
    O = G.field(mirror(orbit_cut(L, Ob))); F = carve(F, O, K_CARVE); del O
    N = G.field(nose_opening(L)); F = carve(F, N, 1.0); del N
    return G, F.astype(np.float32), round(time.time() - t0, 1)


def mandible_landmarks(L, J=JAW):
    """the jaw's points from its measurements: condyle, gonion from the ramus height and tilt, menton from the body
    length and the gonial angle, the chin's height above menton"""
    cy, cz = J['condyle']; xc = J['BCW'] / 2 - 9.0      # (the condyle's centre 9 mm inside its outer pole: the head is 9 mm in half-width)
    co = np.array([xc, cy - 4.5, cz])      # (its top, condylion, at cy)
    t = math.radians(J['ramus_tilt']); xg = J['BGW'] / 2 - 4.6; side = math.sqrt(J['RH'] ** 2 - (xc - xg) ** 2)      # (gonion's bar centre 4.6 mm inside the bone's outer face)
    go = np.array([xg, cy - side * math.sin(t), cz + side * math.cos(t)])
    up = math.radians(180 - J['ramus_tilt']); body = up - math.radians(J['GONIAL'])      # (the body's direction in the side view, from forward)
    sb = math.sqrt(J['BODY'] ** 2 - xg ** 2); me = np.array([0.0, go[1] + sb * math.sin(body), go[2] + sb * math.cos(body)])
    idn = me + [0, J['SH'], 3.0]; pog = me + [0, 7.0, 4.5]      # infradentale above menton by the symphysis height; pogonion (PROVISIONAL forward set)
    cor = np.array([xc - 4.0, -6.0, 32.0])      # the coronoid's tip, under the cheek's arch (PROVISIONAL)
    return dict(co=co, go=go, me=me, id=idn, pog=pog, cor=cor)


def mandible(L, h, J=JAW, G=None):
    t0 = time.time(); M = mandible_landmarks(L, J); co, go, me, idn, pog, cor = (M[k] for k in ('co', 'go', 'me', 'id', 'pog', 'cor'))
    G = G or Grid((-62, -100, -4), (62, 12, 100), h); T = np.full(tuple(G.n), 1e3, np.float32); cv = SL._curve
    lower = cv([me * [0, 1, 1], me + [J['BMW'] / 2 - 4.0, 1.5, -10.0], (me + go) / 2 + [8.0, 0, 0], go + [0, 3.0, 2.0]], 40)      # the lower border, menton to gonion
    alv = cv([idn * [0, 1, 1] + [0, -3.8, -1.5], idn + [J['BMW'] / 2 - 6.0, -4.8, -6.0], idn + [J['BMW'] / 2 + 4.0, -7.0, -30.0], [go[0] - 5.0, go[1] + 27.0, go[2] + 24.0]], 40)      # (the bar's top at the alveolar margin)
    body = SL._loft(lower, alv, 16, 5.4, 3.8)      # (the lower border thick and round, the alveolar part thinner)
    post = cv([go + [0, 3.0, 2.0], (go + co) / 2 + [0, 0, 1.0], co + [0, -7.0, 1.0]], 24)
    ant = cv([alv[-1], (alv[-1] + cor) / 2 + [0, 0, -3.0], cor], 24)
    rp, rr = [], []
    for j in range(13):      # the ramus: posterior border to anterior border, the sigmoid notch sagging between the top ends
        s = j / 12
        for i, (a, b) in enumerate(zip(post, ant)):
            tt = i / (len(post) - 1); p = a * (1 - s) + b * s; p[1] -= 11.0 * 4 * s * (1 - s) * tt ** 3; rp.append(p); rr.append(3.0)
    out = dict(body=body, ramus=(np.array(rp), np.array(rr)), chin=(np.array([pog + [0, 0, -4.5]]), np.array([5.0])))
    for sx in (1, -1):
        for name, (P, R) in out.items():
            G.splat(T, P * [sx, 1, 1], R, K_JOIN + 1)
    cond = mirror(ellipsoid(co, (9.0, 4.5, 5.0)))
    ment = ellipsoid(pog + [0, 3.0, -4.0], (13.0, 9.0, 5.0))      # the mental protuberance: a low triangle-ish mound, rounder and more pointed in women (Anatomy4Sculptors)
    F = smin(smin(T, G.field(cond), 2.0), G.field(ment), 4.0); F = smooth3(F, max(1, int(round(1.2 / h))))
    return G, F.astype(np.float32), M, round(time.time() - t0, 1)


# ------------------------------------------------------------------------------------------------------------------
# the teeth: crowns only, each an ellipsoid of its measured size, laid side by side along the dental arch

# crown sizes, mm: (mesiodistal width, labiolingual depth, crown height), central incisor to second molar.
# Standard means (Wheeler's Dental Anatomy, as tabulated by Ash and Nelson): upper 8.5/7/10.5, 6.5/6/9, 7.5/8/10,
# 7/9/8.5, 6.5/9/8.5, 10/11/7.5, 9/11/7; lower 5/6/9, 5.5/6/9.5, 7/7.5/11, 7/7.5/8.5, 7/8/8, 11/10.5/7.5, 10.5/10/7.
TEETH = dict(
    upper=[(8.5, 7.0, 10.5), (6.5, 6.0, 9.0), (7.5, 8.0, 10.0), (7.0, 9.0, 8.5), (6.5, 9.0, 8.5), (10.0, 11.0, 7.5), (9.0, 11.0, 7.0)],
    lower=[(5.0, 6.0, 9.0), (5.5, 6.0, 9.5), (7.0, 7.5, 11.0), (7.0, 7.5, 8.5), (7.0, 8.0, 8.0), (11.0, 10.5, 7.5), (10.5, 10.0, 7.0)],
)


def tooth_row(L, J):
    """(centre, tangent, size, up) for every crown, both arches, +x side; the arch is the tooth row's curve, the crowns'
    roots at the alveolar margin (prosthion, infradentale), the crowns' widths summed along it"""
    pr = L['pr']; out = []
    ua = SL._curve([pr + [0, 0, -3.0], [9.0, pr[1], pr[2] - 6.0], [17.0, pr[1] + 0.5, pr[2] - 12.0], [24.5, pr[1] + 1.5, pr[2] - 24.0], [27.0, pr[1] + 2.0, pr[2] - 44.0]], 400)
    idn = J['id']
    la = SL._curve([idn + [0, 0, -5.5], [8.0, idn[1], idn[2] - 9.5], [15.5, idn[1] - 0.5, idn[2] - 15.0], [22.5, idn[1] - 1.5, idn[2] - 27.0], [25.5, idn[1] - 2.0, idn[2] - 47.0]], 400)
    for name, arc, sgn in (('upper', ua, -1), ('lower', la, 1)):
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(arc, axis=0), axis=1))]; s0 = 0.0
        for w, dep, ht in TEETH[name]:
            i = int(np.searchsorted(d, s0 + w / 2)); i = min(i, len(arc) - 2); t = arc[i + 1] - arc[i]; t /= np.linalg.norm(t)
            c = arc[i] + [0, sgn * ht / 2, 0]; out.append((name, c, t, (w / 2, dep / 2, ht / 2))); s0 += w
    return out


def teeth(L, h, G=None):
    t0 = time.time(); J = mandible_landmarks(L); rows = tooth_row(L, J)
    G = G or Grid((-34, -70, 30), (34, -26, 100), h)
    def f(P):
        Pm = np.c_[np.abs(P[:, 0]), P[:, 1:]]; best = np.full(len(P), 1e3)
        for name, c, t, (a, b, cc) in rows:
            n = np.array([-t[2], 0.0, t[0]]); q = Pm - c; loc = np.c_[q @ t, q[:, 1], q @ n]
            best = np.minimum(best, ellipsoid((0, 0, 0), (a, cc, b))(loc))
        return best
    F = G.field(f)
    return G, F, round(time.time() - t0, 1)


# ------------------------------------------------------------------------------------------------------------------
# the gauge: the built bone read back against the measurements

EYE = dict(globe_d=24.2, bulge=1.13)      # the eyeball (Bekerman et al. 2014) and the cornea's rise out of it (7.8 mm radius, 11.7 mm across)


def gauge(V, Vm, L, rim_r=3.0, sup_front=4.6, H=SL.HOWELLS):
    """V, Vm: the cranium's and the jaw's vertices in the landmark frame"""
    P = V; out = {}; Ob = SL.orbit(L, rim_r=rim_r, sup_front=sup_front); cx, cy = Ob['centre']; a, b = Ob['half']; apex = float(L['cornea'][2])
    mid = np.abs(P[:, 0]) < 1.5; up = P[:, 1] > L['n'][1] + 3.0
    def breadth(m): return round(float(2 * np.abs(P[m, 0]).max()), 1) if m.any() else None
    stz = float(np.interp(H['STB'] / 2, [0, 60], [L['br'][2], L['br'][2] + 25]))      # (the coronal suture, bregma down and forward: PROVISIONAL)
    out['skull'] = {
        'length GOL': (round(float(P[mid & up, 2].max() - P[mid & up, 2].min()), 1), H['GOL']),
        'breadth XCB': (breadth(P[:, 1] > 20), H['XCB']),
        'vertex above the ear axis VRR': (round(float(np.hypot(P[mid & up, 1], P[mid & up, 2]).max()), 1), H['VRR']),
        'cheekbones across ZYB': (breadth((P[:, 1] < 12) & (P[:, 1] > -12) & (P[:, 2] > 10) & (P[:, 2] < 50)), H['ZYB']),
        'least forehead breadth (at y %.0f, z %.0f)' % (L['ft'][1], L['ft'][2]): (breadth((np.abs(P[:, 1] - L['ft'][1]) < 1.5) & (np.abs(P[:, 2] - L['ft'][2]) < 1.5)), '%.0f PROVISIONAL' % SL.OTHER['wfb']),
        'face height nasion to prosthion NPH': (round(float(L['n'][1] - L['pr'][1]), 1), H['NPH']),
    }
    rim = {}
    for name, (dx, dy), src in (('lateral (ectoconchion)', (a, 0), L['ek'][2] - apex), ('upper', (0, b), sup_front), ('medial (dacryon; the gauge reads the frontal process just in front of it)', (-a, 0), L['d'][2] - apex), ('lower (zygoorbitale)', (0, -b), L['zo'][2] - apex)):
        m = (np.abs(P[:, 0] - (cx + dx + np.sign(dx) * 1.0)) < 1.0) & (np.abs(P[:, 1] - (cy + dy + np.sign(dy) * 1.0)) < 1.0) & (P[:, 2] > apex - 30)
        rim[name] = (round(float(P[m, 2].max() - apex), 2) if m.any() else None, round(float(src), 2))
    out['rim front against the cornea, mm (+ in front): built, target'] = rim
    row = P[(np.abs(P[:, 1] - cy) < 0.8) & (P[:, 0] > 0) & (P[:, 2] > apex - 18)]; col = P[(np.abs(P[:, 0] - cx) < 0.8) & (P[:, 2] > apex - 8) & (np.abs(P[:, 1] - cy) < 30)]
    inl = row[row[:, 0] < cx, 0]; oul = row[row[:, 0] > cx, 0]; top = col[col[:, 1] > cy, 1]; bot = col[col[:, 1] < cy, 1]
    out['orbit opening (built, measured)'] = dict(width=(round(float(oul.min() - inl.max()), 1) if len(inl) and len(oul) else None, round(2 * a, 1)),
                                                  height=(round(float(top.min() - bot.max()), 1) if len(top) and len(bot) else None, H['OBH']))
    c = np.array([L['cornea'][0], L['cornea'][1], apex - EYE['globe_d'] / 2 - EYE['bulge']]); d = np.linalg.norm(P - c, axis=1)
    out['eye'] = dict(pupils_apart=(round(float(2 * c[0]), 1), '61.7 (women, Dodgson 2004)'), nearest_bone_to_the_ball=round(float(d.min() - EYE['globe_d'] / 2), 2))
    zo, zt = L['zo'], L['zt']; e = (zt - zo) / np.linalg.norm(zt - zo); nn = np.array(SL.ZYG['out'], float); nn /= np.linalg.norm(nn)
    C_ = P[(P[:, 0] > 30) & (P[:, 1] < zo[1] + 6) & (P[:, 1] > -22)]; q = C_ - zo; t = q @ e; dd = (q - np.outer(t, e)) @ nn
    okm = (t > 0) & (t < np.linalg.norm(zt - zo))
    Jb = P[(np.abs(P[:, 1] - L['ju'][1]) < 1.0) & (np.abs(P[:, 2] - L['ju'][2]) < 1.5)]
    out['cheekbone (built, measured)'] = dict(malar_subtense=(round(float(dd[okm].max()), 1), H['MLS']), bijugal=(round(float(2 * Jb[:, 0].max()), 1) if len(Jb) else None, H['JUB']),
                                              bimaxillary_at_zygomaxillare=(round(float(2 * P[(np.abs(P[:, 1] - L['zm'][1]) < 1.0) & (np.abs(P[:, 2] - L['zm'][2]) < 1.5), 0].max()), 1), H['ZMB']))
    arch = (np.abs(P[:, 2] - 28) < 1.0) & (np.abs(P[:, 1] + 2) < 1.0); wall = (np.abs(P[:, 2] - 28) < 1.0) & (np.abs(P[:, 1] - 8) < 1.5) & (P[:, 0] > 0)
    out['gap inside the cheek arch (arch outer, cranial wall), mm'] = (round(float(P[arch, 0].max()), 1) if arch.any() else None, round(float(P[wall, 0].max()), 1) if wall.any() else None)
    J = mandible_landmarks(L); Q = Vm
    out['jaw (built, measured)'] = dict(
        bicondylar=(round(float(2 * Q[Q[:, 1] > -12, 0].max()), 1), JAW['BCW']), bigonial=(round(float(2 * Q[np.abs(Q[:, 1] - J['go'][1]) < 3, 0].max()), 1), JAW['BGW']),
        teeth_gap_prosthion_to_infradentale=(round(float(L['pr'][1] - J['id'][1]), 1), '17.5 (incisor crowns 10.5 and 9, less 2 overbite)'))
    return out


# ------------------------------------------------------------------------------------------------------------------
# checks: clay previews from the mesh, sections from the field

def normals(V, Q):
    T = np.r_[Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]; n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N = np.zeros_like(V)
    for k in range(3): np.add.at(N, T[:, k], n)
    return N / (np.linalg.norm(N, axis=1)[:, None] + 1e-12)


def clay(parts, az, el, size=700, width=240.0, at=(0, 40, 10)):
    """an orthographic clay picture from the meshes' vertices (dense enough at 0.6 mm to splat), z-buffered"""
    a, e = math.radians(az), math.radians(el)
    R1 = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]]); R2 = np.array([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]])
    R = R2 @ R1; img = np.full((size, size), 0.42); zb = np.full((size, size), -1e9); s = size / width; L = np.array([-0.45, 0.55, 0.7]); L /= np.linalg.norm(L)
    for V, Q, tone in parts:
        N = normals(V, Q); P = (V - at) @ R.T; Nn = N @ R.T
        px = np.round(size / 2 + P[:, 0] * s).astype(int); py = np.round(size / 2 - P[:, 1] * s).astype(int)
        sh = tone * (0.25 + 0.75 * np.clip(Nn @ L, 0, 1)) + 0.08 * np.clip(Nn[:, 2], 0, 1)
        for ox in (0, 1):
            for oy in (0, 1):
                x = px + ox; y = py + oy; ok = (x >= 0) & (x < size) & (y >= 0) & (y < size) & (Nn[:, 2] > -0.2)
                x, y, z, c = x[ok], y[ok], P[ok, 2], sh[ok]; o = np.lexsort((z, y * size + x)); k = y[o] * size + x[o]
                last = np.r_[k[1:] != k[:-1], True]; k = k[last]; z = z[o][last]; c = c[o][last]
                m = z > zb.flat[k]; zb.flat[k[m]] = z[m]; img.flat[k[m]] = c[m]
    return img


def main(out, h=0.6):
    os.makedirs(out, exist_ok=True); L, resid = SL.landmarks(); rep = {}
    G, F, tc = cranium(L, h); V, Q = surface_nets(F, G.lo, G.h); rep['cranium'] = dict(seconds=tc, vertices=len(V), faces=len(Q))
    Gm, Fm, M, tm = mandible(L, h); Vm, Qm = surface_nets(Fm, Gm.lo, Gm.h); rep['mandible'] = dict(seconds=tm, vertices=len(Vm), faces=len(Qm))
    Gt, Ft, tt = teeth(L, min(h, 0.5)); Vt, Qt = surface_nets(Ft, Gt.lo, Gt.h); rep['teeth'] = dict(seconds=tt, vertices=len(Vt))
    np.savez_compressed(os.path.join(out, 'skull_sdf.npz'), V=V, Q=Q, Vm=Vm, Qm=Qm, Vt=Vt, Qt=Qt)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    parts = [(V, Q, 0.85), (Vm, Qm, 0.78), (Vt, Qt, 0.95)]
    fig, axs = plt.subplots(2, 3, figsize=(18, 12))
    for ax, (name, az, el, w, at) in zip(axs.flat, (('front', 0, 0, 240, (0, 30, 10)), ('three quarter', 35, 0, 240, (0, 30, 10)), ('profile', 90, 0, 240, (0, 30, 10)),
                                               ('back quarter', 150, 10, 240, (0, 30, 10)), ('orbit, three quarter', 40, 5, 90, (30, 15, 65)), ('from below', 0, -70, 240, (0, 0, 10)))):
        ax.imshow(clay(parts, az, el, width=w, at=at, size=700 if w > 100 else 260), cmap='gray', vmin=0, vmax=1); ax.set_title('TEST DRAFT (numpy preview): ' + name); ax.axis('off')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'preview.png'), dpi=60); plt.close(fig)
    # sections: the midline, through the orbit's centre (x), the orbit's centre height (y), and across the temples
    fig, axs = plt.subplots(2, 2, figsize=(16, 14)); ax_ = G.ax
    def cut(ax, axis, val, title):
        i = int(round((val - G.lo[axis]) / G.h)); S = np.take(F, i, axis=axis); o = [0, 1, 2]; o.remove(axis)
        ext = [ax_[o[1]][0], ax_[o[1]][-1], ax_[o[0]][0], ax_[o[0]][-1]]
        ax.contourf(ax_[o[1]], ax_[o[0]], S, [-1e9, 0], colors=['#d8d2c4']); ax.contour(ax_[o[1]], ax_[o[0]], S, [0], colors='k', linewidths=0.8); ax.set_aspect('equal'); ax.grid(alpha=0.3); ax.set_title(title)
        return o
    cut(axs[0, 0], 0, 0.0, 'midline (z forward, y up)'); cut(axs[0, 1], 0, float(L['cornea'][0]), 'through the pupil (x %.1f)' % L['cornea'][0])
    cut(axs[1, 0], 1, float(L['orbit_centre_y']), 'level with the orbit centre (z across the page, x up)'); cut(axs[1, 1], 2, 40.0, 'across the temples at z 40 (y across the page, x up)')
    for ax in axs.flat[:2]:
        for k in ('n', 'g', 'rh', 'ss', 'pr', 'cornea', 'zo'):
            ax.plot(L[k][2], L[k][1], 'r.'); ax.annotate(k, (L[k][2], L[k][1]), fontsize=8, color='r')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'sections.png'), dpi=60); plt.close(fig)
    rep['gauge'] = gauge(V, Vm, L)
    json.dump(rep, open(os.path.join(out, 'sdf_report.json'), 'w'), indent=1); print(json.dumps(rep, indent=1))
    return V, Q, Vm, Qm


if __name__ == '__main__':
    h = float(sys.argv[sys.argv.index('--h') + 1]) if '--h' in sys.argv else 0.6
    main(sys.argv[1], h)
