"""The eye ray tracer's scene stage: one description of the eye that both renderers read (the Rust tracer, eye_rt, and
the Cycles benchmark, blender/face/eye_rt_cycles.py), so a benchmark compares renderers and not two scenes.

    python3 tools/solvers/face/eye_rt/scene.py BUNDLE.npz GEO.json.gz OUT [--pupil-lum 100] [--iris warden]

BUNDLE is the eye's Cycles bundle (tools/face-creator/eye_truth_export.py, for the T1 build
/mnt/project-files/eye-catchlight/truth/T1.npz): the skin within 70 mm of the eye with the conjunctiva's and the
caruncle's weights, the eyeball's centre, radius and axis, and the page's lights. GEO is the same build's geo.json
(its lid_tag gives the lash row each lash grows from).

What OUT holds (all mm, the page's frame: x to the figure's left, y up, z forward):
  scene.json       eye frame and optics, lights, cameras, materials, pupil, the file table below
  skin.*           the skin mesh with per-point albedo and wetness (the bundle's, tinted as eye_truth.py tints it)
  lash.*           the lashes as thin tubes, grown on the lid's lash row (eye_lashes.py's numbers, its sources)
  iris.*           the iris albedo (linear) and relief height, already remapped for the pupil's size
  eyeparts.*       the analytic eye as meshes, for Cycles only (the Rust tracer intersects the shapes themselves)

The eye's optics are the catchlight study's (docs/face/eye-catchlight-study.md): a conicoid cornea (apex radius 7.8 mm,
Q -0.25; Nishino and Nayar 2006), back radius 6.5 mm, 0.55 mm thick, chamber 3.05 mm (Escudero-Sanz and Navarro 1999),
indices 1.376 and 1.336 (Navarro), tear film 1.336 as the reflecting surface. The globe radius and axis are the build's.

Stages: one, cached under OUT keyed on its inputs (the bundle and geo by value, the parameters, this file's code).
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, os.path.join(REPO, 'blender', 'face'))
sys.path.insert(0, os.path.join(REPO, 'tools', 'hair'))

KP = 219 / 8.6      # page units to mm

OPTICS = dict(
    limbus_r=5.85,                       # the creator's corneal radius (11.7 mm across); the build's iris measures 11.7
    cornea_R=7.8, cornea_Q=-0.25,        # Nishino and Nayar 2006 (IJCV 70:23): apex 7.8 mm, eccentricity 0.5. The apex radius and
                                         # height are then FIT to the build's own cornea (fit_cornea), Q kept: the lids were
                                         # solved on that surface, and a cornea 0.14 mm behind it showed the lid lining through
    back_R=6.5, cornea_t=0.55,           # Escudero-Sanz and Navarro 1999
    chamber=3.05,                        # anterior chamber depth, Navarro (iris 3.6 mm behind the apex)
    n_tear=1.336, n_cornea=1.376, n_aqueous=1.336,
    limbus_w=1.0,                        # GUESSED: the band over which the white laps onto the cornea (Berard et al. 2014: "smoothly")
    sclera=[236, 230, 222],              # sRGB, eye_truth.py's white (the creator's cream); GUESSED as an albedo
    rim=[0.30, 0.22, 0.20],              # GUESSED: the chamber's wall past the iris root, linear
    relief_mm=0.25,                      # GUESSED in iris_colour.py (RELIEF_MM): the iris relief's full height range
)

# The Warden's iris: green-hazel (tools/face-creator/apply-warden-iris.py), root to pupil, sRGB
WARDEN_RAMP = [[55, 64, 47], [70, 101, 81], [97, 127, 92], [131, 131, 86], [166, 135, 80]]
WARDEN_RING = [120, 92, 52]              # GUESSED: a brown peripupillary ring (Liu et al. 2010: "an inner brown ring"); iris_tex's
                                         # default ring tint is the old violet

# Pupil from the light (Watson and Yellott 2012, J Vision 12(10):12, the unified formula): diameter from the adapting
# luminance L (cd/m^2), the field's area a (deg^2), age y and the number of eyes. The scene's light is in arbitrary units,
# so the adapting luminance is a parameter (--pupil-lum), not read off the render.
PUPIL = dict(lum=100.0, field_deg=60.0, age=28.0, eyes=2)      # GUESSED: a lit interior, a 60 degree field, the Warden 28
TEX_PUPIL = 2.0                         # iris_tex.py draws the pupil at 2.0 mm radius

LASH = dict(        # eye_lashes.py's numbers and sources (Aumond and Bitton 2018; Na et al. 2006; Amador et al. 2015)
    n_up=125, n_lo=78, len_up=8.9, len_lo=6.5, len_end=0.6, len_sd=0.12, diam=0.061, taper_from=0.55,
    punctum_up=6.0, punctum_lo=6.5, lift_up=25.0, curl_up=75.0, lift_lo=10.0, curl_lo=35.0, curl_sd=0.18,
    fan_nasal=-20.0, fan_temporal=38.0, fan_sd=7.0, strip=0.6,
    colour=[0.030, 0.020, 0.016], sides=5, segs=10)

CAMERAS = [         # orthographic; name, centre offset from the eye centre in the page frame (mm), width (mm), aspect, yaw (deg, + to the temple)
    dict(name='eye', off=[0.0, 0.0, 0.0], width=44.0, aspect=0.66, yaw=0.0),          # eye_truth.py's two shots
    dict(name='corner', off=[9.5, -1.0, 0.0], width=16.0, aspect=0.75, yaw=0.0),      # (x off is -side * 9.5: toward the nose)
    dict(name='iris', off=[0.0, 0.0, 0.0], width=16.0, aspect=0.75, yaw=0.0),
    dict(name='q34', off=[0.0, 0.0, 0.0], width=30.0, aspect=0.75, yaw=35.0),
    dict(name='side', off=[0.0, 0.0, 0.0], width=30.0, aspect=0.75, yaw=75.0),
]


def lin(c):
    c = np.asarray(c, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def pupil_diameter(L, field_deg, age, eyes):
    """Watson and Yellott 2012, eq. 21 with the Stanley and Davies formula (ages 20 to 83)"""
    a = math.pi * (field_deg / 2) ** 2
    F = L * a * (1.0 if eyes == 2 else 0.1)
    sd = lambda x: 7.75 - 5.75 * (x / 846) ** 0.41 / ((x / 846) ** 0.41 + 2)      # noqa: E731
    D = sd(F)
    return D + (age - 28.58) * (0.02132 - 0.009562 * D)


def eye_frame(ax, side):
    """local frame: z the eye's axis, x toward the nose, y up"""
    z = unit(ax); nasal = np.array([-side, 0.0, 0.0])
    x = unit(nasal - (nasal @ z) * z); y = np.cross(z, x)
    if y[1] < 0: y = -y; x = -x
    return x, y, z


def conic_sag(r, R, Q):
    r = np.asarray(r, float)
    return r * r / R / (1 + np.sqrt(np.maximum(1 - (1 + Q) * r * r / R ** 2, 1e-12)))


def fit_cornea(EV, c, frame, R_globe, O, rmax=5.3):
    """the build's cornea as a conicoid of the given asphericity Q: apex height and apex radius by least squares
    (Gauss-Newton) over the eyeball's points inside rmax; the limbus where the cap meets the globe"""
    P = np.asarray(EV, float) - c; L = np.c_[P @ frame[0], P @ frame[1], P @ frame[2]]
    r = np.hypot(L[:, 0], L[:, 1]); m = (r < rmax) & (L[:, 2] > 0); r, z = r[m], L[m, 2]
    Q = O['cornea_Q']; x = np.array([z.max(), O['cornea_R']])
    for _ in range(30):
        f = x[0] - conic_sag(r, x[1], Q) - z
        h = 1e-6; J = np.c_[np.ones_like(r), -(conic_sag(r, x[1] + h, Q) - conic_sag(r, x[1] - h, Q)) / (2 * h)]
        step = np.linalg.lstsq(J, -f, rcond=None)[0]; x = x + step
        if np.abs(step).max() < 1e-10: break
    res = x[0] - conic_sag(r, x[1], Q) - z
    lo, hi = 3.0, min(R_globe, x[1] / math.sqrt(max(1 + Q, 1e-9))) - 1e-6      # the cap meets the globe: bisection
    g = lambda q: x[0] - float(conic_sag(q, x[1], Q)) - math.sqrt(R_globe ** 2 - q * q)      # noqa: E731
    for _ in range(80):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if g(mid) > 0 else (lo, mid)
    return dict(za=float(x[0]), R=float(x[1]), limbus_r=0.5 * (lo + hi), rms_mm=float(np.sqrt(np.mean(res ** 2))), max_mm=float(np.abs(res).max()), points=int(m.sum()))


def optics_geometry(R, O):
    zl = math.sqrt(R * R - O['limbus_r'] ** 2)
    sag = float(conic_sag(O['limbus_r'], O['cornea_R'], O['cornea_Q']))
    za = zl + sag; zb = za - O['cornea_t']; zi = zb - O['chamber']
    # where the cornea's back sphere meets the iris plane: the chamber's rim (the angle)
    h = zb - zi; rc = math.sqrt(max(O['back_R'] ** 2 - (O['back_R'] - h) ** 2, 0))
    return dict(zl=zl, sag=sag, za=za, zb=zb, zi=zi, chamber_r=rc)


def drop_inside_eye(V, F, c, frame, R, O, G, tol=0.01):
    """skin triangles that lie inside the eye (all three corners more than tol under the cornea's or the globe's
    surface), dropped. The build's lining rows run up to 0.7 mm inside the globe under each lid: an opaque eyeball
    hides them, but a clear cornea shows them through the glass (Cycles drew them as orange bands above and below the
    iris). Moving them out onto the surface left skin-coloured flaps at the corners, so both renderers get the mesh
    without them, and the count and depths are reported: it is a fault of the build, not fixed there."""
    L = np.c_[(V - c) @ frame[0], (V - c) @ frame[1], (V - c) @ frame[2]]; r = np.hypot(L[:, 0], L[:, 1])
    surf = np.where(r < O['limbus_r'], G['za'] - conic_sag(np.minimum(r, O['limbus_r']), O['cornea_R'], O['cornea_Q']), np.sqrt(np.maximum(R * R - r * r, 0)))
    depth = np.where((L[:, 2] > G['zi']) & (r < R), surf - L[:, 2], -1.0)
    inside = depth > tol; drop = inside[F].sum(1) >= 3
    rep = dict(points_inside=int(inside.sum()), depth_median_mm=float(np.median(depth[inside])) if inside.any() else 0.0,
               depth_max_mm=float(depth.max()), triangles_dropped=int(drop.sum()), tolerance_mm=tol)
    return F[~drop], rep


def iris_texture(ramp, ring, pupil_r, size):
    import iris_tex
    p = dict(size=size, **({'ring_tint': ring} if ring else {}))
    b = iris_tex.build(p, ramp)
    alb, hgt, half = b['albedo'].astype(np.float32), b['height'].astype(np.float32), float(b['half'])
    if abs(pupil_r - TEX_PUPIL) > 1e-6:
        # the stroma stretched or gathered between the pupil and the limbus, linearly by radius (GUESSED: the real
        # iris folds unevenly as it moves; Wyatt 1995 measured the pupil's shape, not the stroma's map)
        li = iris_tex.P['limbus']; n = alb.shape[0]; axv = np.linspace(-half, half, n); X, Y = np.meshgrid(axv, axv); r = np.hypot(X, Y)
        rs = np.where(r >= li, r, np.where(r <= pupil_r, r * TEX_PUPIL / max(pupil_r, 1e-6), TEX_PUPIL + (r - pupil_r) * (li - TEX_PUPIL) / (li - pupil_r)))
        k = np.where(r > 1e-9, rs / np.maximum(r, 1e-9), 1.0); xs, ys = X * k, Y * k
        fi = (xs + half) / (2 * half) * (n - 1); fj = (ys + half) / (2 * half) * (n - 1)
        i0 = np.clip(np.floor(fi).astype(int), 0, n - 2); j0 = np.clip(np.floor(fj).astype(int), 0, n - 2); u = np.clip(fi - i0, 0, 1); v = np.clip(fj - j0, 0, 1)
        bil = lambda A: ((A[j0, i0].T * (1 - u).T * (1 - v).T).T + (A[j0, i0 + 1].T * u.T * (1 - v).T).T      # noqa: E731
                         + (A[j0 + 1, i0].T * (1 - u).T * v.T).T + (A[j0 + 1, i0 + 1].T * u.T * v.T).T)
        alb = bil(alb).astype(np.float32); hgt = bil(hgt).astype(np.float32)
    return alb, hgt, half


def lashes(V, lid, c, frame, P, seed=11):
    """lashes as circular arcs from the lash row (eye_lashes.lash_strands' rule on the build's own lash row): lift at the
    root, curl to the tip, the planes fanned along the lid, outer lashes swept to the temple"""
    rng = np.random.default_rng(seed); ex_, ey_, ez_ = frame
    nth, i0, wet, lr, en, exc = lid['nth'], lid['i0'], lid['wet'], lid['lash'], lid['en'], lid['ex']
    row = lambda r: V[i0 + r * nth: i0 + (r + 1) * nth]      # noqa: E731
    L0, L1 = row(lr), row(lr + 1)
    # the two lids: walk the ring from the outer corner to the inner one each way
    def walk(a, b, step):
        out = [a]
        while out[-1] != b: out.append((out[-1] + step) % nth)
        return np.array(out)
    paths = [walk(exc, en, 1), walk(exc, en, -1)]
    ymid = [float(((L0[p] - c) @ ey_).mean()) for p in paths]
    up_path, lo_path = (paths[0], paths[1]) if ymid[0] > ymid[1] else (paths[1], paths[0])
    strands = []; info = {}
    for top, path in ((True, up_path), (False, lo_path)):
        pts = L0[path]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]; S = s[-1]
        stop = S - (P['punctum_up'] if top else P['punctum_lo'])      # no lashes nasal of the punctum
        n = P['n_up'] if top else P['n_lo']
        u = np.sort((np.arange(n) + rng.uniform(0.1, 0.9, n)) / n) * (stop - 0.6) / S + 0.6 / S      # along the lid, 0 temple, 1 nose
        sv = u * S; k = np.clip(np.searchsorted(s, sv) - 1, 0, len(s) - 2); f = ((sv - s[k]) / np.maximum(s[k + 1] - s[k], 1e-9))[:, None]
        a0 = L0[path[k]] * (1 - f) + L0[path[k + 1]] * f; a1 = L1[path[k]] * (1 - f) + L1[path[k + 1]] * f
        w = rng.uniform(0, 1, n)[:, None] * P['strip'] / np.maximum(np.linalg.norm(a1 - a0, axis=1, keepdims=True), 1e-6)
        p0 = a0 + np.clip(w, 0, 1) * (a1 - a0)      # roots in rows on the lip, between the lash row and the plate
        t = unit(L0[path[k + 1]] - L0[path[k]])      # along the lid toward the nose
        rad = unit(p0 - c); outd = unit(rad - (rad * t).sum(1)[:, None] * t)
        upd = np.cross(outd, t); sgn = np.sign((upd @ ey_)) * (1 if top else -1); upd = upd * sgn[:, None]      # away from the opening
        lift = np.radians(P['lift_up'] if top else P['lift_lo']) * (1 + 0.25 * rng.normal(0, 1, n))
        d0 = unit(outd * np.cos(lift)[:, None] - upd * np.sin(lift)[:, None])
        fan = np.radians(P['fan_temporal'] + (P['fan_nasal'] - P['fan_temporal']) * u + rng.normal(0, P['fan_sd'], n))
        side = np.cross(upd, d0); sg = -np.sign((side * t).sum(1))[:, None]
        d0 = unit(d0 * np.cos(fan)[:, None] + sg * side * np.sin(fan)[:, None])
        axis = unit(np.cross(d0, upd))
        turn = np.radians(P['curl_up'] if top else P['curl_lo']) * np.clip(1 + P['curl_sd'] * rng.normal(0, 1, n), 0.4, 1.6)
        bell = P['len_end'] + (1 - P['len_end']) * np.sin(np.pi * np.clip(u, 0, 1)) ** 0.8
        length = (P['len_up'] if top else P['len_lo']) * bell * np.clip(1 + P['len_sd'] * rng.normal(0, 1, n), 0.5, 1.25)
        m = P['segs'] + 1; sp = np.linspace(0, 1, m)[None, :, None]; a = turn[:, None, None] * sp
        sidev = np.cross(axis, d0)[:, None, :]; Lr = (length / np.where(np.abs(turn) < 1e-4, 1e-4, turn))[:, None, None]
        arc = p0[:, None, :] + Lr * (np.sin(a) * d0[:, None, :] + (1 - np.cos(a)) * sidev)
        strands.append(arc)
        info['upper' if top else 'lower'] = dict(count=int(n), length_mm=[float(length.min()), float(np.median(length)), float(length.max())],
                                                 curl_deg_median=float(np.degrees(np.median(turn))))
    arcs = np.concatenate(strands)
    # tubes: `sides` around, tapering past taper_from
    ns, m = P['sides'], arcs.shape[1]; wv = np.linspace(0, 1, m)
    radius = 0.5 * P['diam'] * np.where(wv < P['taper_from'], 1.0, np.clip((1 - wv) / (1 - P['taper_from']), 0.05, 1))
    T = np.gradient(arcs, axis=1); T = unit(T)
    ref = np.where(np.abs(T[..., 1:2]) < 0.9, np.array([0, 1.0, 0]), np.array([1.0, 0, 0]))
    N1 = unit(np.cross(T, ref)); N2 = np.cross(T, N1)
    ang = np.linspace(0, 2 * np.pi, ns, endpoint=False)
    ring = arcs[:, :, None, :] + radius[None, :, None, None] * (np.cos(ang)[None, None, :, None] * N1[:, :, None, :] + np.sin(ang)[None, None, :, None] * N2[:, :, None, :])
    nl = len(arcs); Vl = ring.reshape(-1, 3)
    F = []
    for i in range(m - 1):
        for j in range(ns):
            a_, b_ = i * ns + j, i * ns + (j + 1) % ns; c_, d_ = a_ + ns, b_ + ns
            F += [[a_, b_, d_], [a_, d_, c_]]
    F = np.array(F); Fl = (F[None] + (np.arange(nl) * m * ns)[:, None, None]).reshape(-1, 3)
    return Vl.astype(np.float32), Fl.astype(np.uint32), info


def eye_meshes(c, frame, R, O, G, nr=96, nt=256):
    """the analytic eye as meshes for Cycles: sclera (globe outside the limbus), cornea (front conicoid, back sphere,
    the wall between their rims), aqueous (the back sphere's cap above the iris plane, closed by the plane), iris disc"""
    ex_, ey_, ez_ = frame; th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    to_w = lambda P: c + P[..., 0:1] * ex_ + P[..., 1:2] * ey_ + P[..., 2:3] * ez_      # noqa: E731
    parts = {}

    def grid(rings, flip=False):      # rings: (nr, nt, 3) local points; quads between rings, closed round
        a = rings.reshape(-1, 3); F = []
        for i in range(rings.shape[0] - 1):
            for j in range(nt):
                p, q = i * nt + j, i * nt + (j + 1) % nt; r_, s_ = p + nt, q + nt
                F += [[p, q, s_], [p, s_, r_]] if not flip else [[p, s_, q], [p, r_, s_]]
        return a, np.array(F)

    def add(name, A, F):
        parts[name] = (to_w(A).astype(np.float32), F.astype(np.uint32))

    def fan(cent, rings, flip=False):      # a centre point and its first ring
        A, F = grid(rings, flip); A = np.vstack([A, cent[None]]); k = len(A) - 1
        F2 = [[k, (j + 1) % nt, j] if not flip else [k, j, (j + 1) % nt] for j in range(nt)]
        return A, np.vstack([F, F2]) if len(F) else np.array(F2)

    # sclera: polar angle from the limbus out to the back (normals out)
    t0 = math.acos(G['zl'] / R); ts = np.linspace(t0, math.pi - 0.02, nr)
    S = np.stack([R * np.sin(ts)[:, None] * np.cos(th)[None], R * np.sin(ts)[:, None] * np.sin(th)[None], R * np.cos(ts)[:, None] * np.ones_like(th)[None]], -1)
    add('sclera', *grid(S, flip=True))
    # cornea front: conicoid sag by radius (normals out, +z)
    rr = np.linspace(0, O['limbus_r'], nr)[1:]
    sag = conic_sag
    Fr = np.stack([rr[:, None] * np.cos(th), rr[:, None] * np.sin(th), (G['za'] - sag(rr, O['cornea_R'], O['cornea_Q']))[:, None] * np.ones_like(th)], -1)
    front = fan(np.array([0, 0, G['za']]), Fr, flip=True)
    rb = np.linspace(0, G['chamber_r'], nr)[1:]
    Br = np.stack([rb[:, None] * np.cos(th), rb[:, None] * np.sin(th), (G['zb'] - sag(rb, O['back_R'], 0.0))[:, None] * np.ones_like(th)], -1)
    back = fan(np.array([0, 0, G['zb']]), Br, flip=False)      # (normals in, -z: the solid's outside)
    wall = np.stack([Fr[-1], Br[-1]])
    Aw, Fw = grid(wall, flip=False)
    A = np.vstack([front[0], back[0], Aw]); F = np.vstack([front[1], back[1] + len(front[0]), Fw + len(front[0]) + len(back[0])])
    add('cornea', A, F)
    # aqueous: the back cap 2 um inside it, closed by the iris plane 2 um above the iris (Cycles has no nested indices;
    # a thin air gap between parallel surfaces bends a ray as the direct 1.376 to 1.336 step would, by Snell's invariant)
    eps = 0.002; Br2 = Br.copy(); Br2[..., 2] -= eps
    capA = fan(np.array([0, 0, G['zb'] - eps]), Br2, flip=True)
    rd = np.linspace(0, G['chamber_r'], 24)[1:]
    D = np.stack([rd[:, None] * np.cos(th), rd[:, None] * np.sin(th), np.full((len(rd), nt), G['zi'] + eps)], -1)
    disc = fan(np.array([0, 0, G['zi'] + eps]), D, flip=False)
    add('aqueous', np.vstack([capA[0], disc[0]]), np.vstack([capA[1], disc[1] + len(capA[0])]))
    # iris: a disc on the plane, out to the texture's edge (only the chamber's part is seen), normals out (+z), with uv
    ri = np.linspace(0, 6.2, 64)[1:]
    I = np.stack([ri[:, None] * np.cos(th), ri[:, None] * np.sin(th), np.full((len(ri), nt), G['zi'])], -1)
    add('iris', *fan(np.array([0, 0, G['zi']]), I, flip=True))
    return parts


def key_of(*things):
    h = hashlib.sha1()
    for t in things:
        if isinstance(t, np.ndarray): h.update(np.ascontiguousarray(t).tobytes())
        else: h.update(json.dumps(t, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def write(out, name, arr, files):
    arr = np.ascontiguousarray(arr); fn = name + ('.f32' if arr.dtype == np.float32 else '.u32')
    arr.tofile(os.path.join(out, fn)); files[name] = dict(file=fn, shape=list(arr.shape), dtype='f32' if arr.dtype == np.float32 else 'u32')


def build(bundle, geo, out, pupil_lum=None, iris_size=1024, iris='warden'):
    t0 = time.time()
    B = np.load(bundle, allow_pickle=False)
    code = open(__file__).read()
    pup = dict(PUPIL, lum=pupil_lum if pupil_lum is not None else PUPIL['lum'])
    k = key_of(B['V'], B['F'], B['conj'], B['car'], float(B['r']), B['c'], B['ax'], os.path.getsize(geo), OPTICS, LASH, CAMERAS, pup, iris_size, iris, code)
    os.makedirs(out, exist_ok=True); sj = os.path.join(out, 'scene.json')
    if os.path.exists(sj) and json.load(open(sj)).get('key') == k:
        print('scene: cached (%s)' % k); return json.load(open(sj))
    S = json.load(gzip.open(geo)) if geo.endswith('.gz') else json.load(open(geo))
    V = np.array(S['nt']['v'], float).reshape(-1, 3) * KP
    c = np.array(B['c'], float); ax = np.array(B['ax'], float); R = float(B['r']); side = float(np.sign(c[0]) or 1.0)
    lid = [t for t in S['info']['lid_tag'] if t['side'] == side][0]
    frame = eye_frame(ax, side); O = dict(OPTICS)
    fit = fit_cornea(B['EV'], c, frame, R, O); O['cornea_R'] = fit['R']; O['limbus_r'] = fit['limbus_r']
    G = optics_geometry(R, O); G['cornea_fit'] = fit
    files = {}
    # skin, tinted as eye_truth.py tints it (apply-solved-head.py's colours, from John's photo)
    CONJ_TINT, CAR_TINT = np.array([0.98, 0.32, 0.22]), np.array([0.63, 0.39, 0.31])
    conj = np.clip(B['conj'], 0, 1); car = np.clip(B['car'], 0, 1)
    tint = 1 + (CONJ_TINT - 1) * conj[:, None]; tint = tint + (CAR_TINT - tint) * car[:, None]
    Fk, seat = drop_inside_eye(np.asarray(B['V'], float), np.asarray(B['F']), c, frame, R, O, G)
    write(out, 'skin_v', B['V'].astype(np.float32), files); write(out, 'skin_f', Fk.astype(np.uint32), files)
    write(out, 'skin_albedo', (lin([229, 172, 140]) * tint).astype(np.float32), files)
    write(out, 'skin_wet', np.maximum(np.where(conj > 0.5, conj, 0), car).astype(np.float32), files)
    Vl, Fl, lash_info = lashes(V, lid, c, frame, LASH)
    write(out, 'lash_v', Vl, files); write(out, 'lash_f', Fl, files)
    pd = pupil_diameter(pup['lum'], pup['field_deg'], pup['age'], pup['eyes'])
    ramp = WARDEN_RAMP if iris == 'warden' else None
    ik = key_of(ramp, iris, pd, iris_size, TEX_PUPIL, open(os.path.join(REPO, 'blender', 'face', 'iris_tex.py')).read(),
                *[open(__file__).read().split('def iris_texture')[1].split('def lashes')[0]])
    icf = os.path.join(out, 'iris-cache-%s.npz' % ik)
    if os.path.exists(icf):
        z = np.load(icf); alb, hgt, half = z['albedo'], z['height'], float(z['half'])
    else:
        alb, hgt, half = iris_texture(ramp, WARDEN_RING if iris == 'warden' else None, pd / 2, iris_size)
        for g in os.listdir(out):
            if g.startswith('iris-cache-'): os.remove(os.path.join(out, g))
        np.savez(icf, albedo=alb, height=hgt, half=half)
    write(out, 'iris_albedo', alb, files); write(out, 'iris_height', hgt, files)
    # the iris as 16-bit PNGs for Cycles (sRGB-free: linear data, read as Non-Color)
    try:
        from PIL import Image
        a16 = (np.clip(alb, 0, 1) * 65535 + 0.5).astype(np.uint16)
        for ch, nm in enumerate('rgb'):
            Image.fromarray(a16[::-1, :, ch]).save(os.path.join(out, 'iris_albedo_%s.png' % nm))
        Image.fromarray((np.clip(hgt, 0, 1) * 65535 + 0.5).astype(np.uint16)[::-1]).save(os.path.join(out, 'iris_height.png'))
    except Exception as e:      # noqa: BLE001
        print('iris PNGs not written:', e)
    for name, (A, F) in eye_meshes(c, frame, R, O, G).items():
        write(out, 'eye_%s_v' % name, A, files); write(out, 'eye_%s_f' % name, F, files)
    L = json.loads(str(B['lights']))
    lights = [dict(name='key', kind='sun', dir=unit(L['key']['d']).tolist(), irradiance=L['key']['i'], angle_deg=8.0),
              dict(name='fill', kind='sun', dir=unit(L['fill']['d']).tolist(), irradiance=L['fill']['i'], angle_deg=30.0)]
    # a test light for peripheral light focusing: a small sun from the temple, 105 degrees off the eye's axis, in the
    # horizontal plane through the axis (King-Smith et al. 2020: the nasal limbus focus needs 100 to 120 degrees)
    tdir = math.radians(105); tv = math.cos(tdir) * frame[2] - math.sin(tdir) * frame[0]
    plf = dict(name='temple', kind='sun', dir=unit(tv).tolist(), irradiance=3.0, angle_deg=0.53)
    cams = []
    for cm in CAMERAS:
        off = np.array(cm['off']); off[0] *= -side      # toward the nose
        yaw = math.radians(cm['yaw']) * side            # + yaw swings the camera to the temple (-x for the -1 eye)
        view = np.array([math.sin(yaw), 0.0, math.cos(yaw)])      # from the eye toward the camera
        cams.append(dict(cm, centre=(c + off).tolist(), view=view.tolist()))
    scene = dict(key=k, units='mm', frame="page: x to the figure's left, y up, z forward", side=side,
                 eye=dict(centre=c.tolist(), radius=R, axis=ax.tolist(), ex=frame[0].tolist(), ey=frame[1].tolist(), ez=frame[2].tolist(), **G),
                 optics=dict(O, sclera_lin=lin(O['sclera']).tolist()),
                 iris=dict(half=half, n=int(alb.shape[0]), pupil_r=pd / 2, pupil_diameter_mm=pd, pupil=pup, tex_pupil_r=TEX_PUPIL,
                           ramp=iris, ring=WARDEN_RING if iris == 'warden' else None),
                 lights=lights, test_lights=[plf], sky=dict(radiance=float(L['hemi'])),
                 materials=dict(skin=dict(roughness=0.62, ior=1.4, wet_roughness=0.03, coat_ior=1.336),
                                lash=dict(colour=LASH['colour'], roughness=0.35, ior=1.55)),
                 lashes=lash_info, seat=seat, cameras=cams, files=files, built_s=round(time.time() - t0, 2))
    json.dump(scene, open(sj, 'w'), indent=1)
    print('scene: built in %.1f s (%s): %d skin triangles, %d lash triangles, pupil %.2f mm' % (time.time() - t0, k, len(Fk), len(Fl), pd))
    return scene


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('bundle'); ap.add_argument('geo'); ap.add_argument('out')
    ap.add_argument('--pupil-lum', type=float, default=None); ap.add_argument('--iris-size', type=int, default=1024); ap.add_argument('--iris', default='warden')
    a = ap.parse_args(); build(a.bundle, a.geo, a.out, a.pupil_lum, a.iris_size, a.iris)
