#!/usr/bin/env python3
"""Face planes: the lower cheek and the chin's sides rebuilt as one form, so the front-to-side edge runs as one C.

    python3 tools/solvers/face/face_planes.py GEO.json OUT.json [reach=12] [rounds=1] [k=v ...]

John 2026-12-14 (drawing the line from the outer eye corner down the cheek to the chin): "think about what is needed
structurally to get these lines to agree ... one smooth curve". The line is the edge where the front of the face turns
into the side: it leaves the brow's tail where the brow "turns the corner to the side of the skull", comes down the
cheekbone, and runs as "a long c-curve that ends at the front end of the mandible" (Proko, Planes and Forms of the
Head). On her it ran straight down for 20 mm beside the mouth and stepped 8 mm onto the chin (face_flows.py, flow 6),
because the lower face was three forms: the cheek's corner ending in a hollow beside the mouth, a dead flat ramp from
there to the jaw, and the chin as a ball on the front of it.

A sculptor sets the large form first and the features on it. Here the large form of the cheek, jaw and chin is found
from the face itself: at every point outside the features (eyes, nose, mouth, the chin's midline) the surface is
refitted as the best smooth bowl (a local quadratic, Gaussian weight of REACH mm) through the skin around it, the
features left out of the fit. A quadratic keeps the form's own roundness and spreads the turn evenly, so a corner, a
flat and a hollow in a row become one arc. The skin moves to that form, in full on the cheek and jaw, fading to none
at the features, at the jaw's under edge and at the outline (which face_outline.py has already set).

The fit is made at each point over its own tangent plane (moving least squares: Levin 2003; Alexa et al. 2003,
"Computing and rendering point set surfaces"), so the side of the cheek is fitted as squarely as the front. Two earlier
tries failed on that: a fit on the front view pulled the side plane in by 3 mm (it cannot see a steep surface), and a
fit on the face unrolled about an upright axis put a ridge down the cheek (her lower face is a wedge, not a cylinder).

Stages, each cached in OUT's folder/cache on its own inputs: heightmap (the front view, 1 mm, for the features'
zones and the jaw's edge), form (the fit and the move), once per round.
EXPERIMENTAL: REACH has no source; it is the smallest that passes flow 6 (see the docstring's table in the README).
"""
import os, sys, json, time, hashlib
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'gauges', 'face'))
import face_flows as FF
import plane_breaks as PB

REACH = 12.0; ROUNDS = 2; STEP = 1.0
FADE = 6.0      # (mm from a feature to the full move)
MOUTH_HALF, MOUTH_PAD, NOSE_HALF, EYE_A, EYE_B, CHIN_HALF = 25.0, 3.0, 20.0, 26.0, 17.0, 11.0      # (the features' zones, mm)
AXIS_BACK = 95.0      # (mm behind the nose tip: nothing further back is read or moved)
SIDE = (70.0, 86.0)      # (degrees the skin has turned from the front: the move fades out over these, so the outline stays)
FACING = 0.3      # (a neighbour is read only if its normal is within acos(FACING) of the point's own)
JAW_CLEAR = 3.0      # (mm above the jaw's fold that the fit and the move stop)
CARVE = 0.0      # (share of an inward move kept below the lower lip, beside the chin: 0 only ever adds clay there, as a sculptor bridges two forms; carving there cut a groove from the mouth corner to the chin)
TOP = (8.0, -6.0)      # (fades out from this far below the eyes' height to this far below it: the eye's own build is above)


def _s(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def zones(X, Y, L, cs, pr):
    """True inside a feature: the eyes, the nose, the mouth, the chin's midline"""
    z = np.zeros(X.shape, bool)
    for c in cs: z |= ((X - c[0]) / EYE_A) ** 2 + ((Y - c[1]) / EYE_B) ** 2 < 1
    z |= (np.abs(X) < NOSE_HALF) & (Y > L['base'][0] - 3.0) & (Y < L['glabella'][0] + 10.0)
    z |= (X / pr['mouthHalf']) ** 2 + ((Y - L['stom'][0]) / ((L['ulip'][0] - L['llip'][0]) / 2 + pr['mouthPad'])) ** 2 < 1
    z |= (X / pr['chinHalf']) ** 2 + ((Y - L['chin'][0]) / (L['fold'][0] - L['chin'][0] + 2.0)) ** 2 < 1      # (the chin's own front, down to its underside)
    z |= (np.abs(X) < pr['chinHalf']) & (Y < L['chin'][0])
    return z


def jaw_edge(xs, ys, Z, L):
    """per column of the front view, the height of the jaw's under edge (where the surface turns under), mm"""
    Zs, th = FF.turn_field(xs, ys, Z, 1.5); X, Y = np.meshgrid(xs, ys); gy = np.gradient(Zs, ys[1] - ys[0], axis=0)
    return np.where((np.nan_to_num(gy) > 1.0) & (Y < L['stom'][0] - 4.0), Y, -1e9).max(0)


def weights(V, N, xs, ys, Z, L, cs, pr):
    """per point: src (1 where the skin is part of the large form: outside the features, above the jaw's edge, on the
    face's outer surface) and move (how much of the fit it takes: 0 at a feature, the jaw's edge, the ear side, the eyes)"""
    from scipy.ndimage import distance_transform_edt
    from scipy.interpolate import RegularGridInterpolator as RGI
    st = xs[1] - xs[0]; X, Y = np.meshgrid(xs, ys); zn = zones(X, Y, L, cs, pr); yj = jaw_edge(xs, ys, Z, L); above = Y - yj[None, :]; ey = cs[:, 1].mean()
    q = V[:, [1, 0]]; g = lambda A, m='linear': RGI((ys, xs), A, bounds_error=False, fill_value=0.0, method=m)(q)
    zi = g(np.nan_to_num(Z, nan=-1e9), 'nearest'); outer = np.abs(V[:, 2] - zi) < 2.0; turn = np.degrees(np.arctan2(np.abs(N[:, 0]), N[:, 2]))
    side = outer | ((turn > 60.0) & (V[:, 2] > V[:, 2].max() - AXIS_BACK) & (N[:, 1] > -0.5))      # (the cheek's side, too steep to be read from the front)
    src = side & (g(zn.astype(float), 'nearest') < 0.5) & ((g(np.clip(above, -50, 50)) > 2.0) | ~outer)
    move = src * _s(0, pr['fade'], g(distance_transform_edt(~zn) * st)) * np.where(outer, _s(2.0, 2.0 + JAW_CLEAR, g(np.clip(above, -50, 50))), 1.0) * (1 - _s(SIDE[0], SIDE[1], turn)) * (1 - _s(ey - TOP[0], ey - TOP[1], V[:, 1]))
    return src, move


def form(V, N, src, move, reach):
    """each moving point carried onto the best smooth bowl through the skin around it: a quadratic over its own tangent
    plane, Gaussian weight reach mm, read only from skin that faces the same way (so the jaw's underside and the neck
    are not read from the cheek). Returns the move along the normal, mm."""
    from scipy.spatial import cKDTree
    S = np.nonzero(src)[0]; tree = cKDTree(V[S]); I = np.nonzero(move > 1e-3)[0]; out = np.zeros(len(V)); nb = tree.query_ball_point(V[I], 2.6 * reach)
    for i, js in zip(I, nb):
        js = S[js]; n = N[i]; w = np.exp(-0.5 * (np.linalg.norm(V[js] - V[i], axis=1) / reach) ** 2) * np.clip((N[js] @ n - FACING) / (1 - FACING), 0, 1)
        k = w > 1e-4; js, w = js[k], w[k]
        if len(js) < 12: continue
        a = np.cross(n, [0.0, 1.0, 0.0]); a /= np.linalg.norm(a) + 1e-12; b = np.cross(n, a); D = V[js] - V[i]; u, v, h = D @ a, D @ b, D @ n
        B = np.c_[np.ones(len(u)), u, v, u * u, u * v, v * v] * w[:, None] ** 0.5; out[i] = np.linalg.lstsq(B, h * w ** 0.5, rcond=None)[0][0]
    return out


def main(a):
    geo, out = a[0], a[1]; pr = dict(reach=REACH, rounds=ROUNDS, fade=FADE, mouthHalf=MOUTH_HALF, mouthPad=MOUTH_PAD, chinHalf=CHIN_HALF, carve=CARVE); pr.update({k: float(v) for k, v in (x.split('=') for x in a[2:])})
    cache = os.path.join(os.path.dirname(os.path.abspath(out)), 'cache'); T = {}; d = json.load(open(geo)); V, F, used, cs = FF.load(geo); ys_, zs_, L = FF.landmarks(V, F, cs); V2 = V.copy()
    src_key = hashlib.sha1(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:8]
    for r in range(int(pr['rounds'])):
        t0 = time.time(); xs, ys, Z = FF.heightmap(V2, F, cs, step=STEP, cache=cache); T['heightmap_%d' % r] = round(time.time() - t0, 1); t0 = time.time()
        key = hashlib.sha1(V2.tobytes() + json.dumps([pr['carve'], pr['reach'], pr['fade'], pr['mouthHalf'], pr['mouthPad'], pr['chinHalf'], L, src_key], sort_keys=True).encode()).hexdigest()[:16]; f = os.path.join(cache, 'form-%s.npz' % key)
        if os.path.exists(f): dn = np.load(f)['dn']; N = np.load(f)['N']
        else:
            N = PB.vnormals(V2, F); src, move = weights(V2, N, xs, ys, Z, L, cs, pr); dn = form(V2, N, src & used, move, pr['reach']) * move; dn = np.where(V2[:, 1] < L['llip'][0] - 2.0, np.maximum(dn, -pr['carve'] * np.abs(dn)), dn) if pr['carve'] < 1 else dn; os.makedirs(cache, exist_ok=True); np.savez(f, dn=dn, N=N)
        T['form_%d' % r] = round(time.time() - t0, 1); V2 = V2 + dn[:, None] * N
    dv = np.einsum('ij,ij->i', V2 - V, PB.vnormals(V, F))
    d['nt']['v'] = (V2 / FF.K).ravel().tolist(); d.setdefault('info', {})['face_planes'] = dict(pr, most_out_mm=round(float(dv.max()), 2), most_in_mm=round(float(dv.min()), 2)); json.dump(d, open(out, 'w'))
    r0, _ = FF.plane_break(V, F, L, cs, cache=cache); r1, _ = FF.plane_break(V2, F, L, cs, cache=cache)
    print(json.dumps(dict(before=r0, after=r1, most_out_mm=round(float(dv.max()), 2), most_in_mm=round(float(dv.min()), 2), seconds=T)))


if __name__ == '__main__':
    main(sys.argv[1:])
