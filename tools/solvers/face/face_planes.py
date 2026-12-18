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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast  # noqa: E402      (the fits in Rust when face_rs is installed)

REACH = 12.0; ROUNDS = 2; STEP = 1.0
FADE = 6.0      # (mm from a feature to the full move)
MOUTH_HALF, MOUTH_PAD, NOSE_HALF, EYE_A, EYE_B, CHIN_HALF = 25.0, 3.0, 20.0, 26.0, 17.0, 11.0      # (the features' zones, mm)
AXIS_BACK = 95.0      # (mm behind the nose tip: nothing further back is read or moved)
SIDE = (70.0, 86.0)      # (degrees the skin has turned from the front: the move fades out over these, so the outline stays)
FACING = 0.3      # (a neighbour is read only if its normal is within acos(FACING) of the point's own)
JAW_CLEAR = 3.0      # (mm above the jaw's fold that the fit and the move stop)
MODIOLUS_OUT, MODIOLUS_R = 10.0, 9.0      # (mm: the modiolus ~1 cm lateral to the corner, reaching up to 2 cm: Radiopaedia, Modiolus (mouth))
ALA_X, FOLD_HALF = 17.0, 4.0      # (mm: the fold starts at the nose's wing; its band's half width, EXPERIMENTAL)
NOSE_PAD = 1.0      # (mm past the side wall's crease that still counts as the nose)
RIDE = 1      # (features carried on the form; see ride)
CARVE = 0.0      # (share of an inward move kept below the lower lip, beside the chin: 0 only ever adds clay there, as a sculptor bridges two forms; carving there cut a groove from the mouth corner to the chin)
TOP = (8.0, -6.0)      # (fades out from this far below the eyes' height to this far below it: the eye's own build is above)


def _s(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def zones(X, Y, L, cs, pr):
    """True inside a feature: the eyes, the nose, the mouth, the chin's midline"""
    z = np.zeros(X.shape, bool)
    for c in cs: z |= ((X - c[0]) / EYE_A) ** 2 + ((Y - c[1]) / EYE_B) ** 2 < 1
    nh = np.interp(Y, *L['nose_edge']) if 'nose_edge' in L else NOSE_HALF      # (the nose's own edge per height: where its side wall meets the cheek)
    z |= (np.abs(X) < nh) & (Y > L['base'][0] - 3.0) & (Y < L['glabella'][0] + 10.0)
    if 'corner' in L and pr['stress']:      # (the mouth as one unit, the muzzle over the dental arch: from the nose's base to the lip-chin fold, out to beside the corners)
        hx = L['corner'][0] + pr['mouthPad']; yc = L['stom'][0]; up = L['base'][0] + 1.0 - yc; dn_ = yc - (L['fold'][0] - 1.0)
        z |= (np.abs(X) / hx) ** 4 + (np.where(Y > yc, (Y - yc) / up, (yc - Y) / dn_)) ** 4 < 1
    else:
        z |= (X / pr['mouthHalf']) ** 2 + ((Y - L['stom'][0]) / ((L['ulip'][0] - L['llip'][0]) / 2 + pr['mouthPad'])) ** 2 < 1
    z |= (X / pr['chinHalf']) ** 2 + ((Y - L['chin'][0]) / (L['fold'][0] - L['chin'][0] + 2.0)) ** 2 < 1      # (the chin's own front, down to its underside)
    z |= (np.abs(X) < pr['chinHalf']) & (Y < L['chin'][0])
    if pr['stress']:      # (the stress lines round the mouth are structure, not surface: the refit must not smooth them away)
        cx, cy = L['corner']; mx = cx + MODIOLUS_OUT
        z |= np.hypot(np.abs(X) - mx, Y - cy) < MODIOLUS_R      # (the modiolus: the knot of nine muscles ~1 cm lateral to the corner, up to 2 cm across)
        a = np.array([ALA_X, L['base'][0] + 2.0]); b = np.array([mx, cy]); d = b - a; t = np.clip(((np.abs(X) - a[0]) * d[0] + (Y - a[1]) * d[1]) / (d @ d), 0, 1)
        z |= np.hypot(np.abs(X) - (a[0] + t * d[0]), Y - (a[1] + t * d[1])) < FOLD_HALF      # (the nasolabial fold: from the nose's wing to beside the corner)
    return z


def nose_edge(xs, ys, Z, L, cs):
    """per height from the nose's base to the eyes, the half width where the nose's side wall meets the cheek (the
    deepest crease 8 to 26 mm off the midline, against the 6 mm form), plus NOSE_PAD; returned as (heights, half widths).
    Replaces a 20 mm box whose straight edge left a 1 mm vertical step from under the eye to the nose's wing."""
    from scipy.ndimage import gaussian_filter
    st = xs[1] - xs[0]; M = ~np.isnan(Z); Zf = np.where(M, Z, 0.0); sm = lambda s_: gaussian_filter(Zf, s_ / st) / np.maximum(gaussian_filter(M * 1.0, s_ / st), 1e-6)
    R = sm(1.0) - sm(6.0); hs = np.arange(L['base'][0] - 3.0, cs[:, 1].mean() + 2.0, 1.0); w = []
    for y in hs:
        j = int(np.argmin(np.abs(ys - y))); m = (xs > 8) & (xs < 26); w.append(float(xs[int(np.argmin(np.where(m, np.nan_to_num(R[j], nan=9), 9)))]))
    w = FF.smooth(np.array(w), 7) + NOSE_PAD; return (hs.round(2).tolist(), w.round(2).tolist())


def mouth_corner(xs, ys, Z, L):
    """the mouth's corner (cheilion): the outer end of the crease between the lips, mm (x, y)"""
    Zs, _ = FF.turn_field(xs, ys, Z, 1.0); zyy = np.gradient(np.gradient(Zs, ys[1] - ys[0], axis=0), ys[1] - ys[0], axis=0); st = L['stom'][0]; out = None
    for x in np.arange(0.0, 45.0, xs[1] - xs[0]):
        k = int(np.argmin(np.abs(xs - x))); sel = (ys > st - 6) & (ys < st + 6); j = int(np.argmax(np.where(sel, np.nan_to_num(zyy[:, k]), -9)))
        if zyy[j, k] > 0.15 and (out is None or x - out[0] <= 1.5): out = (float(x), float(ys[j]))
    return out


def jaw_edge(xs, ys, Z, L):
    """per column of the front view, the height of the jaw's under edge (where the surface turns under), mm"""
    Zs, th = FF.turn_field(xs, ys, Z, 1.5); X, Y = np.meshgrid(xs, ys); gy = np.gradient(Zs, ys[1] - ys[0], axis=0)
    return np.where((np.nan_to_num(gy) > 1.0) & (Y < L['stom'][0] - 4.0), Y, -1e9).max(0)


def weights(V, N, xs, ys, Z, L, cs, pr):
    """per point: src (1 where the skin is part of the large form: outside the features, above the jaw's edge, on the
    face's outer surface), move (how much of the fit it takes: 0 at the jaw's edge, the ear side, the eyes), fz (0 inside a
    feature, 1 from FADE mm out), carry (the mouth's and chin's own points: they ride on the form, they are not refitted)"""
    from scipy.ndimage import distance_transform_edt
    from scipy.interpolate import RegularGridInterpolator as RGI
    st = xs[1] - xs[0]; X, Y = np.meshgrid(xs, ys); zn = zones(X, Y, L, cs, pr); yj = jaw_edge(xs, ys, Z, L); above = Y - yj[None, :]; ey = cs[:, 1].mean()
    q = V[:, [1, 0]]; g = lambda A, m='linear': RGI((ys, xs), A, bounds_error=False, fill_value=0.0, method=m)(q)
    zi = g(np.nan_to_num(Z, nan=-1e9), 'nearest'); outer = np.abs(V[:, 2] - zi) < 2.0; turn = np.degrees(np.arctan2(np.abs(N[:, 0]), N[:, 2]))
    side = outer | ((turn > 60.0) & (V[:, 2] > V[:, 2].max() - AXIS_BACK) & (N[:, 1] > -0.5))      # (the cheek's side, too steep to be read from the front)
    src = side & (g(zn.astype(float), 'nearest') < 0.5) & ((g(np.clip(above, -50, 50)) > 2.0) | ~outer)
    fz = _s(0, pr['fade'], g(distance_transform_edt(~zn) * st)); inz = g(zn.astype(float), 'nearest') >= 0.5
    move = side * np.where(outer, _s(2.0, 2.0 + JAW_CLEAR, g(np.clip(above, -50, 50))), 1.0) * (1 - _s(SIDE[0], SIDE[1], turn)) * (1 - _s(ey - TOP[0], ey - TOP[1], V[:, 1])) * ~inz      # (zones' own points are carried, below)
    carry = (side & inz) * np.where(outer, _s(2.0, 2.0 + JAW_CLEAR, g(np.clip(above, -50, 50))), 1.0) * (1 - _s(ey - TOP[0], ey - TOP[1], V[:, 1])) * (np.abs(V[:, 0]) < 60) * 1.0      # (the nose rides as high as the cheek moves: a carry that stopped 25 mm below the eyes left a step down the nose's side)
    return src, move, fz, carry
    _unused = src * _s(0, pr['fade'], g(distance_transform_edt(~zn) * st)) * np.where(outer, _s(2.0, 2.0 + JAW_CLEAR, g(np.clip(above, -50, 50))), 1.0) * (1 - _s(SIDE[0], SIDE[1], turn)) * (1 - _s(ey - TOP[0], ey - TOP[1], V[:, 1]))
    return src, move


def form(V, N, src, move, reach):
    """each moving point carried onto the best smooth bowl through the skin around it: a quadratic over its own tangent
    plane, Gaussian weight reach mm, read only from skin that faces the same way (so the jaw's underside and the neck
    are not read from the cheek). Returns the move along the normal, mm."""
    from scipy.spatial import cKDTree
    S = np.nonzero(src)[0]; tree = cKDTree(V[S]); I = np.nonzero(move > 1e-3)[0]; out = np.zeros(len(V)); nb = tree.query_ball_point(V[I], 2.6 * reach)
    if fast.backend() == 'rust':      # (the fits in Rust, face_rs.mls_quadric; a rank-deficient one, NaN there, is fitted below as before)
        ptr, idx = fast.csr(nb, S); c = fast.FR().mls_quadric(np.ascontiguousarray(V, float), np.ascontiguousarray(N, float), I.astype(np.int64), ptr, idx, float(reach), float(FACING))
        out[I] = np.nan_to_num(c); redo = np.isnan(c); I = I[redo]; nb = [js for js, r in zip(nb, redo) if r]
    for i, js in zip(I, nb):
        js = S[js]; n = N[i]; w = np.exp(-0.5 * (np.linalg.norm(V[js] - V[i], axis=1) / reach) ** 2) * np.clip((N[js] @ n - FACING) / (1 - FACING), 0, 1)
        k = w > 1e-4; js, w = js[k], w[k]
        if len(js) < 12: continue
        a = np.cross(n, [0.0, 1.0, 0.0]); a /= np.linalg.norm(a) + 1e-12; b = np.cross(n, a); D = V[js] - V[i]; u, v, h = D @ a, D @ b, D @ n
        B = np.c_[np.ones(len(u)), u, v, u * u, u * v, v * v] * w[:, None] ** 0.5; out[i] = np.linalg.lstsq(B, h * w ** 0.5, rcond=None)[0][0]
    return out


def ride(V, dn, move, fz, carry, reach):
    """the features ride on the large form: a feature's own points (and the skin within FADE of it) take the form's move
    spread smoothly in from the skin around them (a Gaussian average, reach mm), not zero. A sculptor moves the mouth
    with the mass it sits on: holding it still while the cheeks move puts the whole change into a ring round the lips."""
    from scipy.spatial import cKDTree
    S = np.nonzero((move > 0.5) & (fz > 0.99))[0]; T = np.nonzero((carry > 1e-3) | ((move > 1e-3) & (fz < 0.99)))[0]
    if not len(S) or not len(T): return dn
    tree = cKDTree(V[S]); out = dn.copy(); nb = tree.query_ball_point(V[T], 3.0 * reach)
    if fast.backend() == 'rust':      # (the spread in Rust, face_rs.gauss_mean; the same combination as below)
        ptr, idx = fast.csr(nb, S); sp_ = fast.FR().gauss_mean(np.ascontiguousarray(V, float), np.ascontiguousarray(dn, float), T.astype(np.int64), ptr, idx, float(reach))
        ok = ~np.isnan(sp_); i = T[ok]; spr = sp_[ok]
        out[i] = np.where(carry[i] <= 1e-3, fz[i] * dn[i] + (1 - fz[i]) * spr, carry[i] * spr); return out
    for i, js in zip(T, nb):
        if not js: continue
        js = S[js]; w = np.exp(-0.5 * (np.linalg.norm(V[js] - V[i], axis=1) / reach) ** 2); spread = float(w @ dn[js] / w.sum())
        out[i] = fz[i] * dn[i] + (1 - fz[i]) * spread if carry[i] <= 1e-3 else carry[i] * spread
    return out


def main(a):
    geo, out = a[0], a[1]; pr = dict(reach=REACH, rounds=ROUNDS, fade=FADE, mouthHalf=MOUTH_HALF, mouthPad=MOUTH_PAD, chinHalf=CHIN_HALF, carve=CARVE, stress=1.0); pr.update({k: float(v) for k, v in (x.split('=') for x in a[2:])})
    cache = os.path.join(os.path.dirname(os.path.abspath(out)), 'cache'); T = {}; d = json.load(open(geo)); V, F, used, cs = FF.load(geo); ys_, zs_, L = FF.landmarks(V, F, cs); V2 = V.copy()
    xs0, ys0, Z0 = FF.heightmap(V, F, cs, step=0.5, cache=cache); L['corner'] = mouth_corner(xs0, ys0, Z0, L); L['nose_edge'] = nose_edge(xs0, ys0, Z0, L, cs)      # (found once, on the incoming head: the corner is not moved)
    src_key = hashlib.sha1(open(os.path.abspath(__file__), 'rb').read()).hexdigest()[:8]
    for r in range(int(pr['rounds'])):
        t0 = time.time(); xs, ys, Z = FF.heightmap(V2, F, cs, step=STEP, cache=cache); T['heightmap_%d' % r] = round(time.time() - t0, 1); t0 = time.time()
        key = hashlib.sha1(V2.tobytes() + json.dumps([pr['stress'], pr['carve'], pr['reach'], pr['fade'], pr['mouthHalf'], pr['mouthPad'], pr['chinHalf'], L, src_key], sort_keys=True).encode()).hexdigest()[:16]; f = os.path.join(cache, 'form-%s.npz' % key)
        if os.path.exists(f): dn = np.load(f)['dn']; N = np.load(f)['N']
        else:
            N = PB.vnormals(V2, F); src, move, fz, carry = weights(V2, N, xs, ys, Z, L, cs, pr); dn = form(V2, N, src & used, move, pr['reach']) * move; dn = ride(V2, dn, move, fz, carry * used, pr['reach']); lo_ = 1 - _s(L['llip'][0] - 6.0, L['llip'][0], V2[:, 1]); dn = dn - lo_ * (1 - pr['carve']) * np.minimum(dn, 0.0); os.makedirs(cache, exist_ok=True); np.savez(f, dn=dn, N=N)
        T['form_%d' % r] = round(time.time() - t0, 1); V2 = V2 + dn[:, None] * N
    dv = np.einsum('ij,ij->i', V2 - V, PB.vnormals(V, F))
    d['nt']['v'] = (V2 / FF.K).ravel().tolist(); d.setdefault('info', {})['face_planes'] = dict(pr, most_out_mm=round(float(dv.max()), 2), most_in_mm=round(float(dv.min()), 2)); fast.dump(d, out)
    r0, _ = FF.plane_break(V, F, L, cs, cache=cache); r1, _ = FF.plane_break(V2, F, L, cs, cache=cache)
    print(json.dumps(dict(before=r0, after=r1, most_out_mm=round(float(dv.max()), 2), most_in_mm=round(float(dv.min()), 2), seconds=T)))


if __name__ == '__main__':
    main(sys.argv[1:])
