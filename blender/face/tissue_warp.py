"""Step 2 of the face's one source, done the way it is modelled in the literature: a complete reference head warped
onto the measured skull, then fitted to the tissue depths with a bending penalty.

  1 Kaehler, Haber and Seidel 2003 ("Reanimating the dead: reconstruction of expressive faces from skull data",
    ACM TOG 22(3)): a generic head is warped by a biharmonic radial basis function (phi = r, plus an affine part)
    through pairs (skin point on the reference head) to (skull landmark + tissue depth along the bone's normal).
    Extra pairs on the vault, where the depth is near constant. A second warp then places the features by the
    heuristic rules (nose width, nose tip, mouth width, lip line).
  2 Gietzen et al. 2018 ("A method for automatic forensic facial reconstruction based on dense statistics of soft
    tissue thickness", PLoS ONE 14(1): e0210257): a sphere at every bone point with the local depth as its radius;
    the head is fitted to the union of the spheres with a bending (Laplacian) penalty on the displacement.

The reference head is the creator-derived face of the eye build (data/reference_head_v32b.npz, the lids John approved),
so the result keeps the creator's topology: the Blender head maps back to the creator vertex for vertex.

Feature rules (step 1, second warp):
  canthi     Stephan and Davidson 2008 (J Forensic Sci 53: 612-619): endocanthion 4.8 mm lateral to the medial
             orbital wall (dacryon), exocanthion 4.5 mm medial to the lateral wall (ectoconchion)
  nose tip   Manchester method: where the line of the nasal bones' last part meets the line of the nasal spine
             (tissue_manchester.nose_parts)
  alae       Farkas 1994, women al-al 31.4 mm (Krogman's aperture + 10 mm gives more: FLAGGED, Farkas used)
  mouth      Farkas, North American white women: width 50.2 mm (upper lip height 20.1 mm checked, not forced); the
             lips' parting 2.5 mm above the upper incisors' edge (PROVISIONAL, tissue_manchester.INCISOR_SHOW)

    python3 blender/face/tissue_warp.py SKULL_DIR OUT_DIR [--quick] [--cache DIR] [--fit]
"""
import ast
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skull_landmarks as SL
import skull_sdf as SS
import tissue_sdf as TS
import tissue_manchester as TM

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'reference_head_v32b.npz')
# (kept in the repo: the eye build's copy at face-sculpt-study/eye-build/reference_face_v32b.npz was removed by the
#  2026-12-11 cleanup; this one was restored from the warp's template cache, the same vertices and faces)
T_SHIFT = (29.7, 22.4, 80.2)   # the template's +x corneal apex onto the landmark frame's (30.55, 22.35, 80.23); the warp's affine part does the rest
VAULT_DEPTH = 5.5    # PROVISIONAL: scalp over the vault, mm (De Greef 2006 supraglabella 4.1, frontal eminence 3.9; scalp 5 to 7 mm)
INION_Y = 5.0        # PROVISIONAL: the scalp pairs at the back stop here (mm above the Frankfurt plane), about the inion's height. Below
                     # the inion the bone turns in under the nuchal muscles (20 to 40 mm thick), so the scalp's 5.5 mm does not
                     # hold: pairs down to y -15 pulled the nape 16 mm in and folded the skin behind the ear (John 2026-12-11)
VAULT_STEP = 14.0    # spacing of the extra vault pairs, mm (Kaehler: extra pairs only where the depth is near constant)
REG = 1e-2           # EXPERIMENTAL: the warp's smoothing (lambda on the kernel's diagonal)
EN_OFF, EX_OFF = 4.8, 4.5   # Stephan and Davidson 2008
CANTHI_FROM_CREATOR = True   # John 2026-12-11 (fifth caruncle correction, his Face Creator picture; "do it properly in blender"): the lid
                     # margin keeps the creator's own corners, held where stage 1 puts them around our eyeball. The bone rule above
                     # put the inner corner 15.2 mm from the pupil (real averages: Farkas en-en 31.8, pupils 61.7, so 15 mm) against
                     # the creator's 11 to 12.7, opening a 3 mm pocket medial to the globe that every caruncle since had to fill
                     # (visible 4.6 mm against the picture's 2). The creator OVERRIDES Stephan and Davidson 2008 for the inner
                     # corner (the outer corner agrees with it to 0.2 mm).
GLOBE_R = 12.1       # the eyeball's radius: Bekerman, Gottlieb and Vaiman 2014, transverse diameter 24.2 mm (as skull_build SPEC)
MARGIN_GAP = 0.2     # PROVISIONAL: the lid margin rests on the globe, only the tear film between (a few microns of film; 0.2 mm keeps the meshes apart)
LID_THICK = (1.5, 2.0)   # PROVISIONAL: the lid's skin stands this far off the globe, mm, reached this far from the margin, mm (the margin is about 2 mm wide; the tarsus about 1 mm thick)
MOUTH_W = 50.2       # mouth width ch-ch, Farkas North American white women 50.2 (SD 3.5), as cited in Kenyan facial norms
                     # (PMC6384287). Replaces the canine rule (Stephan and Henneberg: intercanine = 75% of mouth width), which
                     # gave 43.9 on this skull: FLAGGED, the direct measurement used (John 2026-12-11: "why do the lips look massive")
UPPER_LIP = 20.1     # upper lip height sn-sto, same source, women 20.1 (SD 2.0): a CHECK, not a pair; built 21 mm (subnasale where
                     # the columella meets the lip, about 1 mm below the nasal spine)
RHINION = (2.5, 0.8)   # PROVISIONAL: skin over the nasal bones' tip, mean and SD, mm (published tables give 2 to 3 mm; a female
                       # table still to find). Added 2026-12-11: without it the template's thin dorsum let the bone's square
                       # front at rhinion show through the skin in render #452
NECK_BAND = 12.0     # PROVISIONAL: how much of the creator's neck, from its cut edge up, is held, mm
FIT_BEND = 40.0      # EXPERIMENTAL: the bending penalty against the sphere-union pull (Gietzen 2018 uses a Laplacian penalty; value tuned to the mesh's 1 mm spacing)
FIT_ROUNDS = 3       # The fit is off by default (--fit): tried 2026-12-11, it moved 8 of 29 pegs out of their SD (lips +4 to +6 mm,
                     # zygomatic arch +2.8) and swelled the cheeks and the neck. Gietzen fits to DENSE thickness statistics
                     # from CT; ours is 29 pegs blended by Gaussians, too coarse to pull a whole head onto. The warp alone
                     # holds all 29 pegs within one SD.
FIT_K = 24           # bone points searched per skin vertex for the sphere union


# ---------------------------------------------------------------- caching
def _src_key(*fns):
    """the code of these functions without comments or docstrings"""
    import inspect
    out = []
    for f in fns:
        tree = ast.parse(inspect.getsource(f).lstrip())
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.Module)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], 'value', None), ast.Constant):
                n.body = n.body[1:] or [ast.Pass()]
        out.append(ast.dump(tree))
    return hashlib.sha1(''.join(out).encode()).hexdigest()[:12]


def _file_key(p):
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()[:12]


def _key(*parts):
    return hashlib.sha1(repr(parts).encode()).hexdigest()[:12]


def _cached(cache, name, key, fn, times):
    p = os.path.join(cache, '%s-%s.npz' % (name, key)); t0 = time.time()
    if os.path.exists(p):
        d = dict(np.load(p, allow_pickle=True)); times[name] = 'cached'; return d
    d = fn(); np.savez_compressed(p, **d); times[name] = round(time.time() - t0, 1); return d


# ---------------------------------------------------------------- geometry helpers
def tri_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, F[:, k], n)
    return N / (np.linalg.norm(N, axis=1)[:, None] + 1e-12)


def ray_hits(V, F, o, d, tmin=-30.0, tmax=60.0):
    """all t where the line o + t d meets the triangle mesh (Moller-Trumbore), within [tmin, tmax]"""
    mid = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3; w = mid - o; along = w @ d
    perp = np.linalg.norm(w - along[:, None] * d, axis=1); m = (perp < 4.0) & (along > tmin - 4) & (along < tmax + 4)
    T = F[m]; a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; e1, e2 = b - a, c - a
    p = np.cross(d, e2); det = (e1 * p).sum(1); ok = np.abs(det) > 1e-9; inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = o - a; u = (s * p).sum(1) * inv; q = np.cross(s, e1); v = (q @ d) * inv; t = (e2 * q).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= tmin) & (t <= tmax)
    return np.sort(t[hit])


def first_hit(V, F, o, d):
    """the skin along the bone's normal: the first hit outward, else the nearest inward (template inside the bone)"""
    t = ray_hits(V, F, o, d)
    if not len(t): return None
    pos = t[t >= 0]; return float(pos[0]) if len(pos) else float(t[-1])


def tps_fit(P, Q, reg=REG):
    """biharmonic RBF (phi = r) with an affine part, mapping P to Q (Kaehler 2003)"""
    n = len(P); K = np.linalg.norm(P[:, None] - P[None], axis=2) + reg * np.eye(n); A = np.c_[np.ones(n), P]
    M = np.zeros((n + 4, n + 4)); M[:n, :n] = K; M[:n, n:] = A; M[n:, :n] = A.T
    rhs = np.zeros((n + 4, 3)); rhs[:n] = Q; W = np.linalg.solve(M, rhs); return P, W


def tps_apply(model, X, chunk=20000):
    P, W = model; n = len(P); out = np.empty_like(X)
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]; d2 = (x ** 2).sum(1)[:, None] + (P ** 2).sum(1)[None] - 2 * x @ P.T
        out[i:i + chunk] = np.sqrt(np.maximum(d2, 0)) @ W[:n] + np.c_[np.ones(len(x)), x] @ W[n:]
    return out


# ---------------------------------------------------------------- the stages
def load_template():
    d = np.load(TEMPLATE); s = np.array(T_SHIFT)
    return dict(V=d['skinV'].astype(float) + s, F=d['skinF'].astype(np.int64), ballV=d['ballV'].astype(float) + s, ballF=d['ballF'],
                carV=d['carV'].astype(float) + s, carF=d['carF'], centre=d['centre'].astype(float) + s, col=d['skinCol'])


def template_landmarks(t):
    """the reference head's own feature points, read off its mesh"""
    V, F = t['V'], t['F']; out = {}
    mid = V[(np.abs(V[:, 0]) < 0.6) & (V[:, 2] > 60)]
    face = mid[(mid[:, 1] > -30) & (mid[:, 1] < 10)]; out['prn'] = face[np.argmax(face[:, 2])]
    # the lip line (stomion): the deepest midline point between the lips
    lip = mid[(mid[:, 1] > out['prn'][1] - 45) & (mid[:, 1] < out['prn'][1] - 25)]; ys = np.arange(lip[:, 1].min() + 3, lip[:, 1].max() - 3, 0.5)
    zs = np.array([lip[np.abs(lip[:, 1] - y) < 0.6, 2].max() for y in ys]); lab = ys[np.argmax(np.where(ys > ys.mean(), zs, -1e9))]
    li = ys[np.argmax(np.where(ys < lab - 4, zs, -1e9))]; seg = (ys < lab) & (ys > li); out['sto'] = np.array([0.0, ys[seg][np.argmin(zs[seg])], zs[seg].min()])
    # the mouth's corners: the lips' colour's lateral end at the lip line
    red = t['col'][:, 0] - t['col'][:, 1]; m = (V[:, 2] > 70) & (np.abs(V[:, 1] - out['sto'][1]) < 6) & (np.abs(V[:, 0]) < 35)
    th = np.percentile(red[m], 70); R = V[m & (red > th)]; out['ch'] = R[np.argmax(R[:, 0])]
    # the alae: where the nose's side meets the cheek, on the slice through the alar lobes (the slope's sharpest turn)
    y0 = out['prn'][1] - 5; s = V[(np.abs(V[:, 1] - y0) < 0.5) & (V[:, 0] > 0) & (V[:, 2] > 75)]; s = s[np.argsort(s[:, 0])]
    xs = np.arange(4, 26, 0.5); zs = np.interp(xs, s[:, 0], s[:, 2]); dz = np.gradient(np.gradient(zs)); k = np.argmax(np.where((xs > 9) & (xs < 22), dz, -1e9))
    out['al'] = np.array([xs[k], y0, zs[k]])
    # the canthi: the ends of the lids' opening (the mesh's boundary loop)
    E = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); u, c = np.unique(E, axis=0, return_counts=True); B = V[np.unique(u[c == 1])]
    B = B[B[:, 0] > 5]; out['en'] = B[np.argmin(B[:, 0])]; out['ex'] = B[np.argmax(B[:, 0])]
    out['cornea'] = np.array(T_SHIFT, float); out['ball'] = t['centre']
    return out


def correspondences(t, skull):
    """stage-1 pairs: the depth pegs (De Greef 2006), the vault, the eyes"""
    L, _ = SL.landmarks(); J = SS.mandible_landmarks(L)
    B = np.r_[skull['V'], skull['Vm'], skull['Vt']]; BN = np.r_[SS.normals(skull['V'], skull['Q']), SS.normals(skull['Vm'], skull['Qm']), SS.normals(skull['Vt'], skull['Qt'])]
    V, F = t['V'], t['F']; src, dst, names = [], [], []
    pegs = []
    rh = np.array(L['rh'], float)
    for name, mu, sd, how, a, b in TS.anchors(L, J) + [('Rhinion', RHINION[0], RHINION[1], 'front', 0.0, float(rh[1]))]:
        k = TS.locate(B, BN, how, a, b)
        if k is None: k = TS.locate(B, BN, how, a, b, tol=3.0)
        if k is None: continue
        q, n = B[k], BN[k]
        if name == 'Rhinion': n = np.array([0.0, 0.25, 1.0]) / np.linalg.norm([0.0, 0.25, 1.0])      # (the dorsum's normal: the slab's own corner normal is noisy)
        elif how == 'front' and a == 0.0: n = n * [0, 1, 1] / np.linalg.norm(n[1:])      # (a midline landmark is probed in the midline plane: Labrale inferius's bone normal leaned 31 degrees sideways)
        th = first_hit(V, F, q, n)
        pegs.append((name, mu, sd, q, n))
        if th is None: continue
        src.append(q + th * n); dst.append(q + mu * n); names.append(name)
    # the vault: bone facing out from the vault's centre, outside the temporal fossa and above the face
    C = np.array(SL.VAULT_C); Vc, Nc = skull['V'], SS.normals(skull['V'], skull['Q']); r = Vc - C; r /= np.linalg.norm(r, axis=1)[:, None]
    m = ((Nc * r).sum(1) > 0.8) & (SS.temporal_depth(Vc, C) < 0.2) & ((Vc[:, 1] > 45) | ((Vc[:, 2] < -20) & (Vc[:, 1] > INION_Y)))
    idx = np.nonzero(m)[0]; idx = idx[TS.subsample(Vc[idx], VAULT_STEP)]
    for k in idx:
        q, n = Vc[k], Nc[k]; th = first_hit(V, F, q, n)
        if th is None: continue
        src.append(q + th * n); dst.append(q + VAULT_DEPTH * n); names.append('vault')
    # the eyes: the corneal apex and the ball's centre on ours
    T = t['landmarks'] if 'landmarks' in t else template_landmarks(t); _, ec = TS.eyeballs(L)
    src += [T['cornea'], T['ball']]; dst += [np.array(L['cornea'], float), ec]; names += ['cornea', 'eyeball centre']
    # the neck: the creator's own neck held where it is at its base (PROVISIONAL until the body is measured), so the
    # warp has no free end to swing below the occiput (round 1 kinked the back of the neck at the skull's base)
    nb = V[V[:, 1] < V[:, 1].min() + NECK_BAND]; nb = nb[TS.subsample(nb, VAULT_STEP)]; nb = nb[nb[:, 0] >= 0]
    src += list(nb); dst += list(nb); names += ['neck base'] * len(nb)
    src, dst = np.array(src), np.array(dst)
    # symmetric pairs: mirror everything off the midline, keep midline points once
    off = np.abs(src[:, 0]) > 1.0
    S = np.r_[src, src[off] * [-1, 1, 1]]; D = np.r_[dst, dst[off] * [-1, 1, 1]]
    return dict(S=S, D=D, names=np.array(names + [n + ' (mirror)' for n, o in zip(names, off) if o]), npegs=len(pegs),
                pegs=np.array([(p[1], p[2]) for p in pegs]), pq=np.array([p[3] for p in pegs]), pn=np.array([p[4] for p in pegs]),
                pname=np.array([p[0] for p in pegs]))


def feature_pairs(T1, L, J):
    """stage-2 targets for the warped features (the rules in the module's notes)"""
    N = TM.nose_parts(L); M = TM.mouth_parts(L, J); d, ek = np.array(L['d'], float), np.array(L['ek'], float)
    out = []
    out.append(('pronasale', T1['prn'], N['tip']))
    a = T1['al'].copy(); a[0] = TM.ALAR / 2; out.append(('alare', T1['al'], a))
    c = T1['ch'].copy(); c[0] = MOUTH_W / 2; c[1] = M['stomion'][1]; out.append(('cheilion', T1['ch'], c))
    s = T1['sto'].copy(); s[1] = M['stomion'][1]; out.append(('stomion', T1['sto'], s))
    # the canthi: the WHOLE lid margin stretched evenly between the two targets. Moving only the two corner points
    # (rounds 1 to 3) dragged the inner corner 4 mm into a narrow beak and tore the caruncle's seat (John 2026-12-11, third
    # correction of the caruncle: its visible width was 0.30 of the opening against the approved 0.19)
    xe, xx = d[0] + EN_OFF, ek[0] - EX_OFF; a0, a1 = T1['en'][0], T1['ex'][0]
    for i, q in enumerate(T1['loop']):
        tq = q.copy()
        if not CANTHI_FROM_CREATOR: tq[0] = xe + (q[0] - a0) / (a1 - a0) * (xx - xe)
        out.append(('lid margin %d' % i, q, tq))
    return out


def warp(t, cp):
    """stage 1 (pegs, vault, eyes), then stage 2 (features) holding stage 1's pairs"""
    L, _ = SL.landmarks(); J = SS.mandible_landmarks(L)
    m1 = tps_fit(cp['S'], cp['D']); V1 = tps_apply(m1, t['V'])
    T0 = template_landmarks(t); T1 = {k: tps_apply(m1, v[None])[0] for k, v in T0.items()}
    Eb = np.sort(np.r_[t['F'][:, [0, 1]], t['F'][:, [1, 2]], t['F'][:, [2, 0]]], 1); ub, cb = np.unique(Eb, axis=0, return_counts=True); bv = np.unique(ub[cb == 1]); bv = bv[t['V'][bv, 0] > 5]
    bv = bv[np.argsort(np.arctan2(t['V'][bv, 1] - t['V'][bv, 1].mean(), t['V'][bv, 0] - t['V'][bv, 0].mean()))][::12]; T1['loop'] = V1[bv]
    fp = feature_pairs(T1, L, J)
    S2 = [cp['D']]; D2 = [cp['D']]
    for name, a, b in fp:
        S2.append(a[None]); D2.append(b[None])
        if abs(a[0]) > 1.0: S2.append(a[None] * [-1, 1, 1]); D2.append(b[None] * [-1, 1, 1])
    m2 = tps_fit(np.concatenate(S2), np.concatenate(D2))
    V2 = tps_apply(m2, V1)
    ball = tps_apply(m2, tps_apply(m1, t['ballV'])); car = tps_apply(m2, tps_apply(m1, t['carV']))
    feats = np.array([(n, *np.round(a, 2), *np.round(b, 2)) for n, a, b in fp], dtype=object)
    V2 = fair_sides(V2, t['F'])
    V3, seat = seat_eyes(V2, t['F'], L); Vseat = V3.copy()      # (the lids laid on our eyeball: John 2026-12-11 "seat the eyeballs")
    col = recolour_lips(t['col'], V3, t['F'], None); red = np.zeros(len(V3))
    if SCULPT_LIPS: V3, lips = sculpt_lips(V3, t['F'], L, J); seat['lips'] = lips; red = sculpt_lips.red; col = recolour_lips(t['col'], V3, t['F'], red)
    col = smooth_skin_paint(strip_makeup(col, V3, t['F'], L, red), V3, t['F'], red)
    if CANTHI_FROM_CREATOR: car, carU = ride_caruncle(t['carV'], car, V2, Vseat, t['V'], t['F'], L); carF = t['carF']; seat['caruncle'] = ride_caruncle.report
    else: car, carF, carU = carve_caruncle(Vseat, t['F'], L); seat['caruncle'] = carve_caruncle.report      # (carved in a lacus medial to the globe: only for the bone rule's corner)
    return dict(V=V3, Vunseated=V2, ballV=ball, carV=car, carF=carF, feats=feats, seat=np.array(json.dumps(seat)), col=col, carU=carU)


def edges(F):
    return np.unique(np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1), axis=0)


def seat_eyes(V, F, L):
    """seat the lids on our eyeball: the margin on the globe (MARGIN_GAP), the lid's skin at least LID_THICK off it, the
    move spread smoothly into the skin around (harmonic fill, numpy only so it runs inside Blender)"""
    V = V.copy(); _, ec = TS.eyeballs(L); E = edges(F); u_all = np.zeros(len(V)); report = {}
    Es = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); uu, cc = np.unique(Es, axis=0, return_counts=True); margin_all = np.unique(uu[cc == 1])
    for sx in (1, -1):
        c = ec * [sx, 1, 1]; near = np.linalg.norm(V - c, axis=1) < 26; mg = margin_all[np.linalg.norm(V[margin_all] - c, axis=1) < 26]
        # geodesic distance from the margin over the skin (Bellman-Ford relaxation on the edges inside the region)
        g = np.full(len(V), 1e9); g[mg] = 0; Er = E[near[E[:, 0]] & near[E[:, 1]]]; le = np.linalg.norm(V[Er[:, 0]] - V[Er[:, 1]], axis=1)
        for _ in range(200):
            g0 = g.copy(); np.minimum.at(g, Er[:, 0], g[Er[:, 1]] + le); np.minimum.at(g, Er[:, 1], g[Er[:, 0]] + le)
            if np.array_equal(g, g0): break
        dist = np.linalg.norm(V - c, axis=1) - GLOBE_R; need = MARGIN_GAP + (LID_THICK[0] - MARGIN_GAP) * np.clip(g / LID_THICK[1], 0, 1)
        u = np.zeros(len(V)); fixed = np.zeros(len(V), bool)
        # the margin on the globe, in and out, between the corners; at the corners (caruncle, lateral angle) only out
        # (the outer corner too: the lateral canthal tendon holds the lids' corner on the globe; only the inner corner,
        #  where the caruncle sits in the lacrimal lake, stays free. Render #453 showed a dark gap at the outer corner)
        xs = V[mg, 0] * sx; lo = xs.min() + 3.0; mid = xs > lo
        u[mg[mid]] = need[mg[mid]] - dist[mg[mid]]; u[mg[~mid]] = np.maximum(0, need[mg[~mid]] - dist[mg[~mid]]); fixed[mg] = True
        push = near & (g < 1e8) & (dist < need) & ~fixed; u[push] = need[push] - dist[push]; fixed[push] = True
        # the rest of the region follows smoothly; zero at the region's edge (g past 14 mm)
        free = near & (g < 14) & ~fixed; edge = near & ~free & ~fixed; u[edge] = 0
        nb_sum = np.zeros(len(V)); nb_n = np.zeros(len(V)); np.add.at(nb_n, Er[:, 0], 1); np.add.at(nb_n, Er[:, 1], 1)
        for _ in range(600):
            nb_sum[:] = 0; np.add.at(nb_sum, Er[:, 0], u[Er[:, 1]]); np.add.at(nb_sum, Er[:, 1], u[Er[:, 0]])
            u[free] = nb_sum[free] / np.maximum(nb_n[free], 1)
        dirn = (V - c) / np.linalg.norm(V - c, axis=1)[:, None]; m = near & ((g < 14) | fixed); V[m] += dirn[m] * u[m, None]; u_all[m] = u[m]
        d2 = np.linalg.norm(V[mg] - c, axis=1) - GLOBE_R
        report['right' if sx > 0 else 'left'] = dict(margin_gap_min=round(float(d2.min()), 2), margin_gap_median=round(float(np.median(d2)), 2), margin_gap_max=round(float(d2.max()), 2),
                                                     skin_inside_ball=int((np.linalg.norm(V[near] - c, axis=1) < GLOBE_R - 0.01).sum()), largest_move=round(float(np.abs(u[m]).max()), 2))
    return V, report


SCULPT_LIPS = True   # round 2 (in mm). Round 1 (render #455, 2026-12-11) crumpled the skin around the mouth. Cause, a method error: the skin
                     # beyond the vermilion border was mapped in units of each column's lip height, so where the lips taper to
                     # nothing at the corners that skin was stretched into ridges, and above t = 3 the mass was held constant
                     # up to the zone's edge, leaving a step. To redo in mm with a smooth mask, checked on the mass map first.
LIPS = dict(
    philtrum=10.2,     # philtrum width cph-cph, mm, women: 10.21 (SD 1.80), 200 young adults (Surg Radiol Anat 2017, doi 10.1007/s00276-017-1840-0);
                       # was 11.7 from PMC7984336 table 3, which pools both sexes (20 to 29)
    upper=7.5,         # upper vermilion height at the midline, as built (the same table: 8.10, SD 1.40, at 20 to 29)
    lower=9.5,         # lower vermilion height at the midline, as built (the same table: 9.79, SD 1.56)
    bow=1.0,           # PROVISIONAL: the Cupid's bow, how far each peak (at the philtrum's columns) rises above the midline dip, mm
    column=1.0,        # PROVISIONAL: the philtrum's columns, ridge height mm (0.8 read as a thin line in #456, John: "too thin")
    column_in=0.9,     # EXPERIMENTAL: the column's slope toward the groove (sigma, mm): a crisp inner edge
    column_out=2.2,    # EXPERIMENTAL: its slope out toward the cheek (sigma, mm): a soft outer side; together about 3.6 mm across at half height
    column_top=3.5,    # PROVISIONAL: half the columns' spacing where they meet the nose (they converge upward)
    roll=0.4,          # PROVISIONAL: the white roll along the upper vermilion border, ridge height mm
    taper=0.7,         # EXPERIMENTAL: how the vermilion height falls to nothing at the corners, h = peak (1 - s^2)^taper
)
LIP_FADE = 5.0       # EXPERIMENTAL: how far beyond the red's border the change fades out, mm
LIP_RELAX = 20       # smoothing passes over the change (each about half a vertex spacing, 1 mm)


def sculpt_lips(V, F, L, J):
    """reshape the lips' red (vermilion) from the measured outline, working in mm (round 2; round 1 worked in units of
    each column's lip height and crumpled the corners). The lips' mass is measured against a smoothed face; inside the
    new outline each column takes the midline's own profile (as built, in range), compressed to that column's height and
    scaled down toward the corners; outside the outline the change fades out over LIP_FADE mm; the whole change is then
    relaxed over the mesh so no edge or kink is left. John 2026-12-11: the lips looked massive"""
    P = LIPS; V = V.copy(); E = edges(F); n = len(V); M = TM.mouth_parts(L, J); half = MOUTH_W / 2; s0 = M['stomion'][1]
    reg = (np.abs(V[:, 0]) < half + 22) & (V[:, 1] > s0 - 32) & (V[:, 1] < s0 + 36) & (V[:, 2] > 70)
    inner = (np.abs(V[:, 0]) < half + 12) & (V[:, 1] > s0 - 20) & (V[:, 1] < s0 + 26) & (V[:, 2] > 70)
    Er = E[reg[E[:, 0]] & reg[E[:, 1]]]; cnt = np.zeros(n); np.add.at(cnt, Er[:, 0], 1); np.add.at(cnt, Er[:, 1], 1); B = V.copy()
    for _ in range(400):
        acc = np.zeros_like(V); np.add.at(acc, Er[:, 0], B[Er[:, 1]]); np.add.at(acc, Er[:, 1], B[Er[:, 0]]); B[inner] = acc[inner] / np.maximum(cnt[inner], 1)[:, None]
    N = tri_normals(V, F); C = ((V - B) * N).sum(1); x, y = V[:, 0], V[:, 1]; ax = np.abs(x)
    # the parting line: the least mass in each 1 mm column, then a smooth even curve through those (no per-column noise)
    xc, yc = [], []
    for c in np.arange(0, half + 0.5, 1.0):
        m = inner & (np.abs(ax - c) < 0.6) & (np.abs(y - s0) < 4)
        if m.sum() > 3: xc.append(c); yc.append(y[m][np.argmin(C[m])])
    co = np.polyfit(np.r_[xc, -np.array(xc)], np.r_[yc, yc], 4); ys = np.polyval(co, np.clip(ax, 0, half))
    # the outline (mm): heights at each column; the bow's peaks over the philtrum's columns; both lips to nothing at the corners
    pk = P['philtrum'] / 2; sx = np.clip((ax - pk) / (half - pk), 0, 1)
    hu = np.where(ax < pk, P['upper'] + P['bow'] * (ax / pk) ** 2, (P['upper'] + P['bow']) * np.clip(1 - sx ** 2, 0, 1) ** P['taper'])
    hl = P['lower'] * np.clip(1 - (ax / half) ** 2, 0, 1) ** P['taper']
    tap_u = np.sqrt(np.clip(hu / (P['upper'] + P['bow']), 0, 1)); tap_l = np.sqrt(np.clip(hl / P['lower'], 0, 1))
    up = y - ys; dn = ys - y
    # the midline's own profiles, in mm from the parting, inside the red
    mid = inner & (ax < 1.0); qu = np.linspace(0, P['upper'], 31); ql = np.linspace(0, P['lower'], 31)
    def prof(d, q):
        return np.array([np.median(C[mid & (np.abs(d - a) < 0.5)]) if (mid & (np.abs(d - a) < 0.5)).any() else 0.0 for a in q])
    pu = prof(up, qu); pl = prof(dn, ql)
    in_u = (up >= 0) & (up <= hu) & (ax <= half); in_l = (dn > 0) & (dn <= hl) & (ax <= half)
    T = C.copy()
    T[in_u] = np.interp(up[in_u] * P['upper'] / np.maximum(hu[in_u], 0.3), qu, pu) * tap_u[in_u]
    T[in_l] = np.interp(dn[in_l] * P['lower'] / np.maximum(hl[in_l], 0.3), ql, pl) * tap_l[in_l]
    D = np.zeros(n); D[in_u | in_l] = np.minimum(T - C, 0)[in_u | in_l]      # (only take away: round 2a added mass where the creator's lips dip beside the midline)
    # outside the red: the change at the nearest border (same column) fading out over LIP_FADE mm
    bu, bl = np.zeros(n), np.zeros(n)
    for c in np.arange(0, half + 12.5, 1.0):
        col = np.abs(ax - c) < 0.5; cc = min(c, half)
        mu_ = inner & (np.abs(ax - cc) < 0.6) & in_u & (up > hu - 1.2); ml_ = inner & (np.abs(ax - cc) < 0.6) & in_l & (dn > hl - 1.2)
        bu[col] = np.median(D[mu_]) if mu_.any() else 0.0; bl[col] = np.median(D[ml_]) if ml_.any() else 0.0
    fade = lambda d: 1 - np.clip(d / LIP_FADE, 0, 1) ** 2 * (3 - 2 * np.clip(d / LIP_FADE, 0, 1))      # (smoothstep from 1 at the border to 0)
    out_u = inner & ~in_u & ~in_l & (up > 0); out_l = inner & ~in_u & ~in_l & (dn > 0)
    du = np.where(ax <= half, up - hu, np.hypot(np.clip(up, 0, None), ax - half)); dl = np.where(ax <= half, dn - hl, np.hypot(np.clip(dn, 0, None), ax - half))
    D[out_u] = bu[out_u] * fade(np.clip(du[out_u], 0, None)); D[out_l] = bl[out_l] * fade(np.clip(dl[out_l], 0, None))
    lock = np.clip((ax - 1.0) / 4.0, 0, 1)      # (the midline kept as built: its profile and pegs are in range)
    D *= lock
    # the details: the white roll along the upper border, the philtrum's columns rising to the nose
    X = P['roll'] * tap_u * np.exp(-((up - hu) / 0.8) ** 2) * (ax <= half + 2)
    sn_y = s0 + UPPER_LIP; f = np.clip((y - (ys + P['upper'])) / max(UPPER_LIP - P['upper'], 1), 0, 1); colx = pk + (P['column_top'] - pk) * f
    sig = np.where(ax < colx, P['column_in'], P['column_out'])
    X += np.where((f > 0) & (f < 1), P['column'] * np.exp(-0.5 * ((ax - colx) / sig) ** 2) * np.sin(np.pi * f) ** 0.5, 0)
    D = D * inner
    # relax the change over the mesh (keeps every edge soft), the region's rim held at zero
    Ei = E[inner[E[:, 0]] & inner[E[:, 1]]]; ci = np.zeros(n); np.add.at(ci, Ei[:, 0], 1); np.add.at(ci, Ei[:, 1], 1)
    for _ in range(LIP_RELAX):
        acc = np.zeros(n); np.add.at(acc, Ei[:, 0], D[Ei[:, 1]]); np.add.at(acc, Ei[:, 1], D[Ei[:, 0]]); D = np.where(inner, 0.5 * D + 0.5 * acc / np.maximum(ci, 1), 0)
    D = D * lock + X * inner      # (the lock again after relaxing, then the roll and the columns)
    for _ in range(4):      # (a light relax of the details too, so no single row of vertices carries an edge)
        acc = np.zeros(n); np.add.at(acc, Ei[:, 0], D[Ei[:, 1]]); np.add.at(acc, Ei[:, 1], D[Ei[:, 0]]); D = np.where(inner, 0.5 * D + 0.5 * acc / np.maximum(ci, 1), 0)
    V = V + N * D[:, None]
    # how much of each vertex is lip red: the new outline, with a soft 0.5 mm edge (for the colour pass)
    eu = np.where(ax <= half, hu - up, -1.0); el_ = np.where(ax <= half, hl - dn, -1.0)
    red = np.where(up >= 0, np.clip(eu / 0.5 + 0.5, 0, 1), np.clip(el_ / 0.5 + 0.5, 0, 1)) * inner
    sculpt_lips.red = red
    return V, dict(mouth_width=MOUTH_W, philtrum=P['philtrum'], upper=P['upper'], lower=P['lower'], largest_move=round(float(np.abs(D).max()), 2))


SKIN_PASSES = 60     # smoothing passes over the creator's skin paint (each about 1 mm): John 2026-12-11 "stop rendering with
                     # pores and creases, only smooth skin" (and the standing rule: smooth skin). Removes the pore mottling,
                     # freckle dots and painted creases; the brows and the lip red are kept as they are


TEMPLATE_BALL_R = 14.041963626514313   # the creator eye's ball radius (reference_head_v32b.npz 'radius')
CAR_TUCK = 0.4       # the caruncle kept this far behind the lid skin where it would stand in front of it, mm (the approved
                     # eye build's value, creator_caruncle_fit.py CAR_TUCK)


FAIR_PASSES = 40     # Taubin fairing passes (lambda 0.5, mu -0.53: smooths without shrinking) over the side of the face and the neck:
                     # the creator mesh carries a band of fine ridges there (0.13 mm, from in front of the ear down the jaw
                     # into the neck) that the warp drew out into streaks (John 2026-12-11: "the strain from the top of the cheek down to the neck")


def fair_sides(V, F):
    V = V.copy(); E = edges(F); n = len(V); ax = np.abs(V[:, 0]); ss = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
    # the side of the face behind the cheek's front, the jaw's underside and the neck; fading in over 8 mm; the ear's seat included
    w = ss((ax - 22) / 8) * ss((62 - V[:, 2]) / 10) * ss((20 - V[:, 1]) / 10)
    w = np.maximum(w, ss((-78 - V[:, 1]) / 8))      # (all of the neck and under the jaw)
    cnt = np.zeros(n); np.add.at(cnt, E[:, 0], 1); np.add.at(cnt, E[:, 1], 1); cnt = np.maximum(cnt, 1)[:, None]
    for _ in range(FAIR_PASSES):
        for k in (0.5, -0.53):
            acc = np.zeros_like(V); np.add.at(acc, E[:, 0], V[E[:, 1]]); np.add.at(acc, E[:, 1], V[E[:, 0]]); V = V + k * w[:, None] * (acc / cnt - V)
    return V

# The caruncle and plica carved in our own lacus (John 2026-12-11, fourth raise: "it was right before we decided to rebuild
# the entire skull"). Diagnosis: the approved piece was never a free-standing part. ref_plica_carve.py built it as a depth
# field over the inner corner of ONE eye: that eye's ball (28 mm), that eye's lid margin and that eye's lid skin. The skull
# rebuild changed all three (24.2 mm ball, canthus from Stephan and Davidson, lids seated on the new globe), and rounds 1 to 3
# bent the old finished piece to follow. This reruns the approved carve on the new inputs instead: same order, same ratios
# (sizes are fractions of the iris, so they follow the ball), numpy only so it runs inside Blender.
CARVE = dict(car_w=0.31, car_h=0.28, plica_w=0.065, plica_h=0.45, plica_bow=0.35, valley=0.35, car_lift=0.9, under=1.4)   # ref_plica_carve.py P, unchanged
CARVE_RES = 0.05     # the carve's grid, mm (as approved)
CARVE_BASIN = 2.5    # EXPERIMENTAL: the basin may lie this much deeper than CARVE_FLOOR to meet the globe at the plica's edge, mm
CARVE_RIM = 1.2      # EXPERIMENTAL: the basin rises to the lid margin over this width inside the opening, mm
CARVE_SINK = 0.6      # EXPERIMENTAL: the lacus floor at the apex lies this far behind the corner's lid margin, mm (the approved cut: 0.5)
CARVE_DIVE = 1.5      # EXPERIMENTAL: extra depth behind the lid skin at the piece's hidden edge, mm
CARVE_PAST = 0.3      # the piece ends this far past the plica's free edge, at its foot on the globe, mm (approved: 1.0; on our ball that strip
                      # showed as a grey band with an edge line across the white, render #464)
CARVE_FLOOR = 3.0    # the lacus floor lies this far behind the lid skin where the globe is not in front, mm (as approved)


def _gauss(a, sigma):
    r = int(4 * sigma + 0.5); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    for ax in (0, 1):
        pad = [(0, 0), (0, 0)]; pad[ax] = (r, r); b = np.pad(a, pad, mode='symmetric')
        a = np.apply_along_axis(lambda v: np.convolve(v, k, mode='valid'), ax, b)
    return a


def _front_depth(V, F, x0, x1, y0, y1, res, zmin=-1e9):
    """the mesh's frontmost depth (z) on a grid seen from the front; nan where nothing"""
    W = int((x1 - x0) / res); H = int((y1 - y0) / res); Z = np.full((H, W), -1e9)
    T = V[F]; m = (T[:, :, 0].max(1) > x0) & (T[:, :, 0].min(1) < x1) & (T[:, :, 1].max(1) > y0) & (T[:, :, 1].min(1) < y1) & (T[:, :, 2].min(1) > zmin)
    for P in T[m]:
        xs = (P[:, 0] - x0) / res; ys = (y1 - P[:, 1]) / res
        i0 = max(int(np.floor(xs.min())), 0); i1 = min(int(np.ceil(xs.max())), W - 1); j0 = max(int(np.floor(ys.min())), 0); j1 = min(int(np.ceil(ys.max())), H - 1)
        if i1 < i0 or j1 < j0: continue
        gx, gy = np.meshgrid(np.arange(i0, i1 + 1) + 0.5, np.arange(j0, j1 + 1) + 0.5); dd = (xs[1] - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (ys[1] - ys[0])
        if abs(dd) < 1e-12: continue
        l1 = ((gx - xs[0]) * (ys[2] - ys[0]) - (xs[2] - xs[0]) * (gy - ys[0])) / dd; l2 = ((xs[1] - xs[0]) * (gy - ys[0]) - (gx - xs[0]) * (ys[1] - ys[0])) / dd; l0 = 1 - l1 - l2
        mk = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6); zz = l0 * P[0, 2] + l1 * P[1, 2] + l2 * P[2, 2]; sub = Z[j0:j1 + 1, i0:i1 + 1]; sub[mk] = np.maximum(sub[mk], zz[mk])
    return np.where(Z > -1e8, Z, np.nan)


def _signed_dist(poly, X, Y):
    """+ inside the closed polygon, - outside, mm"""
    q = np.c_[X.ravel(), Y.ravel()]; a = poly; b = np.roll(poly, -1, 0); best = np.full(len(q), 1e18); inside = np.zeros(len(q), bool)
    for p0, p1 in zip(a, b):
        e = p1 - p0; t = np.clip(((q - p0) @ e) / max(e @ e, 1e-12), 0, 1); best = np.minimum(best, ((q - (p0 + t[:, None] * e)) ** 2).sum(1))
        cr = ((p0[1] > q[:, 1]) != (p1[1] > q[:, 1])); xi = p0[0] + (q[:, 1] - p0[1]) * (p1[0] - p0[0]) / (p1[1] - p0[1] + 1e-30); inside ^= cr & (q[:, 0] < xi)
    return (np.sqrt(best) * np.where(inside, 1, -1)).reshape(X.shape)


def carve_caruncle(V, F, L):
    """ref_plica_carve.py on the seated head: the caruncle blocked as one soft mound in the lacus, the plica carved as a
    crescent ridge with a sharp free edge facing the cornea, a valley between. A depth field over the inner corner seen
    from the front, offset from a smooth floor (the globe where it is in front, else CARVE_FLOOR behind the lid skin),
    kept `under` mm beneath the lids and CAR_TUCK behind any lid skin it would stand in front of."""
    P = CARVE; _, ec = TS.eyeballs(L); R = GLOBE_R; IRIS = 2 * R * np.sin(np.radians(29.2)); res = CARVE_RES; rep = {}
    ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
    Eb = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); ub, cb = np.unique(Eb, axis=0, return_counts=True); bvs = np.unique(ub[cb == 1])
    CW, CH, PW = P['car_w'] * IRIS, P['car_h'] * IRIS, P['plica_w'] * IRIS; outV, outF, outU = [], [], []; n0 = 0
    for sx in (1, -1):
        Vm = V * [sx, 1, 1]; C = ec.astype(float)      # (worked on the +x side; the other eye mirrored in and out)
        bv = bvs[(Vm[bvs, 0] > 5) & (np.linalg.norm(Vm[bvs] - C, axis=1) < 26)]; m = Vm[bv, :2]
        inb = np.zeros(len(V), bool); inb[bv] = True; be = ub[cb == 1]; be = be[inb[be[:, 0]] & inb[be[:, 1]]]; nxt = {}      # (the margin walked edge by edge: sorting by angle zigzags at the corners)
        for p0, p1 in be: nxt.setdefault(int(p0), []).append(int(p1)); nxt.setdefault(int(p1), []).append(int(p0))
        chain = [int(be[0, 0])]; prev = None
        while True:
            nx = [q for q in nxt[chain[-1]] if q != prev]
            if not nx or nx[0] == chain[0]: break
            prev = chain[-1]; chain.append(nx[0])
        m = Vm[chain, :2]; cA = m[np.argmin(m[:, 0])]
        x0, x1, y0, y1 = cA[0] - 1.5, cA[0] + CW + PW + 3.0, cA[1] - 4.0, cA[1] + 7.0
        W = int((x1 - x0) / res); H = int((y1 - y0) / res); X, Y = np.meshgrid(x0 + (np.arange(W) + 0.5) * res, y1 - (np.arange(H) + 0.5) * res)
        Ff = F if sx > 0 else F[:, ::-1]; skin = _front_depth(Vm, Ff, x0, x1, y0, y1, res, zmin=C[2] - 5.0);      # (the face's front only: the back of the head shows through the opening)
        sd = _signed_dist(m, X, Y)
        rho2 = (X - C[0]) ** 2 + (Y - C[1]) ** 2; ball = C[2] + np.sqrt(np.maximum(R * R - rho2, 0))
        sk = _gauss(np.where(np.isnan(skin), np.nanmedian(skin), skin), 12); u = (X - cA[0]) / (CW + PW)
        cy = cA[1] + 0.35 * CH; yc = (Y - cy) / (0.55 * CH); xc = (X - (cA[0] + 0.55 * CW)) / (0.55 * CW)
        mound = P['car_lift'] * np.exp(-(xc ** 2 + yc ** 2) ** 1.5)
        xp = cA[0] + CW + PW + P['plica_bow'] * (((Y - cy) / (0.9 * CH)) ** 2 - 1); s = X - xp
        # the floor. Approved: the globe where it is in front, else CARVE_FLOOR behind the lid skin. Under the approved 28 mm ball
        # the globe was in front across the whole corner. Ours ends ball_edge_from_corner (3.1 mm) short of the corner, so that rule
        # left the plica on a shelf 2 mm in front of the globe with a cliff at its edge (cut, 2026-12-11). The plica is a fold of
        # the bulbar conjunctiva, continuous with the globe's surface, so the basin is held no shallower than the globe's depth
        # at the plica's free edge, row by row (EXPERIMENTAL: CARVE_BASIN bounds how deep that may go past the ball's rim)
        # Round 2 (render #463: the piece read as a faceted block, a flat basin 2 mm deep with steep walls up to the lids).
        # In the approved cut the caruncle's body lies at the corner lids' own depth and runs out onto the globe. So the floor
        # is a ramp: CARVE_SINK behind the corner's margin at the apex, down or up to the globe's depth at the plica's free edge.
        zA = float(np.median(Vm[chain, 2][m[:, 0] < cA[0] + 2.0])) - CARVE_SINK
        B = C[2] + np.sqrt(np.maximum(R * R - (xp - C[0]) ** 2 - (Y - C[1]) ** 2, 0)); B = np.maximum(B, zA - CARVE_BASIN)
        uu = np.clip(u, 0, 1); floor = _gauss(np.maximum(ball, zA + (B - zA) * uu * uu * (3 - 2 * uu)), 6)
        plica = P['plica_h'] * ss(-PW - 0.25, -0.15, s) * (1 - ss(-0.05, 0.12, s)); valley = P['valley'] * np.exp(-((s + PW + 0.3) / 0.3) ** 2)
        lat = ss(-0.05, 0.25, s)
        Z = (1 - lat) * (floor + mound + plica - valley) + lat * np.maximum(ball, floor)
        Z = np.where(lat > 0.99, np.maximum(ball, floor) + 0.02, Z)
        Z = np.maximum(Z, np.where(ball > C[2] + 0.5, ball + 0.05, -1e9))
        # the rim. Under the approved ball the lid margins at the corner lay on the piece (both rested on the globe). Here the
        # margins stand 2 to 3 mm in front of the basin, which would show as a slot behind the lid's edge in the 3/4 view. The
        # lid's lining (palpebral conjunctiva) is continuous with the basin, so within CARVE_RIM of the margin the piece rises
        # to meet the margin from behind (EXPERIMENTAL width)
        mz = Vm[chain, 2]; q = np.c_[X.ravel(), Y.ravel()]; near_i = np.empty(len(q), int)
        for i0 in range(0, len(q), 20000): near_i[i0:i0 + 20000] = np.argmin(((q[i0:i0 + 20000, None, :] - m[None]) ** 2).sum(2), axis=1)
        zl = _gauss(mz[near_i].reshape(X.shape), 4) - 0.15; wl = (1 - ss(0.0, CARVE_RIM, sd)) * (1 - lat)
        Z = Z * (1 - wl) + np.maximum(Z, zl) * wl
        # under the lids the piece dives away from the skin (CAR_TUCK at the margin, CARVE_DIVE more by `under` mm in): the skin
        # of the nose wall is steep, and a constant tuck in depth let the piece's edge poke through it in the 3/4 view (#463)
        lim = skin - CAR_TUCK - CARVE_DIVE * np.clip(-sd / P['under'], 0, 1); tuck = ~np.isnan(skin) & (Z > lim); Z = np.where(tuck, lim, Z)
        Zs = _gauss(Z, 3); sm = 1 - ss(-0.5, -0.2, s) * (1 - ss(0.1, 0.4, s)); Z = Z * (1 - sm) + Zs * sm      # (creases eased; the plica's free edge kept sharp)
        Z = np.maximum(Z, np.where(ball > C[2] + 0.5, ball + 0.05, -1e9)); Z = np.where(tuck, np.minimum(Z, lim), Z)
        keep = (sd > -P['under']) & (X < xp + CARVE_PAST) & (X > cA[0] - 1.2)
        idx = -np.ones((H, W), int); kk = np.argwhere(keep); idx[kk[:, 0], kk[:, 1]] = np.arange(len(kk))
        Vc = np.c_[X[keep] * sx, Y[keep], Z[keep]]
        a = idx[:-1, :-1]; b = idx[:-1, 1:]; c = idx[1:, 1:]; e = idx[1:, :-1]; ok = (a >= 0) & (b >= 0) & (c >= 0) & (e >= 0)
        Fc = np.r_[np.c_[a[ok], e[ok], c[ok]], np.c_[a[ok], c[ok], b[ok]]]
        if sx < 0: Fc = Fc[:, ::-1]
        vis = keep & (sd > 0); so = (Z - ball)[keep & (rho2 < (R - 1.0) ** 2)]
        rep['right' if sx > 0 else 'left'] = dict(
            caruncle_mm=[round(CW, 2), round(CH, 2)], plica_mm=round(PW, 2), corner=[round(float(cA[0]), 2), round(float(cA[1]), 2)],
            ball_edge_from_corner=round(float(C[0] - R - cA[0]), 2), opening=[round(float(np.ptp(m[:, 0])), 2), round(float(np.ptp(m[:, 1])), 2)],
            visible_mm=[round(float(np.ptp(X[vis])), 2), round(float(np.ptp(Y[vis])), 2)] if vis.any() else None,
            visible_share_of_opening=round(float(np.ptp(X[vis]) / np.ptp(m[:, 0])), 3) if vis.any() else None,
            hidden_share=round(float(1 - vis.sum() / keep.sum()), 2), tucked=int((tuck & keep).sum()), verts=int(keep.sum()),
            over_ball_standoff_median=round(float(np.median(so)), 2) if len(so) else None, floor_behind_corner=round(float(np.nanmedian(skin) - np.median(floor[keep])), 2))
        outV.append(Vc); outF.append(Fc + n0); outU.append(np.clip(u[keep], 0, 1) + lat[keep]);      # (0 the apex, 1 the plica's free edge, 1 to 2 the strip of bulbar conjunctiva past it, lying on the white)
        n0 += len(Vc)
    carve_caruncle.report = rep
    return np.concatenate(outV), np.concatenate(outF), np.concatenate(outU)


def ride_caruncle(cT, cW, V2, Vs, VT, F, L):
    """the caruncle and plica on our eyeball, without reprojecting point by point (round 2 did that and tore the piece
    into strips). Across the face (x, y) each point is where the two warps put it, so it follows the lids. In depth it is
    a smooth blend of two rules, by where the point lies:
      the body (medial, in the lacrimal lake beside the ball): its depth against the lids' inner corner, as approved
      the plica (lateral, on the ball): its own standoff over the approved ball, put over ours (creator_caruncle_fit.py)
    Our ball is 24.2 mm against the creator's 28, so its medial edge lies 3 to 5 mm lateral of the inner corner: the body
    fills that gap (anatomy: the caruncle sits in the lacus lacrimalis medial to the globe, the plica on the globe).
    The tint U (0 the body, 1 the plica's free edge) is rebuilt from the approved piece's medial-to-lateral position
    (PROVISIONAL: the creator's own U was lost in the 2026-12-11 cleanup)"""
    _, ec = TS.eyeballs(L); out = cW.copy(); U = np.zeros(len(cW)); rep = {}; ss = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
    Eb = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); ub, cb = np.unique(Eb, axis=0, return_counts=True); bv = np.unique(ub[cb == 1])
    ctT = np.array(T_SHIFT) + [0, 0, -15.344469]      # the approved ball's centre (reference_head_v32b.npz 'centre')
    def corner(VV, sx):      # the lids' inner corner: its x, and the margin's median depth within 2.5 mm of it
        B = VV[bv]; B = B[B[:, 0] * sx > 5]; x0 = (B[:, 0] * sx).min(); return x0, float(np.median(B[B[:, 0] * sx < x0 + 2.5, 2]))
    for sx in (1, -1):
        side = cW[:, 0] * sx > 0; c = ec * [sx, 1, 1]; ct = ctT * [sx, 1, 1]; P = cW[side].copy(); T = cT[side]
        x0T, zcT = corner(VT, sx); x0, zc = corner(Vs, sx)
        rhoT = np.hypot(T[:, 0] - ct[0], T[:, 1] - ct[1]); so = T[:, 2] - (ct[2] + np.sqrt(np.maximum(TEMPLATE_BALL_R ** 2 - rhoT ** 2, 0)))
        rho = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1]); z_ball = c[2] + np.sqrt(np.maximum(GLOBE_R ** 2 - rho ** 2, 0)) + np.maximum(so, PLICA_GAP)
        z_body = zc + (T[:, 2] - zcT)
        u = np.clip((T[:, 0] * sx - x0T - 2.0) / 2.5, 0, 1)      # (approved: visible from the corner 4.5 mm out; body the first 2, plica the rest)
        if CANTHI_FROM_CREATOR:      # (the tint as ref_plica_carve.py defines it: 0 at the lacus's apex, 1 at the plica's free edge, (car_w + plica_w) = 0.375 iris
            # widths out. My rebuilt tint above started 2 mm out, which kept the piece red across its whole visible width, render #466)
            u = np.clip((T[:, 0] * sx - x0T) / (0.375 * 2 * TEMPLATE_BALL_R * np.sin(np.radians(29.2))), 0, 1)
        wb = np.maximum(1 - ss((u - 0.1) / 0.6), ss((rho - (GLOBE_R - 3.0)) / 2.5))      # (body rule medially, and wherever the ball's edge is near)
        if CANTHI_FROM_CREATOR: wb = ss((rho - (GLOBE_R - 1.2)) / 1.0)      # (creator_caruncle_fit.py: the standoff over the ball; the lids' depth only from 1.2 mm inside the ball's rim outward. The fit's 2.5 mm blend left a shelf 1.5 mm proud of our ball beside the corner, cut 2026-12-11)
        P[:, 2] = np.maximum(z_body * wb + z_ball * (1 - wb), np.where(rho < GLOBE_R, c[2] + np.sqrt(np.maximum(GLOBE_R ** 2 - rho ** 2, 0)) + PLICA_GAP, -1e9))
        if CANTHI_FROM_CREATOR:      # (the tuck, creator_caruncle_fit.py: where the piece would stand in front of lid or nose-wall skin it is put CAR_TUCK behind it)
            Pm = P * [sx, 1, 1]; x0b, x1b, y0b, y1b = Pm[:, 0].min() - 0.5, Pm[:, 0].max() + 0.5, Pm[:, 1].min() - 0.5, Pm[:, 1].max() + 0.5; res = 0.05
            sk = _front_depth(Vs * [sx, 1, 1], F if sx > 0 else F[:, ::-1], x0b, x1b, y0b, y1b, res, zmin=c[2] - 5.0)
            ii = np.clip(((y1b - Pm[:, 1]) / res).astype(int), 0, sk.shape[0] - 1); jj = np.clip(((Pm[:, 0] - x0b) / res).astype(int), 0, sk.shape[1] - 1); gz = sk[ii, jj]
            nt = ~np.isnan(gz) & (P[:, 2] > gz - CAR_TUCK); P[:, 2] = np.where(nt, gz - CAR_TUCK, P[:, 2]); tucked = int(nt.sum()); hidden = float((~np.isnan(gz)).mean())
        out[side] = P; U[side] = u
        over = rho < GLOBE_R - 1.0; sob = P[over, 2] - (c[2] + np.sqrt(GLOBE_R ** 2 - rho[over] ** 2))
        rep['right' if sx > 0 else 'left'] = dict(over_ball_share=round(float(over.mean()), 2), over_ball_standoff_median=round(float(np.median(sob)), 2) if over.any() else None, corner_x=round(float(x0), 2), corner_z=round(zc, 2), **(dict(tucked=tucked, hidden_share=round(hidden, 2), corner_from_pupil=round(float(c[0] * sx - x0), 2)) if CANTHI_FROM_CREATOR else {}))
    ride_caruncle.report = rep
    return out, U


PLICA_GAP = 0.15     # PROVISIONAL: the plica's least standoff over the globe, mm (the approved build's least was 0.03, its median 0.35)


def seat_caruncle(cT, ctT, rT, cW, V, F, L, VT=None):
    """the caruncle and plica refitted to our eyeball (John 2026-12-11, second correction). The approved piece lay on the
    creator's 28 mm ball with a measured standoff (median 0.35 mm); the head warp carried it over at that ball's scale, so it
    floated 3.7 mm (median) off our 24.2 mm ball. Each point keeps its direction from our ball's centre (where the warp put
    it, following the lids) and takes its own standoff over our ball (the approved build's rule, creator_caruncle_fit.py);
    any point left in front of the lid skin is tucked CAR_TUCK behind it. Returns the points and the tint U (0 caruncle,
    1 the plica's free edge), rebuilt from the piece's medial-to-lateral position because the creator's own U was lost
    in the 2026-12-11 cleanup (PROVISIONAL)"""
    _, ec = TS.eyeballs(L); out = cW.copy(); U = np.zeros(len(cW))
    for sx in (1, -1):
        side = cW[:, 0] * sx > 0; c = ec * [sx, 1, 1]; ct = ctT * [sx, 1, 1] if sx < 0 else ctT
        so = np.linalg.norm(cT[side] - ct, axis=1) - rT
        u = cW[side] - c; u /= np.linalg.norm(u, axis=1)[:, None]; P = c + u * (GLOBE_R + so)[:, None]
        # the caruncle's body keeps its place against the inner lid corner, not against the ball: our ball is smaller, so
        # its medial edge lies further out and the lacrimal lake is wider; seated on the ball alone the body left a 2 to 3 mm
        # hole at the corner (cut v26). Shift the medial part so its inner edge sits as far past the lids' inner corner as
        # in the approved build, fading out toward the plica's free edge (tint U 0 to 0.6)
        if VT is not None:
            Eb = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); ub, cb = np.unique(Eb, axis=0, return_counts=True); bv = np.unique(ub[cb == 1])
            def corner(VV): B = VV[bv]; B = B[B[:, 0] * sx > 5]; return B[np.argmin(B[:, 0] * sx)]
            body = cT[side] + (corner(V) - corner(VT))      # (the body moved with the lids' inner corner, its shape kept)
            xs0 = P[:, 0] * sx; Ut = np.clip((xs0 - xs0.min()) / max(np.ptp(xs0), 1e-6), 0, 1)
            k = np.clip((Ut - 0.3) / 0.35, 0, 1); wgt = 1 - k * k * (3 - 2 * k)      # (1 on the body, 0 on the plica past U 0.65)
            P = body * wgt[:, None] + P * (1 - wgt[:, None]); u = P - c; u /= np.linalg.norm(u, axis=1)[:, None]
        # the lid skin by direction from the ball's centre: the nearest skin radius in each direction cell
        near = (np.linalg.norm(V - c, axis=1) < GLOBE_R + 8) & (V[:, 2] > c[2]); S = V[near] - c; rs = np.linalg.norm(S, axis=1); us = S / rs[:, None]
        cell = 0.35 / GLOBE_R; key = lambda w: (np.floor(np.arctan2(w[:, 0], w[:, 2]) / cell).astype(np.int64) * 100003 + np.floor(np.arcsin(np.clip(w[:, 1], -1, 1)) / cell).astype(np.int64))
        ks = key(us); best = {}
        for k_, r_ in zip(ks, rs):
            if r_ < best.get(k_, 1e9): best[k_] = r_
        kp = key(u); rp = np.linalg.norm(P - c, axis=1); rskin = np.array([min(best.get(k_ + d1 * 100003 + d2, 1e9) for d1 in (-1, 0, 1) for d2 in (-1, 0, 1)) for k_ in kp])
        tuck = rp > rskin - CAR_TUCK; rp = np.where(tuck, rskin - CAR_TUCK, rp); P = c + u * rp[:, None]
        out[side] = P; xs = P[:, 0] * sx; U[side] = np.clip((xs - xs.min()) / max(np.ptp(xs), 1e-6), 0, 1)
        seat_caruncle.report = dict(standoff_median=round(float(np.median(np.linalg.norm(P - c, axis=1) - GLOBE_R)), 2), tucked_share=round(float(tuck.mean()), 2))
    return out, U


MAKEUP_FILL = 400    # passes of the harmonic fill that paints bare skin over the creator's lid paint, lash lines and blush


def strip_makeup(col, V, F, L, red):
    """no makeup (John 2026-12-11; the standing bare-face rule): the creator's paint carries lash lines along the lids, a
    pale lid and under-eye patch, and a blush on the cheeks. Those regions are repainted with the skin around them
    (a harmonic fill from the bare skin outside); the brows, the lips' red and the nostrils are kept"""
    col = np.asarray(col, float).copy(); E = edges(F); n = len(V); _, ec = TS.eyeballs(L)
    luma = col @ [0.2126, 0.7152, 0.0722]; ax = np.abs(V[:, 0]); front = V[:, 2] > 45
    eye = front & (np.linalg.norm(np.c_[ax, V[:, 1:]] - ec, axis=1) < 22)
    brow = front & (V[:, 1] > 24) & (V[:, 1] < 48) & (ax > 4) & (ax < 62) & (luma < 0.45) & ~(np.linalg.norm(np.c_[ax, V[:, 1:]] - ec, axis=1) < 13)
    face = front & (V[:, 1] > -60) & (V[:, 1] < 60) & (ax < 60)
    r = col[:, 0] - col[:, 1]; base_r = np.median(r[face & ~eye & (red < 0.1)])
    cheek = front & (V[:, 1] > -35) & (V[:, 1] < 20) & (ax > 18) & (ax < 60) & (r > base_r + 0.03)
    fill = (eye | cheek) & ~brow & (red < 0.1); out = col.copy(); cnt = np.zeros(n); np.add.at(cnt, E[:, 0], 1); np.add.at(cnt, E[:, 1], 1)
    out[fill] = np.median(col[face & ~eye & ~cheek & (red < 0.1)], axis=0)
    for _ in range(MAKEUP_FILL):
        acc = np.zeros_like(out); np.add.at(acc, E[:, 0], out[E[:, 1]]); np.add.at(acc, E[:, 1], out[E[:, 0]]); out[fill] = (acc / np.maximum(cnt, 1)[:, None])[fill]
    return out


def smooth_skin_paint(col, V, F, red):
    col = np.asarray(col, float); E = edges(F); n = len(V); luma = col @ [0.2126, 0.7152, 0.0722]
    brow = (V[:, 1] > 24) & (V[:, 1] < 48) & (np.abs(V[:, 0]) > 4) & (np.abs(V[:, 0]) < 62) & (V[:, 2] > 50) & (luma < 0.45)
    keep = brow | (red > 0.5); free = ~keep; out = col.copy(); cnt = np.zeros(n); np.add.at(cnt, E[:, 0], 1); np.add.at(cnt, E[:, 1], 1)
    for _ in range(SKIN_PASSES):
        acc = np.zeros_like(out); np.add.at(acc, E[:, 0], out[E[:, 1]]); np.add.at(acc, E[:, 1], out[E[:, 0]])
        out[free] = (0.5 * out + 0.5 * acc / np.maximum(cnt, 1)[:, None])[free]
    return out


def recolour_lips(col, V, F, red):
    """the creator's painted skin (sRGB per vertex), its lip red moved to our lips' outline: the creator's own lip colour
    inside the outline, the skin around the mouth outside it (the creator's red band was wider and even to the corners)"""
    col = np.asarray(col, float).copy()
    if red is None: return col
    r = col[:, 0] - col[:, 1]; box = (np.abs(V[:, 0]) < 36) & (V[:, 1] > -62) & (V[:, 1] < -28) & (V[:, 2] > 80)
    lo_, hi_ = np.percentile(r[box], 60), np.percentile(r[box], 90)
    lipc = np.median(col[box & (r > hi_)], axis=0); skinc = np.median(col[box & (r < np.percentile(r[box], 30))], axis=0)
    was = np.clip((r - lo_) / max(hi_ - lo_, 1e-6), 0, 1) * box      # (only the creator's lip band, not the skin around it)
    base = col * (1 - was[:, None]) + skinc[None] * was[:, None]      # (the old red band taken back to skin)
    return base * (1 - red[:, None]) + lipc[None] * red[:, None]


def laplacian(n, F):
    import scipy.sparse as sp
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; E = np.unique(np.sort(E, 1), axis=0)
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)); A = (A + A.T).tocsr(); A.data[:] = 1
    deg = np.asarray(A.sum(1)).ravel(); return sp.diags(deg) - A


def depth_targets(skull, cp):
    """the depth at each bone point (Gaussian blend of the pegs, TS.depth_field), the spheres' radii"""
    L, _ = SL.landmarks(); B = np.r_[skull['V'], skull['Vm']]; B = B[TS.subsample(B, 1.5)]
    A = [(q, mu) for q, (mu, sd) in zip(cp['pq'], cp['pegs'])]
    return B, TS.depth_field(B, A, np.array(L['cornea'], float))


def fit(w, t, skull, cp):
    """Gietzen 2018: pull the skin onto the sphere union (bone point, radius = depth) with a bending penalty"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    from scipy.spatial import cKDTree
    L, _ = SL.landmarks(); J = SS.mandible_landmarks(L)
    V = w['V'].copy(); F = t['F']; n = len(V); Bp, R = depth_targets(skull, cp); tree = cKDTree(Bp)
    # where the bone governs the skin: not the nose, the lips, the eyes' opening, the ears or the neck
    N_ = TM.nose_parts(L); M = TM.mouth_parts(L, J)
    def weight(V):
        w_ = np.ones(n)
        nose = (np.abs(V[:, 0]) < 20) & (V[:, 1] > N_['sn'][1] - 10) & (V[:, 1] < 25) & (V[:, 2] > 88)
        lips = (np.abs(V[:, 0]) < M['width'] / 2 + 6) & (np.abs(V[:, 1] - M['stomion'][1]) < 14) & (V[:, 2] > 70)
        eye = np.linalg.norm(np.c_[np.abs(V[:, 0]), V[:, 1:]] - L['cornea'], axis=1) < 18
        neck = V[:, 1] < J['me'][1] - 4
        w_[nose | lips | eye | neck] = 0.0
        return w_
    Lp = laplacian(n, F); Bend = (Lp.T @ Lp).tocsr(); hist = []
    for rnd in range(FIT_ROUNDS):
        dist, idx = tree.query(V, k=FIT_K); s = (dist - R[idx]).min(1)      # the sphere union's signed distance
        wt = weight(V) * (np.abs(s) < 15)      # (far misses are ears and the like, not depth)
        hist.append(dict(round=rnd, rms=round(float(np.sqrt((s[wt > 0] ** 2).mean())), 2), p95=round(float(np.percentile(np.abs(s[wt > 0]), 95)), 2)))
        Nv = tri_normals(V, F); A = sp.diags(wt) + FIT_BEND * Bend + 1e-6 * sp.eye(n)
        u = spsolve(A.tocsc(), -wt * s); V = V + Nv * u[:, None]
    dist, idx = tree.query(V, k=FIT_K); s = (dist - R[idx]).min(1); wt = weight(V) * (np.abs(s) < 15)
    hist.append(dict(round=FIT_ROUNDS, rms=round(float(np.sqrt((s[wt > 0] ** 2).mean())), 2), p95=round(float(np.percentile(np.abs(s[wt > 0]), 95)), 2)))
    return dict(V=V, hist=np.array(json.dumps(hist)))


def gauge(V, F, cp):
    rows = []
    for name, (mu, sd), q, nrm in zip(cp['pname'], cp['pegs'], cp['pq'], cp['pn']):
        th = first_hit(V, F, q, nrm)
        flag = 'NO HIT' if th is None else ('OK' if abs(th - mu) <= sd else ('TOO THIN' if th < mu else 'TOO THICK'))
        rows.append((str(name), float(mu), float(sd), None if th is None else round(th, 1), flag))
    return rows


def sections(V, F, skull, path, title):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    B = np.r_[skull['V'], skull['Vm'], skull['Vt']]
    fig, axs = plt.subplots(1, 4, figsize=(26, 7.5))
    for ax, (ax_i, val, ij, ttl) in zip(axs, ((0, 0, (2, 1), 'midline x 0'), (0, 30, (2, 1), 'x 30 (pupil)'), (1, 10, (0, 2), 'y 10 (cheekbones)'), (1, -30, (0, 2), 'y -30 (mouth)'))):
        for P, c in ((B, 'k'), (V, 'r')):
            m = np.abs(P[:, ax_i] - val) < 0.5; ax.plot(P[m, ij[0]], P[m, ij[1]], '.', ms=1.2, color=c)
        ax.set_title('%s: %s (bone black, skin red)' % (title, ttl)); ax.set_aspect('equal'); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=55); plt.close(fig)


def preview(V, F, path, title, quick):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    Q = np.c_[F, F[:, 2]]; views = (('front', 0, 0), ('profile', 90, 0), ('back', 180, 0)) if quick else (('front', 0, 0), ('three quarter', 35, 0), ('profile', 90, 0), ('back', 180, 0))
    fig, axs = plt.subplots(1, len(views), figsize=(6 * len(views), 6.6))
    for ax, (name, az, el) in zip(axs, views):
        ax.imshow(SS.clay([(V, Q, 0.85)], az, el, size=520, width=280, at=(0, 5, 0)), cmap='gray', vmin=0, vmax=1); ax.set_title('TEST (local preview): %s, %s' % (title, name)); ax.axis('off')
    fig.tight_layout(); fig.savefig(path, dpi=60); plt.close(fig)


def main(skull_dir, out, quick=False, cache=None, do_fit=False):
    os.makedirs(out, exist_ok=True); cache = cache or os.path.join(out, 'cache'); os.makedirs(cache, exist_ok=True); times = {}
    sk_path = os.path.join(skull_dir, 'skull_sdf.npz'); skull = dict(np.load(sk_path))
    k_t = _key(_file_key(TEMPLATE), T_SHIFT, _src_key(load_template))
    t = _cached(cache, 'template', k_t, load_template, times)
    k_c = _key(k_t, _file_key(sk_path), VAULT_DEPTH, INION_Y, VAULT_STEP, NECK_BAND, RHINION, _src_key(correspondences, template_landmarks, first_hit, ray_hits, TS.anchors, TS.locate, SL.landmarks))
    cp = _cached(cache, 'pairs', k_c, lambda: correspondences(t, skull), times)
    k_w = _key(k_c, CANTHI_FROM_CREATOR, sorted(CARVE.items()), CARVE_RES, CARVE_FLOOR, CARVE_BASIN, CARVE_RIM, CARVE_SINK, CARVE_DIVE, CARVE_PAST, CAR_TUCK, MOUTH_W, FAIR_PASSES, SKIN_PASSES, PLICA_GAP, MAKEUP_FILL, SCULPT_LIPS, sorted(LIPS.items()), LIP_FADE, LIP_RELAX, REG, EN_OFF, EX_OFF, GLOBE_R, MARGIN_GAP, LID_THICK, TM.ALAR, TM.INCISOR_SHOW, _src_key(warp, feature_pairs, tps_fit, tps_apply, seat_eyes, sculpt_lips, recolour_lips, smooth_skin_paint, strip_makeup, carve_caruncle, ride_caruncle, _gauss, _front_depth, _signed_dist, fair_sides, edges, TM.nose_parts, TM.mouth_parts))
    w = _cached(cache, 'warp', k_w, lambda: warp(t, cp), times)
    k_f = _key(k_w, FIT_BEND, FIT_ROUNDS, FIT_K, TS.SIGMA, TS.DEFAULT, TS.LID, _src_key(fit, depth_targets, laplacian, TS.depth_field))
    if do_fit: f = _cached(cache, 'fit', k_f, lambda: fit(w, t, skull, cp), times)
    else: f = dict(V=w['V'], hist=np.array('[]'))      # (the warp is the result: the fit made 8 pegs worse, see FIT notes)
    t0 = time.time()
    g_w = gauge(w['V'], t['F'], cp); g_f = gauge(f['V'], t['F'], cp)
    preview(t['V'], t['F'], os.path.join(out, 'template.png'), 'reference head as loaded', True)
    preview(w['V'], t['F'], os.path.join(out, 'warped.png'), 'warped (Kaehler)', quick)
    if do_fit: preview(f['V'], t['F'], os.path.join(out, 'fitted.png'), 'fitted (Gietzen)', quick)
    sections(f['V'], t['F'], skull, os.path.join(out, 'sections.png'), 'fitted' if do_fit else 'warped')
    times['gauge and pictures'] = round(time.time() - t0, 1)
    np.savez_compressed(os.path.join(out, 'skin.npz'), V=f['V'], F=t['F'], ballV=w['ballV'], ballF=t['ballF'], carV=w['carV'], carF=w['carF'])
    print('%-22s %5s %4s  %7s %-9s %7s %s' % ('peg', 'mean', 'sd', 'warped', '', 'fitted', ''))
    for a, b in zip(g_w, g_f): print('%-22s %5.1f %4.1f  %7s %-9s %7s %s' % (a[0], a[1], a[2], a[3], a[4], b[3], b[4]))
    within = lambda g: sum(r[4] == 'OK' for r in g)
    print('within one SD: warped %d of %d, fitted %d of %d' % (within(g_w), len(g_w), within(g_f), len(g_f)))
    print('eyes seated', str(w['seat'])); print('features', w['feats'].tolist()); print('fit rounds', str(f['hist'])); print('times', times)
    json.dump(dict(seat=json.loads(str(w['seat'])), warped=g_w, fitted=g_f, features=[[str(x) for x in r] for r in w['feats'].tolist()], fit=json.loads(str(f['hist'])), times=times, pairs=int(len(cp['S']))),
              open(os.path.join(out, 'tissue_report.json'), 'w'), indent=1)


if __name__ == '__main__':
    a = sys.argv; c = a[a.index('--cache') + 1] if '--cache' in a else None
    main(a[1], a[2], quick='--quick' in a, cache=c, do_fit='--fit' in a)
