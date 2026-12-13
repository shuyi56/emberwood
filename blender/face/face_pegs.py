"""The tissue-depth pegs on the skull, and the gauge that reads them (the part of the old tissue_warp.py that the face
build still uses; John 2026-12-11, "delete everything old so you dont get tripped up": the reference head, its feature
rules, lid stretch, eye seating, lip sculpt and fairing are gone).

A peg is a point on the skull with its mean soft-tissue depth and SD along the bone's normal (De Greef et al. 2006,
tissue_sdf.py), plus the scalp pairs over the vault and the neck's base. guide_face.py warps the head through them and
gauges the result with gauge(). Stage caching helpers (_cached, _key) are here too.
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

T_SHIFT = (29.7, 22.4, 80.2)   # the template's +x corneal apex onto the landmark frame's (30.55, 22.35, 80.23); the warp's affine part does the rest

VAULT_DEPTH = 5.5    # PROVISIONAL: scalp over the vault, mm (De Greef 2006 supraglabella 4.1, frontal eminence 3.9; scalp 5 to 7 mm)

INION_Y = 5.0        # PROVISIONAL: the scalp pairs at the back stop here (mm above the Frankfurt plane), about the inion's height. Below
                     # the inion the bone turns in under the nuchal muscles (20 to 40 mm thick), so the scalp's 5.5 mm does not
                     # hold: pairs down to y -15 pulled the nape 16 mm in and folded the skin behind the ear (John 2026-12-11)

VAULT_STEP = 14.0    # spacing of the extra vault pairs, mm (Kaehler: extra pairs only where the depth is near constant)

GLOBE_R = 12.1       # the eyeball's radius: Bekerman, Gottlieb and Vaiman 2014, transverse diameter 24.2 mm (as skull_build SPEC)

RHINION = (2.5, 0.8)   # PROVISIONAL: skin over the nasal bones' tip, mean and SD, mm (published tables give 2 to 3 mm; a female
                       # table still to find). Added 2026-12-11: without it the template's thin dorsum let the bone's square
                       # front at rhinion show through the skin in render #452

NECK_BAND = 12.0     # PROVISIONAL: how much of the creator's neck, from its cut edge up, is held, mm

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

def gauge(V, F, cp):
    rows = []
    for name, (mu, sd), q, nrm in zip(cp['pname'], cp['pegs'], cp['pq'], cp['pn']):
        th = first_hit(V, F, q, nrm)
        flag = 'NO HIT' if th is None else ('OK' if abs(th - mu) <= sd else ('TOO THIN' if th < mu else 'TOO THICK'))
        rows.append((str(name), float(mu), float(sd), None if th is None else round(th, 1), flag))
    return rows
