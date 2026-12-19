"""Eyelashes grown on the solved eye's lid edges, and a clay render of them. EXPERIMENTAL.

    python3 tools/solvers/face/lashes.py GEO.json OUTDIR [key=value ...] [--full]

GEO is the face chain's last geo.json (nose_patch), with eye_region's lid tags. Writes OUTDIR/lashes.npz (each lash a
polyline in mm, page frame, with its lid, station and row), OUTDIR/lashes.json (the settings and their tags) and clay
renders: the front and the 3/4 by default, more views with --full. Gauge: tools/gauges/face/lash_gauge.py.

Stages, each cached on disk under OUTDIR/cache keyed on its own inputs (a hash of its inputs and this file):
  1. scene: the skin round the eye and the eyeball from GEO, in mm (read once per GEO);
  2. grow: the root field and the lashes (re-run when a lash setting changes);
  3. clay: one render per view (re-run when the lashes or the view change). A numpy z-buffer, orthographic, lambert
     under the page's key light; no materials (clay first, as the project's rule says).

The method is the hair foundations' (a root field on the scalp, rods grown from it), on the lid's margin:
  - roots: on the margin's front edge, between the lash row and the row behind it (the lashes stand in rows in the
    anterior lamella: upper 5 to 6 rows, lower 3 to 4, PMC6147748), spaced by a density along the lid that is zero on
    the lacrimal part (no lashes medial of the punctum: Wolff's division, the margin's medial sixth, eye_region
    LAC_LEN), rises over RAMP_IN mm past the punctum, and falls over the last RAMP_OUT mm to the outer corner;
  - counts: upper 140 (90 to 160), lower 78 (75 to 80), measured (PMC6147748; Wikipedia, Eyelash);
  - length: longest at the middle of the lid (Wikipedia, Eyelash), upper 8.0 mm (7 to 8 typical; a third of the eye's
    width, Amador et al. 2015, gives 25.6 / 3 = 8.5 for this eye), lower 5.5 (5 to 6), falling to END_SHARE at the ends;
  - shape: each lash leaves its root along the margin's own forward direction lifted by LIFT degrees away from the
    opening, then curls by CURL degrees along its length as a circular arc, and fans toward the temple by FAN degrees
    across the lid; per lash the length, lift, curl and fan vary (JITTER). Lift and curl are GUESSED: Na et al. 2006
    found both larger in Caucasian women than in Asian, but no value was found;
  - clearance: no lash point nearer the eyeball's surface (cornea included) than CLEAR mm; a lash that comes nearer is
    lifted in steps of 2 degrees until it clears;
  - thickness: 0.035 mm radius (61 um across, Caucasian, Wikipedia, Eyelash), tapering to a point.
"""
import hashlib
import inspect
import json
import os
import sys
import time

import numpy as np

KP = 219 / 8.6
P = dict(countUp=140, countLo=78, lenUp=8.0, lenLo=5.5, endShare=0.5, liftUp=20.0, liftLo=12.0, curlUp=45.0, curlLo=25.0, fanUp=22.0, fanLo=15.0,
         jitterLen=0.12, jitterAng=5.0, rampIn=3.0, rampOut=2.5, punctumUp=6.0, punctumLo=6.5, clear=0.3, radius=0.035, seed=7, side=-1, curled=0, tipAim=80.0, skinClear=0.5, rootZone=3.0)
TAGS = dict(countUp='measured (90 to 160)', countLo='measured (75 to 80)', lenUp='measured (7 to 8 mm; a third of the eye width gives 8.5)', lenLo='measured (5 to 6 mm)',
            endShare='guessed', liftUp='guessed', liftLo='guessed', curlUp='guessed', curlLo='guessed', fanUp='guessed', fanLo='guessed', jitterLen='guessed', jitterAng='guessed',
            rampIn='guessed', rampOut='guessed', punctumUp='measured (6 mm, eyeplastics.com)', punctumLo='measured (6.5 mm)', clear='guessed', radius='measured (61 um across)', curled='switch: 1 grows the curled lash set by eye_map()', tipAim='inferred (a straight lash curled through a C, 60 deg, from its natural lift of about 20)', skinClear='guessed', rootZone='guessed')
LIGHT = np.array([-9.8, 11.9, 18.4]); LIGHT = LIGHT / np.linalg.norm(LIGHT)      # (the page's key light)
VIEWS = dict(front=0.0, three=30.0)      # (degrees turned about the vertical: 30 shows the eye from the temple side)
FULL_VIEWS = dict(front=0.0, three=30.0, side=70.0, below=0.0)


def h(*xs):
    return hashlib.sha1(json.dumps([str(x) for x in xs]).encode()).hexdigest()[:16]


def cached(cache, name, key, fn):
    f = os.path.join(cache, '%s_%s.npz' % (name, key)); t0 = time.time()
    if os.path.exists(f): return dict(np.load(f, allow_pickle=True)), True, time.time() - t0
    d = fn(); os.makedirs(cache, exist_ok=True); np.savez_compressed(f, **d); return d, False, time.time() - t0


def find(o, k):
    if isinstance(o, dict):
        if k in o: return o[k]
        for v in o.values():
            r = find(v, k)
            if r is not None: return r
    if isinstance(o, list):
        for v in o:
            r = find(v, k)
            if r is not None: return r


def scene(geo, side):
    S = json.load(open(geo)); V = np.array(S['nt']['v'], float).reshape(-1, 3) * KP; F = np.array(S['nt']['f']).reshape(-1, 3)
    E = [(np.array(e['v'], float).reshape(-1, 3) * KP, np.array(e['f']).reshape(-1, 3)) for e in S['eyes']]; ev, ef = [e for e in E if np.sign(e[0][:, 0].mean()) == side][0]
    bk = ev[ev[:, 2] < np.median(ev[:, 2])]; x = np.linalg.lstsq(np.c_[2 * bk, np.ones(len(bk))], (bk ** 2).sum(1), rcond=None)[0]; c = x[:3]
    t = [t for t in find(S, 'lid_tag') if t['side'] == side][0]; n = t['nth']; rows = np.stack([V[t['i0'] + k * n:t['i0'] + (k + 1) * n] for k in range(t['lash'] + 4)])
    used = np.zeros(len(V), bool); used[F.ravel()] = True      # (the geo file also holds 5,821 points no face uses, a sheet of them 3 to 9 mm in front of the lash line: not skin. Counted as skin, they held 85 of 140 curled lashes to a J curl)
    near = (np.linalg.norm(V - c, axis=1) < 34) & used; keep = near[F].all(1); idx = np.flatnonzero(near); re = -np.ones(len(V), int); re[idx] = np.arange(len(idx))
    return dict(V=V[idx], F=re[F[keep]], ev=ev, ef=ef, c=c, rows=rows, tag=np.array([t['wet'], t['lash'], t['en'], t['ex'], n]), gi=idx, lid_tag=t)      # (gi: each kept point's index in the geo file; lid_tag: the eye build's tag, with the fold's pocket rows when it has one)


def eye_map(sc, p):
    """EXPERIMENTAL, curled=1: the lash artists' map as a function of this eye's own shape. Their rules (lashaffair.com
    and senselashes.com mapping guides; senselashes.com curl guide): the lid is read from landmarks, inner corner, inner
    iris edge, pupil, outer iris edge, outer corner; for an almond eye the lengths run inner 7-8, inner iris 10, centre
    11-14, outer iris 10-11, outer corner 9-10 mm, so the natural lashes are scaled to that profile (0.60, 0.80, 1, 0.84,
    0.76 of the peak); the longest lash sits at the centre of an almond eye, further out for a round eye ("slightly past
    centre"), a close-set eye ("build toward the outer") and a downturned one (at the droop, about two thirds across,
    then 1 to 2 mm shorter); curl is what lifts the tips: downward lashes need more, upward ones less, a deep-set or
    hooded eye less (the lashes must clear the lid), with the families J 15-30, B 45-55, C 60, D 65-80, L 90 degrees.
    Here each of those becomes a measure of the eye: roundness is the fissure's height over its width (almond about a
    third: Gao 11.6 / 29.7 = 0.39), set is the intercanthal distance over the fissure's width (about 1), tilt is the
    outer corner above the inner (degrees), and each lash's curl is solved: the turn that brings its tip to tipAim
    degrees above the eye's forward axis, clamped to the families' 15 to 90. Every lash, natural or curled, then takes the
    nearest pose (less curl, or its lift moved) that clears the eyeball by clear mm and the skin's real surface by
    skinClear mm: on this face the skin above a 3 mm crease runs forward to a brow 10 mm ahead, so it sets the ceiling. The peak's shift per unit of each measure is INFERRED from the guides' words, not
    measured."""
    rows = sc['rows']; wet, lash, en, ex, n = (int(x) for x in sc['tag']); c = sc['c']; W = rows[wet]
    A, E = W[en], W[ex]; width = float(np.linalg.norm(A - E)); height = float(W[:, 1].max() - W[:, 1].min()); rnd = height / width
    icd = 2 * abs(float(A[0])); setr = icd / width; tilt = float(np.degrees(np.arctan2(E[1] - A[1], abs(E[0] - A[0]))))
    shift = 0.6 * (rnd - 0.39) + 0.25 * (1 - setr) + 0.01 * max(-tilt, 0.0) * 3      # (INFERRED: rounder, closer set and downturned all move the peak outward)
    peak = float(np.clip(0.5 + shift, 0.45, 0.72)); iris = 5.85
    return dict(width=width, height=height, roundness=rnd, set=setr, tilt=tilt, peak=peak, A=A, E=E, iris_in=float(c[0] - np.sign(A[0] - c[0]) * -iris), iris_out=float(c[0] + np.sign(A[0] - c[0]) * -iris), pupil=float(c[0]))


def map_len(x, m, Lpeak):
    """the guides' length profile along the lid, landmarks at their x on this eye, the peak moved to m['peak']"""
    A, E = m['A'][0], m['E'][0]; u = (x - A) / (E - A)      # (0 at the inner corner, 1 at the outer)
    ui, uo = (m['iris_in'] - A) / (E - A), (m['iris_out'] - A) / (E - A); pk = m['peak']
    knots = np.array([0.0, min(ui, pk - 0.05), pk, max(uo, pk + 0.05), 1.0]); vals = np.array([0.60, 0.80, 1.0, 0.84, 0.76])
    if m['tilt'] < -2: vals[-1] -= 0.12      # (downturned: drop 1 to 2 mm past the droop)
    return Lpeak * np.interp(u, knots, vals)


def grow(sc, p):
    rng = np.random.default_rng(int(p['seed'])); rows = sc['rows']; wet, lash, en, ex, n = (int(x) for x in sc['tag']); c = sc['c']; ev = sc['ev']
    from scipy.spatial import cKDTree
    import trimesh
    eball = cKDTree(ev); L_all, meta = [], []
    skin = trimesh.Trimesh(sc['V'], sc['F'], process=False); sq = trimesh.proximity.ProximityQuery(skin)

    def skin_gap(q, r0):      # (signed distance of the lash past rootZone from the skin's real surface, its triangles, not its vertices: the lid above the crease has triangles 5 mm across. Negative is through the skin)
        far = np.linalg.norm(q - r0, axis=1) > p['rootZone']
        if not far.any(): return 9.0
        cp, dist, tid = sq.on_surface(q[far]); sgn = np.sign(((q[far] - cp) * skin.face_normals[tid]).sum(1) * orient)
        return float((dist * np.where(sgn == 0, 1, sgn)).min())
    r_ = rows[lash, int(np.argmax(rows[wet][:, 1]))]; probe = r_ + 2.0 * np.array([0, 0, 1.0]); cp_, _, t_ = sq.on_surface(probe[None]); orient = np.sign(((probe - cp_[0]) * skin.face_normals[t_[0]]).sum())      # (outside is in front of the lash line)
    em = eye_map(sc, p) if p['curled'] else None
    axis = np.array([0, 0, 1.0])      # (the eye's forward axis: the head's, the painted gaze aside)
    for lid, cols in (('upper', [(en - k) % n for k in range((en - ex) % n + 1)]), ('lower', [(en + k) % n for k in range((ex - en) % n + 1)])):
        up = lid == 'upper'; W = rows[wet, cols]
        if (W[len(W) // 2, 1] > W[0, 1]) != up: cols = cols[::-1] if False else [(en + (k if up else -k)) % n for k in range(len(cols))]; W = rows[wet, cols]      # (the columns run over the top from the outer corner; flip if this lid is the other one)
        s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(W, axis=0), axis=1))]; tot = s_[-1]; pu = p['punctumUp' if up else 'punctumLo']
        dens = np.clip((s_ - pu) / p['rampIn'], 0, 1) * np.clip((tot - s_) / p['rampOut'], 0, 1); cdf = np.r_[0, np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(s_))]; cdf /= cdf[-1]
        N = int(p['countUp' if up else 'countLo']); q = (np.arange(N) + rng.uniform(0.15, 0.85, N)) / N; su = np.interp(q, cdf, s_)      # (stratified: one lash per equal share of the density, placed at random within it)
        a0, a1 = np.interp(su, s_, np.arange(len(cols))), None
        lo = np.floor(a0).astype(int); fr = a0 - lo; hi = np.minimum(lo + 1, len(cols) - 1); col = lambda R: R[cols][lo] * (1 - fr)[:, None] + R[cols][hi] * fr[:, None]
        dep = rng.uniform(0, 1, N); root = col(rows[lash]) * (1 - dep)[:, None] + col(rows[lash - 1]) * dep[:, None]
        fwd = col(rows[wet + 2]) - col(rows[wet]); fwd /= np.linalg.norm(fwd, axis=1)[:, None]      # (out of the eye: the margin's rows stand straight off the ball from the wet row, the margin's own thickness. Taken across the margin's rounded front instead, it pointed up the lid and back, and every lash lay on the lid's skin)
        fwd *= np.sign(((root - c) * fwd).sum(1))[:, None]
        upd = col(rows[lash + 2]) - col(rows[lash]); upd -= (upd * fwd).sum(1)[:, None] * fwd; upd /= np.linalg.norm(upd, axis=1)[:, None]      # (away from the opening, square to it)
        tng = np.cross(fwd, upd); tng /= np.linalg.norm(tng, axis=1)[:, None]; tow = np.sign(((col(rows[wet]) - rows[wet, cols[-1]]) * -tng).sum(1) + 1e-9)      # (tng signed to point toward the outer corner)
        tng = tng * -tow[:, None]; u = (su - pu) / max(tot - pu, 1e-6); sh = np.clip(np.sin(np.pi * np.clip(u, 0, 1)), 0, 1)
        Lm = p['lenUp' if up else 'lenLo'] * (p['endShare'] + (1 - p['endShare']) * sh) * (1 + p['jitterLen'] * rng.standard_normal(N))
        if p['curled'] and up: Lm = map_len(root[:, 0], em, p['lenUp']) * (1 + 0.5 * p['jitterLen'] * rng.standard_normal(N))      # (an artist's map is even: half the natural scatter)
        lift = p['liftUp' if up else 'liftLo'] + p['jitterAng'] * rng.standard_normal(N); curl = p['curlUp' if up else 'curlLo'] + p['jitterAng'] * rng.standard_normal(N)
        fan = p['fanUp' if up else 'fanLo'] * (u - 0.35) + p['jitterAng'] * rng.standard_normal(N)
        def arc(i, la_, cu_):
            fa = np.radians(fan[i]); la_ = np.radians(la_); d0 = np.cos(la_) * fwd[i] + np.sin(la_) * upd[i]; d0 = np.cos(fa) * d0 + np.sin(fa) * tng[i]; d0 /= np.linalg.norm(d0)
            b = upd[i] - (upd[i] @ d0) * d0; b /= np.linalg.norm(b); k = np.radians(max(cu_, 0.5)) / Lm[i]; ss = np.linspace(0, Lm[i], 12)
            return root[i] + (np.sin(k * ss) / k)[:, None] * d0 + ((1 - np.cos(k * ss)) / k)[:, None] * b
        tipel = lambda q_: np.degrees(np.arctan2(q_[-1, 1] - q_[-2, 1], (q_[-1] - q_[-2]) @ axis))      # (the tip's elevation above the forward axis, in profile)
        for i in range(N):
            cu0 = curl[i]
            if p['curled'] and up:      # (the curl each lash needs: from its own elevation above the forward axis to tipAim, in the J to L range)
                cands = np.arange(15.0, 90.5, 1.0); cu0 = float(cands[int(np.argmin([abs(tipel(arc(i, lift[i], x_)) - p['tipAim']) for x_ in cands]))]) + 0.5 * p['jitterAng'] * rng.standard_normal()
            # (then the nearest pose that clears both the eyeball and the skin: less curl, or the lift moved, each degree of lift costing twice a degree of curl. A lash that meets the brow's skin is pushed down by it, not through it)
            best, tried = None, sorted(((abs(dl) + 0.5 * dc, dl, dc) for dl in range(-30, 61, 2) for dc in range(0, int(max(cu0 - 15.0, 0)) + 1, 3)))
            for cost, dl, dc in tried:
                q = arc(i, lift[i] + dl, cu0 - dc); dd, j_ = eball.query(q[1:]); inside = np.linalg.norm(q[1:] - c, axis=1) < np.linalg.norm(ev[j_] - c, axis=1)
                sk = skin_gap(q, root[i])
                score = min(dd.min() - p['clear'], sk - p['skinClear']) if not inside.any() else -9.0
                if best is None or score > best[0]: best = (score, dl, dc, q, dd.min(), sk)
                if score >= 0: break
            score, dl, dc, pts, ddm, sk = best if score < 0 else (score, dl, dc, q, dd.min(), sk)
            curl[i] = cu0 - dc
            L_all.append(pts); meta.append([0 if up else 1, su[i], dep[i], Lm[i], lift[i] + dl, curl[i], fan[i], dl, float(ddm), float(dc > 0 or dl < 0), float(sk)])
    out = dict(lashes=np.array(L_all), meta=np.array(meta))
    if em: out['eye_map'] = np.array(json.dumps({k_: (v.tolist() if isinstance(v, np.ndarray) else v) for k_, v in em.items()}))
    return out


def tubes(L, radius, sides=6):
    V, F = [], []; ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    for pts in L:
        t = np.gradient(pts, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; a = np.cross(t[0], [0.3, 0.9, 0.1]); a /= np.linalg.norm(a); b0 = len(V) * 0
        rr = radius * np.linspace(1, 0.15, len(pts)); base = sum(len(v) for v in V)
        ring = []
        for j, q in enumerate(pts):
            u = a - (a @ t[j]) * t[j]; u /= np.linalg.norm(u); w = np.cross(t[j], u); ring.append(q + rr[j] * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w))
        ring = np.concatenate(ring); V.append(ring)
        for j in range(len(pts) - 1):
            for s in range(sides):
                a0, a1, b_, b1 = base + j * sides + s, base + j * sides + (s + 1) % sides, base + (j + 1) * sides + s, base + (j + 1) * sides + (s + 1) % sides; F += [[a0, a1, b1], [a0, b1, b_]]
    return np.concatenate(V), np.array(F)


def raster(V, F, Nv, col, W, H, scale, cx, cy):
    """orthographic z-buffer: x right, y up, z toward the viewer; smooth normals, lambert under the key light"""
    img = np.full((H, W, 3), 0.56); zb = np.full((H, W), -1e9); X = (V[:, 0] - cx) * scale + W / 2; Y = H / 2 - (V[:, 1] - cy) * scale
    for k, (i, j, l) in enumerate(F):
        x0, x1, x2, y0, y1, y2 = X[i], X[j], X[l], Y[i], Y[j], Y[l]; xa, xb = int(max(np.floor(min(x0, x1, x2)), 0)), int(min(np.ceil(max(x0, x1, x2)), W - 1)); ya, yb = int(max(np.floor(min(y0, y1, y2)), 0)), int(min(np.ceil(max(y0, y1, y2)), H - 1))
        if xa > xb or ya > yb: continue
        d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(d) < 1e-12: continue
        gx, gy = np.meshgrid(np.arange(xa, xb + 1) + 0.5, np.arange(ya, yb + 1) + 0.5); w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / d; w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / d; w2 = 1 - w0 - w1
        m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not m.any(): continue
        z = w0 * V[i, 2] + w1 * V[j, 2] + w2 * V[l, 2]; sub = zb[ya:yb + 1, xa:xb + 1]; m &= z > sub
        if not m.any(): continue
        nrm = w0[..., None] * Nv[i] + w1[..., None] * Nv[j] + w2[..., None] * Nv[l]; nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        sh = (0.32 + 0.68 * np.clip(nrm @ LIGHT, 0, 1))[..., None] * col[k]; sub[m] = z[m]; img[ya:yb + 1, xa:xb + 1][m] = sh[m]
    return (np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)


def clay(sc, L, radius, view, deg):
    import trimesh
    c = sc['c']; parts = [(sc['V'], sc['F'], (0.80, 0.76, 0.72)), (sc['ev'], sc['ef'], (0.86, 0.86, 0.86))]; tv, tf = tubes(L, radius); parts.append((tv, tf, (0.16, 0.14, 0.13)))
    Vs, Fs, Cs, Ns, o = [], [], [], [], 0
    th = np.radians(deg); R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    if view == 'below': R = np.array([[1, 0, 0], [0, np.cos(0.5), -np.sin(0.5)], [0, np.sin(0.5), np.cos(0.5)]])
    for V, F, col in parts:
        Vr = (V - c) @ R.T; m = trimesh.Trimesh(Vr, F, process=False); Vs.append(Vr); Fs.append(F + o); Ns.append(m.vertex_normals); Cs.append(np.tile(col, (len(F), 1))); o += len(V)
    V, F, Nv, col = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Ns), np.concatenate(Cs)
    return raster(V, F, Nv, col, 1600, 1000, 1600 / 40.0, -1.5 if deg == 0 else 0.0, 0.5)


def main(a):
    full = '--full' in a; a = [x for x in a if x != '--full']; geo, out = a[0], a[1]; p = dict(P); os.makedirs(out, exist_ok=True); cache = os.path.join(out, 'cache'); T = {}
    for kv in a[2:]: k, v = kv.split('='); p[k] = type(P[k])(float(v)) if isinstance(P[k], (int, float)) else v
    code = hashlib.sha1(open(__file__, 'rb').read()).hexdigest()[:8]; k1 = h(os.path.getmtime(geo), os.path.getsize(geo), geo, p['side'], inspect.getsource(scene))      # (the scene's own code in its key: an edit to scene() reruns it, an edit elsewhere does not)
    sc, hit, T['scene'] = cached(cache, 'scene', k1, lambda: scene(geo, int(p['side']))); k2 = h(k1, sorted(p.items()), code)
    g, hit2, T['grow'] = cached(cache, 'grow', k2, lambda: grow(sc, p)); L = g['lashes']
    np.savez_compressed(os.path.join(out, 'lashes.npz'), lashes=L, meta=g['meta'], c=sc['c'], ev=sc['ev'])
    if 'eye_map' in g: print('eye map:', str(g['eye_map']))
    json.dump(dict(params=p, tags=TAGS, meta_columns=['lid (0 upper)', 'mm from the inner corner', 'row depth 0 to 1', 'length', 'lift deg', 'curl deg', 'fan deg', 'clearance lifts', 'clearance mm']), open(os.path.join(out, 'lashes.json'), 'w'), indent=1)
    from PIL import Image
    for v, deg in (FULL_VIEWS if full else VIEWS).items():
        im, hit3, T['clay ' + v] = cached(cache, 'clay_' + v, h(k2, v, deg, code), lambda: dict(img=clay(sc, L, p['radius'], v, deg))); Image.fromarray(im['img']).save(os.path.join(out, 'clay-%s.png' % v))
    print('lashes: %d upper, %d lower; stages (seconds, cached or run):' % ((g['meta'][:, 0] == 0).sum(), (g['meta'][:, 0] == 1).sum()), {k: round(v, 2) for k, v in T.items()}, 'scene cached' if hit else 'scene run', 'grow cached' if hit2 else 'grow run')


if __name__ == '__main__':
    main(sys.argv[1:])
