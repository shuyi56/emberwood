#!/usr/bin/env python3
"""Face flows: the lines a sculptor, a modeller and a facial surgeon read on a head, each measured on the mesh.

    python3 tools/gauges/face/face_flows.py OUT.png GEO.json [GEO2.json ...]      (eye_mould's geo.json: head in page units, eyes)

John 2026-12-14: "read all the flows that a sculptor or modeler is looking for in the face and build the proper gauges".
Six flows, each a curve cut from the mesh, with its numbers and a pass or fail (OUT.json):

1. OUTLINE (front): the half width by height from the chin to the widest point. Ideal: an egg, "a smooth ogee curve and
   egg-shaped outline", "a lateral curve with a sufficiently wide zygomatic arch and no subzygomatic depression", "the
   mandible chin line smooth and continuous"; a V lower face is "almost straight lines from the zygoma arch down to a
   narrow chin" (expert consensus on face shape, PMC7605391). Measured: the outline against the ellipse through its
   widest point and chin (mm, worst and mean), the longest straight run (mm over which the slope changes by less than
   STRAIGHT), inflections (a concavity under the cheekbone), and the class: egg, tapered, V, or dented.
2. OGEE (three-quarter view, 45 degrees): the far cheek's outline from the brow's tail to the jaw, "the double soft S":
   "convex fullness in the lateral brow, curves in at the lateral canthus, out on the upper cheek, and inward toward
   the mouth" (Eppley, Explore Plastic Surgery, after Little 2000). Measured: the order of convex and concave arcs
   (wanted: out, in, out, in), each arc's depth (mm from its chord), the cheek apex's height between the outer eye
   corner and the mouth corner (0 at the eye, 1 at the mouth), and the tightest bend (mm radius; a kink is a break).
3. BROW-TO-TIP LINES (front): where the nose's front plane turns into its side walls (the surface normal 30 degrees
   off the front), from the brow's head down the bridge to the tip: the paired dorsal aesthetic lines. Measured:
   their width apart at the root, mid-bridge and tip (mm and over the eye's inner-corner distance), the left-right
   mismatch, kinks (turns over KINK degrees between 2 mm steps), and the gap where the brow's line and the nose's meet.
4. PROFILE (side): the midline from the forehead to the chin: one S after another. Angles: nasofrontal (115 to 135),
   nasolabial (women 95 to 115), mentolabial (110 to 140) (Powell and Humphreys 1984, as quoted in the facial analysis
   literature; not re-read here: check before relying on a limit), and the lips against Ricketts' E line from the
   tip to the chin (lower lip about 2 mm behind: PMC6562227).
5. SURFACE (front): reflection lines and plane breaks over the whole face (line_flow_gauge.py's measure): a break
   outside the lids, nostrils and lips is a line the light will pick up that a real face does not have.
6. FRONT-TO-SIDE EDGE (front): where the front of the face turns into its side, from under the eye to the chin. It
   leaves the brow's tail where the brow "turns the corner to the side of the skull", comes down the cheekbone, and
   the cheek is "a long c-curve that ends at the front end of the mandible" (Proko, Planes and Forms of the Head).
   Measured on the front depth map: per height, the outermost place where the skin has turned 45 (and 60) degrees
   from the front and stays turned to the outline; then the biggest step over 3 mm of height (under BREAK_STEP), any
   second bend (a stretch where the line bows inward: a C has none), and the most it leaves one arc (a parabola
   fitted through it). Below where a line runs into the jaw's own edge it is the outline, which flow 1 reads.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plane_breaks as PB
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'solvers', 'face'))
import fast as _fast  # noqa: E402      (rays in Rust when face_rs is installed: face_rs/README.md)

K = 219 / 8.6; STRAIGHT = 0.08; KINK = 25.0
BREAK_DEGS = (45, 60); BREAK_STEP = 2.0; BEND_DEPTH = 0.5      # (the front-to-side edge: read at these turns; a step over 3 mm of height; a second bend's depth, mm)


def load(p):
    d = json.load(open(p)); V = np.array(d['nt']['v'], float).reshape(-1, 3) * K; F = np.array(d['nt']['f']).reshape(-1, 3)
    used = np.zeros(len(V), bool); used[F.ravel()] = True
    cs = np.array([(lambda E: (E.min(0) + E.max(0)) / 2)(np.array(e['v'], float).reshape(-1, 3) * K) for e in d['eyes']])
    return V, F, used, cs


def smooth(a, n):
    k = np.ones(n) / n; return np.convolve(np.pad(a, n // 2, mode='edge'), k, 'valid')[:len(a)]


def midline(V, F, ys):
    import trimesh
    m = trimesh.Trimesh(V, F, process=False); o = np.c_[np.zeros(len(ys)), ys, np.full(len(ys), 400.0)]
    loc, ri, _ = _fast.rays(m.vertices, m.faces, o, np.repeat([[0, 0, -1.0]], len(o), 0), multiple_hits=True, mesh=m); z = np.full(len(ys), np.nan)
    for l, i in zip(loc, ri): z[i] = l[2] if np.isnan(z[i]) else max(z[i], l[2])
    return z


def landmarks(V, F, cs):
    """the midline's landmarks by height (y, z): chin's underside, chin point, lip fold, lips, nose base, tip, root, glabella"""
    from scipy.signal import find_peaks
    ey = cs[:, 1].mean(); ys = np.arange(ey - 135.0, ey + 60.0, 0.5); z = midline(V, F, ys); zs = smooth(np.nan_to_num(z, nan=np.nanmin(z)), 5)
    it = int(np.nanargmax(np.where((ys > ey - 55) & (ys < ey - 10), zs, -1e9)))      # tip
    ir = it + int(np.argmin(zs[it:it + int(60 / 0.5)]))      # root (nasion): the deepest point above the tip
    ig = ir + int(np.argmax(zs[ir:ir + int(30 / 0.5)]))      # glabella: the most forward point in the 30 mm above the root
    L = dict(tip=it, root=ir, glabella=ig); pk, _ = find_peaks(zs[:it], prominence=0.4); pk = [int(i) for i in pk if ys[i] > ey - 125][::-1]      # (walking down from the tip)
    if len(pk) >= 3:
        ul, ll, ch = pk[0], pk[1], pk[2]; L.update(ulip=ul, llip=ll, chin=ch, base=int(min(i for i in range(ul, it) if (zs[i + 2] - zs[i]) / 1.0 > 1.0)), stom=ll + int(np.argmin(zs[ll:ul])), fold=ch + int(np.argmin(zs[ch:ll])))
        lo = zs[:ch]; yb = ys[:ch]; d = np.gradient(lo, yb); under = np.nonzero(d > 1.0)[0]; L['menton'] = int(under[-1]) if len(under) else 0      # (where the chin's front turns under: slope past 45 degrees)
    return ys, zs, {k: (float(ys[i]), float(zs[i])) for k, i in L.items()}


def ang(a, b, c):
    u, v = np.subtract(a, b), np.subtract(c, b); return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))))


def profile(ys, zs, L):
    r = {}; P = lambda k: (L[k][1], L[k][0])      # (z forward, y up)
    if 'chin' not in L: return dict(found=False)
    up = P('glabella'); col = (zs[np.searchsorted(ys, L['base'][0] + 4.0)], L['base'][0] + 4.0)      # (the columella: 4 mm up the tip's underside from the nose base)
    r['nasofrontal'] = round(ang(up, P('root'), P('tip')), 1); r['nasolabial'] = round(ang(col, P('base'), P('ulip')), 1); r['mentolabial'] = round(ang(P('llip'), P('fold'), P('chin')), 1)
    t, c = np.array(P('tip')), np.array(P('chin')); n = np.array([(c - t)[1], -(c - t)[0]]); n /= np.linalg.norm(n); n = n if n[0] > 0 else -n
    r['upper_lip_to_E'] = round(float((np.array(P('ulip')) - t) @ n), 1); r['lower_lip_to_E'] = round(float((np.array(P('llip')) - t) @ n), 1)
    r['glabella_ahead_of_root'] = round(L['glabella'][1] - L['root'][1], 1)
    r['pass'] = bool(115 <= r['nasofrontal'] <= 135 and 95 <= r['nasolabial'] <= 115 and 110 <= r['mentolabial'] <= 140 and -6 <= r['lower_lip_to_E'] <= 0)
    return r


def outline(V, used, L, cs):
    """front half width by height, both sides averaged, chin point to the widest level"""
    ym = L['menton'][0]; ey = cs[:, 1].mean(); ys = np.arange(ym + 2.0, ey + 45.0, 1.0); P = V[used & (V[:, 2] > V[:, 2].max() - 125.0)]; P = P[(P[:, 1] > L['chin'][0] + 6.0) | (P[:, 2] > L['chin'][1] - 40.0)]      # (below the chin point only the jaw's own front, not the neck); P = P[(P[:, 1] > L['chin'][0] + 4.0) | (P[:, 2] > L['chin'][1] - 45.0)]      # (below the chin point only the jaw's own front, not the neck)
    w = np.array([np.abs(P[np.abs(P[:, 1] - y) < 1.0, 0]).max() for y in ys]); w = smooth(w, 5)
    iw = int(np.argmax(w)); ys, w = ys[:iw + 1], w[:iw + 1]; a, y0 = w[-1], ys[-1]; b = y0 - ym
    ell = a * np.sqrt(np.clip(1 - ((y0 - ys) / b) ** 2, 0, 1)); dev = w - ell; body = (ys > ym + 0.15 * b) & (ys < y0 - 0.1 * b)
    sl = np.gradient(smooth(w, 9), ys); best = 0.0
    for i in np.nonzero(body)[0]:
        j = i
        while j + 1 < len(ys) and body[j + 1] and abs(sl[j + 1] - sl[i]) < STRAIGHT: j += 1
        best = max(best, float(np.hypot(ys[j] - ys[i], w[j] - w[i])))
    curv = np.gradient(smooth(sl, 7), ys); cc = body & (curv > 0.002); dent = 0.0; i = 0      # (convex outline: the slope falls as y rises; a rising slope is a concavity)
    while i < len(ys):
        j = i
        while cc[i] and j + 1 < len(ys) and cc[j + 1]: j += 1
        if cc[i] and ys[j] - ys[i] >= 8.0:
            ch = w[i] + (w[j] - w[i]) * (ys[i:j + 1] - ys[i]) / (ys[j] - ys[i]); dent = max(dent, float((ch - w[i:j + 1]).max()))
        i = j + 1
    r = dict(widest_half=round(float(a), 1), widest_above_chin=round(float(b), 1), dev_min=round(float(dev[body].min()), 1), dev_mean=round(float(dev[body].mean()), 1), straight_run=round(best, 1), dent_depth=round(dent, 2), concave=bool(dent > 0.4))
    r['half_at_mouth'] = round(float(np.interp(L.get('stom', (ym + 0.4 * b, 0))[0], ys, w)), 1); r['mouth_over_widest'] = round(r['half_at_mouth'] / a, 3)
    r['class'] = 'dented' if r['concave'] else ('egg' if r['dev_min'] > -2.5 and best < 30 else ('tapered' if r['dev_min'] > -5.0 else 'V'))
    r['pass'] = r['class'] == 'egg'
    return r, (ys, w, ell)


def ogee(V, used, L, cs, deg=45.0):
    """the far cheek's outline in the three-quarter view: turned deg about the upright, the silhouette on the side turned away"""
    t = np.radians(deg); P = V[used & (V[:, 2] > V[:, 2].max() - 120.0)]; u = P[:, 0] * np.cos(t) - P[:, 2] * np.sin(t)      # (screen x; the far side is the smaller)
    ey = cs[:, 1].mean(); ys = np.arange(L['fold'][0] if 'fold' in L else ey - 80, ey + 28.0, 1.0)
    s = np.array([-(u[np.abs(P[:, 1] - y) < 1.0]).min() for y in ys]); s = smooth(s, 7)      # (outward +)
    d1 = np.gradient(s, ys); d2 = np.gradient(smooth(d1, 7), ys); k = -d2 / (1 + d1 ** 2) ** 1.5      # (+ convex outward)
    sg = np.sign(np.where(np.abs(k) < 0.0015, 0, k)); arcs = []; i = 0
    while i < len(sg):
        j = i
        while j + 1 < len(sg) and sg[j + 1] == sg[i]: j += 1
        if sg[i] != 0 and ys[j] - ys[i] >= 5.0:
            ch = s[i] + (s[j] - s[i]) * (ys[i:j + 1] - ys[i]) / max(ys[j] - ys[i], 1e-9); dep = float(np.abs(s[i:j + 1] - ch).max())
            if dep > 0.3: arcs.append(dict(kind='out' if sg[i] > 0 else 'in', y0=float(ys[i]), y1=float(ys[j]), depth=round(dep, 1)))
        i = j + 1
    arcs = arcs[::-1]; order = [a_['kind'] for a_ in arcs]      # (from the brow down)
    outs = [a_ for a_ in arcs if a_['kind'] == 'out' and a_['y1'] < ey - 4]; ya = 0.5 * (outs[0]['y0'] + outs[0]['y1']) if outs else ey; ia = int(np.argmin(np.abs(ys - ya)));      # (the cheek's arc: the first outward arc below the eye)
    my = L['stom'][0] if 'stom' in L else ey - 68
    r = dict(order=order, arcs=arcs, apex_height=round(float((ey - ys[ia]) / (ey - my)), 2), tightest_radius=round(float(1 / np.abs(k).max()), 1))
    def has(seq, pat):
        it = iter(seq); return all(p in it for p in pat)
    r['pass'] = bool(has(order, ['out', 'in', 'out', 'in']) and len(order) <= 5 and r['tightest_radius'] > 4.0 and 0.25 <= r['apex_height'] <= 0.6)
    return r, (ys, s)


def brow_tip(V, F, L, cs):
    """the nose's front plane edge each side (the normal 30 degrees off the front), root to tip"""
    ey = cs[:, 1].mean(); box = (-30.0, 30.0, L['tip'][0] - 4.0, L['root'][0] + 16.0); s = 6; im = PB.raster(V, F, PB.vnormals(V, F), box=box, s=s); a = np.nan_to_num(im)
    H, W = a.shape[:2]; X = box[0] + (np.arange(W) + 0.5) / s; Y = box[3] - (np.arange(H) + 0.5) / s; lines = {}
    for side in (-1, 1):
        xs = []
        for r_ in range(H):
            nx = a[r_, :, 0] * side; cols = np.nonzero((X * side > 0.5) & (X * side < 26))[0]; cols = cols if side > 0 else cols[::-1]
            hit = [c_ for c_ in cols if nx[c_] > 0.5]; xs.append(abs(X[hit[0]]) if hit else np.nan)
        lines[side] = smooth(np.nan_to_num(np.array(xs), nan=np.nanmedian(xs)), 9)
    wd = lines[-1] + lines[1]; at = lambda y: float(np.interp(y, Y[::-1], wd[::-1])); en = float(np.abs(cs[:, 0]).mean() * 2 - 2 * 15.2)
    kinks = 0
    for side in (-1, 1):
        x = lines[side][::int(2 * s)]; y = Y[::int(2 * s)]; d = np.degrees(np.arctan2(np.diff(x), -np.diff(y))); kinks += int((np.abs(np.diff(d)) > KINK).sum())
    yr, yt = L['root'][0], L['tip'][0]
    r = dict(width_root=round(at(yr), 1), width_mid=round(at(0.5 * (yr + yt)), 1), width_tip=round(at(yt + 3), 1), width_brow=round(at(yr + 12), 1), mismatch=round(float(np.abs(lines[-1] - lines[1]).max()), 1), kinks=kinks, inner_corner_distance=round(en, 1))
    r['waist_over_tip'] = round(r['width_mid'] / max(r['width_tip'], 1e-6), 2); r['brow_join_step'] = round(float(np.abs(np.diff(wd[(Y > yr + 2) & (Y < yr + 14)])).max() * s), 2)      # (mm of width per mm of height where the brow's line runs into the nose's)
    r['pass'] = bool(kinks == 0 and r['mismatch'] < 1.0 and 0.6 <= r['waist_over_tip'] <= 1.1 and r['brow_join_step'] < 1.5)
    return r, (Y, lines)


def surface(V, F, cs):
    from scipy.ndimage import gaussian_filter, binary_erosion
    ey = cs[:, 1].mean(); box = (-78.0, 78.0, ey - 125.0, ey + 60.0); s = 4; im = PB.raster(V, F, PB.vnormals(V, F), box=box, s=s); ok = ~np.isnan(im[..., 0]); a = np.nan_to_num(im)
    curv = (np.gradient(a[..., 0], axis=1) - np.gradient(a[..., 1], axis=0)) * s; band = curv - gaussian_filter(curv, 4.0 * s)
    H, W = ok.shape; X, Y = np.meshgrid(box[0] + (np.arange(W) + 0.5) / s, box[3] - (np.arange(H) + 0.5) / s); m = binary_erosion(ok, iterations=4 * s) & (a[..., 2] > 0.35)
    for c in cs: m &= np.hypot(X - c[0], (Y - c[1]) * 1.4) > 17.0      # (the lids and the opening)
    m &= ~((np.abs(X) < 24) & (Y < ey - 30) & (Y > ey - 92))      # (the nostrils, the wings' creases and the lips)
    q = np.abs(band[m]); r = dict(p90=round(float(np.percentile(q, 90)), 4), p99=round(float(np.percentile(q, 99)), 4), lines_mm2=round(float((q > 0.12).sum() / s ** 2), 0))
    r['pass'] = bool(r['p99'] < 0.12)
    zeb = np.where(ok, 0.5 + 0.5 * np.sin(55.0 * (a[..., 1] * 0.8 + a[..., 0] * 0.6)), 0.3); return r, (band, zeb, m, ok)


def heightmap(V, F, cs, step=0.5, cache=None):
    """the face seen from the front as a depth map: xs, ys, Z[y, x] (mm; nan off the head). Cached on the points' hash."""
    import hashlib, trimesh
    key = hashlib.sha1(np.ascontiguousarray(V).tobytes() + np.ascontiguousarray(F).tobytes() + b'hm1%g' % step).hexdigest()[:16]
    f = os.path.join(cache, 'heightmap-%s.npz' % key) if cache else None
    if f and os.path.exists(f): d = np.load(f); return d['xs'], d['ys'], d['Z']
    ey = cs[:, 1].mean(); xs = np.arange(-85.0, 85.01, step); ys = np.arange(ey - 125.0, ey + 70.0, step); X, Y = np.meshgrid(xs, ys)
    o = np.c_[X.ravel(), Y.ravel(), np.full(X.size, 400.0)]; Z = np.full(X.size, np.nan); m = trimesh.Trimesh(V, F, process=False)
    loc, ri, _ = _fast.rays(m.vertices, m.faces, o, np.repeat([[0, 0, -1.0]], len(o), 0), multiple_hits=True, mesh=m)
    np.fmax.at(Z, ri, loc[:, 2]); Z = Z.reshape(X.shape)
    if f: os.makedirs(cache, exist_ok=True); np.savez(f, xs=xs, ys=ys, Z=Z)
    return xs, ys, Z


def turn_field(xs, ys, Z, sig=1.5):
    """the smoothed depth map (sig mm) and, at each point, how far the surface has turned from the front toward the side (degrees)"""
    from scipy.ndimage import gaussian_filter
    st = xs[1] - xs[0]; M = ~np.isnan(Z); Zs = gaussian_filter(np.where(M, Z, 0.0), sig / st) / np.maximum(gaussian_filter(M.astype(float), sig / st), 1e-6); Zs[~M] = np.nan
    return Zs, np.degrees(np.arctan(-np.gradient(Zs, st, axis=1) * np.sign(xs)[None, :]))


def turn_line(xs, ys, th, deg, side):
    """per height, the outermost place where the surface passes deg off the front and stays past it to the outline (mm off the midline)"""
    idx = np.nonzero(xs * side > 8.0)[0]; idx = idx if side > 0 else idx[::-1]; out = np.full(len(ys), np.nan)
    for j in range(len(ys)):
        t = th[j, idx]; below = np.nonzero(~np.isnan(t) & (t < deg))[0]
        if (~np.isnan(t)).sum() >= 10 and len(below): out[j] = abs(xs[idx[min(below[-1] + 1, len(idx) - 1)]])
    return out


def plane_break(V, F, L, cs, cache=None):
    """6 the edge where the front of the face turns into the side, cheekbone to chin: one C, no step, no second bend"""
    xs, ys, Z = heightmap(V, F, cs, cache=cache); Zs, th = turn_field(xs, ys, Z); ey = cs[:, 1].mean(); r = {}; draw = {}
    lo, hi = L['chin'][0] + 2.0, ey - 8.0; sel = (ys >= lo) & (ys <= hi); Y = ys[sel]; st = ys[1] - ys[0]
    sil = np.array([np.nanmax(np.where(np.isnan(r_), np.nan, np.abs(xs))) if (~np.isnan(r_)).any() else np.nan for r_ in Zs])[sel]
    for deg in BREAK_DEGS:
        t = np.nanmean([turn_line(xs, ys, th, deg, 1), turn_line(xs, ys, th, deg, -1)], 0)[sel]; ok = ~np.isnan(t) & (t < sil - 3.0); ok &= Y >= Y[~ok].max(initial=lo - 1) ; t = t[ok]; Y_ = Y; Y = Y[ok]; ok = np.ones(len(Y), bool)      # (below where the line runs into the jaw's own edge it is the outline, read by flow 1)
        t = np.interp(Y, Y[ok], t[ok]); n = int(round(3.0 / st))
        step = float(np.abs(t[n:] - t[:-n]).max()); ts = smooth(t, int(round(9.0 / st)) | 1); d1 = np.gradient(ts, Y); d2 = smooth(np.gradient(d1, Y), int(round(9.0 / st)) | 1)
        # a C bulges outward all the way: x(y) is concave. A stretch where it is convex (d2 > 0) is the S's second bend; its size is its depth from its chord.
        cc = d2 > 0.0; bends = []; i = 0
        while i < len(Y):
            j = i
            while cc[i] and j + 1 < len(Y) and cc[j + 1]: j += 1
            if cc[i] and j > i:
                ch = ts[i] + (ts[j] - ts[i]) * (Y[i:j + 1] - Y[i]) / (Y[j] - Y[i]); dep = float((ch - ts[i:j + 1]).max())
                if dep > BEND_DEPTH: bends.append(dict(y0=round(float(Y[i]), 1), y1=round(float(Y[j]), 1), depth=round(dep, 2)))
            i = j + 1
        fit = np.polyval(np.polyfit(Y, t, 2), Y)
        r[str(deg)] = dict(from_y=round(float(Y[0]), 1), biggest_step=round(step, 2), second_bends=bends, off_one_arc=round(float(np.abs(t - fit).max()), 2), at_cheek=round(float(t[-1]), 1), at_low=round(float(t[0]), 1)); draw[deg] = (Y, t, fit); Y = Y_
    r['pass'] = bool(all(r[str(d)]['biggest_step'] < BREAK_STEP and not r[str(d)]['second_bends'] for d in BREAK_DEGS))
    return r, (draw, xs, ys, Zs)


def run(geo):
    V, F, used, cs = load(geo); ys, zs, L = landmarks(V, F, cs); out = dict(landmarks=L); draw = {}
    out['profile'] = profile(ys, zs, L); draw['profile'] = (ys, zs)
    out['outline'], draw['outline'] = outline(V, used, L, cs); out['ogee'], draw['ogee'] = ogee(V, used, L, cs)
    out['brow_tip'], draw['brow_tip'] = brow_tip(V, F, L, cs); out['surface'], draw['surface'] = surface(V, F, cs)
    out['plane_break'], draw['plane_break'] = plane_break(V, F, L, cs, cache=os.path.join(os.path.dirname(os.path.abspath(geo)), 'cache'))
    return out, draw


def main(a):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    out, geos = a[0], a[1:]; res = {}; fig, ax = plt.subplots(len(geos), 6, figsize=(36, 7.5 * len(geos)), squeeze=False)
    for gi, g in enumerate(geos):
        r, d = run(g); res[g] = r; A = ax[gi]; tag = lambda k: 'PASS' if r[k].get('pass') else 'FAIL'
        ys, w, ell = d['outline']; A[0].plot(w, ys, 'k', lw=2); A[0].plot(-w, ys, 'k', lw=2); A[0].plot(ell, ys, color='#2a2', ls='--'); A[0].plot(-ell, ys, color='#2a2', ls='--', label='egg through the widest point and chin')
        A[0].set_aspect('equal'); A[0].legend(fontsize=8); A[0].set_title('1 OUTLINE %s: %s, worst %.1f mm inside the egg, straight run %.0f mm' % (tag('outline'), r['outline']['class'], r['outline']['dev_min'], r['outline']['straight_run']), fontsize=10)
        ys, s = d['ogee']; A[1].plot(s, ys, 'k', lw=2)
        for a_ in r['ogee']['arcs']: A[1].axhspan(a_['y0'], a_['y1'], color='#d55' if a_['kind'] == 'out' else '#59d', alpha=.15)
        A[1].set_aspect('equal'); A[1].set_title('2 OGEE %s: %s; apex %.2f; tightest %.1f mm' % (tag('ogee'), ' '.join(r['ogee']['order']), r['ogee']['apex_height'], r['ogee']['tightest_radius']), fontsize=10)
        Y, ln = d['brow_tip']; A[2].plot(ln[1], Y, 'k', lw=2); A[2].plot(-ln[-1], Y, 'k', lw=2); A[2].set_aspect('equal'); bt = r['brow_tip']
        A[2].set_title('3 BROW TO TIP %s: root %.1f mid %.1f tip %.1f mm; kinks %d; join %.2f' % (tag('brow_tip'), bt['width_root'], bt['width_mid'], bt['width_tip'], bt['kinks'], bt['brow_join_step']), fontsize=10)
        ys, zs = d['profile']; A[3].plot(zs, ys, 'k', lw=2); A[3].set_aspect('equal'); A[3].set_xlim(np.nanmax(zs) - 60, np.nanmax(zs) + 5)
        for k, (y_, z_) in r['landmarks'].items(): A[3].plot(z_, y_, 'o', color='#d22', ms=4); A[3].annotate(k, (z_, y_), fontsize=7)
        p = r['profile']; A[3].set_title('4 PROFILE %s: nasofrontal %s, nasolabial %s, mentolabial %s; lower lip %s mm to E' % (tag('profile'), p.get('nasofrontal'), p.get('nasolabial'), p.get('mentolabial'), p.get('lower_lip_to_E')), fontsize=10)
        band, zeb, m, ok = d['surface']; b = np.clip(band / 0.10, -1, 1); rgb = np.stack([1 - np.maximum(-b, 0), 1 - np.abs(b), 1 - np.maximum(b, 0)], -1); rgb[~ok] = 0.3; rgb[ok & ~m] *= 0.75
        A[4].imshow(rgb); A[4].axis('off'); A[4].set_title('5 SURFACE %s: breaks p99 %.3f /mm, %d mm2 of lines   [%s]' % (tag('surface'), r['surface']['p99'], r['surface']['lines_mm2'], os.path.basename(os.path.dirname(g)) or g), fontsize=10)
        dr, xs_, ys_, Zs_ = d['plane_break']; gy_, gx_ = np.gradient(Zs_, xs_[1] - xs_[0]); nn = np.dstack([-gx_, -gy_, np.ones_like(gx_)]); nn /= np.linalg.norm(nn, axis=2)[..., None]; pb = r['plane_break']
        A[5].imshow(np.clip(nn @ (np.array([0.35, 0.25, 0.9]) / 0.997), 0, 1), origin='lower', extent=[xs_[0], xs_[-1], ys_[0], ys_[-1]], cmap='gray', vmin=0.2, vmax=1)
        for deg, col in zip(BREAK_DEGS, ('orange', 'red')):
            Y_, t_, fit_ = dr[deg]
            for sd in (1, -1): A[5].plot(sd * t_, Y_, color=col, lw=2); A[5].plot(sd * fit_, Y_, color='w', lw=0.7, ls='--')
        A[5].set_ylim(ys_[0] + 8, ys_[-1] - 30); A[5].set_title('6 FRONT-TO-SIDE EDGE %s: 45 deg step %.1f mm, second bends %d, %.1f mm off one arc' % (tag('plane_break'), pb['45']['biggest_step'], len(pb['45']['second_bends']), pb['45']['off_one_arc']), fontsize=10)
        for a_ in A[:4]: a_.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(out, dpi=55); json.dump(res, open(os.path.splitext(out)[0] + '.json', 'w'), indent=1)
    for g in geos: print(g, json.dumps({k: {q: v for q, v in res[g][k].items() if q != 'arcs'} for k in ('outline', 'ogee', 'brow_tip', 'profile', 'surface', 'plane_break')}))


if __name__ == '__main__':
    main(sys.argv[1:])
