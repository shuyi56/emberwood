#!/usr/bin/env python3
"""Eyelashes grown as hairs on the accepted head (John 2026-12-18: "Work on eyelashes and brows proper hair gen
proper curl"). The brows are NOT here: John rejected this file's first brow ("worse than our old shaders", "keep it"),
and the brow is PR 132's (docs/faces/brow-study.md: seated on the orbital bone, the field from the photo, 12 deg exit,
real lengths, the creator's strand shader). The lash drawing here is a flat draft, below the creator's strand shader
(apply-strands.py, apply-lash-shading.py): use it to check geometry only. EXPERIMENTAL study code beside eye_trace.py: every hair is a rod with its follicle's own
curvature, rooted on the head's skin (eye_face.Face), drawn as a fibre of its real width over the traced eye.

Why an arc and not a solve: a lash is a short stiff rod. Its curl is made in the follicle ("curved in all
individuals", the bulb's sheaths thicker on the concave side: Thibaut et al. 2010, via Aumond and Bitton 2018, J Optom
11:211) and a hair of this width holds its shape over about 45 mm (docs/hair, the groom's bending length), five times a
lash's length, so gravity does not reshape it. Each hair is therefore its natural shape: a circular arc from the root.
The two angles that fix the arc are the ones lashes are measured by (Na et al. 2006, Br J Dermatol 155:1170): the
lift-up angle (the root against the lid's edge) and the curl-up angle (the root against the tip).

Sources for each number are beside it in LASH. PROVISIONAL: no measured value read.

    python3 tools/solvers/face/eye_trace.py OUT --face GEO --corner --lashes        (draws them over the traced views)
    python3 tools/solvers/face/eye_lashes.py GEO OUT [--cache DIR]                  (the strands and their gauges only)

Stages (cached, tools/hair/stage_cache.py): lid-lines, lash-strands; visibility per view.
"""
import gzip, json, math, os, sys
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', '..', 'hair'))
import stage_cache as sc

REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
GUIDE = os.path.join(REPO, 'blender', 'face', 'data', 'guide_head_creator.json.gz')
PAINT = os.path.join(REPO, 'blender', 'face', 'data', 'guide_head_paint.npz')

LASH = dict(
    n_up=125, n_lo=78,            # 90 to 160 upper, 75 to 80 lower (Aumond and Bitton 2018 after Na 2006, Montagna and Ford, Liotet)
    rows_up=5.5, rows_lo=3.5,     # "five to six rows" upper, "three to four" lower (same)
    strip_up=1.0, strip_lo=0.7,   # PROVISIONAL: the rows lie within this of the lid's edge, mm (the margin is 2 mm thick; the lashes leave its front lip)
    len_up=8.9,                   # the longest upper lash: a third of the opening's width, 26.7 mm (Amador et al. 2015, J R Soc Interface 12:20141294); inside the 8 to 12 mm range
    len_lo=6.5,                   # lower 6 to 8 mm (keratin.com review; Wikipedia gives 5 to 6)
    len_end=0.6,                  # PROVISIONAL: the end lashes are this share of the longest ("the longest lashes usually grow from the centre", Wikipedia)
    len_sd=0.12,                  # PROVISIONAL: spread of length from lash to lash (lashes are at every stage of a 4 to 11 month cycle, so lengths differ)
    diam=0.061,                   # 61 um, Caucasian women (Na 2006 via Wikipedia)
    taper_from=0.55,              # PROVISIONAL: the lash keeps its width to here, then narrows to a point
    punctum_up=6.0, punctum_lo=6.5,   # no lashes nasal of the puncta, this far from the inner corner, mm (Messiha 2017, in the study doc)
    lift_up=25.0, curl_up=75.0,   # PROVISIONAL degrees: the root's droop below the eyeball's normal, and the turn from root to tip (Na 2006 measures both; its values were not readable)
    lift_lo=10.0, curl_lo=35.0,   # PROVISIONAL: the same for the lower lid (turning down)
    curl_sd=0.18,                 # PROVISIONAL: spread of curl from lash to lash
    fan_nasal=-20.0, fan_temporal=38.0,   # PROVISIONAL degrees: the lashes fan out along the lid, the outer ones swept to the temple
    fan_sd=7.0,                   # PROVISIONAL degrees: each lash off the fan (they cross and bunch)
    colour=[0.030, 0.020, 0.016],
)
def sstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def lid_lines(face, R):
    """the lids' edges as the front view shows them (0.1 mm columns): for each x the highest and lowest y at which the
    eyeball or the corner's pocket is seen past the skin, and the corners"""
    from scipy.ndimage import label, uniform_filter1d
    xs = np.arange(-16, 18.01, 0.1); ys = np.arange(-11, 11.01, 0.1); X, Y = np.meshgrid(xs, ys)
    o = np.stack([X.ravel(), Y.ravel(), np.full(X.size, face.hi[2] - 0.5)], 1); d = np.tile([0, 0, -1.0], (len(o), 1))
    t = face.march(o, d, None, 0.2); zs = np.where(np.isfinite(t), o[:, 2] - t, -99.0).reshape(X.shape)
    r2 = X * X + Y * Y; ze = np.where(r2 < R * R, np.sqrt(np.clip(R * R - r2, 0, None)), -99.0)
    vis = ze > zs + 0.05; lab, _ = label(vis); vis = lab == lab[len(ys) // 2, int(np.argmin(np.abs(xs)))]
    cols = np.nonzero(vis.any(0))[0]; x = xs[cols]
    up = np.array([ys[np.nonzero(vis[:, i])[0]].max() for i in cols]); lo = np.array([ys[np.nonzero(vis[:, i])[0]].min() for i in cols])
    return dict(x=x, up=uniform_filter1d(up, 9, mode='nearest'), lo=uniform_filter1d(lo, 9, mode='nearest'), zs=zs.astype(np.float32), x0=float(xs[0]), y0=float(ys[0]), h=0.1)


def _on_skin(face, xy):
    """the skin's point under each front-view place, and its outward normal"""
    o = np.c_[xy, np.full(len(xy), face.hi[2] - 0.5)]; d = np.tile([0, 0, -1.0], (len(o), 1)); t = face.march(o, d, None, 0.2)
    ok = np.isfinite(t); p = o + np.where(ok, t, 0)[:, None] * d; n = face.normal(p); n = np.where((n[:, 2] < 0)[:, None], -n, n)
    return p, n, ok


def _arc(p0, d0, turn_axis, turn, length, n=14):
    """points of a circular arc: from p0 along d0, turning `turn` radians about turn_axis over `length`"""
    s = np.linspace(0, 1, n)[None, :, None]; a = turn[:, None, None] * s; k = unit(turn_axis)[:, None, :]; d0 = d0[:, None, :]
    side = np.cross(k, d0)      # the direction the hair turns toward
    L = length[:, None, None]; tt = np.where(np.abs(turn) < 1e-4, 1e-4, turn)[:, None, None]
    return p0[:, None, :] + L / tt * (np.sin(a) * d0 + (1 - np.cos(a)) * side)


def lash_strands(face, lines, en_x, P, seed=11):
    """the lashes of both lids: roots in imperfect rows on the lid's front lip from the outer corner to the punctum, each
    a circular arc in its own plane (lift at the root, curl to the tip), the planes fanned along the lid"""
    rng = np.random.default_rng(seed); out = []
    x, R = lines['x'], np.linalg.norm
    for top in (True, False):
        y = lines['up'] if top else lines['lo']; sgn = 1.0 if top else -1.0
        x_n = en_x - (P['punctum_up'] if top else P['punctum_lo']); keep = (x > x[0] + 0.6) & (x < x_n)
        xk, yk = x[keep], y[keep]; s = np.r_[0, np.cumsum(np.hypot(np.diff(xk), np.diff(yk)))]; S = s[-1]
        n = P['n_up'] if top else P['n_lo']; u = np.sort((np.arange(n) + rng.uniform(0.1, 0.9, n)) / n)      # along the lid, 0 temple to 1 nose
        rows = P['rows_up'] if top else P['rows_lo']; strip = P['strip_up'] if top else P['strip_lo']
        row = rng.integers(0, int(round(rows)), n); off = 0.12 + (row + rng.uniform(0.2, 0.8, n)) / rows * strip
        xr = np.interp(u * S, s, xk); yr = np.interp(u * S, s, yk) + sgn * off
        p, nrm, ok = _on_skin(face, np.c_[xr, yr])
        tx = np.gradient(np.interp(u * S, s, xk), u * S); ty = np.gradient(np.interp(u * S, s, yk), u * S)
        t = unit(np.c_[tx, ty, np.zeros(n)]); rad = unit(p)      # along the lid (toward the nose); out from the eyeball
        outd = unit(rad - (rad * t).sum(1)[:, None] * t); upd = np.cross(outd, t) * 1.0; upd = np.where(((upd[:, 1] > 0) == top)[:, None], upd, -upd)      # away from the opening
        lift = np.radians(P['lift_up'] if top else P['lift_lo']) * (1 + 0.25 * rng.normal(0, 1, n))
        d0 = unit(outd * np.cos(lift)[:, None] - upd * np.sin(lift)[:, None])      # the root droops toward the opening
        fan = np.radians(P['fan_temporal'] + (P['fan_nasal'] - P['fan_temporal']) * u + rng.normal(0, P['fan_sd'], n))
        # the fan: the lash's plane turned about the lid's "up", outer lashes to the temple (-t)
        side = np.cross(upd, d0); sg = -np.sign((side * t).sum(1))[:, None]      # (a positive fan carries the lash toward the temple, -t)
        d0 = unit(d0 * np.cos(fan)[:, None] + sg * side * np.sin(fan)[:, None] + upd * (upd * d0).sum(1)[:, None] * (1 - np.cos(fan))[:, None])
        axis = np.cross(d0, upd)      # turning about this carries d0 toward upd
        turn = np.radians(P['curl_up'] if top else P['curl_lo']) * np.clip(1 + P['curl_sd'] * rng.normal(0, 1, n), 0.4, 1.6)
        Lm = (P['len_up'] if top else P['len_lo']); bell = P['len_end'] + (1 - P['len_end']) * np.sin(np.pi * np.clip(u, 0, 1)) ** 0.8
        length = Lm * bell * np.clip(1 + P['len_sd'] * rng.normal(0, 1, n), 0.5, 1.25) * (0.75 + 0.25 * (row + 1) / rows)      # (inner rows shorter)
        pts = _arc(p + 0.02 * nrm, d0, axis, turn, length)
        # no lash through the skin: one that dips under it is lifted out along the skin's normal
        for _ in range(3):
            v = face.value(pts.reshape(-1, 3)).reshape(pts.shape[:2]); bad = v < 0.03
            if not bad[:, 2:].any(): break
            g = face.normal(pts.reshape(-1, 3)).reshape(pts.shape); pts = pts + np.where(bad, 0.03 - v, 0)[:, :, None] * g * (np.arange(pts.shape[1]) > 1)[None, :, None]
        out.append(dict(pts=pts[ok].astype(np.float32), length=length[ok], u=u[ok], top=np.full(ok.sum(), top), lift=np.degrees(lift[ok]), curl=np.degrees(turn[ok])))
    cat = lambda k: np.concatenate([o[k] for o in out])
    pts = cat('pts'); m = pts.shape[1]; w = np.linspace(0, 1, m); rad = 0.5 * P['diam'] * np.where(w < P['taper_from'], 1.0, np.clip((1 - w) / (1 - P['taper_from']), 0.04, 1))
    return dict(pts=pts, rad=np.tile(rad, (len(pts), 1)).astype(np.float32), length=cat('length'), u=cat('u'), top=cat('top'), lift=cat('lift'), curl=cat('curl'))


def gauges(lash, lines):
    top = lash['top']; tip_up = np.degrees(np.arcsin(np.clip(unit(lash['pts'][:, -1] - lash['pts'][:, -2])[:, 1], -1, 1)))
    rng3 = lambda a: [float(a.min()), float(np.median(a)), float(a.max())]
    return dict(lashes=dict(upper_count=int(top.sum()), lower_count=int((~top).sum()), upper_length_mm=rng3(lash['length'][top]), lower_length_mm=rng3(lash['length'][~top]),
                            upper_curl_deg_median=float(np.median(lash['curl'][top])), lower_curl_deg_median=float(np.median(lash['curl'][~top])),
                            upper_tip_rise_deg_median=float(np.median(tip_up[top])), lower_tip_rise_deg_median=float(np.median(tip_up[~top])),
                            upper_tip_ahead_of_root_mm_median=float(np.median(lash['pts'][top, -1, 2] - lash['pts'][top, 0, 2])),
                            lash_line_x_mm=[float(lines['x'][0]), float(lines['x'][-1])], norms=dict(upper_count=[90, 160], lower_count=[75, 80], upper_length_max_mm=12.0)))


def build(face, E, en_x, cache=None, L=None):
    P = dict(LASH, **(L or {})); R = E['globe_r']; k0 = [face.key, R]
    lines = sc.cached(cache, 'lid-lines', [k0, sc.fn_key(lid_lines)], lambda: lid_lines(face, R))
    lash = sc.cached(cache, 'lash-strands', [k0, sc.fn_key(lid_lines), sc.fn_key(lash_strands), sc.fn_key(_arc), sc.fn_key(_on_skin), P, en_x], lambda: lash_strands(face, lines, en_x, P))
    return dict(lash=lash, lines=lines, P=P, gauges=gauges(lash, lines))


def draw(img8, H, face, E, zl, yaw, extent, centre, light_dir, exposure=1.0, cache=None, tag=''):
    """the hairs drawn over a traced view (orthographic, eye_trace.render's camera) as fibres of their own width, hidden
    where skin or the eyeball stands between them and the camera. Shade: a matt fibre, brightest across the light
    (Kajiya and Kay 1989), with a narrow highlight"""
    size = img8.shape[0]; th = math.radians(yaw); V = np.array([math.sin(th), 0, math.cos(th)]); Rt = np.array([math.cos(th), 0, -math.sin(th)])
    s = 4; big = Image.new('RGBA', (size * s, size * s), (0, 0, 0, 0)); dr = ImageDraw.Draw(big); px = 2 * extent / (size * s)
    items = []
    for name, col in (('lash', H['P']['colour']),):
        pts, rad = H[name]['pts'].astype(float), H[name]['rad']; n, m = pts.shape[:2]; flat = pts.reshape(-1, 3)
        def vis_():
            o = flat + 0.25 * V; t = face.march(o, np.broadcast_to(V, o.shape).copy(), 60.0, 0.3); hid = np.isfinite(t)
            b = (o * V).sum(1); c = (o * o).sum(1) - E['globe_r'] ** 2; disc = b * b - c      # the eyeball between the hair and the camera
            hid |= (disc > 0) & (-b + np.sqrt(np.clip(disc, 0, None)) > 0) & (c > 0)
            return dict(vis=~hid)
        vis = sc.cached(cache, 'hair-vis-%s-%s' % (tag, name), [list(flat.shape), float(flat.sum()), float(np.abs(flat).sum()), face.key, yaw, sc.fn_key(draw)], vis_)['vis'].reshape(n, m)
        q = flat - np.array([0, 0, zl]); sx = (q @ Rt - centre[0]) / extent; sy = (q[:, 1] - centre[1]) / extent; dep = (q @ V).reshape(n, m)
        X = ((sx + 1) / 2 * size * s).reshape(n, m); Y = ((1 - sy) / 2 * size * s).reshape(n, m)
        tan = unit(np.gradient(pts, axis=1)); tl = (tan @ np.asarray(light_dir, float)); dif = np.sqrt(np.clip(1 - tl * tl, 0, 1))
        hv = unit(np.asarray(light_dir, float) + V); spec = np.clip(1 - (tan @ hv) ** 2, 0, 1) ** 40
        shade = (0.35 + 0.9 * dif)[..., None] * np.array(col)[None, None] * exposure * 1.7 + 0.06 * spec[..., None]
        for i in range(n):
            for j in range(m - 1):
                if not (vis[i, j] and vis[i, j + 1]): continue
                wpx = (rad[i, j] + rad[i, j + 1]) / px; a = min(1.0, wpx) ; c8 = np.clip(shade[i, j] ** (1 / 2.2) * 255, 0, 255)
                items.append((dep[i, j], X[i, j], Y[i, j], X[i, j + 1], Y[i, j + 1], max(1, int(round(wpx))), (int(c8[0]), int(c8[1]), int(c8[2]), int(255 * a))))
    items.sort(key=lambda it: it[0])
    for _, x0, y0, x1, y1, w, c in items: dr.line((x0, y0, x1, y1), fill=c, width=w)
    small = np.asarray(big.resize((size, size), Image.LANCZOS)).astype(float); a = small[..., 3:4] / 255.0
    return np.clip(img8 * (1 - a) + small[..., :3] * a, 0, 255).astype(np.uint8)


if __name__ == '__main__':
    import argparse, eye_face, eye_trace
    ap = argparse.ArgumentParser(); ap.add_argument('geo'); ap.add_argument('out'); ap.add_argument('--cache', default=None); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); F = eye_face.Corner(a.geo, eye_trace.EYE, a.cache)
    H = build(F, eye_trace.EYE, F.parts['tip'][0] + 1.0, a.cache); json.dump(H['gauges'], open(os.path.join(a.out, 'eye_lashes.json'), 'w'), indent=1); print(json.dumps(H['gauges'], indent=1))
