"""The iris's shading as an eclipse: the lids' and lashes' shadow field solved in 3D (study, 2026-12-18).

John: "iris shading generation: it must solve a 3D eclipse field and then give the proper parameterization". Read as
a solar eclipse: a light of finite size (the sun's disc, with its limb darker than its centre) and an occluder (the
moon) make a 3D field behind the occluder of full shadow (umbra), partial shadow (penumbra) and, where the occluder
looks smaller than the light, a ring of light round a dimmed centre (antumbra). On the eye the light is the key, the
occluders are the upper lid's margin and its lashes, and the iris sits in that field 3.6 mm behind the cornea, which
bends the field on its way in. The shading of the iris is the field sampled on the iris.

The field. For a point p and the light's disc S (directions w, radiance I(w)), the share of the light that reaches p:

    V(p) = integral over S of I(w) vis(p, w) dw  /  integral over S of I(w) dw

vis is 0 where the ray from p toward w is blocked. Inside the cornea the ray to w is the refracted one. V is solved
with no noise: the disc is cut into K stratified directions (a sunflower), and for each one a regular beam of parallel
rays is traced through the lids, the lashes and the cornea (eye_trace.py's optics) to the iris. Every ray carries the
same flux, so V in a bin is the lit flux over the flux there with no occluders, and the cornea's caustic (its focusing)
cancels out of V and is kept on its own (E). The 3D field is read off where the rays cross 25 sagittal planes.

The classical eclipse geometry it must reproduce (similar triangles; Meeus, Elements of Solar Eclipses 1951-2200,
1989; the same relation as Fernando 2005, Percentage-Closer Soft Shadows, NVIDIA: w = (d_receiver - d_blocker) w_light
/ d_blocker): an edge at distance D in front of a receiver, lit by a disc of angular radius a, casts a penumbra 2 a D
wide. A body of width b casts an umbra only while b / D > 2 a; when it is smaller it casts an antumbra, a dimming of
depth (b / D) / (2 a) of the disc's diameter with no dark core. Lashes (0.06 mm) a few mm from the iris are umbral in
the sun (0.53 degrees) and antumbral under any studio light.

    python3 tools/solvers/face/iris_eclipse.py OUT [--cache DIR] [--quick]

Stages, each cached on its own inputs (tools/hair/stage_cache.py): the lashes; the beams per light (the field on the
iris and on the planes); each view. --quick runs the softbox and the sun only, front view.
Frame and eye: eye_trace.py's (mm, eyeball centre at the origin, +z out, +y up; the subject's right eye, nose at +x).
Sources for every number: SOURCES, LASH and docs/face/iris-eclipse-study.md.
"""
import argparse
import inspect
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eye_trace as et        # noqa: E402
import eye_lids               # noqa: E402
sc = et.sc; iris_tex = et.iris_tex

KEY = et.unit(et.LIGHTS['window']['dir'])      # the creator's key direction (up and to the viewer's left)
SOURCES = dict(
    # the literal eclipse: the sun's angular radius 15.99 arcmin (Meeus 1989), linear limb darkening u 0.6 (the disc's
    # edge at 0.4 of its centre, its mean 0.80: Wikipedia, Limb darkening, gives the limb near 30 % and the mean 80.5 %)
    sun=dict(alpha_deg=0.2666, u=0.6, K=24),
    # eye_trace.py's lamp: a 120 mm disc at 1 m
    lamp=dict(alpha_deg=3.43, u=0.0, K=64),
    # the reference photo's key, from its catchlight (refmeasure sheet): a window 0.37 iris diameters (4.3 mm) wide in the
    # cornea's mirror, so 2 asin(4.3 / (2 x 7.8)) = 32 degrees each side of its centre. Its height is cut by the lid's
    # reflection, so the disc's radius is PROVISIONAL at 25 degrees (between that half-width and a squarer window)
    softbox=dict(alpha_deg=25.0, u=0.0, K=128),
)
LASH = dict(
    n_upper=150, n_lower=75,        # 90 to 160 upper, 75 to 80 lower (Patel et al., StatPearls, Eyelash); Na et al. 2006
    rows=3,                         # PROVISIONAL: "up to six layers" (Wikipedia, Eyelash); 3 staggered rows
    len_upper=7.5, len_lower=5.5,   # typical upper 7 to 8 mm (Thibaut et al. 2009; Amador et al. 2015, a third of the eye's
                                    # 24.2 mm width); lower 5 to 6 mm (the Japanese normal-eyelash study cited by Wikipedia)
    corner_len=0.55,                # PROVISIONAL: the length at the corners as a share of the centre's (the longest grow from
                                    # the lid's centre: Na et al. 2006; no taper curve published)
    diameter=0.061,                 # Caucasian mean 61.0 um, Asian 71.7 (Na et al. 2006)
    tip=0.3,                        # PROVISIONAL: the tip's diameter as a share of the root's (a lash tapers to a point)
    lift_deg=-15.0,                 # PROVISIONAL: the root's tilt from the ball's normal, down (+ up), upper lid; Na 2006
                                    # measured lift-up and curl-up angles but the abstract gives no values
    curl_deg=75.0,                  # PROVISIONAL: the total turn upward along the lash (constant curvature)
    lower_lift_deg=10.0, lower_curl_deg=35.0,   # PROVISIONAL: the lower lashes point down and curl down
    jitter=0.25, angle_jit=6.0, len_jit=0.12,   # PROVISIONAL: spacing jitter (share of the spacing), degrees, length share
    segs=10, seed=7,
)
H = 0.05             # beam ray spacing, mm (the lash is 0.061 mm: each lash is hit by one or two rays of every beam)
BEAM_R = 9.5         # beam radius about the limbus plane's centre, mm
BIN = 0.08           # field bin, mm
XPLANES = np.round(np.arange(-6.0, 6.01, 0.5), 3)
FY, FZ = (-7.0, 10.0), (None, 17.0)       # the planes' window: y, and z from the iris plane to 17 mm


# ---- the lashes ----------------------------------------------------------------------------------------------------
def build_lashes(L, P=LASH):
    """lash capsules (p0, p1, radius) from the lash lines (the margins' front edges), each lash a chain of segments
    with constant curvature in the plane of the ball's normal and the lid's up direction"""
    rng = np.random.default_rng(P['seed']); out = []
    for top in (True, False):
        line = L.margin_points(top, n=800, lash=True)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]); tot = s[-1]
        n = P['n_upper'] if top else P['n_lower']; per = n // P['rows']
        for row in range(P['rows']):
            sp = tot / per; ss = (np.arange(per) + 0.5 + row / P['rows']) * sp + rng.uniform(-1, 1, per) * P['jitter'] * sp
            ss = np.clip(ss, 0.02 * tot, 0.98 * tot)
            for sv in ss:
                i = min(np.searchsorted(s, sv), len(line) - 2)
                root = line[i] + (sv - s[i]) / max(s[i + 1] - s[i], 1e-9) * (line[i + 1] - line[i])
                tang = et.unit(line[i + 1] - line[i]); nrm = et.unit(root)
                side = et.unit(np.cross(tang, nrm)); side = side if side[1] > 0 else -side      # in the surface, up the face
                root = root - row * 0.12 * nrm      # (the rows step back into the margin, 0.12 mm apart: PROVISIONAL)
                c = sv / tot; taper = P['corner_len'] + (1 - P['corner_len']) * math.sin(math.pi * c)
                length = (P['len_upper'] if top else P['len_lower']) * taper * (1 + rng.uniform(-1, 1) * P['len_jit'])
                lift = math.radians((P['lift_deg'] if top else -P['lower_lift_deg']) + rng.uniform(-1, 1) * P['angle_jit'])
                curl = math.radians(P['curl_deg'] if top else -P['lower_curl_deg'])
                k = P['segs']; pts = [root]; th = lift
                for j in range(k):
                    th_m = th + 0.5 * curl / k
                    pts.append(pts[-1] + length / k * (math.cos(th_m) * nrm + math.sin(th_m) * side)); th += curl / k
                pts = np.array(pts); rad = 0.5 * P['diameter'] * (1 - (1 - P['tip']) * (np.arange(k) + 0.5) / k)
                out.append(np.concatenate([pts[:-1], pts[1:], rad[:, None], np.full((k, 1), 1.0 if top else 0.0)], 1))
    return np.concatenate(out)      # rows: p0 (3), p1 (3), radius, upper


def lash_hits(caps, o, d, cell=0.25):
    """the nearest lash hit along each of a set of PARALLEL rays o + t d (inf: none). A capsule seen along d is a 2D
    capsule of the same radius round the projected segment, so the test is exact in the ray's plane; the capsules are
    binned in that plane so each ray meets only its neighbours."""
    dv = d[0]; a = et.unit(np.cross([0.0, 1.0, 0.0] if abs(dv[1]) < 0.9 else [1.0, 0, 0], dv)); b = np.cross(dv, a)
    pr = lambda X: np.stack([X @ a, X @ b], -1)
    ro = pr(o); p0, p1, rad = pr(caps[:, 0:3]), pr(caps[:, 3:6]), caps[:, 6]
    lo = np.minimum(p0, p1) - rad[:, None]; hi = np.maximum(p0, p1) + rad[:, None]
    org = np.minimum(ro.min(0), lo.min(0)) - cell; nx = int((max(ro[:, 0].max(), hi[:, 0].max()) - org[0]) / cell) + 2
    ci = lambda q: np.floor((q - org) / cell).astype(int)
    rc = ci(ro); rid = rc[:, 1] * nx + rc[:, 0]; order = np.argsort(rid); rs = rid[order]
    i0, i1 = ci(lo), ci(hi); pc, pk = [], []
    for c in range(len(caps)):
        gx, gy = np.meshgrid(np.arange(i0[c, 0], i1[c, 0] + 1), np.arange(i0[c, 1], i1[c, 1] + 1))
        pc.append((gy * nx + gx).ravel()); pk.append(np.full(gx.size, c))
    pc, pk = np.concatenate(pc), np.concatenate(pk)
    st, en = np.searchsorted(rs, pc, 'left'), np.searchsorted(rs, pc, 'right'); cnt = en - st
    hit = np.full(len(o), np.inf)
    if cnt.sum() == 0: return hit
    rep = np.repeat(np.arange(len(pc)), cnt); off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    ray = order[st[rep] + off]; cap = pk[rep]
    q = ro[ray]; A, B = p0[cap], p1[cap]; ab = B - A
    s = np.clip(np.einsum('ij,ij->i', q - A, ab) / np.maximum(np.einsum('ij,ij->i', ab, ab), 1e-12), 0, 1)
    close = np.linalg.norm(q - (A + s[:, None] * ab), axis=1) < rad[cap]
    X = caps[cap, 0:3] + s[:, None] * (caps[cap, 3:6] - caps[cap, 0:3])
    t = np.einsum('ij,ij->i', X - o[ray], np.broadcast_to(dv, X.shape))
    ok = close & (t > 0)
    np.minimum.at(hit, ray[ok], t[ok])
    return hit


class Occluders(eye_lids.Lids):
    """the lids with the lashes, for eye_trace.render: parallel ray sets (the camera, the shadow rays) see the lashes;
    the mirror's rays, which are not parallel, see the lids only (noted in the study). Lashes render as clay."""
    def __init__(self, E, G, caps):
        super().__init__(E, G); self.caps = caps

    def march(self, o, d, tmax=None, step=0.3):
        t = super().march(o, d, tmax, step)
        if len(d) and np.allclose(d, d[:1], atol=1e-9):
            tl = lash_hits(self.caps, o, np.broadcast_to(d[0], o.shape))
            if tmax is not None: tl = np.where(tl < tmax, tl, np.inf)
            t = np.minimum(t, tl)
        return t

    def normal(self, p, h=0.03):
        return super().normal(p, h)


# ---- the light's disc ----------------------------------------------------------------------------------------------
def disc_samples(alpha, K, u):
    """K stratified directions over a disc of angular radius alpha round KEY (a sunflower, equal solid angle each) and
    their weights by the linear limb-darkening law I = 1 - u (1 - mu), mu = cos of the angle out of the sphere's face"""
    a = et.unit(np.cross([0.0, 1.0, 0.0], KEY)); b = np.cross(KEY, a)
    k = np.arange(K) + 0.5; rho = np.sqrt(k / K); ph = k * math.pi * (3 - math.sqrt(5))
    ang = np.arcsin(np.clip(rho * math.sin(alpha), -1, 1)) if alpha > 0 else 0 * rho
    dirs = np.cos(ang)[:, None] * KEY + np.sin(ang)[:, None] * (np.cos(ph)[:, None] * a + np.sin(ph)[:, None] * b)
    mu = np.sqrt(np.clip(1 - rho * rho, 0, 1)); w = 1 - u * (1 - mu)
    return dirs, w / w.sum(), rho


# ---- the beams -----------------------------------------------------------------------------------------------------
def field_grid(G):
    ny = int((FY[1] - FY[0]) / BIN); z0 = G['zi'] - 0.3; nz = int((FZ[1] - z0) / BIN)
    return ny, nz, z0


def solve_field(E, G, L, caps, dirs, w):
    """trace every direction's beam; return the iris maps (all and lit flux, and the hard-shadow line's inputs) and the
    field on the sagittal planes (all and lit)"""
    half = E['iris_root'] + 0.2; res = int(2 * half / BIN)
    iris_all = np.zeros(res * res); iris_lit = np.zeros(res * res); iris_lid = np.zeros(res * res)
    ny, nz, z0 = field_grid(G); nX = len(XPLANES)
    f_all = np.zeros(nX * ny * nz); f_lit = np.zeros(nX * ny * nz)
    c0 = np.array([0, 0, G['zl']]); u = np.arange(-BEAM_R, BEAM_R + 1e-9, H); U, Vv = np.meshgrid(u, u); keep = (U ** 2 + Vv ** 2 <= BEAM_R ** 2)
    U, Vv = U[keep], Vv[keep]; flux = H * H
    for k, (wd, wk) in enumerate(zip(dirs, w)):
        a = et.unit(np.cross([0.0, 1.0, 0.0], wd)); b = np.cross(wd, a)
        o = c0 + U[:, None] * a + Vv[:, None] * b + 40.0 * wd; d = np.broadcast_to(-wd, o.shape).copy()
        t_lid = L.march(o, d, 60.0); t_lash = lash_hits(caps, o, d); t_occ = np.minimum(t_lid, t_lash)
        ts = et.hit_sphere(o, d, E['globe_r'])
        ts = np.where((o[:, 2] + np.where(np.isfinite(ts), ts, 0) * d[:, 2]) <= G['zl'] + 1e-6, ts, np.inf)
        tc = et.hit_conic(o, d, G['za'], E['cornea_R'], E['cornea_Q'], E['limbus_r'])
        t_end = np.minimum(np.where(np.isfinite(tc), tc, np.inf), ts); t_end = np.where(np.isfinite(t_end), t_end, 80.0)
        # the air: each ray crosses each plane once
        tx = (XPLANES[None, :] - o[:, :1]) / d[:, :1]
        inseg = (tx > 0) & (tx < t_end[:, None])
        ri, xi = np.nonzero(inseg); tt = tx[ri, xi]; P = o[ri] + tt[:, None] * d[ri]
        _deposit(f_all, f_lit, xi, P, tt < t_occ[ri], wk * flux, ny, nz, z0)
        # the cornea, to the iris
        c = np.where(np.isfinite(tc) & (tc <= ts))[0]
        if len(c):
            p = o[c] + tc[c][:, None] * d[c]; n1 = et.conic_normal(p, G['za'], E['cornea_R'], E['cornea_Q'])
            p3, T, lost, p2 = et.through_cornea(E, G, p, d[c], n1)
            T = T * et.limbus_clear(E, np.hypot(p[:, 0], p[:, 1]))
            lit = t_occ[c] > tc[c]; lidlit = t_lid[c] > tc[c]
            good = ~lost
            dd = p3 - p2; dx = dd[:, 0]
            with np.errstate(divide='ignore', invalid='ignore'):
                tx2 = (XPLANES[None, :] - p2[:, :1]) / dx[:, None]
            ins = good[:, None] & (tx2 > 0) & (tx2 < 1)
            ri, xi = np.nonzero(ins); P = p2[ri] + tx2[ri, xi][:, None] * dd[ri]
            _deposit(f_all, f_lit, xi, P, lit[ri], wk * flux * T[ri], ny, nz, z0)
            r3 = np.hypot(p3[:, 0], p3[:, 1]); on = good & (r3 < half)
            i = np.clip(((p3[on, 0] + half) / (2 * half) * res).astype(int), 0, res - 1); j = np.clip(((p3[on, 1] + half) / (2 * half) * res).astype(int), 0, res - 1)
            idx = j * res + i; fl = wk * flux * T[on]
            iris_all += np.bincount(idx, fl, res * res); iris_lit += np.bincount(idx, fl * lit[on], res * res); iris_lid += np.bincount(idx, fl * lidlit[on], res * res)
        print('  beam %d/%d' % (k + 1, len(dirs)), file=sys.stderr, end='\r')
    A = BIN * BIN
    return dict(half=half, res=res, iris_all=(iris_all / A).reshape(res, res), iris_lit=(iris_lit / A).reshape(res, res), iris_lid=(iris_lid / A).reshape(res, res),
                f_all=f_all.reshape(nX, nz, ny), f_lit=f_lit.reshape(nX, nz, ny))


def _deposit(f_all, f_lit, xi, P, lit, wt, ny, nz, z0):
    jy = ((P[:, 1] - FY[0]) / BIN).astype(int); jz = ((P[:, 2] - z0) / BIN).astype(int)
    ok = (jy >= 0) & (jy < ny) & (jz >= 0) & (jz < nz)
    idx = (xi[ok] * nz + jz[ok]) * ny + jy[ok]; wt = np.broadcast_to(wt, lit.shape)[ok]
    f_all += np.bincount(idx, wt, len(f_all)); f_lit += np.bincount(idx, wt * lit[ok], len(f_lit))


# ---- the parameterization ------------------------------------------------------------------------------------------
_FTAB = {}


def F_disc(x, u, n=2001):
    """the eclipse obscuration law for a straight edge: the share of a limb-darkened disc (linear law u) lying on the lit
    side of an edge at signed offset x disc radii from its centre (x -1: all hidden, +1: all lit)"""
    if u not in _FTAB:
        s = np.linspace(-1, 1, n); y = np.sqrt(np.clip(1 - s * s, 0, 1))
        t = np.linspace(0, 1, 201)[None, :] * y[:, None]; mu = np.sqrt(np.clip(1 - s[:, None] ** 2 - t ** 2, 0, 1))
        col = np.trapezoid(1 - u * (1 - mu), t, axis=1) * 2      # the strip at s: its brightness summed across it
        cdf = np.concatenate([[0], np.cumsum(0.5 * (col[1:] + col[:-1]) * np.diff(s))]); _FTAB[u] = (s, cdf / cdf[-1])
    s, cdf = _FTAB[u]
    return np.interp(np.asarray(x, float), s, cdf)


def fit_edge(y, V, u):
    """fit V(y) = F((y_e - y) / w) along a column (the shadow above, light below): the edge's place y_e and the
    penumbra's half-width w, by a grid search (robust, no scipy)"""
    best = (1e9, 0, 0)
    for w in np.geomspace(0.01, 6, 160):
        for ye in np.linspace(y.min(), y.max(), 240):
            e = np.mean((F_disc((ye - y) / w, u) - V) ** 2)
            if e < best[0]: best = (e, ye, w)
    return dict(edge_y=float(best[1]), half_width=float(best[2]), rms=float(math.sqrt(best[0])))


def column(m, half, x0, width=0.3):
    res = m.shape[0]; ax = (np.arange(res) + 0.5) / res * 2 * half - half
    i = np.abs(ax - x0) <= width / 2
    return ax, m[:, i].mean(1)


def analyse(E, G, L, caps, fields, srcs):
    """the parameterization against the solve: along iris columns, the fitted edge and half-width against the eclipse
    prediction w = a_eff D, and the lashes' antumbra against their angular size"""
    rep = {}; pt = fields['point']; half = pt['half']
    Vp = np.where(pt['iris_all'] > 1e-9, pt['iris_lit'] / np.maximum(pt['iris_all'], 1e-12), np.nan)
    Vp_lid = np.where(pt['iris_all'] > 1e-9, pt['iris_lid'] / np.maximum(pt['iris_all'], 1e-12), np.nan)
    D = distances(E, G, L)
    for name, F in fields.items():
        if name == 'point': continue
        s = srcs[name]; al = math.radians(s['alpha_deg']); V = F['iris_lit'] / np.maximum(F['iris_all'], 1e-12); Vl = F['iris_lid'] / np.maximum(F['iris_all'], 1e-12)
        cols = {}
        for x0 in (-2.5, 0.0, 2.5):
            ax, v = column(np.where(F['iris_all'] > 1e-9, Vl, np.nan), half, x0)
            ok = np.isfinite(v) & (np.hypot(x0, ax) < E['limbus_r'] - 0.2) & (np.hypot(x0, ax) > E['pupil_r'] + 0.1) & (ax > 0)
            f = fit_edge(ax[ok], v[ok], s['u']) if ok.sum() > 8 else None
            d = D.get(x0)
            if f and d:
                n = E['n_aqueous']
                f['pred_half_width_pcss'] = al * (d['air'] + d['chamber']) / d['cos_iris']      # PCSS, ignoring the cornea
                f['pred_half_width_refracted'] = al * (d['air'] + d['chamber'] / n) / d['cos_iris']
                f['D_eff_mm'] = f['half_width'] * d['cos_iris'] / al if al > 0 else None
                f.update({'D_air_mm': d['air'], 'D_chamber_mm': d['chamber'], 'cos_iris': d['cos_iris']})
            # the lashes: the light they take on top of the lid's, in the band below the lid's edge
            _, vl = column(np.where(F['iris_all'] > 1e-9, V, np.nan), half, x0)
            band = ok & (vl > 0) & np.isfinite(vl)
            ratio = np.where(band, vl / np.maximum(v, 1e-6), np.nan)
            lit_band = band & (v > 0.9)
            f_l = dict(mean_lash_transmittance=float(np.nanmean(ratio[lit_band])) if lit_band.any() else None,
                       lash_ripple=float(np.nanstd(ratio[lit_band])) if lit_band.sum() > 3 else None)
            cols['x=%+.1f' % x0] = dict(lid=f, lashes=f_l)
        dl = D.get('lash')
        kappa = (LASH['diameter'] / dl) / (2 * al) if dl and al > 0 else None
        rep[name] = dict(alpha_deg=s['alpha_deg'], u=s['u'], columns=cols,
                         lash_angular_width_over_disc=kappa, lash_regime=('umbra' if kappa and kappa > 1 else 'antumbra'),
                         iris_mean_V=float(np.nanmean(V[(F['iris_all'] > 1e-9) & _ring(half, V.shape[0], E)])))
    rep['point'] = dict(iris_mean_V=float(np.nanmean(Vp[(pt['iris_all'] > 1e-9) & _ring(half, Vp.shape[0], E)])),
                        lid_only_mean_V=float(np.nanmean(Vp_lid[(pt['iris_all'] > 1e-9) & _ring(half, Vp.shape[0], E)])))
    rep['distances'] = D
    return rep


def _ring(half, res, E):
    ax = (np.arange(res) + 0.5) / res * 2 * half - half; X, Y = np.meshgrid(ax, ax); r = np.hypot(X, Y)
    return (r > E['pupil_r']) & (r < E['limbus_r'] - 0.2)


def distances(E, G, L):
    """along the key's central ray, at iris columns x0: where the ray grazing the lid's edge enters the cornea and lands,
    so D_air (edge to cornea) and D_chamber (cornea to iris), and the cosine of its incidence on the iris plane"""
    out = {}; wd = KEY; a = et.unit(np.cross([0.0, 1.0, 0.0], wd)); b = np.cross(wd, a); c0 = np.array([0, 0, G['zl']])
    u = np.arange(-BEAM_R, BEAM_R, 0.01); vv = np.arange(-BEAM_R, BEAM_R, 0.01)
    for x0 in (-2.5, 0.0, 2.5):
        # the beam's rays that land on the iris near column x0: take a fine line of rays in b at the a that lands there
        best = None
        for ua in np.linspace(-6, 6, 241):
            o = c0 + ua * a + vv[:, None] * b + 40 * wd; d = np.broadcast_to(-wd, o.shape).copy()
            tc = et.hit_conic(o, d, G['za'], E['cornea_R'], E['cornea_Q'], E['limbus_r']); c = np.isfinite(tc)
            if not c.any(): continue
            p = o[c] + tc[c][:, None] * d[c]; n1 = et.conic_normal(p, G['za'], E['cornea_R'], E['cornea_Q'])
            p3, T, lost, p2 = et.through_cornea(E, G, p, d[c], n1)
            err = np.abs(np.median(p3[~lost, 0]) - x0) if (~lost).any() else 1e9
            if best is None or err < best[0]: best = (err, ua)
        o = c0 + best[1] * a + vv[:, None] * b + 40 * wd; d = np.broadcast_to(-wd, o.shape).copy()
        t_lid = L.march(o, d, 60.0); tc = et.hit_conic(o, d, G['za'], E['cornea_R'], E['cornea_Q'], E['limbus_r'])
        ok = np.isfinite(tc); blocked = ok & (t_lid < tc)
        if not blocked.any() or not (ok & ~blocked).any(): continue
        # the first lit ray past the blocked ones, toward the pupil (down the beam's b axis)
        idx = np.nonzero(ok)[0]; bl = blocked[idx]; edges = np.nonzero(bl[:-1] != bl[1:])[0]
        if not len(edges): continue
        e = idx[edges[0] + (0 if not bl[edges[0]] else 1)]; eb = idx[edges[0] + (1 if not bl[edges[0]] else 0)]
        # the occluding point: where the blocked neighbour meets the lid
        m = o[eb] + t_lid[eb] * d[eb]
        p = o[e:e + 1] + tc[e] * d[e:e + 1]; n1 = et.conic_normal(p, G['za'], E['cornea_R'], E['cornea_Q'])
        p3, T, lost, p2 = et.through_cornea(E, G, p, d[e:e + 1], n1); din = et.unit(p3[0] - p2[0])
        out[x0] = dict(air=float(np.linalg.norm(p[0] - m)), chamber=float(np.linalg.norm(p3[0] - p[0])), cos_iris=float(abs(din[2])),
                       edge_point=m.tolist(), iris_point=p3[0].tolist())
    # the lashes: their mean distance to the iris centre along the key (the lash band that crosses the beam)
    caps = build_lashes(L); mid = 0.5 * (caps[:, 0:3] + caps[:, 3:6]); up = caps[:, 7] > 0
    out['lash'] = float(np.median(np.linalg.norm(mid[up] - np.array([0, 0, G['zi']]), axis=1)))
    return out


def box3(m):
    """a 3 x 3 box sum over the last two axes: the beams' lattice is finer than a bin in some places and coarser in
    others (a near-point light's 24 beams land on the same lattice), so for display the flux is pooled over 0.24 mm
    before V = lit / all is taken. The analysis uses the raw bins."""
    p = np.pad(m, [(0, 0)] * (m.ndim - 2) + [(1, 1), (1, 1)], mode='edge'); out = np.zeros_like(m)
    for dy in range(3):
        for dx in range(3):
            out += p[..., dy:dy + m.shape[-2], dx:dx + m.shape[-1]]
    return out / 9.0


# ---- sheets --------------------------------------------------------------------------------------------------------
def vmap(V, ok):
    """V to colour: umbra (0) deep blue, penumbra through violet and orange, full light (1) pale yellow; no data grey"""
    stops = np.array([[0.05, 0.07, 0.25], [0.35, 0.15, 0.55], [0.85, 0.35, 0.25], [0.98, 0.75, 0.30], [1.0, 0.98, 0.85]])
    x = np.clip(np.nan_to_num(V), 0, 1) * (len(stops) - 1); i = np.clip(x.astype(int), 0, len(stops) - 2); f = (x - i)[..., None]
    rgb = stops[i] * (1 - f) + stops[i + 1] * f
    rgb = np.where(ok[..., None], rgb, np.array([0.55, 0.55, 0.55]))
    return (rgb * 255).astype(np.uint8)


def contour_lines(img, V, ok, levels=(0.1, 0.5, 0.9), col=(255, 255, 255)):
    out = img.copy(); Vn = np.where(ok, V, np.nan)
    for lv in levels:
        a = Vn >= lv; e = np.zeros_like(a)
        e[:-1] |= a[:-1] != a[1:]; e[:, :-1] |= a[:, :-1] != a[:, 1:]
        e &= ok
        out[e] = col
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--cache', default=None); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--size', type=int, default=480)
    ap.add_argument('--relief', action='store_true', help='light the iris relief (normals and self-shadow from its height map)')
    ap.add_argument('--clay', action='store_true', help='a flat grey iris, to judge the relief')
    ap.add_argument('--colour', default=None, help='an iris_colour preset (blue, hazel, brown, ...) instead of the violet texture')
    ap.add_argument('--draft', action='store_true', help='a sixth of the disc samples, softbox and sun, front only: a check under 10 minutes')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'cache'); t0 = time.time()
    if a.draft: a.quick = True
    E = et.EYE; G = et.geometry(E); L = eye_lids.Lids(E, G)
    src = lambda *fs: [sc.src_key(inspect.getsource(f)) for f in fs]
    k_eye = src(et.geometry, et.hit_conic, et.conic_normal, et.hit_sphere, et.refract, et.fresnel, et.through_cornea, et.limbus_clear,
                eye_lids.Lids, eye_lids.sstep) + [E, L.P]
    caps = sc.cached(cache, 'lashes', k_eye + src(build_lashes) + [LASH], lambda: build_lashes(L))
    names = ['softbox', 'sun'] if a.quick else ['softbox', 'lamp', 'sun']
    srcs = {k: dict(v, K=max(4, v['K'] // 6)) if a.draft else dict(v) for k, v in SOURCES.items()}; srcs['point'] = dict(alpha_deg=0.0, u=0.0, K=1)
    k_beam = k_eye + src(build_lashes, lash_hits, disc_samples, solve_field, _deposit, field_grid) + [LASH, H, BEAM_R, BIN, XPLANES.tolist(), FY, FZ, KEY.tolist()]
    fields = {}
    for nm in ['point'] + names:
        s = srcs[nm]; dirs, w, _ = disc_samples(math.radians(s['alpha_deg']), s['K'], s['u'])
        fields[nm] = sc.cached(cache, 'beams-' + nm, k_beam + [s], lambda: solve_field(E, G, L, caps, dirs, w), keep=2)
    rep = dict(draft=a.draft, sources={k: srcs[k] for k in ['point'] + names}, lash=dict(count=int(len(caps) / LASH['segs'])))
    rep['analysis'] = sc.cached(cache, 'analysis', k_beam + src(analyse, distances, fit_edge, F_disc, column) + [{k: srcs[k] for k in names}],
                                lambda: analyse(E, G, L, caps, {k: fields[k] for k in ['point'] + names}, srcs), keep=2)
    sheets(a, E, G, L, caps, fields, names, srcs, cache, rep)
    rep['seconds'] = dict(sc.report(), total='%.1f s' % (time.time() - t0))
    json.dump(rep, open(os.path.join(a.out, 'iris_eclipse.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep['analysis'], indent=1, default=float)[:4000]); print(rep['seconds'])


def sheets(a, E, G, L, caps, fields, names, srcs, cache, rep):
    out = a.out; ny, nz, z0 = field_grid(G)
    # 1. the 3D field: sagittal cuts at x = -3, 0, +3 for each light, and the iris map
    tiles, labels = [], []
    lu = L.margin_points(True, lash=True)
    for nm in names:
        F = fields[nm]
        for xv in (-3.0, 0.0, 3.0):
            xi = int(np.argmin(np.abs(XPLANES - xv))); A, B = box3(F['f_all'][xi]), box3(F['f_lit'][xi]); ok = A > 1e-6 * A.max()
            V = np.where(ok, B / np.maximum(A, 1e-12), np.nan)
            # inside the lid and the eyeball: masked
            Y, Z = np.meshgrid(FY[0] + (np.arange(ny) + 0.5) * BIN, z0 + (np.arange(nz) + 0.5) * BIN)
            Pp = np.stack([np.full(Y.size, XPLANES[xi]), Y.ravel(), Z.ravel()], 1)
            inl = L.inside(Pp).reshape(Y.shape); ok &= ~inl
            img = contour_lines(vmap(V, ok), V, ok).transpose(1, 0, 2)[::-1]      # (side view: z to the right, y up)
            img = np.asarray(Image.fromarray(np.ascontiguousarray(img)).resize((nz * 2, ny * 2), Image.NEAREST))
            tiles.append(img); labels.append('%s: cut x = %+.0f mm' % (nm, XPLANES[xi]))
    _sheet(tiles, 3, labels, 'Eclipse field V in 3D: sagittal cuts, side view (the face looks right, y up; light from the upper right). Blue umbra, violet-orange penumbra, pale full light; '
           'white lines V 0.1 / 0.5 / 0.9; grey: the lid, the ball, the cornea\'s shell, or no light path', os.path.join(out, 'eclipse-field-cuts.png'))
    # 2. the iris maps: V for the lid alone, V with the lashes, and the caustic E (no occluders) / bare
    tiles, labels = [], []
    for nm in ['point'] + names:
        F = fields[nm]; ok = F['iris_all'] > 1e-9 * F['iris_all'].max()
        ax = (np.arange(F['res']) + 0.5) / F['res'] * 2 * F['half'] - F['half']; X, Y = np.meshgrid(ax, ax); ok &= np.hypot(X, Y) < E['limbus_r']
        for lab, num in (('lid only', F['iris_lid']), ('lid + lashes', F['iris_lit'])):
            V = box3(num) / np.maximum(box3(F['iris_all']), 1e-12)
            img = contour_lines(vmap(V, ok), V, ok)[::-1]
            tiles.append(np.asarray(Image.fromarray(img).resize((300, 300), Image.NEAREST))); labels.append('%s, %s' % (nm, lab))
    _sheet(tiles, 4, labels, 'The field on the iris (front, 11.7 mm limbus): V, the share of the light\'s disc each point sees', os.path.join(out, 'eclipse-iris-maps.png'))
    # 3. profiles: V down the iris column through the pupil, against the creator's painted ramp and the reference photo
    profile_chart(E, fields, names, srcs, os.path.join(out, 'eclipse-profiles.png'), rep)
    # 4. the eclipse seen from the iris: the light's disc with the lid and lashes across it, from three iris points
    sky_sheet(E, G, L, caps, names, srcs, os.path.join(out, 'eclipse-sky.png'), fields)
    # 5. clay views: the traced eye with the solved iris light, front (and 3/4 when not quick)
    views(a, E, G, L, caps, fields, names, srcs, cache, rep)


def _sheet(tiles, cols, labels, title, path):
    h = max(t.shape[0] for t in tiles); w = max(t.shape[1] for t in tiles); rows = (len(tiles) + cols - 1) // cols
    im = Image.new('RGB', (cols * w, rows * (h + 22) + 34), (16, 16, 16)); dr = ImageDraw.Draw(im)
    dr.text((8, 8), title, fill=(235, 235, 235), font=et.font(15))
    for k, t in enumerate(tiles):
        x, y = (k % cols) * w, (k // cols) * (h + 22) + 34
        dr.text((x + 6, y + 3), labels[k], fill=(255, 220, 120), font=et.font(14)); im.paste(Image.fromarray(t), (x, y + 22))
    im.save(path)


REF = '/mnt/project-files/iris-eclipse/ref/eye-photo.jpg'


def reference_profile():
    """the photo's iris, top over bottom at the same distance from the centre (so the iris's own radial pattern
    cancels), down the columns either side of the catchlight; from the refmeasure sheet: centre (248.5, 203), radius 54
    px, the lid's edge at 169"""
    if not os.path.exists(REF): return None
    im = np.asarray(Image.open(REF).convert('RGB')).astype(float) / 255
    lin = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722])
    cx, cy, R = 248.5, 203.0, 54.0; mm = 5.85 / R; ys = np.arange(0, 54); out = []
    for dx in (-27, -22, 22, 27, 32):
        x = int(cx + dx); top = lin[(cy - ys).astype(int), x - 1:x + 2].mean(1); bot = lin[(cy + ys).astype(int), x - 1:x + 2].mean(1)
        rr = np.hypot(dx, ys); ok = (rr < R - 3) & (rr > 17)
        out.append(np.where(ok, top / np.maximum(bot, 1e-4), np.nan))
    r = np.nanmedian(np.array(out), 0)
    return ys * mm, r, (cy - 169) * mm


def profile_chart(E, fields, names, srcs, path, rep):
    W, Hh = 900, 520; im = Image.new('RGB', (W, Hh), (250, 250, 248)); dr = ImageDraw.Draw(im)
    x0, x1, y0, y1 = 70, W - 230, 40, Hh - 60; ymm = (-1.0, 6.0)
    X = lambda y: x0 + (y - ymm[0]) / (ymm[1] - ymm[0]) * (x1 - x0); Y = lambda v: y1 - np.clip(v, 0, 1.25) / 1.25 * (y1 - y0)
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        dr.line([(x0, Y(v)), (x1, Y(v))], fill=(225, 225, 225)); dr.text((x0 - 40, Y(v) - 7), '%.2f' % v, fill=(90, 90, 90), font=et.font(12))
    for ym in range(-1, 7):
        dr.line([(X(ym), y1), (X(ym), y1 + 5)], fill=(90, 90, 90)); dr.text((X(ym) - 4, y1 + 8), str(ym), fill=(90, 90, 90), font=et.font(12))
    dr.text((x0, y1 + 26), 'mm above the pupil centre, column x = 0 (V is the light reaching the iris plane, the pupil included; limbus 5.85, lid edge 4.0; photo: lid at 3.7)', fill=(40, 40, 40), font=et.font(13))
    cols = dict(point=(120, 120, 120), sun=(220, 150, 20), lamp=(200, 60, 60), softbox=(40, 90, 200))
    leg = []
    for nm in ['point'] + names:
        F = fields[nm]; ax, v = column(box3(F['iris_lit']) / np.maximum(box3(F['iris_all']), 1e-12), F['half'], 0.0)
        ok = (ax > -1.0) & (ax < E['limbus_r'] - 0.05)
        dr.line([(X(y), Y(vv)) for y, vv in zip(ax[ok], v[ok])], fill=cols[nm], width=3); leg.append((cols[nm], '%s (%.2g deg)' % (nm, srcs[nm]['alpha_deg'])))
    yy = np.linspace(E['pupil_r'], E['limbus_r'], 200); up = yy / 4.0
    sh = 1 - 0.22 * et.sstep(0.55, 1.0, up)      # paintEye's ramp (up: the share of the way to the lid's edge)
    dr.line([(X(y), Y(v)) for y, v in zip(yy, sh)], fill=(30, 160, 70), width=2); leg.append(((30, 160, 70), 'creator: painted ramp'))
    ref = reference_profile()
    if ref is not None:
        ry, rv, lid = ref; ok = np.isfinite(rv)
        dr.line([(X(y), Y(v)) for y, v in zip(ry[ok], rv[ok])], fill=(0, 0, 0), width=2); leg.append(((0, 0, 0), 'reference photo: top / bottom'))
        dr.line([(X(lid), y0), (X(lid), y1)], fill=(0, 0, 0)); dr.text((X(lid) + 3, y0), 'photo lid', fill=(0, 0, 0), font=et.font(12))
        rep['reference_profile'] = dict(y_mm=ry[ok].tolist(), ratio=rv[ok].tolist(), lid_mm=lid)
    for k, (c, t) in enumerate(leg):
        dr.line([(x1 + 15, 60 + 22 * k), (x1 + 45, 60 + 22 * k)], fill=c, width=3); dr.text((x1 + 52, 53 + 22 * k), t, fill=(30, 30, 30), font=et.font(13))
    dr.text((x0, 10), 'Light reaching the iris (V) up the pupil column: solved eclipse field per light, the creator\'s ramp and the photo', fill=(20, 20, 20), font=et.font(15))
    im.save(path)


def back_trace(E, G, p, din):
    """rays from inside the chamber at p, inner directions din, out through the cornea: exit points and outer directions"""
    o = np.broadcast_to(p, din.shape).copy()
    tb = et.hit_conic(o, din, G['zb'], E['back_R'], 0.0, E['limbus_r'] + 0.6); ok = np.isfinite(tb)
    q = o + np.where(ok, tb, 0)[:, None] * din; nb = -et.conic_normal(q, G['zb'], E['back_R'], 0.0)
    d1, t1 = et.refract(din, nb, E['n_aqueous'] / E['n_cornea'])
    tf = et.hit_conic(q, d1, G['za'], E['cornea_R'], E['cornea_Q'], E['limbus_r']); ok &= np.isfinite(tf) & ~t1
    q2 = q + np.where(ok, tf, 0)[:, None] * d1; nf = -et.conic_normal(q2, G['za'], E['cornea_R'], E['cornea_Q'])
    d2, t2 = et.refract(d1, nf, E['n_cornea'])
    return q2, d2, ok & ~t2


def sky_sheet(E, G, L, caps, names, srcs, path, fields=None):
    """from three iris points (on the pupil column), the sky round the key as that point sees it through the cornea: the
    light's disc (limb darkened) with the lid and lashes over it. This is the eclipse at each point."""
    tiles, labels = [], []
    a = et.unit(np.cross([0.0, 1.0, 0.0], KEY)); b = np.cross(KEY, a)
    for nm in names:
        al = math.radians(srcs[nm]['alpha_deg']); span = max(1.6 * al, math.radians(1.0)); n = 240
        F = fields[nm]; ax, v = column(box3(F['iris_lit']) / np.maximum(box3(F['iris_all']), 1e-12), F['half'], 0.0)
        ok = (ax > 0) & (ax < E['limbus_r'] - 0.3)
        pts = [(0.0, float(ax[ok][np.nanargmin(np.abs(v[ok] - lv))])) for lv in (0.85, 0.5, 0.15)]
        for (px, py) in pts:
            p = np.array([px, py, G['zi'] + 0.01])
            # aim inner directions so their outer directions cover the window: start from the outer grid, refract it once
            # at the apex scale to guess the inner, then trace back and plot what comes out
            g = np.linspace(-span, span, n); GU, GV = np.meshgrid(g, -g)
            wout = et.unit(KEY[None] + np.tan(GU.ravel())[:, None] * a + np.tan(GV.ravel())[:, None] * b)
            din = solve_inner(E, G, p, wout)
            q, wo, ok = back_trace(E, G, p, din)
            occ = np.full(len(q), False)
            if ok.any():
                tl = L.march(q[ok] + 0.02 * wo[ok], wo[ok], 40.0)
                q0 = q[ok].mean(0); mid = 0.5 * (caps[:, 0:3] + caps[:, 3:6]) - q0; ta = mid @ KEY
                perp = np.linalg.norm(mid - ta[:, None] * KEY, axis=1); near = (ta > -1) & (perp < 1.5 + np.abs(ta) * math.tan(span) * 1.3)
                tla = lash_hits_any(caps[near], q[ok] + 0.02 * wo[ok], wo[ok])      # (only the lashes near the bundle of rays)
                occ[ok] = np.isfinite(tl) | np.isfinite(tla)
            cu = np.arctan2(wo @ a, wo @ KEY); cv = np.arctan2(wo @ b, wo @ KEY)
            rho = np.hypot(cu, cv) / max(al, 1e-9); inside = rho <= 1
            Ib = 1 - srcs[nm]['u'] * (1 - np.sqrt(np.clip(1 - rho ** 2, 0, 1)))
            img = np.where(inside, Ib, 0.08)[:, None] * np.array([1.0, 0.92, 0.7])
            img = np.where(occ[:, None], np.array([0.12, 0.08, 0.07]) + 0.1 * inside[:, None], img)
            img = np.where(ok[:, None], img, np.array([0.3, 0.3, 0.35]))
            vis = float((Ib * inside * ~occ * ok).sum() / max((Ib * inside * ok).sum(), 1e-9))
            tiles.append((np.clip(img.reshape(n, n, 3), 0, 1) * 255).astype(np.uint8)); labels.append('%s, %.2f mm up: %.0f %%' % (nm, py, 100 * vis))
    _sheet(tiles, 3, labels, 'The eclipse at three iris points: the light\'s disc as each point sees it through the cornea, with the lid and lashes (dark) across it', path)


def solve_inner(E, G, p, wout, iters=12):
    """the inner direction from p whose ray leaves the cornea along wout (fixed point on the outer direction's error)"""
    din = wout.copy()      # start: straight out
    for _ in range(iters):
        q, wo, ok = back_trace(E, G, p, din)
        err = np.where(ok[:, None], wout - wo, 0)
        din = et.unit(din + 0.7 * err)
    return din


def lash_hits_any(caps, o, d):
    """lash hits for rays that are not parallel: brute force over the capsules near the beam (used for the sky sheet's
    few thousand rays)"""
    hit = np.full(len(o), np.inf)
    for i in range(0, len(caps), 200):
        C = caps[i:i + 200]; A, B, r = C[:, 0:3], C[:, 3:6], C[:, 6]
        # closest points between the ray o + t d and the segment A + s (B - A)
        u = B - A; w0 = o[:, None, :] - A[None]; a_ = np.einsum('ij,ij->i', d, d)[:, None]; b_ = np.einsum('ij,kj->ik', d, u)
        c_ = np.einsum('kj,kj->k', u, u)[None]; d_ = np.einsum('ij,ikj->ik', d, w0); e_ = np.einsum('kj,ikj->ik', u, w0)
        den = a_ * c_ - b_ * b_; s = np.clip(np.where(den > 1e-12, (a_ * e_ - b_ * d_) / np.maximum(den, 1e-12), 0), 0, 1)
        t = (b_ * s - d_) / a_
        P1 = o[:, None, :] + t[..., None] * d[:, None, :]; P2 = A[None] + s[..., None] * u[None]
        dist = np.linalg.norm(P1 - P2, axis=2); ok = (dist < r[None]) & (t > 0)
        hit = np.minimum(hit, np.where(ok, t, np.inf).min(1))
    return hit


def views(a, E, G, L, caps, fields, names, srcs, cache, rep):
    """the traced eye in its lids and lashes (clay skin), the iris lit by the solved field (E times V per light), against
    the creator's painted lid ramp on the same traced eye"""
    if a.colour:      # the iris coloured from its pigment populations (iris_colour.py) instead of the creator's violet
        import iris_colour
        tkey = iris_colour.key(a.colour, {'size': 768}); tex = sc.cached(cache, 'iris-' + a.colour, [tkey], lambda: iris_colour.build(a.colour, {'size': 768}))
    else:
        tkey = iris_tex.key({'size': 768}); tex = sc.cached(cache, 'iris', [tkey], lambda: {k: v for k, v in iris_tex.build({'size': 768}).items() if k in ('albedo', 'half')})
    if a.clay:      # judge the relief's form: a flat grey iris, the pupil kept black
        alb = tex['albedo']; lum = alb @ np.array([0.2126, 0.7152, 0.0722])
        tex = dict(tex, albedo=np.where((lum < 0.01)[..., None], alb, np.float32(0.3)).astype(np.float32)); tkey = tkey + '-clay'
    import iris_colour
    if a.relief and 'height' not in tex: tex = dict(tex, height=iris_tex.build({'size': 768})['height'].astype(np.float32))
    O = Occluders(E, G, caps)
    win = et.Light(et.LIGHTS['window']); target = win.irradiance(np.array([[0, 0, 1.0]]))[0]
    exposure = 0.8 / (max(E['sclera']) * (target + math.pi * et.AMBIENT) / math.pi)
    tiles, labels = [], []
    vlist = [('front', 0.0)] + ([] if a.quick else [('three-quarter from the temple', -35.0)])
    k_view = [sc.src_key(inspect.getsource(f)) for f in (et.shade, et.render, Occluders, lash_hits)] + [et.AMBIENT, et.BG, tkey]      # (the texture too: a new iris re-renders the views)
    for nm in names:
        s = srcs[nm]; R = 1000 * math.tan(math.radians(max(s['alpha_deg'], 0.05)))
        lp = dict(dir=KEY.tolist(), dist=1000.0, half=[R, R], shape='disc', bar=0.0, L=1.0); lt = et.Light(lp)
        lp['L'] = float(target / lt.irradiance(np.array([[0, 0, 1.0]]))[0]); light = et.Light(lp)
        F = fields[nm]; scale = target / float(KEY[2])
        cm = dict(E=box3(F['iris_lit']) * scale, half=F['half'])
        tex_l = tex
        if a.relief:
            rk = [tkey, s['alpha_deg'], KEY.tolist(), iris_colour.RELIEF_MM, sc.src_key(inspect.getsource(iris_colour.relief))]
            rel = sc.cached(cache, 'relief-%s' % nm, rk, lambda: {'relief': iris_colour.relief(tex['height'], tex['half'], iris_colour.light_in_eye(KEY), s['alpha_deg'])})['relief']
            tex_l = dict(tex, relief=rel)
        for vn, yaw in vlist:
            r = sc.cached(cache, 'view-%s-%s' % (nm, vn.split()[0]), k_view + [E, lp, yaw, a.size, sc.arr_key(cm['E']), sc.arr_key(tex_l['relief']) if 'relief' in tex_l else 0],
                          lambda: et.render(E, light, tex_l, cm, yaw, a.size, 2, False, O, 17.0, (1.0, -0.5)), keep=2)
            img = et.to8(r['rgb'], exposure); tiles.append(img); labels.append('%s light (%.2g deg), %s' % (nm, s['alpha_deg'], vn))
            if vn == 'front':
                c = img[int(a.size * 9 / 34):int(a.size * 24 / 34), int(a.size * 8.5 / 34):int(a.size * 23.5 / 34)]
                tiles.append(np.asarray(Image.fromarray(c).resize((a.size, a.size), Image.BICUBIC))); labels.append('%s, front, close' % nm)
    # before: the creator's painted lid ramp on the same traced eye, softbox light without the field (E alone)
    F = fields[names[0]]; s = srcs[names[0]]; R = 1000 * math.tan(math.radians(s['alpha_deg']))
    lp = dict(dir=KEY.tolist(), dist=1000.0, half=[R, R], shape='disc', bar=0.0, L=1.0); lt = et.Light(lp); lp['L'] = float(target / lt.irradiance(np.array([[0, 0, 1.0]]))[0]); light = et.Light(lp)
    ax = (np.arange(F['res']) + 0.5) / F['res'] * 2 * F['half'] - F['half']; X, Y = np.meshgrid(ax, ax)
    ramp = 1 - 0.22 * et.sstep(0.55, 1.0, np.clip(Y, 0, None) / 4.0)
    scale = target / float(KEY[2])
    cm = dict(E=box3(F['iris_all']) * scale * ramp, half=F['half'])
    r = sc.cached(cache, 'view-before-front', k_view + [E, lp, 0.0, a.size, sc.arr_key(cm['E'])],
                  lambda: et.render(E, light, tex, cm, 0.0, a.size, 2, False, O, 17.0, (1.0, -0.5)), keep=2)
    img = et.to8(r['rgb'], exposure)
    c = img[int(a.size * 9 / 34):int(a.size * 24 / 34), int(a.size * 8.5 / 34):int(a.size * 23.5 / 34)]
    tiles = [np.asarray(Image.fromarray(c).resize((a.size, a.size), Image.BICUBIC))] + tiles; labels = ['BEFORE: %s light, the creator\'s painted ramp, no field' % names[0]] + labels
    _sheet(tiles, 3, labels, 'The iris lit by the solved eclipse field (clay skin, lashes as clay; same irradiance from every light, only its size differs)',
           os.path.join(a.out, 'eclipse-views.png'))


if __name__ == '__main__':
    main()
