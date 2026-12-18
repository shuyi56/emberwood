"""The eye as an optical system, ray traced: where a catchlight really comes from (study, 2026-12-18).

The Face Creator's eyeball is one opaque shell with the iris painted on the cornea's bulge and a white dot for the
catchlight. Here the same eye is built as the optics it is and traced with numpy, beside the creator's opaque shell
under the same light, so each missing effect can be seen and measured on its own:

  tear film      the first surface: a mirror of Fresnel reflectance (n 1.336), so the catchlight is the light's image
  cornea         a clear shell, front a conicoid (apex radius R, conic constant Q), back a sphere, n 1.376
  aqueous        the chamber behind it, n 1.336; the iris a recessed surface 3.6 mm behind the apex
  limbus         the white lapping over the cornea's edge, opaque to clear over LIMBUS_W
  caustic        the key's light refracted through the cornea onto the iris (a forward traced irradiance map)

Not in this round (each needs the lids' mesh): the tear meniscus, the caruncle and plica, lashes and lids in the
reflection, the lid's cast shadow, scatter in the white.

Frame: mm, the eyeball's centre at the origin, +z out along the eye's axis, +x to the viewer's right, +y up.

    python3 tools/solvers/face/eye_trace.py OUT [--cache DIR] [--quick] [--size 420]

Stages, each cached on its own inputs (tools/hair/stage_cache.py): the iris texture, the caustic per light, each view.
--quick draws the front view only. OUT gets the sheets and eye_trace.json (the gauges and the seconds per stage).

Sources for every number are in EYE and in docs/face/eye-catchlight-study.md.
"""
import argparse
import inspect
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'hair'))
sys.path.insert(0, os.path.join(ROOT, 'blender', 'face'))
import stage_cache as sc      # noqa: E402
import iris_tex               # noqa: E402

EYE = dict(
    globe_r=12.0, limbus_r=5.85,          # the creator's own (ORBIT_LIFE in tools/face-creator/main.js)
    cornea_R=7.8, cornea_Q=-0.25,         # apex radius 7.8 mm, eccentricity 0.5 so Q = -e^2 (Nishino and Nayar 2006, IJCV); Navarro's eye has 7.72 and -0.26
    back_R=6.5, cornea_t=0.55,            # posterior radius and central thickness (Escudero-Sanz and Navarro 1999)
    chamber=3.05,                         # anterior chamber depth, back of the cornea to the iris plane (Navarro)
    n_tear=1.336, n_cornea=1.376, n_aqueous=1.336,   # Navarro's indices; Berard et al. 2014 measured 1.362 to 1.381 for the cornea
    pupil_r=2.0, iris_root=6.2,           # blender/face/iris_tex.py's pupil and the texture's half-width
    limbus_w=1.0,                         # PROVISIONAL: the band over which the white laps onto the cornea (Berard 2014: "smoothly"; no width given)
    sclera=[0.80, 0.74, 0.68],            # PROVISIONAL: the white's albedo, scene linear (the creator's cream)
    tissue=[0.30, 0.22, 0.20],            # PROVISIONAL: the chamber's wall past the iris root
)
CURRENT = dict(EYE, cornea_Q=0.0, coat_n=1.5, glint=0.15)     # the creator's shell: a sphere cap, three.js's clearcoat (F0 0.04), the painted dot
LIGHTS = dict(
    # a window up and to the viewer's left (the creator's key is at -9, 12, 16), with a glazing cross so its image can be read
    window=dict(dir=[-0.45, 0.55, 0.70], dist=2000.0, half=[450.0, 600.0], shape='window', bar=35.0, L=1.0),
    # a small lamp at the same place giving the same light on the eye: its radiance is set from the window's below
    lamp=dict(dir=[-0.45, 0.55, 0.70], dist=1000.0, half=[60.0, 60.0], shape='disc', bar=0.0, L=None),
)
AMBIENT = 0.02                # the room, as a share of the window's radiance
BG = 0.012
VIEWS = [('front', 0.0), ('three-quarter', 35.0), ('side', 75.0)]
EXTENT = 9.0                  # half-width of a view, mm


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def geometry(E):
    zl = math.sqrt(E['globe_r'] ** 2 - E['limbus_r'] ** 2)
    R, Q, r2 = E['cornea_R'], E['cornea_Q'], E['limbus_r'] ** 2
    sag = r2 / R / (1 + math.sqrt(1 - (1 + Q) * r2 / R ** 2))
    za = zl + sag
    return dict(zl=zl, sag=sag, za=za, zb=za - E['cornea_t'], zi=za - E['cornea_t'] - E['chamber'])


def hit_conic(o, d, za, R, Q, rmax, eps=1e-6):
    """nearest hit with the cap x^2 + y^2 + (1+Q) w^2 - 2 R w = 0, w = za - z, inside radius rmax; inf where none"""
    w0 = za - o[:, 2]
    A = d[:, 0] ** 2 + d[:, 1] ** 2 + (1 + Q) * d[:, 2] ** 2
    B = 2 * (o[:, 0] * d[:, 0] + o[:, 1] * d[:, 1]) - 2 * (1 + Q) * w0 * d[:, 2] + 2 * R * d[:, 2]
    C = o[:, 0] ** 2 + o[:, 1] ** 2 + (1 + Q) * w0 ** 2 - 2 * R * w0
    disc = B * B - 4 * A * C
    ok = disc >= 0
    s = np.sqrt(np.where(ok, disc, 0))
    best = np.full(len(o), np.inf)
    for t in ((-B - s) / (2 * A), (-B + s) / (2 * A)):
        w = w0 - t * d[:, 2]
        x = o[:, 0] + t * d[:, 0]; y = o[:, 1] + t * d[:, 1]
        good = ok & (t > eps) & (w >= -1e-9) & (w <= R / (1 + Q)) & (x * x + y * y <= rmax * rmax) & (t < best)
        best = np.where(good, t, best)
    return best


def conic_normal(p, za, R, Q):
    w = za - p[:, 2]
    return unit(np.stack([p[:, 0], p[:, 1], R - (1 + Q) * w], 1))


def hit_sphere(o, d, r, eps=1e-6):
    b = np.einsum('ij,ij->i', o, d); c = np.einsum('ij,ij->i', o, o) - r * r
    disc = b * b - c
    t = -b - np.sqrt(np.where(disc >= 0, disc, 0))
    return np.where((disc >= 0) & (t > eps), t, np.inf)


def refract(d, n, eta):
    """d refracted at a surface of normal n (against d), eta = n1 / n2; the second value marks total reflection"""
    ci = -np.einsum('ij,ij->i', d, n)
    k = 1 - eta * eta * (1 - ci * ci)
    return eta * d + (eta * ci - np.sqrt(np.where(k > 0, k, 0)))[:, None] * n, k <= 0


def fresnel(ci, n1, n2):
    """unpolarised Fresnel reflectance at cos(incidence) ci"""
    ci = np.clip(ci, 0, 1)
    st2 = (n1 / n2) ** 2 * (1 - ci * ci)
    ct = np.sqrt(np.clip(1 - st2, 0, 1))
    rs = ((n1 * ci - n2 * ct) / (n1 * ci + n2 * ct + 1e-12)) ** 2
    rp = ((n1 * ct - n2 * ci) / (n1 * ct + n2 * ci + 1e-12)) ** 2
    return np.where(st2 >= 1, 1.0, 0.5 * (rs + rp))


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Light:
    def __init__(self, p):
        self.p = p; self.dir = unit(p['dir']); self.C = self.dir * p['dist']; self.nl = -self.dir
        self.a = unit(np.cross([0.0, 1.0, 0.0], self.dir)); self.b = np.cross(self.dir, self.a)
        self.ha, self.hb = p['half']; self.L = p['L']
        k = 24; u = (np.arange(k) + 0.5) / k * 2 - 1
        A, Bm = np.meshgrid(u * self.ha, u * self.hb)
        m = self.mask(A.ravel(), Bm.ravel())
        self.area = float(m.mean() * 4 * self.ha * self.hb)
        P = self.C + A.ravel()[:, None] * self.a + Bm.ravel()[:, None] * self.b
        P = P[m > 0]; dist = np.linalg.norm(P, axis=1)
        self.sdir = P / dist[:, None]      # the eye is 12 mm, the light metres away: one direction per sample for the whole eye
        self.sw = self.L * (-(self.sdir @ self.nl)) / dist ** 2 * self.area / len(P)
        self.omega = float(np.sum((-(self.sdir @ self.nl)) / dist ** 2) * self.area / len(P))

    def mask(self, a, b):
        if self.p['shape'] == 'disc':
            return (a * a + b * b <= self.ha ** 2).astype(float)
        bar = self.p['bar']
        return ((np.abs(a) <= self.ha) & (np.abs(b) <= self.hb) & (np.abs(a) > bar) & (np.abs(b) > bar)).astype(float)

    def radiance(self, o, d):
        """what a ray sees: the light where it meets it, the room elsewhere"""
        den = d @ self.nl
        t = ((self.C - o) @ self.nl) / np.where(np.abs(den) > 1e-12, den, 1e-12)
        q = o + t[:, None] * d - self.C
        m = self.mask(q @ self.a, q @ self.b) * ((t > 0) & (den < 0))
        return AMBIENT + self.L * m, m

    def irradiance(self, n):
        """on a surface of normal n anywhere on the eye, from the light alone"""
        out = np.empty(len(n))
        for i in range(0, len(n), 200000):
            out[i:i + 200000] = np.clip(n[i:i + 200000] @ self.sdir.T, 0, None) @ self.sw
        return out

    def sample(self, rng, n):
        """points on the lit part of the light, uniform in area"""
        out = np.empty((0, 3))
        while len(out) < n:
            a = rng.uniform(-self.ha, self.ha, 2 * n); b = rng.uniform(-self.hb, self.hb, 2 * n)
            k = self.mask(a, b) > 0
            out = np.concatenate([out, self.C + a[k][:, None] * self.a + b[k][:, None] * self.b])
        return out[:n]


def through_cornea(E, G, p, d, n1):
    """a ray entering the cornea at p (front normal n1): refracted twice and carried to the iris plane.
    Returns the point there, the transmitted share and where the ray was lost in the cornea's rim."""
    d1, tir = refract(d, n1, 1.0 / E['n_cornea'])
    T = 1 - fresnel(-np.einsum('ij,ij->i', d, n1), 1.0, E['n_cornea'])
    tb = hit_conic(p, d1, G['zb'], E['back_R'], 0.0, E['limbus_r'] + 0.6)
    lost = tir | ~np.isfinite(tb)
    tb = np.where(lost, 0, tb)
    p2 = p + tb[:, None] * d1
    n2 = conic_normal(p2, G['zb'], E['back_R'], 0.0)
    d2, tir2 = refract(d1, n2, E['n_cornea'] / E['n_aqueous'])
    T = T * (1 - fresnel(-np.einsum('ij,ij->i', d1, n2), E['n_cornea'], E['n_aqueous']))
    lost |= tir2 | (d2[:, 2] > -1e-6)
    ti = (G['zi'] - p2[:, 2]) / np.where(lost, -1, d2[:, 2])
    return p2 + ti[:, None] * d2, T, lost, p2


def limbus_clear(E, r):
    """how clear the cornea is at radius r: 1 inside, 0 at the limbus, where the white has lapped over it"""
    return 1 - sstep(E['limbus_r'] - E['limbus_w'], E['limbus_r'], r)


def caustic(E, light, n=6000000, res=220, seed=3, lids=None):
    """the light's irradiance on the iris plane through the cornea, traced forward from the light. Returns the map
    (res x res over +-iris_root), what the same iris would get with no cornea over it, and the flux check."""
    G = geometry(E); rng = np.random.default_rng(seed); half = E['iris_root'] + 0.2
    acc = np.zeros(res * res); f_in = f_out = 0.0
    for c0 in range(0, n, 1000000):
        m = min(1000000, n - c0)
        src = light.sample(rng, m)
        rr = E['limbus_r'] * np.sqrt(rng.uniform(0, 1, m)); ph = rng.uniform(0, 2 * math.pi, m)
        x, y = rr * np.cos(ph), rr * np.sin(ph)
        w = rr * rr / E['cornea_R'] / (1 + np.sqrt(1 - (1 + E['cornea_Q']) * rr * rr / E['cornea_R'] ** 2))
        p = np.stack([x, y, G['za'] - w], 1); n1 = conic_normal(p, G['za'], E['cornea_R'], E['cornea_Q'])
        v = p - src; dist = np.linalg.norm(v, axis=1); d = v / dist[:, None]
        cs = -np.einsum('ij,ij->i', d, n1); cl = d @ light.nl
        flux = light.L * np.clip(cs, 0, None) * np.clip(cl, 0, None) / dist ** 2 * (light.area * math.pi * E['limbus_r'] ** 2 / n1[:, 2]) / n
        flux = flux * limbus_clear(E, rr)
        ok = cs > 1e-6
        if lids is not None:      # (the lids stand in the light's way)
            ok &= ~np.isfinite(lids.march(p + 0.02 * n1, -d, 30.0))
        p3, T, lost, _ = through_cornea(E, G, p[ok], d[ok], n1[ok])
        fl = flux[ok] * T; f_in += float(flux[ok].sum())
        good = ~lost & (np.hypot(p3[:, 0], p3[:, 1]) < half)
        i = np.clip(((p3[good, 0] + half) / (2 * half) * res).astype(int), 0, res - 1)
        j = np.clip(((p3[good, 1] + half) / (2 * half) * res).astype(int), 0, res - 1)
        acc += np.bincount(j * res + i, weights=fl[good], minlength=res * res); f_out += float(fl[good].sum())
    Emap = (acc / (2 * half / res) ** 2).reshape(res, res)
    k = np.array([1, 4, 6, 4, 1.0]); k /= k.sum()      # a 5 tap blur over the photon noise (0.29 mm)
    for ax in (0, 1):
        Emap = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 2, mode='edge'), k, 'valid'), ax, Emap)
    bare = float(light.irradiance(np.array([[0.0, 0.0, 1.0]]))[0])
    return dict(E=Emap, half=half, bare=bare, flux_in=f_in, flux_on_iris=f_out)


def lookup(img, half, x, y):
    n = img.shape[0]
    i = np.clip(np.rint((x + half) / (2 * half) * (n - 1)).astype(int), 0, n - 1)
    j = np.clip(np.rint((y + half) / (2 * half) * (n - 1)).astype(int), 0, n - 1)
    return img[j, i]


def shade(E, light, tex, cmap, o, d, opaque, lids=None):
    """radiance along each ray. opaque: the creator's shell (iris painted on the bulge, a coat, the painted dot).
    Returns rgb, the mirror's share of it, and what each ray ended on (0 nothing, 1 white, 2 iris, 3 pupil, 4 rim)."""
    G = geometry(E); N = len(o)
    rgb = np.full((N, 3), BG); refl = np.zeros(N); kind = np.zeros(N, int)
    ts = hit_sphere(o, d, E['globe_r'])
    ts = np.where((o[:, 2] + np.where(np.isfinite(ts), ts, 0) * d[:, 2]) <= G['zl'] + 1e-6, ts, np.inf)
    tc = hit_conic(o, d, G['za'], E['cornea_R'], E['cornea_Q'], E['limbus_r'])
    white = np.array(E['sclera']); ts0, tc0, tl = ts, tc, np.full(N, np.inf)
    if lids is not None:
        shadow_dirs = light.sdir[np.linspace(0, len(light.sdir) - 1, 3 if light.p['shape'] == 'window' else 1).astype(int)]

        def skin(p):      # the lids' own light: matt skin, no shadow of its own, no scatter (clay)
            n = lids.normal(p)
            if hasattr(lids, 'albedo'): return lids.albedo(p) * ((light.irradiance(n) + math.pi * AMBIENT) / math.pi)[:, None]
            mat = lids.solid(p - 0.03 * n)[1]
            alb = np.array([lids.P['skin'], lids.P['skin'], lids.P['margin'], lids.P['caruncle'], lids.P.get('conj', lids.P['caruncle'])])[mat]
            return alb * ((light.irradiance(n) + math.pi * AMBIENT) / math.pi)[:, None]
        tl = lids.march(o, d, np.minimum(ts, tc))
        k = np.where(np.isfinite(tl))[0]
        if len(k):
            rgb[k] = skin(o[k] + tl[k][:, None] * d[k]); kind[k] = 5
            ts = np.where(np.isfinite(tl), np.inf, ts); tc = np.where(np.isfinite(tl), np.inf, tc)

    def surface(idx, p, n, albedo, n_film):
        ci = -np.einsum('ij,ij->i', d[idx], n)
        F = fresnel(ci, 1.0, n_film)
        rd = d[idx] + 2 * ci[:, None] * n
        Lr, m = light.radiance(p, rd); vis = 1.0
        if lids is not None:
            q0 = p + 0.02 * n
            vis = np.mean([~np.isfinite(lids.march(q0, np.broadcast_to(sd, q0.shape), 30.0, 0.15)) for sd in shadow_dirs], 0)      # the lids' shadow
            tr = lids.march(q0, rd, 40.0, 0.15); h = np.isfinite(tr)      # the lids in the mirror
            if h.any(): Lr = Lr.copy(); Lr[h] = skin(q0[h] + tr[h][:, None] * rd[h]).mean(1)
        Ed = light.irradiance(n) * vis + math.pi * AMBIENT
        return albedo * (Ed / math.pi)[:, None] * (1 - F)[:, None], F * Lr, F

    s = np.where(np.isfinite(ts) & (ts < tc))[0]
    if len(s):
        p = o[s] + ts[s][:, None] * d[s]
        ns = p / E['globe_r']; alb = white[None]
        if hasattr(lids, 'plica'):      # the plica: a tinted sheet on the white, its edge faded (eye_face.Corner)
            w = lids.plica(p) * lids.C['plica_tint']; alb = white[None] * (1 - w)[:, None] + np.array(lids.P['conj'])[None] * w[:, None]; ns = lids.plica_normal(p, ns)
        dif, mir, _ = surface(s, p, ns, alb, E['n_tear'])
        rgb[s] = dif + mir[:, None]; refl[s] = mir; kind[s] = 1
    c = np.where(np.isfinite(tc) & (tc <= ts))[0]
    if len(c):
        p = o[c] + tc[c][:, None] * d[c]; n1 = conic_normal(p, G['za'], E['cornea_R'], E['cornea_Q']); r = np.hypot(p[:, 0], p[:, 1])
        if opaque:
            alb = lookup(tex['albedo'], tex['half'], p[:, 0], p[:, 1])
            gx, gy, gr = -0.38 * E['limbus_r'], 0.42 * E['limbus_r'], 0.13 * E['limbus_r']      # paintEye's dot
            g = E['glint'] * 0.95 * (1 - sstep(0.45 * gr, gr, np.hypot(p[:, 0] - gx, p[:, 1] - gy)))
            alb = alb * (1 - g)[:, None] + g[:, None]
            alb = np.where((r < E['limbus_r'] - 0.02)[:, None], alb, white[None])
            dif, mir, _ = surface(c, p, n1, alb, E['coat_n'])
            rgb[c] = dif + mir[:, None]; refl[c] = mir
            kind[c] = np.where(r < E['pupil_r'], 3, np.where(r < E['limbus_r'], 2, 1))
        else:
            dif, mir, F = surface(c, p, n1, white[None], E['n_tear'])
            p3, T, lost, _ = through_cornea(E, G, p, d[c], n1)
            r3 = np.hypot(p3[:, 0], p3[:, 1]); rim = lost | (r3 >= E['iris_root'])
            Ek = lookup(cmap['E'], cmap['half'], p3[:, 0], p3[:, 1])
            if 'relief' in tex: Ek = Ek * lookup(tex['relief'], tex['half'], p3[:, 0], p3[:, 1])      # the iris relief's own light and shadow (iris_colour.relief)
            Ei = Ek + math.pi * AMBIENT
            inner = lookup(tex['albedo'], tex['half'], p3[:, 0], p3[:, 1]) * (Ei / math.pi)[:, None]
            wall = np.array(E['tissue'])[None] * (0.6 * (light.irradiance(n1) + math.pi * AMBIENT) / math.pi)[:, None]
            inner = np.where(rim[:, None], wall, inner) * T[:, None]
            clear = limbus_clear(E, r)[:, None]
            rgb[c] = clear * inner + (1 - clear) * dif + mir[:, None]; refl[c] = mir
            kind[c] = np.where(rim, 4, np.where(r3 < E['pupil_r'], 3, 2))
    if hasattr(lids, 'tear'):      # the tear ribbon where skin meets eye: a clear fillet that mirrors the light (eye_face.Corner.tear)
        def eye_d(q):
            zp = G['za'] - q[:, 2]; r2 = q[:, 0] ** 2 + q[:, 1] ** 2; R, Q = E['cornea_R'], E['cornea_Q']
            f = r2 - 2 * R * zp + (1 + Q) * zp * zp; dc = f / (2 * np.sqrt(r2 + (R - (1 + Q) * zp) ** 2))
            return np.minimum(np.linalg.norm(q, axis=1) - E['globe_r'], np.where((q[:, 2] > G['zl'] - 0.05) & (r2 < (E['limbus_r'] + 0.4) ** 2), dc, 9.0))
        km = max(lids.C['tear_lo'], lids.C['tear_up'], lids.C['tear_lake']); th = np.where(np.isfinite(tl), tl, np.minimum(ts0, tc0))
        j = np.where(np.isfinite(th))[0]; ph = o[j] + th[j][:, None] * d[j]
        j = j[(np.abs(eye_d(ph)) < km) & (lids.value(ph) < km)]
        if len(j):
            st = 0.02; n = int(2.5 * km / st); t = th[j] - n * st; prev = t.copy(); got = np.zeros(len(j), bool)
            for _ in range(n):
                q = o[j] + t[:, None] * d[j]; ins = (lids.tear(q, eye_d(q)) < 0) & ~got
                got |= ins; prev = np.where(got, prev, t); t = np.where(got, t, t + st)
            j, t = j[got], prev[got] + 0.5 * st
            q = o[j] + t[:, None] * d[j]; hh = 0.08
            g = np.stack([lids.tear(q + hh * e, eye_d(q + hh * e), True) - lids.tear(q - hh * e, eye_d(q - hh * e), True) for e in np.eye(3)], 1); nt = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
            thick = th[j] - t; keep = thick > 0.03; j, q, nt = j[keep], q[keep], nt[keep]
            if len(j):
                ci = np.clip(-np.einsum('ij,ij->i', d[j], nt), 0, 1); F = fresnel(ci, 1.0, E['n_tear']); rd = d[j] + 2 * ci[:, None] * nt
                Lr, _ = light.radiance(q, rd); q0 = q + 0.05 * nt; tr = lids.march(q0, rd, 40.0, 0.15); h = np.isfinite(tr)
                if h.any(): Lr = Lr.copy(); Lr[h] = skin(q0[h] + tr[h][:, None] * rd[h]).mean(1)
                rgb[j] = rgb[j] * (1 - F)[:, None] + (F * Lr)[:, None]; refl[j] = F * Lr; kind[j] = 6
    return rgb, refl, kind


def render(E, light, tex, cmap, yaw, size, ss, opaque, lids=None, extent=EXTENT, centre=(0.0, 0.0)):
    th = math.radians(yaw); V = np.array([math.sin(th), 0, math.cos(th)]); Rt = np.array([math.cos(th), 0, -math.sin(th)])
    n = size * ss; u = ((np.arange(n) + 0.5) / n * 2 - 1) * extent
    X, Y = np.meshgrid(u + centre[0], -u + centre[1])
    o = X.ravel()[:, None] * Rt + Y.ravel()[:, None] * np.array([0, 1.0, 0]) + 60 * V + np.array([0, 0, geometry(E)['zl']])      # (the view centred on the limbus plane's middle)
    d = np.broadcast_to(-V, o.shape).copy()
    rgb = np.empty((n * n, 3)); refl = np.empty(n * n); kind = np.empty(n * n, int)
    for i in range(0, n * n, 400000):
        rgb[i:i + 400000], refl[i:i + 400000], kind[i:i + 400000] = shade(E, light, tex, cmap, o[i:i + 400000], d[i:i + 400000], opaque, lids)
    down = lambda a: a.reshape(size, ss, size, ss, -1).mean((1, 3))
    return dict(rgb=down(rgb).astype(np.float32), refl=down(refl)[..., 0].astype(np.float32), kind=kind.reshape(n, n)[ss // 2::ss, ss // 2::ss].astype(np.uint8))


def to8(lin, exposure):
    x = np.clip(lin * exposure, 0, 1)
    return (np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055) * 255 + 0.5).astype(np.uint8)


def font(s):
    try:
        return ImageFont.load_default(size=s)
    except TypeError:
        return ImageFont.load_default()


def sheet(tiles, cols, labels, title, path, scale=1):
    h, w = tiles[0].shape[:2]; rows = (len(tiles) + cols - 1) // cols
    im = Image.new('RGB', (cols * w * scale, rows * h * scale + 34), (16, 16, 16)); dr = ImageDraw.Draw(im)
    dr.text((8, 6), title, fill=(235, 235, 235), font=font(18))
    for k, t in enumerate(tiles):
        ti = Image.fromarray(t); ti = ti.resize((w * scale, h * scale), Image.NEAREST) if scale > 1 else ti
        x, y = (k % cols) * w * scale, (k // cols) * h * scale + 34
        im.paste(ti, (x, y)); dr.rectangle([x, y, x + w * scale - 1, y + 24], fill=(16, 16, 16)); dr.text((x + 8, y + 4), labels[k], fill=(255, 220, 120), font=font(15))
    im.save(path)


def catchlight_gauge(E, light, r):
    """the catchlight in the front view against the light's image in a spherical mirror of the apex radius: each point of
    the light shows where the surface's normal halves the angle between it and the eye"""
    size = r['refl'].shape[0]; mm = 2 * EXTENT / size
    on = np.where(r['kind'] > 1, r['refl'], 0); m = on > 0.5 * on.max()
    ys, xs = np.nonzero(m)
    hv = unit(light.dir + np.array([0, 0, 1.0]))
    spot = lambda u, v: (E['cornea_R'] * unit(unit(light.C + u * light.a + v * light.b) + np.array([0, 0, 1.0])))[:2]      # (a point of the light, mirrored in a sphere of the apex radius)
    cx, cy = (xs.mean() + 0.5) * mm - EXTENT, EXTENT - (ys.mean() + 0.5) * mm
    return dict(
        width_mm=float((np.ptp(xs) + 1) * mm), height_mm=float((np.ptp(ys) + 1) * mm),
        mirror_width_mm=float(np.linalg.norm(spot(light.ha, 0) - spot(-light.ha, 0))), mirror_height_mm=float(np.linalg.norm(spot(0, light.hb) - spot(0, -light.hb))),
        centre_mm=[float(cx), float(cy)], mirror_centre_mm=[float(E['cornea_R'] * hv[0]), float(E['cornea_R'] * hv[1])],
        centre_in_iris_radii=float(math.hypot(cx, cy) / E['limbus_r']),
        clock=float((90 - math.degrees(math.atan2(cy, cx))) % 360 / 30),
        share_of_iris_width=float((np.ptp(xs) + 1) * mm / (2 * E['limbus_r'])),
        peak=float(on.max()), iris_lit=float(np.median(r['rgb'][..., 1][(r['kind'] == 2) & ~m])),
        white_lit=float(np.median(r['rgb'][..., 1][(r['kind'] == 1) & (r['refl'] < 0.3 * AMBIENT)])) if np.any(r['kind'] == 1) else None)


def pupil_gauge(r, yaw, E, G):
    """where the pupil shows in a view, against where the unrefracted pupil and the painted one would"""
    size = r['kind'].shape[0]; mm = 2 * EXTENT / size
    ys, xs = np.nonzero(r['kind'] == 3)
    if not len(xs): return None
    th = math.radians(yaw); c0 = G['zl'] * math.sin(th)      # (image x of a point on the axis at depth z is (zl - z) sin(yaw) here)
    return dict(centre_x_mm=float((xs.mean() + 0.5) * mm - EXTENT), width_mm=float((np.ptp(xs) + 1) * mm), height_mm=float((np.ptp(ys) + 1) * mm),
                bare_centre_x_mm=c0 - G['zi'] * math.sin(th), painted_centre_x_mm=c0 - G['za'] * math.sin(th), bare_width_mm=2 * E['pupil_r'] * math.cos(th))


def section_sheet(E, C, path, light):
    """the section through the eye's axis: the creator's shell, the conicoid cornea, the chamber and the iris, and a fan
    of the key's rays (in the section's plane, 40 degrees off the axis) through the cornea to the iris"""
    G, Gc = geometry(E), geometry(C); s = 60; x0, x1, z0, z1 = -8.5, 8.5, 7.5, 14.6
    W, H = int((x1 - x0) * s), int((z1 - z0) * s) + 66
    im = Image.new('RGB', (W, H), (250, 250, 248)); dr = ImageDraw.Draw(im)
    P = lambda x, z: ((x - x0) * s, (z1 - z) * s + 40)
    xs = np.linspace(-E['limbus_r'], E['limbus_r'], 400)
    sag = lambda x, R, Q: x * x / R / (1 + np.sqrt(1 - (1 + Q) * x * x / R ** 2))
    for a in (np.linspace(x0, -E['limbus_r'], 200), np.linspace(E['limbus_r'], x1, 200)):
        dr.line([P(x, math.sqrt(E['globe_r'] ** 2 - x * x)) for x in a], fill=(120, 120, 120), width=3)
    dr.line([P(x, Gc['za'] - sag(x, C['cornea_R'], 0.0)) for x in xs], fill=(220, 60, 50), width=2)
    dr.line([P(x, G['za'] - sag(x, E['cornea_R'], E['cornea_Q'])) for x in xs], fill=(30, 90, 200), width=3)
    xb = np.linspace(-E['limbus_r'], E['limbus_r'], 400)
    dr.line([P(x, G['zb'] - sag(x, E['back_R'], 0.0)) for x in xb], fill=(90, 150, 230), width=2)
    for a, b in ((-E['iris_root'], -E['pupil_r']), (E['pupil_r'], E['iris_root'])):
        dr.line([P(a, G['zi']), P(b, G['zi'])], fill=(110, 70, 160), width=5)
    th = math.radians(40); d0 = np.array([math.sin(th), 0, -math.cos(th)])
    for x in np.linspace(-5.2, 6.4, 13):
        o = np.array([[x, 0, G['zl']]]) - 30 * d0; d = d0[None]
        t = hit_conic(o, d, G['za'], E['cornea_R'], E['cornea_Q'], E['limbus_r'])
        if not np.isfinite(t[0]): continue
        p = o + t[:, None] * d; n1 = conic_normal(p, G['za'], E['cornea_R'], E['cornea_Q'])
        p3, T, lost, p2 = through_cornea(E, G, p, d, n1)
        a = p[0] - 2.2 * d0
        dr.line([P(a[0], a[2]), P(p[0, 0], p[0, 2])], fill=(230, 160, 20), width=1)
        if lost[0]: continue
        dr.line([P(p[0, 0], p[0, 2]), P(p2[0, 0], p2[0, 2]), P(p3[0, 0], p3[0, 2])], fill=(230, 160, 20), width=2)
        q = p[0] + d0 * (G['zi'] - p[0, 2]) / d0[2]      # where the ray would land with no cornea
        dr.line([P(p[0, 0], p[0, 2]), P(q[0], q[2])], fill=(200, 200, 200), width=1)
    dr.text((8, 6), 'Section through the eye axis (60 px per mm). Red: the creator\'s sphere cap. Blue: conicoid cornea, front and back. '
            'Violet: iris.', fill=(20, 20, 20), font=font(14))
    dr.text((8, H - 22), 'Orange: light 40 degrees off the axis, refracted to the iris. Grey: the same rays with no cornea.', fill=(20, 20, 20), font=font(14))
    dr.text((8, 24), 'apex: creator %.2f mm, conicoid %.2f mm ahead of the centre; iris %.2f mm behind the apex; limbus at %.2f' % (Gc['za'], G['za'], G['za'] - G['zi'], G['zl']), fill=(20, 20, 20), font=font(14))
    im.save(path)


def paraxial_check(E):
    """the tracer against the thick lens: a ray 0.2 mm off the axis must cross it at the cornea's back focus"""
    G = geometry(E); o = np.array([[0.2, 0, 60.0]]); d = np.array([[0, 0, -1.0]])
    t = hit_conic(o, d, G['za'], E['cornea_R'], E['cornea_Q'], E['limbus_r']); p = o + t[:, None] * d
    n1 = conic_normal(p, G['za'], E['cornea_R'], E['cornea_Q'])
    d1, _ = refract(d, n1, 1 / E['n_cornea']); tb = hit_conic(p, d1, G['zb'], E['back_R'], 0.0, 7); p2 = p + tb[:, None] * d1
    d2, _ = refract(d1, conic_normal(p2, G['zb'], E['back_R'], 0.0), E['n_cornea'] / E['n_aqueous'])
    traced = float(G['zb'] - (p2[0, 2] - p2[0, 0] / d2[0, 0] * d2[0, 2]))
    P1 = (E['n_cornea'] - 1) / E['cornea_R'] * 1000; P2 = (E['n_aqueous'] - E['n_cornea']) / E['back_R'] * 1000
    P = P1 + P2 - E['cornea_t'] / 1000 / E['n_cornea'] * P1 * P2
    bfl = E['n_aqueous'] / P * 1000 * (1 - E['cornea_t'] / 1000 / E['n_cornea'] * P1)
    return dict(power_D=P, back_focus_traced_mm=traced, back_focus_thick_lens_mm=bfl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--cache', default=None); ap.add_argument('--quick', action='store_true'); ap.add_argument('--lashes', action='store_true', help='with --face --corner: eyelashes and brow hairs drawn over the views (eye_lashes.py)')
    ap.add_argument('--size', type=int, default=420); ap.add_argument('--ss', type=int, default=3)
    ap.add_argument('--face', default=None, help='the eye in the creator\'s own face (eye_face.py, a dump-geo.cjs geo.json): its own sheet, catchlight-face.png')
    ap.add_argument('--corner', action='store_true', help='with --face: the inner corner\'s caruncle and plica set into the head\'s pocket (eye_face.Corner): catchlight-corner.png')
    ap.add_argument('--colour', default=None, help='an iris_colour preset (blue, hazel, brown, dark, ...): the iris from its pigment populations, its relief lit by the window, in place of the creator\'s violet texture')
    ap.add_argument('--loft', action='store_true', help='with --face: the lids rebuilt through the landmarks and lofted into the face (eye_face.Loft): catchlight-loft.png')
    ap.add_argument('--lids', action='store_true', help='the eye in its lids (eye_lids.py): its own sheet, catchlight-lids.png')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'cache'); t0 = time.time()
    src = lambda *fs: [sc.src_key(inspect.getsource(f)) for f in fs]
    phys = src(geometry, hit_conic, conic_normal, hit_sphere, refract, fresnel, sstep, Light, through_cornea, limbus_clear)
    k_caustic = phys + src(caustic); k_view = k_caustic + src(lookup, shade, render) + [AMBIENT, BG, EXTENT, a.colour]      # (the iris preset: a view drawn with one iris is not another's)
    tex = sc.cached(cache, 'iris', [iris_tex.key({'size': 768})], lambda: {k: v for k, v in iris_tex.build({'size': 768}).items() if k in ('albedo', 'half')})
    if a.colour:      # the pigment-population iris (iris_colour.py) and its relief lit by the window, as iris_eclipse.py --colour --relief
        import iris_colour
        tkey = iris_colour.key(a.colour, {'size': 768}); tc = sc.cached(cache, 'iris-' + a.colour, [tkey], lambda: iris_colour.build(a.colour, {'size': 768}))
        Lw = LIGHTS['window']; Lin = iris_colour.light_in_eye(Lw['dir']); alpha = math.degrees(math.atan(max(Lw['half']) / Lw['dist']))
        rk = [tkey, alpha, Lin.tolist(), iris_colour.RELIEF_MM, sc.src_key(inspect.getsource(iris_colour.relief))]
        rel = sc.cached(cache, 'relief-window-' + a.colour, rk, lambda: {'relief': iris_colour.relief(tc['height'], tc['half'], Lin, alpha)})['relief']
        tex = dict(albedo=tc['albedo'], half=tc['half'], relief=rel)
    win = Light(LIGHTS['window']); lamp_p = dict(LIGHTS['lamp']); lamp_p['L'] = 1.0; lamp_p['L'] = win.irradiance(np.array([[0, 0, 1.0]]))[0] / Light(lamp_p).irradiance(np.array([[0, 0, 1.0]]))[0]
    lights = dict(window=win, lamp=Light(lamp_p))
    rep = dict(geometry=geometry(EYE), creator_geometry=geometry(CURRENT), paraxial=paraxial_check(EYE), lights={}, catchlight={}, pupil={}, caustic={})
    views = VIEWS[:1] if a.quick else VIEWS
    exposure = 0.8 / (max(EYE['sclera']) * (win.irradiance(np.array([[0, 0, 1.0]]))[0] + math.pi * AMBIENT) / math.pi)
    tiles, labels, close, clabels, ctiles = [], [], [], [], []
    for ln, light in lights.items():
        rep['lights'][ln] = dict(solid_angle_sr=light.omega, radiance=float(light.L), irradiance_on_axis=float(light.irradiance(np.array([[0, 0, 1.0]]))[0]))
        cm = sc.cached(cache, 'caustic-' + ln, [k_caustic, EYE, light.p, float(light.L)], lambda: caustic(EYE, light), keep=4)
        g = cm['E'] / cm['bare']; ax = np.linspace(-cm['half'], cm['half'], g.shape[0]); X, Y = np.meshgrid(ax, ax); rr = np.hypot(X, Y)
        ring = (rr > EYE['pupil_r']) & (rr < EYE['limbus_r'] - 0.3); side = X * light.dir[0] + Y * light.dir[1]
        rep['caustic'][ln] = dict(gain_mean=float(g[ring].mean()), gain_toward_light=float(g[ring & (side > 2.5)].mean()), gain_away_from_light=float(g[ring & (side < -2.5)].mean()),
                                  gain_max=float(g[ring].max()), gain_min=float(g[ring].min()), share_of_entering_flux_on_iris_plane=cm['flux_on_iris'] / cm['flux_in'])
        heat = np.clip(g / 2.0, 0, 1); hm = np.stack([heat, heat * 0.8, 1 - heat], -1) * (rr < cm['half'])[..., None]
        ctiles.append(np.asarray(Image.fromarray((hm[::-1] * 255).astype(np.uint8)).resize((440, 440), Image.BILINEAR))); clabels.append('%s: light on the iris / light with no cornea (blue 0, yellow 2)' % ln)
        for model, Em, opaque in (('creator shell', CURRENT, True), ('ray traced', EYE, False)):
            for vn, yaw in views:
                r = sc.cached(cache, 'view-%s-%s-%s' % (ln, 'shell' if opaque else 'traced', vn), [k_view, EYE, Em, light.p, float(light.L), yaw, a.size, a.ss, opaque],
                              lambda: render(Em, light, tex, cm, yaw, a.size, a.ss, opaque), keep=2)
                tiles.append(to8(r['rgb'], exposure)); labels.append('%s, %s, %s' % (ln, model, vn))
                if vn == 'front':
                    rep['catchlight'][ln + ' / ' + model] = catchlight_gauge(Em, light, r)
                    k = int(a.size * (1 - 6.4 / EXTENT) / 2); close.append(to8(r['rgb'], exposure)[k:a.size - k, k:a.size - k]); clabels2 = '%s, %s' % (ln, model); labels_close.append(clabels2)
                if not opaque: rep['pupil'][ln + ' / ' + vn] = pupil_gauge(r, yaw, EYE, geometry(EYE))
    if a.lids:
        import eye_lids
        L = eye_lids.Lids(EYE, geometry(EYE)); k_lid = src(eye_lids.Lids, eye_lids.sstep) + [L.P, eye_lids.RB]
        rep['lids'] = L.gauges(); L.section_sheet(os.path.join(a.out, 'lid-sections.png')); lt, ll = [], []
        for ln, vn, yaw in [('window', 'front', 0.0)] + ([] if a.quick else [('window', 'three-quarter from the temple', -35.0), ('window', 'side from the temple', -75.0), ('lamp', 'front', 0.0)]):
            light = lights[ln]
            cm = sc.cached(cache, 'caustic-lids-' + ln, [k_caustic, k_lid, EYE, light.p, float(light.L)], lambda: caustic(EYE, light, n=2000000, lids=L), keep=4)
            bare = sc.cached(cache, 'caustic-' + ln, [k_caustic, EYE, light.p, float(light.L)], lambda: caustic(EYE, light), keep=4)
            rep['lids']['light_reaching_iris_share / ' + ln] = cm['flux_on_iris'] / bare['flux_on_iris']
            r = sc.cached(cache, 'lidview-%s-%s' % (ln, vn.split()[0]), [k_view, k_lid, EYE, light.p, float(light.L), yaw, 560, 2],
                          lambda: render(EYE, light, tex, cm, yaw, 560, 2, False, L, 17.0, (1.0, -0.5)), keep=2)
            lt.append(to8(r['rgb'], exposure)); ll.append('%s, %s' % (ln, vn))
            if vn == 'front':
                c = to8(r['rgb'], exposure)[int(560 * (17.5 - 8.5) / 34):int(560 * (17.5 + 6.5) / 34), int(560 * (16 - 7.5) / 34):int(560 * (16 + 7.5) / 34)]
                lt.append(np.asarray(Image.fromarray(c).resize((560, 560), Image.BICUBIC))); ll.append('%s, front, close' % ln)
        sheet(lt, 2 if a.quick else 3, ll, 'Eye catchlight study, round 2: the traced eye in lids solved on the ball (skin as clay)', os.path.join(a.out, 'catchlight-lids.png'))
    if a.face:
        import eye_face
        tag = 'loft' if a.loft else 'corner' if a.corner else 'face'
        Fc = eye_face.Loft(a.face, EYE, geometry(EYE), cache) if a.loft else eye_face.Corner(a.face, EYE, cache) if a.corner else eye_face.Face(a.face, cache)
        rep['face'] = Fc.gauges(EYE, geometry(EYE)); Fc.section_sheet(EYE, geometry(EYE), os.path.join(a.out, tag + '-sections.png')); ft, fl = [], []
        shots = [('window', 'front', 0.0, 17.0, (1.0, -0.5))] + ([('window', 'inner corner, close', 0.0, 4.5, (10.3, -2.2)), ('window', 'lower lid, close', 0.0, 4.5, (1.0, -5.2))] if a.corner else []) + ([] if a.quick else [
            ('window', 'front, wide', 0.0, 27.0, (3.0, 1.0)), ('window', 'three-quarter from the temple', -35.0, 17.0, (1.0, -0.5)),
            ('window', 'side from the temple', -75.0, 17.0, (1.0, -0.5)), ('lamp', 'front', 0.0, 17.0, (1.0, -0.5))])
        H = None
        if a.lashes:
            import eye_lashes
            H = eye_lashes.build(Fc, EYE, Fc.parts['tip'][0] + 1.0 if a.corner else 15.2, cache); rep['hairs'] = H['gauges']
            shots = shots[:1] + [('window', 'upper lashes, close', 0.0, 6.0, (-1.0, 4.5)), ('window', 'lashes from the side', -75.0, 9.0, (0.0, 0.0))] + shots[1:]
        for ln, vn, yaw, ext, ctr in shots:
            light = lights[ln]
            cm = sc.cached(cache, 'caustic-' + tag + '-' + ln, [k_caustic, Fc.key, EYE, light.p, float(light.L)], lambda: caustic(EYE, light, n=2000000, lids=Fc), keep=4)
            bare = sc.cached(cache, 'caustic-' + ln, [k_caustic, EYE, light.p, float(light.L)], lambda: caustic(EYE, light), keep=4)
            rep['face']['light_reaching_iris_share / ' + ln] = cm['flux_on_iris'] / bare['flux_on_iris']
            r = sc.cached(cache, tag + 'view-%s-%s' % (ln, vn.replace(',', '').replace(' ', '-')), [k_view, Fc.key, EYE, light.p, float(light.L), yaw, 560, 2, ext, ctr],
                          lambda: render(EYE, light, tex, cm, yaw, 560, 2, False, Fc, ext, ctr), keep=2)
            im8 = to8(r['rgb'], exposure)
            if H is not None: im8 = eye_lashes.draw(im8, H, Fc, EYE, geometry(EYE)['zl'], yaw, ext, ctr, light.dir, cache=cache, tag=vn.replace(',', '').replace(' ', '-'))
            ft.append(im8); fl.append('%s, %s' % (ln, vn))
            if vn == 'front':
                c = im8[int(560 * (17.5 - 8.5) / 34):int(560 * (17.5 + 6.5) / 34), int(560 * (16 - 7.5) / 34):int(560 * (16 + 7.5) / 34)]
                ft.insert(len(ft) - 1 if ln == 'lamp' else len(ft), np.asarray(Image.fromarray(c).resize((560, 560), Image.BICUBIC))) if ln == 'window' else None
                if ln == 'window': fl.append('window, front, close')
        sheet(ft, 2 if a.quick else 3, fl, 'Eye catchlight study, round 3: the traced eye in the Face Creator\'s own face' + (', lids rebuilt through the landmarks' if a.loft else ', caruncle and plica set in the corner' if a.corner else '') + ' (skin as clay)', os.path.join(a.out, 'catchlight-%s%s.png' % (tag, '-lashes' if a.lashes else '')))
    sheet(tiles, len(views), labels, 'Eye catchlight study: the creator\'s opaque shell against the ray traced eye, same light and exposure', os.path.join(a.out, 'catchlight-compare.png'))
    sheet(close, 2, labels_close, 'Front, close on the iris (2x)', os.path.join(a.out, 'catchlight-closeup.png'), scale=2)
    sheet(ctiles, 2, clabels, 'The caustic: the key\'s light on the iris through the cornea', os.path.join(a.out, 'iris-caustic.png'))
    section_sheet(EYE, CURRENT, os.path.join(a.out, 'cornea-section.png'), win)
    rep['seconds'] = dict(sc.report(), total='%.1f s' % (time.time() - t0))
    json.dump(rep, open(os.path.join(a.out, 'eye_trace.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


labels_close = []
if __name__ == '__main__':
    main()
