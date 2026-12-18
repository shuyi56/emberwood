"""Iris generator: the iris's colour and its light under the lid, from the eclipse study's parameters (2026-12-18).

John: "New eye still wip, create an iris gen". A generator that makes the lit iris from a few numbers, without the eye
being built: the albedo from blender/face/iris_tex.py (its seeded noise layers) times the light the eclipse study
solved (docs/face/iris-eclipse-study.md, section 5):

    L = albedo x ( E(p) x V(p) + fill )
    V = F_u( (y_e(x) - y) / w(x) ) x T_lash(p)            closed form, for a light of a few degrees
    V = the solved field, blended over the light's size    table form, for any size (a window or softbox too)

    E        the cornea's gain on the iris for the key (the point light's solve, no occluders)
    F_u      the eclipse obscuration law of a limb-darkened disc (iris_eclipse.F_disc)
    y_e(x)   the lid's hard shadow line on the iris (a parabola through the solved edge at x -2.5, 0, +2.5 mm)
    w(x)     the penumbra's half-width, a x W(x), W the solved width per radian of light (a parabola too)
    T_lash   the lash band under the lid's edge: mean tau, streaks of contrast c along the key's direction
    fill     the room's light, which the lid hardly blocks (the reference photo asks 0.21 to 0.24 of the key)

    python3 tools/solvers/face/iris_gen.py OUT [--params FILE.json] [--table FILE.npz] [--beams CACHE_DIR]

--beams builds the table from iris_eclipse.py's cached beams (once; the table is small and is kept with the output).
--params overrides PARAMS (any key; "tex" overrides iris_tex.P, e.g. {"seed": 3}). Writes the generated irises, the
check against the solved field (iris_gen.json) and the sheet (iris-gen.png).
"""
import argparse
import glob
import json
import math
import os
import pickle
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import iris_eclipse as ie     # noqa: E402
et = ie.et; iris_tex = ie.iris_tex; sc = ie.sc

PARAMS = dict(
    alpha_deg=3.43, u=0.0,                      # the key's angular radius and limb darkening (iris_eclipse.SOURCES)
    edge_x=[-2.5, 0.0, 2.5],                    # where the edge and width are given across the iris, mm
    edge_y=[2.32, 2.12, 1.54],                  # the lid's hard shadow line, mm above the pupil (the lamp's fits; the point light's step agrees)
    width_per_rad=[4.01, 1.72, 5.11],           # the penumbra's half-width per radian of light, mm (the lamp's fits: 0.240, 0.103, 0.306 mm at 0.0599 rad)
    lash_band=1.4,                              # the lash band's depth under the edge, mm (the solve: 0.7 to 2.1 mm above the pupil)
    lash_tau=[[0.27, 0.76], [3.43, 0.78], [25.0, 0.93]],     # the band's mean transmittance against the light's size (the fits, x -2.5 and +2.5 averaged)
    lash_ripple=[[0.27, 0.22], [3.43, 0.14], [25.0, 0.01]],  # its streaks' contrast (the fits' standard deviation)
    lash_n=150, lash_d=0.061, lash_dist=5.0,    # upper lashes, diameter (Na 2006) and their typical distance to the iris along the key, mm (study: 1.6 to 12)
    fill=0.22,                                  # the room's light over the key's (the photo fit, section 3)
    streak_deg=60.0,                            # the lash streaks' direction on the iris when no table gives it (the table measures it from the sun's solve)
    lash_seed=5, tex={}, size=768,
)


def parabola(x, xs, ys):
    return np.polyval(np.polyfit(xs, ys, 2), x)


def interp_log(alpha, pts):
    a = np.array(pts, float)
    return float(np.interp(math.log(max(alpha, 1e-3)), np.log(a[:, 0]), a[:, 1]))


def lash_streaks(X, Y, P, w_lash, T=None):
    """streaks along the key's direction across the iris: each lash's shadow a bar across the band, its width the
    lash's own (0.061 mm) or its antumbra (a D), whichever is wider; normalised to zero mean and unit deviation"""
    if T is not None and 'streak_deg' in T:      # the solved streak directions, blended across the iris
        th = np.radians(np.interp(X, T['streak_x'], np.unwrap(np.radians(T['streak_deg']) * 2) / 2 * 180 / np.pi))
    else:
        th = np.full_like(X, math.radians(P['streak_deg']))
    s = X * np.sin(th) - Y * np.cos(th)                       # across the streaks
    rng = np.random.default_rng(P['lash_seed']); span = 16.0
    pos = np.sort(rng.uniform(-span / 2, span / 2, int(P['lash_n'] * span / 30.0)))      # (150 lashes along a 30 mm lid)
    ax = np.linspace(-span / 2, span / 2, 4001); prof = np.zeros_like(ax)
    for p0 in pos:
        prof += np.exp(-0.5 * ((ax - p0) / (w_lash / 2.355)) ** 2)
    prof = (prof - prof.mean()) / (prof.std() + 1e-9)
    return np.interp(s, ax, prof)


def v_closed(X, Y, P, T=None):
    """the closed form: the lid's eclipse edge times the lash band. With a table, the edge is the point light's solved
    line (every 0.25 mm) and the streaks run the solved way; without, the three-point parabolas of PARAMS."""
    al = math.radians(P['alpha_deg'])
    if T is not None and 'edge_y' in T:
        ok = np.isfinite(T['edge_y']); ye = np.interp(X, T['edge_x'][ok], T['edge_y'][ok])
    else:
        ye = parabola(X, P['edge_x'], P['edge_y'])
    w = np.maximum(al * parabola(X, P['edge_x'], P['width_per_rad']), 1e-4)
    V_lid = ie.F_disc((ye - Y) / w, P['u'])
    tau = interp_log(P['alpha_deg'], P['lash_tau']); c = interp_log(P['alpha_deg'], P['lash_ripple'])
    band = et.sstep(-0.15, 0.25, ye - Y) * et.sstep(P['lash_band'] + 0.4, P['lash_band'], ye - Y)      # (soft ends, 0.4 mm)
    st = lash_streaks(X, Y, P, max(P['lash_d'], al * P['lash_dist']), T)
    T = 1 - band * (1 - tau) + band * c * st
    return np.clip(V_lid * np.clip(T, 0, 1), 0, 1), V_lid


def build_table(beams_dir, path):
    """the solved V per light size and the cornea's gain, on the iris plane, from iris_eclipse.py's cached beams"""
    out = {}
    for nm, s in [('point', dict(alpha_deg=0.0))] + list(ie.SOURCES.items()):
        fs = sorted(glob.glob(os.path.join(beams_dir, 'beams-%s-*.pkl' % nm)), key=os.path.getmtime)
        if not fs: continue
        F = pickle.load(open(fs[-1], 'rb')); A, B = ie.box3(F['iris_all']), ie.box3(F['iris_lit'])
        out['V_%s' % nm] = np.where(A > 1e-9, B / np.maximum(A, 1e-12), 0).astype(np.float32); out['alpha_%s' % nm] = s['alpha_deg']
        out['Vlid_%s' % nm] = np.where(A > 1e-9, ie.box3(F['iris_lid']) / np.maximum(A, 1e-12), 0).astype(np.float32)
        if nm == 'point': out['E'] = (A / float(ie.KEY[2])).astype(np.float32); out['half'] = F['half']
    half = float(out['half']); n = out['E'].shape[0]; ax = (np.arange(n) + 0.5) / n * 2 * half - half
    # the lid's hard shadow line: per column, the highest point lit by the point light with the lashes left out
    xs = np.arange(-5.0, 5.01, 0.25); ye = []
    for x in xs:
        col = out['Vlid_point'][:, int(np.argmin(np.abs(ax - x)))]; lit = np.nonzero((col > 0.5) & (ax > -2))[0]
        ye.append(float(ax[lit.max()]) if len(lit) else np.nan)
    out['edge_x'], out['edge_y'] = xs, np.array(ye)
    # the lash streaks' direction across the iris: the structure tensor of the sun's lash band (V with the lashes over V
    # without), per 2 mm of x; a streak runs along the eigenvector of the smaller eigenvalue
    if 'V_sun' in out:
        R = np.where(out['Vlid_sun'] > 0.95, out['V_sun'] / np.maximum(out['Vlid_sun'], 1e-6), 1.0)
        gy, gx = np.gradient(R); X, Y = np.meshgrid(ax, ax); sx, sd = np.arange(-4.0, 4.01, 2.0), []
        for x in sx:
            m = (np.abs(X - x) < 1.0) & (R < 0.999) & (np.hypot(X, Y) < 5.6)
            J = np.array([[np.sum(gx[m] ** 2), np.sum(gx[m] * gy[m])], [np.sum(gx[m] * gy[m]), np.sum(gy[m] ** 2)]])
            w, v = np.linalg.eigh(J); d = v[:, 0]; sd.append(float(np.degrees(np.arctan2(d[1], d[0])) % 180))
        out['streak_x'], out['streak_deg'] = sx, np.array(sd)
    np.savez_compressed(path, **out)
    return dict(np.load(path))


def v_table(X, Y, alpha, T):
    """the solved field blended over the light's size (log of the angular radius) between the two nearest solves"""
    names = sorted([k[2:] for k in T if k.startswith('V_') and k != 'V_point'], key=lambda n: float(T['alpha_' + n]))
    al = np.array([float(T['alpha_' + n]) for n in names]); la = np.log(np.maximum(al, 1e-3)); x = math.log(max(alpha, 1e-3))
    i = int(np.clip(np.searchsorted(la, x) - 1, 0, len(la) - 2)); f = float(np.clip((x - la[i]) / (la[i + 1] - la[i]), 0, 1))
    look = lambda m: bilinear(m, float(T['half']), X, Y)
    return (1 - f) * look(T['V_' + names[i]]) + f * look(T['V_' + names[i + 1]])


def bilinear(m, half, X, Y):
    n = m.shape[0]; fx = (X + half) / (2 * half) * n - 0.5; fy = (Y + half) / (2 * half) * n - 0.5
    i0 = np.clip(np.floor(fx).astype(int), 0, n - 2); j0 = np.clip(np.floor(fy).astype(int), 0, n - 2)
    tx = np.clip(fx - i0, 0, 1); ty = np.clip(fy - j0, 0, 1)
    return (m[j0, i0] * (1 - tx) * (1 - ty) + m[j0, i0 + 1] * tx * (1 - ty) + m[j0 + 1, i0] * (1 - tx) * ty + m[j0 + 1, i0 + 1] * tx * ty)


def diverge(d, ok):
    x = np.clip(d / 0.5, -1, 1)[..., None]
    rgb = np.where(x > 0, (1 - x) * 1.0 + x * np.array([0.8, 0.1, 0.1]), (1 + x) * 1.0 - x * np.array([0.1, 0.2, 0.8]))
    return (np.where(ok[..., None], rgb, 0.5) * 255).astype(np.uint8)


def shade(albedo, E, V, fill):
    return albedo * (E * V + fill)[..., None] / (1 + fill)


def to8(lin, ring):
    x = np.clip(lin / max(np.percentile(lin[ring].max(-1), 99.5), 1e-6) * 0.95, 0, 1)
    out = np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
    return (np.where(ring[..., None], out, 0.08) * 255 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--params'); ap.add_argument('--table'); ap.add_argument('--beams')
    ap.add_argument('--cache')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'cache')
    P = dict(PARAMS, **(json.load(open(a.params)) if a.params else {}))
    tpath = a.table or os.path.join(a.out, 'iris_v_table.npz')
    T = build_table(a.beams, tpath) if a.beams else dict(np.load(tpath))
    tp = dict({'size': P['size']}, **P['tex'])
    tex = sc.cached(cache, 'iris-tex', [iris_tex.key(tp)], lambda: {k: v for k, v in iris_tex.build(tp).items() if k in ('albedo', 'half')})
    alb = tex['albedo']; n = alb.shape[0]; ax = np.linspace(-tex['half'], tex['half'], n); X, Y = np.meshgrid(ax, ax)
    r = np.hypot(X, Y); ring = r < et.EYE['limbus_r']; iris = (r > et.EYE['pupil_r'] + 0.1) & (r < et.EYE['limbus_r'] - 0.2)
    E = bilinear(T['E'], float(T['half']), X, Y)
    iris &= E > 0.25 * np.percentile(E[ring], 90)      # (where the solve has light: not the limbus's soft band)
    rep = dict(params={k: v for k, v in P.items() if k != 'tex'}, check={}); tiles, labels = [], []
    flip = lambda im: im[::-1]      # (rows run with +y; images run down)
    # before: the creator's painted ramp
    ramp = 1 - 0.22 * et.sstep(0.55, 1.0, np.clip(Y, 0, None) / 4.0)
    for nm in [k[2:] for k in T if k.startswith('V_') and k != 'V_point']:
        s = ie.SOURCES[nm]; Pn = dict(P, alpha_deg=s['alpha_deg'], u=s['u'])
        Vs = bilinear(T['V_' + nm], float(T['half']), X, Y); Vc, _ = v_closed(X, Y, Pn, T)
        rep['check'][nm] = dict(alpha_deg=s['alpha_deg'], closed_rms=float(np.sqrt(np.mean((Vc - Vs)[iris] ** 2))),
                                closed_mean_V=float(Vc[iris].mean()), solved_mean_V=float(Vs[iris].mean()))
        tiles += [flip(to8(shade(alb, E, Vs, P['fill']), ring)), flip(to8(shade(alb, E, Vc, P['fill']), ring)),
                  flip(diverge(Vc - Vs, iris))]
        labels += ['%s %.2g deg: the solved field' % (nm, s['alpha_deg']), '%s: generated, closed form' % nm, '%s: closed - solved (red +, blue -, white 0)' % nm]
    # an in-between light: 10 degrees, table and closed form
    P10 = dict(P, alpha_deg=10.0); Vt = v_table(X, Y, 10.0, T); Vc, _ = v_closed(X, Y, P10, T)
    rep['check']['10 deg'] = dict(table_vs_closed_rms=float(np.sqrt(np.mean((Vc - Vt)[iris] ** 2))))
    tiles += [flip(to8(alb * ramp[..., None], ring)), flip(to8(shade(alb, E, Vt, P['fill']), ring)), flip(to8(shade(alb, E, Vc, P['fill']), ring))]
    labels += ['BEFORE: the creator\'s painted ramp', '10 deg (between solves): table', '10 deg: closed form']
    np.savez_compressed(os.path.join(a.out, 'iris-gen-lamp.npz'), albedo=alb.astype(np.float16), V=v_closed(X, Y, P, T)[0].astype(np.float16), E=E.astype(np.float16), half=tex['half'])
    tiles = [np.asarray(Image.fromarray(t).resize((300, 300), Image.BILINEAR)) for t in tiles]
    ie._sheet(tiles, 3, labels, 'Iris generator: albedo x (cornea gain x eclipse V + fill), against the solved field', os.path.join(a.out, 'iris-gen.png'))
    json.dump(rep, open(os.path.join(a.out, 'iris_gen.json'), 'w'), indent=1); print(json.dumps(rep['check'], indent=1))


if __name__ == '__main__':
    main()
