"""Crypts as small eclipses: the light a crypt's floor sees through its opening (study, 2026-12-18, EXPERIMENTAL).

John: "What is the crypt once the iris is modelled as eclipse in solar terms". A crypt of Fuchs is a pit in the iris's
anterior border layer. In the eclipse model its rim is the occluder and its floor the receiver: a floor point sees the
key's disc only through the opening, so the pit's walls eclipse part of the disc. The floor's shadow has the eclipse's
geometry at a scale of tenths of a millimetre: a wall of depth d casts a shadow d tan(theta) long (theta the light's
angle from the iris's normal, inside the aqueous) with a penumbra 2 a' d wide (a' the disc's angular radius inside).

Test: the iris texture's crypt layer (blender/face/iris_tex.py, Worley F1, today painted with crypt_dark 0, i.e. not
shown) is made a depth map; the floor's light is the heightfield's horizon test (Max 1988, "Horizon mapping: shadows
for bump-mapped surfaces", The Visual Computer 4) over the same stratified disc as iris_eclipse.py, refracted into the
aqueous at a flat interface. Iris thickness 0.40 to 0.42 mm in Caucasian eyes (Lee, Huang, Porco, Chen, He and Lin
2013, J Glaucoma 22(9), IT750 and IT2000); no published crypt depth was found, so the depths tried (0.1, 0.2 mm, a
quarter and a half of the stroma) are PROVISIONAL.

    python3 tools/solvers/face/crypt_eclipse.py OUT [--cache DIR]      (needs iris_eclipse.py's cache for the views)
"""
import argparse
import inspect
import json
import math
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import iris_eclipse as ie     # noqa: E402
et = ie.et; sc = ie.sc; iris_tex = ie.iris_tex

DEPTHS = [0.1, 0.2]          # PROVISIONAL (see above)
PAINT = 0.35                 # PROVISIONAL: a painted crypt for comparison (iris_tex's crypt_dark when it was on)
TEX = 768


def inner_dirs(name):
    """the key's disc refracted into the aqueous at a flat interface (directions toward the light) and their weights"""
    s = ie.SOURCES[name]; dirs, w, _ = ie.disc_samples(math.radians(s['alpha_deg']), min(s['K'], 48), s['u'])
    n = np.array([0, 0, 1.0]); d_in, _ = et.refract(-dirs, np.broadcast_to(n, dirs.shape), 1 / et.EYE['n_aqueous'])
    return -d_in, w


def horizon_vis(depth_mm, half, dirs, w):
    """the share of the disc each texel sees over the heightfield h = -depth (mm), by marching toward each direction"""
    n = depth_mm.shape[0]; px = 2 * half / n; h = -depth_mm; V = np.zeros_like(h)
    dmax = float(depth_mm.max())
    for d, wk in zip(dirs, w):
        hz = math.hypot(d[0], d[1])
        if hz < 1e-6: V += wk; continue
        ux, uy = d[0] / hz, d[1] / hz; rise = d[2] / hz          # height gained per mm along the ground
        smax = dmax / max(rise, 1e-3) + px; steps = int(math.ceil(smax / px)); lit = np.ones_like(h, bool)
        for s in range(1, steps + 1):
            dx, dy = s * px * ux, s * px * uy
            sh = _shift(h, dx / px, dy / px)      # (the texture's rows run with +y, as eye_trace.lookup reads them)
            lit &= sh <= h + s * px * rise
        V += wk * lit
    return V


def _shift(a, dx, dy):
    """a sampled at (col + dx, row + dy), nearest, edges clamped"""
    n = a.shape[0]; i = np.clip(np.arange(n) + int(round(dx)), 0, n - 1); j = np.clip(np.arange(n) + int(round(dy)), 0, n - 1)
    return a[j][:, i]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--cache', default=None); ap.add_argument('--size', type=int, default=480)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'cache')
    b = sc.cached(cache, 'iris-layers', [iris_tex.key({'size': TEX})], lambda: (lambda t: dict(albedo=t['albedo'], half=t['half'], crypt=t['layers']['crypt']))(iris_tex.build({'size': TEX})))
    crypt = b['crypt']; half = b['half']; rep = {}
    E = et.EYE; G = et.geometry(E); L = ie.eye_lids.Lids(E, G)
    caps = ie.build_lashes(L)
    O = ie.Occluders(E, G, caps)
    win = et.Light(et.LIGHTS['window']); target = win.irradiance(np.array([[0, 0, 1.0]]))[0]
    exposure = 0.8 / (max(E['sclera']) * (target + math.pi * et.AMBIENT) / math.pi)
    k_view = [sc.src_key(inspect.getsource(f)) for f in (et.shade, et.render, ie.Occluders, ie.lash_hits)] + [et.AMBIENT, et.BG]
    tiles, labels = [], []
    for name in ('softbox', 'sun'):
        dirs, w = inner_dirs(name); s = ie.SOURCES[name]
        F = _load_beams(a.cache, name)      # (iris_eclipse.py's solved field for this light)
        R = 1000 * math.tan(math.radians(s['alpha_deg'])); lp = dict(dir=ie.KEY.tolist(), dist=1000.0, half=[R, R], shape='disc', bar=0.0, L=1.0)
        lp['L'] = float(target / et.Light(lp).irradiance(np.array([[0, 0, 1.0]]))[0]); light = et.Light(lp)
        cm = dict(E=ie.box3(F['iris_lit']) * target / float(ie.KEY[2]), half=F['half'])
        core = crypt > 0.7; ring = (crypt < 0.05)
        variants = [('no crypts (today)', b['albedo'])]
        variants.append(('painted crypts %.2f' % PAINT, b['albedo'] * (1 - PAINT * crypt[..., None])))
        for dp in DEPTHS:
            V = sc.cached(cache, 'crypt-vis-%s-%.2f' % (name, dp), [sc.arr_key(crypt), dp, s, sc.src_key(inspect.getsource(horizon_vis))],
                          lambda: horizon_vis(dp * crypt, half, dirs, w))
            rep['%s depth %.2f' % (name, dp)] = dict(floor_V_mean=float(V[core].mean()), floor_V_min=float(V[core].min()), outside_V=float(V[ring].mean()),
                                                      shadow_length_mm=dp * math.hypot(dirs[0][0], dirs[0][1]) / dirs[0][2], penumbra_mm=2 * math.radians(s['alpha_deg']) / E['n_aqueous'] * dp)
            # the walls eclipse the key only: the room's light still reaches the floor, so the albedo is scaled by the
            # key's share at each texel, (V Ek + pi A) / (Ek + pi A), with Ek the solved field there
            n = crypt.shape[0]; ax = np.linspace(-half, half, n); X, Y = np.meshgrid(ax, ax)
            Ek = et.lookup(cm['E'], cm['half'], X, Y); amb = math.pi * et.AMBIENT
            variants.append(('crypts %.1f mm deep, unpainted' % dp, b['albedo'] * ((V * Ek + amb) / (Ek + amb))[..., None]))
        for lab, alb in variants:
            tex = dict(albedo=alb.astype(np.float32), half=half)
            r = sc.cached(cache, 'cview-%s-%s' % (name, lab.split()[0] + lab.split()[1]), k_view + [E, lp, a.size, sc.arr_key(cm['E']), sc.arr_key(alb)],
                          lambda: et.render(E, light, tex, cm, 0.0, a.size, 2, False, O, 7.5, (0.0, 0.0)), keep=2)
            tiles.append(et.to8(r['rgb'], exposure)); labels.append('%s light: %s' % (name, lab))
    ie._sheet(tiles, 4, labels, 'Crypts as small eclipses (front, close on the iris; EXPERIMENTAL depths): painted against shaded by their own walls',
              os.path.join(a.out, 'crypt-eclipse.png'))
    json.dump(rep, open(os.path.join(a.out, 'crypt_eclipse.json'), 'w'), indent=1); print(json.dumps(rep, indent=1))


def _load_beams(cache, name):
    fs = sorted([f for f in os.listdir(cache) if f.startswith('beams-%s-' % name)], key=lambda f: os.path.getmtime(os.path.join(cache, f)))
    import pickle
    return pickle.load(open(os.path.join(cache, fs[-1]), 'rb'))


if __name__ == '__main__':
    main()
