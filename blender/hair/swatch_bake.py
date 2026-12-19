"""A ray-traced hair swatch baked into a table, so a dye can be applied in real time (John 2026-12-19: "how do
parameterize a swatch thats raytraced so you can apply the baked version as a dye in real time", and the switch to it
for the curly blonde).

    python3 rq_run.py --quality check -- blender/hair/swatch_bake.py [--samples 64] [--size 32] [--fibres 2000] --out DIR

WHY ONE TABLE SERVES EVERY DYE. A dye or a bleach changes only the fibre's absorption coefficient sigma_a, one number
per colour channel. In the Principled Hair BSDF (Chiang, Bitterli, Tappan & Burley 2016, "A Practical and Controllable
Hair and Fur Model for Production Path Tracing"; Blender manual, Principled Hair BSDF, Absorption Coefficient) every
lobe's attenuation is exp(-sigma_a * path) per channel, and light transport through the lock is linear with no
exchange between channels. So a channel's radiance from a lock depends on that channel's sigma_a, the light and the
view, and nothing else: one scalar table T(sigma_a, light angle, view angle), read three times (R, G, B), is the whole
dye response, multiple scattering inside the lock included. Each render here sets three different sigma_a values in
R, G and B and so fills three entries of the table at once.

THE SWATCH. A flat lock of parallel fibres along x (40 mm long, 20 mm wide, 3 mm deep, so about eight layers of
80 um hair: Robbins, hair diameter), Roughness 0.28 and Radial Roughness 0.35 (blender/hair/blonde_locks.py), IOR 1.55,
on black, lit by one sun of strength 1. The angles are hair's own (Marschner et al. 2003; d'Eon et al. 2011): a
direction's longitudinal angle theta (sin theta = its component along the fibre) and its azimuth phi round the fibre,
0 facing the swatch's normal. The camera is orthographic; the table holds the mean linear radiance of the middle of
the swatch (a strand shader reads a lock's average, not one fibre's highlight).

GRID: sigma_a 12 values (0, then 0.02 to 8 per mm, about log-spaced: bleached white to black hair; Blender's eumelanin
1.0 is about 0.5/0.8/1.7), light theta -60..60 by 10 and phi 0..80 by 20, view theta -60..60 by 10 at phi 0. A held-out
set (the curly blonde's own colours, off-grid angles) is rendered for the error check.
Writes DIR/swatch_table.npz and DIR/swatch_test.npz, and DIR/swatch_sheet.png. Cached: a render whose settings are
already in DIR/cache.npz is not repeated.
"""
import math
import os
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d  # noqa: E731
OUT = argv[len(argv) - 1 - argv[::-1].index('--out') + 1] if '--out' in argv else 'swatch'
SAMPLES, SIZE, NF = int(opt('--samples', 64)), int(opt('--size', 32)), int(opt('--fibres', 2000))
SIGMA = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0, 1.6, 2.6, 4.2, 8.0]
TH = list(range(-60, 61, 10))      # 10 deg: at 20 deg the held-out error was angle interpolation (#577: 25% p90 at phi 60)
PHI_L = [0, 20, 40, 60, 80]
ROUGH, RADIAL, IOR = 0.28, 0.35, 1.55
M = 0.001                                   # metres per mm


def chiang_sigma(c, beta=RADIAL):
    """Chiang et al. 2016 eq. for colour -> absorption (Blender's COLOR parametrisation), per channel."""
    d = 5.969 - 0.215 * beta + 2.532 * beta ** 2 - 10.73 * beta ** 3 + 5.574 * beta ** 4 + 0.245 * beta ** 5
    c = np.clip(np.asarray(c, float), 1e-4, 1.0)
    return (np.log(c) / d) ** 2


def srgb_lin(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# held out: the curly blonde's colours (hair_blonde swatches: toned L9 ends, golden lowlight, the level 3 root)
TEST_COLS = {'ends L9': '#c9b49b', 'lowlight 7': '#8a6c58', 'root L3': '#3a2a20'}
TEST_ANG = [(-35, 30, 15), (15, 50, -25), (45, 10, 35), (-55, 70, -45), (25, 75, 55), (5, 30, -5)]   # all off the grid   # (light th, phi, view th)


def scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.samples = SAMPLES; sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 32; sc.cycles.transparent_max_bounces = 32
    sc.render.resolution_x = sc.render.resolution_y = SIZE
    sc.render.image_settings.file_format = 'OPEN_EXR'; sc.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new('w'); w.use_nodes = True; w.node_tree.nodes['Background'].inputs['Strength'].default_value = 0
    sc.world = w
    rng = np.random.default_rng(1)
    L, W, D, K = 40.0, 20.0, 3.0, 9
    y = rng.uniform(-W / 2, W / 2, NF); z = -rng.uniform(0, D, NF)
    xs = np.linspace(-L / 2, L / 2, K)
    pts = np.zeros((NF, K, 3)); pts[..., 0] = xs[None]
    pts[..., 1] = y[:, None] + rng.normal(0, 0.15, (NF, K)).cumsum(1) * 0.3
    pts[..., 2] = z[:, None] + rng.normal(0, 0.05, (NF, K))
    hc = bpy.data.hair_curves.new('lock'); hc.add_curves([K] * NF)
    hc.position_data.foreach_set('vector', (pts.reshape(-1, 3) * M).astype(np.float32).ravel())
    r = hc.attributes['radius'] if 'radius' in hc.attributes else hc.attributes.new('radius', 'FLOAT', 'POINT')
    r.data.foreach_set('value', np.full(NF * K, 0.04 * M, np.float32))
    ob = bpy.data.objects.new('lock', hc); sc.collection.objects.link(ob)
    mt = bpy.data.materials.new('hair'); mt.use_nodes = True; nt = mt.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial'); bs = nt.nodes.new('ShaderNodeBsdfHairPrincipled')
    bs.parametrization = 'ABSORPTION'
    for k, v in (('Roughness', ROUGH), ('Radial Roughness', RADIAL), ('IOR', IOR), ('Coat', 0.0)):
        if k in bs.inputs:
            bs.inputs[k].default_value = v
    nt.links.new(bs.outputs[0], out.inputs['Surface']); hc.materials.append(mt)
    sun = bpy.data.lights.new('sun', 'SUN'); sun.energy = 1.0; sun.angle = math.radians(0.5)
    so = bpy.data.objects.new('sun', sun); sc.collection.objects.link(so)
    cam = bpy.data.cameras.new('cam'); cam.type = 'ORTHO'; cam.ortho_scale = 8 * M
    cam.clip_start, cam.clip_end = 0.001, 10.0           # (the default clip start, 0.1 m, cut the whole swatch out: #576 black)
    co = bpy.data.objects.new('cam', cam); sc.collection.objects.link(co); sc.camera = co
    return sc, bs, so, co


def direction(th, phi):
    """hair angles -> unit vector: x along the fibre, z the swatch's normal, phi round x from z toward y"""
    t, p = math.radians(th), math.radians(phi)
    return np.array([math.sin(t), math.cos(t) * math.sin(p), math.cos(t) * math.cos(p)])


def aim(obj, d, dist=0.3):
    import mathutils
    obj.location = tuple(d * dist + np.array([0, 0, -1.5 * M]))
    obj.rotation_euler = mathutils.Vector(tuple(-d)).to_track_quat('-Z', 'Y').to_euler()


def render(sc, bs, so, co, sig3, lth, lphi, vth, path):
    bs.inputs['Absorption Coefficient'].default_value = tuple(float(s) for s in sig3)
    aim(so, direction(lth, lphi)); aim(co, direction(vth, 0.0))
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(path); px = np.array(im.pixels[:]).reshape(SIZE, SIZE, 4)[..., :3]; bpy.data.images.remove(im)
    c = SIZE // 4
    return px[c:-c, c:-c].reshape(-1, 3).mean(0)


def main():
    os.makedirs(OUT, exist_ok=True)
    sc, bs, so, co = scene()
    cpath = os.path.join(OUT, 'cache.npz')
    cache = dict(np.load(cpath, allow_pickle=True)['c'].item()) if os.path.exists(cpath) else {}
    tmp = os.path.join(OUT, 'tmp.exr')

    def get(sig3, lth, lphi, vth):
        k = (tuple(round(float(s), 5) for s in sig3), lth, lphi, vth, SAMPLES, SIZE, NF)
        if k not in cache:
            cache[k] = render(sc, bs, so, co, sig3, lth, lphi, vth, tmp)
        return cache[k]
    v0 = get((0.35, 0.35, 0.35), 0, 0, 0)
    if not v0.max() > 0:
        raise SystemExit('the swatch renders black: check the camera and light')
    # a look at the swatch itself (larger, the same light): what the table's numbers are the mean of
    sc.render.resolution_x = sc.render.resolution_y = 256; bs.inputs['Absorption Coefficient'].default_value = (0.2, 0.35, 0.7)
    aim(so, direction(30, 30)); aim(co, direction(0, 0)); sc.render.image_settings.file_format = 'PNG'
    sc.view_settings.view_transform = 'AgX' if 'AgX' in [x.identifier for x in sc.view_settings.bl_rna.properties['view_transform'].enum_items] else 'Filmic'
    sc.render.filepath = os.path.join(OUT, 'swatch_preview.png'); bpy.ops.render.render(write_still=True)
    sc.render.resolution_x = sc.render.resolution_y = SIZE; sc.render.image_settings.file_format = 'OPEN_EXR'; sc.view_settings.view_transform = 'Standard'
    T = np.zeros((len(SIGMA), len(TH), len(PHI_L), len(TH)))
    for b in range(0, len(SIGMA), 3):
        sig3 = SIGMA[b:b + 3]
        for i, lth in enumerate(TH):
            for j, lphi in enumerate(PHI_L):
                for k, vth in enumerate(TH):
                    T[b:b + 3, i, j, k] = get(sig3, lth, lphi, vth)
        np.savez(cpath, c=np.array(cache, dtype=object))
        print('sigma batch', sig3, 'done', flush=True)
    np.savez(os.path.join(OUT, 'swatch_table.npz'), T=T, sigma=SIGMA, theta=TH, phi_l=PHI_L,
             meta=repr(dict(rough=ROUGH, radial=RADIAL, ior=IOR, samples=SAMPLES, size=SIZE, fibres=NF)))
    names, sig, ang, val = [], [], [], []
    for nm, h in TEST_COLS.items():
        s3 = chiang_sigma(srgb_lin(h))
        for a in TEST_ANG:
            names.append(nm); sig.append(s3); ang.append(a); val.append(get(tuple(s3), *a))
    # the noise floor: the held-out set again with another sampling seed
    sc.cycles.seed = 7; val2 = [render(sc, bs, so, co, tuple(s3), *a, tmp) for s3, a in zip(sig, ang)]
    np.savez(cpath, c=np.array(cache, dtype=object))
    np.savez(os.path.join(OUT, 'swatch_test.npz'), names=names, sigma=np.array(sig), ang=np.array(ang), val=np.array(val),
             val_seed2=np.array(val2))
    print('renders in cache', len(cache), flush=True)


main()
