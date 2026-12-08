"""Curtain bangs in Blender: guide curves (and later the grown hair) on the clay head and mannequin, rendered in Cycles.

    python3 blender/hair/curtain/build.py GUIDES.npz OUT_DIR [--mode guides|hair] [--views front,side,back,front34L]
                                          [--size 640] [--samples 16]

Needs bpy (pip install bpy; Blender 5.3). Guides come from guides.py. In guides mode each design part is its own
Curves object in a flat colour (the draft colour pass: bangs, face frame, front long, back long), drawn 0.5 mm thick
so the lines read; roots as small spheres. Stages are cached under OUT/cache: the scene .blend (keyed on the guides
file and this code) and each render (keyed on the scene, view, size and samples).
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
VIEWS = {'front': 0, 'front34L': 325, 'sideL': 270, 'back34L': 215, 'back': 180, 'sideR': 90, 'front34R': 35}
PART_COL = [(0.85, 0.15, 0.15), (0.95, 0.62, 0.08), (0.12, 0.50, 0.90), (0.25, 0.68, 0.30)]   # bang, frame, front, back
CLAY = (0.78, 0.74, 0.70)


def h(*parts):
    m = hashlib.md5()
    for p in parts:
        m.update(p if isinstance(p, bytes) else repr(p).encode())
    return m.hexdigest()[:16]


def mesh(bpy, name, V, F, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in V], [], [tuple(int(i) for i in f) for f in F])
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
    ob.data.materials.append(mat)
    return ob


def material(bpy, name, col, rough=0.6):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough
    return m


def curves(bpy, name, G, radius, mat):
    """A Curves object from a (g, n, 3) NaN-padded array."""
    lens = [int((~np.isnan(g[:, 0])).sum()) for g in G]
    cv = bpy.data.hair_curves.new(name) if hasattr(bpy.data, 'hair_curves') else bpy.data.curves_new(name)
    cv.add_curves(lens)
    P = np.concatenate([g[:n] for g, n in zip(G, lens)])
    cv.position_data.foreach_set('vector', P.ravel())
    if 'radius' not in cv.attributes:
        cv.attributes.new('radius', 'FLOAT', 'POINT')
    cv.attributes['radius'].data.foreach_set('value', np.full(len(P), radius))
    ob = bpy.data.objects.new(name, cv); bpy.context.collection.objects.link(ob)
    cv.materials.append(mat)
    return ob


def scene(bpy, d, mode, parts=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    clay = material(bpy, 'clay', CLAY)
    mesh(bpy, 'head', d['head_v'], d['head_f'], clay)
    mesh(bpy, 'ears', d['ear_v'], d['ear_f'], clay)
    mesh(bpy, 'eyes', d['eye_v'], d['eye_f'], material(bpy, 'eye', (0.9, 0.9, 0.88), 0.2))
    bf = d['body_f']; bv = d['body_v']
    bf = bf[(bv[bf][:, :, 2] < -0.12 * 0.219).any(1)]     # the mannequin's own neck stops under the creator's neck
    mesh(bpy, 'body', bv, bf, clay)
    if mode == 'guides':
        for pi, col in enumerate(PART_COL):
            sel = d['part'] == pi
            if parts is not None and pi not in parts:
                continue
            if sel.any():
                curves(bpy, 'guides_%d' % pi, d['guides'][sel], 0.0008, material(bpy, 'part%d' % pi, col, 0.5))
        # roots: tiny dark spheres as one mesh
        R = d['roots'] if parts is None else d['roots'][np.isin(d['part'], parts)]; ico = icosphere(0.0011)
        V = np.concatenate([ico[0] + r for r in R]); F = np.concatenate([ico[1] + k * len(ico[0]) for k in range(len(R))])
        mesh(bpy, 'roots', V, F, material(bpy, 'root', (0.03, 0.03, 0.03)))
    # light: the mannequin rig (blender/base/views.py look_3d): key, rim, fill, grey world
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
    w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.62, 0.62, 0.62, 1); w.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.3
    for nm, en, rot in (('key', 2.2, (50, 0, -35)), ('rim', 1.4, (60, 0, 160)), ('fill', 0.6, (70, 0, 60))):
        L = bpy.data.lights.new(nm, 'SUN'); L.energy = en; L.angle = math.radians(8)
        o = bpy.data.objects.new(nm, L); o.rotation_euler = [math.radians(a) for a in rot]; bpy.context.collection.objects.link(o)
    cam = bpy.data.cameras.new('cam'); cam.type = 'ORTHO'
    co = bpy.data.objects.new('cam', cam); bpy.context.collection.objects.link(co); sc.camera = co
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'
    sc.cycles.use_denoising = False                  # the denoiser fuses sub-pixel hairs into ribbons (updo b02)
    sc.view_settings.view_transform = 'Standard'
    sc.render.film_transparent = False
    return sc


def icosphere(r):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    V = V / np.linalg.norm(V, axis=1)[:, None] * r
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    return V, F


def place_camera(sc, yaw, frame):
    """Orthographic, looking at the head from `yaw` degrees round (0 = the face's front, -y), framing z top..bottom."""
    top, bottom = frame
    co = sc.camera; a = math.radians(yaw)
    zc = (top + bottom) / 2; dist = 2.0
    co.location = (dist * math.sin(a) * -1 * -1 * math.sin(0) + -dist * math.sin(a) * -1, -dist * math.cos(a), zc)
    co.location = (dist * math.sin(a), -dist * math.cos(a), zc)
    co.rotation_euler = (math.radians(90), 0, a)
    co.data.ortho_scale = (top - bottom)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('guides'); ap.add_argument('out'); ap.add_argument('--mode', default='guides')
    ap.add_argument('--views', default='front,front34L,sideL,back'); ap.add_argument('--size', type=int, default=640)
    ap.add_argument('--parts', default=None, help='design parts to draw, e.g. 0,1 (bangs and face frame)')
    ap.add_argument('--samples', type=int, default=16); ap.add_argument('--frame', default='0.26,-0.33'); ap.add_argument('--aspect', type=float, default=0.62)
    a = ap.parse_args()
    import bpy
    os.makedirs(a.out, exist_ok=True); cache = os.path.join(a.out, 'cache'); os.makedirs(cache, exist_ok=True)
    d = dict(np.load(a.guides))
    parts = None if a.parts is None else [int(v) for v in a.parts.split(',')]
    skey = h(open(a.guides, 'rb').read(), open(__file__, 'rb').read(), a.mode, parts)
    blend = os.path.join(cache, 'scene-%s.blend' % skey)
    t0 = time.time(); times = {}
    if os.path.exists(blend):
        bpy.ops.wm.open_mainfile(filepath=blend); sc = bpy.context.scene; times['scene'] = 'cached'
    else:
        sc = scene(bpy, d, a.mode, parts); bpy.ops.wm.save_as_mainfile(filepath=blend); times['scene'] = 'built %.1f s' % (time.time() - t0)
    frame = tuple(float(v) for v in a.frame.split(','))
    sc.cycles.samples = a.samples
    outs = []
    for v in a.views.split(','):
        png = os.path.join(cache, 'r-%s.png' % h(skey, v, a.size, a.samples, frame))
        if not os.path.exists(png):
            t = time.time()
            place_camera(sc, VIEWS[v], frame)
            asp = a.aspect
            sc.render.resolution_x = int(a.size * asp); sc.render.resolution_y = a.size
            sc.camera.data.sensor_fit = 'VERTICAL'
            sc.render.filepath = png
            bpy.ops.render.render(write_still=True)
            times[v] = 'built %.1f s' % (time.time() - t)
        else:
            times[v] = 'cached'
        outs.append(png)
    # sheet
    from PIL import Image, ImageDraw
    ims = [Image.open(p).convert('RGB') for p in outs]
    W = sum(i.width for i in ims); sheet = Image.new('RGB', (W, ims[0].height + 28), (255, 255, 255))
    x = 0
    for v, im in zip(a.views.split(','), ims):
        sheet.paste(im, (x, 28)); ImageDraw.Draw(sheet).text((x + 8, 8), v, fill=(0, 0, 0)); x += im.width
    sp = os.path.join(a.out, '%s-sheet.png' % a.mode); sheet.save(sp)
    json.dump(times, open(os.path.join(a.out, 'build-%s.json' % a.mode), 'w'), indent=1)
    print(json.dumps(times), sp)


if __name__ == '__main__':
    main()
