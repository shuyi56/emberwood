"""Clay draft of a creator head on the Blender body, before and after nape.py: orthographic front, 3/4, side and back,
head and shoulders, Cycles at low samples, matte grey (the project's draft rule: form only, no skin).

    python3 tools/mannequin/clay_views.py NAPE_DIR OUT.png [--size 360] [--samples 12] [--quick]

Reads nape.py's caches (the wrap head, b2page, the fit to the body) and mannequin.py's body export. --quick draws
front, side and back only. Each view is cached on the scene's inputs and the camera.
"""
import argparse
import glob
import hashlib
import math
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mannequin as MQ  # noqa: E402
import nape as NP  # noqa: E402

VIEWS = [('front', 0), ('3/4', 45), ('side', 90), ('back', 180)]


def latest(d, name):
    return sorted(glob.glob(os.path.join(d, 'cache', name + '-*.pkl')), key=os.path.getmtime)[-1]


def render_view(bpy, heads, body, az, size, samples, path, ortho=2.35, cz=0.15):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.samples = samples; sc.cycles.use_denoising = False
    sc.render.resolution_x = size; sc.render.resolution_y = int(size * 1.15); sc.render.film_transparent = False
    sc.view_settings.view_transform = 'Standard'
    mat = bpy.data.materials.new('clay'); mat.use_nodes = True
    bs = mat.node_tree.nodes['Principled BSDF']; bs.inputs['Base Color'].default_value = (0.62, 0.62, 0.63, 1)
    bs.inputs['Roughness'].default_value = 0.8

    def mesh(name, V, F):
        me = bpy.data.meshes.new(name); me.from_pydata(V.tolist(), [], F)
        for p in me.polygons:
            p.use_smooth = True
        me.materials.append(mat); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o)
    for i, (V, F) in enumerate(heads):
        mesh('head%d' % i, V, F)
    mesh('body', *body)
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
    w.node_tree.nodes['Background'].inputs[0].default_value = (0.42, 0.42, 0.44, 1)
    w.node_tree.nodes['Background'].inputs[1].default_value = 0.6
    a = math.radians(az)
    ld = bpy.data.lights.new('key', 'SUN'); ld.energy = 3.0
    lo = bpy.data.objects.new('key', ld); sc.collection.objects.link(lo)
    lo.rotation_euler = (math.radians(55), 0, math.radians(-35) + a)
    cd = bpy.data.cameras.new('cam'); cd.type = 'ORTHO'; cd.ortho_scale = ortho
    co = bpy.data.objects.new('cam', cd); sc.collection.objects.link(co); sc.camera = co
    r = 6.0
    co.location = (r * math.sin(a), -r * math.cos(a), cz)
    co.rotation_euler = (math.radians(90), 0, a)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('nape'); ap.add_argument('out')
    ap.add_argument('--size', type=int, default=360); ap.add_argument('--samples', type=int, default=12)
    ap.add_argument('--quick', action='store_true'); ap.add_argument('--mannequin', default=MQ.OUT)
    a = ap.parse_args()
    import bpy
    from PIL import Image, ImageDraw
    d, b = pickle.load(open(latest(a.nape, 'inputs'), 'rb'))
    F = pickle.load(open(latest(a.nape, 'fit'), 'rb'))
    B = pickle.load(open(latest(a.mannequin, 'body_export'), 'rb'))
    nd = np.load(os.path.join(a.nape, 'head-nape.npz'))
    faces = [list(q) for q in d['Q']] + [list(t) for t in d['Tr']]
    before = NP.wrap_to_hair(d['V'], b); after = NP.wrap_to_hair(nd['V'], b)
    bv, bf, o = [], [], 0
    for nm in MQ.BODY_PARTS:
        v = MQ.to_head(B[nm + '/v'], F); f = B[nm + '/f']
        bv.append(v); bf.append(f + o); o += len(v)
    bv = np.concatenate(bv); bf = np.concatenate(bf)
    keep = (bv[bf][:, :, 2] > -1.1).any(1); bf = bf[keep]
    body = (bv, [list(t) for t in bf])
    views = [v for v in VIEWS if not a.quick or v[0] != '3/4']
    cache = os.path.join(a.nape, 'cache', 'clay'); os.makedirs(cache, exist_ok=True)
    tiles = []
    for label, H in (('before', before), ('after', after)):
        row = []
        for vn, az in views:
            key = hashlib.md5(repr((MQ.SC.arr_key(H), MQ.SC.arr_key(bv), az, a.size, a.samples,
                                    MQ.SC.file_key(__file__))).encode()).hexdigest()[:16]
            p = os.path.join(cache, '%s.png' % key)
            if not os.path.exists(p):
                render_view(bpy, [(H, faces)], body, az, a.size, a.samples, p)
            im = Image.open(p).convert('RGB'); ImageDraw.Draw(im).text((8, 6), '%s  %s' % (label, vn), fill=(255, 255, 255))
            row.append(im)
        tiles.append(row)
    W, Hh = tiles[0][0].size
    sheet = Image.new('RGB', (W * len(views), Hh * 2))
    for i, row in enumerate(tiles):
        for j, im in enumerate(row):
            sheet.paste(im, (j * W, i * Hh))
    sheet.save(a.out); print('wrote', a.out)


if __name__ == '__main__':
    main()
