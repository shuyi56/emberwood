"""Render the ponytail's evaluated hair on the creator head and mannequin the curtain-bangs threads use
(blender/hair/curtain/build.py: its scene, lights and orthographic cameras), clay, Cycles, no denoise.

    python3 tools/hair/pony_render.py HAIR.npz TIE.npz OUT [--views front,sideL,back] [--size 640] [--samples 16]

HAIR.npz: P (points, HH) and n (points per hair), as pony_blender_interp.py writes; TIE.npz: pony_tie.py's cord.
The head, ears, eyes and body come from the curtain bangs' guides file (foundations-v/guides-v46m.npz). Each view is
cached on the hair, tie, view, size and samples.
"""
import hashlib, json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'blender', 'hair', 'curtain'))
import build as CB
M = 0.219
BASE = '/mnt/project-files/hair-rebuild/curtain-bangs/foundations-v/guides-v46m.npz'


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('hair'); ap.add_argument('tie'); ap.add_argument('out')
    ap.add_argument('--views', default='front,sideL,back'); ap.add_argument('--size', type=int, default=640)
    ap.add_argument('--samples', type=int, default=16); ap.add_argument('--frame', default='0.235,-0.19')
    ap.add_argument('--every', type=int, default=1)
    a = ap.parse_args()
    import bpy
    os.makedirs(a.out, exist_ok=True)
    key = hashlib.md5(open(a.hair, 'rb').read() + open(a.tie, 'rb').read() + open(__file__, 'rb').read() + repr(a.every).encode()).hexdigest()[:12]
    t0 = time.time()
    d = dict(np.load(BASE))
    sc = CB.scene(bpy, d, 'none')
    H = np.load(a.hair); P = H['P'] * M; n = H['n']; o = np.r_[0, np.cumsum(n)]
    keep = np.arange(0, len(n), a.every)
    hm = CB.material(bpy, 'hairclay', (0.36, 0.24, 0.17), 0.5)
    cu = bpy.data.hair_curves.new('pony'); cu.add_curves([int(n[i]) for i in keep])
    cu.position_data.foreach_set('vector', np.concatenate([P[o[i]:o[i + 1]] for i in keep]).astype(np.float32).ravel())
    rad = np.full(int(n[keep].sum()), 0.00004 * max(1.0, a.every ** 0.5), np.float32)
    if 'taper' in H.files:
        # tapered tips (John 2026-12-14, layered ends reading as a shelf): the hairs flagged in 'taper' thin over their
        # last TAPER_MM to TAPER_TIP of the radius, as a groom's root-to-tip width ramp does (Blender's Set Hair Curve
        # Profile, XGen's width ramp); point-cut or natural ends are finer than the shaft, a blunt cut is not
        TAPER_MM, TAPER_TIP = 15.0, 0.25
        tp = H['taper'].astype(bool); fac = []
        for i in keep:
            Q = P[o[i]:o[i + 1]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
            u = np.clip((s[-1] - s) / (TAPER_MM * 0.001), 0, 1) if tp[i] else np.ones(len(Q))
            fac.append(TAPER_TIP + (1 - TAPER_TIP) * u)
        rad = rad * np.concatenate(fac).astype(np.float32)
    if 'radius' in cu.attributes:
        cu.attributes['radius'].data.foreach_set('value', rad)
    else:
        r = cu.attributes.new('radius', 'FLOAT', 'POINT'); r.data.foreach_set('value', rad)
    ob = bpy.data.objects.new('pony', cu); bpy.context.collection.objects.link(ob); cu.materials.append(hm)
    # the tie: its cord centreline as a curve with a 2 mm round bevel
    T = np.load(a.tie); C = T['C'] * M
    tc = bpy.data.curves.new('tie', 'CURVE'); tc.dimensions = '3D'; tc.bevel_depth = float(T['radius']) * M; tc.bevel_resolution = 4
    sp = tc.splines.new('POLY'); sp.points.add(len(C) - 1)
    for p, c in zip(sp.points, C):
        p.co = (*c, 1)
    to = bpy.data.objects.new('tie', tc); bpy.context.collection.objects.link(to); tc.materials.append(CB.material(bpy, 'tie', (0.55, 0.08, 0.08), 0.5))
    times = {'scene': round(time.time() - t0, 1)}
    sc.cycles.samples = a.samples
    frame = tuple(float(v) for v in a.frame.split(','))
    outs = []
    for v in a.views.split(','):
        png = os.path.join(a.out, 'r-%s-%s-%d-%d.png' % (key, v, a.size, a.samples))
        if not os.path.exists(png):
            t = time.time(); CB.place_camera(sc, CB.VIEWS[v], frame)
            sc.render.resolution_x = int(a.size * 0.62); sc.render.resolution_y = a.size; sc.camera.data.sensor_fit = 'VERTICAL'
            sc.render.filepath = png; bpy.ops.render.render(write_still=True); times[v] = round(time.time() - t, 1)
        else:
            times[v] = 'cached'
        outs.append(png)
    from PIL import Image, ImageDraw
    ims = [Image.open(p).convert('RGB') for p in outs]
    sheet = Image.new('RGB', (sum(i.width for i in ims), ims[0].height + 28), (255, 255, 255)); x = 0
    for v, im in zip(a.views.split(','), ims):
        sheet.paste(im, (x, 28)); ImageDraw.Draw(sheet).text((x + 8, 8), v, fill=(0, 0, 0)); x += im.width
    sheet.save(os.path.join(a.out, 'sheet.png')); print(json.dumps(times))


if __name__ == '__main__':
    main()
