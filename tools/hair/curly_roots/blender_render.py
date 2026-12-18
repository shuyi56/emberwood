"""Blender clay render of a curly-roots study groom (curtain.py's fibres.npz, or any lines file of the same shape) on
the creator head and mannequin the curtain-bangs threads use (blender/hair/curtain/build.py: its scene, lights and
orthographic cameras). Cycles, no denoise (the denoiser fuses sub-pixel hairs into ribbons).

    python3 tools/hair/curly_roots/blender_render.py FIBRES.npz --out OUT [--views front,front34L,sideL,back]
            [--size 640] [--samples 16] [--children 40]

FIBRES.npz: paths (lines, nodes, 3) in HH, nan-padded past each line's end, and hairs (real hairs per line).
Each line is drawn as CHILDREN fibres spread across it and gathered toward it at the tip:
  - spread: Gaussian, sigma SPREAD_MM square to the line. The full solve's lines stand for patches of scalp about
    7.5 mm across (1066 lines over about 60,000 mm^2 of scalp), so sigma is a third of that (DRAFT).
  - grown in from nothing over the first 10 mm, so the roots stay on the scalp (groom_full_render.py's rule).
  - clump: children gather to CLUMP of the way to their line at the tip (render.py CLUMP, the creator's clump
    profile, hair-building-guide.md "Drape" 5).
  - width: the drawn children carry the line's real hairs, so the radius is 40 um (an 80 um hair, Robbins ch. 1)
    times the hairs each child stands for (coverage is count times width): the coverage comes from the hair count, not a slider.
Stages: the children (cached npz, keyed on the lines and these settings) and each view's image (keyed on the children,
the view, size, samples and this file), so a new view or size rebuilds nothing else.
"""
import hashlib, json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'blender', 'hair', 'curtain'))
import build as CB
M = 0.219                                   # metres per HH
MM = 1 / 219.0
BASE = '/mnt/project-files/hair-rebuild/curtain-bangs/foundations-v/guides-v46m.npz'
SPREAD_MM = 2.5                             # DRAFT, see above
CLUMP = 0.55                                # render.py CLUMP (EXPERIMENTAL there)
HAIR_R_M = 0.00004                          # 80 um hair (Robbins), radius in metres
NODES = 48


def children(paths, hairs, k, seed=7):
    rng = np.random.default_rng(seed); P = []; R = []
    for p, h in zip(paths, hairs):
        p = p[~np.isnan(p).any(1)]
        if len(p) < 3:
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = np.linspace(0, s[-1], NODES)
        q = np.c_[[np.interp(t, s, p[:, j]) for j in range(3)]].T
        T = np.gradient(q, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
        grow = np.clip(t / (10 * MM), 0, 1)[:, None]
        clump = 1 - CLUMP * (t / s[-1])[:, None]
        for c in range(k):
            r = rng.normal(size=3) * SPREAD_MM * MM
            off = r - (T @ r)[:, None] * T                     # square to the line at every node
            P.append(q + off * grow * clump)
        R += [HAIR_R_M * max(1.0, h / k)] * k                  
    return np.array(P, np.float32), np.array(R, np.float32)


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('fibres'); ap.add_argument('--out', required=True)
    ap.add_argument('--views', default='front,front34L,sideL,back'); ap.add_argument('--size', type=int, default=640)
    ap.add_argument('--samples', type=int, default=16); ap.add_argument('--children', type=int, default=40)
    ap.add_argument('--frame', default='0.245,-0.235')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); times = {}
    t0 = time.time()
    raw = open(a.fibres, 'rb').read()
    ck = hashlib.md5(raw + repr((a.children, SPREAD_MM, CLUMP, HAIR_R_M, NODES)).encode()).hexdigest()[:12]
    cpath = os.path.join(a.out, 'children-%s.npz' % ck)
    if os.path.exists(cpath):
        C = np.load(cpath); P, R = C['P'], C['R']; times['children'] = 'cached'
    else:
        F = np.load(a.fibres); P, R = children(F['paths'], F['hairs'], a.children)
        np.savez_compressed(cpath, P=P, R=R); times['children'] = round(time.time() - t0, 1)
    key = hashlib.md5((ck + a.frame).encode() + open(__file__, 'rb').read()).hexdigest()[:12]
    views = a.views.split(','); pngs = [os.path.join(a.out, 'r-%s-%s-%d-%d.png' % (key, v, a.size, a.samples)) for v in views]
    if not all(os.path.exists(p) for p in pngs):
        import bpy
        t = time.time(); d = dict(np.load(BASE)); sc = CB.scene(bpy, d, 'none')
        hm = CB.material(bpy, 'hairclay', (0.36, 0.24, 0.17), 0.5)
        cu = bpy.data.hair_curves.new('study'); cu.add_curves([NODES] * len(P))
        cu.position_data.foreach_set('vector', (P.reshape(-1, 3) * M).astype(np.float32).ravel())
        rad = np.repeat(R, NODES).astype(np.float32)
        if 'radius' in cu.attributes:
            cu.attributes['radius'].data.foreach_set('value', rad)
        else:
            cu.attributes.new('radius', 'FLOAT', 'POINT').data.foreach_set('value', rad)
        ob = bpy.data.objects.new('study', cu); bpy.context.collection.objects.link(ob); cu.materials.append(hm)
        sc.cycles.samples = a.samples; times['scene'] = round(time.time() - t, 1)
        frame = tuple(float(v) for v in a.frame.split(','))
        for v, png in zip(views, pngs):
            if os.path.exists(png):
                times[v] = 'cached'; continue
            t = time.time(); CB.place_camera(sc, CB.VIEWS[v], frame)
            sc.render.resolution_x = int(a.size * 0.8); sc.render.resolution_y = a.size; sc.camera.data.sensor_fit = 'VERTICAL'
            sc.render.filepath = png; bpy.ops.render.render(write_still=True); times[v] = round(time.time() - t, 1)
    from PIL import Image, ImageDraw
    ims = [Image.open(p).convert('RGB') for p in pngs]
    sheet = Image.new('RGB', (sum(i.width for i in ims), ims[0].height + 28), (255, 255, 255)); x = 0
    for v, im in zip(views, ims):
        sheet.paste(im, (x, 28)); ImageDraw.Draw(sheet).text((x + 8, 8), v, fill=(0, 0, 0)); x += im.width
    sheet.save(os.path.join(a.out, 'sheet.png')); print(json.dumps(times))


if __name__ == '__main__':
    main()
