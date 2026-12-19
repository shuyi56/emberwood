"""Cycles render of hair_rt's swatches (tools/hair/hair_rt_swatch.py), for the hair_rt check against Cycles.

    python3 rq_run.py --quality check -- blender/hair/hair_rt_swatch.py --npz OUT/swatch.npz [--samples 256] --out DIR

The same fibres (curves, the same radius), the Principled Hair BSDF in its absorption parametrisation with each
patch's sigma_a, roughness 0.3, radial roughness 0.3, coat 0, IOR 1.55, offset 2 deg (hair_rt's Chiang et al. 2016
settings), the same white card, a sun of 8 deg half angle at the same direction and irradiance, a uniform world. No
denoiser, Standard view transform, deep bounces. Writes DIR/cycles.json: each patch's mean linear RGB and CIELAB
against the card, the same measure hair_rt_swatch.py reads.
"""
import json
import math
import os
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d  # noqa: E731
NPZ, OUT, SAMPLES = opt('--npz'), opt('--out', 'out'), int(opt('--samples', 256))
S = 0.001                     # mm to m


def lab(rgb, white):
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    XYZ = M @ np.asarray(rgb); W = M @ np.asarray(white)
    f = lambda t: np.where(t > 216 / 24389, np.cbrt(t), (24389 / 27 * t + 16) / 116)  # noqa: E731
    fx, fy, fz = f(XYZ / W)
    return [float(116 * fy - 16), float(500 * (fx - fy)), float(200 * (fy - fz))]


def main():
    os.makedirs(OUT, exist_ok=True)
    d = np.load(NPZ)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.samples = SAMPLES; sc.cycles.use_denoising = False
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.max_bounces = 64; sc.cycles.glossy_bounces = 64; sc.cycles.transmission_bounces = 64
    sc.cycles.diffuse_bounces = 8; sc.cycles.transparent_max_bounces = 64
    sc.cycles.sample_clamp_direct = 0; sc.cycles.sample_clamp_indirect = 0
    sc.view_settings.view_transform = 'Standard'; sc.view_settings.look = 'None'
    sc.render.resolution_x = int(d['w']); sc.render.resolution_y = int(d['h']); sc.render.resolution_percentage = 100
    P, sig, start, r = d['p'], d['sig'], d['start'], d['r']
    names = [str(x) for x in d['names']]
    nper = np.diff(start)
    # one curves object per patch, so each has its own absorption
    pb = d['patch_boxes']
    pid = np.array([int(np.argmax([(b[0] - 4 <= P[s, 0] <= b[1] + 4) for b in pb[:-1]])) for s in start[:-1]])
    for k, name in enumerate(names):
        idx = np.where(pid == k)[0]
        cv = bpy.data.hair_curves.new('swatch%d' % k) if hasattr(bpy.data, 'hair_curves') else bpy.data.curves.new('swatch%d' % k, 'CURVES')
        cv.add_curves([int(nper[i]) for i in idx])
        pts = np.concatenate([P[start[i]:start[i + 1]] for i in idx]) * S
        cv.attributes['position'].data.foreach_set('vector', pts.astype(np.float32).ravel())
        rad = np.concatenate([np.full(nper[i], r[i] * S) for i in idx]).astype(np.float32)
        cv.attributes['radius'].data.foreach_set('value', rad) if 'radius' in cv.attributes else None
        if 'radius' not in cv.attributes:
            a = cv.attributes.new('radius', 'FLOAT', 'POINT'); a.data.foreach_set('value', rad)
        ob = bpy.data.objects.new('swatch%d' % k, cv); sc.collection.objects.link(ob)
        m = bpy.data.materials.new('hair%d' % k); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
        out = nt.nodes.new('ShaderNodeOutputMaterial'); bs = nt.nodes.new('ShaderNodeBsdfHairPrincipled')
        if hasattr(bs, 'model'):
            bs.model = 'CHIANG'
        bs.parametrization = 'ABSORPTION'
        s = sig[start[idx[0]]]
        bs.inputs['Absorption Coefficient'].default_value = (float(s[0]), float(s[1]), float(s[2]))
        for key, val in (('Roughness', 0.3), ('Radial Roughness', 0.3), ('Coat', 0.0), ('IOR', 1.55), ('Offset', math.radians(2.0))):
            if key in bs.inputs:
                bs.inputs[key].default_value = val
        nt.links.new(bs.outputs[0], out.inputs['Surface'])
        ob.data.materials.append(m)
    # the white card
    me = bpy.data.meshes.new('card'); me.from_pydata((d['tri_v'] * S).tolist(), [], d['tri_f'].tolist())
    card = bpy.data.objects.new('card', me); sc.collection.objects.link(card)
    m = bpy.data.materials.new('white'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial'); df = nt.nodes.new('ShaderNodeBsdfDiffuse')
    df.inputs['Color'].default_value = (1, 1, 1, 1); df.inputs['Roughness'].default_value = 0.0
    nt.links.new(df.outputs[0], out.inputs['Surface']); me.materials.append(m)
    # light
    L = np.array(d['light'], float); L /= np.linalg.norm(L)
    sun = bpy.data.lights.new('sun', 'SUN'); sun.energy = float(d['sun_e']); sun.angle = math.radians(16.0)
    so = bpy.data.objects.new('sun', sun); sc.collection.objects.link(so)
    so.rotation_mode = 'QUATERNION'
    import mathutils
    so.rotation_quaternion = mathutils.Vector((0, 0, 1)).rotation_difference(mathutils.Vector(tuple(L)))
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
    w.node_tree.nodes['Background'].inputs['Color'].default_value = (1, 1, 1, 1)
    w.node_tree.nodes['Background'].inputs['Strength'].default_value = float(d['sky'])
    # camera: orthographic, looking +y, framing the box
    box = d['box'] * S
    cam = bpy.data.cameras.new('cam'); cam.type = 'ORTHO'; cam.ortho_scale = float(box[1] - box[0])
    cam.clip_start = 0.001; cam.clip_end = 10.0
    co = bpy.data.objects.new('cam', cam); sc.collection.objects.link(co); sc.camera = co
    co.location = (float(0.5 * (box[0] + box[1])), -2.0, float(0.5 * (box[2] + box[3])))
    co.rotation_euler = (math.pi / 2, 0, 0)
    sc.render.image_settings.file_format = 'OPEN_EXR'; sc.render.image_settings.color_depth = '32'
    path = os.path.join(OUT, 'cycles.exr'); sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(path)
    W, H = im.size
    px = np.array(im.pixels[:], np.float32).reshape(H, W, 4)[::-1, :, :3]
    ppm = W / float(d['box'][1] - d['box'][0])
    bx = d['box']

    def mean(b):
        i0 = int((b[0] - bx[0]) * ppm); i1 = int((b[1] - bx[0]) * ppm)
        j0 = int((bx[3] - b[3]) * ppm); j1 = int((bx[3] - b[2]) * ppm)
        return px[j0:j1, i0:i1].reshape(-1, 3).mean(0)
    white = mean(pb[-1])
    rep = {'white': white.tolist()}
    for k, name in enumerate(names):
        mm = mean(pb[k]); rep[name] = dict(rgb=mm.tolist(), lab=lab(mm, white))
    json.dump(rep, open(os.path.join(OUT, 'cycles.json'), 'w'), indent=1)
    print(json.dumps(rep))


if __name__ == '__main__':
    main()
