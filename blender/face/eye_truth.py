"""The solved eye, ray traced in Cycles: the ground truth the Face Creator's shading is checked against.

    python3 rq_run.py -- blender/face/eye_truth.py --scene BUNDLE.npz --out DIR [--size 1200] [--samples 192] [--tag NAME]

BUNDLE is written by tools/face-creator/eye_truth_export.py (the skin round one eye with the lining's weights, the
eyeball, the page's lights). Draws two orthographic views from the front: the whole eye (44 mm wide) and the inner
corner (16 mm wide). John 2026-12-18: "show me the ray traced eye as ground truth", "use blender".

What is modelled, so the picture is read for what it shows:
  - light: the page's key and fill as suns (key 8 degrees across, a soft edge) and its sky as a uniform world; shadows,
    occlusion and bounce are traced (4 bounces), which the page does not do;
  - skin: one albedo (the lit lid skin of John's photo, sRGB 229, 172, 140) with subsurface scatter; no skin texture;
  - lining (conjunctiva, caruncle, the lid edges' back rows): the skin's albedo times the page's tints, under a clear
    coat as smooth as the tear film;
  - eyeball: white, a flat iris colour inside 5.85 mm and a pupil inside 2 mm (by angle from the eye's axis), under the
    same coat. The cornea does not refract and the iris has no relief: EXPERIMENTAL stand-ins, the eye's own painting
    is the page's.
"""
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d  # noqa: E731
B = np.load(opt('--scene'), allow_pickle=False); OUT = opt('--out', '.'); SIZE = int(opt('--size', '1200')); SAMPLES = int(opt('--samples', '192'))
TAG = opt('--tag', os.path.splitext(os.path.basename(opt('--scene')))[0]); os.makedirs(OUT, exist_ok=True)
MM = 0.001
CONJ_TINT, CAR_TINT = np.array([0.98, 0.32, 0.22]), np.array([0.63, 0.39, 0.31])      # (apply-solved-head.py's, from John's photo)
lin = lambda c: np.where(np.asarray(c, float) / 255 <= 0.04045, np.asarray(c, float) / 255 / 12.92, ((np.asarray(c, float) / 255 + 0.055) / 1.055) ** 2.4)  # noqa: E731
SKIN = lin([229, 172, 140]); WHITE = lin([236, 230, 222]); IRIS = lin([110, 95, 190]); PUPIL = np.array([0.005, 0.005, 0.005])
to_b = lambda p: np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) * MM      # (page frame, y up and z forward, to Blender's z up)  # noqa: E731

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def mesh(name, V, F, col, wet):
    me = bpy.data.meshes.new(name); me.from_pydata(to_b(V).tolist(), [], F.tolist()); me.update()
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    ca = me.color_attributes.new('albedo', 'FLOAT_COLOR', 'POINT'); ca.data.foreach_set('color', np.c_[col, np.ones(len(col))].astype(np.float32).ravel())
    wa = me.attributes.new('wet', 'FLOAT', 'POINT'); wa.data.foreach_set('value', wet.astype(np.float32))
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); return ob


def material(name, rough, sss):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; bs = nt.nodes['Principled BSDF']
    a = nt.nodes.new('ShaderNodeAttribute'); a.attribute_name = 'albedo'; w = nt.nodes.new('ShaderNodeAttribute'); w.attribute_name = 'wet'
    nt.links.new(a.outputs['Color'], bs.inputs['Base Color'])
    mr = nt.nodes.new('ShaderNodeMapRange'); mr.inputs['From Min'].default_value = 0.0; mr.inputs['From Max'].default_value = 1.0; mr.inputs['To Min'].default_value = rough; mr.inputs['To Max'].default_value = 0.03
    nt.links.new(w.outputs['Fac'], mr.inputs['Value']); nt.links.new(mr.outputs['Result'], bs.inputs['Roughness'])

    def put(names, v, link=None):
        for n in names:
            if n in bs.inputs:
                if link is not None: nt.links.new(link, bs.inputs[n])
                else: bs.inputs[n].default_value = v
                return
    put(['Coat Weight', 'Clearcoat'], 0.0, w.outputs['Fac']); put(['Coat Roughness', 'Clearcoat Roughness'], 0.03); put(['Coat IOR'], 1.336); put(['IOR'], 1.4)
    if sss > 0:
        put(['Subsurface Weight', 'Subsurface'], sss); put(['Subsurface Radius'], (1.0, 0.35, 0.2)); put(['Subsurface Scale'], 1.5 * MM)      # (skin's scatter, red furthest: about 1.5 mm; EXPERIMENTAL, no fitted profile)
    return m


conj = np.clip(B['conj'], 0, 1); car = np.clip(B['car'], 0, 1)
tint = 1 + (CONJ_TINT - 1) * conj[:, None]; tint = tint + (CAR_TINT - tint) * car[:, None]
skin = mesh('skin', B['V'], B['F'], SKIN * tint, np.maximum(np.where(conj > 0.5, conj, 0), car)); skin.data.materials.append(material('skin', 0.62, 0.2))
ang = B['ang']; r = float(B['r']); rad = np.radians(ang) * r      # (mm along the ball from the eye's axis)
s = lambda e0, e1, x: np.clip((x - e0) / (e1 - e0), 0, 1) ** 2 * (3 - 2 * np.clip((x - e0) / (e1 - e0), 0, 1))  # noqa: E731
ecol = PUPIL + (IRIS - PUPIL) * s(1.9, 2.2, rad)[:, None]; ecol = ecol + (WHITE - ecol) * s(5.7, 6.0, rad)[:, None]
eye = mesh('eye', B['EV'], B['EF'], ecol, np.ones(len(ang))); eye.data.materials.append(material('eye', 0.03, 0.0))

L = json.loads(str(B['lights']))
for k, ang_deg in (('key', 8.0), ('fill', 30.0)):
    d = to_b(np.array(L[k]['d'], float)) / MM; d = Vector(d).normalized(); ld = bpy.data.lights.new(k, 'SUN'); ld.energy = L[k]['i']; ld.angle = np.radians(ang_deg)
    lo = bpy.data.objects.new(k, ld); sc.collection.objects.link(lo); lo.location = d; lo.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()      # (a sun shines along its -Z: its +Z points back at the light)
w = bpy.data.worlds.new('sky'); w.use_nodes = True; w.node_tree.nodes['Background'].inputs['Color'].default_value = (1, 1, 1, 1); w.node_tree.nodes['Background'].inputs['Strength'].default_value = L['hemi']; sc.world = w

sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = SAMPLES; sc.cycles.max_bounces = 4
sc.cycles.use_denoising = True
try: sc.cycles.denoiser = 'OPENIMAGEDENOISE'
except Exception: pass
names = [i.identifier for i in sc.view_settings.bl_rna.properties['view_transform'].enum_items]; sc.view_settings.view_transform = 'AgX' if 'AgX' in names else 'Filmic'
sc.render.image_settings.file_format = 'PNG'; sc.render.film_transparent = False
cd = bpy.data.cameras.new('cam'); cd.type = 'ORTHO'; cam = bpy.data.objects.new('cam', cd); sc.collection.objects.link(cam); sc.camera = cam
c = np.array(B['c'], float); side = np.sign(c[0]) or 1.0
for shot, centre, width, asp in (('eye', c + np.array([0, 0.0, 0]), 44.0, 0.66), ('corner', c + np.array([-side * 9.5, -1.0, 0]), 16.0, 0.75)):
    p = Vector(to_b(centre + np.array([0, 0, 300.0])).tolist()); t = Vector(to_b(centre).tolist()); cam.location = p; cam.rotation_euler = (t - p).to_track_quat('-Z', 'Y').to_euler()
    cd.ortho_scale = width * MM; cd.clip_start = 0.01; cd.clip_end = 2.0; sc.render.resolution_x = SIZE; sc.render.resolution_y = int(SIZE * asp); sc.render.resolution_percentage = 100
    sc.render.filepath = os.path.join(OUT, 'eye-truth-%s-%s.png' % (TAG, shot)); bpy.ops.render.render(write_still=True); print('wrote', sc.render.filepath)
