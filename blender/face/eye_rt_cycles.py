"""The eye ray tracer's benchmark in Cycles: the same scene (tools/solvers/face/eye_rt/scene.py), the same cameras,
lights and output size, rendered by Blender's path tracer, so eye_rt's speed and look can be judged against it.

    python3 rq_run.py -- blender/face/eye_rt_cycles.py --scene DIR --out OUT [--size 1200] [--samples 64] [--views eye,iris]
        [--mnee] [--denoise] [--threads N] [--seed N]
    (or with Blender as a Python module: python blender/face/eye_rt_cycles.py --scene DIR ...)

Writes OUT/<view>.f32 (linear RGB, rows top down, the layout eye_rt writes) and OUT/cycles.json (seconds per view,
build seconds, samples, device, Blender version, settings).

How each part of the scene is built, and where it differs from eye_rt (so a gap in the pictures is read right):
  - skin: Principled, the scene's albedo per point, roughness 0.62, IOR 1.4, and a clear coat (IOR 1.336, roughness
    0.03) weighted by the wetness; no subsurface scatter (eye_truth.py has 0.2; eye_rt has none, so both have none);
  - lashes: Principled, dark, roughness 0.35, IOR 1.55;
  - white: a diffuse white under a clear coat (IOR 1.336), no base specular; its inside (where a ray in the cornea
    meets it) the chamber wall's colour;
  - cornea: a closed glass solid, IOR 1.376 (front conicoid, back sphere, the wall between their rims). Its front
    reflects at 1.376 (2.5 % head-on), where eye_rt reflects at the tear film's 1.336 (2.1 %): Cycles has no way to put
    a thinner film's reflection on a glass. The white laps over its rim by a weight per point (the scene's limbus band);
  - aqueous: the cornea's back faces carry the index ratio 1.376 / 1.336 (Cycles has no nested media, so it takes the
    chamber for air; with that ratio a ray bends and reflects at the back as it would into the aqueous). A first try
    with a second glass solid 2 um behind the cornea gave a false second catchlight from the air gap's two surfaces;
  - iris: a diffuse disc with the scene's albedo and its relief as a bump (0.25 mm), behind the chamber;
  - light: the page's suns with their angles, the uniform sky; --mnee turns on Cycles' shadow caustics (manifold next
    event estimation) from the suns through the cornea onto the iris and white.
"""
import json
import math
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d  # noqa: E731
SC = opt('--scene'); OUT = opt('--out', '.'); SIZE = int(opt('--size', '1200')); SAMPLES = int(opt('--samples', '64'))
VIEWS = opt('--views', 'eye,iris').split(','); MNEE = '--mnee' in argv; DENOISE = '--denoise' in argv; THREADS = int(opt('--threads', '0')); SEED = int(opt('--seed', '0'))
os.makedirs(OUT, exist_ok=True)
S = json.load(open(os.path.join(SC, 'scene.json')))
T0 = time.time()


def arr(name):
    f = S['files'][name]; a = np.fromfile(os.path.join(SC, f['file']), np.float32 if f['dtype'] == 'f32' else np.uint32)
    return a.reshape(f['shape'])


bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.unit_settings.system = 'NONE'      # one Blender unit is one mm


def mesh(name, V, F):
    me = bpy.data.meshes.new(name); me.from_pydata(V.astype(float).tolist(), [], F.astype(int).tolist()); me.update()
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    ob = bpy.data.objects.new(name, me); sc.collection.objects.link(ob); return ob


def principled(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; return m, nt, nt.nodes['Principled BSDF']


def put(bs, names, v):
    for n in names:
        if n in bs.inputs: bs.inputs[n].default_value = v; return


# skin
V, F = arr('skin_v'), arr('skin_f'); alb = arr('skin_albedo'); wet = arr('skin_wet')
skin = mesh('skin', V, F)
ca = skin.data.color_attributes.new('albedo', 'FLOAT_COLOR', 'POINT'); ca.data.foreach_set('color', np.c_[alb, np.ones(len(alb))].astype(np.float32).ravel())
wa = skin.data.attributes.new('wet', 'FLOAT', 'POINT'); wa.data.foreach_set('value', wet.astype(np.float32))
M = S['materials']
m, nt, bs = principled('skin')
a = nt.nodes.new('ShaderNodeAttribute'); a.attribute_name = 'albedo'; nt.links.new(a.outputs['Color'], bs.inputs['Base Color'])
w = nt.nodes.new('ShaderNodeAttribute'); w.attribute_name = 'wet'; nt.links.new(w.outputs['Fac'], bs.inputs['Coat Weight'])
put(bs, ['Roughness'], M['skin']['roughness']); put(bs, ['IOR'], M['skin']['ior']); put(bs, ['Coat Roughness'], M['skin']['wet_roughness']); put(bs, ['Coat IOR'], M['skin']['coat_ior'])
skin.data.materials.append(m)
# lashes
lash = mesh('lash', arr('lash_v'), arr('lash_f'))
m, nt, bs = principled('lash'); put(bs, ['Base Color'], list(M['lash']['colour']) + [1.0]); put(bs, ['Roughness'], M['lash']['roughness']); put(bs, ['IOR'], M['lash']['ior'])
lash.data.materials.append(m)

# the eye
E = S['eye']; O = S['optics']; c = np.array(E['centre']); ex, ey, ez = (np.array(E[k]) for k in ('ex', 'ey', 'ez'))
loc = lambda P: np.c_[(P - c) @ ex, (P - c) @ ey, (P - c) @ ez]  # noqa: E731
sclera_col = list(O['sclera_lin']) + [1.0]; rim_col = list(O['rim']) + [1.0]


def sclera_material():
    m, nt, bs = principled('sclera'); put(bs, ['Base Color'], sclera_col); put(bs, ['Roughness'], 1.0); put(bs, ['Specular IOR Level'], 0.0)
    put(bs, ['Coat Weight'], 1.0); put(bs, ['Coat Roughness'], 0.0); put(bs, ['Coat IOR'], O['n_tear'])
    return m, nt, bs


m, nt, bs = sclera_material()
geo = nt.nodes.new('ShaderNodeNewGeometry'); dif = nt.nodes.new('ShaderNodeBsdfDiffuse'); dif.inputs['Color'].default_value = rim_col
mix = nt.nodes.new('ShaderNodeMixShader'); out = nt.nodes['Material Output']
nt.links.new(geo.outputs['Backfacing'], mix.inputs['Fac']); nt.links.new(bs.outputs['BSDF'], mix.inputs[1]); nt.links.new(dif.outputs['BSDF'], mix.inputs[2]); nt.links.new(mix.outputs['Shader'], out.inputs['Surface'])
scl = mesh('sclera', arr('eye_sclera_v'), arr('eye_sclera_f')); scl.data.materials.append(m)

cor = mesh('cornea', arr('eye_cornea_v'), arr('eye_cornea_f'))
Lc = loc(arr('eye_cornea_v')); rr = np.hypot(Lc[:, 0], Lc[:, 1])
t = np.clip((rr - (O['limbus_r'] - O['limbus_w'])) / O['limbus_w'], 0, 1); lim = np.where(Lc[:, 2] >= E['zl'] - 1e-3, t * t * (3 - 2 * t), 0.0)
la = cor.data.attributes.new('lim', 'FLOAT', 'POINT'); la.data.foreach_set('value', lim.astype(np.float32))


def glass(name, ior, white=False):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; nt.nodes.remove(nt.nodes['Principled BSDF'])
    g = nt.nodes.new('ShaderNodeBsdfGlass'); g.inputs['IOR'].default_value = ior; g.inputs['Roughness'].default_value = 0.0
    if not white:
        nt.links.new(g.outputs['BSDF'], nt.nodes['Material Output'].inputs['Surface']); return m
    ws = nt.nodes.new('ShaderNodeBsdfPrincipled'); put(ws, ['Base Color'], sclera_col); put(ws, ['Roughness'], 1.0); put(ws, ['Specular IOR Level'], 0.0); put(ws, ['Coat Weight'], 1.0); put(ws, ['Coat Roughness'], 0.0); put(ws, ['Coat IOR'], O['n_tear'])
    at = nt.nodes.new('ShaderNodeAttribute'); at.attribute_name = 'lim'; mx = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(at.outputs['Fac'], mx.inputs['Fac']); nt.links.new(g.outputs['BSDF'], mx.inputs[1]); nt.links.new(ws.outputs['BSDF'], mx.inputs[2]); nt.links.new(mx.outputs['Shader'], nt.nodes['Material Output'].inputs['Surface'])
    return m


# the back of the cornea is its own material with the index ratio cornea to aqueous (1.376 / 1.336): Cycles takes the
# chamber behind it for air, so a ray leaving the cornea there bends as it would into the aqueous, and the faint
# reflection there (0.02 %) is right. No air gap, no second solid, no false second catchlight.
cor.data.materials.append(glass('cornea', O['n_cornea'], white=True)); cor.data.materials.append(glass('cornea-back', O['n_cornea'] / O['n_aqueous']))
cent = np.zeros(len(cor.data.polygons) * 3); cor.data.polygons.foreach_get('center', cent); Lf = loc(cent.reshape(-1, 3))
rf = np.hypot(Lf[:, 0], Lf[:, 1]); zb_s = E['zb'] - (O['back_R'] - np.sqrt(np.maximum(O['back_R'] ** 2 - rf ** 2, 0)))      # (the back sphere's height at each face)
cor.data.polygons.foreach_set('material_index', (np.abs(Lf[:, 2] - zb_s) < 0.01).astype(int))
cor.data.update()

IV = arr('eye_iris_v'); iris = mesh('iris', IV, arr('eye_iris_f')); Li = loc(IV); half = S['iris']['half']
uv = iris.data.uv_layers.new(name='UVMap'); uvs = np.c_[(Li[:, 0] + half) / (2 * half), (Li[:, 1] + half) / (2 * half)]
loops = np.zeros(len(iris.data.loops), int); iris.data.loops.foreach_get('vertex_index', loops); uv.data.foreach_set('uv', uvs[loops].astype(np.float32).ravel())
m = bpy.data.materials.new('iris'); m.use_nodes = True; nt = m.node_tree; nt.nodes.remove(nt.nodes['Principled BSDF'])
d = nt.nodes.new('ShaderNodeBsdfDiffuse'); comb = nt.nodes.new('ShaderNodeCombineColor')
for ch in 'rgb':
    im = bpy.data.images.load(os.path.join(SC, 'iris_albedo_%s.png' % ch)); im.colorspace_settings.name = 'Non-Color'
    tx = nt.nodes.new('ShaderNodeTexImage'); tx.image = im; tx.interpolation = 'Linear'; tx.extension = 'EXTEND'
    nt.links.new(tx.outputs['Color'], comb.inputs['RGB'.index(ch.upper())])
nt.links.new(comb.outputs['Color'], d.inputs['Color'])
hi = bpy.data.images.load(os.path.join(SC, 'iris_height.png')); hi.colorspace_settings.name = 'Non-Color'
th = nt.nodes.new('ShaderNodeTexImage'); th.image = hi; th.interpolation = 'Linear'; bump = nt.nodes.new('ShaderNodeBump')
bump.inputs['Distance'].default_value = O['relief_mm']; bump.inputs['Strength'].default_value = 1.0
nt.links.new(th.outputs['Color'], bump.inputs['Height']); nt.links.new(bump.outputs['Normal'], d.inputs['Normal'])
nt.links.new(d.outputs['BSDF'], nt.nodes['Material Output'].inputs['Surface']); iris.data.materials.append(m)

# lights and sky
for L in S['lights']:
    ld = bpy.data.lights.new(L['name'], 'SUN'); ld.energy = L['irradiance']; ld.angle = math.radians(L['angle_deg'])
    if MNEE and hasattr(ld.cycles, 'is_caustics_light'): ld.cycles.is_caustics_light = True
    lo = bpy.data.objects.new(L['name'], ld); sc.collection.objects.link(lo); dv = Vector(L['dir']).normalized()
    lo.rotation_euler = dv.to_track_quat('Z', 'Y').to_euler()      # (a sun shines along its -Z)
if MNEE:
    cor.cycles.is_caustics_caster = True
    for ob in (iris, scl): ob.cycles.is_caustics_receiver = True
wd = bpy.data.worlds.new('sky'); wd.use_nodes = True; bg = wd.node_tree.nodes['Background']; bg.inputs['Color'].default_value = (1, 1, 1, 1); bg.inputs['Strength'].default_value = S['sky']['radiance']; sc.world = wd

cy = sc.cycles
sc.render.engine = 'CYCLES'; cy.device = 'CPU'; cy.samples = SAMPLES; cy.use_adaptive_sampling = False
cy.max_bounces = 8; cy.diffuse_bounces = 3; cy.glossy_bounces = 4; cy.transmission_bounces = 8; cy.transparent_max_bounces = 8
cy.caustics_reflective = True; cy.caustics_refractive = True; cy.blur_glossy = 0.0; cy.sample_clamp_direct = 0.0; cy.sample_clamp_indirect = 0.0
cy.use_denoising = DENOISE; cy.seed = SEED; cy.filter_width = 1.0
if THREADS: sc.render.threads_mode = 'FIXED'; sc.render.threads = THREADS
sc.view_settings.view_transform = 'Standard'; sc.render.film_transparent = False
sc.render.image_settings.file_format = 'OPEN_EXR'; sc.render.image_settings.color_depth = '32'
cd = bpy.data.cameras.new('cam'); cd.type = 'ORTHO'; cam = bpy.data.objects.new('cam', cd); sc.collection.objects.link(cam); sc.camera = cam
build_s = time.time() - T0
rep = dict(seed=SEED, blender=bpy.app.version_string, device='CPU (no GPU on this machine)', threads=sc.render.threads, samples=SAMPLES, adaptive=False, denoise=DENOISE,
           mnee=MNEE, size=SIZE, build_seconds=build_s, views={})
for vname in VIEWS:
    cmd = [cc for cc in S['cameras'] if cc['name'] == vname][0]
    view = Vector(cmd['view']).normalized(); centre = Vector(cmd['centre'])
    right = Vector((0, 1, 0)).cross(view).normalized(); up = view.cross(right)
    R = Matrix((right, up, view)).transposed()      # camera's x, y, z (it looks along -z)
    cam.matrix_world = Matrix.Translation(centre + view * 300.0) @ R.to_4x4()
    cd.ortho_scale = cmd['width']; cd.clip_start = 1.0; cd.clip_end = 1000.0
    sc.render.resolution_x = SIZE; sc.render.resolution_y = int(SIZE * cmd['aspect']); sc.render.resolution_percentage = 100
    exr = os.path.join(OUT, '%s.exr' % vname); sc.render.filepath = exr
    t = time.time(); bpy.ops.render.render(write_still=True); secs = time.time() - t
    img = bpy.data.images.load(exr); h, w = img.size[1], img.size[0]; px = np.array(img.pixels[:], np.float32).reshape(h, w, 4)[::-1, :, :3]
    np.ascontiguousarray(px).tofile(os.path.join(OUT, '%s.f32' % vname)); bpy.data.images.remove(img); os.remove(exr)
    rep['views'][vname] = dict(seconds=secs, w=w, h=h)
    print('cycles %s: %.1f s (%dx%d, %d samples%s%s)' % (vname, secs, w, h, SAMPLES, ', MNEE' if MNEE else '', ', denoised' if DENOISE else ''), flush=True)
rep['threads'] = sc.render.threads
json.dump(rep, open(os.path.join(OUT, 'cycles.json'), 'w'), indent=1)
