"""Blender's ambient light baked per vertex onto any head mesh written by eye_region.py / eye_mould.py (a geo.json in the
Face Creator's page units), with the same rig and the same passes as skull_build.bake_light, so the Face Creator can
draw a generated head with its own light bake instead of the old head's (John 2026-12-14: "do a proper trace and bake
with the new eye"; the preview had copied the old head's bake onto the new shape, so the new socket was lit with the old
socket's shadows).

    blender -b -P blender/face/bake_mesh_light.py -- --geo GEO.json --out DIR [--samples 256]

Writes DIR/light_bake_mesh.npz: amb (n, 3), the irradiance of a white surface per vertex of geo's "nt" mesh (in its
order, so the page can put it in skinAmb as it is), total, sun_direct, key_energy 3.0, and a report.json.

The rig is skull_build.scene's: a grey world (0.5, strength 0.5), the key sun (energy 3.0, rotation 55, 0, -30 degrees,
15 degree disc) and the fill (1.0; 80, 0, 25). The skin's albedo is one flat colour, the creator's mean Warden paint
(EXPERIMENTAL: skull_build bakes with the painted colours; the bounce off the skin is the only thing it changes). The
eyeballs are in, as plain balls of the sclera's mean colour (0.80, 0.77, 0.72), since they occlude the lids from
behind. Axes: the page's x, y, z (across, up, front) in mm become Blender's x, -z, y (skull_build.to_b); the rig's
lights are fixed in that frame, so the same suns fall the same way. The ears and hair are not in (the page keeps its
own ear bake; skull_build's bake has no hair either).
"""
import argparse
import json
import math
import os
import sys
import time

import bpy
import numpy as np

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]      # (blender -P ... -- ARGS, or rq_run.py, which sets sys.argv to the script and its ARGS)
ap = argparse.ArgumentParser(); ap.add_argument('--geo', required=True); ap.add_argument('--out', required=True); ap.add_argument('--samples', type=int, default=256)
ap.add_argument('--albedo', default='0.62,0.47,0.40', help='the skin\'s flat albedo, linear (E: the Warden paint\'s mean)')
args = ap.parse_args(argv); os.makedirs(args.out, exist_ok=True)
K = 219 / 8.6     # mm a page unit


def to_b(V):
    V = np.asarray(V, float); return np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)


def mesh_object(name, V, F):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in V], [], [tuple(int(i) for i in f) for f in F]); me.update()
    for p in me.polygons: p.use_smooth = True
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); return ob


def material(name, rgb, rough=0.55):
    m = bpy.data.materials.new(name); m.use_nodes = True; bs = m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (*rgb, 1.0); bs.inputs['Roughness'].default_value = rough; return m


def main():
    t0 = time.time(); bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = args.samples
    w = bpy.data.worlds.new('grey'); w.use_nodes = True; bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.5, 0.5, 0.5, 1); bg.inputs[1].default_value = 0.5; sc.world = w
    for name, rot, e in (('key', (math.radians(55), 0, math.radians(-30)), 3.0), ('fill', (math.radians(80), 0, math.radians(25)), 1.0)):
        sun = bpy.data.lights.new(name, 'SUN'); sun.energy = e; sun.angle = math.radians(15); so = bpy.data.objects.new(name, sun); sc.collection.objects.link(so); so.rotation_euler = rot
    d = json.load(open(args.geo)); V = np.array(d['nt']['v'], float).reshape(-1, 3) * K; F = np.array(d['nt']['f']).reshape(-1, 3)
    ob = mesh_object('skin', to_b(V), F); ob.data.materials.append(material('skin', tuple(float(x) for x in args.albedo.split(','))))
    for k, e in enumerate(d['eyes']):
        E = np.array(e['v'], float).reshape(-1, 3) * K; Fe = np.array(e['f']).reshape(-1, 3); eo = mesh_object('eye %d' % k, to_b(E), Fe); eo.data.materials.append(material('sclera', (0.80, 0.77, 0.72), 0.35))
    me = ob.data
    for o in bpy.context.view_layer.objects: o.select_set(False)
    ob.select_set(True); bpy.context.view_layer.objects.active = ob; sc.render.bake.target = 'VERTEX_COLORS'
    wE = bg.inputs[1].default_value; out = {}; rep = dict(vertices=len(V), faces=len(F), samples=args.samples)
    for name, filt, world_on in (('total', {'DIRECT', 'INDIRECT'}, True), ('sun_direct', {'DIRECT'}, False)):      # (as skull_build.bake_light: the bounces are the whole diffuse light less the suns' direct)
        a = me.color_attributes.new('bake_' + name, 'FLOAT_COLOR', 'POINT'); me.color_attributes.active_color = a; bg.inputs[1].default_value = wE if world_on else 0.0
        t = time.time(); v = np.zeros(len(me.vertices) * 4, np.float32)
        for attempt in range(2):
            r = bpy.ops.object.bake(type='DIFFUSE', pass_filter=filt, target='VERTEX_COLORS'); me.color_attributes['bake_' + name].data.foreach_get('color', v)
            if v.any(): break
        out[name] = v.reshape(-1, 4)[:, :3].copy(); rep[name + '_seconds'] = round(time.time() - t, 1); rep[name + '_median'] = float(np.median(out[name]))
        print('bake_mesh_light: baked', name, r, rep[name + '_seconds'], 's', flush=True)
        if not out[name].any(): raise RuntimeError('bake %s came back empty' % name)
    out['amb'] = np.maximum(out['total'] - out['sun_direct'], 0.0); out['key_energy'] = np.float64(3.0)
    np.savez_compressed(os.path.join(args.out, 'light_bake_mesh.npz'), **out); rep['seconds'] = round(time.time() - t0, 1)
    json.dump(rep, open(os.path.join(args.out, 'report.json'), 'w'), indent=1); print('bake_mesh_light:', json.dumps(rep), flush=True)


main()
