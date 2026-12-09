"""The inner eye corner (medial canthus) modelled in Blender from its control cage, so the face creator's eye warp has a
proper surface to carry (John 2026-12-08: "Model that area properly in blender so it can be warped").

The cage comes from tools/face-creator/face-structure/scripts/canthus_model.py (retopo.py with CANTHUS=2): rings round the
opening's nose end (the floor, the lid margin's back edge, its front edge, three rings of skin), spokes along each lid and a
fan round the corner, with the margin's two edges creased. Here it becomes a Catmull-Clark subdivision surface, is written
back as the patch that retopo.py sets into the sculpt's eye piece, and is drawn in clay with its surroundings and the
eyeball. Faces and hair stay the Face Creator's: this builds only the base geometry the creator warps.

    blender -b -P blender/face/canthus_model.py -- --out DIR [--levels 1] [--quick] [--size 900] [--samples 24]
    (through the queue: rq.py add ... --view "blender/face/canthus_model.py --quick")

Stages, each cached under CACHE (default /mnt/project-files/face-sculpt-study/cache/canthus, else OUT/cache), keyed on
its own inputs: 1 the patch (the cage file, the level, the subdivision code); 2 each view (the patch's key, the surroundings
file, the view and render settings). A camera change redraws only that view; a cage change redoes both. --quick draws the
front and the nose-side three-quarter only. Times per stage go into OUT/report.json.

Frames: the sculpt's (x from the midline, z up from the subnasale, forward), mm. Blender: (x, -forward, z).
"""
import argparse
import ast
import hashlib
import json
import math
import os
import shutil
import sys
import time

import bmesh
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', '..', 'tools', 'face-creator', 'face-structure', 'canthus')
ap = argparse.ArgumentParser()
ap.add_argument('--out', default='/tmp/canthus-model')
ap.add_argument('--cage', default=os.path.join(DATA, 'cage.json'))
ap.add_argument('--surround', default=os.path.join(DATA, 'surround.npz'))
ap.add_argument('--levels', type=int, default=1)
ap.add_argument('--caruncle', default=os.path.join(DATA, 'caruncle-cage.json'), help='the caruncle and plica cage (canthus_model.caruncle_cage); subdivided to caruncle-patch.json and drawn pink')
ap.add_argument('--caruncle-levels', type=int, default=2)
ap.add_argument('--quick', action='store_true')
ap.add_argument('--size', type=int, default=900)
ap.add_argument('--samples', type=int, default=24)
ap.add_argument('--cache', default=None)
ap.add_argument('--tag', default=None, help='the cage file\'s key, so the render queue (which keys a job on its command and code) runs a new cage again')
args = ap.parse_args(sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:])
os.makedirs(args.out, exist_ok=True)
CACHE = args.cache or ('/mnt/project-files/face-sculpt-study/cache/canthus' if os.path.isdir('/mnt/project-files/face-sculpt-study') else os.path.join(args.out, 'cache'))
os.makedirs(CACHE, exist_ok=True)
REPORT = dict(blender=bpy.app.version_string, stages={})


def fkey(path):
    return hashlib.sha1(open(path, 'rb').read()).hexdigest()[:12]


def code_key(*names):
    """the named functions' syntax trees, comments and layout left out"""
    tree = ast.parse(open(os.path.abspath(__file__)).read()); h = hashlib.sha1()
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name in names:
            h.update(ast.dump(n).encode())
    return h.hexdigest()[:12]


def to_b(P):
    P = np.asarray(P, float); return np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)


def to_s(P):
    P = np.asarray(P, float); return np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1)


def mesh_object(name, V, F):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(int(i) for i in f) for f in F]); me.update()
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:]); bm.to_mesh(me); bm.free(); me.update()      # (one facing over the whole sheet)
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); return ob


def sphere(c, r, nu=64, nv=32):
    V = [(c[0], c[1], c[2] + r)]; F = []
    for j in range(1, nv):
        t = math.pi * j / nv
        for i in range(nu):
            p = 2 * math.pi * i / nu; V.append((c[0] + r * math.sin(t) * math.cos(p), c[1] + r * math.sin(t) * math.sin(p), c[2] + r * math.cos(t)))
    V.append((c[0], c[1], c[2] - r)); last = len(V) - 1
    for i in range(nu):
        F.append((0, 1 + i, 1 + (i + 1) % nu)); F.append((last, 1 + (nv - 2) * nu + (i + 1) % nu, 1 + (nv - 2) * nu + i))
    for j in range(nv - 2):
        for i in range(nu):
            a, b = 1 + j * nu + i, 1 + j * nu + (i + 1) % nu; F.append((a, a + nu, b + nu, b))
    return V, F


def set_creases(me, edge_creases, vert_creases):
    """edge and vertex creases, across Blender versions (attributes from 4.0, per-element values before)"""
    ek = {tuple(sorted(e.vertices)): e.index for e in me.edges}; vals = [0.0] * len(me.edges)
    for a, b, v in edge_creases:
        vals[ek[(min(a, b), max(a, b))]] = float(v)
    if len(me.edges) and hasattr(me.edges[0], 'crease'):
        for e in me.edges: e.crease = vals[e.index]
    else:
        at = me.attributes.get('crease_edge') or me.attributes.new('crease_edge', 'FLOAT', 'EDGE'); at.data.foreach_set('value', vals)
    vv = [0.0] * len(me.vertices)
    for i, v in vert_creases: vv[int(i)] = float(v)
    try:
        at = me.attributes.get('crease_vert') or me.attributes.new('crease_vert', 'FLOAT', 'POINT'); at.data.foreach_set('value', vv)
    except Exception as ex:      # (older builds keep vertex creases elsewhere: the edge creases carry the shape)
        print('canthus_model: vertex creases not set:', ex, flush=True)


def subdivide(cage, levels):
    ob = mesh_object('corner cage', to_b(cage['V']), cage['F']); set_creases(ob.data, cage['crease'], cage.get('vcrease', []))
    md = ob.modifiers.new('subdivision', 'SUBSURF'); md.subdivision_type = 'CATMULL_CLARK'; md.levels = levels; md.render_levels = levels
    if hasattr(md, 'boundary_smooth'): md.boundary_smooth = 'PRESERVE_CORNERS'
    if hasattr(md, 'use_creases'): md.use_creases = True
    bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); oe = ob.evaluated_get(dg); me = oe.to_mesh()
    V = np.array([v.co[:] for v in me.vertices]); F = [list(p.vertices) for p in me.polygons]; oe.to_mesh_clear()
    bpy.data.objects.remove(ob, do_unlink=True)
    return to_s(V), F


def material(name, rgb, rough=0.75, emit=False):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; bs = nt.nodes.get('Principled BSDF')
    if emit:
        nt.nodes.remove(bs); em = nt.nodes.new('ShaderNodeEmission'); em.inputs['Color'].default_value = (*rgb, 1.0)
        nt.links.new(em.outputs[0], nt.nodes['Material Output'].inputs['Surface'])
    else:
        bs.inputs['Base Color'].default_value = (*rgb, 1.0); bs.inputs['Roughness'].default_value = rough
    return m


VIEWS = {      # azimuth toward the nose side (degrees), elevation, the point looked at (sculpt mm), width in mm
    'front': dict(az=0, el=0, at=(19.5, 45.5, -4.0), w=22),
    'three_quarter_nose': dict(az=-25, el=0, at=(19.5, 45.5, -4.0), w=22),
    'three_quarter_temple': dict(az=40, el=0, at=(19.5, 45.5, -4.0), w=22),
    'from_below': dict(az=-15, el=-35, at=(19.5, 45.5, -4.0), w=22),
    'from_above': dict(az=-15, el=35, at=(19.5, 45.5, -4.0), w=22),
    'front_wide': dict(az=0, el=0, at=(24.0, 46.5, -3.0), w=44),
}
QUICK = ('front', 'three_quarter_nose', 'from_above')
LOOKS = ('clay', 'loops')      # (loops: the patch's own edges drawn over the clay, to check the edge flow)


def scene(patchV, patchF, sur, car=None):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = args.samples; sc.cycles.use_denoising = True
    sc.render.film_transparent = False; sc.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new('grey'); w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (0.55, 0.55, 0.55, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.55; sc.world = w
    clay = material('clay', (0.62, 0.62, 0.60)); part = material('clay patch', (0.66, 0.60, 0.52)); ball = material('eyeball', (0.86, 0.86, 0.84), 0.35)
    ink = material('ink', (0.02, 0.02, 0.02), emit=True)
    o1 = mesh_object('surroundings', to_b(sur['V']), sur['F']); o1.data.materials.append(clay)
    for p in o1.data.polygons: p.use_smooth = True
    o2 = mesh_object('corner patch', to_b(patchV), patchF); o2.data.materials.append(clay)
    for p in o2.data.polygons: p.use_smooth = True
    gx, gz, gf, gr = [float(v) for v in sur['globe']]
    gl = mesh_object('eyeball', *sphere((gx, -gf, gz), gr)); gl.data.materials.append(ball)
    for p in gl.data.polygons: p.use_smooth = True
    if car is not None:      # (the caruncle with the plica: flesh pink, so it reads apart from the clay lids and the ball)
        oc = mesh_object('caruncle', to_b(np.array(car['V'])), car['F']); oc.data.materials.append(material('caruncle', (0.80, 0.42, 0.40), 0.4))
        for p in oc.data.polygons: p.use_smooth = True
    o3 = mesh_object('patch loops', to_b(patchV), patchF); wm = o3.modifiers.new('wire', 'WIREFRAME'); wm.thickness = 0.035; wm.use_replace = True; o3.data.materials.append(ink)
    sun = bpy.data.lights.new('key', 'SUN'); sun.energy = 3.0; sun.angle = math.radians(12); so = bpy.data.objects.new('key', sun); sc.collection.objects.link(so)
    so.rotation_euler = (math.radians(55), 0, math.radians(-30))      # (from above, the viewer's left)
    cam = bpy.data.cameras.new('view'); cam.type = 'ORTHO'; co = bpy.data.objects.new('view', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_end = 2000
    return dict(sc=sc, cam=co, loops=o3, patch=o2, part=part, clay=clay)


def render_view(S, name, look, path):
    v = VIEWS[name]; sc = S['sc']; co = S['cam']; az, el = math.radians(v['az']), math.radians(v['el'])
    at = to_b([v['at']])[0]; d = 300.0
    # the camera stands on -y (in front of the face), turned az about z toward the nose (-x) and raised by el
    dirv = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    co.location = tuple(at + d * dirv); co.rotation_euler = (math.radians(90) - el, 0, az); co.data.ortho_scale = v['w']
    sc.render.resolution_x = args.size; sc.render.resolution_y = int(args.size * 0.8); sc.render.resolution_percentage = 100
    S['loops'].hide_render = look != 'loops'
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    cage = json.load(open(args.cage)); kc = fkey(args.cage)
    # ---- stage 1: the patch
    t = time.time(); k1 = hashlib.sha1(repr((kc, args.levels, code_key('subdivide', 'set_creases', 'mesh_object', 'to_b', 'to_s'))).encode()).hexdigest()[:12]
    f1 = os.path.join(CACHE, 'patch_%s.json' % k1)
    if os.path.exists(f1):
        P = json.load(open(f1)); hit = True
    else:
        V, F = subdivide(cage, args.levels); hit = False
        P = dict(V=[[round(float(c), 4) for c in v] for v in V], F=F, cage_key=kc, levels=args.levels, blender=bpy.app.version_string, frame=cage.get('frame'))
        json.dump(P, open(f1, 'w'))
    shutil.copy(f1, os.path.join(args.out, 'patch.json'))
    REPORT['stages']['patch'] = dict(cached=hit, seconds=round(time.time() - t, 2), key=k1, points=len(P['V']), faces=len(P['F']))
    print('canthus_model: patch', 'cached' if hit else 'built', REPORT['stages']['patch'], flush=True)
    # ---- stage 1b: the caruncle's patch
    CARP = None
    if args.caruncle and os.path.exists(args.caruncle):
        t = time.time(); ccage = json.load(open(args.caruncle)); kcc = fkey(args.caruncle)
        k1c = hashlib.sha1(repr((kcc, args.caruncle_levels, code_key('subdivide', 'set_creases', 'mesh_object', 'to_b', 'to_s'))).encode()).hexdigest()[:12]
        f1c = os.path.join(CACHE, 'caruncle_%s.json' % k1c); hitc = os.path.exists(f1c)
        if hitc: CARP = json.load(open(f1c))
        else:
            Vc, Fc = subdivide(ccage, args.caruncle_levels)
            CARP = dict(V=[[round(float(c), 4) for c in v] for v in Vc], F=Fc, cage_key=kcc, levels=args.caruncle_levels, blender=bpy.app.version_string, frame=ccage.get('frame'))
            json.dump(CARP, open(f1c, 'w'))
        shutil.copy(f1c, os.path.join(args.out, 'caruncle-patch.json')); k1 = hashlib.sha1((k1 + k1c).encode()).hexdigest()[:12]
        REPORT['stages']['caruncle'] = dict(cached=hitc, seconds=round(time.time() - t, 2), key=k1c, points=len(CARP['V']), faces=len(CARP['F']))
        print('canthus_model: caruncle', 'cached' if hitc else 'built', REPORT['stages']['caruncle'], flush=True)
    # ---- stage 2: the views
    sur = np.load(args.surround); ks = fkey(args.surround); S = None; names = QUICK if args.quick else tuple(VIEWS)
    kcode = code_key('scene', 'render_view', 'material', 'mesh_object', 'sphere', 'to_b')
    for name in names:
        for look in LOOKS:
            t = time.time(); k2 = hashlib.sha1(repr((k1, ks, name, VIEWS[name], look, args.size, args.samples, kcode)).encode()).hexdigest()[:12]
            f2 = os.path.join(CACHE, 'view_%s_%s_%s.png' % (name, look, k2)); hit = os.path.exists(f2)
            if not hit:
                if S is None: S = scene(np.array(P['V']), P['F'], sur, CARP)
                render_view(S, name, look, f2)
            shutil.copy(f2, os.path.join(args.out, '%s_%s.png' % (name, look)))
            REPORT['stages']['view %s %s' % (name, look)] = dict(cached=hit, seconds=round(time.time() - t, 2))
            print('canthus_model: view', name, look, 'cached' if hit else 'rendered', round(time.time() - t, 2), 's', flush=True)
    json.dump(REPORT, open(os.path.join(args.out, 'report.json'), 'w'), indent=1)


main()
