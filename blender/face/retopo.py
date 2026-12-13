"""Retopology of the Blender head (John 2026-12-12: "retopology, clean up all the garbage, set the proper limits of the
warps so you never break the mesh, and then merge").

The head Blender builds (skull_build.build_skin, cached as skin_<key>.npz) is the creator's old procedural grid with its
patches: 84,619 points of which 4,606 are loose (left under the eye and mouth patches), 2.6 % sliver triangles under
5 degrees, triangle areas from 0.1 to 5.5 mm2 (p1 to p99) and 102 folded edges at rest (tools/gauges/face audit,
2026-12-12). This script remeshes it into quads of even size with QuadriFlow (Huang, Zhou, Niessner, Guibas 2018,
"QuadriFlow: A Scalable and Robust Method for Quadrangulation", SGP; Blender's Remesh > QuadriFlow), mirrored across
the midline, so the face has one clean, even, symmetric topology. Production face topology runs its loops round the
eyes and the mouth (orbicularis oculi and oris) and down the nasolabial fold (Blender Studio, "Stylized Character
Workflow", topology chapters; Packt, "Squeaky Clean Topology in Blender", ch. 7 "Retopology of the face"): the clay
sheet's wireframe close-ups of the eyes and mouth are there to judge whether the field-aligned quads follow them.

Stages, each cached on disk keyed on its inputs:
  1 source   the head part of the skin (ears off, loose points dropped)        key: the skin file
  2 remesh   QuadriFlow at --faces quads, symmetric in x                         key: source + faces + seed + code
  3 views    clay with the wireframe: front, three-quarter, profile, eyes, mouth  key: remesh + view + size + samples

    blender -b -P blender/face/retopo.py -- --skin SKIN.npz --faces 24000 --out DIR [--quick]
"""
import argparse, hashlib, inspect, json, math, os, sys, time
import numpy as np
import bpy

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
ap = argparse.ArgumentParser()
ap.add_argument('--skin', default=None, help='skull_build skin cache (default: the newest skin_*.npz in the cache)')
ap.add_argument('--n-head', type=int, default=84619, help='points of the head part (the ears follow)')
ap.add_argument('--faces', type=int, default=24000)
ap.add_argument('--mesh', default=None, help='draw this mesh (npz with V and Q, Tr optional, from wrap_head.py) instead of remeshing')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--out', default='/tmp/retopo')
ap.add_argument('--cache', default=None)
ap.add_argument('--quick', action='store_true', help='front, profile and the eyes only')
ap.add_argument('--size', type=int, default=900)
ap.add_argument('--samples', type=int, default=24)
args, _ = ap.parse_known_args(argv)
os.makedirs(args.out, exist_ok=True)
CACHE = args.cache or ('/mnt/project-files/face-sculpt-study/cache/retopo' if os.path.isdir('/mnt/project-files') else os.path.join(args.out, 'cache'))
os.makedirs(CACHE, exist_ok=True)
REPORT = dict(stages={})


def skey(*p): return hashlib.sha1(repr(p).encode()).hexdigest()[:12]
def code_key(*names): return hashlib.sha1(''.join(inspect.getsource(globals()[n]) for n in names).encode()).hexdigest()[:12]
def file_key(f): st = os.stat(f); return skey(os.path.basename(f), st.st_size, int(st.st_mtime))


def to_b(V): V = np.asarray(V, float); return np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)      # (x, up, forward) mm -> Blender
def from_b(V): V = np.asarray(V, float); return np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1)


def source(path, n_head):
    z = np.load(path); V = np.asarray(z['V'], float)[:n_head]; F = np.asarray(z['F'], np.int64)
    F = F[(F < n_head).all(1)]; used = np.unique(F); remap = -np.ones(n_head, np.int64); remap[used] = np.arange(len(used))
    return dict(V=V[used], F=remap[F], loose=int(n_head - len(used)))


def mesh_object(name, V, faces):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in V], [], [tuple(f) for f in faces]); me.update()
    for p in me.polygons: p.use_smooth = True
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); return ob


def remesh(src, faces, seed):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ob = mesh_object('src', to_b(src['V']), src['F'].tolist())
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    r = bpy.ops.object.quadriflow_remesh(use_mesh_symmetry=True, use_preserve_sharp=False, use_preserve_boundary=True,
                                        preserve_attributes=False, smooth_normals=False, mode='FACES', target_faces=faces, seed=seed)
    print('retopo: quadriflow', r, flush=True)
    me = ob.data; V = np.array([v.co[:] for v in me.vertices]); P = [list(p.vertices) for p in me.polygons]
    n = max(len(p) for p in P); Q = -np.ones((len(P), n), np.int64)
    for i, p in enumerate(P): Q[i, :len(p)] = p
    return dict(V=from_b(V), Q=Q)


VIEWS = dict(front=dict(az=0, el=0, at=(0, 0, 60), w=250), three_quarter=dict(az=35, el=0, at=(0, 20, 50), w=200),
             profile=dict(az=90, el=0, at=(0, 0, 20), w=260), eyes=dict(az=0, el=0, at=(0, 22, 80), w=90),
             eye_three_quarter=dict(az=35, el=0, at=(32, 22, 75), w=50), mouth=dict(az=0, el=0, at=(0, -45, 90), w=70),
             mouth_three_quarter=dict(az=35, el=0, at=(0, -45, 85), w=80))
QUICK = ('front', 'profile', 'eyes', 'mouth')


def scene(R):
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = args.samples; sc.cycles.use_denoising = False
    w = bpy.data.worlds.new('grey'); w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (0.5, 0.5, 0.5, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.5; sc.world = w
    faces = [[int(i) for i in q if i >= 0] for q in R['Q']]
    ob = mesh_object('retopo', to_b(R['V']), faces)
    m = bpy.data.materials.new('clay wire'); m.use_nodes = True; nt = m.node_tree; bs = nt.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (0.74, 0.66, 0.60, 1); bs.inputs['Roughness'].default_value = 0.6
    wf = nt.nodes.new('ShaderNodeWireframe'); wf.use_pixel_size = True; wf.inputs['Size'].default_value = 1.0
    mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'
    nt.links.new(wf.outputs['Fac'], mix.inputs['Factor']); mix.inputs['A'].default_value = (0.74, 0.66, 0.60, 1); mix.inputs['B'].default_value = (0.12, 0.10, 0.10, 1)
    nt.links.new(mix.outputs['Result'], bs.inputs['Base Color']); ob.data.materials.append(m)
    for name, rot, e in (('key', (math.radians(55), 0, math.radians(-30)), 3.0), ('fill', (math.radians(80), 0, math.radians(25)), 1.0)):
        sun = bpy.data.lights.new(name, 'SUN'); sun.energy = e; sun.angle = math.radians(15); so = bpy.data.objects.new(name, sun); sc.collection.objects.link(so); so.rotation_euler = rot
    cam = bpy.data.cameras.new('view'); cam.type = 'ORTHO'; co = bpy.data.objects.new('view', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_end = 3000
    return dict(sc=sc, cam=co)


def render_view(S, name, path):
    v = VIEWS[name]; sc = S['sc']; co = S['cam']; az, el = math.radians(v['az']), math.radians(v['el'])
    at = to_b([v['at']])[0]; d = 600.0; dirv = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    co.location = tuple(at + d * dirv); co.rotation_euler = (math.radians(90) - el, 0, az); co.data.ortho_scale = v['w']
    sc.render.resolution_x = args.size; sc.render.resolution_y = args.size; sc.render.filepath = path; bpy.ops.render.render(write_still=True)


def main():
    import glob, shutil
    skin = args.skin or sorted(glob.glob('/mnt/project-files/face-sculpt-study/cache/skull-build/skin_*.npz'), key=os.path.getmtime)[-1]
    t = time.time(); k1 = skey(file_key(skin), args.n_head, code_key('source')); f1 = os.path.join(CACHE, 'source_%s.npz' % k1); hit = os.path.exists(f1)
    if hit: src = dict(np.load(f1))
    else: src = source(skin, args.n_head); np.savez_compressed(f1, **src)
    REPORT['stages']['source'] = dict(cached=hit, seconds=round(time.time() - t, 2), key=k1, points=int(len(src['V'])), tris=int(len(src['F'])), loose_dropped=int(src['loose']), skin=os.path.basename(skin))
    t = time.time()
    if args.mesh:
        z = np.load(args.mesh); Q = np.asarray(z['Q'], np.int64); Tr = np.asarray(z['Tr'], np.int64) if 'Tr' in z else np.zeros((0, 3), np.int64)
        R = dict(V=np.asarray(z['V'], float), Q=np.r_[Q, np.c_[Tr, -np.ones(len(Tr), np.int64)]] if len(Tr) else Q); k2 = skey(file_key(args.mesh)); hit = True
    else:
        k2 = skey(k1, args.faces, args.seed, code_key('remesh', 'mesh_object', 'to_b', 'from_b')); f2 = os.path.join(CACHE, 'remesh_%s.npz' % k2); hit = os.path.exists(f2)
        if hit: R = dict(np.load(f2))
        else: R = remesh(src, args.faces, args.seed); np.savez_compressed(f2, **R)
    nq = int((R['Q'][:, 3] >= 0).sum()) if R['Q'].shape[1] > 3 else 0
    REPORT['stages']['remesh'] = dict(cached=hit, seconds=round(time.time() - t, 2), key=k2, points=int(len(R['V'])), faces=int(len(R['Q'])), quads=nq)
    np.savez_compressed(os.path.join(args.out, 'retopo.npz'), **R)
    S = None; kc = code_key('scene', 'render_view', 'mesh_object', 'to_b')
    for name in (QUICK if args.quick else tuple(VIEWS)):
        t = time.time(); k3 = skey(k2, name, VIEWS[name], args.size, args.samples, kc); f3 = os.path.join(CACHE, 'view_%s_%s.png' % (name, k3)); hit = os.path.exists(f3)
        if not hit:
            if S is None: S = scene(R)
            render_view(S, name, f3)
        shutil.copy(f3, os.path.join(args.out, 'retopo_%s.png' % name)); REPORT['stages']['view ' + name] = dict(cached=hit, seconds=round(time.time() - t, 2))
    json.dump(REPORT, open(os.path.join(args.out, 'report.json'), 'w'), indent=1); print('retopo:', json.dumps(REPORT['stages']), flush=True)


main()
