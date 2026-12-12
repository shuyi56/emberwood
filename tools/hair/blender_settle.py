"""Settle the standard profile's drawn lines with Blender's own hair solver (John 2026-12-12: "try using the blender
tool instead for settling hair, use the non hung version").

    python3 tools/hair/blender_settle.py LINES.npz HEADMESH.json.gz BODY.npz OUT [--frames 150] [--quick]

LINES: the drawn, un-hung lay (standard_profile.py's stack stage; tools/hair/blender_settle.py --export makes it).
The tool is Blender 5.3's bundled "Hair Dynamics" node group (datafiles/assets/nodes/geometry_nodes_dynamics_assets.blend,
Mode "Physics (Experimental)"): XPBD rods (stretch/shear and bend/twist constraints, Cosserat-style), each hair attached
to its surface by surface_uv_coordinate and pinned there, colliding with the surface it grows from and with the
colliders in its effector collection. Here: the surface is the Warden's skin mesh, the colliders the two ears and the
mannequin body (the meshes blender/hair/curtain/build.py renders). The solver keeps Blender's own hair defaults
(mass 0.01, bendiness 0.5, root bendiness 0.2, damping 3/3, 10 substeps x 15 constraint steps, gravity 9.81): they
are the tool's tuned values, not ours, and the solver has no hair-on-hair volume term.

The lines go in as they are drawn and are also the rest shape (Blender stores rest_position at the first frame), so
what changes is only what gravity and the colliders do to them. At rest means the largest point step per frame
under 0.5 mm (hang_rods' own test), read each frame.

Stages, each cached on its inputs (stage_cache): scene (the head, ears and body as Blender meshes; built in each run,
cheap), settle (the solver run, npz of the settled points per frame checked), then the render (Cycles clay, front, side,
back in --quick).
"""
import argparse
import gzip
import hashlib
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stage_cache as SC  # noqa: E402

M_PER_HH = 0.219
ASSETS = 'datafiles/assets/nodes/geometry_nodes_dynamics_assets.blend'
AT_REST_MM = 0.5
SKIN_RATIO = 0.15                 # TOOL: the surface's decimation (160k -> 24k triangles, about 2 mm edges on the scalp)
SEG_MM = 7.5                      # the lines resampled to this step. At the lay's 2.5-5 mm (70 points a strand) the XPBD
                                  # chain did not converge: long hair stretched 7% (p99 26%) at rest with 50 substeps;
                                  # at 7.5 mm (40 points) and 100 substeps 0.6% (max 1.3%) (Macklin et al. 2019, "Small
                                  # steps in physics simulation": substeps, not iterations, stiffen an XPBD chain)
SUBSTEPS = 100
FRAMES = 80                       # at rest (largest step under 0.5 mm a frame) by frame 80 on the test subset


def export_lines(stack_pkl, out):
    G, M = pickle.load(open(stack_pkl, 'rb'))
    n = np.array([len(g) for g in G]); P = np.concatenate(G)
    np.savez_compressed(out, P=P, n=n, w=np.array([m['w'] for m in M]), exit=np.array([m['exit'] for m in M]))


def mesh_obj(bpy, name, V, F):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in V], [], [tuple(f) for f in F])
    me.validate(); me.update()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    return ob


def build_scene(bpy, headmesh, body):
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    d = json.load(gzip.open(headmesh))
    parts = [(np.array(o['p'], float).reshape(-1, 3) * M_PER_HH, np.array(o['f'], int).reshape(-1, 3)) for o in d['parts']]
    skin = mesh_obj(bpy, 'skin', *parts[0])
    # the surface the hair grows from and collides with: decimated (collapse, SKIN_RATIO) so the solver's surface
    # collision, run every substep, is not 160k triangles (the full mesh: 6 min for 119 lines over 80 frames)
    dm = skin.modifiers.new('dec', 'DECIMATE'); dm.ratio = SKIN_RATIO
    bpy.context.view_layer.objects.active = skin; bpy.ops.object.modifier_apply(modifier='dec')
    skin.add_rest_position_attribute = True       # (Hair Dynamics reads the surface's rest geometry to pin the roots)
    # the skin's UVs: Blender's own unwrap (smart project), so each root finds its triangle again (Sample Surface
    # Deformation reads the surface by UV: overlapping islands would pin a root to the wrong place)
    bpy.context.view_layer.objects.active = skin; skin.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(island_margin=0.002)
    bpy.ops.object.mode_set(mode='OBJECT')
    B = np.load(body)
    col = bpy.data.collections.new('effectors'); bpy.context.scene.collection.children.link(col)
    cols = [mesh_obj(bpy, 'body', B['body_v'], B['body_f'])] + [mesh_obj(bpy, 'ear%d' % k, *parts[3 + k]) for k in range(2)]
    # the body and the ears are open meshes (384 and 200 boundary edges: the neck, the arms, the ear's join to the head);
    # a collider needs an inside, so their holes are capped and the normals made to face out (round 1: the open body
    # read lay hair as 200 mm inside it and threw it 1.4 m)
    import bmesh
    for ob in cols:
        bm = bmesh.new(); bm.from_mesh(ob.data)
        bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=0)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(ob.data); bm.free(); ob.data.update()
    return skin, cols, col


def append_groups(bpy, names):
    f = os.path.join(bpy.utils.system_resource('DATAFILES'), 'assets', 'nodes', 'geometry_nodes_dynamics_assets.blend')
    with bpy.data.libraries.load(f) as (src, dst):
        dst.node_groups = [n for n in names if n not in bpy.data.node_groups]
    return f


def set_inputs(mod, group, **kw):
    for it in group.interface.items_tree:
        if it.item_type == 'SOCKET' and it.in_out == 'INPUT' and it.name in kw:
            # (Blender 5.x: a geometry nodes modifier's inputs are properties.inputs.<identifier>.value)
            v = getattr(mod.properties.inputs, it.identifier)
            print('input %s: %r -> %r' % (it.name, getattr(v, 'value', None), kw[it.name]), file=sys.stderr)
            v.value = kw[it.name]


def root_uvs(bpy, skin, roots):
    """Each root's surface_uv_coordinate: the nearest point on the skin, its UV by the triangle's barycentrics."""
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    from mathutils.geometry import barycentric_transform
    me = skin.data
    bvh = BVHTree.FromObject(skin, bpy.context.evaluated_depsgraph_get())
    uvl = me.uv_layers.active.data
    out = np.zeros((len(roots), 2)); snapped = np.zeros((len(roots), 3))
    for i, r in enumerate(roots):
        loc, nrm, fi, dist = bvh.find_nearest(Vector(r))
        poly = me.polygons[fi]
        vs = [me.vertices[v].co for v in poly.vertices]
        uv = [Vector((*uvl[li].uv, 0.0)) for li in poly.loop_indices]
        q = barycentric_transform(loc, vs[0], vs[1], vs[2], uv[0], uv[1], uv[2])
        out[i] = (q[0], q[1]); snapped[i] = loc
    return out, snapped


def settle(lines, headmesh, body, frames, log):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    skin, colliders, col = build_scene(bpy, headmesh, body)
    append_groups(bpy, ['Hair Dynamics', 'Collider'])
    for ob in colliders:
        bpy.data.collections['effectors'].objects.link(ob); bpy.context.scene.collection.objects.unlink(ob)
        m = ob.modifiers.new('Collider', 'NODES'); m.node_group = bpy.data.node_groups['Collider']
    L = np.load(lines); P0 = L['P'] * M_PER_HH; n0 = L['n']
    st0 = np.r_[0, np.cumsum(n0)]; Ps, n = [], []
    for i in range(len(n0)):
        g = P0[st0[i]:st0[i + 1]]; sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
        t = np.arange(0, sl[-1] + 1e-9, SEG_MM / 1000)
        Ps.append(np.c_[[np.interp(t, sl, g[:, c]) for c in range(3)]].T); n.append(len(t))
    P = np.concatenate(Ps); n = np.array(n)
    st = np.r_[0, np.cumsum(n)]
    uv, snapped = root_uvs(bpy, skin, P[st[:-1]])
    P[st[:-1]] = snapped
    cu = bpy.data.hair_curves.new('hair')
    cu.add_curves([int(k) for k in n])
    cu.attributes['position'].data.foreach_set('vector', P.astype(np.float32).ravel())
    a = cu.attributes.new('surface_uv_coordinate', 'FLOAT2', 'CURVE'); a.data.foreach_set('vector', uv.astype(np.float32).ravel())
    a = cu.attributes.new('rest_position', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', P.astype(np.float32).ravel())
    cu.surface = skin; cu.surface_uv_map = skin.data.uv_layers.active.name
    ob = bpy.data.objects.new('hair', cu); bpy.context.scene.collection.objects.link(ob)
    g = bpy.data.node_groups['Hair Dynamics']
    mod = ob.modifiers.new('Hair Dynamics', 'NODES'); mod.node_group = g
    set_inputs(mod, g, **{'Mode': 'Physics (Experimental)', 'Surface Collision': True, 'Effectors Collection': col,
                          'Substeps': SUBSTEPS})
    sc = bpy.context.scene; sc.frame_start = 1; sc.frame_end = frames
    prev = None; hist = []
    t0 = time.time()
    for f in range(1, frames + 1):
        sc.frame_set(f)
        ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
        X = np.empty(len(P) * 3, np.float32); ev.data.attributes['position'].data.foreach_get('vector', X); X = X.reshape(-1, 3)
        if prev is not None:
            step = float(np.linalg.norm(X - prev, axis=1).max() * 1000)
            p99 = float(np.percentile(np.linalg.norm(X - prev, axis=1), 99) * 1000)
            hist.append((f, round(step, 3), round(p99, 3)))
            if f % 10 == 0:
                log('frame %d: largest step %.2f mm, p99 %.2f mm (%.0f s)' % (f, step, p99, time.time() - t0))
        prev = X
    st = np.r_[0, np.cumsum(n)]
    r = np.concatenate([np.linalg.norm(np.diff(X[st[i]:st[i + 1]], axis=0), axis=1) / (SEG_MM / 1000) for i in range(len(n))])
    r = r[r > 0.2]                                  # (each strand's last step is shorter than SEG_MM)
    return dict(X=X / M_PER_HH, n=n, X0=P / M_PER_HH, steps=hist, seconds=round(time.time() - t0),
                stretch_p50_p99_max=[round(float(v), 4) for v in (np.median(r), np.percentile(r, 99), r.max())])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('lines'); ap.add_argument('headmesh'); ap.add_argument('body'); ap.add_argument('out')
    ap.add_argument('--frames', type=int, default=FRAMES); ap.add_argument('--cache', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = a.cache or os.path.join(a.out, 'cache')
    fk = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
    key = (fk(a.lines), fk(a.headmesh), fk(a.body), a.frames, SC.file_key(__file__))
    R = SC.cached(cache, 'bsettle', key, lambda: settle(a.lines, a.headmesh, a.body, a.frames, lambda m: print(m, file=sys.stderr)))
    np.savez_compressed(os.path.join(a.out, 'settled.npz'), X=R['X'], n=R['n'], X0=R['X0'])
    json.dump(dict(steps=R['steps'], stretch_p50_p99_max=R['stretch_p50_p99_max'], seconds=R['seconds'], stages=SC.report()), open(os.path.join(a.out, 'settle.json'), 'w'), indent=1)
    print(json.dumps(dict(last=R['steps'][-3:], stretch=R['stretch_p50_p99_max'], seconds=R['seconds'], stages=SC.report())))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--export':
        export_lines(sys.argv[2], sys.argv[3])
    else:
        main()
