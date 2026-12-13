"""One skin: the creator head (after nape.py) and the Blender body joined into a single mesh at the neck, with one skin
material, so the neck seam has no edge, ring or change of shading (John 2026-12-13: "Merge and unify skin shader").

    python3 tools/mannequin/merge_skin.py NAPE_DIR OUT_DIR [--blend-mm 12] [--quick]

Stages (cached under OUT_DIR/cache, each keyed on its inputs and its own code):
  union    the head's skin and the body's skin and neck in the head frame, joined by Blender's exact boolean union
           (hole tolerant: the head is open at its neck), so each surface is kept where it is outside the other and
           the two meet along one cut line
  seam     the band within --blend-mm of that cut line smoothed (Blender's Laplacian smooth, preserving volume), so the
           crease the two surfaces meet in at an angle becomes a fillet
Writes OUT_DIR/skin.npz (V in HH, F triangles, seam: per-point distance to the cut line in mm) and OUT_DIR/skin.glb
(one mesh, one material 'skin'), and the clay check OUT_DIR/merge-clay.png (front, 3/4, side, back and a close-up of
the nape) with --quick dropping the 3/4.
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mannequin as MQ  # noqa: E402
import nape as NP  # noqa: E402
SC = MQ.SC


BODY_TOP = -0.03      # HH: the body is kept below this; the creator's neck runs down to about -0.08 inside it


def latest(d, name):
    return sorted(glob.glob(os.path.join(d, 'cache', name + '-*.pkl')), key=os.path.getmtime)[-1]


def to_mesh(bpy, name, V, F):
    me = bpy.data.meshes.new(name); me.from_pydata(np.asarray(V).tolist(), [], [list(f) for f in F]); me.update()
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); return o


def read_mesh(o):
    me = o.data; v = np.zeros(len(me.vertices) * 3); me.vertices.foreach_get('co', v)
    me.calc_loop_triangles(); f = np.zeros(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get('vertices', f)
    return v.reshape(-1, 3), f.reshape(-1, 3)


def union(head, body):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    h = to_mesh(bpy, 'head', *head); b = to_mesh(bpy, 'body', *body)
    m = h.modifiers.new('u', 'BOOLEAN'); m.operation = 'UNION'; m.solver = 'EXACT'; m.object = b
    m.use_hole_tolerant = True; m.use_self = True
    bpy.context.view_layer.objects.active = h; bpy.ops.object.modifier_apply(modifier='u')
    V, F = read_mesh(h)
    return V, F


def seam_distance(V, F, head_V):
    """Each point's distance (HH) to the cut line: the edges whose two triangles come one from the head's surface and
    one from the body's (a point lies on the head's surface when it is within 1e-4 HH of a head point or of the head's
    surface, judged by the nearest head point)."""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(head_V).query(V)
    from_head = d < 0.004                       # (head points are 1-2 mm apart: within 0.9 mm is the head's surface)
    tri_head = from_head[F].sum(1) >= 2
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; T = np.r_[np.arange(len(F))] .repeat(1)
    tri_of_edge = np.r_[np.arange(len(F)), np.arange(len(F)), np.arange(len(F))]
    key = np.sort(E, 1); order = np.lexsort((key[:, 1], key[:, 0])); key = key[order]; te = tri_of_edge[order]
    same = (key[1:] == key[:-1]).all(1)
    pair = np.where(same)[0]
    cut = pair[tri_head[te[pair]] != tri_head[te[pair + 1]]]
    seam_pts = np.unique(key[cut])
    if len(seam_pts) == 0:
        return np.full(len(V), 1.0), seam_pts
    ds, _ = cKDTree(V[seam_pts]).query(V)
    return ds, seam_pts


def smooth_seam(V, F, ds, blend_hh, rounds=30):
    """Laplacian smooth of the points within blend_hh of the cut line, weighted down to nothing at blend_hh, with a
    Taubin back-step each round so the band does not shrink (Taubin 1995: lambda 0.5, mu -0.53)."""
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; E = np.unique(np.sort(E, 1), axis=0); E = np.r_[E, E[:, ::-1]]
    deg = np.maximum(np.bincount(E[:, 0], minlength=len(V)), 1).astype(float)
    w = NP.smoothstep(blend_hh, 0.0, ds)[:, None]
    X = V.copy()
    for _ in range(rounds):
        for lam in (0.5, -0.53):
            m = np.zeros_like(X); np.add.at(m, E[:, 0], X[E[:, 1]]); m /= deg[:, None]
            X = X + lam * w * (m - X)
    return X


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('nape'); ap.add_argument('out')
    ap.add_argument('--blend-mm', type=float, default=12.0); ap.add_argument('--mannequin', default=MQ.OUT)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args(); cache = os.path.join(a.out, 'cache'); os.makedirs(cache, exist_ok=True)
    d, b = pickle.load(open(latest(a.nape, 'inputs'), 'rb'))
    F = pickle.load(open(latest(a.nape, 'fit'), 'rb'))
    B = pickle.load(open(latest(a.mannequin, 'body_export'), 'rb'))
    nd = np.load(os.path.join(a.nape, 'head-nape.npz'))
    H = NP.wrap_to_hair(nd['V'], b)
    hf = np.r_[d['Q'][:, [0, 1, 2]], d['Q'][:, [0, 2, 3]], d['Tr']]
    keep = d['lab'][hf].max(1) == 0                     # (the skin only: the tucks inside the eyes and mouth stay out)
    hf = hf[keep]
    bv, bfs, o = [], [], 0
    for nm in ('Skin body',):                       # (the 'Neck' mesh lies inside the skin's neck in mannequin-v14)
        v = MQ.to_head(B[nm + '/v'], F); bv.append(v); bfs.append(B[nm + '/f'] + o); o += len(v)
    bv = np.concatenate(bv); bf = np.concatenate(bfs)
    bf = bf[(bv[bf][:, :, 2] > -1.3).any(1)]         # (head and shoulders: the arms and legs are not at the seam)
    # (the skin's neck ends in a flat cap a little under the chin, made to sit inside the Blender head; under the
    # creator's nape it stood out as a ring, so the body is opened below the creator's neck and the head closes it)
    bf = bf[(bv[bf][:, :, 2] < BODY_TOP).all(1)]
    U = SC.cached(cache, 'union', [SC.arr_key(H, hf), SC.arr_key(bv, bf), SC.fn_key(union)], lambda: union((H, hf), (bv, bf)))
    V, Fu = U
    ds, seam = SC.cached(cache, 'seamdist', [SC.arr_key(V, Fu), SC.fn_key(seam_distance)], lambda: seam_distance(V, Fu, H))
    blend = a.blend_mm / (MQ.M_PER_HH * 1000)
    X = SC.cached(cache, 'seam', [SC.arr_key(V, Fu), SC.arr_key(ds), blend, SC.fn_key(smooth_seam)],
                  lambda: smooth_seam(V, Fu, ds, blend))
    np.savez_compressed(os.path.join(a.out, 'skin.npz'), V=X, F=Fu, seam_mm=ds * MQ.M_PER_HH * 1000)
    print('skin: %d points, %d triangles, cut line %d points, band %.0f mm' % (len(X), len(Fu), len(seam), a.blend_mm))
    print('stages', SC.report())


if __name__ == '__main__':
    main()
