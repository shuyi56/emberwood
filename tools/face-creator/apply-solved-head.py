#!/usr/bin/env python3
"""The accepted solved face drawn in the Face Creator page (John 2026-12-18: "This is old face again", "now our new
one", "Yes"). Writes a SEPARATE page; the page it reads is not changed.

The accepted Warden is the whole-face solve (eye_mould -> face_outline -> face_planes -> perioral_fat -> face_solve,
docs/clothing-solvers/face-midface-constraints-retrospective.md), baked as a mesh: mould_geo_final.json (`nt`: the
re-cut head, 71,677 points; `eyes`: both eyeballs, 6,543 points each, set 1.7 mm further forward). It is in the page's
own frame and units (it was solved from the page's dump-geo.cjs output). No page loaded it: the page drew the
retopologized head from its blend shapes (apply-new-topology.py, 52,896 points) and its own eyes.

Here the new-topology machinery carries it. The baked head replaces the new mesh's rest shape (NT.v0, no blend shapes,
so the sliders do not move it: it is the Warden's solve), its triangles replace the index, and every baked point is
bound to the old head's surface as the page binds its new topology: the solve kept the page's points in order and
added the eye's re-cut rings after them, so the kept points keep the page's own binding and the added ones take their
nearest kept point's, so the skin shader's per-vertex layers (uv, paint, light bake, masks) are carried onto it the way they are
carried onto the new topology. The eyeballs take the baked positions (same vertex order, matched by side).

Not carried yet (a later step): the lashes and brows still grow on the old head's surface (strandSurface(head)), and
the lid margins' lash line comes from the old head's sockets.

    python3 apply-solved-head.py PAGE.html SOLVED_GEO.json PAGE_DUMP_GEO.json OUT.html
      PAGE_DUMP_GEO.json: node dump-geo.cjs PAGE.html DIR Warden (the old head the binding is made on)
"""
import base64, json, sys
import numpy as np


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def bind(P, V, F):
    """nearest point of each P on the triangles (V, F): triangle index and the weights of its 2nd and 3rd corners"""
    import trimesh
    m = trimesh.Trimesh(V, F, process=False)
    q, d, t = trimesh.proximity.closest_point(m, P)
    T = V[F[t]]; bc = trimesh.triangles.points_to_barycentric(T, q)
    return t.astype(np.uint32), np.c_[bc[:, 1], bc[:, 2]].astype(np.float32), d


def main(page, solved, dump, out, nt_table='tools/face-creator/blender-head/new_topology_shapes.json'):
    S = json.load(open(solved)); D = json.load(open(dump))
    V = np.array(S['nt']['v'], np.float32).reshape(-1, 3); Fi = np.array(S['nt']['f'], np.uint32)
    OV = np.array(D['head']['v'], float).reshape(-1, 3); OF = np.array(D['head']['f'], np.int64).reshape(-1, 3)
    # the solve kept the new topology's points in order (its first n points are the page's own, moved) and added the
    # eye's re-cut rings after them. The page's own points keep the page's own binding, so each layer (the lip red, the
    # light bake) moves with its point: a nearest-point binding left the lip paint where the lips used to be (John,
    # "Mouth is messed up"). The added points take the binding of the nearest kept point.
    NTJ = json.load(open(nt_table)); n = NTJ['n']; dec = lambda k, T: np.frombuffer(base64.b64decode(NTJ[k]), T)
    t = np.zeros(len(V), np.uint32); w = np.zeros((len(V), 2), np.float32)
    t[:n] = dec('f', '<u4'); w[:n] = dec('w', '<f4').reshape(-1, 2)
    from scipy.spatial import cKDTree
    dd, k = cKDTree(V[:n]).query(V[n:]); t[n:] = t[k]; w[n:] = w[k]
    print('solved head', len(V), 'points', len(Fi) // 3, 'triangles:', n, 'keep the page binding;', len(V) - n, 'added points take their nearest kept point (median %.2f, max %.2f mm away)' % (np.median(dd) * 25.07, dd.max() * 25.07))
    eyes = [np.array(e['v'], np.float32).reshape(-1, 3) for e in S['eyes']]
    eyes = sorted(eyes, key=lambda e: e[:, 0].mean())      # (left of the page first: x < 0)
    J = dict(n=len(V), v0=b64(V), index=b64(Fi), f=b64(t), w=b64(w), eyeL=b64(eyes[0]), eyeR=b64(eyes[1]), ne=len(eyes[0]))
    s = open(page).read(); MARK = '/* @@SOLVED_HEAD@@ */'
    assert MARK not in s, 'already applied'
    a = "window.__nt = { NT: NT, mesh: ntMesh, sync: newTopoSync, shape: newTopoShape };\n"
    assert s.count(a) == 1, 'needs apply-new-topology.py first'
    s = s.replace(a, a + """%s var SOLVED = %s;
(function () { var dec = function (b, T) { var s = atob(b), u = new Uint8Array(s.length); for (var i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new T(u.buffer); };
  NT.f = dec(SOLVED.f, Uint32Array); NT.w = dec(SOLVED.w, Float32Array); NT.v0 = dec(SOLVED.v0, Float32Array); NT.shapes = []; NT.sk = null;
  ntMesh.geometry = new THREE.BufferGeometry(); ntMesh.geometry.setIndex(new THREE.BufferAttribute(dec(SOLVED.index, Uint32Array), 1));
  SOLVED.eyes = [dec(SOLVED.eyeL, Float32Array), dec(SOLVED.eyeR, Float32Array)]; window.__solved = SOLVED; })();      // (the accepted solved Warden: apply-solved-head.py)
function solvedEyes() {      // the eyeballs where the solve set them (same vertex order; matched by side). The bake holds them in the world frame (dump-geo applies each mesh's matrixWorld), so they are taken back into the mesh's own frame
  var Mi = new THREE.Matrix4(), v = new THREE.Vector3();
  eyeMeshes.forEach(function (m) { var g = m.geometry, pa = g.attributes.position; if (!pa || pa.count !== SOLVED.ne || g.userData.solved) return; var sx = 0; for (var j = 0; j < pa.count; j++) sx += pa.getX(j);
    m.updateWorldMatrix(true, false); Mi.copy(m.matrixWorld).invert(); var E = SOLVED.eyes[sx < 0 ? 0 : 1];
    for (var i = 0; i < pa.count; i++) { v.set(E[i * 3], E[i * 3 + 1], E[i * 3 + 2]).applyMatrix4(Mi); pa.setXYZ(i, v.x, v.y, v.z); }
    pa.needsUpdate = true; g.computeVertexNormals(); g.computeBoundingSphere(); g.userData.solved = true; }); }
""" % (MARK, json.dumps(J)))
    b = "eyeMeshes.forEach(function (m, k) { m.geometry = M.eyeGeos[k]; });"
    n = s.count(b); assert n == 2, n
    s = s.replace(b, b + " solvedEyes();")
    s = s.replace('<title>', '<title>Solved Warden: ', 1)
    open(out, 'w').write(s); print('wrote', out)


if __name__ == '__main__':
    main(*sys.argv[1:5])
