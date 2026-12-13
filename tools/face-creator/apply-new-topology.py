#!/usr/bin/env python3
"""The new head topology shown in the Face Creator (John 2026-12-13: "Add the new mesh to face creator").

blender-head/new_topology_shapes.json (newtopo_shapes.py) holds the cleaned wrap (52,896 points) with the head thread's
blend shapes, and ties each point to the old head's surface (an old triangle and two barycentric weights). Before each
frame the page sets the shape from the blend shapes for the current sliders (clamped to their safe ranges; John
2026-12-13, "Switch to blend shapes now") and carries every per-vertex layer the skin shader
reads (uv, pores, light bake, hair shade, blush masks, lid margins) by the same weights, and normals from the new
mesh's own faces. The old head is still built (its geometry drives the eyes, lids, hair fit and paint) but is not
drawn. The toggle "New head mesh" in the faces bar switches back to the old mesh. Experimental: the head thread's
blend shapes on the new mesh replace this binding when they land.

    python3 apply-new-topology.py face-creator.html blender-head/new_topology_shapes.json
"""
import json, sys
f, tj = sys.argv[1], sys.argv[2]; s = open(f).read(); MARK = '/* @@NEW_TOPOLOGY@@ */'
if MARK in s: print('already applied'); sys.exit(0)
J = json.load(open(tj)); assert 'shapes' in J, 'needs new_topology_shapes.json (newtopo_shapes.py)'
def put(old, new, before=False):
    global s; assert s.count(old) == 1, old[:60]; s = s.replace(old, (new + old) if before else (old + new))

put("var head = new THREE.Mesh(new THREE.BufferGeometry(), skinMat); head.castShadow = true; head.receiveShadow = true; scene.add(head);\n",
"""%s var NEWTOPO = %s;
var ntMesh = new THREE.Mesh(new THREE.BufferGeometry(), skinMat); ntMesh.castShadow = true; ntMesh.receiveShadow = true; ntMesh.visible = false; scene.add(ntMesh);
var NT = { on: !/[?&]oldmesh/.test(location.search), src: null, ver: {}, ok: false, ready: false, sk: null };
(function () { var dec = function (b, T) { var s = atob(b), u = new Uint8Array(s.length); for (var i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new T(u.buffer); };
  NT.f = dec(NEWTOPO.f, Uint32Array); NT.w = dec(NEWTOPO.w, Float32Array); NT.v0 = dec(NEWTOPO.v0, Float32Array); NT.shapes = NEWTOPO.shapes;
  ntMesh.geometry.setIndex(new THREE.BufferAttribute(dec(NEWTOPO.index, Uint32Array), 1));
  var gz = dec(NEWTOPO.deltas, Uint8Array); NEWTOPO = null;      // (the deltas inflated off the main path; the old head is drawn until they are in)
  new Response(new Blob([gz]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer().then(function (buf) {
    NT.shapes.forEach(function (S) { S.idx = new Uint16Array(buf, S.off, S.n); S.D = new Int16Array(buf, S.off + 2 * S.n, S.vals.length * S.n * 3); });
    NT.ready = true; needRender = true; }).catch(function (e) { console.warn('new head shapes', e); }); })();
function newTopoShape(dst) {      // the blend shapes: V0 plus each slider's delta, piecewise linear between its samples, clamped to its safe range
  var key = NT.shapes.map(function (S) { return P[S.k]; }).join('|'); if (key === NT.sk) return false; NT.sk = key;
  dst.set(NT.v0);
  NT.shapes.forEach(function (S) { var v = +P[S.k], V = S.vals, m = V.length; if (!isFinite(v)) return;
    if (S.lim) v = Math.min(S.lim[1], Math.max(S.lim[0], v)); v = Math.min(V[m - 1], Math.max(V[0], v));
    var j = 0; while (j < m - 2 && v > V[j + 1]) j++; var t = (v - V[j]) / (V[j + 1] - V[j] || 1), n = S.n, a = j * n * 3, b = (j + 1) * n * 3, q = S.q, D = S.D, ix = S.idx;
    if (Math.abs(q * ((1 - t) * 1 + t * 1)) === 0) return;
    for (var i = 0; i < n; i++) { var o = ix[i] * 3, p = i * 3; dst[o] += q * (D[a + p] + t * (D[b + p] - D[a + p])); dst[o + 1] += q * (D[a + p + 1] + t * (D[b + p + 1] - D[a + p + 1])); dst[o + 2] += q * (D[a + p + 2] + t * (D[b + p + 2] - D[a + p + 2])); } });
  return true;
}
function newTopoSync() {      // the new mesh rebuilt from the old head as built: only the layers that changed since the last frame
  var g = head.geometry, I = g.index, n = NT.f.length, ng = ntMesh.geometry;
  if (!NT.ready || !g.attributes.position || !I || I.count / 3 < NT.oldTris) return (NT.ok = false);
  var fresh = NT.src !== g; NT.src = g; if (fresh) NT.ver = {};
  var ix = I.array, F = NT.f, W = NT.w, moved = false;
  Object.keys(g.attributes).forEach(function (k) {
    var a = g.attributes[k]; if (k === 'normal' || k === 'position' || NT.ver[k] === a.version) return; NT.ver[k] = a.version;
    var sz = a.itemSize, src = a.array, na = ng.attributes[k];
    if (!na || na.itemSize !== sz) { na = new THREE.BufferAttribute(new src.constructor(n * sz), sz, a.normalized); ng.setAttribute(k, na); }
    var dst = na.array;
    for (var i = 0; i < n; i++) { var t = F[i] * 3, w1 = W[i * 2], w2 = W[i * 2 + 1], w0 = 1 - w1 - w2, p0 = ix[t] * sz, p1 = ix[t + 1] * sz, p2 = ix[t + 2] * sz, o = i * sz;
      for (var c = 0; c < sz; c++) dst[o + c] = w0 * src[p0 + c] + w1 * src[p1 + c] + w2 * src[p2 + c]; }
    na.needsUpdate = true;
  });
  var pa = ng.attributes.position; if (!pa) { pa = new THREE.BufferAttribute(new Float32Array(n * 3), 3); ng.setAttribute('position', pa); NT.sk = null; }
  if (newTopoShape(pa.array)) { pa.needsUpdate = true; moved = true; }
  if (moved) { ng.computeVertexNormals(); ng.computeBoundingSphere(); }
  return (NT.ok = true);
}
window.__nt = { NT: NT, mesh: ntMesh, sync: newTopoSync, shape: newTopoShape };
""" % (MARK, json.dumps(dict(v0=J['v0'], f=J['f'], w=J['w'], index=J['index'], shapes=J['shapes'], deltas=J['deltas'], key=J['key']))))
s = s.replace("var NT = { on:", "var NT = { oldTris: %d, on:" % J['oldTris'], 1)

OLDR = "  if (needRender) { renderer.render(scene, camera); needRender = false; }"
assert s.count(OLDR) == 1
s = s.replace(OLDR, """  if (needRender) { var hv = head.visible, nt = hv && NT.on && newTopoSync();      // (@@NEW_TOPOLOGY@@: the new mesh drawn in the old head's place)
    if (nt) { ntMesh.position.copy(head.position); ntMesh.quaternion.copy(head.quaternion); ntMesh.scale.copy(head.scale); ntMesh.material = head.material; ntMesh.onBeforeRender = head.onBeforeRender; head.visible = false; }
    ntMesh.visible = !!nt; renderer.render(scene, camera); head.visible = hv; ntMesh.visible = false; needRender = false; }""")

put('<button type="button" id="restorepreset" hidden>Restore built-in</button>',
    '<label class="note" title="the wrapped MakeHuman head (52,896 points) with its own blend shapes, drawn in place of the old head; experimental"><input type="checkbox" id="newmesh" checked> New head mesh</label>')
put("window.__fc = {", "%s (function () { var cb = document.getElementById('newmesh'); if (cb) { cb.checked = NT.on; cb.addEventListener('change', function () { NT.on = cb.checked; needRender = true; }); } })();\n" % MARK, before=True)
open(f, 'w').write(s); print('applied', J['key'])
