#!/usr/bin/env python3
"""Blender's ambient light, baked per vertex, in place of the creator's own guesses at it (John 2026-12-12: "you are
missing the shadows and roughness", then "Bake Blender's light per vertex"; rejection 693 of the uniform skin bounce).

Blender (blender/face/skull_build.py --bake-light) bakes onto the skin and both ears what three.js cannot compute in
real time: the grey world as each point sees it past the head's own shape, plus every bounce of the suns and the world
off the skin (Cycles' diffuse pass, lighting only). The creator keeps drawing the two suns itself, with its shadow
maps, and takes the rest from the bake: its hemisphere light, the uniform skin bounce and the shadow tone are replaced
on the skin and the ears by the baked irradiance times the creator's own albedo. Units: the bake is radiance for a
white surface (E / pi, Blender's sun strength 3.0); the creator's key is 2.6 for Blender's 3.0, so the bake is scaled by
key.intensity / 3.0 and multiplied by the albedo (three.js radiance albedo / pi times irradiance).

The bake follows the head vertex for vertex (the creator's Warden and Blender's skin share their 84,619 points and the
ears their 11,801 each, blender_head.py). A face whose mesh has another vertex count keeps the creator's own light.

Where the bake is on, the skin's material is Blender's (skull_build.vcol_material: Principled, roughness 0.55, IOR 1.5
so F0 0.04, no sheen, subsurface weight 0.15 at Blender's default scale 0.05 mm, which is no visible scatter): the
creator's sheen (0.35 x sss, 1.2 on the Warden) and its wrapped-light scatter (sss 3.4 on the Warden) are set to zero
and its roughness to 0.55. Blender takes the paint as the albedo as it is, so the creator's fair-skin gain
(skinGain, 1 - 0.16 x fairness, 0.84 on the Warden) is 1 there too (John 2026-12-12, "dont darken the skin anymore"). The ears are put on the same footing: Blender's material, and no painted bowl shade (the
bake's occlusion shades the bowl).

    python3 apply-light-bake.py table LIGHT_BAKE.npz blender-head/light_bake.json   (from the render queue's output)
    python3 apply-light-bake.py apply face-creator.html blender-head/light_bake.json
"""
import base64, gzip, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GUIDE = os.path.join(HERE, '..', '..', 'blender', 'face', 'data', 'guide_head_creator.json.gz')
SMOOTH = 2          # Jacobi passes of the umbrella average over the mesh, to take the bake's Monte Carlo grain out
                    # (256 samples a vertex; a pass reaches one ring, about 1 mm on the face)
MARK = '/* light bake (apply-light-bake.py) */'


def smooth(A, F, n):
    N = len(A); acc = np.zeros_like(A); cnt = np.zeros(N)
    for _ in range(n):
        acc[:] = 0; cnt[:] = 0
        for a, b in ((0, 1), (1, 2), (2, 0)):
            np.add.at(acc, F[:, a], A[F[:, b]]); np.add.at(acc, F[:, b], A[F[:, a]]); np.add.at(cnt, F[:, a], 1); np.add.at(cnt, F[:, b], 1)
        nb = np.where(cnt[:, None] > 0, acc / np.maximum(cnt, 1)[:, None], A); A = 0.5 * A + 0.5 * nb      # (a point in no triangle keeps its own)
    return A


def table(npz, out):
    b = np.load(npz); d = json.load(gzip.open(GUIDE)); parts = d['parts']
    amb = np.asarray(b['amb'], float); nh = int(b['n_head']); ns = [len(parts[0]['p']) // 3, len(parts[3]['p']) // 3, len(parts[4]['p']) // 3]
    assert nh == ns[0] and len(amb) == sum(ns), (nh, len(amb), ns)
    T = dict(key=float(b['key_energy']), parts=[])
    o = 0
    for k, (pi, nm) in enumerate(((0, 'skin'), (3, 'ear'), (4, 'ear'))):
        A = amb[o:o + ns[k]]; o += ns[k]
        F = np.array(parts[pi]['f'], np.int64).reshape(-1, 3); A = smooth(A, F, SMOOTH)
        P = np.array(parts[pi]['p'], float).reshape(-1, 3); side = int(np.sign(P[:, 0].mean())) if nm == 'ear' else 0
        vmax = float(A.max()); q = np.round(255 * np.sqrt(np.clip(A / vmax, 0, 1))).astype(np.uint8)
        T['parts'].append(dict(name=nm, side=side, n=len(A), vmax=vmax, d=base64.b64encode(q.tobytes()).decode()))
        lum = A @ [0.2126, 0.7152, 0.0722]
        print('%-4s %6d points  ambient (white surface) median %.3f p5 %.3f p95 %.3f' % (nm, len(A), np.median(lum), np.percentile(lum, 5), np.percentile(lum, 95)))
    json.dump(T, open(out, 'w')); print('wrote', out, os.path.getsize(out) // 1024, 'KB')


def apply(page, tab):
    s = open(page).read()
    if MARK in s: print('already'); return
    T = json.load(open(tab))
    js = ("%s var LIGHT_BAKE = (function (T) { function dec(p) { var b = atob(p.d), a = new Float32Array(b.length); for (var i = 0; i < b.length; i++) { var q = b.charCodeAt(i) / 255; a[i] = q * q * p.vmax; } return a; }\n"
          "  var o = { key: T.key, ears: {} }; T.parts.forEach(function (p) { if (p.name === 'skin') { o.n = p.n; o.head = dec(p); } else o.ears[p.side] = { n: p.n, a: dec(p) }; }); return o; })(%s);\n" % (MARK, json.dumps(T)))
    E = [
        # the table, before the skin shader's uniforms
        ("var SKIN_BOUNCE_W = new THREE.Vector3();", js + "var SKIN_BOUNCE_W = new THREE.Vector3();"),
        ("skinShadowTone: { value: 1 }, ", "skinShadowTone: { value: 1 }, skinAmbOn: { value: 0 }, skinAmbK: { value: 0 }, "),
        ("attribute vec2 skinZones;\\nvarying vec2 vSkinWrap;\\nvarying vec2 vSkinZones;\\n", "attribute vec2 skinZones;\\nattribute vec3 skinAmb;\\nvarying vec3 vSkinAmb;\\nvarying vec2 vSkinWrap;\\nvarying vec2 vSkinZones;\\n"),
        ("vSkinWrap = skinWrap; vSkinZones = skinZones;", "vSkinWrap = skinWrap; vSkinZones = skinZones; vSkinAmb = skinAmb;"),
        ("'uniform float skinShadowTone;\\n", "'uniform float skinShadowTone, skinAmbOn, skinAmbK;\\nvarying vec3 vSkinAmb;\\n"),
        ("    reflectedLight.indirectDiffuse *= skT / max( dot( skT, vec3( 0.2126, 0.7152, 0.0722 ) ), 1e-3 ); }      // (the shadow tone: apply-shadow-tone.py)",
         "    reflectedLight.indirectDiffuse *= skT / max( dot( skT, vec3( 0.2126, 0.7152, 0.0722 ) ), 1e-3 ); }      // (the shadow tone: apply-shadow-tone.py)\\n"
         "  if ( skinAmbOn > 0.5 ) reflectedLight.indirectDiffuse = vSkinAmb * skinAmbK * material.diffuseColor * ( vec3( 1.0 ) - skCav * SK_AO * SK_DW );      // (Blender baked ambient: apply-light-bake.py)"),
        ("geo.setAttribute('skinZones', new THREE.BufferAttribute(sZones, 2));",
         "geo.setAttribute('skinZones', new THREE.BufferAttribute(sZones, 2)); %s var lbA = LIGHT_BAKE && P.blenderHead && n === LIGHT_BAKE.n ? LIGHT_BAKE.head : null; geo.setAttribute('skinAmb', new THREE.BufferAttribute(lbA ? lbA.slice() : new Float32Array(n * 3), 3)); geo.userData.amb = !!lbA;" % MARK),
        ("head.onBeforeRender = function (r, s, cam) { ",
         "head.onBeforeRender = function (r, s, cam) { %s skinU.skinAmbOn.value = head.geometry.userData.amb ? 1 : 0; skinU.skinAmbK.value = key.intensity / LIGHT_BAKE.key; " % MARK),
        # the ears: the same baked light, on their own material
        ("var earMeshes = [0, 1].map(",
         "%s var earAmbK = { value: 0 }; earMat.onBeforeCompile = function (sh) { sh.uniforms.earAmbK = earAmbK;\n"
         "  sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\\nattribute vec3 earAmb;\\nvarying vec3 vEarAmb;').replace('#include <begin_vertex>', '#include <begin_vertex>\\n  vEarAmb = earAmb;');\n"
         "  sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\\nuniform float earAmbK;\\nvarying vec3 vEarAmb;').replace('#include <lights_fragment_end>', '#include <lights_fragment_end>\\n  if ( earAmbK > 0.0 ) reflectedLight.indirectDiffuse = vEarAmb * earAmbK * material.diffuseColor;'); };\n"
         "var earMeshes = [0, 1].map(" % MARK),
        ("    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3));\n    geo.setIndex(idx); geo.computeVertexNormals();\n    earMeshes[k].geometry = geo;",
         "    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3), 3));\n"
         "    %s var lbE = beq && LIGHT_BAKE && LIGHT_BAKE.ears[e.side] && LIGHT_BAKE.ears[e.side].n === n ? LIGHT_BAKE.ears[e.side].a : null; geo.setAttribute('earAmb', new THREE.BufferAttribute(lbE ? lbE.slice() : new Float32Array(n * 3), 3)); geo.userData.amb = !!lbE;\n"
         "    geo.setIndex(idx); geo.computeVertexNormals();\n    earMeshes[k].geometry = geo;" % MARK),
        # the ears' skin colour where the bake is on: the face's median painted colour, as Blender colours its ears
        # (skull_build.build_skin: the median of the face's paint forward of 40 mm), read here from the face's own
        # texture and vertex colour at the points that face the camera
        ("var base = new THREE.Color(P.skinTone), fl = new THREE.Color(P.flushTone), deep",
         "var base = new THREE.Color(P.skinTone); if (earMeshes[0].geometry.userData.amb) { var ebm = earFaceMedian(); if (ebm) base = ebm; } var fl = new THREE.Color(P.flushTone), deep"),
        ("function colourEars() {",
         "%s function earFaceMedian() { var g = head.geometry, uv = g.attributes.uv, nr = g.attributes.normal, vc = g.attributes.color; if (!uv || !nr) return null;\n"
         "  var W = faceCanvas.width, H = faceCanvas.height, D = fctx.getImageData(0, 0, W, H).data, R = [], G = [], B = [];\n"
         "  for (var i = 0; i < uv.count; i += 7) { if (nr.getZ(i) < 0.85) continue; var x = Math.min(W - 1, Math.max(0, Math.floor(uv.getX(i) * W))), y = Math.min(H - 1, Math.max(0, Math.floor((1 - uv.getY(i)) * H))), o = (y * W + x) * 4;\n"
         "    var c = new THREE.Color().setRGB(D[o] / 255, D[o + 1] / 255, D[o + 2] / 255, THREE.SRGBColorSpace); if (vc) { c.r *= vc.getX(i); c.g *= vc.getY(i); c.b *= vc.getZ(i); } R.push(c.r); G.push(c.g); B.push(c.b); }\n"
         "  if (R.length < 50) return null; var md = function (a) { a.sort(function (p, q) { return p - q; }); return a[a.length >> 1]; }; return new THREE.Color(md(R), md(G), md(B)); }\n"
         "function colourEars() {" % MARK),
        ("var f = 0.6 * e.FL[q] * P.flushAmt, s = clamp(e.SH[q] * 1.3, 0, 1);",
         "var f = 0.6 * e.FL[q] * P.flushAmt, s = earMeshes[k].geometry.userData.amb ? 0 : clamp(e.SH[q] * 1.3, 0, 1);      // (baked: the bake's occlusion shades the bowl)"),
        # Blender's skin material where the bake is on
        ("  hairMesh.visible = !!P.hair; hairExtras.forEach(",
         "  %s if (head.geometry.userData.amb) { skinGain.value = 1; earMat.color.setScalar(1); skinMat.sheen = 0; skinU.skinWrapRGB.value.set(0, 0, 0); if (skinMat.roughnessMap) { skinMat.roughnessMap = null; skinMat.needsUpdate = true; } skinMat.roughness = 0.55; skinMat.ior = 1.5; skinMat.specularIntensity = 1; }\n  else if (!skinMat.roughnessMap) { skinMat.roughnessMap = roughTex; skinMat.roughness = 1; skinMat.ior = 1.4; skinMat.needsUpdate = true; }\n"
         "  if (earMeshes[0].geometry.userData.amb) { earMat.sheen = 0; earMat.roughness = 0.55; earMat.ior = 1.5; earMat.specularIntensity = 1; earAmbK.value = key.intensity / LIGHT_BAKE.key; } else earAmbK.value = 0;\n"
         "  hairMesh.visible = !!P.hair; hairExtras.forEach(" % MARK),
    ]
    for a, b in E:
        if s.count(a) != 1: print('anchor missing (%d):' % s.count(a), a[:90]); sys.exit(1)
        s = s.replace(a, b)
    open(page, 'w').write(s); print('light bake applied')


if __name__ == '__main__':
    {'table': table, 'apply': apply}[sys.argv[1]](sys.argv[2], sys.argv[3])
