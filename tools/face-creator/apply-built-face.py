"""A face built in the face-structure pipeline, and the studio light, in the Face Creator (John 2026-12-10, "Export to
face creator with new face and lighting").

    python3 tools/face-creator/apply-built-face.py face-creator.html TABLE.json [TABLE.json ...]   (in place; re-runnable)

1. Built faces. face-structure/scripts/ref_creator_export.py writes, for one face, an offset per vertex of the creator's
   own head (quantised to 0.002 mm), found by moving each vertex onto its closest point on the built surface. The
   creator adds them to the head as the last step of buildHeadGeometry, before normals and the baked shade, when
   P.builtFace names a table and the head has the vertex count it was made on (the same face and sliders; any other
   count leaves the head as the creator builds it). The Reference face uses v31 at the lips it was built with
   (lipUpper 0.8, lipLower 1.5). The creator's eyes and lids stay its own: where our build's lids lie more than 2.5 mm
   from the creator's (the eye build reshaped the opening), those vertices are left in place, faded over 1 mm.
2. Studio light (P.lightRig 'studio'): blender/face/eye_build.py's STUDIO rig, as mannequin_light.py restates a Blender
   rig: each area light becomes a directional light from its direction, at its irradiance on the head relative to the
   key, the key kept at the creator's 2.6 (the skin is calibrated to it). Key 40 deg to the viewer's left and 25 up
   (loop light, SLR Lounge 25 to 50 deg), fill near the camera at a 3:1 ratio (Sekonic), rim behind on the far side
   (B&H three-point), a dim grey world, AgX tone mapping (three r160 AgXToneMapping) and a dark grey backdrop.
"""
import json, math, re, sys

MARK = '/* built face (apply-built-face.py) */'
# the studio rig, from blender/face/eye_build.py STUDIO (kept in step by hand: the numbers are its own)
STUDIO = dict(key=dict(az=-40, el=25, E=3.2), fill=dict(az=10, el=5), ratio=3.0, rim=dict(az=135, el=35, E=2.4), world=0.15)


def page_dir(az, el):      # Blender (sin az cos el, -cos az cos el, sin el) toward the light; page = (bx, bz, -by)
    a, e = math.radians(az), math.radians(el); return [round(math.sin(a) * math.cos(e), 4), round(math.sin(e), 4), round(math.cos(a) * math.cos(e), 4)]


def rig():
    amb = 0.5 * STUDIO['world'] * math.pi * 0.5; kE = STUDIO['key']['E']; fE = max(kE / (STUDIO['ratio'] - 1) - amb, 0)
    Ew = math.pi * 0.5 * STUDIO['world']
    return dict(key=dict(d=page_dir(STUDIO['key']['az'], STUDIO['key']['el']), i=2.6),
                fill=dict(d=page_dir(STUDIO['fill']['az'], STUDIO['fill']['el']), i=round(2.6 * fE / kE, 4)),
                rim=dict(d=page_dir(STUDIO['rim']['az'], STUDIO['rim']['el']), i=round(2.6 * STUDIO['rim']['E'] / kE, 4)),
                hemi=round(2.6 * Ew / kE, 4), bg='#4a4a4a')


def main():
    path = sys.argv[1]; src = open(path).read()
    src = re.sub(r'\n[^\n]*' + re.escape(MARK) + r'[^\n]*', '', src)      # (re-runnable: the last run's lines out)
    tabs = [json.load(open(f)) for f in sys.argv[2:]]
    def put(anchor, text, before=False):
        assert src.count(anchor) == 1, anchor[:80]
        return src.replace(anchor, text + anchor if before else anchor + text)
    src = put("MESH_KEYS.push('sculpt');", "\n%s Object.assign(DEFAULTS, { builtFace: '', lightRig: 'studio' }); if (typeof P !== 'undefined') P.lightRig = 'studio'; MESH_KEYS.push('builtFace');      // (a face built in face-structure, as offsets on the creator's head; the light rig, 'studio' by default (John 2026-12-10, 'make studio lights default'), '' the creator's own)" % MARK)
    T = {t['name']: dict(n=t['n'], dq=t['dq'], i=t['i'], d=t['d'], eye=t.get('eye', [0, 0, 0]), key=t.get('key', '')) for t in tabs}
    body = ("%s var BUILT_FACES = %s; function builtFaceOffsets(nm) { var T = BUILT_FACES[nm]; if (!T) return null; if (!T.I) { var u8 = function (b) { var s = atob(b), a = new Uint8Array(s.length); for (var k = 0; k < s.length; k++) a[k] = s.charCodeAt(k); return a; }; T.I = new Int32Array(u8(T.i).buffer); T.D = new Int16Array(u8(T.d).buffer); } return T; }\n" % (MARK, json.dumps(T)))
    src = put("function buildHeadGeometry() {", body, before=True)
    hook = ("  %s if (P.builtFace) { var BFT = builtFaceOffsets(P.builtFace); if (BFT && BFT.n * 3 === pos.length) { var bfs = BFT.dq * HH / 219; for (var bk = 0; bk < BFT.I.length; bk++) { var bv = BFT.I[bk] * 3; pos[bv] += BFT.D[bk * 3] * bfs; pos[bv + 1] += BFT.D[bk * 3 + 1] * bfs; pos[bv + 2] += BFT.D[bk * 3 + 2] * bfs; } } else if (BFT) console.warn('built face ' + P.builtFace + ': the head has ' + pos.length / 3 + ' vertices, the table ' + BFT.n + '; not applied'); }      // (the built face's offsets, mm in 0.002 steps, onto the creator's own vertices)\n" % MARK)
    a_ = "  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));\n  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));\n  geo.setAttribute('uv1', new THREE.BufferAttribute(uv1, 2));"
    src = put(a_, hook, before=True)
    src = put("      M = { geo: built.geo, eyes: built.eyes, eyeGeos: built.eyes.map(buildEyeGeometry), gv: ++GEO_ID };\n",
              "      %s if (P.builtFace && BUILT_FACES[P.builtFace] && BUILT_FACES[P.builtFace].eye) { var bfe = BUILT_FACES[P.builtFace].eye; M.eyeGeos.forEach(function (g) { g.computeBoundingBox(); var sx = g.boundingBox.min.x + g.boundingBox.max.x > 0 ? 1 : -1; g.translate(-sx * bfe.c[0], -bfe.c[1], -bfe.c[2]); g.scale(bfe.s, bfe.s, bfe.s); g.translate(sx * bfe.t[0], bfe.t[1], bfe.t[2]); if (bfe.car) { var pa = g.attributes.position, nc = bfe.car.length / 3, b0 = pa.count - nc; for (var ci = 0; ci < nc; ci++) { pa.setXYZ(b0 + ci, pa.getX(b0 + ci) + sx * bfe.car[ci * 3], pa.getY(b0 + ci) + bfe.car[ci * 3 + 1], pa.getZ(b0 + ci) + bfe.car[ci * 3 + 2]); } pa.needsUpdate = true; g.computeVertexNormals(); } }); }      // (the eyeballs scaled and moved onto the ball the built face's lids were built round: centre c to t, scale s; page units)\n" % MARK)
    R = rig()
    light = ("%s var LIGHT_RIGS = { studio: %s }, LIGHT_OWN = null; function applyLightRig() { if (!LIGHT_OWN) LIGHT_OWN = { k: key.position.clone(), ki: key.intensity, f: fill.position.clone(), fi: fill.intensity, r: rim.position.clone(), ri: rim.intensity, h: hemi.intensity, tm: renderer.toneMapping, te: renderer.toneMappingExposure, bg: scene.background }; var R = LIGHT_RIGS[P.lightRig], c = new THREE.Vector3(0, 0.5 * HH, 0), D = 24; if (!R) { key.position.copy(LIGHT_OWN.k); key.intensity = LIGHT_OWN.ki; fill.position.copy(LIGHT_OWN.f); fill.intensity = LIGHT_OWN.fi; rim.position.copy(LIGHT_OWN.r); rim.intensity = LIGHT_OWN.ri; hemi.intensity = LIGHT_OWN.h; renderer.toneMapping = LIGHT_OWN.tm; renderer.toneMappingExposure = LIGHT_OWN.te; scene.background = LIGHT_OWN.bg; return; } var at = function (L, d) { L.position.set(c.x + D * d[0], c.y + D * d[1], c.z + D * d[2]); }; at(key, R.key.d); key.intensity = R.key.i; key.color.setRGB(1, 1, 1); at(fill, R.fill.d); fill.intensity = R.fill.i; fill.color.setRGB(1, 1, 1); fill.target = key.target; at(rim, R.rim.d); rim.intensity = R.rim.i; rim.target = key.target; hemi.intensity = R.hemi; hemi.color.setRGB(1, 1, 1); hemi.groundColor.setRGB(1, 1, 1); renderer.toneMapping = THREE.AgXToneMapping; renderer.toneMappingExposure = 1.0; scene.background = new THREE.Color(R.bg); }      // (the studio rig: blender/face/eye_build.py STUDIO restated as directional lights at its irradiance ratios; key 2.6, the skin's calibration)\n" % (MARK, json.dumps(R)))
    src = put("var fill = new THREE.DirectionalLight(0xffe2d2, 0.9); fill.position.set(10, 2, 12); scene.add(fill);\n", light)
    src = put("function update() {\n", "  %s applyLightRig();\n" % MARK)
    i2 = src.index("FACES.Reference.skullWidth = -0.08;"); i3 = src.index('\n', i2)
    src = src[:i3] + ("\n%s Object.assign(FACES.Reference, { builtFace: '%s', lipUpper: 0.8, lipLower: 1.5, lightRig: 'studio' });      // (John 2026-12-10, 'Export to face creator with new face and lighting': the face-structure build (skull, cheek mass, nose-cheek band, the eye seam ring and the outline faired, halves mirrored; the lids mapped by the openings, the balls set to the built ones) on the lips it was built at, under the studio light)" % (MARK, tabs[-1]['name'])) + src[i3:]
    src = put("var FACE_KEYS = MESH_KEYS.concat([", "", before=True)
    i0 = src.index("var FACE_KEYS = MESH_KEYS.concat(["); i1 = src.index('\n', src.index(']);', i0))      # (the statement runs over several lines)
    src = src[:i1 + 1] + "%s FACE_KEYS.push('lightRig');\n" % MARK + src[i1 + 1:]
    open(path, 'w').write(src); print('built face tables:', list(T), 'rig:', json.dumps(R))


if __name__ == '__main__':
    main()
