#!/usr/bin/env python3
"""The Blender head as every face's base, and the studio light (John 2026-12-11: "rebuild face creator model around
this new model"; "delete everything old so you dont get tripped up").

The page is commit 6270139's (the version the Blender head was built from, vertex for vertex). blender_head.py writes
the Blender head as offsets on that page's Warden: skin, both eyeballs and both ears. This patch adds them to every
face's head as the last step of its build, before normals and the baked shade, so the Warden is the Blender head and
every other face is the Blender head plus its own sliders' change. A face whose mesh has another vertex count is left
as the creator builds it, with a console warning.

Also the studio light rig (blender/face/eye_build.py STUDIO restated as directional lights; key 40 deg to the
viewer's left and 25 up, fill at a 3:1 ratio, rim behind), the default since John 2026-12-10.

    python3 apply-blender-head.py face-creator.html blender-head/blender_head.json
"""
import json, math, sys

MARK = '/* blender head (apply-blender-head.py) */'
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
    path, table = sys.argv[1], sys.argv[2]; src = open(path).read(); T = json.load(open(table))
    if MARK in src: raise SystemExit('already applied')

    def put(anchor, text, before=False, start=0):
        i = src.index(anchor, start); assert before or src.count(anchor) == 1, anchor[:80]
        return src[:i] + text + src[i:] if before else src[:i + len(anchor)] + text + src[i + len(anchor):]

    src = put("MESH_KEYS.push('sculpt');", "\n%s Object.assign(DEFAULTS, { blenderHead: 1, lightRig: 'studio' }); if (typeof P !== 'undefined') { P.blenderHead = 1; P.lightRig = 'studio'; } MESH_KEYS.push('blenderHead');      // (the Blender head under every face, 1 on; the light rig, 'studio' by default)" % MARK)
    body = ("%s var BLENDER_HEAD = %s; function blenderHeadPart(name, n, side) { if (!P.blenderHead) return null; var T = BLENDER_HEAD; for (var k = 0; k < T.parts.length; k++) { var q = T.parts[k]; if (q.name !== name || (side && q.side !== side)) continue; if (q.n !== n) { console.warn('blender head: ' + name + ' has ' + n + ' points, the table ' + q.n + '; not applied'); return null; } if (!q.D) { var s = atob(q.d), a = new Uint8Array(s.length); for (var j = 0; j < s.length; j++) a[j] = s.charCodeAt(j); q.D = new Int16Array(a.buffer); } return q; } return null; } function blenderHeadAdd(pos, q) { var f = BLENDER_HEAD.dq * BLENDER_HEAD.scale; for (var j = 0; j < q.D.length; j++) pos[j] += q.D[j] * f; }\n" % (MARK, json.dumps(T)))
    src = put("function buildHeadGeometry() {", body, before=True)
    h0 = src.index("function buildHeadGeometry() {")
    src = put("  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));", "  %s var bhq = blenderHeadPart('skin', pos.length / 3, 0); if (bhq) blenderHeadAdd(pos, bhq);      // (the Blender head: its offset from the Warden, on every face)\n" % MARK, before=True, start=h0)
    src = put("      M = { geo: built.geo, eyes: built.eyes, eyeGeos: built.eyes.map(buildEyeGeometry), gv: ++GEO_ID };\n",
              "      %s M.eyeGeos.forEach(function (g) { var pa = g.attributes.position, sx = 0; for (var j = 0; j < pa.count; j++) sx += pa.getX(j); var q = blenderHeadPart('eye', pa.count, sx > 0 ? 1 : -1); if (q) { blenderHeadAdd(pa.array, q); pa.needsUpdate = true; g.computeVertexNormals(); g.computeBoundingSphere(); } });      // (the eyeballs where Blender set them)\n" % MARK)
    e0 = src.index("function buildEars() {")
    src = put("    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));", "    %s var bes = 0; for (var bj = 0; bj < pos.length; bj += 3) bes += pos[bj]; var beq = blenderHeadPart('ear', pos.length / 3, bes > 0 ? 1 : -1); if (beq) blenderHeadAdd(pos, beq);      // (the ears where Blender set them)\n" % MARK, before=True, start=e0)
    R = rig()
    light = ("%s var LIGHT_RIGS = { studio: %s }, LIGHT_OWN = null; function applyLightRig() { if (!LIGHT_OWN) LIGHT_OWN = { k: key.position.clone(), ki: key.intensity, f: fill.position.clone(), fi: fill.intensity, r: rim.position.clone(), ri: rim.intensity, h: hemi.intensity, tm: renderer.toneMapping, te: renderer.toneMappingExposure, bg: scene.background }; var R = LIGHT_RIGS[P.lightRig], c = new THREE.Vector3(0, 0.5 * HH, 0), D = 24; if (!R) { key.position.copy(LIGHT_OWN.k); key.intensity = LIGHT_OWN.ki; fill.position.copy(LIGHT_OWN.f); fill.intensity = LIGHT_OWN.fi; rim.position.copy(LIGHT_OWN.r); rim.intensity = LIGHT_OWN.ri; hemi.intensity = LIGHT_OWN.h; renderer.toneMapping = LIGHT_OWN.tm; renderer.toneMappingExposure = LIGHT_OWN.te; scene.background = LIGHT_OWN.bg; return; } var at = function (L, d) { L.position.set(c.x + D * d[0], c.y + D * d[1], c.z + D * d[2]); }; at(key, R.key.d); key.intensity = R.key.i; key.color.setRGB(1, 1, 1); at(fill, R.fill.d); fill.intensity = R.fill.i; fill.color.setRGB(1, 1, 1); fill.target = key.target; at(rim, R.rim.d); rim.intensity = R.rim.i; rim.target = key.target; hemi.intensity = R.hemi; hemi.color.setRGB(1, 1, 1); hemi.groundColor.setRGB(1, 1, 1); renderer.toneMapping = THREE.AgXToneMapping; renderer.toneMappingExposure = 1.0; scene.background = new THREE.Color(R.bg); }      // (the studio rig at its irradiance ratios; key 2.6, the skin's calibration)\n" % (MARK, json.dumps(R)))
    src = put("var fill = new THREE.DirectionalLight(0xffe2d2, 0.9); fill.position.set(10, 2, 12); scene.add(fill);\n", light)
    src = put("function update() {\n", "  %s applyLightRig();\n" % MARK)
    open(path, 'w').write(src); print('ok, table', T['key'])


if __name__ == '__main__':
    main()
