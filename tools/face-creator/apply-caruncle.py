r"""The caruncle in the inner corner at its measured size, coloured as flesh, with its outer edge (the plica) laid
flat onto the ball, as targeted edits of the Face Creator's main.js and the rebuild of face-creator.html.

    python3 tools/face-creator/apply-caruncle.py /mnt/project-files/face-creator/main.js /mnt/project-files/face-creator/face-creator.html

John 2026-12-01 ("fix that problem ... it is not fitting properly the eye", circling the inner corner): the corner
showed a white wedge with a hard diagonal edge. A debug render (the caruncle's vertices in red) showed the wedge is
the caruncle mesh: it was painted with the eye's white (it shares the ball's texture, looked up from the front), it
was 5 mm wide plus its crescent (up to 6 mm onto the white), and its swell stopped at the plica with a slope, so its
outer edge shaded as a crease.

- Size: caruncle_w 5.0 -> 4.0 mm, the caruncle and the plica together (the mesh's crescent spans 0.8 to 1.2 of it,
  3.2 to 4.8 mm): the caruncle 3 mm (u under about 0.6, pink) and the plica's fold beyond it. Levy et al., Eye 23 (2009): the caruncle is "a soft, pink, ovoid body, about 5 mm high
  and 3 mm broad", lying in the lacus lacrimalis medial to the plica semilunaris. Checked on the reference photo
  (wiki_eye, 27.8 px/mm from the 11.71 mm white-to-white of Rufer 2005): caruncle 3.2 mm, plica fold about 1.5 mm.
- Edge: the swell falls as (1 - u)^2 (1 + 2u), zero slope at the plica, so the fold lies onto the ball (was 1 - u^3).
- Colour: a vertex tint on the caruncle only (the ball's vertices stay 1). Targets measured on john_brown_eye:
  caruncle sRGB G/R 0.71, B/R 0.60; plica G/R 0.83, B/R 0.71. Linear multipliers (0.81, 0.37, 0.24) on the caruncle
  (u < 0.5, easing over 0.5 to 0.7) and (0.95, 0.80, 0.70) on the plica, easing to 1 at its edge (u 0.85 to 1.0).
  Rendered caruncle (front, Ranger): sRGB (214, 159, 137), G/R 0.74, B/R 0.64.
Mirror: blender/shared/orbit.py (caruncle_w, the swell).
"""
import sys

MARK = '/* @@CARUNCLE@@ */'
MAIN_EDITS = [
    ("brow_ahead: 10.0, cheek_behind: 2.0, caruncle_w: 5.0",
     "brow_ahead: 10.0, cheek_behind: 2.0, caruncle_w: 4.0"),
    ("Math.pow(Math.sin(Math.PI * Math.min(1, 0.2 + 0.8 * u)), 0.8) * (1 - u * u * u);",
     "Math.pow(Math.sin(Math.PI * Math.min(1, 0.2 + 0.8 * u)), 0.8) * (1 - u) * (1 - u) * (1 + 2 * u);      // " + MARK + " (the plica laid flat onto the ball: no slope at its edge)"),
    ("    P.push([side * (S.cx + xl), y, z]);\n",
     "    P.push([side * (S.cx + xl), y, z]); U.push(u);\n"),
    ("  return { P: P, F: oFacing(P, F, [side * S.cx, S.cy, S.cz]) };\n}\n\n\n/* the sockets carved",
     "  return { P: P, F: oFacing(P, F, [side * S.cx, S.cy, S.cz]), U: U };\n}\n\n\n/* the sockets carved"),
    ("  var w = S.caruncle_w, P = [], F = [], i, j;\n",
     "  var w = S.caruncle_w, P = [], F = [], U = [], i, j;\n"),
    ("  G.F.forEach(function (f) { idx.push(f[0], f[1], f[2]); });\n",
     "  // " + MARK + " (the caruncle's flesh: a tint on its vertices only, pink in the mound easing to the white over the plica: apply-caruncle.py)\n"
     "  var col = new Float32Array(n * 3).fill(1);\n"
     "  C.U.forEach(function (cu, ci) { var cw = 1 - osm(0.5, 0.7, cu), pw = 1 - osm(0.85, 1.0, cu), k = (nG + ci) * 3; col[k] = 1 - 0.05 * pw - 0.14 * cw; col[k + 1] = 1 - 0.2 * pw - 0.43 * cw; col[k + 2] = 1 - 0.3 * pw - 0.46 * cw; });\n"
     "  G.F.forEach(function (f) { idx.push(f[0], f[1], f[2]); });\n"),
    ("  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));\n  geo.setIndex(idx); geo.computeVertexNormals();\n  // (orbit's frame to three's mirrors",
     "  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2)); geo.setAttribute('color', new THREE.BufferAttribute(col, 3));\n  geo.setIndex(idx); geo.computeVertexNormals();\n  // (orbit's frame to three's mirrors"),
    ("return new THREE.MeshPhysicalMaterial({ map: t, roughness: 0.22, clearcoat: 1,",
     "return new THREE.MeshPhysicalMaterial({ map: t, vertexColors: true, roughness: 0.22, clearcoat: 1,"),
    ("  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));\n  geo.setIndex(idx); geo.computeVertexNormals();\n  // keep the normals",
     "  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2)); geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3).fill(1), 3));\n  geo.setIndex(idx); geo.computeVertexNormals();\n  // keep the normals"),
]


def edit(src, edits, what):
    for old, new in edits:
        n = src.count(old)
        if n != 1:
            raise SystemExit('%s: anchor found %d times, nothing written:\n%s' % (what, n, old[:300]))
        src = src.replace(old, new)
    return src


def main(main_path, html_path):
    old_main = open(main_path, encoding='utf-8').read()
    html = open(html_path, encoding='utf-8').read()
    if MARK in old_main and MARK in html:
        print('already has the caruncle')
        return
    new_main = edit(old_main, MAIN_EDITS, 'main.js')
    i = html.index('<script type="module">') + len('<script type="module">')
    j = html.index('</script>', i)
    body = html[i:j]
    if not body.rstrip().endswith(old_main.strip()):
        raise SystemExit('the html does not end its module with the current main.js; rebuild it by hand')
    k = len(body.rstrip()) - len(old_main.strip())
    open(main_path, 'w', encoding='utf-8').write(new_main)
    open(html_path, 'w', encoding='utf-8').write(html[:i] + body[:k] + new_main.strip() + '\n' + html[j:])
    print('caruncle written into', main_path, 'and', html_path)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
