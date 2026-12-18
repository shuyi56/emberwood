r"""The caruncle's join to the eyeball: its outer edge (the plica) meets the ball's surface in position and in normal,
so the white runs into the fold with no outline. Run after apply-caruncle.py and apply-caruncle-wetline.py.

    python3 tools/face-creator/apply-caruncle-join.py main.js face-creator.html

John 2026-12-01, "Fix the joining". Measured on the live Ranger (radial height of the caruncle's vertices over a
sphere fitted to the eyeball, 4417 vertices, r 12.00 mm): the plica edge sat 0.03 mm over the ball mid-height but
0.8 to 1.3 mm off it toward the lids, and its normals came from the soft bed, not the ball, so the edge drew as a
line and the mound's 14 x 8 grid showed facets.
- The outer 40 % of the mound (u 0.6 to 1) is drawn onto the ball's sphere, reaching it 0.02 mm inside at the edge so
  the ball covers the seam; held on the wet line within a quarter of its height of each lid, where the lids own it.
- Over the same band the normals turn to the ball's radial normal, so both sides of the seam shade alike.
- The grid is doubled to 28 x 16.
The plica is a fold of conjunctiva lying on the globe (Gray's Anatomy, the plica semilunaris), so its edge belongs on
the ball's surface with the ball's slope.
"""
import sys

MARK = '/* @@CARUNCLE_JOIN@@ */'
MAIN_EDITS = [
    ("function orbitCaruncle(S, side, n, m) {\n  n = n || 14; m = m || 8;\n",
     "function orbitCaruncle(S, side, n, m) {\n  n = n || 28; m = m || 16;      // " + MARK + " (twice the grid: the mound showed facets)\n"),
    ("  var w = S.caruncle_w, P = [], F = [], U = [], i, j;\n",
     "  var w = S.caruncle_w, P = [], F = [], U = [], V = [], i, j;\n"),
    ("    P.push([side * (S.cx + xl), y, z]); U.push(u);\n",
     "    // " + MARK + " (the plica's band, whose normals turn to the ball's: held off within a quarter of the height of each lid)\n"
     "    var bJ = osm(0.6, 1, u) * osm(0, 0.25, Math.min(v, 1 - v));\n"
     "    P.push([side * (S.cx + xl), y, z]); U.push(u); V.push(bJ);\n"),
    ("  return { P: P, F: oFacing(P, F, [side * S.cx, S.cy, S.cz]), U: U };\n",
     "  return { P: P, F: oFacing(P, F, [side * S.cx, S.cy, S.cz]), U: U, J: V };\n"),
    ("  if (out < 0) { var ia = geo.index.array; for (q = 0; q < ia.length; q += 3) { var t = ia[q + 1]; ia[q + 1] = ia[q + 2]; ia[q + 2] = t; } geo.computeVertexNormals(); }\n",
     "  if (out < 0) { var ia = geo.index.array; for (q = 0; q < ia.length; q += 3) { var t = ia[q + 1]; ia[q + 1] = ia[q + 2]; ia[q + 2] = t; } geo.computeVertexNormals(); }\n"
     "  // " + MARK + " (the plica's normals turned to the ball's radial normal over the band drawn onto it, so the seam shades alike)\n"
     "  var cn = geo.attributes.normal.array;\n"
     "  C.J.forEach(function (b, ci) {\n"
     "    if (!(b > 0)) return;\n"
     "    var k = (nG + ci) * 3, rx = pos[k] - s * S.cx, ry = pos[k + 1] - S.cz, rz = pos[k + 2] + S.cy, rl = Math.hypot(rx, ry, rz) || 1;\n"
     "    var nx = cn[k] + (rx / rl - cn[k]) * b, ny = cn[k + 1] + (ry / rl - cn[k + 1]) * b, nz = cn[k + 2] + (rz / rl - cn[k + 2]) * b, nl = Math.hypot(nx, ny, nz) || 1;\n"
     "    cn[k] = nx / nl; cn[k + 1] = ny / nl; cn[k + 2] = nz / nl;\n"
     "  });\n"),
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
        print('already has the join')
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
    print('caruncle join written into', main_path, 'and', html_path)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
