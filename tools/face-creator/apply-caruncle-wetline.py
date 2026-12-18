r"""Seat the caruncle on the eye-shape thread's rounded wet line (orbitWetLine, apply-canthus-cusps.py, PR #104) when
the creator has it: the mound starts at the rounded inner tip and its top and bottom follow the two lids' wet lines
at each x, so it fills the lacus lacrimalis between the lids up to the 1.0 mm U of the canthus. Without orbitWetLine
it falls back to orbitMarginZ, as before. Run after apply-caruncle.py.

    python3 tools/face-creator/apply-caruncle-wetline.py main.js face-creator.html

Anatomy: the caruncle (3 mm broad, 5 mm high: Levy et al., Eye 2009) and the plica semilunaris lateral to it fill the
lacus, the space between the lids' medial ends and the ball (Gray's Anatomy: the lacus lacrimalis, the caruncle in it).
"""
import sys

MARK = '/* @@CARUNCLE_WETLINE@@ */'
MAIN_EDITS = [
    ("  var w = S.caruncle_w, P = [], F = [], U = [], i, j;\n",
     "  var w = S.caruncle_w, P = [], F = [], U = [], i, j;\n"
     "  // " + MARK + " (seated on the rounded wet line when there is one: from its inner tip, between its two lids)\n"
     "  var WLc = (typeof orbitWetLine === 'function' && S.canthus_r_med > 0) ? orbitWetLine(S, 800) : null, x0c = WLc ? WLc.tipMed[0] - S.cx : -S.med, LZ = null;\n"
     "  if (WLc) LZ = [WLc.up.slice().reverse(), WLc.lo].map(function (L) { return { x: L.map(function (p) { return p[0] - S.cx; }), z: L.map(function (p) { return p[1]; }) }; });\n"
     "  function cZ(xl, top) { if (!LZ) return orbitMarginZ(S, xl, top); var L = LZ[top ? 0 : 1]; return ointerp(xl, L.x, L.z); }\n"),
    ("    var u = i / n, v = j / m, xl = -S.med + w * u * (0.8 + 0.4 * Math.pow(Math.sin(Math.PI * v), 0.8));\n"
     "    var zt = orbitMarginZ(S, xl, true), zb = orbitMarginZ(S, xl, false), z = zt + (zb - zt) * v;\n",
     "    var u = i / n, v = j / m, xl = x0c + w * u * (0.8 + 0.4 * Math.pow(Math.sin(Math.PI * v), 0.8));\n"
     "    var zt = cZ(xl, true), zb = cZ(xl, false), z = zt + (zb - zt) * v;\n"),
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
        print('already seated on the wet line')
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
    print('caruncle seated on the wet line in', main_path, 'and', html_path)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
