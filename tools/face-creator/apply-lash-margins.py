"""Lashes and liner painted on the lids' real margins (John 2026-12-10: "fix the eyelash paint creator so it actually
respects the eyelids properly").

paintLashes drew every lash from the lids' curve as the eye spec draws it (lidTop / lidBot in the eye's frame). The
mesh's lids are not that curve: the sculpt base's lids, the frame warp and the inner corner (apply-medial-canthus.py)
put the margin elsewhere, so the upper lashes sat on the lid skin 1 mm or more above the margin and the lower lashes
1 to 2 mm below it on the cheek (eye close-ups, creator_v32_eyes_brows.png and the Warden's). Lashes grow from the
lid margin itself, in two to three rows on its anterior lamella just in front of the grey line (Wolff's Anatomy of the
Eye; StatPearls, Eyelid Anatomy), so their roots belong on the margin's front edge.

The margin read off the mesh: the eye's own mesh drawn into a front depth map (CELL mm cells, filled by one cell), and
a head vertex counts as lying in front of the eye where it is more than FRONT mm ahead of it. Over each of NB columns
across the eye (the eye frame's u, from the vertex's texture place, since the paint is laid in texture space), the
upper margin is the lowest such vertex above the corner line and the lower margin the highest below it; the root
height is that vertex's texture height in the frame's units. The rows are smoothed (median of MED) and, where a column
has no margin found (past the corners), or the one found lies more than MAXD mm off the spec's curve (a stray
vertex by the corner drew lashes onto the side of the nose on the Reference face), the spec's curve is kept. A built
face's lids are already mapped onto the spec's opening (ref_creator_export.py), so it takes the tighter MAXD_BUILT. A built face (builtFace) and
any face go the same way: the paint follows whatever lids the mesh has.

    python3 tools/face-creator/apply-lash-margins.py tools/face-creator/face-creator.html
"""
import sys, json
MARK = '/* lash margins (apply-lash-margins.py) */'
P = dict(CELL=0.25, FRONT=0.05, NB=81, MED=5, MAXD=3.5, MAXD_BUILT=1.5)


def patch(src, P):
    src = '\n'.join(l for l in src.split('\n') if MARK not in l)
    a1 = "function paintLashes(eyes) {\n"
    assert src.count(a1) == 1, 'anchor 1'
    fn = ("%s function lashMargins(E) { var LP = %s, mmU = HH / 219, g = head.geometry, pa = g.attributes.position, ua = g.attributes.uv; if (!pa || !ua) return null; "
          "var eg = null; eyeMeshes.forEach(function (m) { var a = m.geometry.attributes.position; if (!a || !a.count) return; var sx = 0; for (var i = 0; i < a.count; i += 50) sx += a.getX(i); if (sx * E.s > 0) eg = a; }); if (!eg) return null; "
          "var c = LP.CELL * mmU, x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, i; for (i = 0; i < eg.count; i++) { var ex = eg.getX(i), ey = eg.getY(i); if (ex < x0) x0 = ex; if (ex > x1) x1 = ex; if (ey < y0) y0 = ey; if (ey > y1) y1 = ey; } "
          "var NX = Math.ceil((x1 - x0) / c) + 1, NY = Math.ceil((y1 - y0) / c) + 1, Z = new Float32Array(NX * NY).fill(-1e9), Z2 = new Float32Array(NX * NY); "
          "for (i = 0; i < eg.count; i++) { var ci = Math.round((eg.getX(i) - x0) / c), cj = Math.round((eg.getY(i) - y0) / c), o = cj * NX + ci; if (eg.getZ(i) > Z[o]) Z[o] = eg.getZ(i); } "
          "for (var cj2 = 0; cj2 < NY; cj2++) for (var ci2 = 0; ci2 < NX; ci2++) { var m2 = -1e9; for (var dj = -1; dj <= 1; dj++) for (var di = -1; di <= 1; di++) { var jj = cj2 + dj, ii = ci2 + di; if (jj >= 0 && jj < NY && ii >= 0 && ii < NX && Z[jj * NX + ii] > m2) m2 = Z[jj * NX + ii]; } Z2[cj2 * NX + ci2] = m2; } "
          "var NB = LP.NB, top = new Float32Array(NB).fill(NaN), bot = new Float32Array(NB).fill(NaN), W = RX * E.k; "
          "for (i = 0; i < pa.count; i++) { var vx = pa.getX(i), vy = pa.getY(i); if (vx < x0 || vx > x1 || vy < y0 || vy > y1) continue; var ze = Z2[Math.round((vy - y0) / c) * NX + Math.round((vx - x0) / c)]; if (ze < -1e8 || pa.getZ(i) < ze + LP.FRONT * mmU) continue; "
          "var uf = (vx - E.ox) * E.s / W, up = vy > E.oz + uf * RX * P.tilt * E.k, xu = (ua.getX(i) - 0.5) * HH, zu = (ua.getY(i) * 1.13 - 0.13) * HH, u = (xu - E.ox) * E.s / W; if (u < -1 || u > 1) continue; "
          "var b = Math.round((u + 1) / 2 * (NB - 1)), dz = (zu - E.oz) / E.k - u * RX * P.tilt; if (up) { if (!(dz >= top[b])) top[b] = dz; } else { if (!(dz <= bot[b])) bot[b] = dz; } } "
          "var med = function (A) { var h = LP.MED >> 1, B = new Float32Array(NB).fill(NaN); for (var k = 0; k < NB; k++) { var w = []; for (var q = k - h; q <= k + h; q++) if (q >= 0 && q < NB && A[q] === A[q]) w.push(A[q]); if (w.length > h) { w.sort(function (p, r) { return p - r; }); B[k] = w[w.length >> 1]; } } return B; }; "
          "return { top: med(top), bot: med(bot), NB: NB }; }      // (the lids' real margins under the eye's frame, for the lashes: see apply-lash-margins.py)\n"
          % (MARK, json.dumps(P)))
    src = src.replace(a1, fn + a1)
    a2 = "    var s = E.s, r = rng(P.seed * 977 + 5 + (s > 0 ? 3 : 0));\n"
    assert src.count(a2) == 1, 'anchor 2'
    sh = ("    %s var LM_ = lashMargins(E), lmAt = function (T, u) { var x = (Math.min(1, Math.max(-1, u)) + 1) / 2 * (LM_.NB - 1), k = Math.floor(x), k1 = Math.min(LM_.NB - 1, k + 1), a = T[k], b = T[k1]; return a === a && b === b ? a + (b - a) * (x - k) : NaN; }, "
          "lmMax = (P.builtFace ? %r : %r) * HH / 219 / E.k, lmTop = function (u) { var v = LM_ ? lmAt(LM_.top, u) : NaN, f = lidTop(u); return v === v && Math.abs(v - f) < lmMax ? v : f; }, lmBot = function (u) { var v = LM_ ? -lmAt(LM_.bot, u) : NaN, f = lidBot(u); return v === v && Math.abs(v - f) < lmMax ? v : f; };      // (roots on the mesh's own margins)\n" % (MARK, P['MAXD_BUILT'], P['MAXD']))
    i0 = src.index(a2) + len(a2); i1 = src.index("    // the smoky liner along the upper lid", i0); i2 = src.index("\n}\n", i1)
    body = src[i0:i2].replace('lidTop(', 'lmTop(').replace('lidBot(', 'lmBot(')
    src = src[:i0] + body + src[i2:]
    return src.replace(a2, a2 + sh)


if __name__ == '__main__':
    s = open(sys.argv[1]).read(); open(sys.argv[1], 'w').write(patch(s, P)); print('patched', sys.argv[1])
