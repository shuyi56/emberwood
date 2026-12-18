#!/usr/bin/env python3
"""The liner drawn the way it is applied: in the lash roots, darkest there and falling off up the lid, and a wing that
carries on the lower lash line's slope (John 2026-12-18: "Read on eyeliner how they respect the eyelid", then "Yes" to
the proposal in docs/faces/makeup-value-tone-fields.md section 6). EXPERIMENTAL until John accepts it.

On the strands page (apply-strands.py) the upper liner is already laid on the lid's own skin from the measured lash line
outward, never onto the margin or the eye. Two things were left from the painted liner:

1. Its value was a slab: full strength to 0.75 of its width, then a quick edge. A liner is darkest where it meets the
   lashes and softens up the lid, crisp (liquid) or smudged (kohl, gel) (Charlotte Tilbury, "Eyeliner for hooded eyes";
   the artists in mindbodygreen, "How to apply eyeliner"). Now: a full-strength core of 0.35 mm at the roots (the lash
   roots' own band; it keeps the lashes' bases joined to it), then (1 - s)^2 out to the width, with P.linerSoft (0 crisp,
   1 smudged; default 0.5) stretching the fall to 1.6 times the width. The widths are unchanged (0.8 mm inner third
   to 2.4 mm outer at liner 1, apply-eye-makeup.py).
2. The wing did nothing on this page (the painted wing is skipped when strands are on). Artists draw it as the lower lash
   line carried on past the outer corner, up toward the brow's tail, tapering to its tip, with the eye open (Tilbury;
   Rudman in mindbodygreen). Now: from the upper lash line's outer end, along the lower lash line's outer slope (the
   chord over its last 20 %, measured on the solved lid), length 7 mm x P.wing (the painted wing's 0.32 eye units of about
   20 mm), its lower edge on that line and its width rising above it from the corner's liner width to 0.15 mm at the tip.
   Only skin facing forward takes it (the same nz > 0.25 test as the band).

Neither touches the wet line behind the lashes: liner there migrates into the tear film (Goto et al., in Wang and Craig
2018, Clin Optom 10:33), so the margin keeps its own colour.

    python3 apply-lid-liner.py PAGE.html
"""
import sys
p = sys.argv[1]; s = open(p).read()
if '@@LID_LINER@@' in s: print('already'); sys.exit(0)

old_cond = "      if (top && P.liner > 0 && na) {\n        var la = Math.min(0.92, 0.45 + 0.6 * P.liner);"
new_cond = "      if (top && (P.liner > 0 || P.wing > 0) && na) {      /* @@LID_LINER@@ */\n        var la = Math.min(0.92, 0.45 + 0.6 * Math.max(P.liner, 0.5 * P.wing)), soft = P.linerSoft == null ? 0.5 : P.linerSoft;"
assert s.count(old_cond) == 1, 'liner block'
s = s.replace(old_cond, new_cond)

old_o = "          if (o2 < -0.05 * MM) continue;                                       // (the margin side of the lash line: no liner)"
new_o = ("          // (above the lash line on the lid's front, not across the margin: the height up the lid is the lash line's offset\n"
         "          // from the ball's centre with the margin's own direction taken out; the shelf behind the lash line is left bare)\n"
         "          var cj = [Lj[0] - E.c[0], Lj[1] - E.c[1], Lj[2] - E.c[2]], upj = sNorm(sAdd(cj, oj, -sDot(cj, oj))), dv2 = [v2[0] - Lj[0], v2[1] - Lj[1], v2[2] - Lj[2]];\n"
         "          var hup = sDot(dv2, upj); if (hup < -0.05 * MM || o2 < -0.6 * MM) continue;\n"
         "          bd2 = Math.max(0, hup);")
assert s.count(old_o) == 1, 'margin test'
s = s.replace(old_o, new_o)
old_w = "          var wmm = Math.max(0.3, P.liner * (0.04 + 0.08 * smf(-0.3, 1.0, uu2)) * 20) * smf(-0.62, -0.3, uu2);\n          if (wmm <= 0) continue;\n          var k2 = 1 - smf(0.75 * wmm, wmm, bd2 / MM);"
new_w = ("          var wmm = P.liner > 0 ? Math.max(0.3, P.liner * (0.04 + 0.08 * smf(-0.3, 1.0, uu2)) * 20) * smf(-0.62, -0.3, uu2) : 0;\n"
         "          if (wmm <= 0) continue;\n"
         "          // (darkest in the roots, falling off up the lid: a 0.35 mm core, then (1 - s)^2, stretched by the softness)\n"
         "          var dmm = bd2 / MM, reach = wmm * (1 + 0.6 * soft), sx2 = Math.max(0, (dmm - 0.35) / Math.max(0.05, reach - 0.35)), k2 = dmm <= 0.35 ? 1 : Math.pow(Math.max(0, 1 - sx2), 2);")
assert s.count(old_w) == 1, 'liner width'
s = s.replace(old_w, new_w)

# the wing: after the band's vertex loop, still inside the block
old_end = "          if (k2 * la > lin[i2 * 4 + 3]) { lin[i2 * 4] = ltl[0]; lin[i2 * 4 + 1] = ltl[1]; lin[i2 * 4 + 2] = ltl[2]; lin[i2 * 4 + 3] = k2 * la; }\n        }\n      }"
new_end = ("          if (k2 * la > lin[i2 * 4 + 3]) { lin[i2 * 4] = ltl[0]; lin[i2 * 4 + 1] = ltl[1]; lin[i2 * 4 + 2] = ltl[2]; lin[i2 * 4 + 3] = k2 * la; }\n        }\n"
"        // (the wing: the lower lash line carried on past the outer corner, its lower edge on that line, tapering to the tip)\n"
"        var lo = LL.lo;\n"
"        if (P.wing > 0 && lo && lo.length >= 6) {\n"
"          var C = path[path.length - 1].lash, l1 = lo[lo.length - 1].lash, l0 = lo[Math.floor(0.5 * (lo.length - 1))].lash;\n"
"          var dw = sNorm([l1[0] - l0[0], l1[1] - l0[1], l1[2] - l0[2]]), Lw = 7 * P.wing * MM;\n"
"          var w0 = Math.max(0.6, 2.4 * Math.max(P.liner, 0.6)), w1 = 0.15, smw = function (e0, e1, x) { var t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0))); return t * t * (3 - 2 * t); };\n"
"          for (var i3 = 0; i3 < pa.length / 3; i3++) {\n"
"            var nz3 = na[i3 * 3 + 2]; if (nz3 < 0.25) continue;\n"
"            var v3 = [pa[i3 * 3] - C[0], pa[i3 * 3 + 1] - C[1], pa[i3 * 3 + 2] - C[2]], t3 = (v3[0] * dw[0] + v3[1] * dw[1] + v3[2] * dw[2]) / Lw;\n"
"            if (t3 < -0.05 || t3 > 1) continue;\n"
"            var n3 = [na[i3 * 3], na[i3 * 3 + 1], nz3], up3 = sNorm(sCross(n3, dw)); if (up3[1] < 0) up3 = [-up3[0], -up3[1], -up3[2]];\n"
"            var h3 = (v3[0] * up3[0] + v3[1] * up3[1] + v3[2] * up3[2]) / MM, off3 = Math.abs(sDot(v3, n3)) / MM; if (off3 > 1.5) continue;\n"
"            var wt3 = w0 + (w1 - w0) * Math.max(0, t3); if (h3 < -0.1 || h3 > wt3) continue;\n"
"            var k3 = (1 - smw(0.8 * wt3, wt3, h3)) * (1 - smw(-0.1, 0, -h3)) * (1 - smw(0.9, 1.0, t3)) * Math.min(1, 0.9 / la);\n"
"            if (k3 * la > lin[i3 * 4 + 3]) { lin[i3 * 4] = ltl[0]; lin[i3 * 4 + 1] = ltl[1]; lin[i3 * 4 + 2] = ltl[2]; lin[i3 * 4 + 3] = k3 * la; }\n"
"          }\n"
"        }\n"
"      }")
assert s.count(old_end) == 1, 'liner end'
s = s.replace(old_end, new_end)

old_k = "keyFor(['strands', 'lashUp', 'lashLow', 'lashLen', 'lashLean', 'lashCurl', 'lashThick', 'seed', 'liner', 'linerTone'], 0)"
assert s.count(old_k) == 1, 'strand key'
s = s.replace(old_k, "keyFor(['strands', 'lashUp', 'lashLow', 'lashLen', 'lashLean', 'lashCurl', 'lashThick', 'seed', 'liner', 'linerTone', 'wing', 'linerSoft'], 0)")
old_k2 = "'liner', 'linerTone', 'wing', 'seed', 'strands'], geoVersion)"
if s.count(old_k2) == 1: s = s.replace(old_k2, "'liner', 'linerTone', 'wing', 'linerSoft', 'seed', 'strands'], geoVersion)")
old_ui = "['Liner', null, [['liner', 'Liner', 0, 1.2, 0.01], ['wing', 'Wing', 0, 1, 0.01]]]"
assert s.count(old_ui) == 1, 'liner sliders'
s = s.replace(old_ui, "['Liner', null, [['liner', 'Liner', 0, 1.2, 0.01], ['wing', 'Wing', 0, 1, 0.01], ['linerSoft', 'Liner softness', 0, 1, 0.01]]]")
old_d = 'var DEFAULTS = {'
assert s.count(old_d) == 1, 'defaults'
s = s.replace(old_d, 'var DEFAULTS = { linerSoft: 0.5,', 1)
open(p, 'w').write(s); print('lid liner in')
