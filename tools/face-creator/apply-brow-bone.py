#!/usr/bin/env python3
"""The brows set on the orbital bone (docs/faces/brow-study.md; John 2026-12-14: "Get the proper locations and anchors
correct I want the beautiful plane breaks as brows trace the eye ridge", "Model the orbital bone and how does that
deform the brow").

Puts the brow table solved on our measured skull (tools/solvers/face/brow_place.py, kept in blender-head/brow_bone.json)
into the page's BROWT, in place of the table solved for the earlier sculpt head. Re-running it with a new table replaces
the old one.

    python3 apply-brow-bone.py face-creator.html [blender-head/brow_bone.json]
"""
import json, os, re, sys
f = sys.argv[1]; tab = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'blender-head', 'brow_bone.json')
s = open(f).read(); T = json.load(open(tab))
pat = re.compile(r'var BROWT = \{ ub0: [-\d.]+, ub1: [-\d.]+, zc: \[[^\]]+\] \};[^\n]*')
assert len(pat.findall(s)) == 1, 'BROWT table not found once'
new = 'var BROWT = { ub0: %s, ub1: %s, zc: [%s] };      // (the brows on the orbital bone: brow_place.py on our measured skull, apply-brow-bone.py; %s)' % (
    T['ub0'], T['ub1'], ','.join('%.5f' % v for v in T['zc']), T['source'])
s = pat.sub(lambda m: new, s)

# real-length hairs. The page grew 2.1 mm hairs at the head, 2.7 in the body and 3.0 at the tail (medians of their 3D
# length on the skin, brow_shots.cjs). A brow hair's anagen lasts 2 to 3 months (Nguyen, Hu and Tosti 2022, PMC9870835)
# at about 0.15 mm a day (White 2015), so grown-out hairs are 8 to 14 mm and an ungroomed brow shows about 5 mm at the
# head, 8 mm in the body and 6.5 mm at the tail (the same values as brow_locks.py, PMC5561712: the head's hairs 5 to 7 mm
# zone). The factors carry the page's lengths to those, region by region, with the page's own regions (head ub < -0.35,
# tail past 0.7 of the brow). Measured after the first pass the head came to 4.4 mm and the tail to 7.8 (the regions
# overlap where the factors blend), so the head's factor is raised by 5/4.4 and the tail's lowered by 6.5/7.8.
# The count: at the old count the longer hairs cover the brow three times over and the body reads as one dark band.
# EXPERIMENTAL: 0.65 of the page's count (about 620 hairs a brow); no source here gives a native brow's hairs per cm2.
DEF = ("var BROW_REAL = { head: 5.0 / 2.1 * 1.13, body: 8.0 / 2.7, tail: 6.5 / 3.0 * 0.83, exitDeg: 8, count: 0.65 };      // (apply-brow-bone.py: real hair lengths, "
       "and the angle the hairs leave the skin)\n"
       "function browRealLen(ub) { var k = lerp(BROW_REAL.head, BROW_REAL.body, sm(-0.45, -0.25, ub)); return lerp(k, BROW_REAL.tail, sm(0.7, 1.0, ub / P.browLen)); }\n")
A = 'var BROWT = {'; assert s.count(A) == 1
if 'var BROW_REAL' not in s: i = s.rindex('\n', 0, s.index(A)) + 1; s = s[:i] + DEF + s[i:]      # (on the lines before the table's)
L0 = "(0.85 + 0.3 * r()) * (ub < -0.35 ? 0.8 : 1);\n"
L1 = "(0.85 + 0.3 * r()) * (ub < -0.35 ? 0.8 : 1) * browRealLen(ub);      /* real lengths (apply-brow-bone.py) */\n"
if L1 not in s: assert s.count(L0) == 1, 'brow hair length line'; s = s.replace(L0, L1)
# the hairs lie flush: "eyebrows placed at the slightest elevated angle grow out like canopies and look unacceptable"
# (Gupta 2017 and the FUE eyebrow series PMC8719974; PMC5561712: "almost as flat as possible"). Each hair leaves the
# skin at BROW_REAL.exitDeg and bends back down to it along one circular arc over its own length, so a long hair stands
# no taller than a short one stands steep: height R (cos(a (1 - 2t)) - cos a), R = L / 2a, over the 0.06 mm the root
# sits in. EXPERIMENTAL: 8 degrees (the sources give no number, only "as flat as possible").
F0 = "      var lift = 0.06 * MM + 0.25 * MM * Math.sin(Math.PI * Math.pow(t, 0.7)) * (1 - 0.3 * t);\n"
F1 = ("      var lift = 0.06 * MM + LR * (Math.cos(AE * (1 - 2 * t)) - Math.cos(AE));      /* a flush arc (apply-brow-bone.py) */\n")
G0 = "    var q = pr.q, nrm = pr.n, pts = [], cols = [], K = H.length - 1;\n"
G1 = ("    var q = pr.q, nrm = pr.n, pts = [], cols = [], K = H.length - 1;\n"
      "    var AE = BROW_REAL.exitDeg * Math.PI / 180, LH = 0; for (var k1 = 1; k1 <= K; k1++) LH += Math.hypot(H[k1][0] - H[k1 - 1][0], H[k1][1] - H[k1 - 1][1]); var LR = LH / (2 * AE);\n")
if F1 not in s:
    assert s.count(F0) == 1 and s.count(G0) == 1, 'brow strand lift lines'; s = s.replace(F0, F1).replace(G0, G1)
D0 = "dmin = 0.022 / Math.sqrt(P.browDensity), cell = dmin / Math.SQRT2, grid = {}, roots = [], tries = 0;\n    while (tries < 60000 && roots.length < 1400 * P.browDensity) {"
D1 = "dmin = 0.022 / Math.sqrt(P.browDensity * BROW_REAL.count), cell = dmin / Math.SQRT2, grid = {}, roots = [], tries = 0;\n    while (tries < 60000 && roots.length < 1400 * P.browDensity * BROW_REAL.count) {"
if D1 not in s: assert s.count(D0) == 1, 'brow root count lines'; s = s.replace(D0, D1)
open(f, 'w').write(s); print('applied')
