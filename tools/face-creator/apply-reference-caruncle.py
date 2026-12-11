#!/usr/bin/env python3
"""The Reference eye's caruncle in place of the builder's sheet (John 2026-12-11: "caruncle read as too big and the lids
do not fold over it"). The data is face-structure/caruncle_ref.json (creator_caruncle_fit.py): the Reference caruncle seated
by the lash-line map the lids use, in mm from the globe's centre (x nasal-negative, up, forward), for the +x eye; the page
mirrors it and scales it by this face's globe radius over the baseline's 12 mm. Run after apply-surround-solve.py:
  python3 apply-reference-caruncle.py face-creator.html face-structure/caruncle_ref.json"""
import sys, json
page, data = sys.argv[1:3]; s = open(page).read(); D = json.load(open(data))
MARK = '/* @@CARUNCLE_REF@@ */'
assert MARK not in s, 'already applied'
blob = json.dumps(dict(p=D['p'], u=D['u'], f=D['f']), separators=(',', ':'))
a = "function orbitCaruncle(S, side, n, m) {\n"
assert s.count(a) == 1
b = ("var CAR_REF = %s;      // (the Reference's caruncle seated in the baseline's corner: creator_caruncle_fit.py)\n" % blob + a +
     "  %s if (CAR_REF && !S.noRefCaruncle) {      // (the Reference's caruncle: its upper, lower and nasal parts lie behind the lids; John 2026-12-11)\n"
     "    var mm = S.r / 12.0, RP = [], RF = CAR_REF.f.map(function (f) { return [f[0], f[1], f[2]]; }), RU = CAR_REF.u.slice(), RJ = [];\n"
     "    CAR_REF.p.forEach(function (q, qi) { RP.push([side * (S.cx + q[0] * mm), S.cy - q[2] * mm, S.cz + q[1] * mm]); RJ.push(osm(0.6, 1, RU[qi])); });\n"
     "    var Fr = oFacing(RP, RF, [side * S.cx, S.cy, S.cz]), nFr = 0; Fr.forEach(function (f, q) { if (f !== RF[q]) nFr++; });\n"
     "    return { P: RP, F: 2 * nFr > RF.length ? RF.map(function (f) { return [f[0], f[2], f[1]]; }) : RF, U: RU, J: RJ };\n"
     "  }\n" % MARK)
s = s.replace(a, b)
t0 = "var cw = 1 - osm(0.5, 0.7, cu), pw = 1 - osm(0.85, 1.0, cu)"
assert s.count(t0) == 1
s = s.replace(t0, "var cw = (typeof CAR_REF !== 'undefined' && CAR_REF ? 1 - osm(0.82, 1.0, cu) * 0.6 : 1 - osm(0.5, 0.7, cu)), pw = 1 - osm(0.85, 1.0, cu)")      # (the Reference's visible wedge lies at u 0.2 to 0.97: pink over it, a little lighter toward the ball)
open(page, 'w').write(s); print('ok caruncle ref')
