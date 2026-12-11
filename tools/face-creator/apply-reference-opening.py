#!/usr/bin/env python3
# The baseline eye opening from the Reference eye (John 2026-12-11: "your eye shape is also completely wrong, the cusp and
# sharp edge is on the inside not outside"; card pick "The Reference eye's opening").
# Measured (tools dump, corners_measure): the Warden's visible opening was a symmetric lens, inner corner 126 degrees and
# 4.0 mm open 1 mm in, outer corner 87 degrees and level with the inner. The Reference eye John approved has the point at
# the inner corner (93 degrees, 2.3 mm) and the outer corner 3.2 mm above the inner; EyeWiki (Canthoplasty) gives the outer
# corner up to 3 mm above the inner and the inner corner a sharp almond point. Two upstream causes: the baseline's own
# outline had near-equal corners (99 and 95 degrees, 1.4 mm rise), and the Warden's own eye keys (open, tilt, drawn lids)
# went through a six-point warp that cannot hold a corner.
# This patch: (1) a lid table 'Reference', the Reference eye's visible opening (reference_eye_joined.npz, front-facing skin
# rastered at 0.1 mm) as heights over its corner line per half-width, 401 samples per lid; (2) the baseline's keys take it:
# lidTab 'Reference', tilt 0.143 (3.2 mm of rise over this eye's 22.4 mm; the Reference's own slope is 0.189, 4.2 mm here,
# past EyeWiki's 3 mm), lift 0.162 (the Reference's corner line 0.213 half-widths under the pupil, times RX 0.76); (3) the
# Warden's own tilt, drawn lids and open are dropped, so her opening is the baseline's (her lift, the eye's height on her
# face, stays); (4) the traced-lid opening factors (the old Warden table's) do not apply to this table.
#   python3 apply-reference-opening.py face-creator.html      (after apply-undereye-carry.py, before apply-surround-solve.py)
import sys, json, numpy as np
from scipy import ndimage
page = sys.argv[1]; s = open(page).read()
MARK = '/* reference opening (apply-reference-opening.py) */'
if MARK in s: raise SystemExit('already applied')
P = dict(TILT=0.143, LIFT=0.162, SMOOTH=3.0, N=401)
T = json.load(open(__file__.replace('apply-reference-opening.py', 'face-structure/reference_opening.json')))
tabs = '[' + ', '.join('new Float32Array(%s)' % json.dumps([round(v, 5) for v in t]) for t in (T['top'], T['bot'])) + ']'
def rep(a, b, n=1):
    global s
    if s.count(a) != n: raise SystemExit('anchor %r found %d times' % (a[:60], s.count(a)))
    s = s.replace(a, b)
rep("function lidCurve(top) {", "%s LID_TABLES.Reference = %s;\nfunction lidCurve(top) {" % (MARK, tabs))
rep("if ((P.sculpt || 0) && P.lidTab && LID_TABLES[P.lidTab]) { var kL", "if ((P.sculpt || 0) && P.lidTab && P.lidTab !== 'Reference' /*reference opening: its own heights*/ && LID_TABLES[P.lidTab]) { var kL")
rep("open: 0.64, tilt: 0.0975, lift: 0.183, lidTab: 'Warden', sculpt: 1", "open: 0.64, tilt: %.4f, lift: %.3f, lidTab: 'Reference' /*reference opening*/, sculpt: 1" % (P['TILT'], P['LIFT']))
rep('var FX = {"lift": 0.11, "tilt": 0.08, "lidTab": "", ', 'var FX = {"lift": 0.11, /*reference opening: her tilt, drawn lids and open dropped*/ ')
rep('"browLen": 1.25, "open": 0.76}', '"browLen": 1.25}')
open(page, 'w').write(s); print('ok')
