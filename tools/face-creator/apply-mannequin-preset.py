#!/usr/bin/env python3
"""The one mannequin's face as a Face Creator preset (John 2026-12-13: "I mean the mannequin model face add as a
preset").

The mannequin's head (tools/mannequin, HEAD swapped to face-sculpt-study/wrap/subdivided_o29_clean.npz) is, point for
point, the blend shapes' base V0 (shapes.npz: 52,896 points, 0.000 mm apart): the head where every slider's delta is
zero. Each slider's zero sample is the value the head thread sampled the creator at (blender/face/blend_shapes.py,
the middle of vals_<key>; jawUnder's at its first sample), so this preset is those values, read from shapes.npz on
2026-12-13, over the Warden's look (skin, make-up, hair). With them the page draws exactly the mannequin's mesh.
Sliders with no shape (nostrils, sockets, open and the eye-shape sliders) take the same sampled values, so the eyes
and lids sit as they did when the shapes were sampled. No mesh data is added: the page size does not change.

    python3 apply-mannequin-preset.py face-creator.html
"""
import json, sys
f = sys.argv[1]; s = open(f).read(); MARK = '/* @@MANNEQUIN_PRESET@@ */'
if MARK in s: print('already applied'); sys.exit(0)
ZERO = dict(jawWidth=0.033, jawDef=1.625, jawSharp=0.966, jawAngle=0.615, jawUnder=0.0015, chinProj=1.322, chinWidth=1.11,
            chinHeight=1.159, chinTaper=-0.18, cheekWidth=-0.018, cheekbones=1.525, cbHeight=-0.0032, apples=0.67,
            cheekFull=0.57, noseProj=1.264, noseWidth=1.048, noseLen=-0.0054, tipBall=0.78, nostrils=1.12, browRidge=1.625,
            sockets=1.37, eyeSpacing=0.1453, mouthWidth=1.0645, lipUpper=0.767, lipLower=0.897, smile=0.345, open=0.645,
            tilt=0.1002, innerAngle=50.45, innerRun=0.052, archFull=1.26, peakPos=-0.173, outerAngle=44.37, lift=0.185)
OLD = "(function () {\n  var box = document.getElementById('faces');"
assert s.count(OLD) == 1
NEW = ("%s FACES.Mannequin = Object.assign(JSON.parse(JSON.stringify(FACES.Warden)), %s);      // (the mannequin's head: every blend shape at zero)\n"
       "FACE_NOTES.Mannequin = 'The one mannequin\\u2019s head, the new mesh as sculpted';\n" % (MARK, json.dumps(ZERO)))
s = s.replace(OLD, NEW + OLD); open(f, 'w').write(s); print('applied')
