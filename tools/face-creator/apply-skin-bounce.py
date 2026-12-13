#!/usr/bin/env python3
"""The light Blender's path tracer bounces between skin surfaces, added to the creator's skin (John 2026-12-12: "make
the lighting change", after "look at why the blender render does not have these lines").

Both use the same lights (blender/face/skull_build.py: key sun 3.0, fill sun 1.0, a grey world 0.5 at 0.5; the creator's
'blender' rig restates them, apply-blender-head.py). What three.js does not have is the light that reaches a hollow
after bouncing off the skin around it (a hollow sees mostly skin, which reflects its own light into it): Cycles traces it,
three.js does not. Measured in the eyes front view, the hollow beside the inner corner against the cheek below it
(linear luminance): Blender 0.865 (hollow 0.469, cheek 0.542); the creator with the baked cavity shade off 0.639; a
softer key shadow changed nothing (the hollow faces away from the key, it is not in a cast shadow); a fill raised for
everything brought the ratio up but lit the eyes and lashes too.

So a uniform bounce irradiance SKIN_BOUNCE on the skin alone (radiance albedo / pi times it, as three's hemisphere light
gives), chosen by that measurement: 1.4 gives 0.813, 2.2 gives 0.862 (Blender 0.865). Calibrated to Blender's render,
EXPERIMENTAL as a model of the bounce (uniform, not by each point's view of the skin). P.skinBounce scales it.

    python3 apply-skin-bounce.py face-creator.html
"""
import sys
SKIN_BOUNCE = 2.2
p = sys.argv[1]; s = open(p).read(); MARK = '/* skin bounce (apply-skin-bounce.py) */'
if MARK in s: print('already'); sys.exit(0)
E = [
  ("skinShadowTone: { value: 1 }, ", "skinShadowTone: { value: 1 }, skinGI: { value: %s }, %s " % (SKIN_BOUNCE, MARK)),
  ("'uniform float skinShadowTone;\\n", "'uniform float skinShadowTone, skinGI;\\n"),
  ("    reflectedLight.indirectDiffuse *= skT / max( dot( skT, vec3( 0.2126, 0.7152, 0.0722 ) ), 1e-3 ); }      // (the shadow tone: apply-shadow-tone.py)",
   "    reflectedLight.indirectDiffuse *= skT / max( dot( skT, vec3( 0.2126, 0.7152, 0.0722 ) ), 1e-3 ); }      // (the shadow tone: apply-shadow-tone.py)\\n"
   "  reflectedLight.indirectDiffuse += skinGI * skLay * BRDF_Lambert( material.diffuseColor );      // (the skin bounce: apply-skin-bounce.py)"),
  ("skinU.skinShadowTone.value = P.shadowTone == null ? 1 : P.shadowTone;", "skinU.skinShadowTone.value = P.shadowTone == null ? 1 : P.shadowTone; skinU.skinGI.value = %s * (P.skinBounce == null ? 1 : P.skinBounce);" % SKIN_BOUNCE),
]
for a, b in E:
    if s.count(a) != 1: print('anchor missing:', a[:70], s.count(a)); sys.exit(1)
    s = s.replace(a, b)
open(p, 'w').write(s); print('skin bounce', SKIN_BOUNCE)
