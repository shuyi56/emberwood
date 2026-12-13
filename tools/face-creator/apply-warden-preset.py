#!/usr/bin/env python3
"""The Warden's default face as John set it in the Face Creator (John 2026-12-13, iPad screenshot of the Shape tab,
"with the new slider values in the picture i sent save as default warden").

Read off the screenshot's Jaw and chin sliders; only two differ from the built Warden:
  jawWidth  0.03 -> -0.045   (Jaw width)
  jawSharp  0.95 ->  0.86    (Jaw edge crispness)
Jawline edge 1.60, Jaw corner 0.60, Soft under jaw 0, Chin forward 1.30, Chin width 1.10, Chin height 1.15 and
Jaw to chin -0.20 are as built. A direct instruction with values from John: applied as given. The Blender head's
offsets (apply-blender-head.py) are added on top of every face, so this narrows the creator's Warden jaw from the
Blender Warden by the slider's own change; Blender's Warden matches again when blender_head.py is next rebuilt.

    python3 apply-warden-preset.py face-creator.html
"""
import sys
f = sys.argv[1]; s = open(f).read()
OLD = "'Warden': { jawWidth: 0.03, jawDef: 1.6, jawSharp: 0.95, jawAngle: 0.6,"
NEW = "'Warden': { jawWidth: -0.045, jawDef: 1.6, jawSharp: 0.86, jawAngle: 0.6,"      # (John 2026-12-13)
if NEW in s: print('already applied'); sys.exit(0)
assert s.count(OLD) == 1, 'Warden preset line not found'
open(f, 'w').write(s.replace(OLD, NEW)); print('applied')
