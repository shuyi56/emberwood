#!/usr/bin/env python3
"""The creator's baked cavity shade brought down to what Blender's light gives (John 2026-12-12: "look at why the blender
render does not have these lines"; "you made the creases far darker than the blender render").

Cause: the creator multiplies a baked cavity shade into the skin's vertex colour (cavityWorld: up to 1.3 x 32 % darker in
red and 37 % in green and blue wherever the skin is shut in: the inner corner of the eye, the lid crease, the side of the
nose, the mouth corners). It is in the albedo, so it darkens the skin under every light, direct light included, and the
shadow map then shades the same hollow again. Blender's head has no such layer: its hollows are darkened only by the
light itself (path traced), and the fill light, the bounce and the subsurface scatter lift them. So the same mesh shows
dark crease lines in the creator and none in Blender.

Fix: the baked shade is scaled by CAV_SHADE. The value is set by measurement, the hollow beside the inner corner against
the cheek below it, in the creator's front view against Blender's (request 491): see the table in the thread and
docs/face/creator-vs-blender-shade.md. The socket's lining keeps its own tints (they are colour, not shade).

    python3 apply-cavity-shade.py face-creator.html
"""
import re, sys
CAV_SHADE = 0.0      # (with the skin bounce, apply-skin-bounce.py, Blender has no such layer: 0)
p = sys.argv[1]; s = open(p).read(); MARK = '/* cavity shade (apply-cavity-shade.py) */'
if MARK in s:
    s = re.sub(r'var CAV_SHADE = [0-9.]+; ' + re.escape(MARK), 'var CAV_SHADE = %s; %s' % (CAV_SHADE, MARK), s); open(p, 'w').write(s); print('cavity shade set', CAV_SHADE); sys.exit(0)
s, n = re.subn(r'\b(0\.3[27]) \* (kk|k2|hk3)\b', r'\1 * CAV_SHADE * \2', s)
a = 'function skinLayersShader(sh) {'
if n < 9 or s.count(a) != 1: print('anchor missing', n); sys.exit(1)
s = s.replace(a, 'var CAV_SHADE = %s; %s\n%s' % (CAV_SHADE, MARK, a), 1)
open(p, 'w').write(s); print('cavity shade', CAV_SHADE, 'at', n, 'sites')
