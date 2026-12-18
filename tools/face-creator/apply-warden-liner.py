#!/usr/bin/env python3
"""The Warden without the painted liner (her lower lashes are back since 2026-12-18) (John 2026-12-12: "fix the eyeline color shader something offputting about solid
black"; "let the eyelashes do more of the work"; "the black breaks the illusion of depth of the lashes").

Her preset painted a liner at 0.8 with a 0.5 wing in the default tone #140d0e (near black) on the lid's own skin: a flat
band that sits on the skin, while the grown lashes (apply-strands.py) stand off the lid, shaded and thinning to their
tips. The flat band under them reads as a hole and flattens the lashes. With the liner off, the lash line is drawn by the
lashes' own roots (the root shade, 0.35 at the root, apply-strands.py), as on a bare eye. The slider stays.

    python3 apply-warden-liner.py face-creator.html
"""
import sys
p = sys.argv[1]; s = open(p).read(); i = s.find("'Warden': {"); j = s.find('};', i)
w = s[i:j]
if 'liner: 0.8' not in w and 'lashLow: 78' in w: print('already'); sys.exit(0)
assert w.count('liner: 0.8') == 1 and w.count('wing: 0.5') == 1, 'anchor missing'
w = w.replace('liner: 0.8', 'liner: 0', 1).replace('wing: 0.5', 'wing: 0', 1)
w = w.replace('lashUp: 140', 'lashUp: 140, lashLow: 78', 1)      # (John 2026-12-18: "Bottom lids as well", back from 0 (2026-12-12: "remove bottom lashes"); 75 to 80 lower lashes, Aumond and Bitton 2018, J Optom 11:211)
open(p, 'w').write(s[:i] + w + s[j:]); print('Warden liner off')
