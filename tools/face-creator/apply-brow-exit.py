#!/usr/bin/env python3
"""The angle a brow hair leaves the skin, from the sources that give a number (apply after apply-brow-bone.py).

apply-brow-bone.py set BROW_REAL.exitDeg to 8 degrees as an experiment, because the journal sources it read
(Gupta 2017; PMC8719974; PMC5561712) say only "as flat as possible". Two eyebrow-transplant sources give the number:
recipient sites are made "at near-flat angles of 10-15 degrees", native brow hair grows at "10-20 degrees or flatter",
and a site that "lifts beyond 20 degrees" stands off the brow (hairtransplantsource.com, eyebrow transplant
technique); "eyebrow hairs grow much flatter, often 10-15 degrees from the skin" (lhcsc.co.uk). The middle of the
range both give is 12.5 degrees; 12 is used. The hair still bends back down to the skin along one arc over its own
length (apply-brow-bone.py), so only the root's lift changes. Study: docs/faces/brow-solver-params.md.
"""
import sys
p = sys.argv[1]; s = open(p).read()
A0 = "exitDeg: 8, count: 0.65"
A1 = "exitDeg: 12, count: 0.65"
if A1 not in s:
    assert s.count(A0) == 1, 'BROW_REAL exitDeg'
    s = s.replace(A0, A1)
open(p, 'w').write(s)
