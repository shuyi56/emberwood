#!/usr/bin/env python3
"""The brow's rest field from the reference photo, zone by zone (apply after apply-brow-exit.py).

The old flow() set every row by one rule: the lower rows 8 degrees over the brow's spine, the upper rows 5 under it,
a head blended in at 50-62 degrees, and a tail that relaxed onto the spine. Measured in the front view against the
photo (docs/faces/brow-solver-params.md, section 6) it had three faults: the head 6-9 degrees too flat, the upper
rows 5-10 degrees too far down through the body (the rows crossing by 15 degrees where the photo's cross by about 5),
and a tail that never turns down or closes in.

Now the field is two tables of angles against the spine, the lower rows and the upper rows, over f = 0 (the head's
medial edge) to 1 (the tail's tip), and a hair's row blends between them by its height in the brow. The values are
the photo's, read with a structure tensor at ten stations (orient.py, brow-study.md: "The field on the ridge"),
with the head's medial edge near upright (JCAS eyebrow FUE: the head's hairs point "directly vertical or superior";
the value at f = 0 is EXPERIMENTAL). Each table entry is a target in the front view; BROW_FIELD.corr holds a
correction per station from the measured result (the carrying onto the ridge adds its own turn), and is labelled
with the round it came from.

"""
import sys
p = sys.argv[1]; s = open(p).read()
F0 = ("      var body = tang + BROW_REAL.row * (0.419 * sm(0.2, -0.9, side) - 0.279 * sm(-0.1, 0.9, side)), head = (62 - 12 * sm(-0.7, -0.35, ub)) * Math.PI / 180;\n"
      "      var w = sm(-0.3, -0.55, ub), tail = sm(0.7, 1.0, ub / P.browLen), a = body * (1 - w) + head * w;\n"
      "      return a * (1 - tail) + tang * tail;\n")
F1 = ("      var f = Math.min(1, Math.max(0, (ub + 0.6) / (1.1 * P.browLen + 0.6))), up = browFieldAt(BROW_FIELD.up, f), lo = browFieldAt(BROW_FIELD.lo, f), tu = sm(-0.9, 0.9, side);      /* the photo's field (apply-brow-field.py) */\n"
      "      return tang + (lo * (1 - tu) + up * tu + browFieldAt(BROW_FIELD.corr, f)) * Math.PI / 180;\n")
DEF = ("var BROW_FIELD = { f: [0, 0.05, 0.15, 0.25, 0.45, 0.6, 0.75, 0.85, 0.95, 1.0],      // (apply-brow-field.py: the rest field, degrees against the spine, from the photo)\n"
       "  up: [71, 46, 23, 3, 0, -2, 0, 19, -50, -74], lo: [72, 47, -3, 5, 5, 3, 22, 22, -19, -28], corr: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };      // (round 2: up and lo moved by 0.7 of the photo minus round 1's measured result, per station)\n"
       "function browFieldAt(T, f) { var K = BROW_FIELD.f; for (var i = 1; i < K.length; i++) if (f <= K[i]) { var t = (f - K[i - 1]) / (K[i] - K[i - 1]); return T[i - 1] + (T[i] - T[i - 1]) * t; } return T[T.length - 1]; }\n")
if F1 not in s:
    assert s.count(F0) == 1, 'flow body'; s = s.replace(F0, F1)
if 'var BROW_FIELD' not in s:
    A = 'var BROW_REAL = {'; assert s.count(A) == 1; i = s.index(A); s = s[:i] + DEF + s[i:]
open(p, 'w').write(s)
