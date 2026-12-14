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

The field is smooth (round 5, John 2026-12-14: "what breaks continuity" / "fix it"). Rounds 2 to 4 moved each table
knot by the error at its own station, which fitted the photo station by station but made the field swing: the lower
rows went 42 -> -10 -> 6 degrees within 10 mm of the head, and the rows swapped sides three times, so the field
lines crossed and broke. Hair direction is set by local order between neighbouring follicles (planar cell polarity,
Guo et al. 2004, PMC438967): the field has no such swings. The tables are now one smoothing spline (scipy
UnivariateSpline, k = 3, s = 600) through the photo's ten stations and an upright head at f = 0 (weight 3), read at
21 knots. Through the body the lower rows stay above the upper rows' angle (the herringbone closes, 3 to 14 degrees);
at the head the upper rows stand more upright than the lower (the fan opens).

"""
import sys
p = sys.argv[1]; s = open(p).read()
F0 = ("      var body = tang + BROW_REAL.row * (0.419 * sm(0.2, -0.9, side) - 0.279 * sm(-0.1, 0.9, side)), head = (62 - 12 * sm(-0.7, -0.35, ub)) * Math.PI / 180;\n"
      "      var w = sm(-0.3, -0.55, ub), tail = sm(0.7, 1.0, ub / P.browLen), a = body * (1 - w) + head * w;\n"
      "      return a * (1 - tail) + tang * tail;\n")
F1 = ("      var f = Math.min(1, Math.max(0, ((browRootU === null ? u : browRootU) * Kb + 0.6) / (1.1 * P.browLen + 0.6))), up = browFieldAt(BROW_FIELD.up, f), lo = browFieldAt(BROW_FIELD.lo, f), tu = sm(-0.9, 0.9, side);      /* the photo's field (apply-brow-field.py) */\n"
      "      return tang + (lo * (1 - tu) + up * tu + browFieldAt(BROW_FIELD.corr, f)) * Math.PI / 180;\n")
DEF = ("var browRootU = null;      // (apply-brow-field.py: the root of the hair being grown: its follicle sets its direction)\n"
       "var BROW_FIELD = { f: [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0],      // (apply-brow-field.py: the rest field, degrees against the spine: one smoothing spline through the photo's stations)\n"
       "  up: [69, 50, 34, 21, 10, 3, -3, -6, -7, -6, -3, 0, 3, 5, 6, 4, -1, -11, -25, -46, -60], lo: [69, 46, 27, 13, 4, -2, -5, -5, -4, 0, 3, 8, 11, 14, 16, 16, 13, 7, -2, -16, -34], corr: [-4, -8, -11, -10, -4, 3, 8, 9, 8, 5, 3, 1, 0, 1, 2, 2, 1, -2, -8, -14, -19] };      // (round 5: smooth, the rows never swap in the body, at most 11 degrees of turn per mm; the tip's upper rows held at -60; round 6: corr is one smooth curve for both rows, 0.8 of round 5's mean error, for the turn the ridge adds)\n"
       "function browFieldAt(T, f) { var K = BROW_FIELD.f; for (var i = 1; i < K.length; i++) if (f <= K[i]) { var t = (f - K[i - 1]) / (K[i] - K[i - 1]); return T[i - 1] + (T[i] - T[i - 1]) * t; } return T[T.length - 1]; }\n")
if F1 not in s:
    assert s.count(F0) == 1, 'flow body'; s = s.replace(F0, F1)
if 'var BROW_FIELD' not in s:
    A = 'var BROW_REAL = {'; assert s.count(A) == 1; i = s.index(A); s = s[:i] + DEF + s[i:]
R0 = "      var ROW = z0 - cr[0], steps = 8, u = u0, z = z0, p = px(u, z), jit = 0.18 * angN + 0.08 * (r() - 0.5);\n"
R1 = "      var ROW = z0 - cr[0], steps = 8, u = u0, z = z0, p = px(u, z), jit = 0.18 * angN + 0.08 * (r() - 0.5); browRootU = u0;      /* the zone's angle from the root (apply-brow-field.py) */\n"
if R1 not in s:
    assert s.count(R0) == 1, 'brow hair loop'; s = s.replace(R0, R1)
open(p, 'w').write(s)
