"""EXPERIMENTAL (John 2026-12-04, the inner corner circled on the full-face render: "Fix the canthus").

The caruncle's tint was (0.81, 0.37, 0.24) of the white: orange. On the face it read as an orange bead at the corner,
more so once the rounder canthus (apply-canthus-round.py) showed more of it. The caruncle is a nodule of modified skin
covered by moist conjunctiva, pink to pink-red like the lid's waterline, not orange (EyeWiki, Caruncle; Gray's Anatomy,
the lacrimal caruncle: "a small, reddish, conical body"). The tint is now (0.80, 0.38, 0.40), red and blue level, the
waterline's own pink (206, 104, 100); the plica's band eases to the white as before. Shape unchanged.

    python3 tools/face-creator/apply-caruncle-pink.py FILES...      (after apply-corner-fair.py)"""
import sys
A = "col[k] = 1 - 0.05 * pw - 0.14 * cw; col[k + 1] = 1 - 0.2 * pw - 0.43 * cw; col[k + 2] = 1 - 0.3 * pw - 0.46 * cw;"
B = "col[k] = 1 - 0.05 * pw - 0.15 * cw; col[k + 1] = 1 - 0.2 * pw - 0.42 * cw; col[k + 2] = 1 - 0.2 * pw - 0.40 * cw;"
for f in sys.argv[1:]:
    s = open(f).read()
    if B in s: print(f, 'already applied'); continue
    assert s.count(A) == 1
    open(f, 'w').write(s.replace(A, B)); print(f, 'ok')
