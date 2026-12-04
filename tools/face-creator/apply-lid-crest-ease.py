"""EXPERIMENTAL (John 2026-12-03, full-face render marked up: "Fix the extra lines": a line over each upper lid that hooked
down beside the nose, and one from the outer corner down toward the cheek).

The stretched skin (apply-lid-membrane.py) took over from the lid at the fold's crest at once. A membrane meets its fixed
edge at whatever angle the solve gives, so along the whole crest ring the surface turned a corner: a crease ring round the
eye that wrapped both canthi (on the curvature map, a red ring just outside the fold, round the inner corner toward the
nose and round the outer corner over the hood down to the cheek).

Past the crest the lid's own sheet (which leaves the crest with the fold's slope) now hands over to the membrane across
crease_w (3.5 mm, the crease band's width already in LIFE) instead of in one step, so the surface keeps its slope through
the crest: the same easing as at the rim. The ring round the corners is gone; the upper lid's own crease stays, softer.

    python3 tools/face-creator/apply-lid-crest-ease.py FILES...      (after apply-lid-lower-corner.py)"""
import sys
FILES = sys.argv[1:]
REPL = [("      if (MEM && k > KP + KF) nw = MEM(x, z);      // (past the fold's crest: the stretched surface, orbitMembrane)\n", "      if (MEM && k > KP + KF) nw = nw + (MEM(x, z) - nw) * osm(0, S.crease_w, D - dC[t] - dF);      // (past the fold's crest: the stretched surface, orbitMembrane)\n")]
for f in FILES:
    s = open(f).read()
    for a, b in REPL:
        if b in s and a not in s: continue
        assert s.count(a) == 1, (f, a[:80])
        s = s.replace(a, b)
    open(f, 'w').write(s)
    print(f, 'ok')
