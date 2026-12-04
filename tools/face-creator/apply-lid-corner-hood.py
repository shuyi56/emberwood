"""EXPERIMENTAL (John 2026-12-03: "read sculpting the eye region more it's probably a missing connection somewhere").

The upper lid's fold roll tapered to nothing at both canthi (wC), and the lower lid had no roll at the outer corner, so the
two lids met at a point with a small loose bump beside it: on the curvature map the fold's bands ended in loops short of the
corner instead of joining the lower lid's. Drawing and sculpting guides agree the upper lid is the longer of the two and
overhangs the lower at the lateral corner, sweeping down toward the cheek: Searle, Drawing the eye ("sweep down towards the
cheek at the outer corner, where it overhangs the lower lid"); Lifedrawing Academy, How to draw eyes ("the upper eyelid is
slightly longer than the lower one and overlaps it at the lateral corner"); Richmond, How to draw caricatures: eyes; Novedge,
Orbital and brow plane construction in ZBrush ("the upper lid commonly overlaps the lower lid near the outer corner").

The roll now carries on round the outer corner at half its height (fold_over / 2 where the upper roll's own weight wC is
gone) and fades along the lower lid's outer fifth (fr0 0 to 0.2), so the fold wraps the corner as one band into the lower
lid and the lower lid's margin tucks behind it. The half height is a judgement, not a measured value: no source above
gives one. Sections against live are unchanged in all eight directions (within 0.01 mm).

    python3 tools/face-creator/apply-lid-corner-hood.py FILES...      (after apply-lid-membrane.py)"""
import sys
FILES = sys.argv[1:]
REPL = [("      }\n      if (MEM && k > KP + KF) nw = MEM(x, z);      // (past the fold's crest: the stretched surface, orbitMembrane)\n", '      }\n      // (the outer corner, EXPERIMENTAL: the upper lid is longer than the lower and overhangs it at the lateral corner, sweeping\n      // down toward the cheek (Searle, Drawing the eye; Lifedrawing Academy; Richmond; Novedge: "the upper lid commonly overlaps\n      // the lower lid near the outer corner"). The fold\'s roll tapered to nothing at both canthi, so the two lids met at a point\n      // and nothing joined them. Here the roll carries on round the outer corner at half its height (fold_over / 2) and fades\n      // along the lower lid\'s outer fifth, so the upper fold hoods the corner and the lower lid tucks behind it)\n      var latw = LA[t][0] > cx ? 1 - osm(0, 0.2, fr0[t]) : 0;\n      if (latw > 0 && k > KP) nw -= 0.5 * S.fold_over * latw * (upT ? 1 - wC[t] : 1) * Math.sin(0.5 * Math.PI * Math.min(1, (k - KP) / KF));\n      if (MEM && k > KP + KF) nw = MEM(x, z);      // (past the fold\'s crest: the stretched surface, orbitMembrane)\n')]
for f in FILES:
    s = open(f).read()
    for a, b in REPL:
        if b in s and a not in s: continue
        assert s.count(a) == 1, (f, a[:80])
        s = s.replace(a, b)
    open(f, 'w').write(s)
    print(f, 'ok')
