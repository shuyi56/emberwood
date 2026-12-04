"""EXPERIMENTAL (John 2026-12-03, image circling a knob just below the inner corner: "What's that bone there blocking the join").

The knob was the lower lid's own rings, not the inner-corner sheet (it stays with the sheet switched off). The lower plate's
height was cut twice near the inner corner: by the tarsus's ellipse (tarsus_lo * sqrt(1 - u^2)) and again by a fast fade
to 1 mm over the last fifth of the lid (fr0 0 to 0.2). Over that short stretch the plate's rings swung in toward the eye's
centre, where the ball stands further forward, and the lower lid's rings rose 0.4 mm proud of their neighbours (ring 9 at
spokes 132 to 138, 8.0 to 8.2 mm forward against 7.8 on either side), the knob. The lower lid's roll also ended there in
a hook.

The lower tarsus is a crescent that narrows to its canthal tendons (Plastic Surgery Key, Applied Anatomy 2: 3.5 to 4 mm
tall centrally), and the lower lid "curves more gently from the inner corner" than the upper (Searle, Drawing the eye). So
the lower plate now takes the ellipse alone (held to at least 1 mm), and the lower lid's roll fades over the medial half
of the lid (fr0 0.05 to 0.45) instead of the last fifth, so it runs out before the corner instead of turning into it.

Stopped after 3 rounds (off: no change; ellipse only: knob gone; slower roll fade: small gain). Left: the lower roll's
crease still bends up toward the corner where the rings wrap round it, faintly.

    python3 tools/face-creator/apply-lid-lower-corner.py FILES...      (after apply-lid-corner-hood.py)"""
import sys
FILES = sys.argv[1:]
REPL = [("    cT = 1.0 * S.e + (cT - 1.0 * S.e) * osm(0, 0.2, fr0[t]);      // (both lids' plates run down to the same 1 mm at the canthi, so the rings do not collapse or jump there)\n", "    cT = up0 ? 1.0 * S.e + (cT - 1.0 * S.e) * osm(0, 0.2, fr0[t]) : Math.max(1.0 * S.e, cT);      // (both lids' plates run down to the same 1 mm at the canthi, so the rings do not collapse or jump there)\n"), ('    Lsp.push(Lt0); Ux.push(ux0); Uz.push(uz0); dC.push(d0); yC.push(yp); wC.push(osm(0.02, 0.2, fr0[t])); off0.push(o0);\n', '    Lsp.push(Lt0); Ux.push(ux0); Uz.push(uz0); dC.push(d0); yC.push(yp); wC.push(!up0 && LA[t][0] < cx ? osm(0.05, 0.45, fr0[t]) : osm(0.02, 0.2, fr0[t])); off0.push(o0);\n')]
for f in FILES:
    s = open(f).read()
    for a, b in REPL:
        if b in s and a not in s: continue
        assert s.count(a) == 1, (f, a[:80])
        s = s.replace(a, b)
    open(f, 'w').write(s)
    print(f, 'ok')
