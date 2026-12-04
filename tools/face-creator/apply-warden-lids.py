"""The Warden's lid curves built into the creator (John 2026-12-04: "Merge the changes now").

The eye-shape thread drew the Warden's lids from a traced photo (eye-curves/photo-trace/fit.py), lowered the upper lid
to MRD1 3.3 mm (Evans 2021, women) and set the lower lid at MRD2 5.0 mm (Rana et al. 2023, women), and previewed them
through window.__LIDTAB. Here those two tables (eye-curves/photo-trace/warden-lids-mrd2.json, 401 heights over the
corner line each) become part of the creator: LID_TABLES holds them by name, a face picks one with P.lidTab, and
lidCurve returns it in place of its own construction. The Warden's opening settings go with them (open 0.64, tilt
0.0975, lift 0.183). lidTab is a mesh key, so changing face rebuilds the sockets; every other face keeps lidTab ''
and its own lids. A preview (window.__LIDTAB) still wins.

    python3 tools/face-creator/apply-warden-lids.py FILES...      (after apply-caruncle-pink.py)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, 'eye-curves', 'photo-trace', 'warden-lids-mrd2.json')))
tabs = [[round(v, 5) for v in t] for t in T['__lidtab']]
TABLES = ("var LID_TABLES = {      // (lid tables by name, 401 heights over the corner line from the inner corner (u -1) to the outer\n"
          "  // (u 1): the Warden's from a traced photo, MRD1 3.3 mm, MRD2 5.0 mm: apply-warden-lids.py)\n"
          "  Warden: [new Float32Array(" + json.dumps(tabs[0]) + "), new Float32Array(" + json.dumps(tabs[1]) + ")]\n};\n")
EDITS = [
  ("var LID_CACHE = {};\nfunction lidCurve(top) {\n", "var LID_CACHE = {};\n" + TABLES + "function lidCurve(top) {\n  if (window.__LIDTAB) return window.__LIDTAB[top ? 0 : 1];      // (a preview of curves drawn outside the creator)\n  if (P.lidTab && LID_TABLES[P.lidTab]) return LID_TABLES[P.lidTab][top ? 0 : 1];\n"),
  ("  open: 0.72, tilt: 0.092, peakPos: -0.18,", "  lidTab: '', open: 0.72, tilt: 0.092, peakPos: -0.18,"),
  ("MESH_KEYS.push('socket', 'lift', 'mouthLoops');", "MESH_KEYS.push('socket', 'lift', 'mouthLoops', 'lidTab');"),
  ("lipUpper: 0.75, lipLower: 0.88, smile: 0.3, open: 0.64, tilt: 0.06,", "lipUpper: 0.75, lipLower: 0.88, smile: 0.3, open: 0.64, tilt: 0.0975, lift: 0.183, lidTab: 'Warden',"),
]
for f in sys.argv[1:]:
    s = open(f).read()
    if 'LID_TABLES' in s: print(f, 'already applied'); continue
    s = s.replace("  if (window.__LIDTAB) return window.__LIDTAB[top ? 0 : 1];      // (a preview of curves drawn outside the creator)\n", "")
    for a, b in EDITS:
        assert s.count(a) == 1, (f, a[:50])
        s = s.replace(a, b)
    open(f, 'w').write(s); print(f, 'ok')
