"""EXPERIMENTAL (John 2026-12-03, full-face render with a line along the upper lid: "Eye lashes break the curves").

The painted lashes ran along the upper lid from u -0.88 to 1.07 (u -1 the inner corner, 1 the outer) and the lower from
-0.3 to 1.05. Near the inner corner the upper strokes stood as a dark tuft beside the caruncle, off the lid's curve, and
at both outer ends strokes were rooted past the corner itself.

There are no lashes on the lacrimal part of the lid, medial to the punctum, and the puncta lie about 6 mm (upper) and
6.5 mm (lower) lateral to the medial canthus (lacrimal anatomy: EyeWiki, Lacrimal Drainage System; Plastic Surgery Key,
Applied Anatomy 2). On the Warden's 28 mm fissure, 6 mm is u -0.57. So the upper lashes (and their fuzz) are now rooted
from u -0.57 to the outer corner (1.0), the lower from -0.3 (already lateral of the lower punctum) to 1.0. The outer
lashes still lean toward the temple as before; only their roots stop at the corner.

    python3 tools/face-creator/apply-lash-span.py FILES...      (main.js, face-creator.html, or a combined page)"""
import sys
FILES = sys.argv[1:]
REPL = [("u0 = top ? -0.88 + 1.95 * f : -0.3 + 1.35 * f,", "u0 = top ? -0.57 + 1.57 * f : -0.3 + 1.3 * f,"),
        ("u1 = top2 ? -0.9 + 2.0 * r() : -0.35 + 1.45 * r(),", "u1 = top2 ? -0.57 + 1.57 * r() : -0.35 + 1.35 * r(),")]
for f in FILES:
    s = open(f).read(); n = 0
    for a, b in REPL:
        if b in s and a not in s: continue
        if s.count(a) != 1: continue
        s = s.replace(a, b); n += 1
    open(f, 'w').write(s)
    print(f, 'ok', n)
