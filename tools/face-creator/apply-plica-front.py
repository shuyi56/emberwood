"""The plica's edge carried onto the front of the ball (John 2026-12-08, via the sclera thread: "Yes make the fixes").

The caruncle runs from the inner tip of the opening toward the cornea; its outer edge, the plica, lay 7.5 mm from the
eye's axis at mid-height and 9.1 mm at the lids (the tip 12.3 mm; mm of the head's own scale, the 12 mm ball's). At
the lids that is 80 % of the way out to the ball's silhouette, where the surface turns 54 degrees from the camera. In
the front view the white fell from grey 181 to 150 over the last 1 mm before the edge (the sclera thread's measure) and
read as a faint vertical line. The plica semilunaris lies on the front of the globe, a crescent of bulbar conjunctiva
with its concave free border facing the cornea (Gray's Anatomy, the conjunctiva; EyeWiki, Plica semilunaris).

Its edge is carried plica_in = 0.7 mm further toward the cornea at every height (7.5 -> 6.8 mm at mid-height, 9.1 ->
8.4 mm at the lids; the sclera thread asked for 11.4 -> 10.5 in its scale, which reads 1.25 times ours), so it lies
on the front of the ball. The sheet's u still runs from the tip to the edge, so the tint bands (pink under u 0.5 to 0.7,
apply-caruncle-pink.py) and the normal blend (u 0.6 to 1) keep their places in u and widen with it.

    python3 tools/face-creator/apply-plica-front.py FILES...      (after apply-warden-lids.py)"""
import sys
EDITS = [
  ("brow_ahead: 10.0, cheek_behind: 2.0, caruncle_w: 4.0", "brow_ahead: 10.0, cheek_behind: 2.0, caruncle_w: 4.0, plica_in: 0.7"),
  ("caruncle_w: L.caruncle_w * e, canthus_r_med:", "caruncle_w: L.caruncle_w * e, plica_in: L.plica_in * e, canthus_r_med:"),
  ("    var u = i / n, v = j / m, we = w * (0.8 + 0.4 * Math.pow(Math.sin(Math.PI * v), 0.8));\n",
   "    var u = i / n, v = j / m, we = w * (0.8 + 0.4 * Math.pow(Math.sin(Math.PI * v), 0.8)) + S.plica_in;      // (the plica's edge carried onto the front of the ball: apply-plica-front.py)\n"),
]
for f in sys.argv[1:]:
    s = open(f).read()
    if 'plica_in' in s: print(f, 'already applied'); continue
    for a, b in EDITS:
        assert s.count(a) == 1, (f, a[:50])
        s = s.replace(a, b)
    open(f, 'w').write(s); print(f, 'ok')
