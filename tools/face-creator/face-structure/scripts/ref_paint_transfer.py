# The Face Creator's painted skin (its face texture: tone, blush, freckles, the lips' colour, brows, lashes, liner), read
# at every vertex of the creator's head, carried onto the built head as a vertex colour, so Blender's colour render
# shows the same face the creator paints (John 2026-12-10, "the lip is a blender model problem ... it does not match
# the model": Blender drew the whole skin in one flat tone, so the upper lip's vermilion, which the creator draws in
# colour on a low ridge, read as a thin line). Each built vertex takes the colour of its nearest creator vertex, the
# creator's head first moved by the built face's own export table (so the lids, mapped by the openings, line up).
#   python3 ref_paint_transfer.py DUMP.json TABLE.json PAINT.json COMPOSED.npz OUT.npz
import json, sys, base64, numpy as np
from scipy.spatial import cKDTree
MM = 219 / 8.6
dump, tab, paint, comp, out = sys.argv[1:6]
A = np.array(json.load(open(dump))['v'], float).reshape(-1, 3) * MM
T = json.load(open(tab)); I = np.frombuffer(base64.b64decode(T['i']), '<i4'); D = np.frombuffer(base64.b64decode(T['d']), '<i2').reshape(-1, 3) * T['dq']
A[I] += D
Pn = json.load(open(paint)); col = np.array(Pn['col'], float).reshape(-1, 3) / 255.0
assert len(col) == len(A)
C = dict(np.load(comp)); V = C['V'].astype(float)
def normals(X, F):
    n = np.zeros_like(X); fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
    for j in range(3): np.add.at(n, F[:, j], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
# Only creator points whose surface faces the same way as ours give colour (John 2026-12-10, "what are those hollows":
# the creator's lid lining, painted pink, is moved by the table to lie just behind our inner-corner skin, and the plain
# nearest point drew it there as a pink pocket). Of the K nearest, those with N.Ni < NDOT are dropped; if none is left
# the nearest facing point within reach is used.
K, NDOT = 32, 0.5
NA = normals(A, np.array(json.load(open(dump))['f'], int).reshape(-1, 3)); NV = normals(V, C['F'].astype(int))
d, k = cKDTree(A).query(V, k=K); ok = ((NA[k] * NV[:, None, :]).sum(-1) >= NDOT) 
ok[~ok.any(1), 0] = True
w = np.where(ok, 1 / np.maximum(d, 1e-3) ** 2, 0); w[:, 3:] *= np.cumsum(ok, 1)[:, 2:-1] < 3   # the 3 nearest facing points
c = (col[k] * w[..., None]).sum(1) / w.sum(1)[:, None]; d = np.where(ok, d, np.inf).min(1)[:, None]
# The inner corners (John 2026-12-10, "what are those hollows", rejection 615; section cuts inner_corner_cuts.png):
# the creator paints its socket's dusky tone, about (0.72, 0.45, 0.44) against the skin's (0.92, 0.72, 0.65), from
# 10 mm out from the midline, on its flat skin, down its 8-10 mm wall and on the box floor medial of the ball. Our
# sculpt has no box: its skin slopes smoothly to the caruncle (from 15.4 mm out) and faces the camera, so that tone
# drew a pink-brown pocket. Anatomically the medial canthus is plain skin down to the caruncle (the caruncle alone is
# pink, and it is its own mesh in Blender), so on that slope the colour is taken back to the skin tone just medial of
# it (median of SKIN_X), lashes included more than 2.5 mm medial of the tip (the creator's liner runs on to its own
# corner at 10 mm; real lashes stop at the lacrimal punctum, beside the caruncle), ramped in over RAMP mm at each end, out to our opening's inner tip (OPEN_X, 18.4 mm from the
# midline, measured on a flat colour front view of the built head; the caruncle starts 15.4 mm out, under the skin). Lash and liner paint (luminance under LASH_L) is kept.
SKIN_X, CORNER_Y, RAMP, LASH_L, OPEN_X = (5.0, 8.5), 9.0, 1.0, 0.4, 18.4
o = C['o']; px = np.abs(V[:, 0] - o[0] + 29.7); py = V[:, 1] - o[1]
sm = lambda a, b, t: np.clip((t - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((t - a) / (b - a), 0, 1))
inb = np.abs(py) < CORNER_Y
skin = np.median(c[inb & (px > SKIN_X[0]) & (px < SKIN_X[1])], 0)
f = sm(SKIN_X[1] + 0.5, SKIN_X[1] + 0.5 + RAMP, px) * (1 - sm(OPEN_X - RAMP, OPEN_X, px)) * (V[:, 2] > o[2] - 20) * (1 - sm(CORNER_Y - 2, CORNER_Y, np.abs(py)))
f *= np.maximum(sm(LASH_L - 0.1, LASH_L + 0.05, c @ np.array([0.2126, 0.7152, 0.0722])), 1 - sm(OPEN_X - 3.5, OPEN_X - 2.5, px))
corner = f > 0.01; c = c + f[:, None] * (skin - c)
C['skinCol'] = c.astype(np.float32); np.savez_compressed(out, **C)
print(json.dumps(dict(points=len(V), corner_points=int(corner.sum()), far_p95_mm=float(np.percentile(d[:, 0], 95)), far_max_mm=float(d[:, 0].max()))))
