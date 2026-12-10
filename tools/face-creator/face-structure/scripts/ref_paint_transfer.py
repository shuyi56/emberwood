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
d, k = cKDTree(A).query(V, k=3); w = 1 / np.maximum(d, 1e-3) ** 2; c = (col[k] * w[..., None]).sum(1) / w.sum(1)[:, None]
C['skinCol'] = c.astype(np.float32); np.savez_compressed(out, **C)
print(json.dumps(dict(points=len(V), far_p95_mm=float(np.percentile(d[:, 0], 95)), far_max_mm=float(d[:, 0].max()))))
