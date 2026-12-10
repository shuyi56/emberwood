# Fair the ring where the eye build meets the skull skin (John 2026-12-10, circling the outer brow: "one more kink to fix,
# also why is it only one side of the eye"). The bend map (each point's offset from its 3 mm neighbourhood, less the
# 8 mm neighbourhood's scaled offset, the same measure as the jaw band's) shows a crease 0.3 to 1.3 mm deep on an arc
# 17 to 25 mm round the eye centre, identical on both halves, where the fine eye mesh (edges 0.5 to 0.8 mm) joins the
# head's coarser one (1.1 to 2 mm). The key light rakes from the viewer's left, so only the far side's crease shows.
# The fix takes the bend (the part finer than 3 mm) out along the normal in an annulus round each eye and keeps the
# 8 mm form: the lateral orbital rim runs from the brow's tail to the zygoma as one smooth convex margin (Proko,
# 'Planes and forms of the head'; anatomy4sculptors, 'Forming the head'), with no crease on it.
#   python3 ref_seam_fair.py IN.npz OUT.npz      (IN: a composed head V, F, o, as ref_mirror_halves writes)
import numpy as np, sys, json
from scipy.spatial import cKDTree
P = dict(EYE_C=(30.0, 0.0), R_IN=(17, 21), R_OUT=(32, 36), LAT=(34, 40), ITER=4, R3=3.0, R8=8.0, GAP=(3.0, 5.0))      # (mm; the annulus's radii and the rounds EXPERIMENTAL, set from the bend map)
import os; P.update(json.loads(os.environ.get('SEAM_P', '{}')))      # (a second pass round the whole ring, John 2026-12-10 "eye brow mapping is also broken": the same seam runs through the brows at 13 to 17 mm over the eye: SEAM_P='{"R_IN": [12, 15], "LAT": [8, 12]}')
IN, OUT = sys.argv[1:3]
d = dict(np.load(IN)); V = d['V'].astype(float); F = d['F']; o = d['o'].astype(float)
def normals(V):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for k in range(3): np.add.at(N, F[:, k], fn)
    return N / (np.linalg.norm(N, axis=1)[:, None] + 1e-12)
def sm(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
# eye frame: o is the +x eye's apex; the midline is 29.7 mm toward -x of it (ref_face_pack, eye_build --face)
Xe = V[:, 0] - o[0]; Ye = V[:, 1] - o[1]
W = np.zeros(len(V))
for sg in (1, -1):      # both eyes: the -x eye is the mirror through the midline
    D = sg * (Xe + 29.7)      # distance from the midline on this side
    r = np.hypot(D - P['EYE_C'][0], Ye - P['EYE_C'][1])
    W = np.maximum(W, sm(*P['R_IN'], r) * (1 - sm(*P['R_OUT'], r)) * sm(*P['LAT'], D))      # (the outer half only: the inner corner and the nose side are not part of this seam)
# and clear of the eye opening by GAP: at the corners the ring comes within 12 mm of the centre, where the lid's lining
# lies close behind the skin (an open boundary loop: the opening)
from collections import Counter
ec = Counter(tuple(sorted(e)) for f in F for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])))
bv = np.unique([v for e, c in ec.items() if c == 1 for v in e]); bv = bv[np.hypot(np.abs(Xe[bv] + 29.7) - P['EYE_C'][0], Ye[bv]) < 20]
if len(bv): W *= sm(*P['GAP'], cKDTree(V[bv]).query(V)[0])
idx = np.nonzero(W > 1e-3)[0]
def bend(V, N):
    T = cKDTree(V); b = np.zeros(len(idx))
    n3 = T.query_ball_point(V[idx], P['R3']); n8 = T.query_ball_point(V[idx], P['R8'])
    for k, i in enumerate(idx):      # (only neighbours facing the same way: by the outer corner the lid's lining lies within 3 mm, and counting it pulled points into specks)
        a3 = np.array(n3[k]); a3 = a3[N[a3] @ N[i] > 0.5]; a8 = np.array(n8[k]); a8 = a8[N[a8] @ N[i] > 0.5]
        o3 = (V[i] - V[a3].mean(0)) @ N[i]; o8 = (V[i] - V[a8].mean(0)) @ N[i]
        b[k] = o3 - o8 * (P['R3'] / P['R8']) ** 2
    return b
V2 = V.copy(); hist = []
for it in range(P['ITER']):
    N = normals(V2); b = bend(V2, N); hist.append(dict(p5=float(np.percentile(b, 5)), p95=float(np.percentile(b, 95)), mn=float(b.min()), mx=float(b.max())))
    V2[idx] -= (W[idx] * b)[:, None] * N[idx]
N = normals(V2); b = bend(V2, N); hist.append(dict(p5=float(np.percentile(b, 5)), p95=float(np.percentile(b, 95)), mn=float(b.min()), mx=float(b.max())))
d['V'] = V2; np.savez_compressed(OUT, **d)
print(json.dumps(dict(points=int(len(idx)), moved_max=float(np.linalg.norm(V2 - V, axis=1).max()), rounds=hist), indent=0))
