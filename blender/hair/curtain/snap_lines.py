"""Snap John's drawn bang lines to the photo's real bang edge: the boundary between the bang's lit hair (toward the
face) and the darker side hair behind it. Dynamic-programming active contour (Amini, Weymouth & Jain 1990): each
point of his stroke may move along its normal by up to +-R px; the cost is the edge term (luminance falling outward,
smoothed across strands) plus a smoothness term between neighbours and a weak pull to his stroke."""
import json, sys
import numpy as np
from PIL import Image
from scipy import ndimage as nd
R, STEP = 28, 6
img = np.asarray(Image.open('/mnt/project-files/hair-rebuild/curtain-bangs/ref/curtain.jpg').convert('L'), float)
Ls = nd.gaussian_filter(img, 4.0)
gy, gx = np.gradient(Ls)
JL = json.load(open(sys.argv[1]))
out = {}
for name, sd in (('left', -1), ('right', 1)):
    P = np.array(JL[name], float)
    P = np.c_[nd.gaussian_filter1d(P[:, 0], 4), nd.gaussian_filter1d(P[:, 1], 4)]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    q = np.arange(0, s[-1], STEP); P = np.c_[np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])]
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    N = np.c_[T[:, 1], -T[:, 0]]
    N *= np.sign(((P[:, 0] - 362) * N[:, 0] + (P[:, 1] - 420) * N[:, 1]))[:, None] + 1e-9   # outward, away from the face
    offs = np.arange(-R, R + 1, 2)
    n = len(P); C = np.zeros((n, len(offs)))
    for i in range(n):
        Q = P[i] + offs[:, None] * N[i]
        g = nd.map_coordinates(gx, [Q[:, 1], Q[:, 0]], order=1) * N[i, 0] + nd.map_coordinates(gy, [Q[:, 1], Q[:, 0]], order=1) * N[i, 1]
        C[i] = g                                   # outward derivative: negative where light gives way to dark
        top = q[i] < 40                            # the arch over the part has no lit/dark edge: hold his stroke
        C[i] = (0 if top else 1) * C[i] + (6.0 if top else 0.02) * (offs / R) ** 2 * 10
    # DP: smoothness on the change of offset and on its second difference
    D = C.copy(); B = np.zeros_like(C, int)
    for i in range(1, n):
        pen = 0.08 * (offs[None, :] - offs[:, None]) ** 2
        tot = D[i - 1][:, None] + pen
        B[i] = np.argmin(tot, 0); D[i] = C[i] + tot[B[i], np.arange(len(offs))]
    k = np.zeros(n, int); k[-1] = np.argmin(D[-1])
    for i in range(n - 1, 0, -1): k[i - 1] = B[i, k[i]]
    o = nd.gaussian_filter1d(offs[k].astype(float), 1.5)
    S = P + o[:, None] * N
    S = np.r_[S[:1], np.c_[nd.gaussian_filter1d(S[:, 0], 2.5, mode='nearest'), nd.gaussian_filter1d(S[:, 1], 2.5, mode='nearest')][1:]]   # rounds the corner where the edge turns from the side to the bang's lower edge
    out[name] = S.tolist(); out[name + '_offset_px'] = o.round(1).tolist()
    print(name, 'offset px: mean', np.abs(o).mean().round(1), 'max', np.abs(o).max().round(1))
out['note'] = 'bang edge traced on curtain.jpg: John\'s strokes snapped to the lit/dark boundary (snap.py)'
json.dump(out, open(sys.argv[2], 'w'))
