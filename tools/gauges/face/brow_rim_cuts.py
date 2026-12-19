# sagittal section cuts through the clay head at brow stations: skin profile, the brow's hair band, John's line,
# the most forward point of the ridge and where the skin turns 30/45/60 degrees downward into the socket
# usage: brow_rim_cuts.py BROW_GEO.json MESH_GEO.json FIELD_LINES.json OUT.png
import sys, json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = json.load(open(sys.argv[1])); MM = d['mm']
G = json.load(open(sys.argv[2])); P = np.array(G['P']).reshape(-1, 3); N = np.array(G['N']).reshape(-1, 3); I = np.array(G['I']).reshape(-1, 3)
L = json.load(open(sys.argv[3])); J = np.array(L[10])
if J[:, 0].mean() < 0: J = np.array(L[22])
R = np.array([h['pts'][0] for h in d['hairs'] if h['pts'][0][0] > 0])
mc = [c for c in d['canthi'][1] if c['u'] == -1][0]['p']; lc = [c for c in d['canthi'][1] if c['u'] == 1][0]['p']
ec = (mc[0] + lc[0]) / 2
st = [('medial canthus', mc[0]), ('mid head', mc[0] + 4 * MM), ('eye centre', ec), ('lateral limbus', ec + 5.9 * MM), ('lateral canthus', lc[0]), ('tail', lc[0] + 8 * MM)]
def cut(x0):
    segs = []
    A, B, C = P[I[:, 0]], P[I[:, 1]], P[I[:, 2]]
    sel = np.where((np.minimum(np.minimum(A[:, 0], B[:, 0]), C[:, 0]) <= x0) & (np.maximum(np.maximum(A[:, 0], B[:, 0]), C[:, 0]) >= x0))[0]
    out = []
    for t in sel:
        tri = [I[t, 0], I[t, 1], I[t, 2]]; pts = []; ns = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            pa, pb = P[tri[a]], P[tri[b]]
            if (pa[0] - x0) * (pb[0] - x0) < 0:
                f = (x0 - pa[0]) / (pb[0] - pa[0]); pts.append(pa + f * (pb - pa)); ns.append(N[tri[a]] + f * (N[tri[b]] - N[tri[a]]))
        if len(pts) == 2: out.append((pts, ns))
    return out
fig, axs = plt.subplots(1, len(st), figsize=(4 * len(st), 6)); rows = []
for ax, (name, x0) in zip(axs, st):
    sg = cut(x0); Q = []; NN = []
    for pts, ns in sg:
        ax.plot([pts[0][2] / MM, pts[1][2] / MM], [pts[0][1] / MM, pts[1][1] / MM], 'k-', lw=0.8)
        for p, n in zip(pts, ns): Q.append(p); NN.append(n / np.linalg.norm(n))
    Q = np.array(Q); NN = np.array(NN)
    m = abs(R[:, 0] - x0) < 1.2 * MM
    ylo, yhi = (np.percentile(R[m, 1], 3), np.percentile(R[m, 1], 97)) if m.sum() > 3 else (np.nan, np.nan)
    jy = np.interp(x0, J[:, 0], J[:, 1]) if J[0, 0] < J[-1, 0] else np.interp(x0, J[::-1, 0], J[::-1, 1])
    win = (Q[:, 1] > ylo - 14 * MM) & (Q[:, 1] < yhi + 4 * MM) & (Q[:, 2] > Q[:, 2].max() - 25 * MM) & (NN[:, 2] > -0.2)
    q, n = Q[win], NN[win]; o = np.argsort(-q[:, 1]); q, n = q[o], n[o]
    tilt = np.degrees(np.arcsin(np.clip(-n[:, 1], -1, 1)))      # how far the surface faces down
    crest = q[np.argmax(q[:, 2] - 0 * q[:, 1])] if len(q) else None
    marks = {}
    for a in (30, 45, 60):
        k = np.where((tilt >= a) & (q[:, 1] < yhi))[0]
        if len(k): marks[a] = q[k[0]]
    for yy, c, lab in ((ylo, 'saddlebrown', 'brow lower edge'), (yhi, 'peru', 'brow top'), (jy, 'orange', "John's line")):
        ax.axhline(yy / MM, color=c, lw=1.2, label=lab)
    if crest is not None: ax.plot(crest[2] / MM, crest[1] / MM, 'bo', label='most forward point')
    for a, c in ((30, 'g'), (45, 'm'), (60, 'r')):
        if a in marks: ax.plot(marks[a][2] / MM, marks[a][1] / MM, c + 's', label=f'faces {a} deg down')
    ax.set_title(f'{name}  x={x0 / MM:.1f} mm'); ax.set_aspect('equal'); ax.set_ylim(ylo / MM - 22, yhi / MM + 8); ax.set_xlim(Q[:, 2].max() / MM - 22, Q[:, 2].max() / MM + 2)
    rows.append((name, round(ylo / MM, 1), round(jy / MM, 1), round((ylo - jy) / MM, 1), round(crest[1] / MM, 1), *[round(marks[a][1] / MM, 1) if a in marks else None for a in (30, 45, 60)]))
axs[0].legend(fontsize=7, loc='lower left'); plt.tight_layout(); plt.savefig(sys.argv[4], dpi=90)
print('station, brow lower y, John y, gap, forward pt y, 30deg y, 45deg y, 60deg y (mm)')
for r in rows: print(r)
