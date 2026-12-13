"""Guide lines only, from the render's four cameras (front, front34L, sideL, back), outer layer coloured by root
front-to-back, under layers faint; the head and body as grey points. python3 guide_sheet.py GUIDES.npz OUT.png"""
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = np.load(sys.argv[1], allow_pickle=True); G = d['guides'] * 1000; n = len(G) // 3
lay = d['depth_layer'] if 'depth_layer' in d else np.zeros(len(G), int); R = d['roots'] * 1000
HV = d['head_v'][::4] * 1000; BV = d['body_v'] * 1000; BV = BV[BV[:, 2] > -330]
def view(az):        # camera turned az deg about z from the front (face toward -y); returns (horizontal, depth)
    a = np.radians(az); c, s = np.cos(a), np.sin(a)
    return lambda X: (X[:, 0] * c + X[:, 1] * s, -X[:, 0] * s + X[:, 1] * c)
views = (('front', 0), ('front34L', 35), ('sideL', 90), ('back', 180))
HF = d['head_f']; BF = d['body_f']
def zbuf(f, px=1.5):
    """Nearest depth of the head and body per px-mm cell, from their faces sampled densely (barycentric points)."""
    D = np.full((int(400 / px), int(640 / px)), np.inf)
    for V, Fc in ((d['head_v'] * 1000, HF[:, :3]), (d['body_v'] * 1000, BF[:, :3])):
        T = V[Fc]
        for u, v in [(i / 4, j / 4) for i in range(5) for j in range(5 - i)]:
            X = T[:, 0] * (1 - u - v) + T[:, 1] * u + T[:, 2] * v
            h, dp = f(X); ix = ((h + 200) / px).astype(int); iz = ((X[:, 2] + 340) / px).astype(int)
            ok = (ix >= 0) & (ix < D.shape[0]) & (iz >= 0) & (iz < D.shape[1])
            np.minimum.at(D, (ix[ok], iz[ok]), dp[ok])
    return D, px
fig, ax = plt.subplots(1, 4, figsize=(28, 11.5))
for a, (nm, az) in zip(ax, views):
    f = view(az); D, px = zbuf(f)
    for X in (HV, BV):
        h, dp = f(X); a.scatter(h, X[:, 2], s=0.15, c='0.82', zorder=0)
    order = []
    for i, g in enumerate(G):
        g = g[~np.isnan(g[:, 0])]
        if len(g) < 2: continue
        h, dp = f(g)
        ix = np.clip(((h + 200) / px).astype(int), 0, D.shape[0] - 1); iz = np.clip(((g[:, 2] + 340) / px).astype(int), 0, D.shape[1] - 1)
        hid = dp > D[ix, iz] + 1.0                       # behind the head or body: not drawn (lines break there)
        h = np.where(hid, np.nan, h); order.append((np.nanmean(dp), i, h, g[:, 2]))
    for dp, i, h, z in sorted(order, key=lambda t: -t[0]):        # far lines first
        if lay[i] == 0:
            a.plot(h, z, lw=0.45, c=plt.cm.turbo(np.clip((R[i, 1] + 100) / 210, 0, 1)), zorder=2)
        else:
            a.plot(h, z, lw=0.25, c='0.45', alpha=0.35, zorder=1)
    a.set_aspect('equal'); a.set_xlim(-190, 190); a.set_ylim(-330, 280); a.set_title(nm, fontsize=14); a.axis('off')
fig.suptitle('Guide lines (%s): outer layer coloured by root, blue = front hairline, red = nape; under layers grey' % sys.argv[1].split('/')[-1], fontsize=13, y=0.995)
plt.tight_layout(rect=(0, 0, 1, 0.97)); plt.savefig(sys.argv[2], dpi=70)
