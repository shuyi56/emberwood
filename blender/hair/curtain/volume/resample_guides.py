import sys, numpy as np
src, ref, out = sys.argv[1:4]
d = dict(np.load(src, allow_pickle=True)); h = np.load(ref)['guides']
g = d['guides']; G = np.full(h.shape, np.nan)
for i in range(len(g)):
    P = g[i][np.isfinite(g[i]).all(1)]; n = int(np.isfinite(h[i]).all(1).sum())
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, l[-1], n)
    G[i, :n] = np.stack([np.interp(t, l, P[:, c]) for c in range(3)], 1)
d['guides'] = G; np.savez_compressed(out, **d)
