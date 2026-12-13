import sys, numpy as np
src, ref, out = sys.argv[1:4]
d = dict(np.load(src, allow_pickle=True)); h = np.load(ref)['guides']
g = d['guides']; G = np.full((len(g),) + h.shape[1:], np.nan)
for i in range(len(g)):
    P = g[i][np.isfinite(g[i]).all(1)]; j = int(d['src'][i]) if 'src' in d else i
    hj = h[j][np.isfinite(h[j]).all(1)]; n = len(hj)
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    sp = np.linalg.norm(np.diff(hj, axis=0), axis=1).sum() / max(n - 1, 1)     # v24: keep h83's point spacing on longer guides
    n = int(min(h.shape[1], max(n, l[-1] / max(sp, 1e-6) + 1))); t = np.linspace(0, l[-1], n)
    G[i, :n] = np.stack([np.interp(t, l, P[:, c]) for c in range(3)], 1)
d['guides'] = G; np.savez_compressed(out, **d)
