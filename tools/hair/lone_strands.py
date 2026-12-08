"""Lone strands: at every 10 mm of height, each hair's distance to its 3rd nearest other hair (mm). A strand hanging
away from any lock has no close neighbours; a hair inside a lock has them within a few mm. A hair is a lone strand
where that distance passes LONE_MM over at least 30 mm of its length. By region round the head."""
import sys, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, '/home/user/emberwood/tools/hair')
import scalp_field as SF
MM = SF.MM; LONE_MM = 5.0
for nm in sys.argv[1:]:
    d = np.load(nm + '.npz', allow_pickle=True); L = [np.asarray(p, float) for p in d['lines']]; sec = d['sec']; hand = d['hand']
    zs = np.arange(0.4, -0.75, -10 * MM)
    P = np.full((len(L), len(zs), 3), np.nan)
    for i, p in enumerate(L):
        for j, z in enumerate(zs):
            k = np.where((p[:-1, 2] - z) * (p[1:, 2] - z) <= 0)[0]
            if len(k): k = k[-1]; t = (z - p[k, 2]) / (p[k + 1, 2] - p[k, 2] + 1e-12); P[i, j] = p[k] + t * (p[k + 1] - p[k])
    D = np.full((len(L), len(zs)), np.nan)
    for j in range(len(zs)):
        ok = ~np.isnan(P[:, j, 0])
        if ok.sum() < 5: continue
        dd, _ = cKDTree(P[ok, j]).query(P[ok, j], 4); D[ok, j] = dd[:, 3] / MM
    lone = (D > LONE_MM).sum(1) >= 3
    th = np.abs(SF.theta(np.array([p[0] for p in L])))
    reg = np.where(th < 0.6, 'front', np.where(th < 2.2, 'side', 'back'))
    for r in ('front', 'side', 'back'):
        m = reg == r
        print('%s %-5s hairs %4d  lone strands %4d (%2.0f%%)  3rd-neighbour mm p50/p90 %.1f/%.1f' % (nm, r, m.sum(), (lone & m).sum(), 100 * (lone & m).sum() / max(m.sum(), 1), np.nanmedian(D[m]), np.nanpercentile(D[m], 90)))
    m = reg == 'side'
    print('   side, share of hairs over %.0f mm from 3 neighbours by height:' % LONE_MM, ' '.join('%.2f:%.0f%%' % (z, 100 * v) for z, v in zip(zs[::5], np.nanmean(D[m] > LONE_MM, 0)[::5])))
    np.save(nm + '-lone.npy', lone)
