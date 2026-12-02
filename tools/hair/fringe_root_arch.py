"""The bangs against the solved strand on the same root, every 5 mm from the root: the angle between their tangents and
the turn per 10 mm of each (inner hairs: roots within 15 mm of the part). Where the bangs leave the root's arch shows as
the tangent angle rising and the two turn rates parting."""
import sys, numpy as np
sys.path.insert(0, '/home/user/emberwood/tools/hair')
import scalp_field as SF
from scipy.spatial import cKDTree
MM = SF.MM; L = __import__('os').environ.get('FRINGE_SCRATCH', '/tmp/claude-0/-home-user/f494d1aa-4f09-545a-a714-77e6aafe2d25/scratchpad') + '/lift'
d = np.load(L + '/%s.npz' % sys.argv[1]); X, n, roots = d['X'], d['n'], d['roots']; kt = cKDTree(roots)
ST = np.arange(5, 121, 5)
def at(p, a, s): return np.array([np.interp(s, a, p[:, c]) for c in range(3)])
def prof(p):
    a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] / MM
    T = np.full((len(ST), 3), np.nan); K = np.full(len(ST), np.nan)
    for i, s in enumerate(ST):
        if s + 5 > a[-1]: break
        u, v = at(p, a, s) - at(p, a, s - 5), at(p, a, s + 5) - at(p, a, s)
        t = at(p, a, s + 5) - at(p, a, s - 5); T[i] = t / np.linalg.norm(t)
        K[i] = 2 * np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
    return T, K
print('mm from the root          ', ' '.join('%3d' % s for s in ST))
for nm in sys.argv[2:]:
    P = [np.asarray(p, float) for p in np.load(nm + '-raw.npy', allow_pickle=True)]
    A, KB, KF = [], [], []
    for p in P[::5]:
        if abs(p[0, 0]) > 15 * MM: continue
        q = X[kt.query(p[0])[1]]; q = q[:n[kt.query(p[0])[1]]]
        Tb, Kb = prof(q); Tf, Kf = prof(p)
        A.append(np.degrees(np.arccos(np.clip((Tb * Tf).sum(1), -1, 1)))); KB.append(Kb); KF.append(Kf)
    print('%-6s tangent apart deg   ' % nm, ' '.join('%3.0f' % v for v in np.nanmedian(A, 0)))
    print('%-6s solve turn per 10 mm' % nm, ' '.join('%3.0f' % v for v in np.nanmedian(KB, 0)))
    print('%-6s bangs turn per 10 mm' % nm, ' '.join('%3.0f' % v for v in np.nanmedian(KF, 0)), '  (%d hairs)' % len(A))
