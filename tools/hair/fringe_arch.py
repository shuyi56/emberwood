"""The inner hairs' bend along their length (roots within 15 mm of the part): the turn over each 10 mm of hair, in
degrees, by distance from the hairline crossing (negative: still on the scalp). A smooth arch turns evenly; a hinge
shows as one 10 mm stretch turning far more than its neighbours. Also the heading's change in the front view."""
import sys, numpy as np
sys.path.insert(0, '/home/user/emberwood/tools/hair')
import scalp_field as SF
MM = SF.MM; ST = np.arange(-40, 81, 10)
def run(P):
    rows = []
    for p in P:
        if abs(p[0, 0]) > 15 * MM: continue
        k = np.where(p[:, 2] < 0.83)[0]
        if not len(k): continue
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] / MM; a0 = a[k[0]]
        r = np.full(len(ST), np.nan)
        for i, m in enumerate(ST):
            s0, s1, s2 = a0 + m - 10, a0 + m, a0 + m + 10
            if s0 < 0 or s2 > a[-1]: continue
            q = np.array([[np.interp(s, a, p[:, c]) for c in range(3)] for s in (s0, s1, s2)])
            u, v = q[1] - q[0], q[2] - q[1]
            r[i] = np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
        rows.append(r)
    return np.array(rows)
if __name__ == '__main__':
    print('mm from the hairline   ', ' '.join('%4d' % m for m in ST))
    for n in sys.argv[1:]:
        P = [np.asarray(p, float) for p in np.load(n + '-raw.npy', allow_pickle=True)]
        r = run(P); md = np.nanmedian(r, 0)
        print('%-8s turn per 10 mm ' % n, ' '.join('%4.0f' % v for v in md), '  worst jump between neighbours %.0f' % np.nanmax(np.abs(np.diff(md))))
        print('%-8s p90            ' % n, ' '.join('%4.0f' % v for v in np.nanpercentile(r, 90, axis=0)))
