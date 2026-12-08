"""The bang ends, piece by piece: how ragged the cut is (spread of the tips' height, mm), how wide the piece is 30 mm
before the ends and at the ends (mm across, front view), and how evenly the tips are spaced across (the largest gap
between neighbouring tips as a share of the width: high means the tips bunch into clumps with gaps between)."""
import sys, numpy as np
sys.path.insert(0, '/home/user/emberwood/tools/hair')
import scalp_field as SF
MM = SF.MM
for nm in sys.argv[1:]:
    P = [np.asarray(p, float) for p in np.load(nm + '-raw.npy', allow_pickle=True)]
    pid = np.load(nm + '-across.npy')[:, 0].astype(int)
    rows = []
    for q in sorted(np.unique(pid), key=lambda k: (abs(k), -k)):
        ii = np.where(pid == q)[0]
        if len(ii) < 10: continue
        T = np.array([P[i][-1] for i in ii]); B = []
        for i in ii:
            p = P[i]; a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            B.append([np.interp(a[-1] - 30 * MM, a, p[:, c]) for c in range(3)])
        B = np.array(B)
        zs = np.percentile(T[:, 2], 90) - np.percentile(T[:, 2], 10)
        w30 = np.ptp(B[:, 0]); we = np.ptp(T[:, 0])
        xs = np.sort(T[:, 0]); gap = np.diff(xs).max() / max(np.ptp(xs), 1e-9)
        # clumping: share of tips within 1 mm (3D) of 4 or more other tips
        d = np.linalg.norm(T[:, None] - T[None], axis=2); cl = ((d < 1.0 * MM).sum(1) > 4).mean()
        rows.append((q, zs / MM, w30 / MM, we / MM, gap, cl))
        print('%s piece %2d  tips %3d  cut spread %4.1f mm  width 30 mm up %4.1f  at ends %4.1f mm  biggest gap %.2f  tips clumped %.0f%%' % (nm, q, len(ii), zs / MM, w30 / MM, we / MM, gap, 100 * cl))
    r = np.array(rows); print('%s mean: cut spread %.1f mm, ends/30mm-up width %.2f, clumped %.0f%%' % (nm, r[:, 1].mean(), (r[:, 3] / r[:, 2]).mean(), 100 * r[:, 5].mean()))
