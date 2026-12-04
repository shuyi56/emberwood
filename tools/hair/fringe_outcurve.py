"""Which way the bangs curve in the front view: each piece's heading off straight down (degrees, + toward its own
temple) every 10 mm past the hairline. Rising numbers: the piece curves out. Falling: it curves in."""
import sys, numpy as np
sys.path.insert(0, '/home/user/emberwood/tools/hair')
import scalp_field as SF
MM = SF.MM; ST = np.arange(0, 91, 10)
for nm in sys.argv[1:]:
    P = [np.asarray(p, float) for p in np.load(nm + '-raw.npy', allow_pickle=True)]
    pid = np.load(nm + '-across.npy')[:, 0].astype(int)
    print(nm, 'mm past the hairline', ' '.join('%4d' % s for s in ST))
    for q in sorted(np.unique(pid), key=lambda k: (abs(k), -k)):
        if abs(q) > 3: continue
        rows = []
        for i in np.where(pid == q)[0]:
            p = P[i]; k = np.where(p[:, 2] < 0.83)[0]
            if not len(k): continue
            a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] / MM; a0 = a[k[0]]; r = np.full(len(ST), np.nan)
            for j, s in enumerate(ST):
                if a0 + s + 5 > a[-1]: break
                u = np.array([np.interp(a0 + s + 5, a, p[:, c]) - np.interp(a0 + s - 5, a, p[:, c]) for c in (0, 2)])
                r[j] = np.degrees(np.arctan2(u[0] * np.sign(q), -u[1]))
            rows.append(r)
        print('  piece %2d            ' % q, ' '.join('%4.0f' % v for v in np.nanmedian(rows, 0)))
