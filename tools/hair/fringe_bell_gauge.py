"""The forehead's opening between the two curtains, front view: the inner edge of the fringe on each side by height,
against the photo's (measured off reference-lift.jpg's skin: a rounded arch, pupil-wide at the brow)."""
import sys, numpy as np
sys.path.insert(0, '/home/user/emberwood/tools/hair')
import scalp_field as SF
ZT, ZB = 0.85, SF.PUPIL[1] + 0.06
H = np.array([0.06, 0.18, 0.30, 0.42, 0.54, 0.78, 1.0])
PHOTO = np.array([0.35, 0.65, 0.75, 0.85, 0.90, 1.0, 1.0]) * SF.PUPIL[0]
def edges(name):
    P = [np.asarray(p, float) for p in np.load(name + '-raw.npy', allow_pickle=True)]
    A = np.concatenate(P); A = A[A[:, 1] < -0.02]
    out = []
    for h in H:
        z = ZT - h * (ZT - ZB); m = np.abs(A[:, 2] - z) < 0.008
        row = []
        for s in (1, -1):
            x = A[m & (np.sign(A[:, 0]) == s), 0] * s
            row.append(np.percentile(x, 2) if len(x) > 20 else np.nan)
        out.append(row)
    return np.array(out)
if __name__ == '__main__':
    print('h (0 hairline, 1 brow):', H)
    print('photo half-width     :', np.round(PHOTO, 3))
    for n in sys.argv[1:]:
        e = edges(n); print('%-6s right/left     :' % n, np.round(e[:, 0], 3), np.round(e[:, 1], 3))
        print('       error mean mm %.1f' % (np.nanmean(np.abs(e - PHOTO[:, None])) / SF.MM))
        P = [np.asarray(p, float) for p in np.load(n + '-raw.npy', allow_pickle=True)]
        A = np.concatenate(P); A = A[A[:, 1] < -0.02]
        eye = (np.abs(np.abs(A[:, 0]) - SF.PUPIL[0]) < 0.035) & (np.abs(A[:, 2] - SF.PUPIL[1]) < 0.03)
        tz = np.array([p[-1][2] for p in P]); tx = np.abs(np.array([p[-1][0] for p in P]))
        inner = tx < SF.PUPIL[0] + 0.04
        print('       hair over the eyes: %d points; inner tips z p10/50 %.3f %.3f (brow %.3f)' % (eye.sum(), np.percentile(tz[inner], 10) if inner.any() else np.nan, np.median(tz[inner]) if inner.any() else np.nan, ZB))
