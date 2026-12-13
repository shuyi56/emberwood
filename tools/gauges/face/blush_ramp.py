# Value and colour ramp along a line on a shot: CIE L*, a*, b* (D65, sRGB) every pixel, averaged over a 5 px wide strip.
# usage: ramp.py IMG x0,y0 x1,y1 [IMG2 ...] -> prints samples and the worst step per pixel in L* and a*
import sys, numpy as np
from PIL import Image
def lab(rgb):
    c = rgb / 255.0; c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    X = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(X > 216 / 24389, np.cbrt(X), (24389 / 27 * X + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
def profile(path, p0, p1, half=2):
    im = np.asarray(Image.open(path).convert('RGB')).astype(float); L = lab(im)
    p0, p1 = np.array(p0, float), np.array(p1, float); n = int(np.hypot(*(p1 - p0)))
    d = (p1 - p0) / n; nrm = np.array([-d[1], d[0]])
    out = []
    for i in range(n + 1):
        q = p0 + d * i; acc = [L[int(round((q + nrm * k)[1])), int(round((q + nrm * k)[0]))] for k in range(-half, half + 1)]
        out.append(np.mean(acc, 0))
    return np.array(out)
if __name__ == '__main__':
    a = sys.argv[1:]; p0 = tuple(map(float, a[1].split(','))); p1 = tuple(map(float, a[2].split(',')))
    for path in [a[0]] + a[3:]:
        P = profile(path, p0, p1); dL = np.abs(np.diff(P[:, 0])); da = np.abs(np.diff(P[:, 1]))
        g2 = np.abs(np.diff(P[:, 0], 2))
        print(path, 'max|dL*/px| %.2f at %d   max|da*/px| %.2f at %d   max|d2L*| %.2f   L* %.1f..%.1f  a* %.1f..%.1f' % (dL.max(), dL.argmax(), da.max(), da.argmax(), g2.max(), P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()))
        print('   L*', ' '.join('%.0f' % v for v in P[::6, 0])); print('   a*', ' '.join('%.0f' % v for v in P[::6, 1]))
