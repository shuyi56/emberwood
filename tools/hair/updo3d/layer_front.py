import sys, glob, numpy as np
from PIL import Image
C = dict(cap=(0.85, 0.10, 0.10), under=(0.10, 0.25, 0.90), free=(0.95, 0.80, 0.05), bun=(0.10, 0.65, 0.20))
def srgb(c): c = np.array(c); return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055) * 255
for v in ('sideL', 'back34L', 'back'):
    f = sorted(glob.glob(sys.argv[1] + '/cache/all-%s-layers-*.png' % v), key=lambda p: __import__('os').path.getmtime(p))[-1]
    I = np.asarray(Image.open(f).convert('RGB')).astype(float)
    sat = I.max(2) - I.min(2); hair = sat > 60
    # hue classes
    r, g, b = I[..., 0], I[..., 1], I[..., 2]
    cls = np.where((b > r) & (b > g), 1, np.where((g > r) & (g > b), 3, np.where((r > b) & (g > 0.72 * r), 2, 0)))
    n = hair.sum(); fr = [(hair & (cls == k)).sum() / n for k in range(4)]
    print('%-8s hair pixels %6d: outer (cap) in front %3.0f%%, inner (under) in front %3.0f%%, loose %3.0f%%, bun %3.0f%%;  inner/(inner+outer) = %2.0f%%' % (v, n, 100 * fr[0], 100 * fr[1], 100 * fr[2], 100 * fr[3], 100 * fr[1] / (fr[0] + fr[1])))
