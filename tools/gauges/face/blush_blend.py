# Blush blend gauge: the cheek colour's footprint against a plain face from the same camera (same page, same pose).
# D = CIE76 dE (L*a*b*) of SHOT against PLAIN, smoothed 1 px. From the footprint's peak, two rays: straight up (into the
# skin under the eye) and toward the nose. On each: the 90%-to-10% fall distance of D in px (wider is softer), the
# steepest fall as a share of the peak per px (lower is softer), and the shot's own L* along the ray: max |d2 L*| (the
# Mach-band risk) and the number of times its slope changes sign (0 or 1 is a clean ramp).
# usage: blend_gauge.py PLAIN.png SHOT.png [...] --box x0,y0,x1,y1 --nose left|right [--map OUT.png]
import sys, os, numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from blush_ramp import lab
a = sys.argv[1:]; box = list(map(int, a[a.index('--box') + 1].split(','))); mp = a[a.index('--map') + 1] if '--map' in a else None
nose = a[a.index('--nose') + 1] if '--nose' in a else 'right'
files = [f for f in a if f.endswith('.png') and f != mp]
P = lab(np.asarray(Image.open(files[0]).convert('RGB')).astype(float))
def ray(D, L, py, px, dy, dx, pk):
    d, l = [], []
    y, x = py, px
    while 0 <= y < D.shape[0] and 0 <= x < D.shape[1]:
        d.append(D[y, x]); l.append(L[y, x]); y += dy; x += dx
    d, l = np.array(d), np.array(l)
    i90 = np.argmax(d < 0.9 * pk); i10 = np.argmax(d < 0.1 * pk) if (d < 0.1 * pk).any() else len(d) - 1
    seg = l[:i10 + 1]; dl = np.diff(seg); sg = np.sign(dl[np.abs(dl) > 0.05])
    return i10 - i90, -np.diff(d[:i10 + 1]).min() / pk if i10 > 1 else 0, np.abs(np.diff(seg, 2)).max() if len(seg) > 3 else 0, int((np.diff(sg) != 0).sum()) if len(sg) > 1 else 0
maps, out = [], {}
for f in files[1:]:
    S = lab(np.asarray(Image.open(f).convert('RGB')).astype(float))
    D = gaussian_filter(np.sqrt(((S - P) ** 2).sum(-1)), 1.0)[box[1]:box[3], box[0]:box[2]]
    L = gaussian_filter(S[..., 0], 1.5)[box[1]:box[3], box[0]:box[2]]
    pk = D.max(); py, px = np.unravel_index(D.argmax(), D.shape)
    up = ray(D, L, py, px, -1, 0, pk); ns = ray(D, L, py, px, 0, 1 if nose == 'right' else -1, pk)
    print('%-22s peak dE %5.1f | up: fall %3d px, steepest %.3f/px, max|d2L*| %.2f, L* flips %d | to nose: fall %3d px, steepest %.3f/px, max|d2L*| %.2f, flips %d' % ((os.path.basename(f), pk) + up + ns))
    out[os.path.basename(f)] = dict(peak=float(pk), up=[float(v) for v in up], nose=[float(v) for v in ns])
    maps.append(D / max(pk, 1e-6))
if mp:
    Image.fromarray((np.concatenate(maps, 1) * 255).clip(0, 255).astype(np.uint8)).save(mp)
    import json; json.dump(out, open(os.path.splitext(mp)[0] + '.json', 'w'), indent=1)
