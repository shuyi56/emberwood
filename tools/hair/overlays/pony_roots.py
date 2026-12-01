"""The ponytail's ROOTS ONLY, before and after the root solve (root_solve.py): pony_roots.py HEAD ROOTS.pkl OUT.png [--mm 40]

ROOTS.pkl is bangs_creator_asset.py's --root-debug output. The first --mm of each line, nothing else, in four panels a
row (before on top, after below): a slice across the head through the top seen from the front, a slice along the head
beside the part seen from the side, the hairline from the front, and the roots from above. Skull grey; each root a line
from a dot, coloured by how steeply it leaves the skin (red 45 degrees or more, blue flat). Ported from the wavy
hair's overlays/roots_flow.py (PR #99)."""
import os
import pickle
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import scalp_field as SF  # noqa: E402

head, pk, out = sys.argv[1:4]
mm = float(sys.argv[sys.argv.index('--mm') + 1]) if '--mm' in sys.argv else 40.0
D = pickle.load(open(pk, 'rb'))
pts = SF.load_head(head)
MM = SF.MM
W, H = 760, 620


def roots(paths):
    R, A = [], []
    for p in paths:
        p = p[~np.isnan(p[:, 0])]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] / MM
        q = p[s <= mm]
        if len(q) < 3:
            R.append(None); A.append(0.0); continue
        n = q[0] - SF.CENTRE; n /= np.linalg.norm(n)
        j = int(np.searchsorted(s, 2.5))
        t = p[max(j, 1)] - p[0]; t /= max(np.linalg.norm(t), 1e-9)
        R.append(q); A.append(float(np.degrees(np.arcsin(np.clip(t @ n, -1, 1)))))
    return R, np.array(A)


col = lambda a: (int(40 + 200 * np.clip(a / 45, 0, 1)), 60, int(230 - 190 * np.clip(a / 45, 0, 1)))


def panel(R, A, title, ax, sel, skull, k, cx, cy, every=1):
    im = Image.new('RGB', (W, H), (250, 250, 248)); d = ImageDraw.Draw(im)
    P = lambda q: (W / 2 + (q[ax[0]] - cx) * k, H / 2 - (q[ax[1]] - cy) * abs(k))
    for q in skull[::2]:
        d.point(P(q), fill=(165, 165, 165))
    idx = [i for i in range(len(R)) if R[i] is not None and sel(R[i])][::every]
    for i in idx:
        d.line([P(q) for q in R[i]], fill=col(A[i]), width=2)
        x_, y_ = P(R[i][0]); d.ellipse((x_ - 2, y_ - 2, x_ + 2, y_ + 2), fill=(20, 20, 20))
    d.text((12, 8), title + '  (%d roots)' % len(idx), fill=(0, 0, 0))
    d.rectangle((0, 0, W - 1, H - 1), outline=(120, 120, 120))
    return im


rows = []
for lab in ('before', 'after'):
    R, A = roots(D[lab])
    y0, x0, sl = -0.02, 0.10, 3.0 * MM
    ims = [panel(R, A, '%s: ACROSS THE TOP, from the front, 6 mm slice' % lab.upper(), (0, 2), lambda q: abs(q[0, 1] - y0) < sl,
                 pts[np.abs(pts[:, 1] - y0) < sl], 1300, 0.0, 0.86),
           panel(R, A, '%s: ALONG THE HEAD 22 mm beside the part, face left' % lab.upper(), (1, 2), lambda q: abs(q[0, 0] - x0) < sl,
                 pts[np.abs(pts[:, 0] - x0) < sl], 950, 0.12, 0.78),
           panel(R, A, '%s: HAIRLINE from the front, every 3rd root in front of the ears' % lab.upper(), (0, 2),
                 lambda q: q[0, 1] < -0.15, pts[pts[:, 1] < -0.1][::4], 1100, 0.0, 0.82, 3),
           panel(R, A, '%s: FROM ABOVE, face down the page, every 10th root' % lab.upper(), (0, 1), lambda q: q[0, 2] > 0.6,
                 pts[pts[:, 2] > 0.6][::6], 950, 0.0, 0.1, 10)]
    rows.append(np.concatenate([np.asarray(i) for i in ims], 1))
img = Image.fromarray(np.concatenate(rows, 0))
d = ImageDraw.Draw(img)
for i, a_ in enumerate((0, 15, 30, 45)):
    d.rectangle((W - 150, H - 90 + 20 * i, W - 134, H - 76 + 20 * i), fill=col(a_)); d.text((W - 128, H - 90 + 20 * i), '%d deg off the skin' % a_, fill=(0, 0, 0))
img.save(out)
print(out)
