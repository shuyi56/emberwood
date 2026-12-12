"""Trace the reference photo's hair strands as lines (the flow the photo shows), for projecting on to the head.

    python3 blender/hair/curtain/trace_ref.py REF.jpg REF.measure.json OUT_DIR

John on g01: "trace the lines and then project", "it should have a bell shape on the forehead". The strands are
traced from the photo itself, not drawn by eye:

  1. Hair mask: the photo's hair is darker or more saturated than the grey ground and the pale mannequin.
  2. Orientation field: the structure tensor of the grey image (Gaussian sigma 2.5 px for the gradients, 6 px for the
     tensor), the strand running along the eigenvector of the smaller eigenvalue: the standard way to read hair flow
     from a photo (Paris, Briceno & Sillion 2004, "Capture of hair geometry from multiple images"; Chai et al. 2012,
     "Single-view hair modeling for portrait manipulation"). SOURCED.
  3. Streamlines: from seeds on the part and the bangs' top, stepped 2 px along the field (second-order Runge-Kutta,
     sign kept from the last step), stopping where the mask ends, the coherence drops below 0.15, or the line turns
     more than 35 degrees in one step.

Writes OUT/traces.json (polylines in photo px, each with its seed group) and OUT/traces.png (lines over the photo).
"""
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

SIG_G, SIG_T = 2.5, 6.0
STEP = 2.0
MIN_COH = 0.15
MAX_TURN = math.radians(35)


def field(img):
    g = np.asarray(img.convert('L'), float)
    gx = ndi.gaussian_filter(g, SIG_G, order=(0, 1)); gy = ndi.gaussian_filter(g, SIG_G, order=(1, 0))
    Jxx = ndi.gaussian_filter(gx * gx, SIG_T); Jyy = ndi.gaussian_filter(gy * gy, SIG_T); Jxy = ndi.gaussian_filter(gx * gy, SIG_T)
    # gradient direction angle; the strand runs at right angles to it
    th = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2
    tr = Jxx + Jyy; det = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2)
    coh = det / (tr + 1e-9)
    return th, coh


def hair_mask(img):
    a = np.asarray(img.convert('RGB'), float)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = a.max(-1) - a.min(-1)
    # hair is warmer than the mannequin: blue/red under 0.80 (sampled: hair 0.61 to 0.76, the mannequin's skin 0.84 to
    # 0.89 even in its shadows, the grey ground 1.0)
    m = (b / (r + 1e-6) < 0.80) & (lum < 228)
    m = ndi.binary_opening(m, iterations=1); m = ndi.binary_closing(m, iterations=2)
    return m


def sample(A, x, y):
    h, w = A.shape
    xi = int(round(min(max(x, 0), w - 1))); yi = int(round(min(max(y, 0), h - 1)))
    return A[yi, xi]


def trace(th, coh, inner, x, y, d0, occ, dtest, maxlen=1400):
    """One direction of a streamline. Stops at the hair's edge (inner: the mask eroded 3 px, so lines do not run along
    the face's outline), at low coherence, a sharp turn, or within dtest of a line already drawn (occ: distance to the
    nearest drawn point, Jobard & Lefer 1997, evenly spaced streamlines)."""
    pts = [(x, y)]
    d = np.array(d0, float); d /= np.linalg.norm(d)
    L = 0
    while L < maxlen:
        def dirat(px, py, dprev):
            t = sample(th, px, py)
            v = np.array([math.cos(t), math.sin(t)])
            return v if v @ dprev >= 0 else -v
        v1 = dirat(x, y, d)
        v2 = dirat(x + v1[0] * STEP / 2, y + v1[1] * STEP / 2, v1)
        if math.acos(np.clip(v2 @ d, -1, 1)) > MAX_TURN:
            break
        x, y = x + v2[0] * STEP, y + v2[1] * STEP
        if not sample(inner, x, y) or sample(coh, x, y) < MIN_COH or occ(x, y) < dtest:
            break
        pts.append((x, y)); d = v2; L += STEP
    return pts


def streamlines(th, coh, mask, box, dsep=11.0):
    """Evenly spaced streamlines over the box (x0, y0, x1, y1): seeds on a grid, each traced both ways, kept when
    longer than 40 px; a seed closer than dsep to a drawn line is skipped (Jobard & Lefer 1997)."""
    from scipy.spatial import cKDTree
    inner = ndi.binary_erosion(mask, iterations=3)
    drawn = []
    tree = [None]
    def occ(x, y):
        if tree[0] is None:
            return 1e9
        d, _ = tree[0].query((x, y)); return d
    lines = []
    x0, y0, x1, y1 = box
    for y in np.arange(y0, y1, dsep):
        for x in np.arange(x0, x1, dsep):
            if not sample(inner, x, y) or sample(coh, x, y) < MIN_COH or occ(x, y) < dsep:
                continue
            down = trace(th, coh, inner, x, y, (0, 1), occ, dsep * 0.5)
            up = trace(th, coh, inner, x, y, (0, -1), occ, dsep * 0.5)
            pts = up[::-1] + down[1:]
            if len(pts) * STEP < 40:
                continue
            lines.append(pts); drawn.extend(pts); tree[0] = cKDTree(np.array(drawn))
    return lines


def main():
    ref, sheetp, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    img = Image.open(ref); sheet = json.load(open(sheetp))
    th, coh = field(img); mask = hair_mask(img)
    Lm = sheet['landmarks']
    # the box: the hair from the crown to the shoulder flicks, the photo's whole width
    box = (20, Lm['hair_top'][1] + 6, img.width - 20, Lm['sflick_l'][1] + 40)
    lines = [dict(pts=[[round(a, 1), round(b, 1)] for a, b in p]) for p in streamlines(th, coh, mask, box)]
    json.dump(dict(image=os.path.basename(ref), lines=lines), open(os.path.join(out, 'traces.json'), 'w'))
    vis = img.convert('RGB').copy(); dr = ImageDraw.Draw(vis)
    for l in lines:
        c = (230, 30, 30)
        dr.line([tuple(p) for p in l['pts']], fill=c, width=2)
        dr.ellipse((l['pts'][0][0] - 3, l['pts'][0][1] - 3, l['pts'][0][0] + 3, l['pts'][0][1] + 3), fill=(0, 0, 0))
    vis.save(os.path.join(out, 'traces.png'))
    Image.fromarray((mask * 255).astype(np.uint8)).save(os.path.join(out, 'mask.png'))
    print(len(lines), 'lines')


if __name__ == '__main__':
    main()
