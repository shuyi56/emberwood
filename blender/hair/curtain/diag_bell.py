"""Diagnosis of the bangs' bell (John on g03, second raise: "this is wrong, no bell"): no edit, only measurement.

    python3 blender/hair/curtain/diag_bell.py GUIDES.npz BANG_SHAPE.json REF.jpg REF.measure.json FRONT_RENDER.png OUT_DIR

Measures, in the head's frame (HH; photo mapped by hairline-to-chin):
  - the opening's half-width by height, the photo's two sides against the build's inner guides, and the edge's angle
    from the vertical (a bell: steep shoulders at the top, near-vertical sides, a flared lip; a tent: one straight slope);
  - section cuts through the build: the sagittal cut (stand-off from the forehead by height, inner / middle / outer
    guide) and horizontal cuts at three heights.
Writes OUT/bell-diagnosis.png and OUT/bell-diagnosis.json.
"""
import json, sys, os, math
import numpy as np
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
HH = 0.219

def main():
    gp, sp, ref, shp, rend, out = sys.argv[1:7]
    os.makedirs(out, exist_ok=True)
    d = np.load(gp); sheet = json.load(open(shp)); S = json.load(open(sp))
    L = sheet['landmarks']; u = sheet['unit']; H = abs(L[u['b']][1] - L[u['a']][1])
    yap, ych, x0 = L['bang_apex'][1], L['chin'][1], L['chin'][0]
    hv = d['head_v'] / HH
    mid = hv[(np.abs(hv[:, 0]) < 0.006) & (hv[:, 1] < 0)]
    nas = 0.545; tr = nas + 66.93 / 219
    k = tr / ((ych - yap) / H)
    to_hh = lambda P: np.c_[(P[:, 0] - x0) / H * k, tr - (P[:, 1] - yap) / H * k]
    G = d['guides'] / HH; part = d['part']; side = d['side']
    zs = np.array([0.82, 0.74, 0.63, 0.53, 0.40, 0.30])
    names = ['under hairline', 'mid forehead', 'brow', 'eye', 'cheekbone', 'mouth']
    res = {'heights_z_HH': zs.tolist(), 'names': names}
    def at(P, z):          # |x| of a (x, z) polyline at height z
        o = np.argsort(P[:, 1]); return float(np.interp(z, P[o, 1], np.abs(P[o, 0]))) if P[:, 1].min() <= z <= P[:, 1].max() else None
    def ang(P, z, dz=0.04):
        a, b = at(P, z + dz), at(P, z - dz)
        return None if a is None or b is None else math.degrees(math.atan2(b - a, 2 * dz))
    photo = {}
    for sd in ('-1', '1'):
        I = to_hh(np.array(S[sd]['inner'])); photo[sd] = I
        res['photo_' + ('her_right' if sd == '-1' else 'her_left')] = dict(half_width=[at(I, z) for z in zs], angle_from_vertical=[ang(I, z) for z in zs])
    ours = {}
    for sd in (-1, 1):
        gi = np.where((part == 0) & (side == sd))[0]
        # inner guide: the one with the smallest |x| at the brow
        best = min(gi, key=lambda i: np.nanmin(np.abs(G[i][np.abs(G[i][:, 2] - 0.63) < 0.03, 0])) if (np.abs(G[i][:, 2] - 0.63) < 0.03).any() else 9)
        g = G[best][~np.isnan(G[best][:, 0])]; g = g[np.argmax(g[:, 2] < tr):]       # from the hairline down
        P = np.c_[g[:, 0], g[:, 2]]; ours[sd] = (best, gi)
        res['build_' + ('her_right' if sd == -1 else 'her_left')] = dict(half_width=[at(P, z) for z in zs], angle_from_vertical=[ang(P, z) for z in zs])
    # sagittal stand-off: distance of guide points from the skin (nearest head vertex), by height
    from scipy.spatial import cKDTree
    T = cKDTree(hv)
    stand = {}
    best, gi = ours[1]
    order = sorted(gi, key=lambda i: np.nanmean(np.abs(G[i][:, 0])))
    for nm, i in (('inner', order[0]), ('middle', order[len(order) // 2]), ('outer', order[-1])):
        g = G[i][~np.isnan(G[i][:, 0])]
        dist, _ = T.query(g)
        stand[nm] = dict(z=g[:, 2].round(3).tolist(), mm=(dist * 219).round(1).tolist(), max_mm=float((dist * 219).max()), z_at_max=float(g[np.argmax(dist), 2]))
    res['standoff_her_left'] = {k2: dict(max_mm=v['max_mm'], z_at_max=v['z_at_max'], at=[float(np.interp(z, v['z'][::-1], v['mm'][::-1])) for z in zs[:4]]) for k2, v in stand.items()}
    json.dump(res, open(os.path.join(out, 'bell-diagnosis.json'), 'w'), indent=1)
    # ---- sheet
    W = 2400; sh = Image.new('RGB', (W, 900), (255, 255, 255)); dr = ImageDraw.Draw(sh)
    # A: photo with its inner edges
    ph = Image.open(ref).convert('RGB'); da = ImageDraw.Draw(ph)
    for sd in ('-1', '1'):
        da.line([tuple(p) for p in S[sd]['inner']], fill=(0, 200, 255), width=3)
    y0 = 196 + (0.265 - 0.29) / 0.265 * 461; y1 = 196 + 461; hw = (0.29 / 2) / 0.265 * 461
    A = ph.crop((int(360 - hw), int(y0), int(360 + hw), int(y1))).resize((780, 780)); sh.paste(A, (10, 60))
    # B: build with the photo's edge mapped on to it
    r = Image.open(rend).convert('RGB').crop((0, 28, 800, 828)).resize((780, 780)); db = ImageDraw.Draw(r)
    px = lambda x, z: (390 + x * HH / 0.29 * 780, (0.29 - z * HH) / 0.29 * 780)
    for sd in ('-1', '1'):
        db.line([px(x, z) for x, z in photo[sd]], fill=(0, 200, 255), width=3)
    sh.paste(r, (800, 60))
    # C: sagittal cut, her left: skin profile at x = 0.10 and the three guides, y forward to the left
    ox, oy, sc = 1640, 60, 780 / 0.75
    sl = hv[(np.abs(hv[:, 0] - 0.10) < 0.01) & (hv[:, 1] < 0.05)]
    for p in sl:
        X, Y = ox + 700 + p[1] * sc, oy + (1.08 - p[2]) * sc
        if oy <= Y <= oy + 780: dr.point((X, Y), fill=(120, 110, 100))
    for nm, i, c in (('inner', order[0], (230, 40, 40)), ('middle', order[len(order) // 2], (240, 150, 20)), ('outer', order[-1], (40, 110, 230))):
        g = G[i][~np.isnan(G[i][:, 0])]
        dr.line([(ox + 700 + p[1] * sc, oy + (1.08 - p[2]) * sc) for p in g], fill=c, width=3)
    dr.text((10, 20), 'A  photo: the opening\'s edge (cyan), from the hair mask', fill=(0, 0, 0))
    dr.text((800, 20), 'B  build g03, same scale: photo\'s edge (cyan) over our guides (red)', fill=(0, 0, 0))
    dr.text((1640, 20), 'C  side cut, her left: skin (grey), inner / middle / outer guide (red / orange / blue). Face to the left', fill=(0, 0, 0))
    sh.save(os.path.join(out, 'bell-diagnosis.png'))
    print(json.dumps(res, indent=1))

main()
