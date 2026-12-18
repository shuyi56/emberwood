#!/usr/bin/env python3
"""The eyeshadow gauge's second stage: placement, falloff and value of the painted eyeshadow against the researched
numbers (docs/faces/brow-study.md). Reads eyeshadow_dump.cjs's crop.

    python3 tools/gauges/face/eyeshadow_ramp.py DUMP_DIR OUT_PREFIX [variant ...]

Per variant, on the columns u = -0.6 (inner), 0 (centre), 0.5, 0.85 (outer), from the lash line up to the brow:
- the landmarks, in mm on the picture plane: lash line, crease (where the 1.5 mm normal swings down fastest climbing
  the lid: the fold), brow bone turn (the normal faces up again), brow's lower edge; TPS (lash line to crease), BFS (crease
  to brow), TPS:BFS (Evans et al. 2021, women 0.31);
- the shade's strength s = 1 - L*/L*_bare (the share of the skin's lightness it takes away), its peak, where it has
  fallen to 50 % and 10 % of the peak above the crease as a fraction of BFS (study: 0.5 and 0.75: the top quarter of the
  span, the brow bone, stays bare), and the 90-10 % feather width in mm (study: 3 to 6 mm, a blending brush's radius
  to its width);
- the lid's strength against the crease's (study: the crease the deepest, the lid lighter, < 1) and the outer column's
  against the inner (study: lighter inside, darker out, > 1);
- the hue: Delta a*, Delta b* at the crease peak, and the strength's spread on the skin's side (does the skin's hue show
  through: chroma ratio).
Writes OUT_PREFIX.json and OUT_PREFIX.png (profiles, a strength map with the landmarks).
"""
import json, sys, os
import numpy as np
from PIL import Image, ImageDraw

def lab(rgb):
    c = rgb.astype(np.float64) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)

d, outp = sys.argv[1], sys.argv[2]
meta = json.load(open(os.path.join(d, 'meta.json')))
W, H, mm = meta['W'], meta['H'], meta['mmPerPx']
names = sys.argv[3:] or [k for k in meta['variants'] if k != 'bare']
A = lambda k: np.array(meta[k], np.float32).reshape(H, W)
U, DZ, T, BR, NY = A('U'), A('DZ'), A('T'), A('BR'), A('NY')
def img(k): return np.frombuffer(open(os.path.join(d, k + '.bin'), 'rb').read(), np.uint8).reshape(H, W, 3)
bare = lab(img('bare'))
COLS = {'inner': -0.6, 'centre': 0.0, 'mid-outer': 0.5, 'outer': 0.85}
res = {'mm_per_px': mm, 'eye_width_mm': meta['eyeWidthU'] * meta['unitMM'], 'P': meta['P'], 'variants': {}}

def landmarks(x):
    t = T[:, x]; above = DZ[:, x] - t
    rows = np.arange(H)
    lash = int(np.argmin(np.abs(above)))      # (the lash line: dz on the lid's top curve)
    ny = NY[:, x]
    brow = int(np.argmin(np.abs(DZ[:, x] - BR[:, x])))
    # the crease: the lid's fold, where the surface bends concave fastest climbing from the lash line (the normal swings
    # downward fastest: the platform below it faces forward, the brow fat above it faces down), searched over the lower
    # 60 % of the lash-to-brow span. The brow-bone turn: where the normal faces up again (n_y crosses 0), above the crease.
    lo, hi = brow + int(0.4 * (lash - brow)), lash - int(round(1.5 / mm))      # (clear of the lid margin's own roll, 1.5 mm)
    rate = np.array([ny[r - 2] - ny[r + 2] for r in range(lo, hi)])
    crease = lo + int(np.argmin(rate)) if len(rate) else None
    turn = None
    if crease is not None:
        for r in range(crease, brow - 1, -1):
            if ny[r] > 0 >= ny[r + 1]: turn = r; break
    return lash, crease, turn, brow

for name in names:
    L = lab(img(name)); s = np.clip(1 - L[..., 0] / np.maximum(bare[..., 0], 1), -1, 1)
    out = {}
    for cn, u0 in COLS.items():
        x = int(np.argmin(np.abs(U[H // 2] - u0)))
        lash, crease, turn, brow = landmarks(x)
        col = s[:, x]
        o = {'x': x, 'lash': lash, 'crease': crease, 'turn': turn, 'brow': brow}
        if crease is not None:
            TPS, BFS = (lash - crease) * mm, (crease - brow) * mm
            o.update(TPS_mm=round(TPS, 2), BFS_mm=round(BFS, 2), TPS_BFS=round(TPS / max(BFS, 1e-3), 3))
            seg = col[brow:lash + 1]; pk = brow + int(np.argmax(seg)); P0 = float(col[pk])
            o.update(peak=round(P0, 3), peak_at=round((crease - pk) / max(crease - brow, 1), 3))      # (where the peak sits: 0 the crease, 1 the brow; < 0 on the lid)
            lidv = float(col[(lash + crease) // 2]); o['lid_over_crease'] = round(lidv / max(float(col[crease]), 1e-3), 3)
            def reach(f):
                for r in range(min(pk, crease), brow - 1, -1):
                    if col[r] < f * P0: return round((crease - r) / max(crease - brow, 1), 3), r
                return None, None
            (f50, r50), (f10, r10) = reach(0.5), reach(0.1)
            (f90, r90) = reach(0.9)
            o.update(reach50=f50, reach10=f10, feather_mm=round((r90 - r10) * mm, 2) if r90 is not None and r10 is not None else None)
            # the profile's roughness above the crease: the largest step between neighbouring rows, against the peak
            o['max_step'] = round(float(np.max(np.abs(np.diff(col[brow:crease + 1])))) / max(P0, 1e-3), 3)
            dl = L[pk, x] - bare[pk, x]; o.update(dL=round(float(dl[0]), 2), da=round(float(dl[1]), 2), db=round(float(dl[2]), 2))
            cb, cs = np.hypot(*bare[pk, x, 1:]), np.hypot(*L[pk, x, 1:]); o['chroma_bare'] = round(float(cb), 2); o['chroma_shaded'] = round(float(cs), 2)
            o['hue_bare'] = round(float(np.degrees(np.arctan2(bare[pk, x, 2], bare[pk, x, 1]))), 1); o['hue_shaded'] = round(float(np.degrees(np.arctan2(L[pk, x, 2], L[pk, x, 1]))), 1)
        o['profile'] = [round(float(v), 4) for v in col]
        out[cn] = o
    if out['inner'].get('peak') and out['outer'].get('peak'): out['outer_over_inner'] = round(out['outer']['peak'] / max(out['inner']['peak'], 1e-3), 3)
    # horizontal smoothness: across the crease line, the strength's largest column-to-column step (streaks)
    rows = [out[c]['crease'] for c in COLS if out[c].get('crease')]
    if rows:
        r0 = int(np.median(rows)); band = s[r0 - 6:r0 + 6].mean(0); xs = slice(int(np.argmin(np.abs(U[H // 2] + 0.8))), int(np.argmin(np.abs(U[H // 2] - 1.0))))
        bb = band[xs]; out['streak'] = round(float(np.std(np.diff(bb))) / max(float(bb.max()), 1e-3), 4)
    res['variants'][name] = out
    # the sheet: crop, strength map with landmarks, profiles
    im = Image.fromarray(img(name)).resize((W * 3, H * 3), Image.LANCZOS); sm_ = Image.fromarray((np.clip(s / max(s.max(), 1e-3), 0, 1) * 255).astype(np.uint8)).convert('RGB').resize((W * 3, H * 3))
    for I in (im, sm_):
        dr = ImageDraw.Draw(I)
        for cn, o in out.items():
            if not isinstance(o, dict): continue
            x = o['x'] * 3
            for key, c in (('lash', (40, 200, 40)), ('crease', (230, 40, 40)), ('turn', (40, 120, 240)), ('brow', (240, 200, 0))):
                if o.get(key) is not None: dr.line([(x - 8, o[key] * 3), (x + 8, o[key] * 3)], fill=c, width=3)
            dr.line([(x, 0), (x, H * 3)], fill=(255, 255, 255), width=1)
    PH = 300; pr = Image.new('RGB', (W * 3, PH), (255, 255, 255)); dr = ImageDraw.Draw(pr)
    cols = [(200, 60, 60), (60, 60, 200), (60, 160, 60), (160, 60, 160)]
    sm_max = max(max(o['profile']) for o in out.values() if isinstance(o, dict)) or 1
    for (cn, o), c in zip([(k, v) for k, v in out.items() if isinstance(v, dict)], cols):
        if o.get('crease') is None: continue
        # x axis: height above the crease in BFS units (-1 the lash side, 0 the crease, 1 the brow)
        pts = []
        for r in range(o['brow'] - 5, o['lash'] + 1):
            f = (o['crease'] - r) / max(o['crease'] - o['brow'], 1); X = 60 + (f + 0.6) / 1.8 * (W * 3 - 100); Y = PH - 30 - o['profile'][r] / sm_max * (PH - 60)
            pts.append((X, Y))
        dr.line(pts, fill=c, width=2); dr.text((W * 3 - 150, 20 + 14 * cols.index(c)), cn, fill=c)
    for f, lbl in ((0, 'crease'), (1, 'brow'), (-0.31, 'lash (0.31)'), (0.5, '50%'), (0.75, '10%')):
        X = 60 + (f + 0.6) / 1.8 * (W * 3 - 100); dr.line([(X, 20), (X, PH - 30)], fill=(180, 180, 180)); dr.text((X + 2, PH - 26), lbl, fill=(0, 0, 0))
    sheet = Image.new('RGB', (W * 3 * 2, H * 3 + PH), (255, 255, 255)); sheet.paste(im, (0, 0)); sheet.paste(sm_, (W * 3, 0)); sheet.paste(pr, (0, H * 3))
    ImageDraw.Draw(sheet).text((W * 3 + 10, H * 3 + 10), name + ': strength 1-L*/L*bare; green lash, red crease, blue brow-bone turn, yellow brow edge', fill=(0, 0, 0))
    sheet.save(outp + '-' + name + '.png')
for n, o in res['variants'].items():
    for c in o.values():
        if isinstance(c, dict): c.pop('profile', None)
json.dump(res, open(outp + '.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
