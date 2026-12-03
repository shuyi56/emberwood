"""The photo's bands carried onto the bun's body as flow lines, shown before any hair (ponytail-recipe.md: the flow
shown to John first; research.md section 6: the body as a second scalp, the photo's bands as its lines).

Each band's middle line (data/bun_bands_reference2.json, pixels on the photo) is taken into the model's frame the way
refmeasure reads the photo: in heads from the earlobe, from the photo's camera (bun_block.PHOTO_AZ). A point is then the
body's surface where that sight line first meets it. A point whose sight line misses the body is on the head (the rim
side, where the head's hair sweeps in) and is reported, not moved.

The photo shows one side. The body's back and far side get no line from it: reported as the share of the body's
surface within a band's width of a line.

    python3 tools/hair/bun_bands.py HEAD BLOCK/bun-block.npz OUT --field-cache DIR --cache DIR --photo reference-bun2.jpg
      OUT/bun-bands.png    the photo with the traced bands, and the body with the same bands from three views
      OUT/bun-bands.npz    each band's line on the body (3D), its width, its hits
      OUT/bun-bands.json   hits per band, the body's share with no band
"""
import gzip
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
import ponytail_flow as PF  # noqa: E402
import part_lift as PL  # noqa: E402
import bun_gather as BG  # noqa: E402
import bun_block as BK  # noqa: E402

MM = SF.MM
COLS = [(0xd8, 0x3a, 0x6a), (0x3b, 0x6f, 0xd1), (0x2c, 0xa0, 0x6e), (0x9b, 0x4f, 0xd0), (0x2f, 0xc4, 0xd6)]
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'bun_bands_reference2.json')


# The unseen side (John, 2026-12-03: "Continue the bands round"). Both photos show her right side, so each band is
# carried on over the body from where its trace ends, in the direction it is running there and with the turn it has
# there, the turn easing out over TURN_EASE_MM (a loop opens into a sweep), until it reaches the body's edge (it tucks
# under) or its length is a hair's length past the head. EXPERIMENTAL: these parts are Claude's, not measured; they are
# drawn pale and kept apart from the traced parts in the file.
STEP_MM = 2.0
TURN_EASE_MM = 60.0
BAND_MM = 43.0 * 10 - 85.0      # a hair's length past its way over the head (bun_block: 43 cm of hair, WAY_MM)
EDGE_RHO = 0.97


def carry(seg, Q, Nq, rho, kd, room_mm):
    """seg [m, 3] on the body, in order. Returns the points carried on from its last one."""
    from scipy.ndimage import gaussian_filter1d
    if len(seg) < 30:
        return np.zeros((0, 3))
    g = gaussian_filter1d(seg, 5.0, axis=0, mode='nearest')
    j = kd.query(g[-1])[1]; n = Nq[j]
    t1 = PF.unit(g[-20] - g[-40]) if len(g) > 45 else PF.unit(g[-1] - g[0]); t2 = PF.unit(g[-1] - g[-20])
    arc = np.linalg.norm(np.diff(g[-40:], axis=0), axis=1).sum() / 2 if len(g) > 45 else 1e9
    k0 = np.arctan2(np.cross(t1, t2) @ n, t1 @ t2) / max(arc, 1e-9)     # rad per head unit, about the body's normal
    k0 = float(np.clip(k0, -1 / (12 * MM), 1 / (12 * MM)))             # (no tighter than a 12 mm turn: half a band's width)
    p, t, out, s_ = g[-1].copy(), PF.unit(t2 - (t2 @ n) * n), [], 0.0
    while s_ < room_mm:
        ang = k0 * np.exp(-s_ / TURN_EASE_MM) * STEP_MM * MM
        t = t * np.cos(ang) + np.cross(n, t) * np.sin(ang)
        j = kd.query(p + t * STEP_MM * MM)[1]
        p = Q[j]; n = Nq[j]; t = PF.unit(t - (t @ n) * n)
        out.append(p.copy()); s_ += STEP_MM
        if rho[j] > EDGE_RHO:
            break
    return np.array(out).reshape(-1, 3)


def main():
    a = sys.argv[1:]
    head, block, out = a[0], a[1], a[2]
    os.makedirs(out, exist_ok=True)
    PF.HEAD = head
    PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'field')
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import front_locks as FL
    import loose_hang as LH
    import root_solve as RS
    import stage_cache as SC
    import render as RD
    from PIL import Image, ImageDraw
    from scipy.spatial import cKDTree
    FL.install(); PL.install(); PL.TIE_Z = BG.BUN_Z; PL.sections = BG.temple_sections
    B = PF.build(head)
    body = json.load(gzip.open(head))['bodies']['mannequin']
    LH.body_sdf(B['surf'], body, cache, SC.arr_key(B['surf'].u, B['surf'].r))
    RD.HEAD_CLOUD = SF.load_head(head); RD.SCALP_F = B['F']
    K = np.load(block)
    P, N = K['P'].astype(float), K['N'].astype(float)
    Q, Nq = P.reshape(-1, 3), N.reshape(-1, 3)
    T = json.load(open(DATA))
    unit = 1.0 + BG.HAIR_OVER_CROWN
    cv = RD.Canvas(800, BK.PHOTO_AZ, (-0.95, 0.95, -0.1, 1.15))
    lobe = B['surf'].side_x(SF.EAR_BOTTOM)
    lobe3 = np.array([-abs(lobe[0]), lobe[1], SF.EAR_BOTTOM])
    ul, vl = lobe3 @ cv.right, lobe3 @ cv.up
    seen = Nq @ cv.fwd < -0.05                                           # (the side of the body the camera sees)
    Qs = Q[seen]
    kd = cKDTree(np.c_[Qs @ cv.right, Qs @ cv.up])
    zs = Qs @ cv.fwd
    nn = P.shape[0]
    rho = np.repeat((np.linspace(0, 1, nn) ** 0.7)[:, None], nn, 1).ravel()      # (bun_block.dome's grid)
    kq = cKDTree(Q)
    bands, rep = [], {}
    for k, b in enumerate(T['bands']):
        L = np.array(b['line'], float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
        t = np.arange(0, s[-1], 1.0)
        px = np.c_[np.interp(t, s, L[:, 0]), np.interp(t, s, L[:, 1])]
        u = ul + (px[:, 0] - T['ear_bottom'][0]) / T['unit_px'] * unit
        v = vl - (px[:, 1] - T['ear_bottom'][1]) / T['unit_px'] * unit
        pts, hit = [], []
        for uu, vv in zip(u, v):
            j = kd.query_ball_point([uu, vv], 2.5 * MM)
            if j:
                j = np.array(j); pts.append(Qs[j[np.argmin(zs[j])]]); hit.append(True)
            else:
                pts.append([np.nan] * 3); hit.append(False)
        pts = np.array(pts); hit = np.array(hit)
        w = b['width_px'] / T['unit_px'] * unit / MM
        # the longest run on the body, carried on from its far end, and from its near end too when the trace starts on
        # the body (a band whose start misses the body comes in from the head there)
        idx = np.where(hit)[0]; more, before = np.zeros((0, 3)), np.zeros((0, 3))
        if len(idx):
            runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1); run = max(runs, key=len)
            seen_mm = len(run) / T['unit_px'] * unit / MM
            more = carry(pts[run], Q, Nq, rho, kq, BAND_MM - seen_mm)
            if hit[0] and run[0] == 0:
                before = carry(pts[run][::-1], Q, Nq, rho, kq, max(BAND_MM - seen_mm - len(more) * STEP_MM, 0))[::-1]
        bands.append(dict(name=b['name'], line=pts, hit=hit, width_mm=w, px=px, more=more, before=before))
        rep[b['name']] = dict(on_body=round(float(hit.mean()), 2), width_mm=round(float(w), 1),
                              length_on_body_mm=round(float(hit.sum() / T['unit_px'] * unit / MM), 0))
    allp = np.concatenate([b['line'][b['hit']] for b in bands])
    d = cKDTree(allp).query(Q)[0]
    wmax = max(b['width_mm'] for b in bands) * MM / 2
    rep['body_with_no_band_traced_only'] = round(float((d > wmax).mean()), 2)
    # with the carried parts: the cover, and where two bands lie on the same place (more than one band within its own
    # half width)
    cover = np.zeros(len(Q), int)
    for b in bands:
        full = np.r_[b['before'], b['line'][b['hit']], b['more']]
        b['full'] = full
        rep[b['name']].update(carried_mm=round(float((len(b['more']) + len(b['before'])) * STEP_MM)),
                              total_mm=round(float(rep[b['name']]['length_on_body_mm'] + (len(b['more']) + len(b['before'])) * STEP_MM)))
        if len(full):
            cover += cKDTree(full).query(Q)[0] < b['width_mm'] * MM / 2
    rep['body_with_no_band'] = round(float((cover == 0).mean()), 2)
    rep['body_under_two_or_more_bands'] = round(float((cover > 1).mean()), 2)
    rep['note'] = 'the photo shows her right side: the back and her left side of the body have no reference'
    json.dump(rep, open(os.path.join(out, 'bun-bands.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(out, 'bun-bands.npz'), names=np.array([b['name'] for b in bands]),
                        lines=np.array([b['line'] for b in bands], dtype=object), widths=np.array([b['width_mm'] for b in bands]),
                        carried=np.array([b['more'] for b in bands], dtype=object), carried_before=np.array([b['before'] for b in bands], dtype=object))
    print(json.dumps(rep))
    tiles = []
    ph = Image.open(a[a.index('--photo') + 1]).convert('RGB')
    S = 2; ph = ph.resize((ph.width * S, ph.height * S), Image.LANCZOS); dr = ImageDraw.Draw(ph)
    for k, b in enumerate(bands):
        dr.line([(x * S, y * S) for x, y in b['px']], fill=COLS[k], width=4)
        dr.text((b['px'][0][0] * S + 5, b['px'][0][1] * S - 12), b['name'], fill=COLS[k])
    tiles.append((np.asarray(ph.resize((int(ph.width * 526 / ph.height), 526), Image.LANCZOS)), 'reference, bands traced'))
    for az, name in ((BK.PHOTO_AZ, "the photo's angle (solid: traced; pale: carried on, draft)"), (180, 'back'), (90, 'her left side')):
        c2 = RD.Canvas(800, az, (-0.95, 0.95, -0.1, 1.15))
        img = BK.draw(c2, RD, B['surf'], body, P, N).copy()
        zb = np.full(img.shape[:2], np.inf)
        i, j, z, ok = c2.project(Q)
        np.minimum.at(zb, (j[ok], i[ok]), z[ok])
        for k, b in enumerate(bands):
            pale = tuple(int(0.45 * c + 0.55 * 255) for c in COLS[k])
            for X, col, r_ in ((np.r_[b['before'], b['more']], pale, 2), (b['line'][b['hit']], COLS[k], 2)):
                if not len(X):
                    continue
                if col is pale:                                          # (2 mm steps: filled in between)
                    X = np.concatenate([X[:-1] * (1 - f) + X[1:] * f for f in (0, 0.25, 0.5, 0.75)]) if len(X) > 1 else X
                i, j, z, ok = c2.project(X)
                for di in range(-r_, r_ + 1):
                    for dj in range(-r_, r_ + 1):
                        ii, jj = np.clip(i + di, 0, c2.W - 1), np.clip(j + dj, 0, c2.H - 1)
                        vis = ok & (z <= zb[jj, ii] + 1.5 * MM)
                        img[jj[vis], ii[vis]] = col
        tiles.append((img, name))
    hmax = max(t.shape[0] for t, _ in tiles)
    sheet = Image.new('RGB', (sum(t.shape[1] for t, _ in tiles), hmax + 24), 'white')
    x = 0; dr = ImageDraw.Draw(sheet)
    for t, name in tiles:
        sheet.paste(Image.fromarray(t), (x, 24)); dr.text((x + 8, 6), name, fill=0); x += t.shape[1]
    sheet.save(os.path.join(out, 'bun-bands.png'))


if __name__ == '__main__':
    main()
