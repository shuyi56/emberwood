"""The bun's body, blocked out on the head before any hair (John, 2026-12-03, "Rethink foundations ...", then "Go").

Why: three drafts built the bun as free round ropes in open space and read as hollow rings and cords
(/mnt/project-files/hair-rebuild/messy-low-bun/research.md, section 6). A bun is one compressed mass held by pins, and
hair artists block the volume first and build inside out (80 Level, GS CurveTools bun: "block the volumes"; one dense
base layer, 2 to 3 flow pieces, about 4 silhouette pieces, flyaways). This file makes that mass. The next stages treat
it as a second scalp: flow lines traced from the photo's bands, hair laid over it as flat ribbons.

The body is a dome on the skin: over an ellipse (HALF_W x HALF_H, along her left and up the head, centred on the midline
at bun_gather.BUN_Z) its height off the skin is DEPTH x sqrt(1 - rho^2), rho the ellipse's own radius (0 at the centre,
1 at its edge). It follows the skull and the nape under it, so nothing gaps at its edge.

Its size is not free. MEASURED on reference-bun2 (refmeasure, reference-bun2.measure.json): 0.64 heads wide, 0.52 high,
about 65 mm deep. A dome of that outline holds 591 cm3. This scalp's hair past the ties is 68 cm3 (bun-build.json),
which at the photo's bun packing of 0.17 (research.md, section 0) fills 400 cm3: the photo's outline at 0.878 in every
direction. The body is cut to that, so the hair that exists fills it.

    python3 tools/hair/bun_block.py HEAD OUT --field-cache DIR --cache DIR [--photo reference-bun2.jpg]
      OUT/bun-block.png    the bare body on the head: the photo's angle (from behind her left shoulder), back, side
      OUT/bun-block.npz    the body: its frame, half axes, depth, and a grid of surface points with normals
      OUT/bun-block.json   its ratios against the photo's, each gap listed

Stages cached: the field and the body's distance field (bun_gather's). The dome's surface takes 2 s and is not cached.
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

MM = SF.MM
HH = 1.0 / MM
PHOTO = dict(width_hh=0.64, height_hh=0.52, depth_mm=65.0, packing=0.17, centre_above_earlobe_hh=0.14,
             bottom_below_earlobe_hh=0.15, centre_behind_earlobe_hh=0.43)
HAIR_CM3 = 68.0                 # MEASURED on the gather: the tied hair's volume past its ties (bun-build.json, hair 300 to 340 mm)
SCALE = (HAIR_CM3 / PHOTO['packing'] / (2 / 3 * np.pi * (PHOTO['width_hh'] * HH / 2) * (PHOTO['height_hh'] * HH / 2) * PHOTO['depth_mm'] / 1000)) ** (1 / 3)
HALF_W = PHOTO['width_hh'] * HH / 2 * SCALE        # mm
HALF_H = PHOTO['height_hh'] * HH / 2 * SCALE
DEPTH = PHOTO['depth_mm'] * SCALE
PHOTO_AZ = 265.0                # the photo's camera: at her left side, a little behind (her earlobe to the bun's centre is 0.43 heads
#                                 in the photo; from 225, behind her shoulder, it would be 0.09). view_basis: 270 her left side
COL = (0xe0, 0xa3, 0x2c)        # the body's design colour in the blockout


def frame(B, sdf, HR):
    """(O the body's centre on the skin, ex toward her left, up the head along the skin, n out of the skin)."""
    T, n = PL.tie_point(B)
    n = PF.unit(n)
    return T, np.array([1.0, 0.0, 0.0]), PF.unit(np.array([0, 0, 1.0]) - n[2] * n), n


def on_skin(O, ex, up, a, b, h, sdf, HR):
    """Points at (a, b) mm in the body's plane, h mm off the skin."""
    p = O[None] + (np.outer(a, ex) + np.outer(b, up)) * MM
    for _ in range(8):
        d, g = HR._sample(sdf, p)
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        p = p + g * (np.asarray(h) * MM - d)[:, None]
    return p


def dome(O, ex, up, sdf, HR, n=420):
    """The body's surface as a grid in (angle, rho): points [n, n, 3], normals, and its volume in cm3."""
    th = np.linspace(0, 2 * np.pi, n)
    rho = np.linspace(0, 1, n) ** 0.7                                   # (finer toward the edge, where the dome is steep)
    R, TH = np.meshgrid(rho, th, indexing='ij')
    a = HALF_W * R * np.cos(TH); b = HALF_H * R * np.sin(TH)
    h = DEPTH * np.sqrt(np.maximum(1 - R ** 2, 0))
    P = on_skin(O, ex, up, a.ravel(), b.ravel(), h.ravel(), sdf, HR).reshape(n, n, 3)
    from scipy.ndimage import gaussian_filter
    P = np.stack([gaussian_filter(P[..., c], 3.0, mode=('nearest', 'wrap')) for c in range(3)], -1)   # (the distance field's grain)
    du = np.gradient(P, axis=0); dv = np.gradient(P, axis=1)
    N = np.cross(dv, du); N = N / np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-12)
    c = P.mean((0, 1)); flip = ((P - c) * N).sum(2) < 0
    N[flip] *= -1
    vol = 2 / 3 * np.pi * HALF_W * HALF_H * DEPTH / 1000
    return P, N, vol


def draw(cv, RD, surf, body, P, N):
    """The head in clay with the body splatted over it, z-buffered."""
    col, zb = RD.clay_backdrop(cv, surf, body, 'clay')
    Q, Nq = P.reshape(-1, 3), N.reshape(-1, 3)
    i, j, z, ok = cv.project(Q)
    L = RD.unit(RD.LIGHT)
    sh = 0.25 + 0.75 * np.clip(Nq @ L, 0, 1)
    c = (np.array(COL) / 255.0) ** 2.2
    for di in (-1, 0, 1, 2):
        for dj in (-1, 0, 1, 2):
            ii, jj = np.clip(i + di, 0, cv.W - 1), np.clip(j + dj, 0, cv.H - 1)
            np.minimum.at(zb, (jj[ok], ii[ok]), z[ok])
    for di in (-1, 0, 1, 2):
        for dj in (-1, 0, 1, 2):
            ii, jj = np.clip(i + di, 0, cv.W - 1), np.clip(j + dj, 0, cv.H - 1)
            win = ok & (z <= zb[jj, ii] + 1e-9)
            col[jj[win], ii[win]] = c * sh[win, None]
    return (RD.to_srgb(col) * 255).astype(np.uint8)


def main():
    a = sys.argv[1:]
    head, out = a[0], a[1]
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
    FL.install(); PL.install(); PL.TIE_Z = BG.BUN_Z; PL.sections = BG.temple_sections
    B = PF.build(head)
    HR = RS.HR
    body = json.load(gzip.open(head))['bodies']['mannequin']
    sdf = LH.body_sdf(B['surf'], body, cache, SC.arr_key(B['surf'].u, B['surf'].r))
    O, ex, up, n = frame(B, sdf, HR)
    P, N, vol = dome(O, ex, up, sdf, HR)
    # ratios, as refmeasure takes them on the photo: from the photo's camera, unit head (crown to chin; the photo's unit
    # includes the hair over the crown, bun_gather.HAIR_OVER_CROWN), plumb through the earlobe
    RD.HEAD_CLOUD = SF.load_head(head); RD.SCALP_F = B['F']
    cvp = RD.Canvas(700, PHOTO_AZ, (-0.75, 0.75, -0.1, 1.15))
    unit = 1.0 + BG.HAIR_OVER_CROWN
    lobe = B['surf'].side_x(SF.EAR_BOTTOM)
    lobe3 = np.array([abs(lobe[0]), lobe[1], SF.EAR_BOTTOM])            # (her left ear: the one the photo shows)
    Q = P.reshape(-1, 3)
    u = Q @ cvp.right; v = Q @ cvp.up
    ul, vl = lobe3 @ cvp.right, lobe3 @ cvp.up
    got = dict(width_hh=(u.max() - u.min()) / unit, height_hh=(v.max() - v.min()) / unit, depth_mm=DEPTH,
               centre_above_earlobe_hh=(0.5 * (v.max() + v.min()) - vl) / unit, bottom_below_earlobe_hh=(vl - v.min()) / unit,
               centre_behind_earlobe_hh=abs(0.5 * (u.max() + u.min()) - ul) / unit, packing=HAIR_CM3 / vol)
    rep = dict(scale_of_photo_outline=round(float(SCALE), 3), half_w_mm=round(HALF_W, 1), half_h_mm=round(HALF_H, 1), depth_mm=round(DEPTH, 1),
               volume_cm3=round(float(vol)), hair_cm3=HAIR_CM3, centre_z=round(float(O[2]), 3),
               ratios={k: round(float(got[k]), 3) for k in got}, photo=PHOTO,
               gaps={k: round(float(got[k] - PHOTO[k]), 3) for k in PHOTO},
               note='width and height are in the photo-angle view; the body is the photo outline x scale, so about -0.08 and -0.06 are expected')
    json.dump(rep, open(os.path.join(out, 'bun-block.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(out, 'bun-block.npz'), P=P.astype(np.float32), N=N.astype(np.float32), O=O, ex=ex, up=up, n=n,
                        half_w_mm=HALF_W, half_h_mm=HALF_H, depth_mm=DEPTH)
    print(json.dumps(rep))
    tiles = []
    if '--photo' in a:
        ph = Image.open(a[a.index('--photo') + 1]).convert('RGB')
        ph = ph.resize((int(ph.width * 583 / ph.height), 583), Image.LANCZOS)
        tiles.append((np.asarray(ph), 'reference'))
    for az, name in ((PHOTO_AZ, "the photo's angle"), (180, 'back'), (270, 'her left side')):
        cv = RD.Canvas(700, az, (-0.75, 0.75, -0.1, 1.15))
        tiles.append((draw(cv, RD, B['surf'], body, P, N), name))
    hmax = max(t.shape[0] for t, _ in tiles)
    sheet = Image.new('RGB', (sum(t.shape[1] for t, _ in tiles), hmax + 24), 'white')
    x = 0; dr = ImageDraw.Draw(sheet)
    for t, name in tiles:
        sheet.paste(Image.fromarray(t), (x, 24)); dr.text((x + 8, 6), name, fill=0); x += t.shape[1]
    sheet.save(os.path.join(out, 'bun-block.png'))


if __name__ == '__main__':
    main()
