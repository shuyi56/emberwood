"""The bun's hair: a dense base layer over the blocked-out body, and flat ribbons along the photo's bands on top of it
(research.md section 6, steps 4 and 5; John, 2026-12-03: "Keep going").

Inputs: the body (bun_block.py, bun-block.npz) and its band lines (bun_bands.py, bun-bands.npz: each band's traced run
and the parts carried on round the unseen side).

The layers, inside out, as hair artists build a bun (80 Level, GS CurveTools bun: one dense base layer that blocks the
view, then the flow pieces over it; knotted-bun-research.md: "few, broad ribbons ... 2 to 3 times wider than thick"):
  - the core: the body shrunk by the two layers' thickness, drawn as packed hair's dark mass (it is the middle
    section wound round its elastic, ghd's "wind the middle pony around into a loose bun"; not drawn strand by strand);
  - the base layer: BASE_SHARE of the bun's hair as short pieces lying on the core, each combed along the nearest band;
  - the ribbons: the rest, one ribbon per band on the body, each the band's width, its section a lens, its thickness
    from its hair at RIBBON_PACKING. Their top is the body's surface (the photo's outline). Where two bands cross, the
    later band lies on top and the earlier one is pushed under by the later one's thickness. A band's carried end that
    stops at the body's edge tucks: it dips under over TUCK_MM.
Where no ribbon lies, the base layer rises to the body's surface, so the outline is the body's everywhere.

The hair: this scalp's tied section, 291 mm2 (bun-build.json), at 43 cm (bun_block.py --fit, from the photo's profile).

    python3 tools/hair/bun_ribbons.py HEAD BLOCK/bun-block.npz BANDS/bun-bands.npz OUT --field-cache DIR --cache DIR [--quick]
      OUT/bun-ribbons-coded.png   design colours: the base layer, each ribbon, the core; four views and a close-up
      OUT/bun-ribbons-clay.png    clay (not with --quick)
      OUT/bun-ribbons-section.png section cuts: the midline from her right, level through the body's centre
      OUT/bun-ribbons.json        each ribbon's width, thickness, hairs; the base layer's thickness; the outline from the
                                  photo's camera against the body's
      OUT/bun-ribbons-paths.npz   every strand, its group, its hairs

Stages cached (stage_cache): the field and the distance field (bun_gather's), the strands ('bunstrands', keyed on the
body, the bands and this file's settings). The renders are not cached.
"""
import gzip
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
import ponytail_flow as PF  # noqa: E402
import part_lift as PL  # noqa: E402
import bun_gather as BG  # noqa: E402
import bun_block as BK  # noqa: E402

MM = SF.MM
SECTION_MM2 = 291.0             # the tied hair's section (bun-build.json: 75,700 hairs x 0.00385 mm2)
HAIR_AREA_MM2 = 0.00385         # one hair's section, 70 um (root_solve.HR.HAIR_AREA_MM2)
BASE_SHARE = 0.4                # hair_layers.INNER_SHARE: the inner tier, the share that never shows
WIDTH_OVER_THICK = 2.5         # a band 2 to 3 times wider than it is thick (knotted-bun-research.md, section 1, read off its
#                                 reference); the ribbon's packing follows from its hair and is gauged: it must lie between
#                                 the photo's whole-bun 0.17 (gaps and hollows included) and a tie's 0.5. (At packing 0.17
#                                 the ribbons came out 1.8 wide to thick, near round: rejected by self.)
BASE_PACKING = 0.3              # DRAFT: the dense layer packs tighter than the loose ribbons over it (a combed sheet)
BASE_PIECE_MM = 60.0            # a base strand's drawn length (DRAFT: the layer is many hairs' middles, not whole hairs)
TUCK_MM = 20.0
PINCH = dict(tuck=0.35, start=0.5)   # DRAFT: a band's width (and thickness) where it tucks under, and where it comes in from
#                                      the rim, over its full width (knotted-bun-research: "flat ribbons, pinched at the tie
#                                      and at tucks"); eased over TUCK_MM. (Unpinched, every band ended square: q2, rejected.)
CORE_SHARE = 0.5                # DRAFT: of the inner tier, the share wound into the core (ghd: the middle pony "wound into a
#                                 loose bun"); the rest is the combed base sheet over it. The core fills the body under the
#                                 layers, so no hollow is left (q2's midline cut: a shell, rejected)
CORE_STRANDS = 4000
CORE_PACKING = 0.3              # DRAFT: as the base sheet
STEP_MM = 2.0
STRANDS_PER_RIBBON = 900
BASE_STRANDS = 9000
COL = {'core': (0x8a, 0x6a, 0x4a), 'base': (0x3b, 0x6f, 0xd1), 'top sweep': (0xd8, 0x3a, 0x6a), 'centre loop': (0xe0, 0xa3, 0x2c),
       'rear lobe': (0x2c, 0xa0, 0x6e), 'bottom arc': (0x9b, 0x4f, 0xd0), 'rim band': (0x2f, 0xc4, 0xd6)}


def sm(a, b, x):
    return PF.sm(a, b, x)


def resample(p, step):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.arange(0, s[-1] + 1e-12, step)
    return np.c_[[np.interp(t, s, p[:, k]) for k in range(3)]].T


def band_lines(D):
    """Each band's whole line on the body (carried before, the longest traced run, carried after), resampled every
    STEP_MM and smoothed; and whether it ends at the body's edge (carried to the edge: it tucks there)."""
    from scipy.ndimage import gaussian_filter1d
    out = []
    for k, name in enumerate(D['names']):
        L = D['lines'][k]; hit = np.isfinite(L[:, 0])
        idx = np.where(hit)[0]
        if not len(idx):
            continue
        runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1); run = max(runs, key=len)
        full = np.r_[np.asarray(D['carried_before'][k]).reshape(-1, 3), L[run], np.asarray(D['carried'][k]).reshape(-1, 3)]
        full = resample(gaussian_filter1d(full, 2.0, axis=0, mode='nearest'), STEP_MM * MM)
        out.append(dict(name=str(name), x=full, w=float(D['widths'][k]), tuck_end=len(D['carried'][k]) > 0,
                        tuck_start=len(D['carried_before'][k]) > 0))
    return out


K_DEPTH = [75.0]                # the body's height off the skin at its top, mm (set from bun-block.npz in main)


def strands(P, N, bands, log):
    """(paths list of [m, 3], group per path, hairs per path, report)."""
    from scipy.spatial import cKDTree
    Q, Nq = P.reshape(-1, 3), N.reshape(-1, 3)
    kq = cKDTree(Q)
    nb = len(bands)
    rib_mm2 = SECTION_MM2 * (1 - BASE_SHARE)
    lens = np.array([len(b['x']) * STEP_MM for b in bands])
    rep = {}
    ws = np.array([c['w'] for c in bands])
    for k, b in enumerate(bands):                                        # each ribbon's hair by its section, w x t (not by its
        b['mm2'] = rib_mm2 * b['w'] ** 2 / (ws ** 2).sum()                 #  length: a hank's section is the same all along it)
        b['t'] = b['w'] / WIDTH_OVER_THICK
        b['packing'] = b['mm2'] / (b['w'] * b['t'] * np.pi / 4)         # (a lens: area w t pi / 4)
        x = b['x']
        b['n'] = Nq[kq.query(x)[1]]
        tt = np.gradient(x, axis=0); tt = tt - (tt * b['n']).sum(1)[:, None] * b['n']
        b['tan'] = tt / np.maximum(np.linalg.norm(tt, axis=1, keepdims=True), 1e-12)
        b['bin'] = np.cross(b['n'], b['tan'])
    # where a later band crosses, the earlier one goes under it by the later one's thickness
    from scipy.ndimage import gaussian_filter1d
    for k, b in enumerate(bands):
        push = np.zeros(len(b['x']))
        for j in range(k + 1, nb):
            c = bands[j]
            d = cKDTree(c['x']).query(b['x'])[0] / MM
            push = np.maximum(push, c['t'] * (1 - sm(0.5 * (c['w'] + b['w']) * 0.5, 0.5 * (c['w'] + b['w']), d)))
        b['push'] = gaussian_filter1d(push, 6.0, mode='nearest')
        s = np.arange(len(b['x'])) * STEP_MM
        tuck = np.zeros(len(s))
        if b['tuck_end']:
            tuck = np.maximum(tuck, sm(s[-1] - TUCK_MM, s[-1], s))
        if b['tuck_start']:
            tuck = np.maximum(tuck, 1 - sm(0, TUCK_MM, s))
        b['tuck'] = tuck * 2 * b['t']
        wf = np.ones(len(s))
        if b['tuck_end']:
            wf = np.minimum(wf, 1 - (1 - PINCH['tuck']) * sm(s[-1] - TUCK_MM, s[-1], s))
        else:
            wf = np.minimum(wf, 1 - (1 - PINCH['tuck']) * sm(s[-1] - TUCK_MM, s[-1], s))
        wf = np.minimum(wf, 1 - (1 - (PINCH['tuck'] if b['tuck_start'] else PINCH['start'])) * (1 - sm(0, TUCK_MM, s)))
        b['wf'] = wf
        rep[b['name']] = dict(width_mm=round(b['w'], 1), thickness_mm=round(b['t'], 1), width_over_thickness=round(b['w'] / b['t'], 2),
                              hairs=round(b['mm2'] / HAIR_AREA_MM2), packing=round(b['packing'], 3), length_mm=round(float(lens[k])), pushed_under_mm_max=round(float(push.max()), 1))
    paths, group, hairs = [], [], []
    rng = np.random.default_rng(3)
    for b in bands:
        u = rng.uniform(-0.5, 0.5, STRANDS_PER_RIBBON)
        v = rng.uniform(0, 1, STRANDS_PER_RIBBON) * np.sqrt(np.maximum(1 - (2 * u) ** 2, 0))
        cut = rng.uniform(0.85, 1.0, STRANDS_PER_RIBBON)
        for q in range(STRANDS_PER_RIBBON):
            p = b['x'] + b['bin'] * (u[q] * b['w'] * MM * b['wf'])[:, None]
            j = kq.query(p)[1]
            p = Q[j] - Nq[j] * ((v[q] * b['t'] * b['wf'] + b['push'] + b['tuck']) * MM)[:, None]
            m = max(int(len(p) * cut[q]), 4)
            paths.append(p[:m]); group.append(b['name']); hairs.append(b['mm2'] / HAIR_AREA_MM2 / STRANDS_PER_RIBBON)
    # the ribbons' cover of the body: 1 under a ribbon's middle, 0 off its edge; the base layer's depth follows it
    cover = np.zeros(len(Q)); depth_under = np.zeros(len(Q))
    for b in bands:
        d, j = cKDTree(b['x']).query(Q)
        c = 1 - sm(0.35 * b['w'], 0.55 * b['w'], d / MM)
        depth_under = np.maximum(depth_under, c * (b['t'] + b['push'][j]))
        cover = np.maximum(cover, c)
    # the base layer: short pieces combed along the nearest band, lying on the core
    base_mm2 = SECTION_MM2 * BASE_SHARE * (1 - CORE_SHARE)
    hair_len = 430.0 - BK.WAY_MM
    area = float(np.linalg.norm(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)), axis=2).sum()) / MM ** 2
    base_t = base_mm2 * hair_len / BASE_PACKING / area
    allx = np.concatenate([b['x'] for b in bands]); allt = np.concatenate([b['tan'] for b in bands])
    kb = cKDTree(allx)
    w_area = np.linalg.norm(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)), axis=2).ravel()
    seeds = rng.choice(len(Q), BASE_STRANDS, p=w_area / w_area.sum())
    per = base_mm2 / HAIR_AREA_MM2 * hair_len / BASE_PIECE_MM / BASE_STRANDS
    for q, j0 in enumerate(seeds):
        vv = rng.uniform(0, 1)
        p = Q[j0]; pts = []
        t = allt[kb.query(p)[1]]
        sgn = 1.0 if rng.uniform() < 0.5 else -1.0
        for _ in range(int(BASE_PIECE_MM / STEP_MM)):
            j = kq.query(p)[1]
            pts.append(Q[j] - Nq[j] * (depth_under[j] + vv * base_t) * MM)
            t2 = allt[kb.query(Q[j])[1]]
            t2 = t2 * np.sign((t2 * t).sum() + 1e-12)                     # (the field has no sign: keep going the same way)
            t2 = t2 - (t2 @ Nq[j]) * Nq[j]
            t = t2 / max(np.linalg.norm(t2), 1e-12)
            p = Q[j] + sgn * t * STEP_MM * MM
        paths.append(np.array(pts)); group.append('base'); hairs.append(per)
    # the core: the middle section wound round its elastic, rings in the body's plane under the layers, from the base
    # sheet down to the skin, each a little over half a turn (a wound coil, seen in a cut as a mass of crossings)
    n_r, n_t = P.shape[:2]
    rho_g = np.linspace(0, 1, n_r) ** 0.7
    core_mm2 = SECTION_MM2 * BASE_SHARE * CORE_SHARE
    top_in = (depth_under + base_t).reshape(n_r, n_t)
    hmax = float(K_DEPTH[0])
    vol_core = 0.0
    for q in range(CORE_STRANDS):
        ir = int(np.clip(rng.uniform(0.08, 0.92) ** 0.5 * (n_r - 1), 1, n_r - 2))
        h_here = hmax * np.sqrt(max(1 - rho_g[ir] ** 2, 0))              # (the body's height off the skin at this ring)
        t0 = rng.integers(n_t); span = int(n_t * rng.uniform(0.45, 0.75))
        cols = (t0 + np.arange(span) * (1 if q % 2 else -1)) % n_t       # (rings wound both ways: the knot's two ropes)
        f = rng.uniform(0.0, 1.0)
        d = top_in[ir, cols] + f * np.maximum(h_here - 2.0 - top_in[ir, cols], 0)
        pts = P[ir, cols] - N[ir, cols] * (d * MM)[:, None]
        paths.append(pts[::3]); group.append('core')
    hairs += [core_mm2 / HAIR_AREA_MM2 * hair_len / (0.6 * np.pi * 50.0) / CORE_STRANDS] * CORE_STRANDS
    rep['core'] = dict(hairs=round(core_mm2 / HAIR_AREA_MM2), strands=CORE_STRANDS)
    # (a strand snapped onto the same grid node twice has a zero-length step, and one that never moved has no length:
    #  its tangent is 0 / 0 and the NaN blackened every pixel it touched in the render. Dropped steps, dropped strands.)
    keep_p, keep_g, keep_h, dropped = [], [], [], 0
    # (and a step snapped across the body to a far node, 14 to 23 mm where the walk meets the body's edge, drew a straight
    #  spike out through the outline: q3's clay draft, 424 base strands. A strand is cut at any step over JUMP_MM.)
    JUMP_MM = 6.0
    split = 0
    for p_, g_, h_ in zip(paths, group, hairs):
        p_ = np.asarray(p_)
        if len(p_) > 1:
            p_ = p_[np.r_[True, np.linalg.norm(np.diff(p_, axis=0), axis=1) > 1e-4 * MM]]
        seg = np.linalg.norm(np.diff(p_, axis=0), axis=1) if len(p_) > 1 else np.zeros(0)
        cuts = np.where(seg > JUMP_MM * MM)[0]
        split += len(cuts)
        for piece in np.split(p_, cuts + 1):
            if len(piece) < 3 or np.linalg.norm(np.diff(piece, axis=0), axis=1).sum() < 10 * MM:
                dropped += 1; continue
            keep_p.append(piece); keep_g.append(g_); keep_h.append(h_)
    paths, group, hairs = keep_p, keep_g, keep_h
    rep['strands_dropped_too_short'] = dropped
    rep['strands_cut_at_jumps'] = split
    rep['base'] = dict(thickness_mm=round(base_t, 1), hairs=round(base_mm2 / HAIR_AREA_MM2), strands=BASE_STRANDS)
    rep['body_area_cm2'] = round(area / 100)
    rep['body_under_a_ribbon'] = round(float((cover > 0.5).mean()), 2)
    rep['core_inset_mm_max'] = round(float((depth_under + base_t).max()), 1)
    log('ribbons %s' % {k: v for k, v in rep.items() if k not in ('base',)})
    return paths, np.array(group), np.array(hairs), rep, depth_under + base_t


def render(B, head, P, N, core_in, paths, group, hairs, out, name, coded=True, size=640):
    """Four views and a close-up from the photo's camera. The core is the body inset by the layers, drawn dark."""
    import ponytail_render as PR
    import render as RD
    from PIL import Image, ImageDraw
    RD.HEAD_CLOUD = SF.load_head(head); RD.SCALP_F = B['F']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    Pd = np.array([PR.resample(p) for p in paths])
    orig = PL.with_depth(RD, B['surf'])
    base_shade = RD.shade
    lin = (np.array([COL[g] for g in group], float) / 255.0) ** 2.2
    if coded:
        def tinted(P_, T_, along, fwd, mode, sh, sky=None, child=None):
            c = base_shade(P_, T_, along, fwd, 'clay', sh, sky=sky, child=child)
            lum = c.mean(1, keepdims=True)
            return np.minimum(lum / max(float(np.percentile(lum, 95)), 1e-6), 1.1) * 0.9 * lin[child]
        RD.shade = tinted
    core = (P - N * (core_in.reshape(P.shape[:2]) * MM)[..., None])
    core_col = (np.array(COL['core']) / 255.0) ** 2.2 if coded else np.array([0.06, 0.035, 0.02])
    tiles = []
    views = [(BK.PHOTO_AZ, "the photo's angle", (-0.95, 0.95, -0.1, 1.15)), (180, 'back', (-0.95, 0.95, -0.1, 1.15)),
             (270, 'her right side', (-0.95, 0.95, -0.1, 1.15)), (90, 'her left side', (-0.95, 0.95, -0.1, 1.15)),
             (BK.PHOTO_AZ, "close-up, the photo's angle", (-0.55, 0.05, 0.15, 0.8))]
    for az, label, box in views:
        cv = RD.Canvas(size, az, box)
        PL.DEPTH['px'] = cv.px
        bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
        Qc, Nc = core.reshape(-1, 3), N.reshape(-1, 3)
        i, j, z, ok = cv.project(Qc)
        sh = 0.25 + 0.75 * np.clip(Nc @ RD.unit(RD.LIGHT), 0, 1)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ii, jj = np.clip(i + di, 0, cv.W - 1), np.clip(j + dj, 0, cv.H - 1)
                np.minimum.at(zb, (jj[ok], ii[ok]), z[ok])
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ii, jj = np.clip(i + di, 0, cv.W - 1), np.clip(j + dj, 0, cv.H - 1)
                win = ok & (z <= zb[jj, ii] + 1e-9)
                bg[jj[win], ii[win]] = core_col * sh[win, None]
        img = RD.render_hair(cv, Pd, 'clay', bg, zb, hairs)
        tiles.append(((RD.to_srgb(img) * 255).astype(np.uint8), label))
    RD.shade = orig
    hmax = max(t.shape[0] for t, _ in tiles)
    sheet = Image.new('RGB', (sum(t.shape[1] for t, _ in tiles), hmax + 24), 'white')
    x = 0; dr = ImageDraw.Draw(sheet)
    for t, label in tiles:
        sheet.paste(Image.fromarray(t), (x, 24)); dr.text((x + 8, 6), label, fill=0); x += t.shape[1]
    if coded:
        lx = 8
        for g_, c_ in COL.items():
            if g_ in set(group) or g_ == 'core':
                dr.rectangle([lx, hmax + 4, lx + 12, hmax + 16], fill=c_); dr.text((lx + 16, hmax + 4), g_, fill=0); lx += 110
    sheet.save(os.path.join(out, name + '.png'))


def section(head, P, N, core_in, paths, group, out):
    """Two cuts: the midline seen from her right, and level through the body's centre seen from above."""
    from PIL import Image, ImageDraw
    H = SF.load_head(head)
    Q = P.reshape(-1, 3); C = Q[np.argmax((P - P[0, 0]).reshape(-1, 3) @ np.zeros(3))] if False else P[0].mean(0)
    core = (P - N * (core_in.reshape(P.shape[:2]) * MM)[..., None]).reshape(-1, 3)
    W = 700; panels = []
    pts = {g: np.concatenate([np.concatenate([p[:-1] * (1 - f) + p[1:] * f for f in (0, 0.33, 0.66)]) for p, gg in zip(paths, group) if gg == g])
           for g in set(group)}
    for ax, at, (u, v), box, label in ((0, 0.0, (1, 2), (0.25, 0.85, 0.2, 0.8), 'midline cut, from her right (her back to the right)'),
                                       (2, float(C[2]), (0, 1), (-0.35, 0.35, 0.05, 0.75), 'level cut through the body, from above')):
        s = W / (box[1] - box[0]); hh = int((box[3] - box[2]) * s)
        im = Image.new('RGB', (W, hh), (245, 245, 245)); dr = ImageDraw.Draw(im)
        px = lambda a, b: ((a - box[0]) * s, (box[3] - b) * s)
        for arr, col, w_ in ((H, (150, 150, 150), 1.2), (core, COL['core'], 0.8), (Q, (200, 200, 200), 0.6)):
            for a, b in arr[np.abs(arr[:, ax] - at) < w_ * MM][:, [u, v]]:
                dr.point(px(a, b), fill=col)
        for g, q in pts.items():
            q = q[np.abs(q[:, ax] - at) < 0.8 * MM]
            for a, b in q[:, [u, v]]:
                x0, y0 = px(a, b); dr.rectangle([x0, y0, x0 + 1, y0 + 1], fill=COL[g])
        dr.line([20, hh - 20, 20 + 20 * MM * s, hh - 20], fill=0, width=3); dr.text((20, hh - 16), '20 mm', fill=0)
        dr.text((10, 8), label + '   light grey: the body (photo outline)   brown: core', fill=0)
        panels.append(im)
    sheet = Image.new('RGB', (W * 2, max(p.height for p in panels)), 'white')
    for i, p in enumerate(panels):
        sheet.paste(p, (W * i, 0))
    sheet.save(os.path.join(out, 'bun-ribbons-section.png'))


def outline(P, paths, group, B):
    """The hair's outline from the photo's camera against the body's, in heads from her right earlobe."""
    import render as RD
    cv = RD.Canvas(700, BK.PHOTO_AZ, (-0.95, 0.95, -0.1, 1.15))
    unit = 1.0 + BG.HAIR_OVER_CROWN
    lobe = B['surf'].side_x(SF.EAR_BOTTOM)
    lobe3 = np.array([-abs(lobe[0]), lobe[1], SF.EAR_BOTTOM])
    X = np.concatenate(paths)
    return dict(hair=BK.profile(X, cv, lobe3, unit), body=BK.profile(P, cv, lobe3, unit), photo=BK.PROFILE)


def main():
    a = sys.argv[1:]
    head, block, bands_f, out = a[0], a[1], a[2], a[3]
    os.makedirs(out, exist_ok=True)
    PF.HEAD = head
    PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'field')
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import front_locks as FL
    import loose_hang as LH
    import stage_cache as SC
    FL.install(); PL.install(); PL.TIE_Z = BG.BUN_Z; PL.sections = BG.temple_sections
    tm = {}; t0 = time.time()
    B = PF.build(head)
    body = json.load(gzip.open(head))['bodies']['mannequin']
    LH.body_sdf(B['surf'], body, cache, SC.arr_key(B['surf'].u, B['surf'].r))
    tm['field_s'] = round(time.time() - t0, 1)
    K = np.load(block); D = np.load(bands_f, allow_pickle=True)
    P, N = K['P'].astype(float), K['N'].astype(float)
    bands = band_lines(D)
    K_DEPTH[0] = float(K['depth_mm'])
    t1 = time.time()
    import inspect
    key = (SC.arr_key(P, N), SC.arr_key(*[b['x'] for b in bands]), [(b['name'], b['w'], b['tuck_end'], b['tuck_start']) for b in bands],
           SC.src_key(inspect.getsource(strands)), BASE_SHARE, WIDTH_OVER_THICK, BASE_PACKING, sorted(PINCH.items()), CORE_SHARE, CORE_STRANDS, K_DEPTH[0], BASE_PIECE_MM, TUCK_MM, STRANDS_PER_RIBBON, BASE_STRANDS)
    paths, group, hairs, rep, core_in = SC.cached(cache, 'bunstrands', key, lambda: strands(P, N, bands, lambda m: print(m, file=sys.stderr)), keep=2)
    tm['strands_s'] = round(time.time() - t1, 1)
    o = outline(P, paths, group, B)
    rep['outline_from_photo_camera'] = {k: {e: round(float(v), 3) for e, v in d.items()} for k, d in o.items()}
    rep['outline_gaps_hair_minus_photo'] = {e: round(float(o['hair'][e] - o['photo'][e]), 3) for e in ('rear', 'top', 'bottom')}
    # how deep the first hair lies under the body's surface (the photo's outline), over the body: a hollow or a hole
    # shows here
    from scipy.spatial import cKDTree
    allp = np.concatenate([np.concatenate([p[:-1] * (1 - f) + p[1:] * f for f in (0, 0.5)]) for p in paths])
    kd = cKDTree(allp)
    Qs, Ns = P[2:-8:4, ::4].reshape(-1, 3), N[2:-8:4, ::4].reshape(-1, 3)
    first = np.full(len(Qs), 99.0)
    for dmm in np.arange(0, 30.5, 1.0):
        dd = kd.query(Qs - Ns * dmm * MM, distance_upper_bound=1.5 * MM)[0]
        first = np.where((first == 99.0) & np.isfinite(dd), dmm, first)
    rep['first_hair_under_outline_mm_p50_p90_p99'] = [float(v) for v in np.percentile(first, [50, 90, 99])]
    rep['outline_points_with_no_hair_in_30mm'] = round(float((first == 99.0).mean()), 3)
    np.savez_compressed(os.path.join(out, 'bun-ribbons-paths.npz'), paths=np.array(paths, dtype=object), group=group, hairs=hairs)
    t2 = time.time()
    section(head, P, N, core_in, paths, group, out)
    render(B, head, P, N, core_in, paths, group, hairs, out, 'bun-ribbons-coded', coded=True)
    if '--quick' not in a:
        render(B, head, P, N, core_in, paths, group, hairs, out, 'bun-ribbons-clay', coded=False)
    tm['render_s'] = round(time.time() - t2, 1)
    rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'bun-ribbons.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))


if __name__ == '__main__':
    main()
