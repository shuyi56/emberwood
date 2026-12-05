#!/usr/bin/env python3
"""Chignon, stage 1 rebuilt: every section gathered as a wide band, nothing twisted or tied past the elastic.

    python3 tools/hair/band_gather.py HEAD GATHER.npz OUT [--cache DIR] [--field-cache DIR] [--quick] [--no-render]

Why (John, 2026-12-05: "Don't gather hair as locks that's wrong you gather as wide volumes"; rejection 413, the second
correction on gathering after 411): the old build pulled every section to one point and then drew it as a round rope,
19.4 x 19.4 mm, so a section became a lock a few centimetres from its parting. A section a stylist brushes back is a
sheet: it keeps the order its hairs had at the parting, narrows only as the hand closes on it, and is held flat across
the fingers. Hair modelling does the same with strips and volumes rather than cylinders (Koh and Huang 2001, "A simple
physics model to animate human hair modeled in 2D strips"; Yuksel, Schaefer and Keyser 2009, "Hair Meshes").

Sections (ghd "twisted low knot", steps 6 and 8): the head in thirds by hair count, partings running from the crown;
each side third split in two, the piece nearest the bun and the front piece.

How a side piece is gathered:
  - the hand: where the piece's own mean line comes within HAND_R of the tie, the bun's rim (DRAFT: the hand meets
    the bun's edge; the photo's bun is 101 mm wide, so 50 mm plus a finger's clearance).
  - the band in the hand: HAND_W wide at most, ANSUR II's median female hand breadth (78 mm), narrower if the piece
    is narrower there already; its thickness is the piece's hair at loose packing (LR.PHI_LOOSE: held gently, Cut Out
    + Keep "gently pull on the edges for a softer, fuller twist") spread over that width.
  - each hair keeps its place: across the band by where it crosses the hand's plane on the old brushed path, through
    the band by its height there (order kept, no hair crosses another), then it is carried from its root to that place
    gradually along its own length (a brush stroke moves the length, not the root).
  - past the hand: a stub held straight on along the band (the length still in the hand; it is twisted next).
The middle third: brushed to the elastic as before (ghd: "tie the middle section into a pony with a hair elastic"),
where it is round because an elastic is; its tail is a stub.

Stages, cached on disk (stage_cache): 'band-sections', 'band-gather'. The renders read them.
"""
import gzip
import inspect
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'solvers', 'hair')); sys.path.insert(0, os.path.join(HERE, '..', 'gauges', 'hair'))
import scalp_field as SF  # noqa: E402
import lock_rods as LR  # noqa: E402

MM = SF.MM
SIDE_SHARE = 2.0 / 3.0          # ghd step 6: three sections, a third of the hair each (the sides together two thirds)
HAND_W_MM = 78.0                # ANSUR II (2012), women: median hand breadth 78 mm (the fingers a section is held across)
HAND_R_MM = 65.0                # DRAFT: the hand meets the bun's rim, half the photo's 101 mm bun plus 15 mm
STUB_MM = 50.0                  # the length shown past the hand (held, not yet twisted)
HEAD_C = np.array([0.0, 0.05, 0.5])   # the head's centre for "outward" (bun_tie.side_twists uses the same)
FLAT_MM = 1.5                   # DRAFT: the height over the skin of hair brushed up flat (a few hairs' layers)
LIFT = 0.25                     # DRAFT: the share of its way over which a hair rises from the head into the hand's flat band
PIECES = ('side_l_rear', 'side_l_front', 'side_r_rear', 'side_r_front')


def sm(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def sections(hp, wh):
    """Each tied hair's section: thirds by hair count in root azimuth about the crown, the sides halved."""
    r = hp[:, 0]
    yc = float(np.average(r[:, 1], weights=wh))
    ang = np.degrees(np.arctan2(np.abs(r[:, 0]), -(r[:, 1] - yc)))                 # 0 at the front centre, 180 at the nape
    o = np.argsort(ang); cw = np.cumsum(wh[o]) / wh.sum()
    a_side = float(ang[o][np.searchsorted(cw, SIDE_SHARE)]); a_half = float(ang[o][np.searchsorted(cw, SIDE_SHARE / 2)])
    lr = np.where(r[:, 0] > 0, 'l', 'r')
    sec = np.where(ang >= a_side, 'middle', np.char.add(np.char.add('side_', lr), np.where(ang < a_half, '_front', '_rear')))
    share = {k: round(float(wh[sec == k].sum() / wh.sum()), 4) for k in ('middle',) + PIECES}
    return sec.astype('U12'), dict(partings_deg=[round(a_half, 1), round(a_side, 1)], share=share)


def arclen(p):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def gather_bands(hp, wh, sec, tie):
    """The side pieces as bands held at the bun's rim; the middle to the elastic. Returns paths, the band stations
    (for the cuts) and a report."""
    out = [None] * len(hp); stations = {}; rep = {}
    for k in PIECES:
        m = np.where(sec == k)[0]
        L = np.average(hp[m], axis=0, weights=wh[m])
        j = int(np.argmax(np.linalg.norm(L - tie, axis=1) < HAND_R_MM * MM)) or len(L) - 2
        S = L[j]; t = L[min(j + 2, len(L) - 1)] - L[max(j - 2, 0)]; t /= np.linalg.norm(t)
        n0 = S - HEAD_C; n0 -= t * (n0 @ t); n0 /= np.linalg.norm(n0)
        a = np.cross(n0, t); a /= np.linalg.norm(a)
        # where each hair crosses the hand's plane on its old brushed path
        X = np.zeros((len(m), 3)); K = np.zeros(len(m), int)
        for q, h in enumerate(m):
            d = (hp[h] - S) @ t
            i = int(np.argmax(d >= 0)) if (d >= 0).any() else len(d) - 1
            if i > 0 and d[i] > 0 and d[i - 1] < 0:
                f = -d[i - 1] / (d[i] - d[i - 1]); X[q] = hp[h, i - 1] * (1 - f) + hp[h, i] * f
            else:
                X[q] = hp[h, i]
            K[q] = max(i, 1)
        u = (X - S) @ a; v = (X - S) @ n0
        p5, p95 = np.percentile(u, [5, 95]); nat_w = (p95 - p5) / MM
        W = min(nat_w, HAND_W_MM)
        n_h = float(wh[m].sum()); T = n_h * LR.HAIR_AREA * 1e6 / (LR.PHI_LOOSE * W)      # mm
        # order kept: across by rank of u, through by rank of v, each spread evenly over the band
        ru = (np.argsort(np.argsort(u)) + 0.5) / len(m); rv = (np.argsort(np.argsort(v)) + 0.5) / len(m)
        U = (ru - 0.5) * W * MM
        V = float(np.percentile(v, 5)) + rv * T * MM
        tgt = S + U[:, None] * a + V[:, None] * n0
        for q, h in enumerate(m):
            p = np.vstack([hp[h, :K[q]], X[q]])
            sa = arclen(p); f = sa / max(sa[-1], 1e-9)
            # Carried along the head, not through the air: the hair moves across the flow (along a) by its share of the
            # band's narrowing, keeping its own height over the head; only over the last LIFT of its way does it rise from
            # that height into its place in the flat band (a hand holds the band flat across the fingers). Moving each point
            # straight toward its place in the band blended from the root lifted the sheet off the head and spread it into
            # 40 mm deep layers with air between (band 1, self).
            hgt = np.linalg.norm(p - HEAD_C, axis=1) - head_r(p)
            if len(hgt) > 7:
                hgt = np.convolve(np.pad(hgt, 3, mode='edge'), np.ones(7) / 7, mode='valid')
            hgt = flatten(hgt, p[0, 2] - S[2])
            g = p + (sm(0.0, 1.0, f) * (U[q] - u[q]))[:, None] * a[None]
            g = HEAD_C + (g - HEAD_C) / np.linalg.norm(g - HEAD_C, axis=1, keepdims=True) * (head_r(g) + hgt)[:, None]
            bl = sm(1.0 - LIFT, 1.0, f)[:, None]
            g = g * (1 - bl) + (g + (tgt[q] - g[-1])[None]) * bl
            st = tgt[q] + np.linspace(0, STUB_MM * MM, 11)[1:, None] * t[None]
            out[h] = np.vstack([g, st])
        stations[k] = dict(S=S, t=t, a=a, n=n0, j=j, L=L)
        rep[k] = dict(hairs=round(n_h), natural_width_at_hand_mm=round(nat_w, 1), band_w_mm=round(W, 1), band_t_mm=round(T, 2),
                      ratio=round(W / T, 1), hand_from_tie_mm=round(float(np.linalg.norm(S - tie) / MM), 1))
    m = np.where(sec == 'middle')[0]
    for h in m:
        p = hp[h].copy()
        k = flatten(np.ones(1), p[0, 2] - tie[2])[0]
        if k < 0.999:                                                             # brushed up to the elastic: flat on the skin until near it
            f = arclen(p); f /= max(f[-1], 1e-9)
            hgt = np.linalg.norm(p - HEAD_C, axis=1) - head_r(p)
            new = flatten(hgt, p[0, 2] - tie[2])
            bl = sm(0.8, 1.0, f)                                                  # the last fifth rises to the elastic as before
            hn = new * (1 - bl) + hgt * bl
            p = HEAD_C + (p - HEAD_C) / np.linalg.norm(p - HEAD_C, axis=1, keepdims=True) * (head_r(p) + hn)[:, None]
        tg = p[-1] - p[-2]; tg /= np.linalg.norm(tg)
        out[h] = np.vstack([p, p[-1] + np.linspace(0, STUB_MM * MM * 0.6, 7)[1:, None] * tg[None]])
    rep['middle'] = dict(hairs=round(float(wh[m].sum())), note='brushed to the elastic, round there as an elastic is')
    return out, stations, rep


_HR = {}


def head_r(P):
    """The head's radius from HEAD_C toward each point (inverse-distance mean of the 32 nearest head points by direction;
    the median of 8 jittered by a millimetre from point to point and streaked the sheet: band 2, self)."""
    from scipy.spatial import cKDTree
    if 'tree' not in _HR:
        Hh = SF.load_head(_HR['path']); d = Hh - HEAD_C; r = np.linalg.norm(d, axis=1)
        _HR['tree'] = cKDTree(d / r[:, None]); _HR['r'] = r
    d = np.atleast_2d(P) - HEAD_C; u = d / np.linalg.norm(d, axis=1, keepdims=True)
    dd, nb = _HR['tree'].query(u, k=32)
    w = 1.0 / (dd + 2e-3)
    return (w * _HR['r'][nb]).sum(1) / w.sum(1)


def flatten(hgt, dz):
    """A hair's height over the skin once brushed. Rooted above its hand it keeps the blow-dry's root lift (it falls to
    the hand); rooted below it, it is brushed up against its growth and pressed flat onto the head (the photo's nape and
    the hair behind her ears lie smooth to the head). Standing up at the lift and running up to the hand left the skin
    under it bare: 119 hairs per 3 mm spot behind the ear against 639 in the old gather (band 1, John: "What are the bald
    spots"). dz: root height minus the hand's, head units."""
    k = float(sm(-0.03, 0.03, dz))
    return np.asarray(hgt) * k + (1 - k) * FLAT_MM * MM


def SF_unit(m):
    import stage_cache as SC
    return SC.unit_hash(m)


def cut_sheet(paths_new, paths_old, sec_new, grp_old, stations, head, out, photo_w_mm=86.0):
    """Cuts across each side's flow: at the hand, and 40 and 80 mm before it along the side's mean line, new bands
    (top row) against the old build at the same planes (bottom row). Widths and thicknesses printed."""
    from PIL import Image, ImageDraw
    H = SF.load_head(head)
    COL = {'middle': (0xe0, 0xa3, 0x2c), 'side_r_rear': (0x2c, 0xa0, 0x6e), 'side_r_front': (0x8f, 0xd1, 0x3a),
           'side_l_rear': (0x9b, 0x4f, 0xd0), 'side_l_front': (0x2f, 0xc4, 0xd6), 'kept': (0xd8, 0x3a, 0x6a)}
    def dense(paths):
        return [np.concatenate([p[:-1] * (1 - f) + p[1:] * f for f in (0, 0.25, 0.5, 0.75)]) for p in paths]
    Dn = dense(paths_new); Do = dense(paths_old)
    P = 300; s = P / (160 * MM); rows = []; meas = {}
    for label, D, grp in (('rebuilt: bands', Dn, sec_new), ('before (grown 5): ropes', Do, grp_old)):
        tiles = []
        for side in ('l', 'r'):
            st = stations['side_%s_rear' % side]; L = st['L']; sL = arclen(L)
            for back_mm in (80, 40, 0):
                jj = int(np.searchsorted(sL, sL[st['j']] - back_mm * MM)); jj = min(max(jj, 1), len(L) - 2)
                S = L[jj]; t = L[jj + 1] - L[jj - 1]; t /= np.linalg.norm(t)
                n0 = S - HEAD_C; n0 -= t * (n0 @ t); n0 /= np.linalg.norm(n0); a = np.cross(n0, t)
                im = Image.new('RGB', (P, P), (245, 245, 245)); dr = ImageDraw.Draw(im)
                px = lambda Q: np.c_[P / 2 + ((Q - S) @ a) * s, P * 0.7 - ((Q - S) @ n0) * s]
                hh = H[np.abs((H - S) @ t) < 3.0 * MM]
                for x, y in px(hh): dr.point((x, y), fill=(150, 150, 150))
                for d, g in zip(D, grp):
                    if not g.startswith('side_%s' % side):
                        continue
                    q = d[np.abs((d - S) @ t) < 0.6 * MM]
                    for x, y in px(q): dr.rectangle([x, y, x + 1, y + 1], fill=COL[g])
                txt = []
                for g in ('side_%s_rear' % side, 'side_%s_front' % side):
                    q = np.concatenate([d[np.abs((d - S) @ t) < 0.6 * MM] for d, gg in zip(D, grp) if gg == g] or [np.zeros((0, 3))])
                    if len(q) > 30:
                        uu = (q - S) @ a; vv = (q - S) @ n0
                        w_ = (np.percentile(uu, 97) - np.percentile(uu, 3)) / MM; t_ = (np.percentile(vv, 97) - np.percentile(vv, 3)) / MM
                        txt.append('%s %.0f x %.0f mm' % (g.split('_', 2)[2], w_, t_)); meas['%s|%s|%d|%s' % (label, side, back_mm, g)] = [round(w_, 1), round(t_, 1)]
                dr.text((6, 4), 'her %s, %s mm before the hand' % ('left' if side == 'l' else 'right', back_mm) if back_mm else 'her %s, at the hand' % ('left' if side == 'l' else 'right'), fill=0)
                for i_, tx in enumerate(txt): dr.text((6, 18 + 13 * i_), tx, fill=0)
                dr.line([10, P - 14, 10 + 20 * MM * s, P - 14], fill=0, width=3); dr.text((12, P - 28), '20 mm', fill=0)
                tiles.append(im)
        rows.append((label, tiles))
    sheet = Image.new('RGB', (P * 6, (P + 20) * 2 + 40), 'white'); dr = ImageDraw.Draw(sheet)
    for r_, (label, tiles) in enumerate(rows):
        dr.text((8, r_ * (P + 20) + 4), label, fill=0)
        for i, im in enumerate(tiles): sheet.paste(im, (i * P, r_ * (P + 20) + 18))
    dr.text((8, (P + 20) * 2 + 8), 'Cuts across the side flow (perpendicular to each side\'s mean line), seen along the flow; grey: the head. '
            'Width x thickness per piece (3rd to 97th percentile). Photo: the side sheet is about %.0f mm from the part down to the twist.' % photo_w_mm, fill=0)
    lx = 8
    for g_ in PIECES:
        dr.rectangle([lx, (P + 20) * 2 + 24, lx + 12, (P + 20) * 2 + 36], fill=COL[g_]); dr.text((lx + 16, (P + 20) * 2 + 24), g_, fill=0); lx += 140
    sheet.save(os.path.join(out, 'band-cuts.png'))
    return meas


def main():
    a = sys.argv[1:]
    head, gather, out = a[0], a[1], a[2]
    os.makedirs(out, exist_ok=True)
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import stage_cache as SC
    t0 = time.time()
    G = np.load(gather, allow_pickle=True)
    hp = G['head_paths'].astype(float); wh = G['hairs'][G['tied']].astype(float); tie = G['tie_c'][0].astype(float)
    _HR['path'] = head
    hk = (SC.arr_key(hp[:, ::5], wh), os.path.basename(head))
    sec, srep = SC.cached(cache, 'band-sections', (hk, SIDE_SHARE, SC.src_key(inspect.getsource(sections))), lambda: sections(hp, wh), keep=2)
    print('sections', json.dumps(srep), file=sys.stderr)
    paths, stations, brep = SC.cached(cache, 'band-gather', (hk, SC.arr_key(tie), SC.arr_key(sec == 'middle', np.char.startswith(sec, 'side_l')),
                                                              HAND_W_MM, HAND_R_MM, STUB_MM, LIFT, FLAT_MM, SC.src_key(inspect.getsource(flatten)), LR.PHI_LOOSE, SC.src_key(inspect.getsource(head_r)), LR.HAIR_AREA,
                                                              SC.src_key(inspect.getsource(gather_bands))),
                                       lambda: gather_bands(hp, wh, sec, tie), keep=2)
    kept = np.where(G['groups'] == 'kept')[0]
    allp = [np.asarray(p, float) for p in paths] + [p.astype(float) for p in G['paths'][kept]]
    group = np.r_[sec, np.array(['kept'] * len(kept))]
    hairs = np.r_[wh, G['hairs'][kept]]
    rep = dict(sections=srep, bands=brep)
    np.savez_compressed(os.path.join(out, 'band-paths.npz'), paths=np.array(allp, dtype=object), group=group, hairs=hairs)
    old = a[a.index('--before') + 1] if '--before' in a else None
    if old:
        O = np.load(old, allow_pickle=True)
        rep['cuts'] = cut_sheet(paths, list(O['paths']), sec, O['group'], stations, head, out)
    tm = dict(gather_s=round(time.time() - t0, 1))
    if '--no-render' not in a:
        import bun_wind as BW
        import ponytail_flow as PF
        import part_lift as PL
        import bun_gather as BG
        import front_locks as FL
        PF.HEAD = head
        PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'field')
        FL.install(); PL.install(); PL.TIE_Z = BG.BUN_Z; PL.sections = BG.temple_sections
        t1 = time.time(); B = PF.build(head)
        BW.render(B, head, allp, group, hairs, out, 'band-coded', coded=True, quick=True)
        BW.render(B, head, allp, group, hairs, out, 'band-clay', coded=False, quick='--quick' in a)
        tm['render_s'] = round(time.time() - t1, 1)
    tm['stages'] = SC.report(); rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'band.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))


if __name__ == '__main__':
    main()
