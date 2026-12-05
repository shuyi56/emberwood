#!/usr/bin/env python3
"""The chignon built volumes first (John, 2026-12-05: "follow the best practices and redo", after
docs: "How buns are modelled"). As in Hair Meshes (Yuksel, Schaefer and Keyser 2009) and the production groom tools
(MetaHuman Guide To Tube / Tube Fill): the volumes are modelled from the photo's measurements, then every hair is traced
through them from its root. No strand solve shapes anything here.

    python3 tools/hair/chignon_volumes.py HEAD GATHER.npz BAND_DIR OUT [--cache DIR] [--field-cache DIR] [--quick] [--no-render]

Volumes (reference-chignon5, measured with refmeasure; unit head top to ear lobe = 156 mm):
  - the scalp sheet: band_gather.py's output (BAND_DIR), every section brushed back as a sheet, brushed-up hair flat.
  - the bun (the foundation, Red Seal: "gather hair at the nape, twist or wrap it into a coil at the base and pin it flat
    against the head"): the middle third's tail as a band wound in a flat coil round the elastic, its back on the head
    hair. Outline MEASURED 101 x 103 mm. The coil's pitch is solved so the outline holds the hair's own length (John's
    47.5 cm cut); the band's depth at each place is the hair still in it at PHI_BUN, over the pitch. Each turn's top is
    rounded (a superellipse across the band), so the turns read as loops with a crease between.
  - the twists: band_twist.twist_piece's line (the sheet's lower edge, 132 mm MEASURED) and joins; past the hand each
    runs on the bun's own surface (over) or round its rim on the head hair (under) to the far side and tucks under.
Each hair: its sheet path, then the elastic and its lane in the coil (its place round the elastic kept as its place
across and through the band), or its twist, to the end of its length.

Stages, cached (stage_cache): 'cv-bun' (coil and middle hairs), 'cv-twists' (side hairs).
"""
import inspect
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'solvers', 'hair'))
import band_gather as BGa  # noqa: E402
import band_twist as BT  # noqa: E402
import lock_rods as LR  # noqa: E402

MM = BGa.MM
BUN_W_MM, BUN_H_MM = 101.0, 103.0   # MEASURED on reference-chignon5 (0.648 x 0.658 units)
PHI_BUN = 0.25                      # the coil's packing: the solved spiral lay measured 0.229 (bun_tie lay 10/11), 0.25 here
PHI_TIE = 0.5                       # pull_solve.TIE_PACKING: the elastic
HEAD_HAIR_MM = 4.0                  # the scalp sheet's height under the bun and twists (band gather: 1.5 to 15 mm, 4 mm there)
SPIN = 1.0                          # counter-clockwise seen from behind (bun_wind.SPIN; the photo's coil runs that way from her left)
CROWN_SE = 6.0                      # DRAFT (4 narrowed each turn's top to a ridge with air between: cv 2): superellipse power of a turn's top across the band (2 = round; 4 = flat-topped, soft edges)
STEP_MM = 2.0
TUCK_MM = 15.0                      # each hair's last 15 mm goes under (Red Seal: ends tucked and pinned)
TWIST_GAP_MM = 1.0                  # a twist lies this far over the bun's surface (touching, not inside)


def sm(a, b, x):
    return BGa.sm(a, b, x)


def on_head(P, h_mm):
    """Points carried radially to h_mm over the skin (the head's radius from HEAD_C), with the outward normal."""
    d = P - BGa.HEAD_C; u = d / np.linalg.norm(d, axis=-1, keepdims=True)
    R = BGa.head_r(BGa.HEAD_C + u.reshape(-1, 3) * 0.5).reshape(u.shape[:-1])
    return BGa.HEAD_C + u * (R + np.asarray(h_mm) * MM)[..., None], u


def bun_frame(G, tie):
    nrm = G['normal'].astype(float); nrm /= np.linalg.norm(nrm)
    up = np.array([0, 0, 1.0]); up = up - nrm * (up @ nrm); up /= np.linalg.norm(up); ac = np.cross(up, nrm)
    # the coil's centre: the elastic (the tail coils round it); the outline's centre sits BUN_H/6 below it, the tie under
    # the bun's upper third (bun_tie LAY centre_y), so the coil's centre drifts down as it grows (the tail falls before it winds)
    cen = tie - up * (BUN_H_MM / 6.0) * MM
    return dict(n=nrm, up=up, ac=ac, tie=tie, cen=cen)


def coil(rem_mm, n_tie, Fr):
    """The coil's centre line: r(phi) = r0 + P phi / 2 pi, its centre drifting from the elastic to the outline's centre.
    P solved so the outer turn's outer edge meets the outline (101 x 103 mm) where the longest 5% of the hair runs out."""
    r_el = np.sqrt(n_tie * LR.HAIR_AREA * 1e6 / (np.pi * PHI_TIE))               # mm
    L_need = float(np.percentile(rem_mm, 95))
    Rout = 0.25 * (BUN_W_MM + BUN_H_MM)
    def length_for(P):
        r0 = P / 2 + 2.0; n = max((Rout - P / 2 - r0) / P, 0.05)                  # the first turn closes over the elastic
        # (r0 = elastic + P / 2 left a hole showing the elastic and the pony's stub: cv 1, self)
        return 2 * np.pi * n * (r0 + P * n / 2), n, r0
    lo, hi = 4.0, 60.0
    for _ in range(60):
        P = 0.5 * (lo + hi); L, n, r0 = length_for(P)
        lo, hi = (lo, P) if L < L_need else (P, hi)
    L, n, r0 = length_for(P)
    phi = np.linspace(0, 2 * np.pi * n, int(L / 1.0) + 2)
    r = r0 + P * phi / (2 * np.pi)
    s = np.r_[0, np.cumsum(np.sqrt(np.diff(phi) ** 2 * r[1:] ** 2 + np.diff(r) ** 2))]
    return dict(P=P, turns=n, r0=r0, r_el=r_el, phi=phi, r=r, s=s, L=float(s[-1]), Rout=Rout)


def bun_hairs(paths, w, rem_mm, Fr, C, log):
    """Middle hairs through the coil. Lane: the hair's place round the elastic -> (u across the band, v through it)."""
    tie = Fr['tie']; ac, up, nrm = Fr['ac'], Fr['up'], Fr['n']
    ring = np.array([p[-1] for p in paths])
    q = ring - tie
    # by rank, so the lanes fill the band's section evenly and neighbours at the elastic stay neighbours (the place round
    # the elastic taken as polar coordinates left the band a thin stalk with most hairs at its middle: cv 1, self)
    rk = lambda x: (np.argsort(np.argsort(x)) + 0.5) / len(x)
    u = 2 * rk(q @ ac) - 1                                                         # across the band (-1 inner edge, +1 outer)
    v = rk(q @ up)                                                                 # through it (0 on the head, 1 the top)
    # the band's depth along the coil: the hair still in it (hairs end where their length runs out), over the pitch
    s = C['s']
    n_in = np.array([(w * (rem_mm > si)).sum() for si in s / 1.0])
    area = n_in * LR.HAIR_AREA * 1e6 / PHI_BUN                                    # mm^2
    D = area / (C['P'] * 0.87)                                                     # mm (0.87: a superellipse-4 section's fill)
    phi0 = -np.pi / 2                                                              # the tail leaves the elastic downward
    out = []
    for i, p in enumerate(paths):
        L_h = rem_mm[i] - TUCK_MM
        k = int(np.searchsorted(s, max(L_h, 5.0)))
        k = max(min(k, len(s) - 1), 2)
        ph = phi0 + SPIN * C['phi'][:k]
        f = C['phi'][:k] / max(C['phi'][-1], 1e-9)
        cen = tie + (Fr['cen'] - tie) * f[:, None]
        # across: the band's own width (pitch); through: the rounded top at that place across
        uu = u[i] * 0.55 * C['P']                                                 # turns pressed together, a little overlap (0.48 left 5 mm gaps: cv 2)
        crown = (1 - np.minimum(np.abs(2 * uu / C['P']), 0.98) ** CROWN_SE) ** (1 / CROWN_SE)
        vv = v[i] * D[:k] * crown
        rr = C['r'][:k] + uu
        base = cen + (rr * np.cos(ph))[:, None] * MM * ac + (rr * np.sin(ph))[:, None] * MM * up
        X, nn = on_head(base, HEAD_HAIR_MM + vv)
        # into the coil from the elastic over the first 20 mm, so the hair leaves its place round the elastic smoothly
        b = sm(0.0, 20.0, C['s'][:k])[:, None]
        X = (p[-1] + (X - X[0])) * (1 - b) + X * b
        # the end tucked under
        tk = int(np.searchsorted(s, L_h + TUCK_MM)); tail = []
        if tk > k:
            ph2 = phi0 + SPIN * C['phi'][k:tk]; f2 = C['phi'][k:tk] / max(C['phi'][-1], 1e-9)
            cen2 = tie + (Fr['cen'] - tie) * f2[:, None]
            rr2 = C['r'][k:tk] + uu
            base2 = cen2 + (rr2 * np.cos(ph2))[:, None] * MM * ac + (rr2 * np.sin(ph2))[:, None] * MM * up
            dive = vv[-1] * (1 - sm(0, 1, np.linspace(0, 1, tk - k)))
            tail, _ = on_head(base2, HEAD_HAIR_MM + dive)
        pth = np.vstack([p, X[1:]] + ([tail] if len(tail) else []))
        out.append(pth[::2] if len(pth) > 400 else pth)
    rep = dict(pitch_mm=round(C['P'], 1), turns=round(C['turns'], 2), elastic_r_mm=round(C['r_el'], 1), coil_len_mm=round(C['L'], 0),
               depth_mm_start_mid_end=[round(float(D[j]), 1) for j in (0, len(D) // 2, len(D) - 1)])
    log('bun coil: %s' % json.dumps(rep))
    return out, dict(rep=rep, D=D)


def bun_surface(Fr, C, D):
    """The coil's top over the bun plane: for a point (x across, y up from the elastic, mm), the height of the turn under
    it (or 0 off the bun). Used to lay the over twists on it."""
    def h(x, y):
        rel = np.array([x, y])
        best = 0.0
        for j in range(0, len(C['phi']), 3):
            f = C['phi'][j] / max(C['phi'][-1], 1e-9)
            c = (Fr['cen'] - Fr['tie']) * f / MM
            cx, cy = c @ Fr['ac'], c @ Fr['up']
            ph = -np.pi / 2 + SPIN * C['phi'][j]
            px, py = cx + C['r'][j] * np.cos(ph), cy + C['r'][j] * np.sin(ph)
            d = np.hypot(rel[0] - px, rel[1] - py)
            if d < C['P'] / 2:
                cr = (1 - (2 * d / C['P']) ** CROWN_SE) ** (1 / CROWN_SE)
                best = max(best, D[j] * cr)
        return best
    return h


def twist_hairs(k, P, w, Fr, C, D, geom):
    """One side piece: on the sheet to its join (geom), then its twist along the head line and round the bun."""
    g = geom; cl = g['cl'][:g['n_on'] + 1]; sgn = g['sgn']; route = g['route']
    hand = cl[-1]
    tie = Fr['tie']; ac, up = Fr['ac'], Fr['up']
    surf = bun_surface(Fr, C, D)
    q = hand - tie; x0, y0 = (q @ ac) / MM, (q @ up) / MM
    ph0 = np.arctan2(y0, x0); side = np.sign(x0)
    Rx, Ry = BUN_W_MM / 2, BUN_H_MM / 2
    cyo = ((Fr['cen'] - tie) @ up) / MM                                            # the outline's centre, below the elastic
    a_full = np.sqrt(float(w.sum()) * LR.HAIR_AREA * 1e6 / LR.PHI_LOOSE * BT.PANCAKE / np.pi); b_full = a_full / BT.PANCAKE
    dph = np.radians(np.linspace(0, BT.OVER_DEG, 70))
    if route == 'over':
        ph = ph0 + side * dph                                                      # up and over the top to the far side
        rr = np.linspace(1.0, 0.62, 70)
    else:
        ph = ph0 - side * dph                                                      # down round the lower rim
        rr = np.full(70, 1.0)
    xs = Rx * rr * np.cos(ph); ys = cyo + Ry * rr * np.sin(ph)
    if route == 'under':
        xs = xs + np.cos(ph) * (b_full + 2.0); ys = ys + np.sin(ph) * (b_full + 2.0)
    hts = np.array([surf(x, y) for x, y in zip(xs, ys)]) if route == 'over' else np.zeros(len(xs))
    base = tie + xs[:, None] * MM * ac + ys[:, None] * MM * up
    Rt, _ = on_head(base, HEAD_HAIR_MM + hts + TWIST_GAP_MM + b_full)
    tfr = np.linspace(0, 1, 70)
    if route == 'over':                                                            # the end tucks under the coil
        Rlow, _ = on_head(base, HEAD_HAIR_MM + b_full)
        Rt = Rt + (Rlow - Rt) * sm(0.85, 1.0, tfr)[:, None]
    # the head line, lifted a half thickness onto the sheet, then the route; smoothed at the joint
    t_, a_, n_ = BT.frames(cl)
    head_line = cl + n_ * (np.linspace(0.3, 1.0, len(cl)) * b_full * MM)[:, None]
    line = np.vstack([head_line, Rt])
    line = BT.resample(line, STEP_MM * MM)
    for _ in range(4):
        line[1:-1] = 0.25 * line[:-2] + 0.5 * line[1:-1] + 0.25 * line[2:]
    sc = BGa.arclen(line)
    n_on = int(np.searchsorted(sc, BGa.arclen(cl)[-1]))
    t, a, n = BT.frames(line)
    # the section along the line: hairs joined so far, pressed flat (BT.PANCAKE)
    js = np.minimum(g['js'], g['n_on']); js = np.searchsorted(sc, BGa.arclen(g['cl'])[js])
    cum = np.zeros(len(line)); np.add.at(cum, np.minimum(js, len(line) - 1), w); cum = np.cumsum(cum)
    area = np.maximum(cum, 0.05 * w.sum()) * LR.HAIR_AREA * 1e6 / LR.PHI_LOOSE
    aa = np.sqrt(area * BT.PANCAKE / np.pi); bb = aa / BT.PANCAKE
    rng = np.random.default_rng(31 + BT.ORDER.index(k))
    out = []
    for i, h in enumerate(g['head']):
        own = h[:g['ks'][i] + 1]; j0 = int(min(js[i], len(line) - 2))
        left = BT.HAIR_MM - BGa.arclen(own)[-1] / MM
        ii = j0 + np.where(sc[j0:] - sc[j0] <= max(left, 0) * MM / 1.1)[0]
        if len(ii) < 2:
            out.append(own); continue
        sr = sc[ii] - sc[j0]
        rho = np.clip(np.sqrt(rng.uniform(0, 1)) * (1 + 0.2 * np.sin(2 * np.pi * sr / (rng.uniform(40, 90) * MM) + rng.uniform(0, 6.3))), 0, 1.1)
        th = rng.uniform(0, 2 * np.pi) - sgn * 2 * np.pi * BT.TURNS_PER_M * sr
        pos = line[ii] + (rho * aa[ii] * MM * np.cos(th))[:, None] * a[ii] + (rho * bb[ii] * MM * np.sin(th))[:, None] * n[ii]
        bl = sm(0.0, BT.JOIN_MM, sr / MM)[:, None]
        pos = (own[-1] + (line[ii] - line[j0])) * (1 - bl) + pos * bl
        out.append(np.vstack([own, pos[1:]]))
    return out, dict(route=route, line=line.tolist(), n_on=n_on, width_x_thick_mm_hand=[round(2 * float(aa[n_on]), 1), round(2 * float(bb[n_on]), 1)])


def bun_cuts(paths, group, Fr, out):
    """Cuts through the bun: across it level with the elastic and with its centre, and down its middle, coloured by part."""
    from PIL import Image, ImageDraw
    import bun_wind as BW
    Pz = 360; s = Pz / (140 * MM)
    D = {}
    for p, g in zip(paths, group):
        D.setdefault(g, []).append(np.concatenate([p[:-1] * (1 - f) + p[1:] * f for f in (0, 0.33, 0.66)]))
    D = {g: np.concatenate(v) for g, v in D.items()}
    cuts = [('level through the elastic, from above', Fr['tie'], Fr['up'], Fr['ac'], Fr['n']),
            ('level through the bun\'s centre, from above', Fr['cen'], Fr['up'], Fr['ac'], Fr['n']),
            ('down the middle, from her left', Fr['cen'], Fr['ac'], Fr['up'], Fr['n'])]
    sheet = Image.new('RGB', (Pz * 3, Pz + 20), 'white'); d0 = ImageDraw.Draw(sheet)
    for c_, (name, O, nrm_c, ex, ey) in enumerate(cuts):
        im = Image.new('RGB', (Pz, Pz), (245, 245, 245)); dr = ImageDraw.Draw(im)
        for g, q in D.items():
            q = q[np.abs((q - O) @ nrm_c) < 0.6 * MM]
            x = Pz / 2 + ((q - O) @ ex) * s; y = Pz * 0.75 - ((q - O) @ ey) * s
            for a_, b_ in zip(x, y): dr.rectangle([a_, b_, a_ + 1, b_ + 1], fill=BW.COL.get(g, (0, 0, 0)))
        dr.line([10, Pz - 10, 10 + 20 * MM * s, Pz - 10], fill=0, width=3); dr.text((12, Pz - 24), '20 mm', fill=0)
        dr.text((6, 4), name, fill=0)
        sheet.paste(im, (c_ * Pz, 0))
    d0.text((6, Pz + 4), 'out of the head is up in the level cuts; the head is below each cut', fill=0)
    sheet.save(os.path.join(out, 'cv-bun-cuts.png'))


def main():
    a = sys.argv[1:]
    head, gather, band_dir, out = a[:4]
    os.makedirs(out, exist_ok=True)
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import stage_cache as SC
    BGa._HR['path'] = head
    log = lambda m: print(m, file=sys.stderr)
    t0 = time.time(); tm = {}
    G = np.load(gather, allow_pickle=True)
    bp_file = os.path.join(band_dir, 'band-paths.npz')
    Bd = np.load(bp_file, allow_pickle=True); Bp, Bg, Bw = Bd['paths'], Bd['group'], Bd['hairs'].astype(float)
    tie = G['tie_c'][0].astype(float)
    Fr = bun_frame(G, tie)
    mid = np.where(Bg == 'middle')[0]
    mpaths = [np.asarray(Bp[i], float)[:-6] for i in mid]
    rem = np.array([BT.HAIR_MM - BGa.arclen(p)[-1] / MM for p in mpaths])
    C = coil(rem, float(Bw[mid].sum()), Fr)
    bkey = (os.path.getsize(bp_file), SC.arr_key(rem, Bw[mid]), BUN_W_MM, BUN_H_MM, PHI_BUN, PHI_TIE, HEAD_HAIR_MM, SPIN, CROWN_SE, TUCK_MM,
            SC.src_key(inspect.getsource(coil)), SC.src_key(inspect.getsource(bun_hairs)), SC.src_key(inspect.getsource(on_head)),
            SC.src_key(inspect.getsource(bun_frame)), SC.src_key(inspect.getsource(BGa.head_r)))
    t1 = time.time()
    bun_paths, B = SC.cached(cache, 'cv-bun', bkey, lambda: bun_hairs(mpaths, Bw[mid], rem, Fr, C, log), keep=2)
    tm['bun_s'] = round(time.time() - t1, 1)
    P_by = {k: [np.asarray(Bp[i], float) for i in np.where(Bg == k)[0]] for k in BT.ORDER}
    w_by = {k: Bw[Bg == k] for k in BT.ORDER}
    gkey = (os.path.getsize(bp_file), SC.fn_key(BT.twist_piece), SC.src_key(inspect.getsource(BT.cross)), SC.src_key(inspect.getsource(BGa.head_r)))
    F_old = dict(c=Fr['cen'], half=np.array([BUN_W_MM, BUN_H_MM]) * MM / 2, ac=Fr['ac'], up=Fr['up'], n=Fr['n'])
    def make_geom():
        from scipy.spatial import cKDTree
        F2 = dict(F_old, uv=np.zeros((4, 2)), h=np.zeros(4), tree=cKDTree(np.zeros((4, 2))))
        return {k: BT.twist_piece(k, P_by[k], w_by[k], F2, geom=True) for k in BT.ORDER}
    geoms = SC.cached(cache, 'cv-geom', gkey + (SC.arr_key(F_old['c']),), make_geom, keep=2)
    tkey = (bkey, gkey, BT.PANCAKE, BT.OVER_DEG, BT.TURNS_PER_M, BT.JOIN_MM, TWIST_GAP_MM, STEP_MM,
            SC.src_key(inspect.getsource(twist_hairs)), SC.src_key(inspect.getsource(bun_surface)))
    t2 = time.time()
    sides = SC.cached(cache, 'cv-twists', tkey, lambda: {k: twist_hairs(k, P_by[k], w_by[k], Fr, C, B['D'], geoms[k]) for k in BT.ORDER}, keep=2)
    tm['twists_s'] = round(time.time() - t2, 1)
    paths = list(bun_paths); group = ['middle'] * len(bun_paths); hairs = list(Bw[mid])
    reps = {}
    for k in BT.ORDER:
        paths += sides[k][0]; group += [k] * len(sides[k][0]); hairs += list(w_by[k]); reps[k] = sides[k][1]
    kept = np.where(Bg == 'kept')[0]
    paths += [np.asarray(Bp[i], float) for i in kept]; group += ['kept'] * len(kept); hairs += list(Bw[kept])
    group = np.array(group); hairs = np.array(hairs, float)
    np.savez_compressed(os.path.join(out, 'cv-paths.npz'), paths=np.array(paths, dtype=object), group=group, hairs=hairs)
    # contours: the bun's cuts, the twists' cuts, and the bun's measured outline
    bun_cuts(paths, group, Fr, out)
    BT.twist_cuts(paths, group, reps, out); os.replace(os.path.join(out, 'twist-cuts.png'), os.path.join(out, 'cv-twist-cuts.png'))
    bp = np.concatenate([p[len(mpaths[i]):] for i, p in enumerate(bun_paths)])
    q = bp - tie
    rep = dict(bun=B['rep'], twists={k: {kk: vv for kk, vv in r.items() if kk != 'line'} for k, r in reps.items()},
               bun_outline_mm=dict(width=round(float(np.ptp(q @ Fr['ac']) / MM), 1), height=round(float(np.ptp(q @ Fr['up']) / MM), 1),
                                   depth_p98=round(float(np.percentile(q @ Fr['n'], 98) / MM - np.percentile(q @ Fr['n'], 2) / MM), 1),
                                   photo=[BUN_W_MM, BUN_H_MM]))
    if '--no-render' not in a:
        import bun_wind as BW
        import ponytail_flow as PF
        import part_lift as PL
        import bun_gather as BG
        import front_locks as FL
        PF.HEAD = head
        PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'field')
        FL.install(); PL.install(); PL.TIE_Z = BG.BUN_Z; PL.sections = BG.temple_sections
        t3 = time.time(); Bb = PF.build(head)
        BW.render(Bb, head, paths, group, hairs, out, 'cv-coded', coded=True, quick=True)
        BW.render(Bb, head, paths, group, hairs, out, 'cv-clay', coded=False, quick='--quick' in a)
        tm['render_s'] = round(time.time() - t3, 1)
    tm['total_s'] = round(time.time() - t0, 1); tm['stages'] = SC.report(); rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'cv.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))


if __name__ == '__main__':
    main()
