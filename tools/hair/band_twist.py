#!/usr/bin/env python3
"""Chignon, stage 2 on the band gather: the four side pieces twisted back as the sheet rolls in, then looped over or
under the bun (ghd "twisted low knot", steps 9 to 11). DRAFT geometry, not a solve.

    python3 tools/hair/band_twist.py HEAD GATHER.npz BAND_DIR BUN_PATHS.npz OUT [--cache DIR] [--field-cache DIR] [--quick]

BAND_DIR: band_gather.py's output (band-paths.npz). BUN_PATHS: a bun_tie.py tie-paths.npz built with the same thirds
(--sides): its middle hairs' lengths past the head path are the middle third's bun, wound before the sides (ghd step 7).

How a side piece is twisted (the photo, reference-chignon5: the side hair lies as one smooth sheet and its lower edge
rolls over into a band that runs back into the top of the bun; the sheet above feeds into it along its whole length):
  - the twist line: the piece's lower edge (the hairs in the lowest EDGE share across the band at the hand), its last
    TWIST_LEN_MM before the hand (MEASURED on the photo: the twist runs 132 mm from above the ear into the bun).
  - each hair stays in the sheet, on its brushed path, until the sheet reaches the twist: where it comes within the
    twist's own half-width of the line it joins it (or at the hand, if it never does). So the twist grows along its
    length: thin where it starts, all the piece's hair by the bun.
  - the twist's section at each place holds the hair joined so far at loose packing (LR.PHI_LOOSE) and is pressed flat
    on the head, PANCAKE times as wide as thick (DRAFT: Cut Out + Keep, "gently pull on the edges for a softer,
    fuller twist"; the photo does not show the depth). The hairs wind round it at the photo's rate (11.4 turns a metre).
  - past the hand: over the bun (on the bun's face, its top half) or under it (round its lower rim, on the head hair),
    to the far side, where the end is pinned (ghd: "secure with a grip at the other side").
The order (ghd steps 9 to 11): her left, near piece over, front piece under; her right, near piece under, front over.

Stages, cached on disk (stage_cache): 'twist-bun' (the middle's bun points and frame), 'twist-sides'.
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
import lock_rods as LR  # noqa: E402

MM = BGa.MM
TWIST_LEN_MM = 132.0            # MEASURED on reference-chignon5: the twist from above the ear into the bun's top
TURNS_PER_M = 11.4              # MEASURED on reference-chignon5: about 1.5 turns over the twist's 132 mm
PANCAKE = 3.0                   # DRAFT: the twist pulled out at its edges, three times as wide as thick (2 still read as a
                                # tube round the bun: twist 1, self)
EDGE = 0.15                     # DRAFT: the lowest 15% of the piece across the band is its lower edge, where it rolls
OVER_DEG = 170.0                # DRAFT: how far round the bun a piece runs before its grip (ghd: "at the other side")
JOIN_MM = 40.0                  # a hair goes from its path into the twist over 40 mm (20 left spikes at the hand: twist 1)
HAIR_MM = 484.0                 # the cut length, bun_tie's hair_mm for this gather (tie.json)
ROUTE = {'side_l_rear': 'over', 'side_l_front': 'under', 'side_r_rear': 'under', 'side_r_front': 'over'}
ORDER = ('side_l_rear', 'side_l_front', 'side_r_rear', 'side_r_front')


def sm(a, b, x):
    return BGa.sm(a, b, x)


def resample(p, step):
    a = BGa.arclen(p); s = np.arange(0, a[-1], step)
    return np.stack([np.interp(s, a, p[:, j]) for j in range(3)], -1)


def bun_frame(bunpts, G):
    """The bun's frame: centre, out (the skin's normal at the base), up and across on the head, half-sizes, and a
    height-over-the-base function: the bun's surface over each place on its face (85th percentile of the bun hair within
    12 mm)."""
    from scipy.spatial import cKDTree
    nrm = G['normal'].astype(float); nrm /= np.linalg.norm(nrm)
    up = np.array([0, 0, 1.0]); up = up - nrm * (up @ nrm); up /= np.linalg.norm(up); ac = np.cross(up, nrm)
    c = bunpts.mean(0)
    q = bunpts - c
    uv = np.c_[q @ ac, q @ up]; h = q @ nrm
    half = np.percentile(np.abs(uv), 95, axis=0)
    return dict(c=c, n=nrm, up=up, ac=ac, half=half, uv=uv, h=h, tree=cKDTree(uv))


def bun_top(F, u, v):
    idx = F['tree'].query_ball_point([u, v], 12 * MM)
    return float(np.percentile(F['h'][idx], 85)) if len(idx) > 5 else None


def resample_n(p, n):
    a = BGa.arclen(p); s = np.linspace(0, a[-1], n)
    return np.stack([np.interp(s, a, p[:, j]) for j in range(3)], -1)


def cross(h, S, t):
    """Where a path first crosses the plane through S with normal t (nan if it never does)."""
    d = (h - S) @ t
    i = np.where((d[:-1] < 0) & (d[1:] >= 0))[0]
    if not len(i):
        return np.full(3, np.nan)
    i = i[0]; f = -d[i] / (d[i + 1] - d[i])
    return h[i] * (1 - f) + h[i + 1] * f


def frames(cl):
    """Tangent, across-on-the-head and out-of-the-head unit vectors along a centre line (out: from the head's centre)."""
    t = np.gradient(cl, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    n = cl - BGa.HEAD_C; n -= t * (n * t).sum(1, keepdims=True); n /= np.linalg.norm(n, axis=1, keepdims=True)
    a = np.cross(n, t)
    return t, a, n


def twist_piece(k, P, w, F, step=2.0 * MM, geom=False):
    """One side piece: its twist line, the hairs joining along it, the route round the bun. Returns paths and a report."""
    sgn = 1 if '_l_' in k else -1
    head = [p[:-10] for p in P]                                                    # each hair on the head, root to hand (no stub)
    ends = np.array([h[-1] for h in head])
    # the twist line: the sheet's lower edge over the last TWIST_LEN_MM of the piece's way to the hand. At each station
    # along the piece's mean line, the EDGE percentile (lower side) of where its hairs cross the station's plane. (The
    # mean of the edge hairs' own paths gave only 26 to 28 mm on the near pieces, whose edge hairs are rooted near the
    # hand: twist 1, self.)
    L = np.average(np.array([resample_n(h, 80) for h in head]), axis=0, weights=w)
    L = resample(L, step); sL = BGa.arclen(L)
    L = L[sL >= sL[-1] - TWIST_LEN_MM * MM]
    tL, aL, nL = frames(L)
    ends = np.array([h[-1] for h in head])
    dn = np.array([0, 0, -1.0])
    E = []
    for j in range(len(L)):
        X = np.array([cross(h, L[j], tL[j]) for h in head])
        ok = ~np.isnan(X[:, 0])
        if ok.sum() < 20:
            E.append(L[j]); continue
        down = dn - tL[j] * (dn @ tL[j]); down -= nL[j] * (down @ nL[j]); down /= np.linalg.norm(down)
        u = (X[ok] - L[j]) @ down
        sel = X[ok][u >= np.percentile(u, 100 * (1 - EDGE))]
        E.append(sel.mean(0))
    E = np.array(E)
    for _ in range(6):
        E[1:-1] = 0.25 * E[:-2] + 0.5 * E[1:-1] + 0.25 * E[2:]
    E = resample(E, step)
    hand = E[-1]
    # the route round the bun, from the bun's rim on this side
    q = hand - F['c']; u0, v0 = q @ F['ac'], q @ F['up']
    ph0 = np.arctan2(v0 / F['half'][1], u0 / F['half'][0])
    side = np.sign(u0)
    route = ROUTE[k]
    dph = np.radians(np.linspace(0, OVER_DEG, 60))
    if route == 'over':
        ph = ph0 - side * dph * np.sign(np.cos(ph0)) * -1                          # up over the top toward the far side
        ph = ph0 + np.where(side > 0, 1, -1) * dph
        rr = np.linspace(1.0, 0.72, 60)
    else:
        ph = ph0 - np.where(side > 0, 1, -1) * dph                                # down round the lower rim
        rr = np.full(60, 1.08)
    uu = np.cos(ph) * F['half'][0] * rr; vv = np.sin(ph) * F['half'][1] * rr
    R = []
    for i, (u_, v_) in enumerate(zip(uu, vv)):
        base = F['c'] + u_ * F['ac'] + v_ * F['up']
        if route == 'over':
            ht = bun_top(F, u_, v_)
            ht = ht if ht is not None else 0.0
            R.append(base + F['n'] * ht)
        else:
            d = base - BGa.HEAD_C; d /= np.linalg.norm(d)
            R.append(BGa.HEAD_C + d * (BGa.head_r(BGa.HEAD_C + d * 0.5)[0] + 4 * MM))
    R = np.array(R)
    cl = np.vstack([E, R[1:]]); cl = resample(np.vstack([cl[0], cl]), step)
    # smooth the joint between the head line and the route
    for _ in range(3):
        cl[1:-1] = 0.25 * cl[:-2] + 0.5 * cl[1:-1] + 0.25 * cl[2:]
    n_on = int(np.searchsorted(BGa.arclen(cl), BGa.arclen(E)[-1]))
    t, a, n = frames(cl)
    # joins: the sheet rolls in along the line, edge first. Each hair joins at the station of its place across the sheet
    # at the hand (the lowest hairs at the twist's start, the top of the sheet at the hand), or where its own path first
    # reaches the line's plane, whichever is later; until then it keeps its brushed path in the sheet.
    n_all = float(w.sum())
    sc = BGa.arclen(cl)
    e = ends - ends.mean(0); ax = np.linalg.svd(e, full_matrices=False)[2][0]
    if ax[2] > 0: ax = -ax
    r_ac = 1.0 - (np.argsort(np.argsort(e @ ax)) + 0.5) / len(P)                   # 0 at the lower edge, 1 at the top
    js = np.zeros(len(P), int); ks = np.zeros(len(P), int)
    for i, h in enumerate(head):
        j = int(round(r_ac[i] * n_on))
        for _ in range(n_on + 1):
            d = (h - cl[j]) @ t[j]
            if d[0] >= 0 and j < n_on:                                            # rooted past this station: try the next
                j += 1; continue
            break
        d = (h - cl[j]) @ t[j]
        kk = int(np.argmax(d >= 0)) if (d >= 0).any() else len(h) - 1
        js[i] = j; ks[i] = max(kk, 1)
    # the section along the line: the hair joined so far
    o = np.argsort(js); cum = np.zeros(len(cl)); np.add.at(cum, np.minimum(js, len(cl) - 1), w); cum = np.cumsum(cum)
    area = np.maximum(cum, 0.05 * n_all) * LR.HAIR_AREA * 1e6 / LR.PHI_LOOSE
    aa = np.sqrt(area * PANCAKE / np.pi); bb = aa / PANCAKE                         # mm
    # the twist lies on the head hair: its centre a half-thickness out from the line (the line is on the sheet)
    lift = np.where(np.arange(len(cl)) <= n_on, bb, bb) * MM
    C = cl + n * lift[:, None]
    if geom:                                                                      # for ribbon_twist: the line, joins and section
        return dict(cl=cl, n_on=n_on, js=js, ks=ks, head=head, aa=aa, bb=bb, cum=cum, route=ROUTE[k], sgn=sgn, C=C)
    rng = np.random.default_rng(31 + ORDER.index(k))
    rank = (np.argsort(np.argsort(js)) + 0.5) / len(P)                              # joined later: further out
    out = []
    for i, h in enumerate(head):
        j0 = js[i]
        own = h[:ks[i] + 1]
        used = BGa.arclen(own)[-1] / MM
        left = HAIR_MM - used
        nn = int(max(left, 0) / (step / MM) / 1.1)
        ii = np.arange(j0, min(len(cl), j0 + nn + 1))
        if len(ii) < 2:
            out.append(own); continue
        # filled to the centre (0.15 to 1 left a hollow ring), each hair wandering in and out of the twist slowly, as
        # hairs do in a loose twist, so its outline is not a drawn ellipse
        sr = sc[ii] - sc[j0]
        rho = np.clip(np.sqrt(rng.uniform(0.0, 1.0)) * (1 + 0.25 * np.sin(2 * np.pi * sr / (rng.uniform(40, 90) * MM) + rng.uniform(0, 6.3))), 0, 1.15)
        th0 = rng.uniform(0, 2 * np.pi)
        th = th0 - sgn * 2 * np.pi * TURNS_PER_M * (BGa.arclen(cl)[ii] - BGa.arclen(cl)[j0])
        pos = C[ii] + (rho * aa[ii] * MM * np.cos(th))[:, None] * a[ii] + (rho * bb[ii] * MM * np.sin(th))[:, None] * n[ii]
        b = sm(0.0, JOIN_MM, (BGa.arclen(cl)[ii] - BGa.arclen(cl)[j0]) / MM)[:, None]
        pos = (own[-1] + (cl[ii] - cl[j0])) * (1 - b) + pos * b
        out.append(np.vstack([own, pos[1:]]))
    rep = dict(route=route, hairs=round(n_all), twist_on_head_mm=round(float(BGa.arclen(E)[-1] / MM), 1),
               width_x_thick_mm_at_start_mid_hand=[[round(2 * float(aa[i]), 1), round(2 * float(bb[i]), 1)] for i in (0, n_on // 2, n_on)],
               joined_by_hand_share=round(float((js < n_on).mean()), 3), line=cl.tolist(), n_on=n_on)
    return out, rep


def main():
    a = sys.argv[1:]
    head, gather, band_dir, bun_file, out = a[:5]
    os.makedirs(out, exist_ok=True)
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import stage_cache as SC
    BGa._HR['path'] = head
    t0 = time.time()
    G = np.load(gather, allow_pickle=True)
    Bd = np.load(os.path.join(band_dir, 'band-paths.npz'), allow_pickle=True)
    Bp, Bg, Bw = Bd['paths'], Bd['group'], Bd['hairs']
    T = np.load(bun_file, allow_pickle=True); Tp, Tg = T['paths'], T['group']
    mid_b = np.where(Bg == 'middle')[0]; mid_t = np.where(Tg == 'middle')[0]
    assert len(mid_b) == len(mid_t)
    n_head = G['head_paths'].shape[1]
    def make_bun():
        paths = [np.vstack([Bp[i][:-6][:n_head], Tp[j][n_head:]]) for i, j in zip(mid_b, mid_t)]
        pts = np.concatenate([Tp[j][n_head:] for j in mid_t[::3]])
        return paths, bun_frame(pts.astype(float), G)
    bun_paths, F = SC.cached(cache, 'twist-bun', (SC.arr_key(Bw), os.path.getsize(bun_file), os.path.getsize(os.path.join(band_dir, 'band-paths.npz')),
                                                  SC.src_key(inspect.getsource(bun_frame))), make_bun, keep=2)
    def make_sides():
        res = {}; reps = {}
        for k in ORDER:
            m = np.where(Bg == k)[0]
            res[k], reps[k] = twist_piece(k, [np.asarray(Bp[i], float) for i in m], Bw[m].astype(float), F)
        return res, reps
    sides, reps = SC.cached(cache, 'twist-sides', (os.path.getsize(os.path.join(band_dir, 'band-paths.npz')), SC.arr_key(F['c'], F['half']),
                                                   TWIST_LEN_MM, TURNS_PER_M, PANCAKE, EDGE, OVER_DEG, JOIN_MM, HAIR_MM, sorted(ROUTE.items()),
                                                   SC.src_key(inspect.getsource(twist_piece)), SC.src_key(inspect.getsource(cross)), SC.src_key(inspect.getsource(BGa.head_r))), make_sides, keep=2)
    paths = list(bun_paths); group = ['middle'] * len(bun_paths); hairs = list(Bw[mid_b])
    for k in ORDER:
        m = np.where(Bg == k)[0]
        paths += sides[k]; group += [k] * len(m); hairs += list(Bw[m])
    kept = np.where(Bg == 'kept')[0]
    paths += [np.asarray(Bp[i], float) for i in kept]; group += ['kept'] * len(kept); hairs += list(Bw[kept])
    group = np.array(group); hairs = np.array(hairs, float)
    np.savez_compressed(os.path.join(out, 'twist-paths.npz'), paths=np.array(paths, dtype=object), group=group, hairs=hairs)
    rep = {k: {kk: vv for kk, vv in r.items() if kk not in ('line',)} for k, r in reps.items()}
    rep['bun_mm'] = dict(width=round(float(2 * F['half'][0] / MM), 1), height=round(float(2 * F['half'][1] / MM), 1))
    tm = dict(build_s=round(time.time() - t0, 1))
    twist_cuts(paths, group, reps, out)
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
        BW.section_sheet(head, paths, group, G['base'].astype(float), G['normal'].astype(float), out)
        os.replace(os.path.join(out, 'bun-wind-section.png'), os.path.join(out, 'twist-section.png'))
        BW.render(B, head, paths, group, hairs, out, 'twist-coded', coded=True, quick=True)
        BW.render(B, head, paths, group, hairs, out, 'twist-clay', coded=False, quick='--quick' in a)
        tm['render_s'] = round(time.time() - t1, 1)
    tm['stages'] = SC.report(); rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'twist.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))


def twist_cuts(paths, group, reps, out):
    """Cuts across each twist (perpendicular to its line) at its start, a third, two thirds, the hand and half way round
    the bun: the twist's own shape, seen along it, with width and thickness."""
    from PIL import Image, ImageDraw
    import bun_wind as BW
    Pz = 220; s = Pz / (70 * MM); sheet = Image.new('RGB', (Pz * 5, (Pz + 16) * 4 + 10), 'white'); dr0 = ImageDraw.Draw(sheet)
    for r_, k in enumerate(ORDER):
        cl = np.array(reps[k]['line']); n_on = reps[k]['n_on']; t, a, n = frames(cl)
        D = [np.concatenate([p[:-1] * (1 - f) + p[1:] * f for f in (0, 0.25, 0.5, 0.75)]) for p, g in zip(paths, group) if g == k]
        D = np.concatenate(D)
        for c_, j in enumerate((2, n_on // 3, 2 * n_on // 3, n_on, (n_on + len(cl)) // 2)):
            j = min(max(j, 1), len(cl) - 2)
            q = D[np.abs((D - cl[j]) @ t[j]) < 0.6 * MM]
            q = q[np.linalg.norm(q - cl[j], axis=1) < 40 * MM]
            im = Image.new('RGB', (Pz, Pz), (245, 245, 245)); dr = ImageDraw.Draw(im)
            uu = (q - cl[j]) @ a[j]; vv = (q - cl[j]) @ n[j]
            for x, y in zip(Pz / 2 + uu * s, Pz * 0.7 - vv * s): dr.rectangle([x, y, x + 1, y + 1], fill=BW.COL[k])
            dr.line([0, Pz * 0.7, Pz, Pz * 0.7], fill=(190, 190, 190))
            if len(q) > 30:
                dr.text((4, 4), '%.0f x %.0f mm' % ((np.percentile(uu, 97) - np.percentile(uu, 3)) / MM, (np.percentile(vv, 97) - np.percentile(vv, 3)) / MM), fill=0)
            dr.text((4, Pz - 14), ('start', 'a third', 'two thirds', 'at the hand', 'round the bun')[c_], fill=0)
            dr.line([Pz - 50, Pz - 8, Pz - 50 + 20 * MM * s, Pz - 8], fill=0, width=2)
            sheet.paste(im, (c_ * Pz, r_ * (Pz + 16) + 14))
        dr0.text((6, r_ * (Pz + 16)), '%s (%s)' % (k, ROUTE[k]), fill=0)
    sheet.save(os.path.join(out, 'twist-cuts.png'))


if __name__ == '__main__':
    main()
