#!/usr/bin/env python3
"""Chignon, stage 2 solved: each side piece as a ribbon of rods tied side by side, twisted, pulled taut and laid with
contact on the head hair and the bun (ghd "twisted low knot", steps 9 to 11). John, 2026-12-05, chose "Rebuild as wide
bands": "each section becomes a band of side-by-side rods tied across ... rolled flat for the twists".

    python3 tools/hair/ribbon_twist.py HEAD GATHER.npz BAND_DIR BUN_PATHS.npz OUT [--cache DIR] [--field-cache DIR] [--quick]

What is drawn and what is solved:
  - the twist's line, where each hair joins it and how much hair is in it at each place: band_twist.twist_piece (the
    sheet rolls in along its lower edge, edge first; the twist grows to all the piece's hair by the bun's rim).
  - the ribbon: K rods (a centre and a ring), each carrying a K-th of the hair joined so far (its radius from van Wyk's
    loose packing, lock_rods.wisp_radius), started on a pressed helix at the photo's rate (11.4 turns a metre), tied
    to their neighbours at each place (lock_rods.Sim.links), the start held at the twist's start, the end gripped at
    the bun's far side, rest lengths TAUT of the start's (the stylist pulls the twist taut before the grip). Then
    solved: gravity, hair-on-hair contact with friction, contact with the head hair (HEAD_HAIR_MM over the skin) and
    the middle third's bun, for SOLVE_S. Contact, not a drawn section, sets how flat it lies and how it crosses.
  - each hair: on its brushed path in the sheet until it joins (as gathered), then with its rod.

Stages, cached (stage_cache): band_twist's 'twist-bun', then 'ribbon-geom', 'ribbon-solve', 'ribbon-hairs'.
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
S = 1.0 / (MM * 1000.0)          # metres per head unit
K = 9                            # rods per ribbon: a centre and a ring of eight
RING = 0.62                      # the ring's place in the pressed section (share of the half-axes)
SEG_STEP = 2                     # a rod node every 2 of the twist line's 2 mm stations: 4 mm
TAUT = 1.0                       # rest length = the laid start. 0.97 with both ends held asked inextensible rods to stretch 3%:
                                 # the direct solve fought it and blew up to 3.7x (ribbon 1, self). Taut comes from contact instead.
TIE_K = 0.2                      # DRAFT: share of a tie's stretch taken back per pass (soft: hair held by friction, not glue)
HEAD_HAIR_MM = 4.0               # the hair under a twist on the head: the band gather's sheet stands 1.5 to 15 mm, 4 mm under the line
SOLVE_S = 2.0
DT = 1.0 / 1000.0


def collider(F):
    """Contact with the head hair (a shell HEAD_HAIR_MM over the skin) and with the bun (its hair points, outward from
    its centre). Metres in, metres out."""
    from scipy.spatial import cKDTree
    bp = F['c'] + F['uv'][:, :1] * F['ac'] + F['uv'][:, 1:] * F['up'] + F['h'][:, None] * F['n']
    bn = bp - F['c']; bn /= np.linalg.norm(bn, axis=1, keepdims=True)
    bn = bn + 0.6 * F['n']; bn /= np.linalg.norm(bn, axis=1, keepdims=True)
    bt = cKDTree(bp)

    def f(P, r):
        Ph = P / S
        d = Ph - BGa.HEAD_C; R = np.linalg.norm(d, axis=1); nh = d / R[:, None]
        gh = (R - BGa.head_r(Ph) - HEAD_HAIR_MM * MM) * S - r
        dd, j = bt.query(Ph)
        gb = ((Ph - bp[j]) * bn[j]).sum(1) * S - r
        near = dd < 25 * MM
        gb = np.where(near, gb, np.inf)
        use_b = gb < gh
        gap = np.where(use_b, gb, gh); nrm = np.where(use_b[:, None], bn[j], nh)
        return gap, nrm
    return f


def build_rods(geoms):
    """Rods for every piece, started on the pressed helix. Returns X (m), rod, radius, n, fixed mask, ties, and per piece
    the node ranges."""
    X = []; rod = []; rad = []; nh = []; fixed = []; li = []; lj = []; l0 = []; info = {}
    base = 0; rid = 0
    for k, g in geoms.items():
        cl, C, aa, bb, cum = g['cl'], g['C'], g['aa'], g['bb'], g['cum']
        ix = np.arange(0, len(cl), SEG_STEP)
        t, a, n = BT.frames(cl)
        sc = BGa.arclen(cl)
        th = -g['sgn'] * 2 * np.pi * BT.TURNS_PER_M * (sc - sc[0])
        phis = [None] + [2 * np.pi * q / (K - 1) for q in range(K - 1)]
        first = {}
        for q, ph in enumerate(phis):
            if ph is None:
                off = np.zeros((len(ix), 3))
            else:
                ang = ph + th[ix]
                off = (RING * aa[ix] * MM * np.cos(ang))[:, None] * a[ix] + (RING * bb[ix] * MM * np.sin(ang))[:, None] * n[ix]
            P = (C[ix] + off) * S
            nn = np.maximum(cum[ix], 0.02 * cum[-1]) / K
            # the contact radius no larger than half the gap to the ring neighbours: wider ones started 6 mm inside each
            # other and the ties and contacts fought (ribbon 1)
            gapq = 2 * np.sin(np.pi / (K - 1)) * RING * bb[ix] * MM * S
            X.append(P); rod.append(np.full(len(ix), rid)); rad.append(np.minimum(LR.wisp_radius(nn), np.maximum(0.5 * gapq, 0.4e-3))); nh.append(nn)
            fx = np.zeros(len(ix), bool); fx[0] = True; fx[-2:] = True; fixed.append(fx)
            first[q] = base; base += len(ix); rid += 1
        m = len(ix)
        pairs = [(0, q) for q in range(1, K)] + [(q, q % (K - 1) + 1) for q in range(1, K)]
        for qa, qb in pairs:
            ia = first[qa] + np.arange(m); ib = first[qb] + np.arange(m)
            li.append(ia); lj.append(ib)
        info[k] = dict(first=first, m=m, ix=ix)
    X = np.concatenate(X); li = np.concatenate(li); lj = np.concatenate(lj)
    l0 = np.linalg.norm(X[lj] - X[li], axis=1)
    return dict(X=X, rod=np.concatenate(rod), r=np.concatenate(rad), n=np.concatenate(nh), fixed=np.concatenate(fixed),
                links=(li, lj, l0, np.full(len(li), TIE_K)), info=info)


def solve(R, F, log):
    sim = LR.Sim(R['X'], R['rod'], R['r'], R['n'], collide=collider(F), gravity=(0, 0, -LR.G), dt=DT)
    sim.L0 = sim.L0 * TAUT
    sim.fixed = R['fixed'].copy()
    sim.links = R['links']
    X0 = sim.X.copy()
    steps = int(SOLVE_S / DT)
    for i in range(steps):
        sim.substep()
        # quasi-static: the motion each substep is a projection, not a throw. Corrections from contacts and ties became
        # velocities of up to 11 m/s (KE 0.75 J with gravity, ties and the head all off: ribbon 2, self) and the rods never
        # settled. Taking the velocity out after every substep keeps the solve a descent to rest under gravity.
        sim.V[:] = 0.0
        if i % 200 == 0:
            log('ribbon solve t %.2f s: stretch %.3f kinetic %.2e contacts %d pen %.1f mm' % (sim.t, sim.stretch(), sim.kinetic(), sim.stats['contacts'], sim.stats['pen_max'] * 1000))
    gap, _ = sim.collide(sim.X, sim.r)
    rep = dict(stretch=round(sim.stretch(), 4), kinetic=float(sim.kinetic()), moved_mm_p50_p95_max=[round(float(v), 1) for v in np.percentile(np.linalg.norm(sim.X - X0, axis=1) * 1000, [50, 95, 100])],
               into_collider_mm_max=round(float(max(0.0, -gap.min()) * 1000), 2), overlap_worst_share=round(float(sim.overlap()[0]), 3))
    return sim.X.copy(), rep


def hairs_on_ribbon(geoms, R, Xs, P_by, w_by):
    """Each hair: its sheet path to where it joins, then with its rod at a small offset of its own."""
    out = {}
    for k, g in geoms.items():
        inf = R['info'][k]; m = inf['m']; ix = inf['ix']
        rods = [Xs[inf['first'][q]: inf['first'][q] + m] / S for q in range(K)]
        rr = [R['r'][inf['first'][q]: inf['first'][q] + m] / S for q in range(K)]
        cen = rods[0]
        t, a, n = BT.frames(cen)
        head = g['head']; js = g['js']; ks = g['ks']
        import stage_cache as SC
        u = SC.unit_hash(np.arange(len(head)), salt=BT.ORDER.index(k))
        strip = np.minimum((u * K).astype(int), K - 1)
        rng = np.random.default_rng(101 + BT.ORDER.index(k))
        res = []
        sc = BGa.arclen(cen)
        for i, h in enumerate(head):
            own = h[:ks[i] + 1]
            j0 = min(int(js[i] // SEG_STEP), m - 2)
            left = BT.HAIR_MM - BGa.arclen(own)[-1] / MM
            # run along the rod until the hair's length is spent (a rod's path is a helix: 1.1 its line)
            ii = j0 + np.where(sc[j0:] - sc[j0] <= max(left, 0) * MM / 1.1)[0]
            if len(ii) < 2:
                res.append(own); continue
            q = strip[i]
            rho = np.sqrt(rng.uniform(0, 1)) * 0.9; ps = rng.uniform(0, 2 * np.pi)
            pos = rods[q][ii] + (rho * rr[q][ii])[:, None] * (np.cos(ps) * a[ii] + np.sin(ps) * n[ii])
            b = BT.sm(0.0, BT.JOIN_MM, (sc[ii] - sc[j0]) / MM)[:, None]
            pos = (own[-1] + (pos[0] - own[-1]) * BT.sm(0.0, BT.JOIN_MM, (sc[ii] - sc[j0]) / MM)[:, None]) * (1 - b) + pos * b
            res.append(np.vstack([own, pos[1:]]))
        out[k] = res
    return out


def main():
    a = sys.argv[1:]
    head, gather, band_dir, bun_file, out = a[:5]
    os.makedirs(out, exist_ok=True)
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import stage_cache as SC
    BGa._HR['path'] = head
    log = lambda m: print(m, file=sys.stderr)
    t0 = time.time(); tm = {}
    G = np.load(gather, allow_pickle=True)
    bp_file = os.path.join(band_dir, 'band-paths.npz')
    Bd = np.load(bp_file, allow_pickle=True); Bp, Bg, Bw = Bd['paths'], Bd['group'], Bd['hairs']
    T = np.load(bun_file, allow_pickle=True); Tp, Tg = T['paths'], T['group']
    mid_b = np.where(Bg == 'middle')[0]; mid_t = np.where(Tg == 'middle')[0]
    n_head = G['head_paths'].shape[1]

    def make_bun():
        paths = [np.vstack([Bp[i][:-6][:n_head], Tp[j][n_head:]]) for i, j in zip(mid_b, mid_t)]
        pts = np.concatenate([Tp[j][n_head:] for j in mid_t[::3]])
        return paths, BT.bun_frame(pts.astype(float), G)
    bun_paths, F = SC.cached(cache, 'twist-bun', (SC.arr_key(Bw), os.path.getsize(bun_file), os.path.getsize(bp_file),
                                                  SC.src_key(inspect.getsource(BT.bun_frame))), make_bun, keep=2)
    P_by = {k: [np.asarray(Bp[i], float) for i in np.where(Bg == k)[0]] for k in BT.ORDER}
    w_by = {k: Bw[Bg == k].astype(float) for k in BT.ORDER}
    gkey = (os.path.getsize(bp_file), SC.arr_key(F['c'], F['half']), SC.fn_key(BT.twist_piece), SC.src_key(inspect.getsource(BT.cross)),
            SC.src_key(inspect.getsource(BGa.head_r)))
    geoms = SC.cached(cache, 'ribbon-geom', gkey, lambda: {k: BT.twist_piece(k, P_by[k], w_by[k], F, geom=True) for k in BT.ORDER}, keep=2)
    R = build_rods(geoms)
    skey = (gkey, K, RING, SEG_STEP, TAUT, TIE_K, HEAD_HAIR_MM, SOLVE_S, DT, SC.src_key(inspect.getsource(build_rods)),
            SC.src_key(inspect.getsource(collider)), SC.src_key(inspect.getsource(solve)), SC.file_key(LR.__file__))
    t1 = time.time()
    Xs, srep = SC.cached(cache, 'ribbon-solve', skey, lambda: solve(R, F, log), keep=2)
    tm['solve_s'] = round(time.time() - t1, 1)
    sides = SC.cached(cache, 'ribbon-hairs', (skey, SC.src_key(inspect.getsource(hairs_on_ribbon)), BT.HAIR_MM, BT.JOIN_MM),
                      lambda: hairs_on_ribbon(geoms, R, Xs, P_by, w_by), keep=2)
    paths = list(bun_paths); group = ['middle'] * len(bun_paths); hairs = list(Bw[mid_b])
    for k in BT.ORDER:
        paths += sides[k]; group += [k] * len(sides[k]); hairs += list(w_by[k])
    kept = np.where(Bg == 'kept')[0]
    paths += [np.asarray(Bp[i], float) for i in kept]; group += ['kept'] * len(kept); hairs += list(Bw[kept])
    group = np.array(group); hairs = np.array(hairs, float)
    np.savez_compressed(os.path.join(out, 'ribbon-paths.npz'), paths=np.array(paths, dtype=object), group=group, hairs=hairs)
    reps = {}
    for k in BT.ORDER:
        inf = R['info'][k]; cen = Xs[inf['first'][0]: inf['first'][0] + inf['m']] / S
        reps[k] = dict(line=cen.tolist(), n_on=int(geoms[k]['n_on'] // SEG_STEP))
    BT.twist_cuts(paths, group, reps, out)
    os.replace(os.path.join(out, 'twist-cuts.png'), os.path.join(out, 'ribbon-cuts.png'))
    rep = dict(solve=srep, rods=int(R['rod'].max() + 1), nodes=int(len(R['X'])))
    if '--no-render' not in a:
        import bun_wind as BW
        import ponytail_flow as PF
        import part_lift as PL
        import bun_gather as BG
        import front_locks as FL
        PF.HEAD = head
        PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'field')
        FL.install(); PL.install(); PL.TIE_Z = BG.BUN_Z; PL.sections = BG.temple_sections
        t2 = time.time(); B = PF.build(head)
        BW.section_sheet(head, paths, group, G['base'].astype(float), G['normal'].astype(float), out)
        os.replace(os.path.join(out, 'bun-wind-section.png'), os.path.join(out, 'ribbon-section.png'))
        BW.render(B, head, paths, group, hairs, out, 'ribbon-coded', coded=True, quick=True)
        BW.render(B, head, paths, group, hairs, out, 'ribbon-clay', coded=False, quick='--quick' in a)
        tm['render_s'] = round(time.time() - t2, 1)
    tm['total_s'] = round(time.time() - t0, 1); tm['stages'] = SC.report(); rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'ribbon.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))


if __name__ == '__main__':
    main()
