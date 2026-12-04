"""The ponytail stage of the low bun: the gather (bun_gather.py) with every tied hair carried on past its tie, hanging,
before anything is twisted or wound (John, 2026-12-04: "Make the fixes then show the ponytail stage"). It is the check
that the pull is right before a bun is built on it: the head hair's lines must converge on the ties and its surface
must rise into them (research.md 7.11).

The tails are HUNG, not solved (a draft for looking at the gather): each tied piece leaves its tie along the tie's axis,
turns down under its own weight over BEND_MM, and hangs, kept off the body by its own radius. Every hair keeps its
place in the bundle's section from the tie; the bundle opens from the tie's packing (pull_solve.TIE_PACKING 0.5) to
loose hair (ponytail_flow.PHI_LOOSE 0.165) over OPEN_MM, and each hair ends at its own length (bun_wind's HAIR_MM rule).

    python3 tools/hair/bun_pony.py HEAD GATHER/bun-gather-paths.npz OUT --field-cache DIR --cache DIR
      OUT/bun-pony-clay.png, bun-pony-coded.png   photo angle, back, her right side
      OUT/bun-pony-section.png                    section cuts
      OUT/bun-pony-surface.png                    the head hair's surface over the skin by distance from the base
      OUT/bun-pony.json                           gauges
Stages cached: the body's distance field, the tails ('ponytails').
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
import bun_wind as BW  # noqa: E402

MM = SF.MM
BEND_MM = 25.0                  # DRAFT: the length over which a tail turns from its tie's axis to hanging (45 stood the tails out as pipes: p12)
OPEN_MM = 40.0                  # DRAFT: the bundle opens from the tie's packing to loose over this
TIE_PACKING = 0.5               # pull_solve.TIE_PACKING
STEP_MM = 3.0
SHEET_PACKING = 0.25            # a brushed sheet under tension, between loose 0.165 and the tie's 0.5 (the gauge's reference)


def tails(G, hp, rem, wh, lab, sdf, HR):
    """Every tied hair's path past its tie [n, K, 3], NaN past its end."""
    n = len(hp); K = int(np.ceil(rem.max() / STEP_MM)) + 2
    W = np.full((n, K, 3), np.nan)
    s = np.arange(K) * STEP_MM
    down = np.array([0, 0, -1.0])
    for k in range(len(G['pieces'])):
        sel = np.where(lab == k)[0]
        if not len(sel):
            continue
        c = G['tie_c'][k].astype(float); t = PF.unit(G['tie_t'][k].astype(float))
        fib = wh[sel].sum() * BW.HAIR_AREA_MM2
        r_tie = np.sqrt(fib / TIE_PACKING / np.pi); r_loose = np.sqrt(fib / PF.PHI_LOOSE / np.pi)
        # centre line: the direction turns from the tie's axis to down over BEND_MM, then hangs; kept off the body
        u = BW.sm(0, BEND_MM, s)[:, None]
        d = PF.unit(t * (1 - u) + down * u)
        cl = c + np.r_[np.zeros((1, 3)), np.cumsum(d[:-1] * STEP_MM * MM, axis=0)]
        for _ in range(4):
            dd, g = HR._sample(sdf, cl)
            need = np.maximum((r_loose + 1.0) * MM * BW.sm(0, OPEN_MM, s) + r_tie * MM * (1 - BW.sm(0, OPEN_MM, s)) - dd, 0)
            need[0] = 0
            from scipy.ndimage import gaussian_filter1d
            cl = cl + PF.unit(g) * gaussian_filter1d(need, 3.0)[:, None]
        Tg = PF.unit(np.gradient(cl, axis=0))
        # a frame carried along the centre line
        a = PF.unit(np.cross(Tg[0], [1.0, 0, 0])); U = [a]
        for q in range(1, K):
            v = U[-1] - (U[-1] @ Tg[q]) * Tg[q]; U.append(PF.unit(v))
        U = np.array(U); V = np.cross(Tg, U)
        off = hp[sel, -1] - c; off = off - (off @ t)[:, None] * t
        rho = max(np.linalg.norm(off, axis=1).max(), 1e-9)
        a0 = (off @ U[0]) / rho; b0 = (off @ V[0]) / rho
        # the bundle thins as hairs end: its radius from the hairs still in it
        order = np.argsort(rem[sel]); cw = np.cumsum(wh[sel][order][::-1])[::-1]
        alive = np.interp(s, rem[sel][order], cw, right=0.0)
        op = BW.sm(0, OPEN_MM, s)
        rad = np.sqrt(np.maximum(alive, wh[sel].sum() * 0.03) * BW.HAIR_AREA_MM2 / (TIE_PACKING * (1 - op) + PF.PHI_LOOSE * op) / np.pi)
        X = cl[None] + (a0[:, None, None] * U[None] + b0[:, None, None] * V[None]) * (rad * MM)[None, :, None]
        X[:, 0] = hp[sel, -1]
        be = BW.sm(0, 12.0, s)[None, :, None]
        X = (hp[sel, -1][:, None] + (cl - c)[None]) * (1 - be) + X * be
        dd, g = HR._sample(sdf, X.reshape(-1, 3))
        push = np.maximum(0.5 * MM - dd, 0)
        X = (X.reshape(-1, 3) + PF.unit(g) * push[:, None]).reshape(X.shape)
        X[s[None] > rem[sel][:, None] + STEP_MM] = np.nan
        W[sel] = X
    return W.astype(np.float32)


def surface_curve(hp, wh, C, sdf, HR, out):
    """The head hair's outer surface over the skin (p90, mm) by distance from the base, against a brushed sheet."""
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d = HR._sample(sdf, hp.reshape(-1, 3))[0] / MM
    rb = np.linalg.norm(hp.reshape(-1, 3) - C, axis=1) / MM
    rd = np.linalg.norm(hp[:, 0] - C, axis=1) / MM
    bins = np.arange(0, 190, 10.0); r = bins + 5
    y = np.array([np.percentile(d[(rb >= a) & (rb < a + 10)], 90) if ((rb >= a) & (rb < a + 10)).sum() > 30 else np.nan for a in bins])
    ex = np.array([wh[rd > a].sum() * BW.HAIR_AREA_MM2 / (SHEET_PACKING * 2 * np.pi * a) for a in r])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(r, y, '-o', label='this gather'); ax.plot(r, ex, 'g-', label='brushed sheet (hair count, packing %.2f)' % SHEET_PACKING)
    ax.set_ylim(0, 25); ax.set_xlabel('distance from the base (mm)'); ax.set_ylabel('head hair surface over the skin (mm)'); ax.legend()
    fig.savefig(os.path.join(out, 'bun-pony-surface.png'), dpi=85, bbox_inches='tight')
    ok = ~np.isnan(y)
    # the step: the largest fall of the surface toward the base between neighbouring 10 mm rings past 25 mm
    fall = np.maximum(y[1:] - y[:-1], 0); fall[~(ok[1:] & ok[:-1])] = 0
    k = int(np.argmax(np.where(r[:-1] > 25, fall, 0)))
    return dict(surface_mm_by_distance={int(a): round(float(v), 1) for a, v in zip(r, y) if not np.isnan(v)},
                sheet_mm={int(a): round(float(v), 1) for a, v in zip(r, ex)},
                largest_fall_toward_base_mm=round(float(fall[k]), 1), at_mm=int(r[k]), surface_max_mm=round(float(np.nanmax(y)), 1))


def main():
    a = sys.argv[1:]
    head, gather, out = a[0], a[1], a[2]
    os.makedirs(out, exist_ok=True)
    PF.HEAD = head
    PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'field')
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import front_locks as FL
    import loose_hang as LH
    import root_solve as RS
    import stage_cache as SC
    FL.install(); PL.install(); PL.TIE_Z = BG.BUN_Z; PL.sections = BG.temple_sections
    tm = {}; t0 = time.time()
    B = PF.build(head); HR = RS.HR
    body = json.load(gzip.open(head))['bodies']['mannequin']
    sdf = LH.body_sdf(B['surf'], body, cache, SC.arr_key(B['surf'].u, B['surf'].r))
    tm['field_s'] = round(time.time() - t0, 1)
    G = np.load(gather, allow_pickle=True)
    if 'lab' in G.files:
        hp = G['head_paths'].astype(float); lab = G['lab']; tied = G['tied']; pieces = list(G['pieces'])
        tie_c, tie_t = G['tie_c'], G['tie_t']
    else:
        # a --one-tie gather (John, 2026-12-04, "Why are there multiple tails": a ponytail is ONE tie; Matrix: "Pull all of your
        # hair back in a low ponytail and secure with an elastic"): every tied hair runs to the one base, its last 12 mm the stub
        tied = np.where(G['groups'] != 'kept')[0]
        hp = G['paths'][tied].astype(float); lab = np.zeros(len(tied), int); pieces = ['pony']
        tie_c = G['base'].astype(float)[None]; tie_t = G['normal'].astype(float)[None]
    all_hairs = G['hairs'] if 'hairs' in G.files else B['hairs']                 # (a one-tie gather keeps the build's hairs per root)
    wh = all_hairs[tied].astype(float)
    G = dict(pieces=pieces, tie_c=tie_c, tie_t=tie_t, groups=G['groups'], paths=G['paths'], hairs=all_hairs, base=G['base'], normal=G['normal'], head_paths=hp)
    way = np.linalg.norm(np.diff(hp, axis=1), axis=2).sum(1) / MM
    hair_mm = float(round(BW.BUN_HAIR_CM3 * 1000 / (wh.sum() * BW.HAIR_AREA_MM2) + (way * wh).sum() / wh.sum()))
    rem = np.maximum(hair_mm - way, 5.0)
    t1 = time.time()
    import inspect
    W = SC.cached(cache, 'ponytails', (SC.arr_key(hp, wh, lab, tie_c, tie_t), hair_mm, BEND_MM, OPEN_MM, STEP_MM, SC.src_key(inspect.getsource(tails))),
                  lambda: tails(G, hp, rem, wh, lab, sdf, HR), keep=2)
    tm['tails_s'] = round(time.time() - t1, 1)
    paths = BW.strands(dict(G), W)
    group = np.array([('middle' if pieces == ['pony'] else pieces[l]) for l in lab])      # (the colour table's name for one pony)
    kept = np.where(G['groups'] == 'kept')[0]
    paths += [p.astype(float) for p in G['paths'][kept]]
    group = np.r_[group, np.array(['kept'] * len(kept))]
    hairs = np.r_[wh, G['hairs'][kept]]
    C, nrm = G['base'].astype(float), G['normal'].astype(float)
    rep = dict(hair_mm=hair_mm, way_mm_mean=round(float((way * wh).sum() / wh.sum()), 1),
               tail_mm_p5_p50_p95=[round(float(v)) for v in np.percentile(rem, [5, 50, 95])],
               hair_share={p: round(float(wh[lab == k].sum() / wh.sum()), 3) for k, p in enumerate(pieces)},
               surface=surface_curve(hp, wh, C, sdf, HR, out))
    d = HR._sample(sdf, hp.reshape(-1, 3))[0] / MM
    rep['head_hair_off_skin_mm_p50_p90_max'] = [round(float(v), 1) for v in (np.median(d), np.percentile(d, 90), d.max())]
    full = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / MM for p in paths[:len(hp)]])
    rep['hair_length_drawn_over_cut_p5_p50_p95'] = [round(float(v), 3) for v in np.percentile(full / hair_mm, [5, 50, 95])]
    np.savez_compressed(os.path.join(out, 'bun-pony-paths.npz'), paths=np.array(paths, dtype=object), group=group, hairs=hairs)
    t2 = time.time()
    BW.section_sheet(head, paths, group, C, nrm, out)
    os.replace(os.path.join(out, 'bun-wind-section.png'), os.path.join(out, 'bun-pony-section.png'))
    BW.render(B, head, paths, group, hairs, out, 'bun-pony-clay', coded=False, quick=True)
    if '--quick' not in a:
        BW.render(B, head, paths, group, hairs, out, 'bun-pony-coded', coded=True, quick=True)
    tm['render_s'] = round(time.time() - t2, 1); tm['stages'] = SC.report()
    rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'bun-pony.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))


if __name__ == '__main__':
    main()
