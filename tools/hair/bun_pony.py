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
SECTORS = 24                    # wedges the bundle's section is evened over
HEAD_BACK_PHOTO = 0.575         # MEASURED (reference-bun2.measure.json): the hair-covered head's back outline behind the earlobe,
#                                 (262 - 120) / 247 heads, from the photo's camera (bun_block.PHOTO_AZ)
CROWN_ROOT_MM = 25.0            # DRAFT: the pulled-out hair rises from its root over this (a root bends, it does not hinge)
CROWN_TIE_MM = (15.0, 90.0)     # the volume is none within the first of these of the tie and whole past the second: the
#                                 elastic holds the hair, and slack pulled out lies away from it (StyleCraze: "pull on
#                                 sections for volume"; Modern Salon: "pinch and pull"). Over 75 mm an 18 mm lift falls 2.4 mm
#                                 per 10 mm: a slope into the tie, not the 17 mm step of gather r12
CROWN_ROOT_UP_MM = (0.0, 40.0)  # DRAFT: hair rooted below the tie's level (the nape) is pulled up tight and gets none;
#                                 whole for roots this far above it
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
        # a pulled bundle is packed evenly: the hairs' places at the tie are dense at some radii and thin at others (9 to 40% thin at
        # the centre across the tie in r14), which cut as a gap. Radius is re-mapped by its rank, weighted by hairs, so the disc is
        # filled evenly (area-uniform) and every hair keeps its angle and its order from the centre out
        # (by radius alone 18% of the section's 2 mm cells stayed empty: the hair arrives mostly from above, so the angles
        #  are clumped too. Now: angle by rank into SECTORS wedges of equal hair, radius by rank inside each wedge)
        rr = np.hypot(a0, b0); ang = np.arctan2(b0, a0); w_ = wh[sel]
        oa = np.argsort(ang, kind='stable'); ca = (np.cumsum(w_[oa]) - 0.5 * w_[oa]) / w_.sum()
        th_new = np.empty_like(ang); th_new[oa] = -np.pi + 2 * np.pi * ca
        sec = np.minimum((ca * SECTORS).astype(int), SECTORS - 1); sec_of = np.empty(len(ang), int); sec_of[oa] = sec
        r_new = np.empty_like(rr)
        for q in range(SECTORS):
            m_ = np.where(sec_of == q)[0]
            if not len(m_):
                continue
            o_ = m_[np.argsort(rr[m_], kind='stable')]
            r_new[o_] = np.sqrt((np.cumsum(w_[o_]) - 0.5 * w_[o_]) / w_[o_].sum())
        a0 = r_new * np.cos(th_new); b0 = r_new * np.sin(th_new)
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


def loosen_crown(hp, C, H, sdf, HR):
    """Step after the tie: volume pulled out of the tied hair, H mm at the most, along the skin's normal. The slack comes
    out of the tail (the hair slides through the elastic), so each hair's tail is shorter by what its way gains."""
    seg = np.linalg.norm(np.diff(hp, axis=1), axis=2) / MM
    arc = np.c_[np.zeros(len(hp)), np.cumsum(seg, 1)]; to_tie = arc[:, -1:] - arc
    up = BW.sm(CROWN_ROOT_UP_MM[0], CROWN_ROOT_UP_MM[1], (hp[:, 0, 2] - C[2]) / MM)[:, None]
    h = H * BW.sm(0, CROWN_ROOT_MM, arc) * BW.sm(CROWN_TIE_MM[0], CROWN_TIE_MM[1], to_tie) * up
    g = PF.unit(HR._sample(sdf, hp.reshape(-1, 3))[1]).reshape(hp.shape)
    return hp + g * (h * MM)[..., None]


def head_back(hp, cvp, lobe3, unit):
    import render as RD
    back = np.r_[RD.HEAD_CLOUD[RD.HEAD_CLOUD[:, 2] > 0.3], hp.reshape(-1, 3)[hp.reshape(-1, 3)[:, 2] > 0.6]]
    return float(np.abs(back @ cvp.right - lobe3 @ cvp.right).max()) / unit


def fit_crown(hp, C, sdf, HR, B):
    """The crown's pulled-out height so the hair-covered head is as deep behind the earlobe as the photo's, from its camera."""
    import render as RD
    import bun_block as BK
    if RD.HEAD_CLOUD is None:
        RD.HEAD_CLOUD = SF.load_head(PF.HEAD)
    cvp = RD.Canvas(700, BK.PHOTO_AZ, (-0.95, 0.95, -0.1, 1.15)); unit = 1.0 + BG.HAIR_OVER_CROWN
    lobe = B['surf'].side_x(SF.EAR_BOTTOM); lobe3 = np.array([-abs(lobe[0]), lobe[1], SF.EAR_BOTTOM])
    d0 = head_back(hp, cvp, lobe3, unit)
    lo, hi = 0.0, 40.0
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        if head_back(loosen_crown(hp, C, mid, sdf, HR), cvp, lobe3, unit) < HEAD_BACK_PHOTO:
            lo = mid
        else:
            hi = mid
    H = 0.5 * (lo + hi)
    return H, d0, head_back(loosen_crown(hp, C, H, sdf, HR), cvp, lobe3, unit)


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
    import inspect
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
    C0 = G['base'].astype(float)
    crown = None
    if '--no-crown' not in a:
        way_taut = np.linalg.norm(np.diff(hp, axis=1), axis=2).sum(1) / MM
        H, d0, d1 = SC.cached(cache, 'crownfit', (SC.arr_key(hp), HEAD_BACK_PHOTO, CROWN_ROOT_MM, CROWN_TIE_MM, CROWN_ROOT_UP_MM, SC.src_key(inspect.getsource(loosen_crown))),
                              lambda: fit_crown(hp, C0, sdf, HR, B), keep=2)
        if '--crown-mm' in a:                                           # a set height in place of the fitted one
            H = float(a[a.index('--crown-mm') + 1]); d1 = float('nan')
        hp = loosen_crown(hp, C0, H, sdf, HR)
        G['head_paths'] = hp
        crown = dict(height_mm=round(float(H), 1), head_back_taut=round(d0, 3), head_back_now=round(d1, 3), head_back_photo=HEAD_BACK_PHOTO)
    way = np.linalg.norm(np.diff(hp, axis=1), axis=2).sum(1) / MM
    if crown:
        crown['slack_taken_mm_p50_p95'] = [round(float(v), 1) for v in np.percentile(way - way_taut, [50, 95])]
    hair_mm = float(round(BW.BUN_HAIR_CM3 * 1000 / (wh.sum() * BW.HAIR_AREA_MM2) + (way * wh).sum() / wh.sum()))
    rem = np.maximum(hair_mm - way, 5.0)
    t1 = time.time()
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
               surface=surface_curve(hp, wh, C, sdf, HR, out), crown=crown)
    d = HR._sample(sdf, hp.reshape(-1, 3))[0] / MM
    rep['head_hair_off_skin_mm_p50_p90_max'] = [round(float(v), 1) for v in (np.median(d), np.percentile(d, 90), d.max())]
    full = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / MM for p in paths[:len(hp)]])
    rep['hair_length_drawn_over_cut_p5_p50_p95'] = [round(float(v), 3) for v in np.percentile(full / hair_mm, [5, 50, 95])]
    if '--save-gather' in a:                                        # the gather as bun_wind reads it: one tie, the crown's volume in
        np.savez_compressed(a[a.index('--save-gather') + 1], paths=G['paths'], groups=G['groups'], base=C, normal=nrm, radius=0.0,
                            tied=tied, lab=lab, ring=hp[:, -1], head_paths=hp.astype(np.float32), hairs=all_hairs, tie_c=tie_c, tie_t=tie_t,
                            tie_edge=tie_c, pieces=np.array(['middle']))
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
