"""The pulled-back groom (pull_solve.py) as a Face Creator strand asset, for the creator's own renderer (John,
2026-12-01: "Render the front how in face creator"). creator_asset.py's format with strands only (no cards: the asset's
LOD list is empty and the page offers the strands), written the way bangs_creator_asset.py writes the ponytail's:
every strand's ambient occlusion, tone ids, light through the hair (hair_light.py), which way is "out" (out from the
head on the head; out from the tail's own middle line below the tie), how alone each hair is, and the scalp cap. What
it leaves out, because the groom has no tiers from the old field's root solve: the hair shell (`shell_hair`), whose
cap shading the page then does without.

    python3 tools/hair/pull_creator_asset.py HEAD OUT.json --field-cache DIR --cache DIR [--guides N] [--strands N]
    python3 tools/face-creator/apply-hair-fidelity.py face-creator.html OUT.html ponytail=OUT.json
    node tools/face-creator/render-groom.cjs OUT.html ponytail OUT_DIR Warden front three profile
"""
import inspect
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
import ponytail_flow as PF  # noqa: E402
import creator_asset as CA  # noqa: E402
import cards as CD  # noqa: E402
import strand_iso as SI  # noqa: E402
import hair_light as HL  # noqa: E402
import stage_cache as SC  # noqa: E402
import part_lift as PL  # noqa: E402
import pull_solve as PS  # noqa: E402
import bangs_creator_asset as BCA  # noqa: E402

MM = SF.MM
TAIL_OUT_FROM_MM = (0.0, 25.0)     # "out" turns from the head's to the tail's over this much below the tie (bangs_creator_asset: sj)


def main():
    a = sys.argv[1:]
    head, out = a[:2]
    nmax = int(a[a.index('--strands') + 1]) if '--strands' in a else 14000
    PF.HEAD = head
    PF.CACHE = a[a.index('--field-cache') + 1]
    cache = a[a.index('--cache') + 1] if '--cache' in a else None
    import front_locks as FL
    FL.install()
    PL.install()
    B = PF.build(head)
    R = PS.rods(B, head, cache, n_guides=int(a[a.index('--guides') + 1]) if '--guides' in a else None)
    paths = SC.cached(cache, 'pullchildren', (SC.arr_key(R['Xg'], R['n'], R['knode'], R['gid'], R['kept'], R['tied']),
                                              SC.module_key(PS)), lambda: PS.children(B, R), keep=2)
    sec = PL.sections(B)
    basin = (sec > 0).astype(int)
    hairs = B['hairs']
    # the strands drawn: every kept hair, and a share of the tied hair (each then standing for more hairs)
    rng = np.random.default_rng(5)
    kept = np.where(basin == 1)[0]
    tied = np.where(basin == 0)[0]
    pick = np.sort(rng.choice(tied, min(len(tied), max(nmax - len(kept), 1000)), replace=False))
    keep = np.sort(np.r_[kept, pick])
    scale = np.where(basin[keep] == 1, 1.0, hairs[tied].sum() / hairs[pick].sum())
    hk = hairs[keep] * scale
    ps = [paths[i] for i in keep]
    counts = np.array([len(p) for p in ps])
    P = np.concatenate(ps)
    q = 2.5 / 32767
    share = float(hk.sum()) / len(ps)
    cap_dir = os.path.join(os.path.dirname(os.path.abspath(out)), 'cap')
    os.makedirs(cap_dir, exist_ok=True)
    if not os.path.exists(os.path.join(cap_dir, 'scalp-cap.obj')) or os.path.getmtime(os.path.join(cap_dir, 'scalp-cap.obj')) < os.path.getmtime(head):
        CD.scalp_cap(head, cap_dir, lift_mm=BCA.CAP_LIFT_MM)       # (cached on disk: the head is the only input)
    V, _, Fc = CA.read_obj(os.path.join(cap_dir, 'scalp-cap.obj'))
    centre = V.mean(0) - np.array([0, 0, 0.15])
    def attrs():
        from scipy.spatial import cKDTree
        tree = cKDTree(P[::2])
        outS = P - np.where(P[:, 2:3] < centre[2], np.array([centre[0], centre[1], 0]) + np.array([0, 0, 1]) * P[:, 2:3], centre)
        outS /= np.maximum(np.linalg.norm(outS, axis=1, keepdims=True), 1e-6)
        cs = sum(tree.query_ball_point(P + outS * d, CA.AO_R, return_length=True) for d in CA.AO_STEPS)
        sao = np.clip(np.exp(-cs / (np.median(cs) / -np.log(CA.SAO_MID))), CA.SAO_MIN, 1.0)
        hsh = lambda v: ((v.astype(np.int64) * 2654435761 + 12345) >> 7) % 251
        ids = np.stack([hsh(basin[keep] * 7919 + keep // 40), hsh(keep)], 1).astype('u1')
        lt = HL.light(ps, hk)
        occ = np.stack([lt['key'], lt['rim'], lt['fill'], lt['ambient']], 1)
        # out: from the head on the head; from the tail's own middle line below the tie
        C = np.asarray(R['tie']['c'], float); rt = float(R['tie']['r'])
        below = (C[2] - P[:, 2]) / MM
        wt = SF.sm(TAIL_OUT_FROM_MM[0], TAIL_OUT_FROM_MM[1], below) * np.repeat(basin[keep] == 0, counts)
        zb = np.linspace(P[:, 2].min(), C[2], 80)
        ib = np.clip(np.searchsorted(zb, P[:, 2]), 0, len(zb) - 1)
        mid = np.array([[P[(ib == k) & (below > 0), c].mean() if ((ib == k) & (below > 0)).any() else C[c] for c in range(2)] for k in range(len(zb))])
        v = np.c_[P[:, :2] - mid[ib], np.zeros(len(P))]
        out_tail = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
        oh = P - np.c_[np.full(len(P), centre[0]), np.minimum(P[:, 1], centre[1]), np.full(len(P), centre[2])]
        oh /= np.maximum(np.linalg.norm(oh, axis=1, keepdims=True), 1e-9)
        outv = oh * (1 - wt)[:, None] + out_tail * wt[:, None]
        outv /= np.maximum(np.linalg.norm(outv, axis=1, keepdims=True), 1e-9)
        ax = np.array([0.0, 0.0, -1.0])
        e1 = np.cross(ax, [0.0, 1.0, 0.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
        vt = V.astype(float) - C
        flow = np.c_[vt @ e1, vt @ e2]; flow /= np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 1e-9)
        return dict(sao=sao, ids=ids, occ=occ, outv=outv, flow=flow, wt=wt, iso=SI.iso(P / MM, counts)[0])
    C = np.asarray(R['tie']['c'], float); rt = float(R['tie']['r'])
    AT = SC.cached(cache, 'creatorattrs', (SC.arr_key(P, counts, hk, basin[keep], keep, V, C), SC.module_key(HL, SI, CA), SC.src_key(inspect.getsource(attrs))),
                   attrs, keep=2)           # (ambient occlusion, tone ids, light, out, flow and isolation: a change of look reuses them)
    sao, ids, occ, outv, flow, wt = AT['sao'], AT['ids'], AT['occ'], AT['outv'], AT['flow'], AT['wt']
    ax = np.array([0.0, 0.0, -1.0])
    tie = dict(c=[float(x) for x in C], t=[float(x) for x in ax], r=rt, s_mm=27.0, fit='hair')
    rep = dict(lods=[], guides=int(len(R['gid'])), tie=tie,
               cap=dict(pos=CA.b64(V, '<f4'), idx=CA.b64(Fc, '<u4'), flow=CA.b64(flow, '<f4')),
               strands=dict(n=int(len(ps)), counts=CA.b64(counts, '<u2'), pos=CA.b64(np.round(P / q), '<i2'), q=q,
                            hairs_per_strand=round(share, 2), ao=CA.b64(np.round(sao * 255), 'u1'), ids=CA.b64(ids, 'u1'),
                            light=CA.b64(np.round(np.clip(occ, 0, 1) * 255), 'u1'), light_order='key,rim,fill,ambient',
                            out=CA.b64(np.round(outv * 127), 'i1'),
                            iso=CA.b64(np.round(AT['iso'] * 255), 'u1'),
                            nocover=CA.b64((basin[keep] == 1).astype('u1'), 'u1'),
                            sleek=CA.b64(np.round(255 * (1 - np.clip(wt, 0, 1)) * np.repeat(basin[keep] == 0, counts)), 'u1')),
               source=dict(solve='pull_solve', roots=int(len(paths))))
    rep['look'] = dict(cast_shadow=True, view_side=True, cap_fade_mm=BCA.LOOK_CAP_FADE_MM, root_taper_mm=BCA.LOOK_ROOT_TAPER_MM,
                       mid_w=BCA.LOOK_MID_W, sleek_tone=BCA.LOOK_SLEEK_TONE, sleek_twist=BCA.LOOK_SLEEK_TWIST,
                       sleek_lane=BCA.LOOK_SLEEK_LANE, sleek_flat=1.0, sleek_solid=1.0, sleek_glint=1.0, sleek_rough=1.0,
                       sleek_iso=1.0, cap_shade=BCA.LOOK_CAP_SHADE, cap_streak=BCA.LOOK_CAP_STREAK,
                       cap_streak_n=BCA.LOOK_CAP_STREAK_N, cap_band=BCA.LOOK_CAP_BAND, cap_band_n=40)
    if '--creator-look' not in a:
        # The mannequin's look (John, 2026-12-01: "change how hair is lit in face creator so it resembles the mannequin").
        # render.py's shade() is a soft wrapped diffuse in one colour, a low sheen (Scheuermann 2004's two shifted
        # Kajiya-Kay highlights at 0.06 and 0.2), dark under other hair and at the root, with no glints and little
        # strand-to-strand variation. The page's defaults are brighter on every count: glints at 0.5, strands varying by
        # 0.32 and twisted by 0.7 rad, locks by 0.2. Smaller amounts here, the same shader.
        rep['look'].update(glint=0.0, spec1=0.06, spec2=0.2, spec_jitter=0.02, strand_tone=0.06, clump_tone=0.05,
                           lock_tone=0.05, strand_twist=0.15, kk_gain=2.0, sleek_glint=1.0)
    json.dump(rep, open(out, 'w'))
    print(out, os.path.getsize(out) // 1024, 'KB', len(ps), 'strands, %.1f hairs each' % share)


if __name__ == '__main__':
    main()
