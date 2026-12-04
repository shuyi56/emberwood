"""The inner layer of a groom: the hair that grows from the lower scalp and lies under the hair from above it.

    python3 tools/hair/inner_layer.py ASSET.json OUT.json --lift-dir DIR [--gauge-only]

Why (John 2026-12-02, "you need the proper inner layer first"). Measured on the full groom (wave set and bangs,
asset-wavyFull-groom157.json) with section cuts (gauge() below):
  - its roots are the part_lift wave lines: 57 hairs/cm2 at the crown but 7 at the nape band and 28 to 35 over the
    lower occipital, where the scalp is as dense as the vertex (Lin and Sinclair 2020 [LS20], women: occipital 160.1,
    vertex 162.6 hairs/cm2, scalp_field.DENSITY);
  - at the nape cut nothing lies within 12 mm of the skin: the wave set stands off the neck with no hair under it;
  - the stacking is reversed: at the ear cut the hair rooted higher lies nearer the skin (Spearman of height over the
    skin against root height -0.17 back, -0.30 side). Hair falls over the hair rooted below it: in a blunt (0 degree)
    cut every section falls to the same line, the top sections over the lower ones (open-exam-prep, cosmetology 7.3,
    the four basic haircuts), so the height is ordered by root height. The older photo-field groom (wavy_flow.py) has
    that order (+0.90 back, +0.80 side at the ear) and 90 to 188 hairs/cm2.
So the wave set is a top layer only. The inner layer is built here, from the scalp field (front_locks / part_lift):
  - roots: wherever the groom's root density falls short of the field's density (LS20) at the groom's own scale (its
    hairs per cm2 at the vertex over LS20's vertex), new roots fill the shortfall. The face (|theta| < FRONT_DEG) is
    left to the bangs and the face-framing locks;
    and then over the rest in proportion to LS20 until the inner layer is INNER_SHARE of the strands;
  - path: each inner hair follows the top-layer hair that passes over its root (the flow and the wave are the
    groom's own), from that point to its end (same perimeter: the blunt cut's line), lowered under the top layer's
    floor there (its UNDER_Q height) to a share LAMBDA of that floor, the share being where its root sits between the
    nape hairline and the root of the hair over it (the stacking order above). Below the head the lowering is held as
    it was at the neck.
The top layer itself is left as it is: restacking its heights by root height (round 1) fixed the order but moved
points 43 mm (median) and flattened the waves (rejection 327). Its reversed order is the wave set's (part_lift roots);
the inner layer is ordered.
Stages cached on disk (stage_cache): roots, paths. --gauge-only prints the section cuts of ASSET and exits.
"""
import argparse, base64, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF, stage_cache as SC
MM = SF.MM
INNER_SHARE = 200 / 700   # the inner layer's share of the strands: Unreal's Hair Card Generator suggests 200 mid-layer
                          # to 500 top-layer clumps; the photo-field groom's mid tier was 26% (wavy_flow.py)
UNDER_Q = 0.10            # an inner hair lies under this quantile of the top layer's height at its place
FRONT_DEG = 45.0          # DRAFT: in front of this the bangs and face-framing locks are the hair (no inner layer)
PASS_MM = (8.0, 20.0)     # the top-layer hair over a root: within this distance across the scalp (tried in turn)
LAMBDA_CLIP = (0.15, 0.85)  # DRAFT: an inner hair never lies on the skin nor up at the top layer's own height
NECK_Z = 0.25             # below this the skin radius is not the head's: the lowering is held from here
SEG_MM = 3.0              # the asset's point spacing (groom_creator_asset --seg)
CUT_JIT = 0.06            # tips end within the last 6% (groom_full_render.CUT_JIT, waves)


def decode(A):
    S = A['strands']; b = lambda k: base64.b64decode(S[k])
    cnt = np.frombuffer(b('counts'), np.uint16).astype(int)
    pos = np.frombuffer(b('pos'), np.int16).reshape(-1, 3) * S['q']
    return cnt, pos


def heights(surf, P):
    q = P - SF.CENTRE; r = np.linalg.norm(q, axis=1); U = q / r[:, None]
    return r - surf.radius(U), U


def gauge(surf, F, cnt, pos, hps, tier=None):
    """Section cuts: root density by height band (back half) against LS20, and at the ear and nape cuts the hair's
    height over the skin (p5, p50, p95, mm) and the stacking (Spearman of height against root height)."""
    from scipy.stats import spearmanr
    st = np.r_[0, np.cumsum(cnt)[:-1]]; sid = np.repeat(np.arange(len(cnt)), cnt)
    roots = pos[st]; rz = roots[:, 2]; rth = np.degrees(SF.theta(roots))
    area = 4 * np.pi * float(np.mean(np.linalg.norm(F['P'] - SF.CENTRE, axis=1))) ** 2 / len(F['P']) / (10 * MM) ** 2
    fth = np.degrees(SF.theta(F['P'])); rep = dict(bands=[], cuts={})
    for z0 in np.arange(0.30, 1.0, 0.1):
        s = (rz >= z0) & (rz < z0 + 0.1) & (np.abs(rth) > 90)
        a = ((F['P'][:, 2] >= z0) & (F['P'][:, 2] < z0 + 0.1) & (np.abs(fth) > 90) & F['mask']).sum() * area
        rep['bands'].append(dict(z=round(float(z0), 2), hairs_cm2=round(float(s.sum() * hps / max(a, 1e-9)), 1)))
    h, _ = heights(surf, pos); h /= MM
    th = np.degrees(SF.theta(pos)); z = pos[:, 2]
    for name, (z0, z1) in dict(ear=(0.5, 0.56), nape=(0.32, 0.38)).items():
        for side, c in (('back', 180), ('side', 90)):
            sel = (z > z0) & (z < z1) & (np.abs(np.abs(th) - c) < 25)
            if sel.sum() < 50:
                continue
            rep['cuts']['%s-%s' % (name, side)] = dict(
                h_p5_50_95=[round(float(v), 1) for v in np.percentile(h[sel], [5, 50, 95])],
                stacking=round(float(spearmanr(h[sel], rz[sid[sel]]).correlation), 2))
            if tier is not None:
                ti = tier[sid] == 1
                if (sel & ti).sum() > 20:
                    rep['cuts']['%s-%s' % (name, side)].update(
                        inner_h_p50_95=[round(float(v), 1) for v in np.percentile(h[sel & ti], [50, 95])],
                        top_h_p5_10=[round(float(v), 1) for v in np.percentile(h[sel & ~ti], [5, 10])])
    return rep


def roots(F, cnt, pos, hps, fixed, seed=31):
    """New roots: first wherever the groom's root density falls short of LS20's at the groom's own scale, then over
    the rest of the scalp behind FRONT_DEG in proportion to LS20's density, until the inner layer is INNER_SHARE of the
    strands."""
    from scipy.spatial import cKDTree
    st = np.r_[0, np.cumsum(cnt)[:-1]]; R0 = pos[st]
    P, D, ok = F['P'], F['density'], F['mask'].astype(bool)
    area_cm2 = 4 * np.pi * float(np.mean(np.linalg.norm(P - SF.CENTRE, axis=1))) ** 2 / len(P) / (10 * MM) ** 2
    rad = 10 * MM; disc = np.pi * 1.0 ** 2                      # (a 10 mm disc: 1 cm radius, pi cm2)
    have = np.array([len(i) for i in cKDTree(R0).query_ball_point(P, rad)]) * hps / disc
    vtx = ok & (P[:, 2] > 0.9)                                  # the groom's scale: its vertex against LS20's vertex
    scale = float(np.median(have[vtx]) / np.median(D[vtx]))
    want = scale * D
    th = np.degrees(SF.theta(P))
    short = np.where(ok & (np.abs(th) > FRONT_DEG), np.maximum(want - have, 0.0), 0.0)
    rng = np.random.default_rng(seed)
    pick = rng.random(len(P)) < short * area_cm2 / hps
    need = int(round(INNER_SHARE / (1 - INNER_SHARE) * (~fixed).sum())) - int(pick.sum())
    if need > 0:
        w = np.where(ok & (np.abs(th) > FRONT_DEG) & ~pick, D, 0.0)
        pick[rng.choice(len(P), need, replace=False, p=w / w.sum())] = True
    rep = dict(scale_of_LS20=round(scale, 3), new_roots=int(pick.sum()), to_share=max(need, 0),
               shortfall_hairs=round(float((short * area_cm2).sum())), have_vertex=round(float(np.median(have[vtx])), 1))
    return P[pick], rep


def paths(surf, R, cnt, pos, fixed, seed=32):
    """Each inner root follows the top-layer hair that passes over it, lowered by its place in the stacking."""
    from scipy.spatial import cKDTree
    import wavy_flow as WF
    rng = np.random.default_rng(seed)
    st = np.r_[0, np.cumsum(cnt)[:-1]]; sid = np.repeat(np.arange(len(cnt)), cnt)
    rz = pos[st, 2]
    h, U = heights(surf, pos)
    head = pos[:, 2] > NECK_Z
    rs_root = np.linalg.norm(R - SF.CENTRE, axis=1)
    UR = (R - SF.CENTRE) / rs_root[:, None]
    tree = cKDTree(U[head]); hidx = np.where(head)[0]
    # the top layer's floor: the UNDER_Q height of the top layer at each place (by direction from the skull's centre)
    allt = cKDTree(U); sub = np.arange(0, len(pos), 7)
    floor_s = np.array([np.quantile(h[j], UNDER_Q) if len(j) > 8 else h[i]
                        for i, j in zip(sub, allt.query_ball_point(U[sub], 0.06))])
    near = cKDTree(U[sub]).query(U)[1]; floor = floor_s[near]
    out, lam_all, miss = [], [], 0
    for i, (r0, u0) in enumerate(zip(R, UR)):
        found = None
        for pm in PASS_MM:
            cand = hidx[tree.query_ball_point(u0, pm * MM / rs_root[i])]
            cand = cand[rz[sid[cand]] > r0[2] + 5 * MM]          # (rooted above it: it falls over this root)
            if len(cand):
                found = cand; break
        if found is None:
            miss += 1; continue
        # the hair over it: one of the strands passing, at its point nearest the root's direction
        ss = np.unique(sid[found]); s = ss[rng.integers(len(ss))]
        own = found[sid[found] == s]; j = own[np.argmin(np.linalg.norm(U[own] - u0, axis=1))]
        end = st[s] + cnt[s]
        lam = np.clip((r0[2] - SF.NAPE_Z) / max(rz[s] - SF.NAPE_Z, 1e-6), *LAMBDA_CLIP)
        q = pos[j:end].copy()
        hj = h[j:end]; Uj = U[j:end]
        tgt = lam * np.minimum(np.maximum(hj, 0), np.maximum(floor[j:end], 0))   # under the top layer's floor
        d = (tgt - hj)[:, None] * Uj                                # lowered toward the skin along the radius
        below = q[:, 2] <= NECK_Z
        if below.any():
            k = np.argmax(below)
            hold = d[k - 1] if k > 0 else d[0]
            hold = hold * np.array([1.0, 1.0, 0.0])                # (held across, not up or down)
            d[k:] = hold
        q = q + d
        for _ in range(3):                                          # (no kink where the hold starts)
            q[1:-1] = 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:]
        p = np.r_[r0[None], q]
        p = WF.resample(p, SEG_MM * MM)
        L = len(p); keep = int(round(L * (1 - CUT_JIT * rng.random())))
        p = p[:max(keep, 4)]
        out.append(p); lam_all.append(float(lam))
    rep = dict(inner=len(out), no_hair_over=miss, lambda_p10_50_90=[round(float(v), 2) for v in np.percentile(lam_all, [10, 50, 90])])
    return out, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('asset'); ap.add_argument('out'); ap.add_argument('--lift-dir', required=True)
    ap.add_argument('--gauge-only', action='store_true')
    a = ap.parse_args()
    head = os.path.join(a.lift_dir, 'warden-head.json.gz')
    import ponytail_flow as PF, front_locks as FL, part_lift as PL
    PF.HEAD = head; PF.CACHE = os.path.join(a.lift_dir, 'field'); FL.install(); PL.install()
    B = PF.build(head); F = B['F']
    surf = SF.Surface(SF.load_head(head))
    A = json.load(open(a.asset)); S = A['strands']; hps = S['hairs_per_strand']
    cnt, pos = decode(A)
    g0 = gauge(surf, F, cnt, pos, hps)
    print('before', json.dumps(g0))
    if a.gauge_only:
        return
    cache = os.path.join(os.path.dirname(os.path.abspath(a.out)), 'stages')
    akey = SC.arr_key(cnt, pos)
    code = SC.src_key(open(__file__).read())
    fixed = np.zeros(len(cnt), bool)
    if 'nocover' in S:
        fixed = np.frombuffer(base64.b64decode(S['nocover']), np.uint8).astype(bool)
    R, rr = SC.cached(cache, 'inner-roots', (akey, code), lambda: roots(F, cnt, pos, hps, fixed))
    ps, pr = SC.cached(cache, 'inner-paths', (akey, code, SC.arr_key(R)), lambda: paths(surf, R, cnt, pos, fixed))
    print('roots', rr, 'paths', pr)
    # append: the inner strands carry the baked channels of the hair over them at the nearest point (the creator's
    # bake is not redone here; the page's own depth shade darkens them by depth). DRAFT for the page
    from scipy.spatial import cKDTree
    Pc = np.concatenate(ps); ci = np.array([len(p) for p in ps])
    nn = cKDTree(pos).query(Pc)[1]
    q = S['q']; b = lambda k: base64.b64decode(S[k])
    enc = lambda arr, dt: base64.b64encode(np.ascontiguousarray(arr, dtype=dt).tobytes()).decode()
    per_point = {'ao': ('u1', 1), 'iso': ('u1', 1), 'light': ('u1', 4), 'out': ('i1', 3), 'ids': None}
    for k, spec in per_point.items():
        if k not in S or spec is None:
            continue
        dt, w = spec; old = np.frombuffer(b(k), dt).reshape(-1, w)
        S[k] = enc(np.r_[old, old[nn]], dt)
    if 'ids' in S:
        ids = np.frombuffer(b('ids'), 'u1').reshape(-1, 2)
        src = np.repeat(np.arange(len(cnt)), cnt)[nn[np.r_[0, np.cumsum(ci)[:-1]]]]
        S['ids'] = enc(np.r_[ids, ids[src]], 'u1')
    if 'dye' in S:
        S['dye'] = enc(np.r_[np.frombuffer(b('dye'), 'u1'), np.full(len(Pc), 128)], 'u1')
    if 'nocover' in S:
        S['nocover'] = enc(np.r_[np.frombuffer(b('nocover'), 'u1'), np.zeros(len(ps))], 'u1')
    S['tier'] = enc(np.r_[np.zeros(len(cnt)), np.ones(len(ps))], 'u1')
    S['counts'] = enc(np.r_[cnt, ci], '<u2'); S['pos'] = enc(np.round(np.r_[pos, Pc] / q), '<i2')
    S['n'] = int(len(cnt) + len(ps))
    A['source'] = dict(A.get('source', {}), inner_layer='tools/hair/inner_layer.py', inner_from=os.path.abspath(a.asset))
    json.dump(A, open(a.out, 'w'), separators=(',', ':'))
    cnt2, pos2 = decode(A)
    g1 = gauge(surf, F, cnt2, pos2, hps, np.r_[np.zeros(len(cnt), int), np.ones(len(ps), int)])
    print('after', json.dumps(g1))
    json.dump(dict(before=g0, after=g1, roots=rr, paths=pr), open(os.path.splitext(a.out)[0] + '-gauge.json', 'w'), indent=1)
    print(a.out, os.path.getsize(a.out) // 1024, 'KB', SC.report())


if __name__ == '__main__':
    main()
