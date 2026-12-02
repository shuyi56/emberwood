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


# The band on the head (John, 2026-12-02: "Look at the join it's messed up"). Measured on the build before this: the
# band's centre stood 28.8 mm off the skin (the old ponytail's band sat on its funnel's neck, in the air), so the hair
# left the skull 28 mm short of it, crossed to it as a cone and turned 52 degrees at one node. A band sits against the
# head: its disc, square to the tail's axis, as near the skin as its rim clears it by SEAT_GAP_MM.
SEAT_GAP_MM = 2.0
# and the hair turns into the tail in a curve under the band, not at a node: from FILLET_MM[0] before the band's plane
# to FILLET_MM[1] past it, through its own place in the band (two cubic Hermite pieces, direction-continuous)
FILLET_MM = (12.0, 16.0)


def seat_band(B, head, cache, c, t, r):
    """The band's centre moved along the tail's axis toward the head until its rim is SEAT_GAP_MM off the skin."""
    import gzip
    import loose_hang as LH
    import root_solve as RS
    t = PF.unit(t)
    surf = B['surf']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    sdf = LH.body_sdf(surf, body, cache, SC.arr_key(surf.u, surf.r))
    e1 = np.array([1.0, 0.0, 0.0]); e2 = np.cross(t, e1)
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rim = r * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)
    best = c
    for s_ in np.arange(0.0, 60.0, 0.5):
        cc = c - t * s_ * MM
        d = RS.HR._sample(sdf, cc + rim)[0].min() / MM
        if d < SEAT_GAP_MM:
            break
        best = cc
    d0 = RS.HR._sample(sdf, c[None])[0][0] / MM; d1 = RS.HR._sample(sdf, best[None])[0][0] / MM
    print('band seated: centre %.1f mm off the skin (was %.1f), moved %.1f mm along the tail axis' % (d1, d0, np.linalg.norm(best - c) / MM), file=sys.stderr)
    return best


def _hermite(p0, m0, p1, m1, k):
    u = np.linspace(0, 1, k)[:, None]
    return (2 * u ** 3 - 3 * u ** 2 + 1) * p0 + (u ** 3 - 2 * u ** 2 + u) * m0 + (-2 * u ** 3 + 3 * u ** 2) * p1 + (u ** 3 - u ** 2) * m1


def fillet(head_p, tail_p):
    """head_p ends at the band's plane where tail_p starts. Returns (head part, tail part) with the turn rounded."""
    sa = np.r_[0, np.cumsum(np.linalg.norm(np.diff(head_p[::-1], axis=0), axis=1))]      # back from the band
    sb = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tail_p, axis=0), axis=1))]
    ia = min(int(np.searchsorted(sa, FILLET_MM[0] * MM)), len(head_p) - 2)
    ib = min(int(np.searchsorted(sb, FILLET_MM[1] * MM)), len(tail_p) - 2)
    if ia < 1 or ib < 1:
        return head_p, tail_p
    A = head_p[len(head_p) - 1 - ia]; X = tail_p[0]; Bp = tail_p[ib]
    dA = PF.unit(head_p[len(head_p) - ia] - head_p[len(head_p) - 2 - ia]) if ia + 2 <= len(head_p) - 1 else PF.unit(X - A)
    dB = PF.unit(tail_p[ib + 1] - tail_p[ib - 1])
    la, lb = np.linalg.norm(X - A), np.linalg.norm(Bp - X)
    m = PF.unit(PF.unit(X - A) + PF.unit(Bp - X))
    h1 = _hermite(A, dA * la, X, m * la, ia + 1)
    h2 = _hermite(X, m * lb, Bp, dB * lb, ib + 1)
    return np.r_[head_p[:len(head_p) - 1 - ia], h1], np.r_[h2, tail_p[ib + 1:]]


VIEWS_CLAY = (90, 135, 180)


def clay(B, head, ps, out_dir, name, size=600):
    """Clay views of strands (mannequin renderer): side, back 3/4 and back, whole and close on the band."""
    import gzip
    from PIL import Image
    import render as RD
    import ponytail_render as PR
    paths = np.array([PR.resample(p) for p in ps])
    RD.HEAD_CLOUD = SF.load_head(head)
    RD.SCALP_F = B['F']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    orig = PL.with_depth(RD, B['surf'])
    H = np.ones(len(paths)) * 5.0
    rows = []
    for box in ((-0.9, 0.9, -0.3, 1.2), (-0.75, 0.75, 0.3, 1.2)):
        row = []
        for az in VIEWS_CLAY:
            cv = RD.Canvas(size, az, box)
            PL.DEPTH['px'] = cv.px
            bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
            row.append((RD.to_srgb(RD.render_hair(cv, paths, 'full', bg, zb, H)) * 255).astype(np.uint8))
        rows.append(np.concatenate(row, 1))
    RD.shade = orig
    w = min(r_.shape[1] for r_ in rows)
    os.makedirs(out_dir, exist_ok=True)
    Image.fromarray(np.concatenate([r_[:, :w] for r_ in rows], 0)).save(os.path.join(out_dir, name + '.png'))


def read_asset(f):
    """A creator strand asset's points, strand counts, ids, "out" per point and tie."""
    import base64
    A = json.load(open(f)); st = A['strands']
    dec = lambda k, dt: np.frombuffer(base64.b64decode(st[k]), dt)
    return dict(P=dec('pos', '<i2').reshape(-1, 3) * st['q'], counts=dec('counts', '<u2').astype(int),
                ids=dec('ids', 'u1').reshape(-1, 2), out=dec('out', 'i1').reshape(-1, 3) / 127.0, tie=A['tie'])


GRAFT_LATERAL = 1.5     # a strand of the existing ponytail is in its tail where it crosses the band's plane within this
GRAFT_MIN_MM = 20.0     # many band radii of the axis, and runs on at least this far


# The wrap (every guide: "take a small section from underneath and wrap it around the base", pinned; "about half an
# inch in width", TRESemme): a ribbon of hair from under the tail wound round the band and tucked under. WRAP_TURNS
# turns at WRAP_PITCH_MM a turn, flattened to WRAP_FLAT_MM across, just outside the band's hair
WRAP_STRANDS = 0
WRAP_HAIRS = 1200           # a half-inch section's hairs (a scalp's ~2 hairs per mm2 over about 12 x 50 mm), DRAFT
WRAP_TURNS = 2.5
WRAP_PITCH_MM = 3.0
WRAP_FLAT_MM = 7.0
WRAP_OFF_MM = 1.2           # off the band's hair


def wrap_strands(c, t, r):
    """The wrap's strands round the band at c (axis t, the hair there of radius r). Returns a list of [M, 3] and each
    point's "out" (radial)."""
    import stage_cache as SC
    e1 = np.array([1.0, 0.0, 0.0]); e1 = e1 - (e1 @ t) * t; e1 /= np.linalg.norm(e1); e2 = np.cross(t, e1)
    keys = np.arange(WRAP_STRANDS)
    u = SC.unit_hash(keys, 31) - 0.5                      # across the ribbon
    v = SC.unit_hash(keys, 37)                            # how far into the ribbon's thickness
    ps, outs = [], []
    for k in range(WRAP_STRANDS):
        th = np.linspace(0, 2 * np.pi * WRAP_TURNS, int(40 * WRAP_TURNS)) - np.pi / 2       # (from under the tail)
        ax = (th + np.pi / 2) / (2 * np.pi) * WRAP_PITCH_MM * MM + u[k] * WRAP_FLAT_MM * MM - 0.5 * WRAP_TURNS * WRAP_PITCH_MM * MM
        rr = r + (WRAP_OFF_MM + 0.8 * v[k] + 0.4 * (th + np.pi / 2) / (2 * np.pi)) * MM   # (each turn over the last)
        rad = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
        ps.append(c + ax[:, None] * t + rr[:, None] * rad)
        outs.append(rad)
    return ps, outs


# The kick out of the band (John's photo, 2026-12-02: the tail leaves the band outward before it falls). The old tail
# was solved from a band 27 mm out in the air; hung from the seated band it fell straight down the back of the head.
# The whole tail is moved off the head as one bundle: at each station along it, by what its inner hairs (10th
# percentile) lack of KICK_MM clearance, eased in over KICK_OVER_MM from the band, the same shift for every hair there.
KICK_MM = 25.0
KICK_OVER_MM = 45.0
KICK_STATION_MM = 5.0


def kick_out(out_ps, osrc, sdf, HR):
    from scipy import ndimage
    tails = [(q, np.where(sr >= 0)[0][0]) for q, sr in enumerate(osrc) if (sr >= 0).any() and sr.max() < 10 ** 9]
    P = np.concatenate([out_ps[q][j:] for q, j in tails])
    arc = np.concatenate([np.r_[0, np.cumsum(np.linalg.norm(np.diff(out_ps[q][j:], axis=0), axis=1))] for q, j in tails]) / MM
    d, g = HR._sample(sdf, P)
    d = d / MM
    g[:, 2] = 0                                                      # (level: out from the head, not up)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    st = (arc / KICK_STATION_MM).astype(int); n_st = st.max() + 1
    off = np.zeros((n_st, 3))
    for k in range(n_st):
        m = st == k
        if m.sum() < 20:
            continue
        want = KICK_MM * PF.sm(0.0, KICK_OVER_MM, (k + 0.5) * KICK_STATION_MM)
        need = max(0.0, want - np.percentile(d[m], 10))
        off[k] = need * PF.unit(g[m].mean(0))
    off = ndimage.gaussian_filter1d(off, 2.0, axis=0, mode='nearest')
    P2 = P + off[st] * MM
    d2 = HR._sample(sdf, P2)[0] / MM
    rep = dict(tail_points=int(len(P)), inside_before=int((d < 0).sum()), inside_after=int((d2 < 0).sum()),
               nearest_mm_before=round(float(d.min()), 1), nearest_mm_after=round(float(d2.min()), 1),
               shift_mm_max=round(float(np.linalg.norm(off, axis=1).max()), 1),
               off_skin_mm_at_50_100_150=[round(float(np.median(d2[(arc > a_ - 5) & (arc < a_ + 5)])), 1) for a_ in (50, 100, 150)])
    print('kick', rep, file=sys.stderr)
    i0 = 0
    for q, j in tails:
        n_ = len(out_ps[q]) - j
        out_ps[q] = np.r_[out_ps[q][:j], P2[i0:i0 + n_]]
        i0 += n_
    return out_ps, rep


def graft_tail(ps, tied, old, sdf=None, HR=None):
    """Each tied strand's own way from its root to the tie (the new roots, pulled), then the existing ponytail's solved
    tail from the tie on: the tail of the strand of that ponytail that crosses the band's plane nearest the same place
    in the band (both as a share of their band's radius), moved to start where this strand crosses the plane. Returns
    the new strands, per point the source strand's index (-1: not grafted) and its "out", and per strand its
    lock tone (-1: none)."""
    from scipy.spatial import cKDTree
    c = np.asarray(old['tie']['c'], float); t = PF.unit(np.asarray(old['tie']['t'], float)); r = float(old['tie']['r'])
    cn = np.asarray(old.get('tie_new', c), float)                    # (the new hair's band, if it was moved)
    e1 = np.array([1.0, 0.0, 0.0]); e2 = np.cross(t, e1)
    cut = np.r_[0, np.cumsum(old['counts'])]
    ab, src = [], []
    for k in range(len(old['counts'])):
        Q = old['P'][cut[k]:cut[k + 1]]
        h = (Q - c) @ t
        i = np.where((h[:-1] < 0) & (h[1:] >= 0))[0]
        if not len(i):
            continue
        i = i[0] + 1
        lat = Q[i] - c - h[i] * t
        if np.linalg.norm(lat) > GRAFT_LATERAL * r or np.linalg.norm(np.diff(Q[i:], axis=0), axis=1).sum() < GRAFT_MIN_MM * MM:
            continue
        ab.append([lat @ e1 / r, lat @ e2 / r]); src.append((k, i))
    ab = np.array(ab)
    tree = cKDTree(ab)
    # the new strands' crossings, as a share of their own spread in the plane (the new band's radius is the hair's)
    new = []
    for q, p in enumerate(ps):
        if not tied[q]:
            new.append(None); continue
        h = (p - cn) @ t
        i = np.where((h[:-1] < 0) & (h[1:] >= 0))[0]
        new.append(None if not len(i) else (i[0] + 1, p[i[0] + 1] - cn - h[i[0] + 1] * t))
    lat = np.array([[v[1] @ e1, v[1] @ e2] for v in new if v is not None])
    rn = np.percentile(np.linalg.norm(lat, axis=1), 95)
    out_ps, osrc, oout, oclump = [], [], [], []
    for q, p in enumerate(ps):
        if new[q] is None:
            out_ps.append(p); osrc.append(np.full(len(p), -1)); oout.append(np.zeros((len(p), 3))); oclump.append(-1)
            continue
        i, v = new[q]
        k, j = src[tree.query([v @ e1 / rn, v @ e2 / rn])[1]]
        Q = old['P'][cut[k]:cut[k + 1]]
        tail = Q[j:] - Q[j] + p[i]
        hp, tp = fillet(p[:i + 1], tail)
        np_ = np.r_[hp[:-1], tp]
        out_ps.append(np_)
        i = len(hp) - 1
        osrc.append(np.r_[np.full(i, -1), np.full(len(tp), k)])
        oo = old['out'][cut[k] + j:cut[k + 1]]
        oout.append(np.r_[np.zeros((i, 3)), oo[np.minimum(np.arange(len(tp)), len(oo) - 1)]])
        oclump.append(int(old['ids'][k, 1]))
    print('graft: %d of the old strands in its tail, %d new strands grafted, band radius old %.1f mm, new spread %.1f mm'
          % (len(src), sum(v is not None for v in new), r / MM, rn / MM), file=sys.stderr)
    if sdf is not None:
        out_ps, _ = kick_out(out_ps, osrc, sdf, HR)
    wp, wo = wrap_strands(cn, t, max(r, rn)) if WRAP_STRANDS else ([], [])                          # (over the band and its hair: at the new spread
                                                                       #  alone the wrap lay inside the band, hidden)
    out_ps += wp
    osrc += [np.full(len(p), 10 ** 9) for p in wp]
    oout += wo
    oclump += [250] * len(wp)                                          # (one tone: the wrap is one section)
    return out_ps, dict(src=np.concatenate(osrc), out=np.concatenate(oout), clump=np.array(oclump))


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
    old = None
    if '--tail-from' in a:                                          # the existing ponytail: its tie, and its solved tail
        old = read_asset(a[a.index('--tail-from') + 1])
        c0 = np.asarray(old['tie']['c'], float)
        if '--tie-raise-mm' in a:                                   # the band moved up the back of the skull toward the
            v = c0 - SF.CENTRE                                      # crown, round the skull's centre (its tail keeps its
            ang = float(a[a.index('--tie-raise-mm') + 1]) * MM / np.hypot(v[1], v[2])     # direction, moved with it)
            r_, phi = np.hypot(v[1], v[2]), np.arctan2(v[2], v[1]) + ang
            c0 = SF.CENTRE + np.array([v[0], r_ * np.cos(phi), r_ * np.sin(phi)])
            print('tie raised to z %.3f (from %.3f)' % (c0[2], old['tie']['c'][2]), file=sys.stderr)
        if '--tie-seat' in a:
            c0 = seat_band(B, head, cache, c0, np.asarray(old['tie']['t'], float), float(old['tie']['r']))
        old['tie_new'] = c0
        PS.TIE = dict(c=c0, t=old['tie']['t'])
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
    graft = None
    if old is not None:
        ps, graft = SC.cached(cache, 'pullgraft', (SC.arr_key(*ps), SC.arr_key(old['P'], old['counts'], old['tie_new']), SC.src_key(inspect.getsource(graft_tail) + inspect.getsource(wrap_strands) + inspect.getsource(fillet) + inspect.getsource(kick_out)), FILLET_MM, KICK_MM, KICK_OVER_MM, WRAP_STRANDS, WRAP_TURNS, WRAP_PITCH_MM, WRAP_FLAT_MM, WRAP_OFF_MM),
                              lambda: graft_tail(ps, basin[keep] == 0, old, R['sdf'], R['HR']), keep=2)
        nw = len(ps) - len(keep)                                    # (the wrap's strands: tied hair of the nape's)
        if nw > 0:
            keep = np.r_[keep, np.full(nw, tied[np.argmin(B['P'][tied, 2])])]
            hk = np.r_[hk, np.full(nw, WRAP_HAIRS / nw)]
    if '--clay' in a:                                               # a step's look in clay, then stop (John: "go step by step")
        cd_ = a[a.index('--clay') + 1]
        cut_mm = float(a[a.index('--clay-tail-mm') + 1]) if '--clay-tail-mm' in a else None
        sel = np.ones(len(ps), bool) if '--clay-locks' in a else (basin[keep] == 0)
        if '--clay-locks' in a:
            globals()['VIEWS_CLAY'] = (0, 45, 90)
        qs = [p for q_, p in enumerate(ps) if sel[q_]]
        if cut_mm is not None and graft is not None:
            off = np.r_[0, np.cumsum([len(p) for p in ps])]
            qs = []
            for q_, p in enumerate(ps):
                if not sel[q_]:
                    continue
                src_ = graft['src'][off[q_]:off[q_ + 1]]
                j0 = np.where(src_ >= 0)[0]
                if len(j0):
                    sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[j0[0]:], axis=0), axis=1))]
                    p = p[:j0[0] + int(np.searchsorted(sl, cut_mm * MM)) + 1]
                qs.append(p)
        clay(B, head, qs, cd_, a[a.index('--clay-name') + 1] if '--clay-name' in a else 'clay')
        print('clay written', cd_)
        return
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
    if graft is not None:
        # the grafted tail keeps the existing ponytail's own "out" (round each tail lock) and its lock tone, and the band
        # is that ponytail's
        on = graft['src'] >= 0
        outv = outv.copy(); outv[on] = graft['out'][on]
        wt = np.where(on, 1.0, wt)
        ids = ids.copy(); tl = graft['clump'] >= 0
        ids[tl, 1] = graft['clump'][tl]
        tie = dict(old['tie']); tie['c'] = [float(x) for x in old['tie_new']]
        if WRAP_STRANDS:
            tie['r'] = 0.8 * float(old['tie']['r'])                # (the band under the wrap)
    rep = dict(lods=[], guides=int(len(R['gid'])), tie=tie,
               cap=dict(pos=CA.b64(V, '<f4'), idx=CA.b64(Fc, '<u4'), flow=CA.b64(flow, '<f4')),
               strands=dict(n=int(len(ps)), counts=CA.b64(counts, '<u2'), pos=CA.b64(np.round(P / q), '<i2'), q=q,
                            hairs_per_strand=round(share, 2), ao=CA.b64(np.round(sao * 255), 'u1'), ids=CA.b64(ids, 'u1'),
                            light=CA.b64(np.round(np.clip(occ, 0, 1) * 255), 'u1'), light_order='key,rim,fill,ambient',
                            out=CA.b64(np.round(outv * 127), 'i1'),
                            iso=CA.b64(np.round(AT['iso'] * 255), 'u1'),
                            nocover=CA.b64((basin[keep] == 1).astype('u1'), 'u1'), noshadow=CA.b64((basin[keep] == 1).astype('u1'), 'u1'),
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
                           lock_tone=0.05, strand_twist=0.15, kk_gain=2.0,
                           light_gain=[1.0, 1.0, 2.6], sleek_glint=1.0)
    json.dump(rep, open(out, 'w'))
    print(out, os.path.getsize(out) // 1024, 'KB', len(ps), 'strands, %.1f hairs each' % share)


if __name__ == '__main__':
    main()
