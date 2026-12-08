"""The ponytail field's hair with these bangs, as a Face Creator groom asset (the hair fidelity mode's "strands"):
creator_asset.py's format, with the strands taken from the ponytail renderer's fibres (bangs_render.py's lines: the
bangs and their joined side hair) instead of a guide groom. There are no cards yet, so the asset's LOD list is empty
and the page offers only the strands for it.

    python3 tools/hair/bangs_creator_asset.py HEAD.json.gz BANGS_DIR OUT.json --field-cache CACHE [--strands 14000]
    python3 tools/face-creator/apply-hair-fidelity.py IN.html OUT.html ponytail=OUT.json

--root-solve: the roots solved in 3D (root_solve.py), between --volume and --funnel. --cache DIR: every stage after the
fibres is cached on its own inputs (stage_cache.py); a repeat run reads them from disk. --root-debug FILE: the root
solve's strands and its gauges, for the overlays.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ponytail_flow as PF
import ponytail_render as PR
import bangs_flow as BF
import creator_asset as CA
import cards as CD
import strand_iso as SI
import stage_cache as SC


TIE_FROM_MM = 20.0          # the tie is looked for past the hand-over from the head's hair (r90 peaks at 20 mm)
TIE_SEARCH_MM = 80.0        # and this far along the tail from the bundle's start


TAIL_LOCKS = 36             # DRAFT: locks the tail's hair gathers into
TAIL_STATION_MM = 150.0     # where along the tail a hair's lock is read off
TAIL_CLUMP = 0.15           # DRAFT: how far a hair is drawn to its lock's middle (XGen Clumping modifier's Clump amount)
TAIL_CLUMP_OVER_MM = (20.0, 110.0)      # DRAFT: the locks form over this run past the tie
TAIL_ROD_FROM_MM = 30.0     # the locks are free rods from here along the tail (just past the tie, 27 mm)
TAIL_LOCK_PACKING = 0.1     # DRAFT: a loose lock's packing, for its radius (lock contact keeps locks this thick apart)
TAIL_RIBBON = 0.5           # DRAFT: a lock is a ribbon, this thick against its width
TAIL_ROLL_MM = 300.0        # DRAFT: the ribbon rolls once round in this length
TAIL_TIP_CLUMP = 0.15       # DRAFT: toward its end a lock draws in to a point (TAIL_CLUMP at its start)
TAIL_SUBLOCKS = 3           # DRAFT: a lock parts into this many sub-locks as it falls (a river's distributaries)
TAIL_SUB_SPREAD = 1.4       # DRAFT: a sub-lock's middle stands this much farther from its lock's line at the tip
TAIL_HAIR_SPREAD = 0.7      # DRAFT: and a hair this much farther from its sub-lock's middle. Both grow as ds/dt = k(t) s, k
                            # rising smoothly from 0 at the tie: a lock is a clump of hairs, not a rod, so it opens as it
                            # falls, every hair keeping its place in the order across the lock (no crossings)
TAIL_SPREAD_FROM = 0.12     # the share of a lock's length where the opening starts
TAIL_JOIN_MM = 45.0         # a hair passes from the tail's field line to its lock's rod over this length, eased with a
                            # quintic (zero slope and curvature change at both ends: the line stays G2 across the join)
FRINGE_EASE_REACH_MM = 80.0 # DRAFT: a fringe hair's highest point is looked for within this run from its root
FRINGE_EASE_MIN_MM = 6.0    # DRAFT: hairs that never stand this far off the head are left alone
CAP_LIFT_MM = 0.4           # the scalp cap this far over the skin (cards.py's default is 1.0: hair lying closer than that,
                            # as it does at its roots along the fringe join, was buried and the bare cap showed as a band)
JOIN_REAR_COS = 0.6         # the zigzag acts only where the other set's nearest root lies within about 53 degrees of straight behind (or in front)
JOIN_ZIG_MM = 16.0          # DRAFT: the zigzag reaches this far to each side of the line between the two root sets
JOIN_ZIG_SHARE = 0.5        # DRAFT: the share of root cells that cross over right at the line, falling to none at JOIN_ZIG_MM
JOIN_CELL_MM = 5.0          # DRAFT: a zigzag tooth's width
JOIN_MERGE_MM = 45.0        # DRAFT: a taken hair joins its fringe hair's path over this run
JOIN_DENSITY = 4.0          # DRAFT: at the join the swept-back hair is drawn this many times as dense as elsewhere
JOIN_BLEND_MM = (8.0, 60.0) # DRAFT: all of that within the first distance of the fringe's roots, none past the second
TAIL_TIE_SQUEEZE = 0.45     # DRAFT: under the band a lock is pressed to this share of its free radius (the tie's packing)
TAIL_LOCK_MIN = 0.1         # a lock under this share of the median lock's strands joins its nearest neighbour (wavy_flow, PR #99, used a
                            # quarter; here a quarter merged 11 of 35 locks and narrowed the tail at a third of its length from
                            # 124 to 86 mm, already a fifth under the photo. A tenth takes only the slivers)
TAIL_LOCK_REPORT = {}
TAIL_LOCK_ROUND = 0.8       # DRAFT: how much a tail hair's "out" is its lock's own (each lock lit as a round bundle)


def tail_locks(P, sid, n_strands, FF, hairs, shell=None, seed=9):
    """A tail hangs in locks, not as one rope. Each strand joins the lock (of TAIL_LOCKS, uneven: nearest of random
    centres in the tail's section) it lies in at TAIL_STATION_MM. Each lock is then solved in 3D as an elastic rod
    hanging from the tie (tools/solvers/hair/tail_lock_rods.py: bending, natural curl, gravity, contact with the other
    locks and the head), and its hairs ride it: a hair keeps its place across its lock, in the rod's own frame, as a
    flat ribbon (RIBBON) that rolls (ROLL_MM a turn) and draws in toward the tip. Returns the moved points, each
    strand's lock (-1: none), each point's unit "out" on the tail (0 off it) and the solver's report."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solvers', 'hair'))
    import tail_lock_rods as TR
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    mm = BF.MM
    cl, sc = np.asarray(FF['cl']), np.asarray(FF['s'], float)
    tg = np.gradient(cl, axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
    e1 = np.asarray(FF['e1'], float); e1 = e1 - (e1 * tg).sum(1, keepdims=True) * tg
    e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12); e2 = np.cross(tg, e1)
    jn = cKDTree(cl).query(P)[1]
    v = P - cl[jn]
    a, b = (v * e1[jn]).sum(1), (v * e2[jn]).sum(1)
    scm = np.abs(sc - sc[0]) * (1.0 if sc.max() > 5 else 1 / mm)
    sj = scm[jn]
    Rj = np.asarray(FF['R'], float)[jn] * mm
    on = (np.hypot(a, b) < Rj + 10 * mm) & (sj > 1.0)
    d = np.where(on, np.abs(sj - TAIL_STATION_MM), 1e9)
    order = np.lexsort((d, sid)); first = order[np.r_[True, sid[order][1:] != sid[order][:-1]]]
    ok = d[first] < 15.0
    sa, sb = a[first], b[first]
    rad = np.percentile(np.hypot(sa[ok], sb[ok]), 97)
    th, rr = rng.random(TAIL_LOCKS) * 2 * np.pi, rad * np.sqrt(rng.random(TAIL_LOCKS))
    lock = np.full(n_strands, -1)
    lock[sid[first][ok]] = cKDTree(np.c_[rr * np.cos(th), rr * np.sin(th)]).query(np.c_[sa[ok], sb[ok]])[1]
    # (a lock under a quarter of the usual size joins its nearest neighbour: the wavy hair's dangling lock was a lock of
    # 13 fibres on a rod of its own, PR #99. Random centres can leave a sliver between two others the same way)
    cnt = np.bincount(lock[lock >= 0], minlength=TAIL_LOCKS)
    small = np.where((cnt > 0) & (cnt < TAIL_LOCK_MIN * np.median(cnt[cnt > 0])))[0]
    big = np.where(cnt >= TAIL_LOCK_MIN * np.median(cnt[cnt > 0]))[0]
    if len(small) and len(big):
        cen = np.c_[rr * np.cos(th), rr * np.sin(th)]
        to = big[cKDTree(cen[big]).query(cen[small])[1]]
        for sm_, to_ in zip(small, to):
            lock[lock == sm_] = to_
    TAIL_LOCK_REPORT.update(merged=int(len(small)), smallest_before=int(cnt[cnt > 0].min()))
    used, lock_c = np.unique(lock[lock >= 0], return_inverse=True)
    lock[lock >= 0] = lock_c                                           # (compact: 0..n-1)
    nl = len(used)
    lp = lock[sid]
    m = on & (lp >= 0) & (sj >= TAIL_ROD_FROM_MM)
    j0 = int(np.argmin(np.abs(scm - TAIL_ROD_FROM_MM)))
    # how far along its lock each point lies: by the hair's own length past where it enters the tail (hair does not
    # stretch; read off the centre line's stations instead, a hair's nodes landed up to half a station off along the
    # rod, which showed as a jagged line)
    seg_ = np.r_[0.0, np.linalg.norm(np.diff(P, axis=0), axis=1)] / mm
    seg_[np.r_[0, np.where(np.diff(sid) != 0)[0] + 1]] = 0.0
    arc = np.cumsum(seg_)
    idx_m = np.where(m)[0]
    firstm = np.full(n_strands, -1); firstm[sid[idx_m][::-1]] = idx_m[::-1]
    f = firstm[sid[idx_m]]
    cont = scm[jn] + ((P - cl[jn]) * tg[jn]).sum(1) / mm * np.sign(scm[-1] - scm[0])     # (the station, read continuously)
    srel = np.maximum(arc[idx_m] - arc[f] + cont[f] - TAIL_ROD_FROM_MM, 0.0)
    # each lock's middle along the old tail (per station), for a hair's place across its lock
    key = lp[m] * len(cl) + jn[m]
    uk, inv = np.unique(key, return_inverse=True)
    cnt = np.bincount(inv)
    ca, cb = np.bincount(inv, a[m]) / cnt, np.bincount(inv, b[m]) / cnt
    def along(keys, val, groups):
        """A per-(group, station) mean, eased along the stations (a mean over few hairs jumps station to station)."""
        G = np.full((groups, len(cl)), np.nan); G[keys // len(cl), keys % len(cl)] = val
        idx = np.arange(len(cl))
        for r in range(groups):
            ok = ~np.isnan(G[r])
            if ok.sum() < 2:
                G[r] = np.nan_to_num(G[r]); continue
            f = np.interp(idx, idx[ok], G[r, ok])
            for _ in range(3):
                f = np.convolve(np.pad(f, 6, mode='edge'), np.ones(13) / 13, mode='valid')
            G[r] = f
        return G[keys // len(cl), keys % len(cl)]
    ca, cb = along(uk, ca, nl), along(uk, cb, nl)
    oa, ob = a[m] - ca[inv], b[m] - cb[inv]
    # the rods' roots: each lock's middle at the tie, heading as the lock heads there
    roots = np.zeros((nl, 3)); head_to = np.zeros((nl, 3)); length = np.zeros(nl); nh = np.zeros(nl)
    hs = hairs[sid]
    smax = np.zeros(n_strands); np.maximum.at(smax, sid[idx_m], srel)
    for k in range(nl):
        mine = np.where(uk // len(cl) == k)[0]                         # (this lock's stations, in order along the tail)
        q0, q1 = mine[:6], mine[10:16]
        c0 = cl[j0] + ca[q0].mean() * e1[j0] + cb[q0].mean() * e2[j0]
        c1 = cl[j0 + 10] + ca[q1].mean() * e1[j0 + 10] + cb[q1].mean() * e2[j0 + 10]
        hd = 0.7 * tg[j0] * np.sign(tg[j0] @ (c1 - c0)) + 0.3 * (c1 - c0) / np.linalg.norm(c1 - c0)     # (mostly the tail's own heading)
        roots[k], head_to[k] = c0, hd / np.linalg.norm(hd)
        mem = np.where(lock == k)[0]
        length[k] = np.percentile(smax[mem], 98)       # (the rod runs to the lock's longest hairs: no hair runs on past it)
        nh[k] = hairs[mem].sum()
    d1 = e1[j0][None] - (head_to @ e1[j0])[:, None] * head_to; d1 /= np.linalg.norm(d1, axis=1, keepdims=True)
    frames = np.stack([d1, np.cross(head_to, d1), head_to], 2)
    lock_r = np.sqrt(nh * np.pi * 0.035 ** 2 / TAIL_LOCK_PACKING / np.pi)

    def head(pts, rd):
        if shell is None:
            return np.zeros(len(pts)), np.zeros((len(pts), 3))
        U = pts * mm - BF.SF.CENTRE
        r = np.linalg.norm(U, axis=1); U = U / np.maximum(r[:, None], 1e-12)
        return shell.radius(U) / mm + rd - r / mm, U
    out = TR.solve(roots / mm, frames, length, nh, lock_r, head=head, seed=seed, squeeze=TAIL_TIE_SQUEEZE, log=lambda t: print('  rods:', t, file=sys.stderr))
    X, Rr, rs = out['x'] * mm, out['R'], out['s']
    # the hairs ride their lock's rod
    lk = lp[m]
    seg = rs[lk, 1]                                                    # the lock's segment length, mm
    M = Rr.shape[1]
    i = np.clip((srel / seg).astype(int), 0, M - 1)
    fr = srel / seg - i                                                # (past the rod's end: on along its last segment)
    base = X[lk, i] + (fr * seg * mm)[:, None] * Rr[lk, i][:, :, 2]
    t01 = np.clip(srel / np.maximum(length[lk], 1.0), 0, 1)
    w = BF.sm(0.0, 80.0, srel) * (TAIL_CLUMP + (TAIL_TIP_CLUMP - TAIL_CLUMP) * BF.sm(0.5, 1.0, t01))
    psi = rng.random(nl)[lk] * 2 * np.pi + 2 * np.pi * srel / TAIL_ROLL_MM * BF.sm(0.0, 60.0, srel)
    flat = 1 - (1 - TAIL_RIBBON) * BF.sm(0.0, 80.0, srel)
    # the lock opens as it falls: its hairs part into sub-locks (by where a hair lies round its lock's middle), the
    # sub-locks' middles move apart, and the hairs of each spread about their own middle
    ns = np.bincount(sid[idx_m], minlength=n_strands).astype(float)
    ma = np.bincount(sid[idx_m], oa, minlength=n_strands) / np.maximum(ns, 1)
    mb = np.bincount(sid[idx_m], ob, minlength=n_strands) / np.maximum(ns, 1)
    sub_s = (((np.arctan2(mb, ma) + rng.random(nl)[np.maximum(lock, 0)] * 2 * np.pi) % (2 * np.pi)) / (2 * np.pi / TAIL_SUBLOCKS)).astype(int) % TAIL_SUBLOCKS
    sub = sub_s[sid[idx_m]]
    key2 = (lk * TAIL_SUBLOCKS + sub) * len(cl) + jn[m]
    uk2, inv2 = np.unique(key2, return_inverse=True)
    c2 = np.bincount(inv2)
    qa, qb = np.bincount(inv2, oa) / c2, np.bincount(inv2, ob) / c2
    qa, qb = along(uk2, qa, nl * TAIL_SUBLOCKS), along(uk2, qb, nl * TAIL_SUBLOCKS)
    g = BF.sm(TAIL_SPREAD_FROM, 1.0, t01)
    oa2 = qa[inv2] * (1 + TAIL_SUB_SPREAD * g) + (oa - qa[inv2]) * (1 + TAIL_HAIR_SPREAD * g)
    ob2 = qb[inv2] * (1 + TAIL_SUB_SPREAD * g) + (ob - qb[inv2]) * (1 + TAIL_HAIR_SPREAD * g)
    # (the lock's section pressed flat along its own axis at angle psi, the axis rolling along the lock)
    cu, su = np.cos(psi), np.sin(psi)
    pu, pv = oa2 * cu + ob2 * su, (-oa2 * su + ob2 * cu) * flat
    na, nb = (pu * cu - pv * su) * (1 - w), (pu * su + pv * cu) * (1 - w)
    i2 = np.clip(i + np.where(fr > 0.5, 1, -1), 0, M - 1)            # (frames eased between segments: no step in a hair's place)
    wf = np.abs(fr - 0.5)[:, None]
    D1 = Rr[lk, i][:, :, 0] * (1 - wf) + Rr[lk, i2][:, :, 0] * wf
    D2 = Rr[lk, i][:, :, 1] * (1 - wf) + Rr[lk, i2][:, :, 1] * wf
    Q = P.copy()
    rod = base + na[:, None] * D1 + nb[:, None] * D2
    kj = np.clip(srel / TAIL_JOIN_MM, 0, 1); kj = kj ** 3 * (10 - 15 * kj + 6 * kj * kj)
    Q[m] = P[m] + kj[:, None] * (rod - P[m])
    half = np.degrees(np.arctan(np.percentile(np.hypot(oa2, ob2)[t01 > 0.9], 95) / mm / np.maximum(np.median(length), 1.0)))
    print('lock opening: half angle %.1f deg at the tip (limit 7)' % half, file=sys.stderr)
    # which way is out: from the lock's own middle, and from the bundle's (the rods' mean at that length)
    bundle = X.mean(0)                                                 # (M+1, 3): rods share the segment count
    o_lock = na[:, None] * D1 + nb[:, None] * D2
    o_lock /= np.maximum(np.linalg.norm(o_lock, axis=1, keepdims=True), 1e-9)
    o_b = Q[m] - bundle[np.clip(i, 0, M)]
    o_b /= np.maximum(np.linalg.norm(o_b, axis=1, keepdims=True), 1e-9)
    o = TAIL_LOCK_ROUND * o_lock + (1 - TAIL_LOCK_ROUND) * o_b
    tail_out = np.zeros_like(P); tail_out[m] = o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9)
    rep = dict(out['report'], strands=int((lock >= 0).sum()), lock_radius_mm_median=round(float(np.median(lock_r)), 1),
               length_mm_median=round(float(np.median(length)), 0))
    print('tail locks', rep, file=sys.stderr)
    region = np.zeros(len(P), int); region[idx_m] = np.where(srel < TAIL_JOIN_MM, 1, 2)      # 0 head, 1 join, 2 tail
    return Q, lock, tail_out, rep, region


def kink_gauge(P, counts, region=None):
    """How sharply hair lines turn: the turn at each node between its two segments, degrees. Per region (an int per
    point, or None for all): the 99.9th percentile, the largest, and the share of nodes turning over 20 degrees.
    A smooth line at this sampling (2 to 3 mm a segment) turns a few degrees a node."""
    e = np.diff(P, axis=0); ln = np.linalg.norm(e, axis=1)
    c = (e[1:] * e[:-1]).sum(1) / np.maximum(ln[1:] * ln[:-1], 1e-18)
    turn = np.degrees(np.arccos(np.clip(c, -1, 1)))                   # at points 1..n-2
    ends = np.cumsum(counts)
    ok = np.ones(len(P), bool); ok[ends - 1] = False; ok[np.r_[0, ends[:-1]]] = False
    ok[1:-1] &= (ln[1:] > 0.2 * BF.MM) & (ln[:-1] > 0.2 * BF.MM)
    t = np.zeros(len(P)); t[1:-1] = turn
    out = {}
    for r in ([None] if region is None else np.unique(region)):
        q = t[ok if r is None else ok & (region == r)]
        if len(q):
            out['all' if r is None else int(r)] = (round(float(np.percentile(q, 99.9)), 1), round(float(q.max()), 1), round(float((q > 20).mean()), 5))
    return out


FAIR_DEG = 8.0              # a node turning more than this is faired (a smooth line here turns a few degrees a node)
FAIR_ITERS = 60


def fair(P, counts):
    """Fairing: where a hair line turns sharply at a node (where two constructions meet: the head's field and the tail,
    the tail and a lock's rod, a lift's end, a clump's start), the node and its two neighbours are drawn to the mean
    of their neighbours, again and again until no node turns more than FAIR_DEG. Roots and tips stay. Only kinked
    nodes move, so a smooth line is left exactly as it was (plain smoothing would shrink every wave)."""
    Q = P.copy()
    ends = np.cumsum(counts)
    fixed = np.zeros(len(P), bool); fixed[ends - 1] = True; fixed[np.r_[0, ends[:-1]]] = True
    moved = np.zeros(len(P), bool)
    for _ in range(FAIR_ITERS):
        e = np.diff(Q, axis=0); ln = np.linalg.norm(e, axis=1)
        c = (e[1:] * e[:-1]).sum(1) / np.maximum(ln[1:] * ln[:-1], 1e-18)
        bad = np.zeros(len(P), bool); bad[1:-1] = np.degrees(np.arccos(np.clip(c, -1, 1))) > FAIR_DEG
        bad &= ~fixed
        if not bad.any():
            break
        sel = bad.copy(); sel[1:] |= bad[:-1]; sel[:-1] |= bad[1:]; sel &= ~fixed
        k = np.where(sel)[0]
        Q[k] = 0.25 * Q[k - 1] + 0.5 * Q[k] + 0.25 * Q[k + 1]
        moved |= sel
    d = np.linalg.norm(Q - P, axis=1) / BF.MM
    return Q, dict(nodes_moved_share=round(float(moved.mean()), 4), move_mm_p99=round(float(np.percentile(d[moved], 99)) if moved.any() else 0.0, 2),
                   move_mm_max=round(float(d.max()), 2))


LOOK_CAP_FADE_MM = 3.0          # DRAFT: (the page's default is 10)
# The hair shell (John, 2026-12-01, the combed front seen from the front: "everything is wrong"). Hair combed flat is a
# closed sheet a few mm off the scalp. The page draws about one strand per 10 mm2 there, each standing for ten hairs,
# so seen along the dome each strand stood alone over the dark cap on the scalp far below, and where the strands
# pass the horizon the outline was a comb of separate strands: a brush, not a smooth head (rounds 19 to v5: tone,
# solid ribbons, surface-lying ribbons and a cap raised by a fixed 3.5 mm did not change it; the outline is at the
# crown, where the top layer is 8 to 10 mm up). So the cap is raised to lie SHELL_UNDER_MM under the combed top
# layer wherever it is, as a game's hair shell, and the page tones it as hair (look.cap_shade): it closes the sheet
# and makes the outline, and the strands lie on it as the detail. The height is the SHELL_PCT percentile of the top
# layer's points within SHELL_R_MM, smoothed over the cap, never over SHELL_MAX_MM (the funnel into the tie is the
# tail's own shape, not the cap's). DRAFT amounts.
# At SHELL_PCT 60 the strands wove in and out of the shell and showed as short dashes (round 23, each layer drawn
# alone): the shell lies at the top of the combed hair (92), so the strands on it are the few above the rest, and it
# rises from the skin over SHELL_ROOT_MM behind the hairline, where the hair's own roots show first.
# look.shell_hair: the page shades the shell as polygon hair (Scheuermann 2004, see hair-fidelity.js), its amounts
# (shell_shade, shell_ao, shell_pale, shell_spec2) set so the head's hair measures as the tail's in the same render
# (three-quarter view: head 109,57,39 against tail 118,59,38; round 25 was 107,44,25);
# look.sleek_rough: no white gloss on combed strands (it lit their far ends grey seen from the front);
# look.sleek_iso: a combed strand that lies a little apart is not lifted in tone as a loose hair is (orange wires).
SHELL_R_MM = 6.0
SHELL_PCT = 92
SHELL_UNDER_MM = 0.0
SHELL_ROOT_MM = 8.0
SHELL_EDGE_MM = 1.5
SHELL_MAX_MM = 16.0
LOOK_CAP_SHADE = 0.8
# and the shell is painted as combed hair: fine streaks (LOOK_CAP_STREAK, about LOOK_CAP_STREAK_N round the tie: 1 mm at
# the front hairline) and broad bands (LOOK_CAP_BAND, the 40 lanes), both running with the flow. Plain, it was a flat
# tan surface behind separate strands (from the front about 60 strands cross the top: they cannot close it). DRAFT.
LOOK_CAP_STREAK = 0.12
LOOK_CAP_STREAK_N = 520
LOOK_CAP_BAND = 0.12


def hair_shell(V, Fc, P, counts, tier_s, basin_s, wt, sdf):
    from scipy.spatial import cKDTree
    import root_solve as RS
    V = np.array(V, float); Fc = np.asarray(Fc, int)
    top = np.repeat((tier_s == 0) & (basin_s == 0), counts) & (wt < 0.3)
    Q = P[top]
    h, g = RS.HR._sample(sdf, Q)
    g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    tree = cKDTree(Q - g * h[:, None])                    # (each point at its foot on the skin: toward the tie the top layer
    h = h / BF.MM                                         # is 11 mm up, out of reach of a ball round the cap's vertex)
    nb = tree.query_ball_point(V, SHELL_R_MM * BF.MM)
    lift = np.array([np.percentile(h[j], SHELL_PCT) if len(j) >= 4 else 0.0 for j in nb]) - SHELL_UNDER_MM - CAP_LIFT_MM
    lift = np.clip(lift, 0.0, SHELL_MAX_MM)
    ec = {}
    for f in Fc:
        for k in range(3):
            e = (min(f[k], f[(k + 1) % 3]), max(f[k], f[(k + 1) % 3])); ec[e] = ec.get(e, 0) + 1
    rim = np.unique([v for e, c in ec.items() if c == 1 for v in e])
    # (at the hairline the hair's own roots show, but the shell stays SHELL_EDGE_MM up: from zero it lay under the
    # head's own skin for 15 mm behind the hairline, a bare pink band there seen from above, round 25)
    lift = np.maximum(lift * BF.sm(0, SHELL_ROOT_MM * BF.MM, cKDTree(V[rim]).query(V)[0]), np.minimum(lift, SHELL_EDGE_MM))
    nbr = [[] for _ in range(len(V))]
    for f in Fc:
        for k in range(3):
            nbr[f[k]].append(f[(k + 1) % 3]); nbr[f[k]].append(f[(k + 2) % 3])
    for _ in range(4):                                    # (smoothed over the cap, never raised past its own value twice)
        lift = np.array([0.5 * lift[i] + 0.5 * np.mean(lift[n]) if n else lift[i] for i, n in enumerate(nbr)])
    fn = np.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, Fc[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    c = V.mean(0)
    if ((vn * (V - c)).sum(1) < 0).mean() > 0.5:          # (normals out from the head)
        vn = -vn
    return (V + vn * (lift * BF.MM)[:, None]).astype(np.float32), dict(
        lift_mm_p10_50_90=[round(float(x), 1) for x in np.percentile(lift, [10, 50, 90])], raised_share=round(float((lift > 0.5).mean()), 2))
# Pulled-back hair at the front (John, 2026-11-30, two photos of sleek ponies: structure, not spikes, and the fuzzy inner
# layer). Each hair grows out of the scalp as a point, not a cut ribbon: drawn at full width from its root, the front
# row ended in square blocks along the hairline, the spikes (close-up, MEASURED by eye at 4x). So the ribbon widens over
# LOOK_ROOT_TAPER_MM. The inner fuzz (hair_layers.sleek) is fine single hair, drawn LOOK_MID_W of a top strand's width,
# not the mid layer's wide clumps (the page's MID_W 1.5: they lay as flat planks under the lanes). DRAFT.
LOOK_ROOT_TAPER_MM = 4.0
LOOK_MID_W = 0.5
# Combed flat, neighbouring hairs lie parallel and share one tone and one highlight: the photos' front is broad smooth
# bands with a gloss across them. The page's defaults turn each strand's normal up to 0.7 rad its own way and tone it
# +-32% its own way, right for loose hair, but on the combed front every strand then differs from its neighbour and the
# surface reads as fine noisy stripes with no band and no gloss (round 18 close-up from above). So on the head's combed
# hair (strands.sleek) the strand's own tone and twist are calmed by these shares, and its lane's tone (the comb's
# band) raised by LOOK_SLEEK_LANE. DRAFT, by eye against John's two sleek photos (2026-11-30).
LOOK_SLEEK_TONE = 0.7
LOOK_SLEEK_TWIST = 0.75
LOOK_SLEEK_LANE = 0.5


def main():
    a = sys.argv[1:]
    head, bdir, out = a[:3]
    nmax = int(a[a.index('--strands') + 1]) if '--strands' in a else 14000
    BF.reuse_field_cache(a[a.index('--field-cache') + 1])
    PF.HEAD = head
    z = np.load(os.path.join(bdir, 'bangs-lines.npz'))
    mine = {int(r): l for r, l in zip(z['roots'], z['lines'])}
    PF.bang_line = lambda B, i, k=32: mine[int(i)]
    side = {}
    if 'tie_roots' in z.files:
        side.update({int(r): l for r, l in zip(z['tie_roots'], z['tie_lines'])})
        if '--front-locks' not in a:                                  # (with front locks the temple lock is tied hair)
            side.update({int(r): l for r, l in zip(z['lock_roots'], z['lock_lines'])})
    build = PF.build
    PF.build = lambda h: (lambda B: (BF.apply_side(B, side), B)[1])(build(h))
    if '--front-locks' in a:                                          # the front to the tie, a thin lock left out each side
        import front_locks as FL
        FL.install()
    paths, hairs, basin, B = PR.fibres(head, per_root=1)
    cache = a[a.index('--cache') + 1] if '--cache' in a else None
    me = SC.file_key(os.path.abspath(__file__))

    def stage(name, fn, inputs, mods=(), keep=2):
        """One stage, cached on the arrays it is given, the flags, this file's code and its own modules' code."""
        key = (SC.arr_key(*inputs), sorted(f for f in a if f.startswith('--')), me, SC.module_key(*mods))
        return SC.cached(cache, name, key, fn, keep=keep)
    if '--join-zigzag' in a:
        # The join between the fringe and the swept-back hair was a ruled line with the hair leaving it in opposite
        # directions. A stylist hides a section line with a zigzag parting: locks from behind the line are taken
        # forward with the fringe. Here, by 5 mm root cell, swept-back roots within JOIN_ZIG_MM of the fringe's roots
        # take a nearby fringe hair's path, moved to their own root and merging into it over JOIN_MERGE_MM.
        from scipy.spatial import cKDTree
        MMj = BF.SF.MM
        rz = np.random.default_rng(17)
        r0 = paths[:, 0]
        b0 = basin.copy(); src = paths.copy()
        cell = np.floor(r0 / (JOIN_CELL_MM * MMj)).astype(np.int64)
        key = (cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) ^ (cell[:, 2] * 83492791)
        uk, inv = np.unique(key, return_inverse=True)
        u = rz.random(len(uk))[inv]
        taken = {}
        for mine_b, other_b in ((0, 1), (1, 0)):       # swept-back roots taken forward, and fringe roots taken back:
            oi = np.where(b0 == other_b)[0]            # the two directions interleave on both sides of the old line
            dj, nn = cKDTree(r0[oi]).query(r0, k=8)
            p = JOIN_ZIG_SHARE * BF.SF.sm(JOIN_ZIG_MM, 0.0, dj[:, 0] / MMj)
            vy = (r0[oi[nn[:, 0]]] - r0)[:, 1] / np.maximum(dj[:, 0], 1e-9)      # +1: the other set's nearest root lies straight behind
            rear = (vy < -JOIN_REAR_COS) if mine_b == 0 else (vy > JOIN_REAR_COS)     # (only across the rear join: at the fringe's
            take = (b0 == mine_b) & rear & ((u < p) if mine_b == 0 else (1 - u < p))  # side corners a hair taken back ran through the fringe)
            for i in np.where(take)[0]:
                j = oi[nn[i, rz.integers(0, 8)]]
                pj = src[j]; ok = ~np.isnan(pj[:, 0])
                sj = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pj[ok], axis=0), axis=1))] / MMj
                q = np.full_like(pj, np.nan)
                q[ok] = pj[ok] + (r0[i] - pj[0])[None, :] * BF.SF.sm(JOIN_MERGE_MM, 0.0, sj)[:, None]
                paths[i] = q
            basin = basin.copy(); basin[take] = other_b
            taken[other_b] = int(take.sum())
        print('join zigzag', dict(taken_forward=taken[1], taken_back=taken[0], within_mm=JOIN_ZIG_MM), file=sys.stderr)
    if '--fringe-ease' in a:
        # The fringe lay 4 to 5 mm off the head for its first 25 mm and then stepped out to its full stand-off (15 to
        # 17 mm, from the photo's 26 / 19.5 / 13 mm) within 20 mm: a crest across the fringe that catches the light. In
        # the photo the fringe rises from the head in one arc. Each fringe hair's height over the head, from its root
        # to its highest point, is raised to an ease-out arc of that same height (never lowered).
        shl = BF.Shell(B['surf']); MMe = BF.SF.MM
        ne = 0; gain = []
        for i in np.where(basin == 1)[0]:
            ok = ~np.isnan(paths[i][:, 0]); P1 = paths[i][ok]
            if len(P1) < 4:
                continue
            s1 = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P1, axis=0), axis=1))] / MMe
            U1 = P1 - BF.SF.CENTRE; r1 = np.linalg.norm(U1, axis=1); U1 = U1 / r1[:, None]
            h1 = (r1 - shl.radius(U1)) / MMe
            win = s1 <= FRINGE_EASE_REACH_MM
            kp = int(np.argmax(np.where(win, h1, -1e9)))
            if kp < 2 or h1[kp] < FRINGE_EASE_MIN_MM:
                continue
            t = np.clip(s1[:kp + 1] / s1[kp], 0, 1)
            arc = h1[0] + (h1[kp] - h1[0]) * t * (2 - t)
            up = np.maximum(arc - h1[:kp + 1], 0.0)
            P1[:kp + 1] += shl.normals(U1[:kp + 1]) * (up * MMe)[:, None]
            q = paths[i].copy(); q[ok] = P1; paths[i] = q
            ne += 1; gain.append(up.max())
        print('fringe ease', dict(hairs=ne, raised_mm_median=round(float(np.median(gain)), 1) if gain else 0, raised_mm_max=round(float(np.max(gain)), 1) if gain else 0), file=sys.stderr)
    tiltv = comb = layv = None
    if '--volume' in a:                                               # the side hair in layers off the bed (hair_volume.py)
        import hair_volume as HV
        FF0 = PF.free_fall(B)
        if '--root-solve' in a:
            HV.ROOT_MM = 0.0                                          # (the drawn root stand is replaced by the solved roots)
        paths, tiltv, comb, layv, vol = stage('volume', lambda: HV.layer(paths, basin == 0, BF.Shell(B['surf']), np.asarray(FF0['cl'])[0], float(B['r_tie']),
                                     np.asarray(FF0['tang'])[0], junction=paths[basin == 1][:, 0]), (paths, basin), (HV,))
        print('volume', vol, file=sys.stderr)
    if '--root-solve' in a:                                           # the roots solved in 3D (root_solve.py)
        import root_solve as RS
        P_root_before = paths.copy()
        Ct = np.asarray(B['C'], float)
        tail_mm = np.zeros(len(paths))
        for i, p in enumerate(paths):
            q = p[~np.isnan(p[:, 0])]
            s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            tail_mm[i] = (s_[-1] - s_[int(np.argmin(np.linalg.norm(q - Ct, axis=1)))]) / BF.SF.MM
        F_ = B['F']
        sel_r = np.ones(len(paths), bool) if '--front-locks' not in a else basin != 1    # (unbound hair is hung, below)
        paths, rrep, rdbg = RS.solve(paths, sel_r, B['surf'], F_, hairs.astype(float), tail_mm, cache=cache,
                                     head_key=SC.arr_key(B['surf'].u, B['surf'].r), tied=basin == 0)
        print('root solve', rrep, file=sys.stderr)
        if '--front-locks' in a:                                      # the unbound hair hung from its roots (root_solve.hang_free)
            start = None
            if '--loose' in a:                                        # (step 1's loose hang, loose_hang.py: the section starts as it hung)
                from scipy.spatial import cKDTree
                Lz = np.load(a[a.index('--loose') + 1])
                j = cKDTree(Lz['roots']).query(paths[:, 0])[1]
                start = np.full((len(paths), Lz['paths'].shape[1], 3), np.nan)
                for i in np.where(basin == 1)[0]:
                    start[i, :Lz['n'][j[i]]] = Lz['paths'][j[i], :Lz['n'][j[i]]]
            paths, hf = RS.hang_free(paths, basin == 1, B['surf'], F_, hairs.astype(float), FL.length_mm(paths[:, 0]),
                                     cache=cache, head_key=SC.arr_key(B['surf'].u, B['surf'].r), group=FL.piece_of(paths[:, 0]),
                                     start=start, style='--style' in a)
            print('unbound hair', hf, file=sys.stderr)
        gb = RS.gauge(P_root_before, rdbg['idx'], B['surf'], F_, rdbg['sdf'], rdbg['lam'], 'before')
        ga = RS.gauge(paths, rdbg['idx'], B['surf'], F_, rdbg['sdf'], rdbg['lam'], 'after', ref=P_root_before)
        print('root gauge before', gb, '\nroot gauge after', ga, file=sys.stderr)
        if '--root-debug' in a:
            import pickle
            pickle.dump(dict(before=P_root_before, after=paths, basin=basin, gauge=[gb, ga], **{k: v for k, v in rdbg.items() if k != 'sdf'}),
                        open(a[a.index('--root-debug') + 1], 'wb'), protocol=4)
        if '--until-roots' in a:                                       # (quick mode: the roots and their gauges only)
            print('stage times', SC.report(), file=sys.stderr)
            return
    fun_u = fun_tie = None
    if '--funnel' in a:                                               # the side hair's last stretch gathered to the tie (tie_funnel.py)
        import tie_funnel as TF
        FFf = PF.free_fall(B)
        clf, scf = np.asarray(FFf['cl']), np.asarray(FFf['s'], float)
        smf = np.abs(scf - scf[0]) * (1.0 if scf.max() > 5 else 1 / BF.MM)
        jf = int(np.argmin(np.abs(smf - 27.0)))                       # (the tie: 27 mm along the tail, as the tie search below finds)
        paths, fun_u, fu = stage('funnel', lambda: TF.funnel(paths, basin == 0, clf[jf], clf[jf + 2] - clf[jf - 2], float(B['r_tie']), BF.Shell(B['surf']), float(hairs[basin == 0].sum())), (paths, basin), (TF,))
        print('funnel', fu, file=sys.stderr)
        fun_tie = (clf[jf], (clf[jf + 2] - clf[jf - 2]) / np.linalg.norm(clf[jf + 2] - clf[jf - 2]))
    tier = None
    if '--mid-layer' in a:                                            # a mid layer of thick clumps under the loose top (hair_layers.py)
        import hair_layers as HLy
        if '--front-locks' in a and '--no-sleek' not in a:            # (pulled back: an inner fuzz layer under combed lanes)
            paths, tier, lane_, tiltv, crest_, ml = stage('sleek', lambda: HLy.sleek(paths, basin == 0, BF.Shell(B['surf']), np.asarray(FF0['cl'])[0],
                                                                      np.asarray(FF0['tang'])[0]), (paths, basin), (HLy,))
            comb = np.where(lane_ >= 0, lane_, -1)
            layv = crest_ * (layv if layv is not None else 1.0)        # (the lanes' seams darker; the lane tilt replaces the furrows')
        else:
            paths, tier, ml = stage('midlayer', lambda: HLy.mid_layer(paths), (paths,), (HLy,))
        print('mid layer', ml, file=sys.stderr)
    noise = None
    if '--trim' in a:                                                 # the fringe and the loose locks cut to a line (hair_trim.py)
        import hair_trim as HT
        fr_ = (basin == 1) & ('--bang-comb' not in a) & ('--front-locks' not in a)                  # (with --bang-comb the fringe is cut after the noise)
        paths, tr = stage('trim', lambda: HT.trim(paths, fr_, basin == 2), (paths, basin, fr_), (HT,))
        print('trim', tr, file=sys.stderr)
    if '--noise' in a:                                                # the noising round (noise_round.py)
        import noise_round as NR
        pre_ = paths
        paths, noise = stage('noise', lambda: NR.apply(paths, surf=B['surf'], scale=float(a[a.index('--noise') + 1])), (paths,), (NR,))
        if '--style' in a:                                            # (the styled front pieces keep their set: the noise's strand
            paths = np.where((basin == 1)[:, None, None], pre_, paths)   # jitter and flyaways frayed their ends, John 2026-12-01)
        print('noise', noise, file=sys.stderr)
    if '--bang-comb' in a:                                            # the bangs combed, grown to length and cut (bang_comb.py)
        import bang_comb as BC, hair_trim as HT
        g0 = BC.gauge(paths, basin == 1)
        paths, bc = stage('bangcomb', lambda: BC.comb(paths, basin == 1, B['surf'], long='--front-long' in a), (paths, basin), (BC, HT))
        print('bang comb', bc, '\n  gauge before', g0, '\n  gauge after', BC.gauge(paths, basin == 1), file=sys.stderr)
    print('fibres', paths.shape, file=sys.stderr)
    if '--dump' in a:                                                 # (the finished fibres and their basins, for the gauges)
        np.savez_compressed(a[a.index('--dump') + 1], paths=paths.astype(np.float32), basin=basin, hairs=hairs)
        if '--until-dump' in a:
            print('stage times', SC.report(), file=sys.stderr)
            return
    rng = np.random.default_rng(5)
    keep = np.arange(len(paths))
    dup = None
    if len(keep) > nmax and '--join-blend' in a:
        # The join between the fringe and the swept-back hair. The fringe's roots stand about 4.5 times as dense as
        # the swept-back hair's (measured: 1.5 against 0.33 fibres per mm2), so a uniform draw left a step in cover
        # along the join. Draw the swept-back hair denser toward the join, with copies set a little to the side,
        # so the cover falls off over JOIN_BLEND_MM instead of at a line.
        from scipy.spatial import cKDTree
        r0 = paths[:, 0]
        dj = cKDTree(r0[basin == 1]).query(r0)[0] / BF.SF.MM
        w = np.where(basin == 0, 1 + (JOIN_DENSITY - 1) * BF.SF.sm(JOIN_BLEND_MM[1], JOIN_BLEND_MM[0], dj), 1.0)
        exp = w * nmax / w.sum()
        cnt = np.floor(exp).astype(int) + (rng.random(len(exp)) < exp - np.floor(exp))
        keep = np.repeat(np.arange(len(paths)), cnt)
        dup = np.r_[False, keep[1:] == keep[:-1]]
        print('join blend', dict(strands=int(len(keep)), copies=int(dup.sum()), boosted_fibres=int((w > 1.05).sum())), file=sys.stderr)
    elif len(keep) > nmax:                             # (a share of the fibres, each standing for more hairs)
        keep = np.sort(rng.choice(keep, nmax, replace=False))
    ps = [p[~np.isnan(p[:, 0])] for p in paths[keep]]
    if dup is not None:
        for k in np.where(dup)[0]:                     # a copy: beside its fibre, in the scalp's plane at the root
            nrm = ps[k][0] - BF.SF.CENTRE; nrm /= np.linalg.norm(nrm)
            off = rng.normal(size=3); off -= (off @ nrm) * nrm
            ps[k] = ps[k] + off / np.linalg.norm(off) * rng.uniform(0.6, 1.4) * BF.SF.MM
    ok = [k for k, p in enumerate(ps) if len(p) >= 2]
    ps = [ps[k] for k in ok]
    keep = keep[ok]
    P = np.concatenate(ps)
    share = float(hairs.sum()) / len(ps)
    counts = np.array([len(p) for p in ps])
    q = 2.5 / 32767
    tlock = lock_out = None
    if '--tail-locks' in a:
        P_before = P
        sid = np.repeat(np.arange(len(ps)), counts)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solvers', 'hair'))
        import tail_lock_rods as TLR
        P, tlock, lock_out, rods, region = stage('taillocks', lambda: tail_locks(P, sid, len(ps), PF.free_fall(B), hairs[keep] * len(paths) / len(keep), BF.Shell(B['surf'])),
                                                 (P, sid, hairs[keep]), (TLR,), keep=4)
        ps = np.split(P, np.cumsum(counts)[:-1])
        P_solved = P
        P, fr_ = fair(P, counts)
        ps = np.split(P, np.cumsum(counts)[:-1])
        print('fairing', fr_, file=sys.stderr)
        print('tail lock merge', TAIL_LOCK_REPORT, file=sys.stderr)
        print('kinks {region: (99.9th pct deg, max deg, share over 20 deg)}; 0 head, 1 join, 2 tail\n  before', kink_gauge(P_before, counts, region),
              '\n  solved', kink_gauge(P_solved, counts, region), '\n  faired', kink_gauge(P, counts, region), file=sys.stderr)
    from scipy.spatial import cKDTree
    tree = cKDTree(P[::2])
    centre = np.array([0.0, 0.0, 0.0])
    cap_dir = os.path.join(os.path.dirname(os.path.abspath(out)), 'cap')
    os.makedirs(cap_dir, exist_ok=True)
    CD.scalp_cap(head, cap_dir, lift_mm=CAP_LIFT_MM)
    print('cap done', file=sys.stderr)
    V, _, Fc = CA.read_obj(os.path.join(cap_dir, 'scalp-cap.obj'))
    centre = V.mean(0) - np.array([0, 0, 0.15])
    outS = P - np.where(P[:, 2:3] < centre[2], np.array([centre[0], centre[1], 0]) + np.array([0, 0, 1]) * P[:, 2:3], centre)
    outS /= np.maximum(np.linalg.norm(outS, axis=1, keepdims=True), 1e-6)
    cs = sum(tree.query_ball_point(P + outS * d, CA.AO_R, return_length=True) for d in CA.AO_STEPS)
    sao = np.clip(np.exp(-cs / (np.median(cs) / -np.log(CA.SAO_MID))), CA.SAO_MIN, 1.0)
    hsh = lambda v: ((v.astype(np.int64) * 2654435761 + 12345) >> 7) % 251
    lock_id = basin[keep] * 7919 + keep // 40
    if comb is not None:                               # (a comb lock's hair shares its tone)
        lock_id = np.where(comb[keep] >= 0, 104729 + comb[keep], lock_id)
    clump_id = keep if tlock is None else np.where(tlock >= 0, 15485863 + tlock, keep)      # (a tail lock's hair shares its tone)
    ids = np.stack([hsh(lock_id), hsh(clump_id)], 1).astype('u1')
    # light through the hair from its flow and density (hair_light.py): per creator light, and ambient
    import hair_light as HL
    lt = HL.light(ps, hairs[keep] * len(paths) / len(keep))      # (each drawn strand: its fibre's hairs, scaled up)
    occ = np.stack([lt['key'], lt['rim'], lt['fill'], lt['ambient']], 1)
    print('light: key T median %.2f, 10th pct %.2f; ambient median %.2f, 10th pct %.2f' % (
        np.median(lt['key']), np.percentile(lt['key'], 10), np.median(lt['ambient']), np.percentile(lt['ambient'], 10)))
    # which way is out, per point: on the head, out from the skull (as the page had it); along the tail, out from the
    # tail's own centre line (the free-fall bundle's, FF['cl']). Lit by the head's "out", every hair of the tail faced
    # the same way and the tail shaded as one flat sheet; lit round its own axis it reads as a round bundle.
    FF = PF.free_fall(B)
    cl, sc = np.asarray(FF['cl']), np.asarray(FF['s'], float)
    jn = cKDTree(cl).query(P)[1]
    tg = np.gradient(cl, axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
    v = P - cl[jn]
    v -= (v * tg[jn]).sum(1, keepdims=True) * tg[jn]
    dcl = np.linalg.norm(v, axis=1)
    out_tail = v / np.maximum(dcl[:, None], 1e-9)
    sj = np.abs(sc[jn] - sc[0]) * (1.0 if sc.max() > 5 else 1 / BF.MM)       # mm along the tail from the tie
    Rj = np.asarray(FF['R'], float)[jn]
    wt = BF.sm(0.0, 25.0, sj) * (dcl / BF.MM < Rj + 10.0)
    oh = P - np.c_[np.full(len(P), centre[0]), np.minimum(P[:, 1], centre[1]), np.full(len(P), centre[2])]
    oh /= np.maximum(np.linalg.norm(oh, axis=1, keepdims=True), 1e-9)
    if tiltv is not None:                              # the comb furrows' own slopes (hair_volume.py), so they are lit
        oh += np.concatenate([tiltv[i][~np.isnan(paths[i][:, 0])] for i in keep])
        oh /= np.maximum(np.linalg.norm(oh, axis=1, keepdims=True), 1e-9)
    if fun_u is not None:                              # (in the funnel "out" turns from the head's to the tail's with the hair)
        wt = np.maximum(wt, np.concatenate([fun_u[i][~np.isnan(paths[i][:, 0])] for i in keep]))
    outv = oh * (1 - wt)[:, None] + out_tail * wt[:, None]
    if lock_out is not None:                           # (the solved tail: out from each lock's own middle)
        tw = np.linalg.norm(lock_out, axis=1, keepdims=True)
        outv = np.where(tw > 0.5, lock_out, outv)
    outv /= np.maximum(np.linalg.norm(outv, axis=1, keepdims=True), 1e-9)
    print('tail points %.0f%%' % (100 * (wt > 0.5).mean()), 's range', sc.min(), sc.max(), 'R', Rj.min(), Rj.max())
    # the tie: where the field gathers the hair (the bundle's first section), for the page to wind its thong round
    # (not the bundle's first section, cl[0], which lies inside the hair on the head and where the centre line still
    # rises: the section within TIE_SEARCH_MM along the tail where the drawn hair is gathered tightest)
    best = None
    sm_ = np.abs(sc - sc[0]) * (1.0 if sc.max() > 5 else 1 / BF.MM)
    for j in np.where((sm_ >= TIE_FROM_MM) & (sm_ < TIE_SEARCH_MM))[0]:
        m = (jn == j) & (dcl / BF.MM < Rj + 10.0)
        if m.sum() < 30:
            continue
        r90 = float(np.percentile(dcl[m], 90))
        if best is None or r90 < best[1]:
            best = (j, r90)
    jt, rt = best if best else (0, float(B['r_tie']))
    print('tie at %.0f mm along the tail, radius %.1f mm' % (sm_[jt], rt / BF.MM))
    tie = dict(c=[float(x) for x in cl[jt]], t=[float(x) for x in tg[jt]], r=rt, s_mm=float(abs(sc[jt] - sc[0])))
    if fun_tie is not None:
        # with the funnel, the band goes where the funnel gathers the hair, and is sized and centred from the hair
        # drawn there (not from the tail's centre line and its free radius: a band wider than the neck it holds
        # reads as a loose ring)
        cq, tq = fun_tie
        cen, rq = fu['centre'], fu['seen_radius_mm'] * BF.MM             # (where the funnel's own hairs cross the band's plane)
        tie = dict(c=[float(x) for x in cen], t=[float(x) for x in tq], r=rq, s_mm=27.0, fit='hair')
        print('band on the funnel neck: radius %.1f mm, centre %.1f mm off the tail line' % (rq / BF.MM, np.linalg.norm(cen - cq) / BF.MM))
    if '--front-locks' in a and tier is not None and '--root-solve' in a:
        V, shell = hair_shell(V, Fc, P, np.asarray(counts, int), tier[keep], basin[keep], wt, rdbg['sdf'])
        print('hair shell', shell, file=sys.stderr)
        # each cap vertex's place round the tie (the angle its hair arrives at, constant along a hair combed to the
        # tie, as hair_layers.sleek's lanes): the page paints the shell's streaks and bands by it, so they run with the flow
        ax_ = np.asarray(FF0['tang'])[0].astype(float); ax_ /= np.linalg.norm(ax_)
        e1_ = np.cross(ax_, [0.0, 1.0, 0.0]); e1_ /= np.linalg.norm(e1_); e2_ = np.cross(ax_, e1_)
        vt_ = V.astype(float) - np.asarray(FF0['cl'])[0]
        cap_flow = np.c_[vt_ @ e1_, vt_ @ e2_]; cap_flow /= np.maximum(np.linalg.norm(cap_flow, axis=1, keepdims=True), 1e-9)
    cap_flow = locals().get('cap_flow')
    rep = dict(lods=[], guides=0, tie=tie, cap=dict(pos=CA.b64(V, '<f4'), idx=CA.b64(Fc, '<u4'), **({'flow': CA.b64(cap_flow, '<f4')} if cap_flow is not None else {})),
               strands=dict(n=int(len(ps)), counts=CA.b64(counts, '<u2'), pos=CA.b64(np.round(P / q), '<i2'), q=q,
                            hairs_per_strand=round(share, 2), ao=CA.b64(np.round(sao * 255), 'u1'), ids=CA.b64(ids, 'u1'),
                            light=CA.b64(np.round(np.clip(occ, 0, 1) * 255), 'u1'), light_order='key,rim,fill,ambient',
                            out=CA.b64(np.round(outv * 127), 'i1'),
                            iso=CA.b64(np.round(SI.iso(P / BF.MM, np.asarray(counts, int))[0] * 255), 'u1'),   # how alone each hair is: the page draws loose hairs by it
                            **({'layer': CA.b64(np.round(layv[keep] * 255), 'u1')} if layv is not None else {}),
                            **({'tier': CA.b64(tier[keep], 'u1')} if tier is not None else {}),
                            # how far each point is combed hair on the head (1) and not the tail or a loose piece (0):
                            # the page calms the strand-to-strand tone and twist there (look.sleek_*), see below
                            sleek=CA.b64(np.round(255 * (1 - np.clip(wt, 0, 1)) * np.repeat(basin[keep] == 0, np.asarray(counts, int))), 'u1')),
               source=dict(bangs=os.path.abspath(bdir), fibres=int(len(paths))))
    if '--front-locks' in a:
        # the page's look for hair pulled back (hair-fidelity.js, the wavy hair's options, PR #99): the hair's shadow on
        # the skin (cast_shadow: without it, hair combed flat over the forehead reads as painted on), no coverage layer
        # under the hanging locks (nocover: "in" from a lock beside the face points at the cheek, a dark line down it),
        # the scalp cap kept to near the hairline (cap_fade_mm: the flat hair lies over it there)
        rep['strands']['nocover'] = CA.b64((basin[keep] == 1).astype('u1'), 'u1')
        rep['look'] = dict(cast_shadow=True, view_side=True, cap_fade_mm=LOOK_CAP_FADE_MM, root_taper_mm=LOOK_ROOT_TAPER_MM, mid_w=LOOK_MID_W,
                           sleek_tone=LOOK_SLEEK_TONE, sleek_twist=LOOK_SLEEK_TWIST, sleek_lane=LOOK_SLEEK_LANE,
                           sleek_flat=1.0, sleek_solid=1.0, sleek_glint=1.0, sleek_rough=1.0, sleek_iso=1.0, shell_hair=1.0, shell_shade=1.1, shell_ao=0.15, shell_pale=0.25, shell_spec2=0.2, shell_spec_root_mm=30.0, cap_shade=LOOK_CAP_SHADE,
                           cap_streak=LOOK_CAP_STREAK, cap_streak_n=LOOK_CAP_STREAK_N, cap_band=LOOK_CAP_BAND, cap_band_n=40)
    json.dump(rep, open(out, 'w'))
    print('stage times', SC.report(), file=sys.stderr)
    print(out, os.path.getsize(out) // 1024, 'KB', len(ps), 'strands of', len(paths), 'fibres, %.1f hairs each' % share)


if __name__ == '__main__':
    main()
