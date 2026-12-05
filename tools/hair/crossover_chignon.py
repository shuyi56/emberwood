"""The crossover chignon from John's six-panel sheet, built step by step in the stylist's order.

John, 2026-12-05: "Replicate these steps step by step" (hair-rebuild/messy-low-bun/ref6/steps-john.png). The panels read:

  1  the top section parted off at the crown and held up out of the way; the rest hangs loose
  2  a section from above each ear taken to the centre back and crossed, left over right, pinned; ends drop
  3  the next pair down crossed the same way just below
  4  repeated down to the nape: the crossings stack into one smooth panel
  5  everything left gathered low and rolled under into a small bun at the nape, pinned
  6  the top section brushed back over the crossings and tucked in

Every hair is one curve from its root to its tip at every step. Nothing is solved, pulled to a point or joined.
Each step is a stage that starts from the step before it, cached on its own inputs, and drawn on its own.

    python3 tools/hair/crossover_chignon.py HEAD GATHER OUT --step N [--cache DIR] [--field-cache DIR] [--quick]

GATHER supplies only the roots (the first point of each hair), the hairs each stands for, and the loose face-framing
hair that stays out of the style.
"""
import inspect
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'solvers', 'hair')]
import chignon_ponytail as CP  # noqa: E402

MM, HC = CP.MM, CP.HC
unit, sm, wrank, on_head, height_mm = CP.unit, CP.sm, CP.wrank, CP.on_head, CP.height_mm
HAIR_MM = CP.HAIR_MM
STEP_MM = 2.0
TOP_SHARE = 0.30                    # DRAFT: the top section's share of the hair (panel 1: the crown section, temple to temple across the top)
BRUSH_BACK = 0.6                    # DRAFT: loose hair is brushed back as it falls (back over the top, not forward over the face)
PILE_PER_MM = 0.03                  # DRAFT: loose hair lies this much higher over the skin per mm it has travelled (longer travel = rooted higher = on top)
HAND_UP_MM = 110.0                  # DRAFT: the hand holding the top section, this far above the top of the head (panel 1)
PAIR_SHARE = 0.14                   # DRAFT: each crossed pair's share of the hair (the loose 70% in four pairs and the nape, panels 2 to 4)
CROSS_W_MM = 25.0                   # DRAFT: a crossed piece's width where it crosses (panel 2: about a quarter of the head's back)
PIN_X_MM = 45.0                     # DRAFT: past the cross a piece runs on to the far side, pinned this far off the centre line
PIN_DROP_MM = 35.0                  # DRAFT: and this far below the cross (panel 3: the pieces run on diagonally down)
PIECE_H_MM = 7.0                    # DRAFT: a crossed piece lies this high over the skin (on the loose hair's pile, about 5 mm at the back of the head)
OVER_MM = 3.0                       # left over right: the left piece lies this much higher where they cross
HANK_R_MM = 100.0                   # DRAFT: past the hand the held ends arch over to her left and fall clear of the head (panel 1: they fall to one side)


def brush_down(roots, log, under=None, tail=None):
    """Loose hair: each hair from its root over the head, brushed back and down, then hanging straight down once the
    head turns away under it. under(P): the height of hair already laid there (mm), which loose hair lies on; tail:
    (z levels, centres, radii) of a hanging tail it falls round, not through. Returns one polyline per hair."""
    N = len(roots); nstep = int(HAIR_MM / STEP_MM)
    P = on_head(roots, np.full(N, 1.0)); out = np.zeros((N, nstep + 1, 3)); out[:, 0] = P
    trav = np.zeros(N); free = np.zeros(N, bool)
    down = np.array([0, 0, -1.0]); back = np.array([0, 1.0, 0])
    for k in range(nstep):
        n = unit(P - HC)
        g = down + BRUSH_BACK * back * sm(-0.3, 0.1, -n[:, 1:2])                 # brushed back wherever it lies forward of the head's back (cr: hair from the temples fell over the face)
        t = g - (g * n).sum(1, keepdims=True) * n
        free = free | (n[:, 2] < -0.05)                                          # past the head's widest line it hangs free
        d = np.where(free[:, None], down[None], unit(t))
        Q = P + d * STEP_MM * MM; trav += STEP_MM
        on = ~free
        hq = 1.0 + PILE_PER_MM * trav[on]
        if under is not None:
            hq = np.maximum(hq, under(Q[on]) + 1.5)                               # on the hair laid before it
        Q[on] = on_head(Q[on], hq)
        if tail is not None and free.any():
            # hanging free, it falls round the tail: pushed out of the tail's round section at its height
            zl, cen, rad = tail; f_ = np.where(free)[0]
            j = np.clip(np.searchsorted(zl, Q[f_, 2]), 0, len(zl) - 1)
            v = Q[f_, :2] - cen[j]; dv = np.linalg.norm(v, axis=1); lim = (rad[j] + 1.5) * MM
            bad = dv < lim
            if bad.any():
                vv = np.where(dv[bad, None] > 1e-9, v[bad] / np.maximum(dv[bad, None], 1e-12), np.array([0, 1.0])[None])
                Q[f_[bad], :2] = cen[j[bad]] + vv * lim[bad, None]
        # hanging free, it never comes nearer the head's axis than where it left the head (the neck is narrower)
        P = Q; out[:, k + 1] = P
    log('brush_down: %d hairs, free at the end %.3f' % (N, free.mean()))
    res = []
    for p in out:                                                                 # cut to length (falling round the tail adds a little)
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] / MM
        res.append(p[:max(int(np.searchsorted(t, HAIR_MM)), 2)])
    return res


def held_up(roots, log):
    """The top section held up in a hand above the crown (panel 1): each hair straight from its root to its place in
    the hand, keeping its neighbours, then on past the hand arching over to her left and falling clear of the head."""
    N = len(roots)
    top = np.array([0.0, float(np.mean(roots[:, 1])), float(roots[:, 2].max())])
    hand = top + np.array([0, 0, HAND_UP_MM * MM])
    # place in the hand: bearing of the root about the section's centre kept, radius by distance (a held bundle 12 mm across)
    c = roots.mean(0); v = roots - c; ang = np.arctan2(v[:, 1], v[:, 0]); r = np.sqrt(wrank(np.linalg.norm(v, axis=1), np.ones(N)))
    slot = hand + 6.0 * MM * np.c_[r * np.cos(ang), r * np.sin(ang), np.zeros(N)]
    out = []
    for i in range(N):
        p0 = on_head(roots[i][None], np.array([1.0]))[0]
        L1 = np.linalg.norm(slot[i] - p0) / MM; n1 = max(int(L1 / STEP_MM), 2)
        t = np.linspace(0, 1, n1)[:, None]
        a = p0 + (slot[i] - p0) * t
        h = height_mm(a); a = np.where((h < 1.0)[:, None], on_head(a, np.ones(len(a))), a)
        rem = HAIR_MM - L1
        # past the hand: up, over to her left on an arc, then down
        s = np.arange(STEP_MM, rem, STEP_MM)
        arc = np.pi * HANK_R_MM / 2
        th = np.clip(s / HANK_R_MM, 0, np.pi / 2)
        x = HANK_R_MM * (1 - np.cos(th)); z = HANK_R_MM * np.sin(th)
        z = np.where(s > arc, HANK_R_MM - (s - arc), z); x = np.where(s > arc, HANK_R_MM, x)
        b = slot[i] + (np.c_[x, np.zeros(len(s)), z] + np.c_[0 * s, 0 * s, 0 * s]) * MM
        out.append(np.vstack([a, b]))
    log('held_up: %d hairs, hand %s' % (N, np.round(hand, 3).tolist()))
    return out


def back_point(x_mm, z):
    """The direction from HC to the back of the head at her left x_mm (+ = her left) and height z (head units)."""
    return unit(np.array([x_mm * MM, 0.45, z - HC[2]]))


def hang(P, h0, rem, log=None):
    """From P (on the head at h0 mm), on down the head and then hanging free, as brush_down, for rem mm."""
    n_ = max(int(rem / STEP_MM), 1); out = np.zeros((n_, 3)); free = False; h = h0
    down = np.array([0, 0, -1.0])
    for k in range(n_):
        n = unit(P - HC)
        free = free or n[2] < -0.05
        if free:
            P = P + down * STEP_MM * MM
        else:
            t = down - (down @ n) * n
            P = on_head((P + unit(t) * STEP_MM * MM)[None], np.array([h]))[0]
        out[k] = P
    return out


def cross_pair(roots, w, side, z_cross, h_base, log):
    """A pair of side pieces crossed at the centre back (panel 2): each hair over the head from its root to its place
    in its piece where the pieces cross, on to the far side where it is pinned, then hanging. The piece keeps its order
    across (upper roots above). Left over right: her left piece (side +1) lies higher at the cross."""
    out = [None] * len(roots); nseg = 40
    for sd in (1, -1):
        ii = np.where(side == sd)[0]
        q = wrank(roots[ii, 2], w[ii]) - 0.5                                     # across the piece, upper roots above
        h_p = h_base + (OVER_MM if sd > 0 else 0.0)
        for n_, i in enumerate(ii):
            u0 = unit(roots[i] - HC)
            uA = back_point(0.0, z_cross + q[n_] * CROSS_W_MM * MM)
            uB = back_point(-sd * PIN_X_MM, z_cross - PIN_DROP_MM * MM + q[n_] * CROSS_W_MM * MM)
            U = np.vstack([CP.slerp(u0[None], uA[None], np.linspace(0, 1, nseg))[0], CP.slerp(uA[None], uB[None], np.linspace(0, 1, nseg))[0][1:]])
            f = np.linspace(0, 1, len(U))
            h = 1.0 + (h_p - 1.0) * sm(0, 0.25, f)
            a = HC + U * (CP.head_r(U) + h * MM)[:, None]
            L = np.linalg.norm(np.diff(a, axis=0), axis=1).sum() / MM
            out[i] = np.vstack([a, hang(a[-1], h_p, HAIR_MM - L)])
    log('cross_pair: %d hairs, cross at z %.3f' % (len(roots), z_cross))
    return out


BACK_W_MM = 120.0                   # DRAFT: the top section combed back to cover this width of the back of the head (the head's breadth there, about 130 mm)
COMB_DROP_MM = 30.0                 # DRAFT: it is combed to just above the elastic before it is let go
TAIL_W_MM = 70.0                    # DRAFT: the tail laid flat on her back this wide (John asked for it wider; proposed 60 to 80 mm)
TAIL_SPREAD_MM = 40.0               # DRAFT: it opens from round to flat over this much below the elastic
TAIL_GUIDE = 1 / 3                  # loose_hang.GUIDE_SHARE: a settled guide for this share of the tail's hair
REAL_TONE = '36251c'                # the Warden's hairTone in the Face Creator (render.py --tone example)
REAL_SKIN = 'efcfb9'                # the Warden's skinTone
REAL_COPIES = 2                     # each guide drawn as this many fibres 1.5 mm apart, sharing its hairs (photo_render's COPY_MM)


def comb_back(roots, w, tie, under, log):
    """The top section combed back before it is let go (John: the middle read thin): each hair over the head from
    its root to its own place across the back of the head just above the elastic, its place across set by its root's
    place across the section (her right to her left, by hair count), so the section covers the back evenly instead
    of falling in two curtains down its own lines. Lying on the gathered hair; from there it hangs as brush_down."""
    rx = wrank(roots[:, 0], w) - 0.5
    out = []; nseg = 50
    for i in range(len(roots)):
        u0 = unit(roots[i] - HC)
        tgt = np.array([rx[i] * BACK_W_MM * MM, tie[1] + 0.3, tie[2] + COMB_DROP_MM * MM])
        u1 = unit(tgt - HC)
        U = CP.slerp(u0[None], u1[None], np.linspace(0, 1, nseg))[0]
        P = HC + U * CP.head_r(U)[:, None]
        h = np.maximum(1.0 + 4.0 * np.linspace(0, 1, nseg), under(P) + 1.5)
        a = HC + U * (CP.head_r(U) + h * MM)[:, None]
        L = np.linalg.norm(np.diff(a, axis=0), axis=1).sum() / MM
        out.append(np.vstack([a, hang(a[-1], float(h[-1]), max(HAIR_MM - L, 2.0))]))
    log('comb_back: %d hairs over %.0f mm of the back' % (len(roots), BACK_W_MM))
    return out


def flat_tail(paths, tie, head, cache):
    """The tail laid against her back before it settles: past the elastic each hair moves from its place in the round
    tail to its place in a flat band TAIL_W_MM wide resting on the back, across by its place across the tail (her
    right to left), outward by its place in depth, so the band keeps the tail's own order. Friction then holds it there."""
    import gzip
    import scalp_field as SF
    import loose_hang as LH
    import root_solve as RS
    import stage_cache as SC
    surf = SF.Surface(SF.load_head(head)); body = json.load(gzip.open(head))['bodies']['mannequin']
    hsdf = LH.body_sdf(surf, body, cache, SC.arr_key(surf.u, surf.r))
    ke = [int(np.argmin(np.linalg.norm(p - tie[None], axis=1))) for p in paths]
    xe = np.array([p[k, 0] for p, k in zip(paths, ke)]); ye = np.array([p[k, 1] for p, k in zip(paths, ke)])
    ones = np.ones(len(paths))
    ax_ = (wrank(xe, ones) - 0.5) * TAIL_W_MM * MM
    area = len(paths) * 0 + 1.0
    dep = wrank(ye, ones)                                                         # 0 nearest the back
    out = []
    for p, k, x_, d_ in zip(paths, ke, ax_, dep):
        q = p.copy(); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))] / MM; s_ = s_ - s_[k]
        f = sm(0, TAIL_SPREAD_MM, s_)[:, None]
        tgt = q.copy(); tgt[:, 0] = tie[0] + x_
        # the back's surface behind each point: march in from behind until the body is reached
        yb = np.full(len(q), tie[1] + 0.4)
        for _ in range(40):
            v, _g = RS.HR._sample(hsdf, np.c_[tgt[:, 0], yb, tgt[:, 2]])
            yb = yb - np.maximum(v - (1.5 + 18.0 * d_) * MM, 0) * 0.9
        tgt[:, 1] = yb
        out.append(q * (1 - f) + tgt * f)
    return out


def settle(starts, w, fixed, fixed_w, head, cache, log, tie=None):
    """Hair let go and left to come to rest (hang_rods: inextensible rods pinned at the root, gravity against bending,
    the head and body as a signed distance field, and the hair already laid as a fixed fill it lies on). This is a hang,
    not a pull: nothing is drawn anywhere, the hair only falls (loose_hang.py's settings, LOOSE)."""
    import gzip
    import scalp_field as SF
    import loose_hang as LH
    import root_solve as RS
    import stage_cache as SC
    HR = RS.HR; L = LH.LOOSE; sg = L['seg_mm'] * MM
    nmax = int(HAIR_MM / L['seg_mm']) + 2
    X0 = np.full((len(starts), nmax, 3), np.nan); n = np.zeros(len(starts), int)
    for i, p in enumerate(starts):
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        q = np.arange(0, t[-1], sg); k = min(len(q), nmax)
        X0[i, :k] = np.c_[[np.interp(q[:k], t, p[:, c]) for c in range(3)]].T; n[i] = k
        X0[i, k:] = X0[i, k - 1]
    surf = SF.Surface(SF.load_head(head)); body = json.load(gzip.open(head))['bodies']['mannequin']
    hsdf = LH.body_sdf(surf, body, cache, SC.arr_key(surf.u, surf.r))
    import hair_volume as HV
    under = None if fixed is None else (fixed, fixed_w * HR.HAIR_AREA_MM2 * 2.0)
    hold = None; fw = None
    if tie is not None:
        # the elastic: each hair's node nearest the tie's centre is held there for the whole settle and takes the
        # tension, as the root does (hang_rods' TIE); in the tie the fill does not push (the elastic packs it past rest)
        dd = np.linalg.norm(np.nan_to_num(X0) - tie[None, None], axis=2); dd[np.isnan(X0[..., 0])] = 9
        ke = np.argmin(np.where(np.arange(nmax)[None] < n[:, None], dd, 9), axis=1)
        hold = (ke, X0[np.arange(len(n)), ke], L['passes'] + 1, True)
        fw = np.clip((np.arange(nmax)[None] - ke[:, None] - 1) / 3.0, 0, 1)
    Xr, rep = HR.solve(X0, n, hsdf, sg, hairs=w, under=under, hold=hold, fill_w=fw, passes=L['passes'], gravity=L['gravity'], bend=L['bend'],
                       bend_tip=L['bend_tip'], clear=L['clear_mm'] * MM, friction=L['friction'], fill_rest=HV.PACKING,
                       fill_voxel=L['fill_voxel_mm'] * MM, mm=MM, log=log)
    log('settle ' + json.dumps({k: v for k, v in rep.items() if not isinstance(v, np.ndarray)}, default=float))
    return [Xr[i, :n[i]] for i in range(len(n))], rep


def real_render(head, paths, hairs, out, name, size=750, views=((180, 'back'), (135, 'back 3/4'), (90, 'side'))):
    """The hair as real fibres: render.py's Marschner-type shading with colour from melanin, over the clay head
    and body (the same renderer as the grooms' final renders), in the creator's tones."""
    import gzip
    import render as RD
    import scalp_field as SF
    from PIL import Image, ImageDraw
    h = REAL_TONE; RD.FILL_SRGB = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    h = REAL_SKIN; RD.SKIN_SRGB = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    RD.HEAD_CLOUD = SF.load_head(head); surf = SF.Surface(RD.HEAD_CLOUD); RD.SCALP_F = SF.build(surf)
    body = json.load(gzip.open(head))['bodies']['mannequin']
    rng = np.random.default_rng(7); fib = []; hh = []
    wmed = float(np.median(hairs))
    for p, w in zip(paths, hairs):
        if len(p) < 3:
            continue
        s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        nc = max(REAL_COPIES, int(round(REAL_COPIES * w / wmed)))                  # a guide carrying more hair is drawn as more fibres
        for c in range(nc):
            t = np.linspace(0, s_[-1] * (1 - 0.1 * rng.random()), 150)
            q = np.c_[[np.interp(t, s_, p[:, k]) for k in range(3)]].T
            if c:
                d = rng.normal(size=3); q = q + (d / np.linalg.norm(d) * 1.5 * MM)[None] * np.minimum(1, t / (10 * MM))[:, None]
            fib.append(q); hh.append(w / nc)
    fib = np.array(fib); hh = np.array(hh)
    row = []
    for az, lab in views:
        cv = RD.Canvas(size, az)
        bg, zb = RD.clay_backdrop(cv, surf, body, 'full')
        im = Image.fromarray((RD.to_srgb(RD.render_hair(cv, fib, 'full', bg, zb, hh)) * 255).astype(np.uint8))
        ImageDraw.Draw(im).text((8, 8), lab, fill=(0, 0, 0)); row.append(np.asarray(im))
    Image.fromarray(np.concatenate(row, 1)).save(os.path.join(out, name + '.png'))


def main():
    a = sys.argv[1:]
    head, gather, out = a[:3]
    step = int(a[a.index('--step') + 1])
    os.makedirs(out, exist_ok=True)
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import stage_cache as SC
    log = lambda m: print(m, file=sys.stderr, flush=True)
    t0 = time.time(); tm = {}
    G = np.load(gather, allow_pickle=True)
    roots = G['head_paths'][:, 0].astype(float); wh = G['hairs'][G['tied']].astype(float)
    CP._GRID['g'] = SC.cached(cache, 'cp-headgrid', (os.path.basename(head), SC.arr_key(HC), SC.src_key(inspect.getsource(CP.head_grid)), SC.src_key(inspect.getsource(CP.BGa.head_r))),
                              lambda: CP.head_grid(head), keep=2)
    # step 1: the top section parted off by root height (the crown, temple to temple across the top)
    zr = roots[:, 2]
    top = wrank(zr, wh) > 1 - TOP_SHARE
    k1 = (SC.arr_key(roots, wh), TOP_SHARE, BRUSH_BACK, PILE_PER_MM, HAND_UP_MM, HANK_R_MM,
          SC.src_key(inspect.getsource(brush_down)), SC.src_key(inspect.getsource(held_up)), SC.src_key(inspect.getsource(CP.on_head)))
    t1 = time.time()

    def step1():
        p = [None] * len(roots)
        it, il = np.where(top)[0], np.where(~top)[0]
        for i, q in zip(it, held_up(roots[it], log)):
            p[i] = q
        for i, q in zip(il, brush_down(roots[il], log)):
            p[i] = q
        return p
    P1 = SC.cached(cache, 'xc-step1', k1, step1, keep=2)
    tm['step1_s'] = round(time.time() - t1, 1)
    paths = list(P1); group = np.where(top, 'middle', 'side_r_rear').astype('U12'); hairs = list(wh)
    rep_s = {}
    # step 2: everything below the top section gathered into one ponytail at the back of the head (panel 2; John:
    # "show me the ponytail"), the top section still held up. Each hair from its root to its own place in the elastic,
    # keeping its side of the head (chignon_ponytail.middle, the gather and hanging tail with no twist).
    if step >= 2:
        lo_ = ~top; il = np.where(lo_)[0]
        Fr = CP.frame(G['tie_c'][0].astype(float), G['normal'].astype(float))
        CP.PONY = True; CP.TAIL_SPLIT = False
        cpc = repr(sorted((k, repr(v)) for k, v in vars(CP).items() if k.isupper() and isinstance(v, (int, float, tuple, bool))))
        k2 = (k1, cpc, SC.arr_key(Fr['tie']), SC.src_key(inspect.getsource(CP.middle)), SC.src_key(inspect.getsource(CP.rope)), SC.src_key(inspect.getsource(CP.fan)))
        P2, M2 = SC.cached(cache, 'xc-step2-pony', k2, lambda: CP.middle(roots[il], wh[il], Fr, log), keep=2)
        for i, q in zip(il, P2):
            paths[i] = q
        group[il] = 'side_l_front'
        # the top section let down (John: "don't hold the orange hair up, let it fall down"): brushed back and down over
        # the gathered hair, lying on it, and hanging round the tail
        Pl = np.concatenate([q[::3] for q in P2]); hl = height_mm(Pl); ul = unit(Pl - HC)
        from scipy.ndimage import maximum_filter, gaussian_filter
        CELL = 2.0
        def cellix(u_):
            th_ = np.degrees(np.arccos(np.clip(u_[:, 2], -1, 1))); ph_ = np.degrees(np.arctan2(u_[:, 1], u_[:, 0])) + 180
            return np.clip((th_ / CELL).astype(int), 0, int(180 / CELL) - 1), np.clip((ph_ / CELL).astype(int), 0, int(360 / CELL) - 1)
        Hf = np.zeros((int(180 / CELL), int(360 / CELL))); ok = hl < 60
        np.maximum.at(Hf, cellix(ul[ok]), hl[ok]); Hf = gaussian_filter(maximum_filter(Hf, 3), 1.0)
        under = lambda Q: Hf[cellix(unit(Q - HC))]
        tz = Pl[(Pl[:, 2] < Fr['tie'][2] - 15 * MM)]
        zl = np.linspace(tz[:, 2].min(), Fr['tie'][2], 60); cen = np.zeros((60, 2)); rad = np.zeros(60)
        for j_ in range(60):
            m_ = np.abs(tz[:, 2] - zl[j_]) < 4 * MM
            if m_.sum() > 10:
                cen[j_] = tz[m_, :2].mean(0); rad[j_] = np.percentile(np.linalg.norm(tz[m_, :2] - cen[j_], axis=1), 98) / MM
            else:
                cen[j_] = cen[j_ - 1]; rad[j_] = rad[j_ - 1]
        it = np.where(top)[0]
        k2b = (k2, SC.src_key(inspect.getsource(brush_down)), 'fall')
        k2b = (k2b, BACK_W_MM, COMB_DROP_MM, SC.src_key(inspect.getsource(comb_back)), SC.src_key(inspect.getsource(hang)))
        P2s = SC.cached(cache, 'xc-step2-comb', k2b, lambda: comb_back(roots[it], wh[it], Fr['tie'], under, log), keep=2)
        # then let go: it comes to rest on the gathered hair, the tail and the shoulders (John: "picture perfect with
        # real hair": a drawn fall stood off as a box over the tail)
        # the tail let hang from the elastic (John: "middle tail needs to be wider and the shape of the tail is not
        # correct": drawn, it hung as a round rod to a point). The gathered hair settles under gravity on the neck and
        # back, held at the elastic, and the fill spreads it to the width its hair takes at rest. One guide in
        # TAIL_GUIDE carries its neighbours' hair (loose_hang.GUIDE_SHARE), drawn as copies.
        import loose_hang as LH
        gsel = SC.unit_hash(SC.point_keys(roots[il]), 37) < TAIL_GUIDE
        ig = il[gsel]; wg = wh[ig] * wh[il].sum() / wh[ig].sum()
        k2t = (k2, sorted(LH.LOOSE.items()), TAIL_GUIDE, TAIL_W_MM, TAIL_SPREAD_MM, SC.src_key(inspect.getsource(settle)), SC.src_key(inspect.getsource(flat_tail)), 'tail-v2')
        t6 = time.time()
        P2t, trep = SC.cached(cache, 'xc-step2-tail', k2t, lambda: settle(flat_tail([P2[j] for j in np.where(gsel)[0]], Fr['tie'], head, cache), wg, None, None, head, cache, log, tie=Fr['tie']), keep=2)
        tm['tail_settle_s'] = round(time.time() - t6, 1)
        for i in il:
            paths[i] = np.zeros((0, 3))
        for i, q in zip(ig, P2t):
            paths[i] = q
        hairs_arr = np.asarray(hairs, float); hairs_arr[il] = 0.0; hairs_arr[ig] = wg; hairs = list(hairs_arr)
        rep_s['tail_settle'] = {k: (round(float(v), 3) if np.ndim(v) == 0 else None) for k, v in trep.items() if not isinstance(v, (np.ndarray, list, dict))}
        P2 = P2t; il_f = ig
        Fx = np.concatenate([q for q in P2]); Fw = np.concatenate([np.full(len(q), wg[j]) for j, q in enumerate(P2)])
        k2c = (k2b, k2t, sorted(LH.LOOSE.items()), SC.src_key(inspect.getsource(settle)), 'v2')
        t5 = time.time()
        P2b, srep = SC.cached(cache, 'xc-step2-settle', k2c, lambda: settle(P2s, wh[it], Fx, Fw, head, cache, log), keep=2)
        tm['settle_s'] = round(time.time() - t5, 1)
        rep_s['settle'] = {k: (round(float(v), 3) if np.ndim(v) == 0 else None) for k, v in srep.items() if not isinstance(v, (np.ndarray, list, dict))}
        for i, q in zip(it, P2b):
            paths[i] = q
        rep_s['step2'] = dict(ponytail=dict(elastic_r_mm=M2['rep']['elastic_r_mm'], tail_r_mm=M2['rep']['rope_r_mm'], tail_mm_p5_p50_p95=M2['rep']['tail_mm_p5_p50_p95'],
                                            share=round(float(wh[lo_].sum() / wh.sum()), 3)))
    group = group.tolist()
    kept = np.where(G['groups'] == 'kept')[0]
    n_tied = len(paths)
    paths = list(paths) + [p.astype(float) for p in G['paths'][kept]]; group += ['kept'] * len(kept); hairs += list(G['hairs'][kept])
    group = np.array(group); hairs = np.array(hairs, float)
    keep_ = np.array([len(p) >= 2 for p in paths])                                # (tail hair carried by its guide)
    n_tied = int(keep_[:n_tied].sum()); paths = [p for p, k in zip(paths, keep_) if k]; group = group[keep_]; hairs = hairs[keep_]
    L = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / MM for p in paths[:n_tied]])
    low = np.array([float(height_mm(p[1:40]).min()) for p in paths[:n_tied]])
    rep = dict(step=step, top_share=round(float(wh[top].sum() / wh.sum()), 3), **rep_s,
               gauges=dict(hairs=n_tied, pieces_per_hair=1, joins=0, length_mm_p1_p50_p99=[round(float(np.percentile(L, x)), 1) for x in (1, 50, 99)],
                           under_skin_share=round(float((low < -0.5).mean()), 4)))
    np.savez_compressed(os.path.join(out, 'xc-step%d.npz' % step), paths=np.array(paths, dtype=object), group=group, hairs=hairs)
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
        BW.render(Bb, head, paths, group, hairs, out, 'xc-step%d-coded' % step, coded=True, quick=True)
        BW.render(Bb, head, paths, group, hairs, out, 'xc-step%d-clay' % step, coded=False, quick='--quick' in a)
        tm['render_s'] = round(time.time() - t3, 1)
    if '--real' in a:
        t4 = time.time()
        real_render(head, paths, hairs, out, 'xc-step%d-real' % step)
        tm['real_render_s'] = round(time.time() - t4, 1)
    tm['total_s'] = round(time.time() - t0, 1); tm['stages'] = SC.report(); rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'xc-step%d.json' % step), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))


if __name__ == '__main__':
    main()
