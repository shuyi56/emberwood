"""The mid layer: hair is built from the inside out in layers with different jobs (Unreal's Hair Card Generator:
Coverage, "the core layer"; Mid Layer, "meant for building the overall shapes"; Top Layer; Flyaways. Giovannini and
Verhoolen, 80.lv: an opaque base, then layers of ever less opaque hair, with gaps left "to give the hair depth").
One population of hairs drawn one way gives one texture; the layers have to differ in how they clump.

Here MID_SHARE of the fibres become the mid layer: gathered into thick clumps (the hair of one CLUMP_MM root cell
drawn MID_CLUMP of the way to the cell's mean line, the clumping of XGen's first, coarse Clumping modifier: "low
values for big clumps", Hindsbol Hansen, CGMA), so between two clumps there is a gap down to the coverage layer. The
rest stays the top layer: loose, fine, lying over the clumps. The page draws the mid layer wider, opaque, a little
darker and deeper (hair-fidelity.js). Shares and amounts DRAFT; Unreal's suggested clump counts are 200 mid to 500
top, so the mid clumps are the coarser.
"""
import numpy as np
import scalp_field as SF

MM = SF.MM
MID_SHARE = 0.4         # DRAFT
CLUMP_MM = 11.0         # DRAFT: a mid clump's root cell
MID_CLUMP = 0.7         # DRAFT: how far a hair is drawn to its clump's line
MOVE_MAX_MM = 4.0       # DRAFT: no hair is drawn farther than this (where a cell's hairs part ways, they are no clump)
CLUMP_OVER = (0.03, 0.2)    # DRAFT: the clump forms over this share of the length from the root


def mid_layer(paths, seed=21):
    """paths (n, m, 3), nan-padded. Returns (paths, tier per fibre: 1 mid, 0 top, report)."""
    rng = np.random.default_rng(seed)
    Q = np.array(paths, float)
    n, m, _ = Q.shape
    tier = (rng.random(n) < MID_SHARE).astype(int)
    mid = np.where(tier == 1)[0]
    cell = np.floor(Q[mid, 0] / (CLUMP_MM * MM) + rng.random(3)).astype(np.int64)
    key = (cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) ^ (cell[:, 2] * 83492791)
    uk, cl = np.unique(key, return_inverse=True)
    P = Q[mid]
    good = ~np.isnan(P[:, :, 0])
    P0 = np.where(good[:, :, None], P, 0.0)
    cnt = np.zeros((len(uk), m)); np.add.at(cnt, cl, good.astype(float))
    mean = np.zeros((len(uk), m, 3)); np.add.at(mean, cl, P0)
    mean /= np.maximum(cnt[:, :, None], 1.0)
    full = cnt >= np.maximum(2, 0.6 * cnt[:, :1])            # (where most of the clump still runs: not past a trim)
    t = np.linspace(0, 1, m)[None, :]
    w = MID_CLUMP * SF.sm(CLUMP_OVER[0], CLUMP_OVER[1], t) * full[cl] * good
    d = w[:, :, None] * (np.where(good[:, :, None], mean[cl], 0.0) - P0)
    dl = np.linalg.norm(d, axis=2, keepdims=True)
    P = P + d * np.minimum(1.0, MOVE_MAX_MM * MM / np.maximum(dl, 1e-12))
    P[~good] = np.nan
    move = np.linalg.norm(np.nan_to_num(P - Q[mid]), axis=2).max(1) / MM
    Q[mid] = P
    rep = dict(mid_fibres=int(len(mid)), clumps=int(len(uk)), hairs_per_clump=round(float(len(mid) / len(uk)), 1),
               move_mm_median=round(float(np.median(move)), 1), move_mm_p95=round(float(np.percentile(move, 95)), 1))
    return Q, tier, rep


# Sleek, pulled-back hair (John, 2026-11-30, two photos of slicked-back fronts: "it should not look like spikes, there
# should be structure"; "missing the fuzzy inner layer"). What the photos show over the front and top: the comb's
# lanes, broad smooth bands running back to the tie, each a lighter crest with a darker, softer seam between, and no
# scalp anywhere; the seams are not bare, a dark fuzz of finer, looser hair lies under them. The groomers build it the
# same way: a base layer first, thick so "it covers the scalp completely, with no visible gaps" (Marmoset, Sorici), then
# the clumps over it, clumping being what "makes the most significant contribution to the natural look" (SideFX,
# Matthews), and fine strays to break the surface (Marmoset; Games Artist, Sykutera). Undersides and the hair at the
# scalp are darker (Budgetpixel). So:
#   - INNER: INNER_SHARE of the hair lies closer to the skin (INNER_LIFT of its height over the bed), unclumped and
#     frizzed (FRIZZ_MM across the flow over FRIZZ_WAVE_MM), and the page draws it as the mid tier (darker, matte,
#     opaque, wider): the fuzzy inner layer.
#   - TOP: the rest is combed into LANES round the tie (the comb's teeth: each hair keeps its lane by the way it
#     arrives at the tie, so lanes never cross), drawn LANE_GATHER of the way to its lane's middle, growing in from
#     LANE_IN_MM off the root and let go again near the tie, where the funnel gathers it. Its lane is its tone (ids).
# DRAFT amounts, by eye against the photos.
INNER_SHARE = 0.4
INNER_LIFT = 0.45
FRIZZ_MM = 0.6
FRIZZ_WAVE_MM = 6.0
LANES = 40               # round the tie: about 14 mm wide at the front hairline (the photos' crests: 8 to 15 mm; 64 lanes,
                         # 9 mm, read as fine stripes, not bands, round 18)
LANE_GATHER = 0.25      # (0.55 drew each lane into a tuft: notches along the crown's outline from the front)
LANE_IN_MM = (2.0, 18.0)
LANE_OUT_MM = (35.0, 12.0)   # let go between these distances from the tie's middle
# Each lane lies as a low round ridge: its hairs' normals tilt across it (LANE_TILT at its sides), so a lane catches
# the light along its crest and turns away at its seams, and the seam hairs are LANE_SEAM darker (the dark grooves
# between the photos' combed bands, John 2026-11-30: "it should not look like spikes, there should be structure").
# DRAFT, by eye.
LANE_TILT = 0.9
LANE_SEAM = 0.5


def sleek(paths, sel, shell, tie_c, tie_axis, seed=23):
    """paths (n, m, 3) nan-padded; sel: the tied hair. Returns (paths, tier per fibre: 1 inner, 0 top, lane per fibre
    (-1 none), tilt per node (n, m, 3: added to the hair's normal), crest per fibre (1 the lane's middle, 1 -
    LANE_SEAM its seams), report)."""
    import stage_cache as SC
    Q = np.array(paths, float)
    n, m, _ = Q.shape
    idx = np.where(sel)[0]
    pk = SC.point_keys(Q[idx, 0])
    inner = SC.unit_hash(pk, seed) < INNER_SHARE
    tier = np.zeros(n, int); tier[idx[inner]] = 1
    lane = np.full(n, -1)
    tilt = np.zeros((n, m, 3)); crest = np.ones(n)
    ax = np.asarray(tie_axis, float); ax /= np.linalg.norm(ax)
    e1 = np.cross(ax, [0.0, 1.0, 0.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
    rl = SC.unit_hash(np.arange(LANES), seed + 1)                      # uneven lanes, fixed (not drawn from a stream)
    cuts = np.cumsum(0.6 + 0.8 * rl); cuts = cuts / cuts[-1] * 2 * np.pi - np.pi
    cuts = np.r_[cuts[-1] - 2 * np.pi, cuts]
    moves, frz = [], []
    for k, i in enumerate(idx):
        p = Q[i]; ok = ~np.isnan(p[:, 0]); q = p[ok]
        if len(q) < 4:
            continue
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))] / MM
        dt = np.linalg.norm(q - tie_c, axis=1) / MM
        kt = int(np.argmin(dt))
        U = q - SF.CENTRE; U /= np.linalg.norm(U, axis=1, keepdims=True)
        Nn = shell.normals(U)
        tg = np.gradient(q, axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
        b = np.cross(tg, Nn); b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
        on = (np.arange(len(q)) <= kt) * SF.sm(LANE_OUT_MM[1], LANE_OUT_MM[0], dt)      # (on over the head, off at the tie)
        if inner[k]:
            rb = shell.radius(U); r = np.linalg.norm(q - SF.CENTRE, axis=1)
            h = np.maximum(r - rb, 0.0)
            low = (1 - INNER_LIFT) * h * on
            ph = 2 * np.pi * SC.unit_hash(pk[k:k + 1], seed + 2)[0]
            fz = FRIZZ_MM * MM * SF.sm(1.0, 6.0, s) * on * np.sin(2 * np.pi * s / FRIZZ_WAVE_MM + ph) \
                * (0.6 + 0.4 * np.sin(2 * np.pi * s / (3.7 * FRIZZ_WAVE_MM) + 2 * ph))
            d = -Nn * low[:, None] + b * fz[:, None]
            frz.append(float(np.abs(fz).max() / MM))
        else:
            vt = q[kt] - tie_c
            th = np.arctan2(vt @ e2, vt @ e1)
            j = int(np.searchsorted(cuts, th) - 1); j = min(max(j, 0), LANES)
            half = 0.5 * (cuts[j + 1] - cuts[j]); x = (th - cuts[j]) / half - 1          # -1..1 across its lane
            lane[i] = j % LANES
            v = q - tie_c
            rho = np.linalg.norm(v - np.outer(v @ ax, ax), axis=1)
            eth = np.cross(ax, v); eth -= (eth * Nn).sum(1, keepdims=True) * Nn
            eth /= np.maximum(np.linalg.norm(eth, axis=1, keepdims=True), 1e-12)
            g = LANE_GATHER * SF.sm(LANE_IN_MM[0], LANE_IN_MM[1], s) * on
            d = -eth * (x * half * rho * g)[:, None]
            tl = np.zeros((m, 3)); tl[ok] = -eth * (x * LANE_TILT * SF.sm(LANE_IN_MM[0], LANE_IN_MM[1], s) * on)[:, None]
            tilt[i] = tl
            crest[i] = 1 - LANE_SEAM * x * x
        for _ in range(3):
            d[1:-1] = 0.25 * d[:-2] + 0.5 * d[1:-1] + 0.25 * d[2:]
        d[0] = 0.0
        q = q + d
        moves.append(float(np.linalg.norm(d, axis=1).max() / MM))
        p[ok] = q; Q[i] = p
    rep = dict(inner=int(inner.sum()), top=int((~inner).sum()), lanes=LANES, move_mm_median_p95=[round(float(np.median(moves)), 2),
               round(float(np.percentile(moves, 95)), 2)], frizz_mm_median=round(float(np.median(frz)), 2) if frz else 0)
    return Q, tier, lane, tilt, crest, rep
