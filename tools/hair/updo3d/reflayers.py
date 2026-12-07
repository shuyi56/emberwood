"""Inner hair layers under a reference's card strands: hairs rooted over the whole scalp that follow the cards' flow.

A card hairstyle is surface sheets. Real hair is rooted everywhere on the scalp, and the visible surface is only the
top of a layer several hairs deep (hair-rebuild/ranger-foundations.md: scalp, growth field, strands). Here:

  flow      the cap's card strands (tools/hair/updo3d/refguides.py), each turned to run toward the bun, give a
            direction and a height above the scalp at every one of their points;
  rooted    from every scalp root a line is walked along that direction over the scalp (STEP_MM at a time, the
            direction the 1/d^2 mean of the K nearest strand points, kept in the scalp's tangent plane), until it
            reaches the bun's ball, runs out of flow or reaches MAX_MM;
  layers    each hair lies at its own share lam (LAYER_MIN to 1, even) of the card surface's height there, rising
            from the scalp over RISE_MM: so the hair fills the depth under the cards, and the top hairs lie in them;
  bun       the bun's card strands copied inward toward the bun's middle at BUN_SHELLS of its radius: the coil's
            inner turns, which the cards (its skin) do not model.
"""
import numpy as np
from scipy.spatial import cKDTree

import scalp_field as SF

STEP_MM = 3.0
MAX_MM = 420.0
K = 16                 # the flow at a point is the mean of this many nearest strand points: one card's edge does not steer a hair
FAR_MM = 28.0          # no card strand within this of a root or a step: no flow there, the hair stops
RISE_MM = 15.0         # SOURCED: hair leaves the scalp at its follicle angle and is laid flat within 1-2 cm (ranger-foundations)
LAYER_MIN = 0.12
SMOOTH_MM = 24.0        # SOURCED: a lone hair holds a shape over about 45 mm (ponytail recipe); bends shorter than half that are not hair
BUN_SHELLS = (0.86, 0.72, 0.58)
# the nape and behind the ear (John on b07-b09, "the inner layer"): scalp_field's hairline there is PROVISIONAL (NAPE_Z
# 0.30, no source) and stood 20-56 mm above where the reference's solid cards lie on the skin. MEASURED on the
# reference (b09-inner-rootmap): the lowest solid-card hair on the skin is at 0.215-0.255 HH, median 0.236, round the
# back from 2.29 to 3.08 rad (bins hidden by the bun excluded). The updo's scalp goes down to that line behind the ear.
NAPE_LINE_Z = 0.236
# behind the auricle the reference's solid cards lie on the skin from 0.267-0.293 HH (bins 1.37-1.90 rad, b10 measure);
# scalp_field's knots leave the skin bare below 0.58 HH at 1.81 rad (just behind the auricle) and 0.395 at 2.06: the
# bald patch behind the ear in the side view (John on b09). The line runs 0.28 behind the ear to NAPE_LINE_Z at the back.
NAPE_LINE = ((1.85, 0.28), (2.30, NAPE_LINE_Z), (3.15, NAPE_LINE_Z))
NAPE_FROM_TH, NAPE_FULL_TH = 1.78, 1.92   # rad: from the back of the auricle (scalp_field's knot at 1.81), full by 1.92
BUN_STOP = 0.8           # a hair from outside the bun ends at this share of the bun's radius (its outer turns)
BUN_STOP_UNDER = 0.55    # a hair rooted under the bun runs up the nape and ends here, under the bun's base
TO_BUN_REACH = 2.5       # with no card within FAR_MM, a hair within this many bun radii heads for the bun (all hair goes to the tie)
NAPE_LIFT_MM = 4.0       # nape hairs lie within this of the skin, as the reference's cards there do (the measured set)
HAIR_DRAWN_MM = 0.18    # the drawn hair's width (radius 0.09 mm in build.py); the count is matched to the card's ink at this width
END_STAGGER_MM = 40.0   # MEASURED on the reference cap cards: neighbouring strands (2.5 mm apart) start 18.5 mm and end 23.2 mm
                        # apart at the median; uniform cuts of 0-40 mm give the same spread (median of |U-U'| = 0.29 x 40 = 12, plus
                        # the guides' own stagger). Capped at END_MAX_SHARE of the strand
END_MAX_SHARE = 0.35
ROOT_ON_SKIN_MM = 2.0   # a strand starting nearer the skin than this grows from the scalp: its start is kept


def flow_samples(cap_guides, bun_centre, surf):
    Q, T, Hh = [], [], []
    for g in cap_guides:
        g = g[np.isfinite(g[:, 0])]
        if len(g) < 4:
            continue
        if np.linalg.norm(g[0] - bun_centre) < np.linalg.norm(g[-1] - bun_centre):
            g = g[::-1]                               # every cap hair runs to the bun
        t = SF.unit(np.gradient(g, axis=0))
        q = g - SF.CENTRE; r = np.linalg.norm(q, axis=1)
        Q.append(g); T.append(t); Hh.append(r - surf.radius(q / r[:, None]))
    return np.concatenate(Q), np.concatenate(T), np.maximum(np.concatenate(Hh), 1.0 * SF.MM)


def nape_roots(roots, surf, hairline, seed=5):
    """Scalp roots between scalp_field's hairline and NAPE_LINE_Z behind the ears, at the existing roots' spacing."""
    from scipy.spatial import cKDTree as KD
    sp = np.median(KD(roots).query(roots, k=2)[0][:, 1])
    n = 200000; k = np.arange(n) + 0.5; z = 1 - 2 * k / n; aa = np.pi * (1 + 5 ** 0.5) * k
    U = np.c_[np.sqrt(1 - z * z) * np.cos(aa), np.sqrt(1 - z * z) * np.sin(aa), z]
    P = surf.point(U); th = np.abs(SF.theta(P))
    w = np.clip((th - NAPE_FROM_TH) / (NAPE_FULL_TH - NAPE_FROM_TH), 0, 1); w = w * w * (3 - 2 * w)
    line = np.interp(th, [a for a, _ in NAPE_LINE], [b for _, b in NAPE_LINE])
    top = hairline(SF.theta(P)); low = top + (np.minimum(line, top) - top) * w
    # never on the ear: the auricle stands off the skull, so a point whose radius is well over its neighbours' is ear
    from scipy.ndimage import uniform_filter1d
    q = P - SF.CENTRE; rr = np.linalg.norm(q, axis=1); sm = surf.radius(SF.unit(q * np.array([0.92, 1.0, 1.0])))
    ear = (rr - sm) * SF.HH_MM > 4.0
    cand = P[(P[:, 2] < top) & (P[:, 2] >= low) & (w > 0) & ~ear]
    rng = np.random.default_rng(seed); cand = cand[rng.permutation(len(cand))]
    tree = KD(roots); keep = []
    for c in cand:                                    # dart throwing at the scalp's own spacing
        if tree.query(c)[0] >= sp and (not keep or np.min(np.linalg.norm(np.array(keep) - c, axis=1)) >= sp):
            keep.append(c)
    return np.array(keep).reshape(-1, 3)


def rooted(roots, surf, Q, T, Hh, bun_centre, bun_radius, seed=3, to_bun=None):
    tree = cKDTree(Q)
    n = len(roots)
    U = SF.unit(roots - SF.CENTRE)
    lam = LAYER_MIN + (1 - LAYER_MIN) * np.random.default_rng(seed).permutation(n) / max(n - 1, 1)
    steps = int(MAX_MM / STEP_MM)
    path = np.full((n, steps + 1, 3), np.nan)
    alive = np.ones(n, bool)
    P = surf.point(U)
    d0, _ = tree.query(P)
    to_bun = np.zeros(n, bool) if to_bun is None else to_bun.copy()
    near_bun = np.linalg.norm(P - bun_centre, axis=1) < TO_BUN_REACH * bun_radius
    to_bun |= (d0 * SF.HH_MM >= FAR_MM) & near_bun
    alive &= (d0 * SF.HH_MM < FAR_MM) | to_bun
    stop_r = np.where(np.linalg.norm(P - bun_centre, axis=1) < BUN_STOP * bun_radius, BUN_STOP_UNDER, BUN_STOP) * bun_radius
    for s in range(steps + 1):
        idx = np.flatnonzero(alive)
        if not len(idx):
            break
        p = P[idx]; u = SF.unit(p - SF.CENTRE)
        d, j = tree.query(p + u * 0.01, k=K)                     # a little above the skin, where the strands are
        w = 1.0 / np.maximum(d, 1e-4) ** 2; w /= w.sum(1, keepdims=True)
        dirn = (T[j] * w[..., None]).sum(1); henv = (Hh[j] * w).sum(1)
        tb = to_bun[idx]
        if tb.any():
            # under and beside the bun the cards' flow runs down into it from above: a nape hair goes up to it instead
            dirn[tb] = SF.unit(bun_centre - p[tb]); henv[tb] = np.minimum(henv[tb], NAPE_LIFT_MM * SF.MM)
        ramp = np.clip(s * STEP_MM / RISE_MM, 0, 1); ramp = ramp * ramp * (3 - 2 * ramp)
        path[idx, s] = p + u * (lam[idx] * henv * ramp)[:, None]
        dirn = dirn - u * (dirn * u).sum(1, keepdims=True)
        nd = np.linalg.norm(dirn, axis=1)
        stop = ((d[:, 0] * SF.HH_MM > FAR_MM) & ~tb) | (nd < 0.2) | (np.linalg.norm(path[idx, s] - bun_centre, axis=1) < stop_r[idx])
        q = p + dirn / np.maximum(nd, 1e-9)[:, None] * STEP_MM * SF.MM
        P[idx] = surf.point(SF.unit(q - SF.CENTRE))
        alive[idx[stop]] = False
    keep = np.isfinite(path[:, :, 0]).sum(1) >= 6
    path = path[keep]
    # the skin under the walk is the head export's points interpolated by direction: fine on the face, coarse and
    # terraced on the scalp, and every hair crossing a terrace stepped with it (b04/b05: a braid-like ripple along
    # the hairline). A hair is stiffer than that: its bends are smoothed over SMOOTH_MM, root and tip held.
    w = max(1, int(round(SMOOTH_MM / STEP_MM / 2)))
    for i in range(len(path)):
        m = int(np.isfinite(path[i, :, 0]).sum()); g = path[i, :m]
        for _ in range(3):
            c = np.cumsum(np.r_[np.zeros((1, 3)), g], axis=0)
            lo = np.maximum(np.arange(m) - w, 0); hi = np.minimum(np.arange(m) + w + 1, m)
            k = np.minimum(np.arange(m) - lo, hi - 1 - np.arange(m))          # a symmetric window, shrinking to the ends
            lo2 = np.arange(m) - k; hi2 = np.arange(m) + k + 1
            g = (c[hi2] - c[lo2]) / (hi2 - lo2)[:, None]
        path[i, :m] = g
    return path, lam[keep]


SHAFT_MM = 0.08          # a real shaft, 80 um [LS20], the width the outer layer is drawn at (radius 0.04 mm in build.py)
CAP_COVER = 3.3          # the outer layer's hair area over what the card ink gives. MEASURED (b13 colour-coded layers): the
                         # ink's hairs are 1006 cm2 over about 820 cm2 of covered skin, 1.2 layers deep, so a share
                         # exp(-1.2) = 30% of the shell is open before clumping and the inner layer was the front-most
                         # hair in 55-70% of the outer layer's pixels. 4 layers deep leaves exp(-4) = 2% open: 4 / 1.2.


def card_hairs(guides, card, ink_mm2, surf, spacing_mm=2.5, seed=11, min_hairs=1, width_mm=None, cover=1.0):
    """Every hair a card's strand stands for, as its own curve: the number from the card's ink (ink / (drawn width x
    the card's strand length)), each hair spread across the strand's band of the card (spacing_mm wide, a third of
    that in depth), and each cut at its start (unless it grows from the skin) and its tip by its own random amount.
    Duplicating one guide 90 times inside 2 mm made each strand a rod with a square end (John on b08)."""
    rng = np.random.default_rng(seed)
    n = np.isfinite(guides[:, :, 0]).sum(1)
    L = np.array([np.linalg.norm(np.diff(g[:m], axis=0), axis=1).sum() for g, m in zip(guides, n)]) * SF.HH_MM
    out, src = [], []
    for c in np.unique(card):
        idx = np.flatnonzero(card == c)
        per = cover * ink_mm2[c] / ((width_mm or HAIR_DRAWN_MM) * max(L[idx].sum(), 1e-6))
        for i in idx:
            g = guides[i, :n[i]]
            if len(g) < 4:
                continue
            k = max(min_hairs, int(rng.poisson(per)))
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))] * SF.HH_MM
            t = SF.unit(np.gradient(g, axis=0)); r = SF.unit(g - SF.CENTRE)
            across = SF.unit(np.cross(t, r)); deep = SF.unit(np.cross(across, t))
            q0 = g[0] - SF.CENTRE; on_skin = (np.linalg.norm(q0) - float(surf.radius(SF.unit(q0[None]))[0])) * SF.HH_MM < ROOT_ON_SKIN_MM
            cap_ = min(END_STAGGER_MM, END_MAX_SHARE * s[-1])
            for _ in range(k):
                a0 = 0.0 if on_skin else rng.uniform(0, cap_); a1 = s[-1] - rng.uniform(0, cap_)
                if a1 - a0 < 6.0:
                    continue
                ss = np.linspace(a0, a1, max(4, int((a1 - a0) / 2.0) + 1))
                h = np.c_[[np.interp(ss, s, g[:, j]) for j in range(3)]].T
                aa = np.c_[[np.interp(ss, s, across[:, j]) for j in range(3)]].T; dd = np.c_[[np.interp(ss, s, deep[:, j]) for j in range(3)]].T
                u = rng.uniform(-0.5, 0.5) * spacing_mm * SF.MM; v = rng.uniform(-0.5, 0.5) * spacing_mm / 3 * SF.MM
                out.append(h + aa * u + dd * v); src.append(i)
    m = max(len(h) for h in out); P = np.full((len(out), m, 3), np.nan)
    for j, h in enumerate(out):
        P[j, :len(h)] = h
    return P, np.array(src)


SETTLE_CLEAR_MM = 2.0     # the bun rests this far off the skin (a few hairs' depth)
SETTLE_MAX_DEG = 25.0


def settle_bun(bun, skin, skin_n, bun_centre, step_deg=0.5):
    """The bun hangs from where it meets the head and swings down onto the neck under its own weight: turn it about
    a horizontal axis (across the head) through its contact with the skin, lower part toward the neck, until the
    lower half rests SETTLE_CLEAR_MM off the skin. The reference's bun rests on a neck that leans back under it
    (50 deg); on the Warden's more upright neck (30 deg) the same bun touched only at its upper front and its lower
    half hung in the air (John on b11, "does not settle on the neck")."""
    tree = cKDTree(skin)
    P = bun.reshape(-1, 3); ok = np.isfinite(P[:, 0]); X = P[ok]
    def gap(Y):
        d, j = tree.query(Y, k=6); c = skin[j].mean(1); n = SF.unit(skin_n[j].mean(1))
        return ((Y - c) * n).sum(1)
    g0 = gap(X)
    hinge = X[np.argsort(g0)[:max(20, len(X) // 500)]].mean(0)          # where the bun meets the head now
    low = X[:, 2] < bun_centre[2]
    best = 0.0
    for k in range(1, int(SETTLE_MAX_DEG / step_deg) + 1):
        a = np.radians(k * step_deg)
        # about the x axis through the hinge; the sign that brings the part below the hinge forward (toward -y)
        c, s_ = np.cos(a), np.sin(a)
        Y = X - hinge; Yr = np.c_[Y[:, 0], c * Y[:, 1] + s_ * Y[:, 2], -s_ * Y[:, 1] + c * Y[:, 2]] + hinge
        if np.percentile(gap(Yr[low]), 1) * SF.HH_MM < SETTLE_CLEAR_MM:
            break
        best = k * step_deg
    a = np.radians(best); c, s_ = np.cos(a), np.sin(a)
    Y = X - hinge; X2 = np.c_[Y[:, 0], c * Y[:, 1] + s_ * Y[:, 2], -s_ * Y[:, 1] + c * Y[:, 2]] + hinge
    out = P.copy(); out[ok] = X2
    return out.reshape(bun.shape), dict(settle_deg=best, hinge=hinge.round(4).tolist(),
                                        lower_gap_mm_p1_before=float(np.percentile(g0[low], 1) * SF.HH_MM), lower_gap_mm_p1_after=float(np.percentile(gap(X2[low]), 1) * SF.HH_MM))


BRUSH_CLEAR_MM = 0.5     # a wisp brushing the neck lies this far off the skin (about six shafts of 80 um)
BRUSH_REACH_MM = 30.0    # below the jaw, a wisp nearer the skin than this falls onto it (it hangs against the neck)
BRUSH_TOP_Z = 0.30       # HH: from the earlobe's height down (EAR_BOTTOM 0.365 less a margin), where wisps meet the neck
BRUSH_RAMP_MM = 20.0     # for a hair rooted in the skin the pull grows over this much of the strand, so the root stays
BRUSH_BUN_FADE = 0.15    # bun radii: the pull fades to nothing over this distance outside the bun's surface (hair entering it)


def brush_neck(strands, skin, skin_n, iters=6, bun=None, down_only=False):
    """Hair on the neck lies on the neck: each point below BRUSH_TOP_Z within BRUSH_REACH_MM of the skin is laid at
    BRUSH_CLEAR_MM off it (a hair hanging past the neck rests on it under gravity), then the strand is smoothed and
    given back its length. A strand that starts in the air (a card's wisp, not rooted) is moved whole; one rooted in
    the skin keeps its root. bun=(centre, radius) leaves hair alone where it runs into the bun. down_only never lifts
    a hair that is already nearer the skin. On the Warden's neck the reference's wisps stood 15 mm off the skin under
    the ear (b12), John: "not brushing the neck"; the first pass (b13) ramped every strand in over 20 mm from its
    start, so wisps that start in the air kept standing off (b14: p90 5.4 mm, worst 18.6), John: "push in more"."""
    tree = cKDTree(skin)
    out = strands.copy(); moved = 0
    for i in range(len(out)):
        m = int(np.isfinite(out[i, :, 0]).sum())
        if m < 4 or np.nanmin(out[i, :m, 2]) > BRUSH_TOP_Z:
            continue
        g = out[i, :m].copy(); L0 = np.linalg.norm(np.diff(g, axis=0), axis=1)
        s_ = np.r_[0.0, np.cumsum(L0)] * SF.HH_MM
        d0, j0 = tree.query(g[:1], k=6); rooted = float(((g[0] - skin[j0[0]].mean(0)) * SF.unit(skin_n[j0[0]].mean(0)[None])[0]).sum()) * SF.HH_MM < ROOT_ON_SKIN_MM
        for it in range(iters):
            d, j = tree.query(g, k=6); c = skin[j].mean(1); n = SF.unit(skin_n[j].mean(1))
            gap = ((g - c) * n).sum(1)
            w = np.clip((BRUSH_TOP_Z - g[:, 2]) / 0.05, 0, 1)
            if rooted:
                w = w * np.clip(s_ / BRUSH_RAMP_MM, 0, 1)
            if bun is not None:
                w = w * np.clip((np.linalg.norm(g - bun[0], axis=1) / bun[1] - 1.0) / BRUSH_BUN_FADE, 0, 1)
            near = (gap * SF.HH_MM < BRUSH_REACH_MM)
            tgt = np.where(near, BRUSH_CLEAR_MM * SF.MM, gap)
            if down_only:
                tgt = np.minimum(tgt, np.maximum(gap, 0.0))
            else:
                tgt = np.maximum(tgt, BRUSH_CLEAR_MM * SF.MM)                   # never inside the skin
            g = g + n * ((tgt - gap) * w)[:, None]
            if it < iters - 1:
                for _ in range(2):                                               # a hair is smooth
                    g[1:-1] = 0.25 * g[:-2] + 0.5 * g[1:-1] + 0.25 * g[2:]
            # give back the length, segment by segment from the root
            for k in range(1, m):
                v = g[k] - g[k - 1]; g[k] = g[k - 1] + v / max(np.linalg.norm(v), 1e-12) * L0[k - 1]
        if np.abs(g - out[i, :m]).max() * SF.HH_MM > 0.5:
            moved += 1
        out[i, :m] = g
    return out, moved


MIN_BEND_MM = 5.0        # the tightest bend a hair is drawn with: a curl of 10 mm across (tight curly hair, type 3 curl
                         # diameters are about a marker's width, 10 mm). Straight hair bends far more gently; a sharper
                         # turn than this in a strand is a break in the polyline, not a curl.


def relax_kinks(strands, min_bend_mm=None, max_iter=400):
    """No hair turns sharper than a bend of MIN_BEND_MM: where the turn between two steps is more than step / radius,
    the points round it are smoothed until it is not (the root stays, the rest of the strand is untouched). The card
    tracker steps sideways between two painted wisps (67 of 612 reference guides turn over 60 deg in one step) and
    brushing onto the skin folded strands near the ear, where the nearest skin jumps from ear to neck (180 deg
    zigzags, John on b15: "the one broken strand on the front"). Returns (strands, number changed, worst turn before
    and after in degrees)."""
    R = (min_bend_mm or MIN_BEND_MM) * SF.MM
    out = strands.copy(); changed = 0; worst0 = 0.0; worst1 = 0.0

    def turns(g):
        d = np.diff(g, axis=0); L = np.linalg.norm(d, axis=1); t = d / np.maximum(L, 1e-12)[:, None]
        a = np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1))
        return a, np.minimum(1.0, 0.5 * (L[1:] + L[:-1]) / R) * 1.15           # the turn allowed over that step, radians
    for i in range(len(out)):
        m = int(np.isfinite(out[i, :, 0]).sum())
        if m < 5:
            continue
        g = out[i, :m].copy(); a, lim = turns(g); worst0 = max(worst0, float(a.max()))
        if not (a > lim).any():
            worst1 = max(worst1, float(a.max())); continue
        changed += 1
        for _ in range(max_iter):
            bad = np.flatnonzero(a > lim) + 1
            if not len(bad):
                break
            mk = np.zeros(m, bool)
            for o_ in range(-3, 4):
                mk[np.clip(bad + o_, 1, m - 2)] = True
            sm = g.copy(); sm[1:-1] = 0.25 * g[:-2] + 0.5 * g[1:-1] + 0.25 * g[2:]
            g[mk] = sm[mk]
            a, lim = turns(g)
        # even steps again along the smoothed line (smoothing bunches the points at the old kink)
        s_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
        ss = np.linspace(0, s_[-1], m); g = np.c_[[np.interp(ss, s_, g[:, j]) for j in range(3)]].T
        worst1 = max(worst1, float(turns(g)[0].max()))
        out[i, :m] = g
    return out, changed, (float(np.degrees(worst0)), float(np.degrees(worst1)))


# MEASURED on the Warden's eye meshes (head_mesh_export, the two 6,543-point eyeballs): centre |x| 0.1445, half-width
# 0.0555 (24.3 mm across), z 0.486 to 0.595, front of the ball y -0.39, back -0.275. In head heights.
EYE_X, EYE_HALF_W, EYE_Z0, EYE_Z1, EYE_BACK_Y = 0.1445, 0.0555, 0.486, 0.595, -0.20
EYE_MARGIN_MM = 2.0      # the loose layer's noise in build.py is 0.8 mm; a strand this near the eye's edge still reads as on it


def clear_eyes(strands):
    """No strand hangs across an eye (John on b16: "remove the strands crossing over the middle of the eye"; the
    reference lets its fringe wisps cross the face, his instruction overrides it). A strand with any point in front of
    an eyeball's outline, seen from the front, is taken out whole: cutting it at the brow would leave a stub pointing
    at the eye. Returns (strands kept, number removed)."""
    mg = EYE_MARGIN_MM * SF.MM
    x, y, z = strands[..., 0], strands[..., 1], strands[..., 2]
    with np.errstate(invalid='ignore'):
        over = (np.abs(np.abs(x) - EYE_X) < EYE_HALF_W + mg) & (z > EYE_Z0 - mg) & (z < EYE_Z1 + mg) & (y < EYE_BACK_Y)
    hit = over.any(1)
    return strands[~hit], int(hit.sum())


CROWN_LOOP_Z = 0.9          # a root above this height (HH) is on the top of the head
CROWN_LOOP_RISE_MM = 6.6     # a hair from there that climbs this far above its own root loops at the crown
CROWN_TIP_Z = 0.75           # a hair from there that also ends above this height ends on the crown: a short tuft


def clear_crown_loops(strands):
    """No loose hair loops up off the top of the head (John on m03: "fix the parting of the hair and that artifact",
    circling the part: 13 of the 923 loose wisps, rooted 9 to 21 mm to her left on the part, rose 6.6 mm or more
    over their roots in tight curls). A lone hair holds a shape over only 4.5 cm (ponytail recipe, bending stiffness),
    so on a head of straight hair pulled back to a bun nothing holds a curl standing on the crown; the reference's
    crown lies flat. Also taken out (m04, the tuft left at the top of the part): loose hairs rooted on the top that end
    on the crown, above CROWN_TIP_Z: 19 short wisps 54 to 89 mm long rooted along the part at x +19 to +21 mm, and a few
    from 4 to 12 mm, which stood up as a tuft instead of reaching the bun. The strand is taken out whole. Returns
    (strands kept, number removed)."""
    ok = np.isfinite(strands[..., 2])
    first = ok.argmax(1)
    z0 = strands[np.arange(len(strands)), first, 2]
    with np.errstate(invalid='ignore'):
        zmax = np.nanmax(strands[..., 2], axis=1)
    last = ok.shape[1] - 1 - ok[:, ::-1].argmax(1)
    zt = strands[np.arange(len(strands)), last, 2]
    hit = (z0 > CROWN_LOOP_Z) & ((zmax > z0 + CROWN_LOOP_RISE_MM * SF.MM) | (zt > CROWN_TIP_Z))
    return strands[~hit], int(hit.sum())


CHEEK_KEEP = 7               # loose locks left hanging below the eyes beside her right cheek: the reference front
                             # (refA/views/front.png) shows 7, 7, 5, 5, 4 dark strands crossing rows from the eye
                             # (y 430) to the mouth (y 580) beside her right cheek
CHEEK_CUT_Z = 0.60           # the others end above this height (HH): the top of the eye (EYE_Z1 0.595)
CHEEK_STAGGER_MM = 15.0      # their ends staggered up to this far above it, as a layered cut's soft ends
CHEEK_SIDE_X = -0.20         # beside her right cheek: x below this (HH), and in front of the ear's back (y < CHEEK_BACK_Y)
CHEEK_BACK_Y = 0.15          # m05: with y < 0 the wisps hanging over the ear stayed (seen from the front they hang by the cheek)


def thin_cheek_wisps(strands, seed=5):
    """Fewer loose hairs hanging by her right cheek (John on m04: "too messy on the left"): 94 of the 870 loose wisps
    hung below her eyes there, each drawn 5 hairs wide, a veil to the jaw, where the reference has a clean side and
    about 7 strands. CHEEK_KEEP of them, spread evenly across the side, keep their length; the rest are cut above
    the eye with staggered ends, so the pieces still frame the face from the part and the temple. Returns (strands,
    number kept long, number cut)."""
    rng = np.random.default_rng(seed)
    x, y, z = strands[..., 0], strands[..., 1], strands[..., 2]
    with np.errstate(invalid='ignore'):
        low = (x < CHEEK_SIDE_X) & (y < CHEEK_BACK_Y) & (z < CHEEK_CUT_Z)
    hang = np.where(low.any(1))[0]
    if len(hang) <= CHEEK_KEEP:
        return strands, len(hang), 0
    with np.errstate(invalid='ignore'):
        xl = np.array([np.nanmean(np.where(low[i], x[i], np.nan)) for i in hang])
    order = hang[np.argsort(xl)]
    keep = set(order[np.round(np.linspace(0, len(order) - 1, CHEEK_KEEP)).astype(int)].tolist())
    out = strands.copy(); cut = 0
    for i in hang:
        if i in keep:
            continue
        zc = CHEEK_CUT_Z + rng.random() * CHEEK_STAGGER_MM * SF.MM
        with np.errstate(invalid='ignore'):
            below = np.where((z[i] < zc) & (x[i] < CHEEK_SIDE_X + 0.05) & (y[i] < CHEEK_BACK_Y + 0.05))[0]
        if len(below):
            out[i, below[0]:] = np.nan; cut += 1
    return out, len(keep), cut


PART_FILL_X_MM = (13.0, 35.0)   # her left of the part, where the cap was thin (d02): x from the part (13 to 21 mm) out
PART_FILL_TOP_Z = 0.72          # HH: on the top and front of the head, above the temple
PART_FILL_FRONT_Y = -0.25       # HH: rooted in front of this (the lock's band in d02's sections lies at y -60 to -85 mm)
PART_FILL_COPIES = 2            # d02 measured 606 cap + 76 under hairs crossing the band against 1586 + 817 beside it,
                                # 3.5x thinner: two more copies of each cap hair rooted there make it 3x
PART_FILL_MM = 1.2              # a copy lies within this of its hair (build.py CAP dup_mm, Duplicate Hair Curves' radius)
PART_FILL_GROW_MM = 10.0        # and grows out to it over the first 10 mm, so the root stays in the scalp
                                # (groom_full_render.fibres' copies)


def fill_part_cap(cap, seed=7):
    """More cap hair beside the part on her left (John on m05, "black lock is still there"; d02: the cap there was 3.5x
    thinner than beside it, so the loose locks' shadow fell on a few hairs and the scalp behind them). Each cap hair
    rooted in the band gets PART_FILL_COPIES copies, offset across it. Returns (cap, number added)."""
    rng = np.random.default_rng(seed)
    ok = np.isfinite(cap[..., 0]); first = ok.argmax(1)
    R = cap[np.arange(len(cap)), first]
    band = np.where((R[:, 0] * SF.HH_MM > PART_FILL_X_MM[0]) & (R[:, 0] * SF.HH_MM < PART_FILL_X_MM[1])
                    & (R[:, 2] > PART_FILL_TOP_Z) & (R[:, 1] < PART_FILL_FRONT_Y))[0]
    new = []
    for i in band:
        g = cap[i]; m = ok[i]
        p = g[m]
        if len(p) < 3:
            continue
        sl = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] * SF.HH_MM
        T = SF.unit(np.gradient(p, axis=0))
        out_ = SF.unit(p - np.array([SF.AXIS[0], SF.AXIS[1], 0.55]))
        side = SF.unit(np.cross(T, out_))
        for c in range(PART_FILL_COPIES):
            a = (rng.random() * 2 - 1) * PART_FILL_MM * SF.MM
            q = g.copy(); q[m] = p + side * (a * np.clip(sl / PART_FILL_GROW_MM, 0, 1))[:, None]
            new.append(q)
    return (np.concatenate([cap, np.array(new)]) if new else cap), len(new)


LAY_CLEAR_MM = 0.5     # a loose lock lies this far over the cap's surface (BRUSH_CLEAR_MM: combed hair rests on the hair)
LAY_REACH_MM = 15.0    # a loose hair within this over the cap is laid onto it (d02: they floated 3.5 mm, p90 6.9)
LAY_TOP_Z = 0.62       # HH: on the head only (above the eye), not where the locks hang free by the face


def lay_free_on_cap(free, cap, iters=6):
    """Loose locks lie on the hair under them (d02: over the thin cap beside the part they floated a median 3.5 mm and
    shadowed it). brush_neck's laying, with the cap's own hair as the surface: each point above LAY_TOP_Z within
    LAY_REACH_MM over the cap is brought down to LAY_CLEAR_MM over it, never lifted; the strand is smoothed and keeps
    its length. Below LAY_TOP_Z the pull fades out over 0.05 HH, so the hanging ends keep their fall.
    Returns (free, number moved)."""
    C = cap[np.isfinite(cap[..., 0])]; C = C[C[:, 2] > LAY_TOP_Z - 0.06][::4]
    tree = cKDTree(C)
    centre = np.array([SF.AXIS[0], SF.AXIS[1], 0.55])
    out = free.copy(); moved = 0
    for i in range(len(out)):
        m = int(np.isfinite(out[i, :, 0]).sum())
        if m < 4 or np.nanmax(out[i, :m, 2]) < LAY_TOP_Z:
            continue
        g = out[i, :m].copy(); L0 = np.linalg.norm(np.diff(g, axis=0), axis=1)
        for it in range(iters):
            d, j = tree.query(g, k=8); c = C[j].mean(1)
            n = SF.unit(c - centre)
            gap = ((g - c) * n).sum(1)
            w = np.clip((g[:, 2] - (LAY_TOP_Z - 0.05)) / 0.05, 0, 1) * (d[:, 0] * SF.HH_MM < LAY_REACH_MM)
            tgt = np.where((gap > 0) & (gap * SF.HH_MM < LAY_REACH_MM), LAY_CLEAR_MM * SF.MM, gap)
            tgt = np.minimum(tgt, np.maximum(gap, LAY_CLEAR_MM * SF.MM))        # never lifted
            g = g + n * ((tgt - gap) * w)[:, None]
            if it < iters - 1:
                for _ in range(2):
                    g[1:-1] = 0.25 * g[:-2] + 0.5 * g[1:-1] + 0.25 * g[2:]
            for k in range(1, m):
                v = g[k] - g[k - 1]; g[k] = g[k - 1] + v / max(np.linalg.norm(v), 1e-12) * L0[k - 1]
        if np.abs(g - out[i, :m]).max() * SF.HH_MM > 0.5:
            moved += 1
        out[i, :m] = g
    return out, moved


def bun_shells(bun_guides, bun_centre):
    out = [bun_guides]
    for f in BUN_SHELLS:
        out.append(bun_centre + (bun_guides - bun_centre) * f)
    return np.concatenate(out)
