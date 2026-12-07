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


def rooted(roots, surf, Q, T, Hh, bun_centre, bun_radius, seed=3):
    tree = cKDTree(Q)
    n = len(roots)
    U = SF.unit(roots - SF.CENTRE)
    lam = LAYER_MIN + (1 - LAYER_MIN) * np.random.default_rng(seed).permutation(n) / max(n - 1, 1)
    steps = int(MAX_MM / STEP_MM)
    path = np.full((n, steps + 1, 3), np.nan)
    alive = np.ones(n, bool)
    P = surf.point(U)
    d0, _ = tree.query(P)
    alive &= d0 * SF.HH_MM < FAR_MM
    for s in range(steps + 1):
        idx = np.flatnonzero(alive)
        if not len(idx):
            break
        p = P[idx]; u = SF.unit(p - SF.CENTRE)
        d, j = tree.query(p + u * 0.01, k=K)                     # a little above the skin, where the strands are
        w = 1.0 / np.maximum(d, 1e-4) ** 2; w /= w.sum(1, keepdims=True)
        dirn = (T[j] * w[..., None]).sum(1); henv = (Hh[j] * w).sum(1)
        ramp = np.clip(s * STEP_MM / RISE_MM, 0, 1); ramp = ramp * ramp * (3 - 2 * ramp)
        path[idx, s] = p + u * (lam[idx] * henv * ramp)[:, None]
        dirn = dirn - u * (dirn * u).sum(1, keepdims=True)
        nd = np.linalg.norm(dirn, axis=1)
        stop = (d[:, 0] * SF.HH_MM > FAR_MM) | (nd < 0.2) | (np.linalg.norm(path[idx, s] - bun_centre, axis=1) < 0.8 * bun_radius)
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


def card_hairs(guides, card, ink_mm2, surf, spacing_mm=2.5, seed=11, min_hairs=1):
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
        per = ink_mm2[c] / (HAIR_DRAWN_MM * max(L[idx].sum(), 1e-6))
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


def bun_shells(bun_guides, bun_centre):
    out = [bun_guides]
    for f in BUN_SHELLS:
        out.append(bun_centre + (bun_guides - bun_centre) * f)
    return np.concatenate(out)
