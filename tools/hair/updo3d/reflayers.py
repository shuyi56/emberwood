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
K = 8
FAR_MM = 28.0          # no card strand within this of a root or a step: no flow there, the hair stops
RISE_MM = 15.0         # SOURCED: hair leaves the scalp at its follicle angle and is laid flat within 1-2 cm (ranger-foundations)
LAYER_MIN = 0.12
BUN_SHELLS = (0.86, 0.72, 0.58)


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
    return path[keep], lam[keep]


def bun_shells(bun_guides, bun_centre):
    out = [bun_guides]
    for f in BUN_SHELLS:
        out.append(bun_centre + (bun_guides - bun_centre) * f)
    return np.concatenate(out)
