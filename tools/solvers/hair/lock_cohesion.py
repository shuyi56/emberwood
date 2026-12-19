"""Lock cohesion: friction between neighbouring hair locks in a quasi-static rod settle, as an extra force for
tail_lock_rods.solve(force=...).

Why (John 2026-12-18, on forked lock ends at the shoulders: "What are these split ends telling us is missing"): the rod
solver's lock-lock contact only pushes locks apart. Nothing resists their sliding apart, so toward the ends, where a lock
has the least weight below it to hold it straight, neighbours drift: on the curly-roots natural solve, neighbouring rods
sat 6.5 mm apart at the root, 14 mm mid-length and 24 mm at the tips (p90 48 mm). Real hair resting on hair is held by
friction between the fibres (Robbins, Chemical and Physical Behavior of Human Hair, ch. 9: fibre-on-fibre friction of
dry hair, coefficient about 0.2 to 0.3 with the cuticle scales, higher against them).

The model (EXPERIMENTAL, a static-friction stand-in for a settle with no velocities):
  - Each lock's neighbours are its K nearest by root, on the same side of the part (part side given by the caller).
  - At every node, a neighbour farther away than FAN x their root spacing pulls the node toward it, by K_COH per mm of
    the excess. FAN lets the hair fan as the head does: the hanging mass's radius over the scalp's (about 1.3 to 1.5).
  - The pull on a node is capped at MU x its segment's weight x LOAD: friction holds at most mu times the normal load,
    and the normal load is the weight of the hair resting on the lock (LOAD layers of the lock's own weight).
  - It acts only below COH_FROM_MM along the lock (at the root the clamp already holds it) and is ramped in over the
    solver's RAMP like gravity.

    import lock_cohesion as LC
    f = LC.Cohesion(roots_mm, side, seg_mm, hairs_per_lock)   # side: +1 / -1 / 0 per lock (0: no part)
    out = TR.solve(..., force=f)
"""
import numpy as np
from scipy.spatial import cKDTree

import tail_lock_rods as TR

K_NB = 4            # neighbours per lock
FAN = 1.4           # EXPERIMENTAL: spacing allowed before the pull starts, x the root spacing (hanging radius / scalp radius)
MU = 0.25           # Robbins ch. 9: dry hair on hair, with the scales, about 0.2 to 0.3
LOAD = 3.0          # EXPERIMENTAL: layers of hair resting on a lock (the normal load in units of its own weight)
K_COH = None        # N per mm of excess; None: the cap is reached at 5 mm of excess
COH_FROM_MM = 30.0  # EXPERIMENTAL: no pull nearer the root than this


class Cohesion:
    def __init__(self, roots_mm, side, seg_mm, hairs, ramp=None, match='index'):
        """match: 'index' pairs node k with the neighbour's node k (the locks of one length, as the curly-roots
        study); 'arc' pairs it with the neighbour's point at the same arc length from the root, and none past the
        neighbour's end. A solve gives every lock the same node count, so in a layered cut (locks of different
        lengths) node k sits at a different distance down each lock: on the thick-waves layers, neighbours by root
        differed by over 10% in length for 24% of pairs, so 'index' pulled a short lock's end toward a point up to
        100 mm further down its long neighbour (round 15)."""
        roots_mm = np.asarray(roots_mm, float); side = np.asarray(side)
        n = len(roots_mm)
        tr = cKDTree(roots_mm)
        d, nb = tr.query(roots_mm, K_NB + 1 + 4)
        keep = np.zeros((n, K_NB), int); dist = np.zeros((n, K_NB)); ok = np.zeros((n, K_NB), bool)
        for i in range(n):
            c = [(j, dd) for j, dd in zip(nb[i, 1:], d[i, 1:]) if side[i] == 0 or side[j] == 0 or side[j] == side[i]][:K_NB]
            for k, (j, dd) in enumerate(c):
                keep[i, k], dist[i, k], ok[i, k] = j, dd, True
        self.nb, self.d0, self.ok = keep, dist, ok
        seg = np.broadcast_to(np.asarray(seg_mm, float), (n,))
        hairs = np.broadcast_to(np.asarray(hairs, float), (n,))
        self.cap = (MU * LOAD * TR.W_HAIR * hairs * seg)[:, None]                 # N per node
        self.k = self.cap / 5.0 if K_COH is None else np.full((n, 1), K_COH)
        self.seg = seg
        self.match = match
        self.ramp = TR.RAMP if ramp is None else ramp
        self.stats = {}

    def __call__(self, X, it):
        n, m, _ = X.shape
        s = np.arange(m)[None, :] * self.seg[:, None]
        on = (s >= COH_FROM_MM)[:, :, None]
        F = np.zeros_like(X)
        for k in range(self.nb.shape[1]):
            j = self.nb[:, k]
            if self.match == 'arc':
                # the neighbour's point at this node's arc: fractional node s_i / seg_j, linear between its nodes
                b = s / self.seg[j][:, None]
                live = b <= m - 1
                b0 = np.clip(np.floor(b).astype(int), 0, m - 2); fb = np.clip(b - b0, 0, 1)[:, :, None]
                Xj = X[j]
                Q = np.take_along_axis(Xj, b0[:, :, None], 1) * (1 - fb) + np.take_along_axis(Xj, (b0 + 1)[:, :, None], 1) * fb
                dv = (Q - X) * live[:, :, None]
            else:
                dv = X[j] - X                                                     # (n, m, 3)
            dist = np.linalg.norm(dv, axis=2)
            ex = np.maximum(dist - FAN * self.d0[:, k:k + 1], 0.0) * self.ok[:, k:k + 1]
            F += (self.k * ex / np.maximum(dist, 1e-9))[:, :, None] * dv
        mag = np.linalg.norm(F, axis=2, keepdims=True)
        F *= np.minimum(1.0, self.cap[:, :, None] / np.maximum(mag, 1e-30))
        lam = min(1.0, (it + 1) / self.ramp)
        if it % 500 == 0:                                                         # share of nodes held at the cap
            self.stats[it] = round(float((mag[..., 0] >= 0.999 * self.cap)[on[..., 0]].mean()), 3)
        return F * on * lam
