"""The upper lid's fold in a blink, as a rolling loop: closed form, one slice of the lid at a time. EXPERIMENTAL.

Used by blink_render.py --skin on a face built with eye_region.py pocket=1. Facts it stands on:
  1. The skin up to the crease moves as one piece with the tarsus (the levator's fibres reach the skin through the
     orbicularis; skin, muscle and tarsus lift as one tight unit up to the crease, the skin above it folds:
     PMC4536062). So the pretarsal skin is carried by the plate (blink_render's pins); nothing here moves it.
  2. The plate turns about the eyeball's centre (blink_elastic), so the inner wall the fold lies on, the plate's skin at
     radius r + tL, is the same circle in every pose, and each column of the lid moves in its own slice through the
     ball's centre. 13,500 points of membrane become 180 curves of 40 points.
  3. Skin keeps its length: its stretch stiffness is orders of magnitude above its bending stiffness (Bergou et al.
     2006). Each slice's curve is inextensible: every point keeps its arc length from the crease.
  4. The fold is a rolling loop, as in a rolling diaphragm (the seal is kept "by a rolling action rather than a sliding
     one", Machine Design): skin rolls through the bend without slipping, so the loop keeps its shape (constant
     convolution width) and moves at half the speed of the crease that drives it. With L fixed, inner layer + loop +
     outer layer = L gives the loop's place directly.
  5. The skin above the fold stays put: the septum fuses with the levator about 3.7 mm above the tarsus (PMC4536062) and
     the fat and the brow hold the preseptal skin. The outer layer's skin that was there in the open eye does not move;
     the outer layer gains below it exactly what the inner layer loses.
Each slice: the crease's new place on the wall (from the plate) gives the travel D; the loop's place is solved (one
bisection, all columns at once) so the curve's length is the open curve's; every point is put back at its own arc
length. When the pocket is used up (D past twice its depth) the rest is stretched evenly: flagged in the result.
About 10 ms a pose; nothing to cache.

STATUS (2026-12-19, rejection 789): exact at the open pose, but not yet usable in the blink. The blink's plates are not
a rigid turn (up to 18 % strain at shut), so the slices disagree: turned about each column's meridian, neighbouring
slices rolled by different amounts (ring stretch 85 %, 90th percentile, at shut); turned about the plate's fitted axis
(this version), the pocket runs out in 77 of 102 columns. blink_render.py --skin --roll uses it.
"""
import numpy as np


def _plane(P, c):
    """per column: the slice's in-plane direction er (unit, no ez part) and ez; P (rows, cols, 3)"""
    ez = np.array([0, 0, 1.0]); d = (P - c).mean(0); d = d - d[:, 2:3] * ez; er = d / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    return er, ez, np.cross(ez[None], er)


def _to(P, c, er, ez, ew):
    q = P - c; x = (q * er).sum(-1); z = q @ ez; return np.arctan2(x, z), np.hypot(x, z), (q * ew).sum(-1)


def _from(phi, R, w, c, er, ez, ew):
    return c + (R * np.sin(phi))[..., None] * er + (R * np.cos(phi))[..., None] * ez + w[..., None] * ew


def _len(phi, R):
    x, z = R * np.sin(phi), R * np.cos(phi); return np.r_[np.zeros((1, phi.shape[1])), np.cumsum(np.hypot(np.diff(x, axis=0), np.diff(z, axis=0)), 0)]


class Fold:
    """P0 (rows, cols, 3): the open eye's curve per column, from the crease row through the pocket (the roll ends at row
    roll_end) and on into the fold's front. c, r: the ball. Columns whose pocket is under MIN_DEPTH mm are left out
    (use) and should be carried with the plate.

    The open curve itself is moved, not a drawn one: the plate turns by dphi in the slice, the inner layer (lying on the
    plate) turns with it, the loop keeps its shape and turns by f dphi, the outer layer's skin stays put, and the skin
    that came round the loop is laid at the loop's outer radius between the loop and the outer layer. f balances the
    lengths: the inner layer gives (1 - f) dphi hi, the new outer skin takes f dphi ro, so f = hi / (hi + ro), 0.47 here
    (half, the rolling diaphragm's rule, less the wall's curvature: the outer layer lies further from the centre)."""
    MIN_DEPTH = 0.5

    def __init__(self, P0, c, r, roll_end):
        self.c, self.r = np.asarray(c, float), float(r); self.er, self.ez, self.ew = _plane(P0, self.c)
        ph, R, self.w = _to(P0, self.c, self.er, self.ez, self.ew); self.ph0, self.R0 = ph, R; nr, nc = ph.shape
        self.sig = _len(ph, R); cols = np.arange(nc)
        kb = np.array([np.argmin(ph[:roll_end + 1, j]) for j in cols])      # (the loop's bottom)
        self.hi = np.array([np.median(R[max(k - 6, 0):max(k - 2, 1), j]) for j, k in enumerate(kb)])      # (the inner layer's radius just above the loop)
        ks = np.array([max([i for i in range(k + 1) if R[i, j] <= self.hi[j] + 0.05] or [0]) for j, k in enumerate(kb)])      # (the roll starts where the inner layer leaves its radius)
        self.P0 = np.asarray(P0, float); self.kb, self.re = kb, roll_end
        self.sL = self.sig[ks, cols]; self.sE = self.sig[roll_end, cols]; self.ro = R[roll_end]; self.phE = ph[roll_end]
        self.depth = self.sL - self.sig[0]      # (mm of inner layer above the roll: what the lid can pull out before the fold is used up)
        self.f = self.hi / (self.hi + self.ro); self.use = self.depth > self.MIN_DEPTH

    def pose(self, crease):
        """crease (cols, 3): the first row's place in this pose (from the plate). Returns (rows, cols, 3) and, per
        column, the skin the plate asked for past what the pocket holds (mm; 0 while the fold lasts).
        The turn is about the plate's own axis (fitted to the crease's move, Kabsch), not about each column's meridian:
        every point of the plate turns about that one axis, so the inner layer, the loop and the new outer skin are
        each turned about it too. Turned about each column's meridian instead, neighbouring columns rolled by
        different amounts and the ring between them stretched 85 % (90th percentile) at the shut pose."""
        c = self.c; A = self.P0[0] - c; Bq = crease - c; u_ = self.use if self.use.sum() >= 3 else np.ones(len(A), bool)
        U, _, Wt = np.linalg.svd(Bq[u_].T @ A[u_]); D_ = np.diag([1, 1, np.sign(np.linalg.det(U @ Wt))]); Rm = U @ D_ @ Wt
        ang = np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1)); ax = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]])
        ax = ax / np.linalg.norm(ax) if np.linalg.norm(ax) > 1e-12 else np.array([1.0, 0, 0])
        def about(X):      # (angle of each point about the axis, and its distance from it)
            q = X - c; q = q - (q @ ax)[..., None] * ax; e1 = A.mean(0) - (A.mean(0) @ ax) * ax; e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
            return np.arctan2(q @ e2, q @ e1), np.linalg.norm(q, axis=-1)
        def turn(X, t):      # (Rodrigues: X turned by t about the axis through c)
            q = X - c; ct, st = np.cos(t)[..., None], np.sin(t)[..., None]
            return c + q * ct + np.cross(ax, q) * st + ax * (q @ ax)[..., None] * (1 - ct)
        a0, _ = about(self.P0[0]); a1, _ = about(crease)
        sgn = -1.0 if np.median((a1 - a0 + np.pi) % (2 * np.pi) - np.pi) < 0 else 1.0; mag = np.abs(((a1 - a0 + np.pi) % (2 * np.pi) - np.pi))
        _, rho = about(self.P0); nc = rho.shape[1]; cols = np.arange(nc)
        rhi = np.array([rho[max(self.kb[j] - 4, 0), j] for j in cols]); rro = rho[self.re, cols]; f = rhi / (rhi + rro)
        dl = (1 - f) * mag * rhi; short = np.maximum(dl - (self.depth - 0.05), 0.0); dl = dl - short; mg_ = dl / np.maximum((1 - f) * rhi, 1e-9); ex = mag - mg_
        sg = self.sig; out = self.P0.copy(); inner = sg < self.sL - dl; loop = (sg >= self.sL - dl) & (sg < self.sE - dl); new = (sg >= self.sE - dl) & (sg < self.sE)
        out[inner] = turn(self.P0[inner], (sgn * np.broadcast_to(mag, sg.shape))[inner])
        for j in cols:
            m = loop[:, j]
            if m.any():
                q = sg[m, j] + dl[j]; Q = np.stack([np.interp(q, sg[:, j], self.P0[:, j, k]) for k in range(3)], 1)
                out[m, j] = turn(Q, np.full(m.sum(), sgn * (f[j] * mg_[j] + ex[j])))
            m = new[:, j]
            if m.any():
                u = (sg[m, j] - (self.sE[j] - dl[j])) / max(dl[j], 1e-9); out[m, j] = turn(np.repeat(self.P0[self.re, j][None], m.sum(), 0), sgn * (f[j] * mg_[j] + ex[j]) * (1 - u))
        self.last_new = new      # (the skin laid round the loop in this pose: where the pocket ran out it is stretched, and a caller may leave it to its solve)
        return out, short
