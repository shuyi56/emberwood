"""The lids as circles through both corners of the eye: a blink as a plane turning about the corner-to-corner line.
EXPERIMENTAL.

Why (measured on the Warden, 2026-12-19): each lid's wet line lies close to one plane through both canthi (upper
within 1.26 mm, lower within 1.05 mm), and a plane cuts the eyeball in a circle. Every circle on the ball through both
corners belongs to one family, the planes turning about the chord between the corners (a pencil of planes). So a
blink is that plane turning: points move most at the middle of the lid and not at all at the corners, as measured
(Doane 1980: the lid's speed is highest midway between the canthi and falls to zero at each; via ScienceDirect's
"Blinking" overview). The upper lid's circle shortens as it turns toward the lower lid's (34.2 to 31.7 mm on her):
the margin keeps its length (the tarsus does not shrink) by sliding toward the nose, "downward and medially" (same
source), the lateral end held. That nasal flow round the inner corner is the spiral in the blink.

Coordinates: a point p at radius rho from the ball's centre is projected to the ball (radius r); alpha is the angle of
the plane through both canthi and the point, about the chord; s is the arc length along that plane's circle from the
lateral canthus. A pose turns alpha and keeps s; rho is kept.
"""
import numpy as np


class Pencil:
    def __init__(self, c, r, lateral, medial):
        self.c, self.r = np.asarray(c, float), float(r)
        pr = lambda p: self.c + self.r * (p - self.c) / np.linalg.norm(p - self.c)
        self.A, self.B = pr(np.asarray(lateral, float)), pr(np.asarray(medial, float)); self.M = 0.5 * (self.A + self.B)
        e = self.B - self.A; self.e = e / np.linalg.norm(e); u = self.M - self.c; u = u - (u @ self.e) * self.e; self.u = u / np.linalg.norm(u); self.v = np.cross(self.e, self.u)

    def circle(self, alpha):
        """the plane at alpha: its normal, the circle's centre and radius"""
        alpha = np.asarray(alpha, float); w = np.cos(alpha)[..., None] * self.u + np.sin(alpha)[..., None] * self.v      # (in-plane direction from the chord, away from it)
        n = np.cross(self.e, w); d = ((self.c - self.M) * n).sum(-1); cc = self.c - d[..., None] * n; rr = np.sqrt(np.maximum(self.r ** 2 - d ** 2, 1e-12))
        return n, cc, rr

    def coords(self, P):
        """(alpha, s, rho) for points P (..., 3)"""
        P = np.asarray(P, float); q = P - self.c; rho = np.linalg.norm(q, axis=-1); ph = self.c + self.r * q / rho[..., None]
        m = ph - self.M; m = m - (m @ self.e)[..., None] * self.e; alpha = np.arctan2(m @ self.v, m @ self.u)
        n, cc, rr = self.circle(alpha); a0 = self.A - cc; a0 = a0 / np.linalg.norm(a0, axis=-1, keepdims=True); b0 = np.cross(n, a0)
        x = ph - cc; ang = np.arctan2((x * b0).sum(-1), (x * a0).sum(-1)); ang = np.where(ang < -0.5 * np.pi, ang + 2 * np.pi, ang)
        return alpha, ang * rr, rho

    def point(self, alpha, s, rho):
        n, cc, rr = self.circle(alpha); a0 = self.A - cc; a0 = a0 / np.linalg.norm(a0, axis=-1, keepdims=True); b0 = np.cross(n, a0); ang = s / rr
        ph = cc + rr[..., None] * (np.cos(ang)[..., None] * a0 + np.sin(ang)[..., None] * b0)
        return self.c + rho[..., None] * (ph - self.c) / self.r


def _frame(M, c):
    """at each point of a curve on the ball (cols, 3): unit radial, tangent along the curve, and the normal on the ball"""
    nr = M - c; nr = nr / np.linalg.norm(nr, axis=-1, keepdims=True); t = np.gradient(M, axis=0); t = t - (t * nr).sum(-1)[..., None] * nr
    t = t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12); return nr, t, np.cross(nr, t)


def carry(G0, M1, c, r):
    """the lid band G0 (rows, cols, 3; row 0 the margin) carried onto the margin's new place M1 (cols, 3) as a band of
    constant width: each point keeps its geodesic offset from its own margin point (distance and direction, in the
    margin's frame: the sphere's log map at the old margin point, the exp map at the new) and its radius. Turning every
    row by the margin's pencil angle instead stretched the band across its rows 27 % (median) at shut: equal angles in
    the pencil are unequal distances on the ball."""
    c = np.asarray(c, float); M0 = c + r * (G0[0] - c) / np.linalg.norm(G0[0] - c, axis=-1, keepdims=True); M1 = c + r * (M1 - c) / np.linalg.norm(M1 - c, axis=-1, keepdims=True)
    n0, t0, b0 = _frame(M0, c); n1, t1, b1 = _frame(M1, c)
    rho = np.linalg.norm(G0 - c, axis=-1); Ph = c + r * (G0 - c) / rho[..., None]; q = (Ph - c) / r
    cosg = np.clip((q * n0[None]).sum(-1), -1, 1); g = np.arccos(cosg); w = q - cosg[..., None] * n0[None]; w = w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-12)
    ct, cb = (w * t0[None]).sum(-1), (w * b0[None]).sum(-1); w1 = ct[..., None] * t1[None] + cb[..., None] * b1[None]
    Q = np.cos(g)[..., None] * n1[None] + np.sin(g)[..., None] * w1
    return c + rho[..., None] * Q
