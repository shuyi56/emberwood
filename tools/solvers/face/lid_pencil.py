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

LATERAL_HOLD = 3.0      # mm from the lateral canthus over which the turn fades in (E: the lateral canthal tendon's band at the corner)
MEDIAL_HOLD = 6.25      # mm from the medial canthus: the lacrimal part of the margin, which has no tarsus and lies off the ball in the lacus, out to the punctum (6 to 6.5 mm, eyeplastics.com); its points stand far off the lid's plane (to 15.6 mm from the ball's centre) and a full turn threw them 12 times their spacing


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


def carry_points(X, col, M0, M1, c, r):
    """any points X (k, 3), each given the margin column it rides with (col), carried as carry() carries the band"""
    c = np.asarray(c, float); pr = lambda M: c + r * (M - c) / np.linalg.norm(M - c, axis=-1, keepdims=True); M0, M1 = pr(M0), pr(M1)
    n0, t0, b0 = _frame(M0, c); n1, t1, b1 = _frame(M1, c); n0, t0, b0, n1, t1, b1 = (a_[col] for a_ in (n0, t0, b0, n1, t1, b1))
    rho = np.linalg.norm(X - c, axis=-1); q = (X - c) / rho[:, None]; cosg = np.clip((q * n0).sum(-1), -1, 1); g = np.arccos(cosg); w = q - cosg[:, None] * n0
    w = w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-12); w1 = (w * t0).sum(-1)[:, None] * t1 + (w * b0).sum(-1)[:, None] * b1
    return c + rho[:, None] * (np.cos(g)[:, None] * n1 + np.sin(g)[:, None] * w1)


def blink(G, wet, en, ex, c, r, bs):
    """the upper margin (row `wet` of the eye build's grid G, rows x 180 columns) per closure b in bs: its plane turned
    from the open upper lid's toward the lower lid's by b, each point keeping its arc length from the lateral canthus.
    Returns the pencil, the upper columns, and the margin (cols, 3) per pose"""
    n = G.shape[1]; up = np.r_[np.arange(ex, n), np.arange(0, en + 1)] if ex > en else np.arange(ex, en + 1); lo = np.setdiff1d(np.arange(n), up)
    P = Pencil(c, r, G[wet, ex], G[wet, en]); al, s, rho = P.coords(G[wet]); rr = P.circle(al)[2]; ang = s / rr; ang[up] = np.unwrap(ang[up]); s = ang * rr      # (the arc's angle unwrapped along the lid: it wrapped once mid-lid and tore the band between two columns)
    aU = np.median(al[up[5:-5]]); aL = np.median(al[lo[5:-5]])
    W = G[wet, up]; sa = np.r_[0, np.cumsum(np.linalg.norm(np.diff(W, axis=0), axis=1))]
    fl = np.clip((sa - 0.5) / (LATERAL_HOLD - 0.5), 0, 1); fm = np.clip((sa[-1] - sa - 0.5) / (MEDIAL_HOLD - 0.5), 0, 1); wt = (fl * fl * (3 - 2 * fl)) * (fm * fm * (3 - 2 * fm))
    out = []
    for b in bs:
        a2 = al.copy(); a2[up] += (aL - aU) * b * wt; out.append(P.point(a2, s, rho))
    return P, up, out


ROLL_DEPTH = 2.5      # mm (E): a column's fold is rolled only where its pocket (the crease down to the roll's lowest point) is at least this deep; toward the corners the pocket flattens onto the plate and the skin solve takes it


def roll(col, u, j, W0, M1, c, r, w=1.0):
    """The fold of one column of the upper lid in a pose, as a rolling diaphragm on the pencil's motion.

    col (m, 3): the open eye's curve of the column from its crease row on (the crease, the turn, the fold's underside
    back down, the roll at the show line, the front). u: the lid's upward direction on the ball at the crease. j, W0, M1,
    c, r, w: the band's carry (carry_points) and its fade at the corners.
    Facts: skin, orbicularis and tarsus are one unit up to the crease (PMC4536062), so the pretarsal skin and the crease
    ride with the band; the fold's underside, its roll and front are held by the septum, the fat and the brow and do
    not move; skin keeps its length (Bergou 2006). So the crease is a rolling loop between a moving layer and a still
    one ("a rolling action rather than a sliding one", Machine Design): the skin just past the loop passes round it onto
    the moving layer, which grows on the ball beyond the carried crease, and the loop goes down at half the band's
    speed. e, the skin passed round, is found where the grown layer's end meets the still underside's point at the same
    arc length (one bisection). Returns (curve, e, short): short is the skin the band asked for past the pocket (mm)."""
    c = np.asarray(c, float); Pc = col[0]; rc = np.linalg.norm(Pc - c); qh = (Pc - c) / rc
    sig = np.r_[0, np.cumsum(np.linalg.norm(np.diff(col, axis=0), axis=1))]; kb = int(np.argmin((col - Pc) @ u)); Lav = sig[kb]
    jj = np.array([j])
    def grown(x):
        x = np.atleast_1d(x); X = c + rc * (np.cos(x / rc)[:, None] * qh + np.sin(x / rc)[:, None] * u)
        return X + w * (carry_points(X, np.repeat(jj, len(x)), W0, M1, c, r) - X)
    U = lambda x: np.array([np.interp(x, sig, col[:, k]) for k in range(3)])
    f = lambda e: float((grown(e)[0] - U(e)) @ u)
    if f(0.0) >= 0: e = 0.0      # (the crease not going down: nothing rolls)
    elif f(Lav) < 0: e = Lav
    else:
        lo_, hi_ = 0.0, Lav
        for _ in range(40):
            mid = 0.5 * (lo_ + hi_); lo_, hi_ = (mid, hi_) if f(mid) < 0 else (lo_, mid)
        e = 0.5 * (lo_ + hi_)
    out = col.copy(); m = sig <= e
    if m.any(): out[m] = grown(sig[m])
    short = max(-f(Lav), 0.0) if e >= Lav else 0.0
    return out, e, short
