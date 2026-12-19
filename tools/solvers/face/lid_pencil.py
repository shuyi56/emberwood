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


LACRIMAL_RULE = 1      # 1: the lacrimal part of the upper margin (out to MEDIAL_HOLD from the medial canthus) is laid evenly between the canthus and the punctum, closing onto its lower partner, instead of turning with the pencil: it has no tarsus and lies off the ball (to 15.6 mm from its centre), and the pencil threw its points about unevenly (+41 % and -55 % between neighbours at shut) and back into the head, a wall of skin at the inner corner. The margin's nasal slide ends here as shortening: the lacrimal orbicularis "draws the eyelids and the ends of the lacrimal canals medialward" and presses them on the ball (Gray's, via Wikipedia), and the pretarsal orbicularis squeezes and closes the puncta and canaliculi (AAO)
PUNCTA_MEET = 0.5      # closure at which the upper and lower puncta meet: the lid margins come together from the puncta medially at about half closure (Doane 1980, via ScienceDirect's "Blinking" overview) (INFERRED: "about half")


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
    lo_m = np.r_[np.arange(en, ex + 1)] if ex > en else np.r_[np.arange(en, n), np.arange(0, ex + 1)]      # (the lower margin's columns from the medial canthus out)
    sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(G[wet, lo_m], axis=0), axis=1))]; dmed = sa[-1] - sa
    tgt = np.stack([np.interp(dmed, sl, G[wet, lo_m, k]) for k in range(3)], 1)      # (each upper point's partner on the lower margin, as far from the medial canthus)
    lac = (dmed < MEDIAL_HOLD) & bool(LACRIMAL_RULE); kp = int(np.argmin(np.where(dmed >= MEDIAL_HOLD, dmed, np.inf)))      # (the lacrimal part, and the punctum: the first point past it)
    f_ = np.clip(dmed / MEDIAL_HOLD, 0, 1); Lw = np.stack([np.interp(f_ * MEDIAL_HOLD, sl, G[wet, lo_m, k]) for k in range(3)], 1); Lp = np.array([np.interp(MEDIAL_HOLD, sl, G[wet, lo_m, k]) for k in range(3)])
    out = []
    for b in bs:
        a2 = al.copy(); a2[up] += (aL - aU) * b * wt; Q = P.point(a2, s, rho)
        if lac.any():      # (the lacrimal part laid evenly from the canthus to the punctum, onto its lower partner as the lids close: shortened by the punctum's nasal slide, as the lacrimal orbicularis draws the lids' lacrimal ends toward the nose and presses them on the ball)
            t = min(1.0, b / PUNCTA_MEET); T = (1 - t) * W + t * Lw; Tp = (1 - t) * W[kp] + t * Lp
            Qu = Q[up]; Qu[lac] = T[lac] + f_[lac, None] * (Qu[kp] - Tp)[None]; Q[up] = Qu
        out.append(Q)
    return P, up, out



ROLL_DEPTH = 0.5      # mm (E): a column's fold is rolled only where its pocket (the crease down to the roll's lowest point) is at least this deep. At 2.5, with the roll held, the corners were left to the solve; now the roll is only the solve's start, and at 2.5 the inner corner's shallow fold (1 to 2.5 mm) stayed folded and ragged at shut


def _turn(X, c, ax, t):
    q = X - c; ct, st = np.cos(t), np.sin(t); return c + q * ct + np.cross(ax, q) * st + np.outer(q @ ax, ax) * (1 - ct)


def roll(col, u, j, W0, M1, c, r, w=1.0, loop_end=None):
    """The fold of one column of the upper lid in a pose, as a rolling diaphragm on the pencil's motion.

    col (m, 3): the open eye's curve of the column from its crease row on (the crease, the turn, the fold's underside
    back down, the roll at the show line up to loop_end, then the front). u: the lid's upward direction on the ball at
    the crease. j, W0, M1, c, r, w: the band's carry (carry_points) and its fade at the corners.
    Facts: skin, orbicularis and tarsus are one unit up to the crease, and the levator's fibres reach the skin there
    (PMC4536062), so the crease is bound: it rides with the band, and so does the fold's underside hanging from it. The
    front of the fold is held at the brow (at least 20 mm of skin is left between the margin and the brow skin in a
    blepharoplasty, EyeWiki). Skin keeps its length (Bergou 2006). So the rolling loop is the fold's edge, the roll at
    the show line, between the moving underside and the still front ("a rolling action rather than a sliding one",
    Machine Design): it goes down at half the crease's speed, the underside shortens by e and the front grows by e at its
    foot. e is found where the carried underside's new end meets the loop's start, the loop moved down by e (one
    bisection). The crease stays at the tarsus's top, creaseUp above the margin, as it is marked on the lid (8 to 10 mm,
    AAO). An earlier version rolled the loop at the crease, the fold held still: the crease groove rose to 15.6 mm above
    the shut margin mid-lid and 9.5 at the corners, a triangle (rejection 793).
    Returns (curve, e, short, free): short is the skin the motion asked for past what the underside holds (mm); free
    marks the front's foot where it ran short, left to the skin solve so the stretch spreads toward the brow."""
    c = np.asarray(c, float); Pc = col[0]
    sig = np.r_[0, np.cumsum(np.linalg.norm(np.diff(col, axis=0), axis=1))]; h = (col - Pc) @ u; kb = int(np.argmin(h))
    rad = np.linalg.norm(col - c, axis=1); mid_ = [i for i in range(1, kb) if h[i] > 0.5 * h[kb]]; rp = float(np.clip(rad[kb] - (np.median(rad[mid_]) if mid_ else rad[0]), 0.2, 1.5))      # (the roll's radius: how far its lowest point stands off the underside)
    kA = max([i for i in range(kb + 1) if h[i] >= h[kb] + rp] or [0])      # (the loop's start: where the underside, running down, begins to turn round the roll)
    kE = len(col) - 1 if loop_end is None else int(loop_end); sA, sE = sig[kA], sig[kE]
    T = lambda X: X + w * (carry_points(X, np.full(len(X), j), W0, M1, c, r) - X)
    U = lambda x: np.stack([np.interp(x, sig, col[:, k]) for k in range(3)], -1)
    qk = (col[kb] - c) / np.linalg.norm(col[kb] - c); ax = np.cross(qk, u); ax = ax / np.linalg.norm(ax); rk = np.linalg.norm(col[kb] - c)
    S = lambda X, e: _turn(X, c, ax, -e / rk)      # (the loop moved e down the lid)
    f = lambda e: float((T(U(np.array([sA - e])))[0] - S(col[kA][None], e)[0]) @ u)
    sh_ = None
    if f(0.0) >= 0: e = 0.0      # (the crease not going down: nothing rolls)
    elif f(sA) < 0:      # (the underside used up: the roll hangs from the crease and goes down with it; the front's foot stretches over the gap and is left to the skin solve)
        e = sA; g = lambda s_: float((T(col[:1])[0] - S(col[kA][None], s_)[0]) @ u); lo_, hi_ = sA, sA + 30.0
        for _ in range(40):
            mid = 0.5 * (lo_ + hi_); lo_, hi_ = (mid, hi_) if g(mid) < 0 else (lo_, mid)
        sh_ = 0.5 * (lo_ + hi_)
    else:
        lo_, hi_ = 0.0, sA
        for _ in range(40):
            mid = 0.5 * (lo_ + hi_); lo_, hi_ = (mid, hi_) if f(mid) < 0 else (lo_, mid)
        e = 0.5 * (lo_ + hi_)
    m_ = e if sh_ is None else sh_      # (how far the loop goes down)
    out = col.copy(); a = sig <= sA - e; out[a] = T(U(sig[a]))      # (the underside left, carried with the crease)
    lp = (sig > sA - e) & (sig <= sE - e); out[lp] = S(U(sig[lp] + e), m_)      # (the loop: its own shape, moved down, the skin passing through it)
    nf = (sig > sE - e) & (sig <= sE)      # (the front's new foot: from the moved loop's end up to the front's old start)
    if nf.any():
        A_, B_ = S(col[kE][None], m_)[0], col[kE]; t = ((sig[nf] - (sE - e)) / max(e, 1e-9))[:, None]; out[nf] = A_ + t * (B_ - A_)
    short = (sh_ - sA) if sh_ is not None else 0.0
    free = nf if sh_ is not None else np.zeros(len(col), bool)
    return out, e, short, free
