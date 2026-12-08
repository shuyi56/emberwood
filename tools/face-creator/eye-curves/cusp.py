"""The eye's corners (the canthi, the "cusps" where the lids meet), rounded the way the anatomy has them.

Medial canthus: "slightly rounded" (Entokey, Plastic Surgery Key), the commissure "prolonged for a short distance
toward the nose" round the caruncle and the triangular lacus lacrimalis (Gray's via Wikipedia "Canthus"), so its
tip is a rounded U: radius 1.0 mm here (the floor of about 1 mm; the lacus and caruncle fill it; the reference
photo's inner apex is no rounder than that).
Lateral canthus: "sharply peaked", "more acute" than the medial (same sources), resting on the globe; its rounding
is bounded below by the lid margin, about 2 mm thick and tapered to 0.2 of that at the corners in our model, so
radius 0.4 mm. The comparative measurement of the reference photo (iris 11.7 mm = 320 px) agrees: the outer apex
is a point within the photo's resolution (under 0.3 mm), the inner one a soft U round the caruncle.

round_corner joins the upper and lower lid at one corner with a quintic blend that leaves each lid with the
lid's own direction and no curvature (G2: no jump in the curvature comb, which a circle fillet would leave), its
setback solved so the tightest radius in the blend is the asked one. lids_with_cusps re-solves the lids a little
longer so the rounded tips land on the measured corners (the fissure keeps its width)."""
import math
import numpy as np
import lidcurve as L


def _arclen(C):
    return np.concatenate([[0], np.cumsum(np.hypot(*np.diff(C, axis=0).T))])


def _at(C, s):
    S = _arclen(C)
    p = np.array([np.interp(s, S, C[:, 0]), np.interp(s, S, C[:, 1])])
    i = min(np.searchsorted(S, s), len(C) - 2)
    t = C[i + 1] - C[max(0, i - 1)]
    return p, t / np.linalg.norm(t), int(np.searchsorted(S, s))


def _blend(A, B, t):
    pa, ta, ia = _at(A, t); pb, tb, ib = _at(B, t)
    m = np.linalg.norm(pb - pa) * 1.2      # (1.2: the shortest setback for a given radius of the factors tried, 0.5 to 1.2)
    s = np.linspace(0, 1, 121)[:, None]
    H0 = 1 - 10 * s**3 + 15 * s**4 - 6 * s**5; H1 = s - 6 * s**3 + 8 * s**4 - 3 * s**5
    H4 = -4 * s**3 + 7 * s**4 - 3 * s**5; H5 = 10 * s**3 - 15 * s**4 + 6 * s**5
    Q = H0 * pa + H1 * (-ta * m) + H4 * (tb * m) + H5 * pb      # zero second derivative at both ends: no curvature there
    return Q, ia, ib


def min_radius(Q):
    k = np.abs(L.curvature(Q))[3:-3]
    return 1 / max(1e-9, k.max())


def round_corner(A, B, r):
    """A, B: the two lids from the shared corner outward (corner first). Returns (A', B', blend, tip)."""
    lo, hi = 1e-3, 0.45 * min(_arclen(A)[-1], _arclen(B)[-1])
    for _ in range(50):                                      # the tightest radius grows with the setback
        t = 0.5 * (lo + hi)
        if min_radius(_blend(A, B, t)[0]) < r: lo = t
        else: hi = t
    Q, ia, ib = _blend(A, B, hi)
    k = np.abs(L.curvature(Q)); k[:3] = k[-3:] = 0
    j = int(np.argmax(k))                                    # the tip: the tightest point
    return np.vstack([Q[:j + 1][::-1], A[ia:]]), np.vstack([Q[j:], B[ib:]]), Q, Q[j], hi


def lids_with_cusps(lidfun, P, r_in=1.0, r_out=0.4, a=14.26, xc=-1.05):
    """lidfun(top, P, a, xc) -> lid in mm, inner corner first. Both corners rounded; the lids re-solved longer until
    the rounded tips sit on the corners the plain lids had (xc - a, xc + a), to 0.01 mm."""
    tgt_in, tgt_out = xc - a, xc + a
    a2, xc2 = a, xc
    for _ in range(6):
        U, D = lidfun(True, P, a2, xc2), lidfun(False, P, a2, xc2)
        U1, D1, Qi, tip_i, _ = round_corner(U, D, r_in)
        Uo, Do, Qo, tip_o, _ = round_corner(U1[::-1], D1[::-1], r_out)
        di, do = tip_i[0] - tgt_in, tgt_out - tip_o[0]
        if max(abs(di), abs(do)) < 0.01: break
        a2 += 0.5 * (di + do); xc2 += 0.5 * (do - di)
    return Uo[::-1], Do[::-1], dict(inner_tip=tip_i.tolist(), outer_tip=tip_o.tolist(), a=a2, xc=xc2,
                                     blend_in=Qi, blend_out=Qo)


def corner_angle(U, D, inner, d=1.5):
    """The angle between the lids' chords from the corner tip to the points d mm (straight-line) away: what the
    eye gauge (eye_measure.cjs) reads as the corner's angle."""
    if not inner: U, D = U[::-1], D[::-1]
    tip = 0.5 * (U[0] + D[0])
    def dirn(C):
        i = np.argmax(np.hypot(*(C - tip).T) >= d); return (C[i] - tip) / np.linalg.norm(C[i] - tip)
    return math.degrees(math.acos(np.clip(np.dot(dirn(U), dirn(D)), -1, 1)))


def table(C, top, P, a=14.26, xc=-1.05, N=400):
    """A lid in mm (cusps or not) as the creator's lid table: height over the corner line in half-widths at N + 1
    even u (the creator's corner line, xc -+ a, which the rounded tips land on)."""
    lift = P['lift'] / L.RX * a
    X = (C[:, 0] - xc) / a
    Z = (C[:, 1] - (-lift + P['tilt'] * C[:, 0])) * (1 if top else -1) / a
    o = np.argsort(X)
    return np.maximum(0, np.interp(np.linspace(-1, 1, N + 1), X[o], Z[o]))
