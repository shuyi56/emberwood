"""The creator's lid curves in Python (a port of lidCurve in face-creator.html), placed in millimetres on the
eye as orbitSpec places them (the almond mode), with their curvature. Used by curves_sheet.py.

lid_points(top, P): the creator's own construction, as (u, h) points: u -1 (inner corner) .. 1 (outer), h in
half-widths over the corner line (g2=True tries quintic joins on it; kept for the record, it does not fix the shape).
lid3(top, P): the eye shape thread's construction, one smooth bend per lid (see its section below).
table3(top, P): a lid3 curve as the creator's 401-sample table."""
import math
import numpy as np

DEF = dict(open=0.72, tilt=0.092, peakPos=-0.18, innerAngle=50, innerRun=0.05, archFull=1.25, outerAngle=44, lift=0.11)
RX = 0.76


def herm3(p0, t0, p1, t1, n=160):
    s = np.linspace(0, 1, n, endpoint=False)[:, None]
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    return h00 * p0 + h10 * t0 + h01 * p1 + h11 * t1


def herm5(p0, t0, a0, p1, t1, a1, n=160):
    """Quintic Hermite: position, first and second derivative at both ends (G2 joins)."""
    s = np.linspace(0, 1, n, endpoint=False)[:, None]
    H0 = 1 - 10 * s**3 + 15 * s**4 - 6 * s**5
    H1 = s - 6 * s**3 + 8 * s**4 - 3 * s**5
    H2 = 0.5 * s**2 - 1.5 * s**3 + 1.5 * s**4 - 0.5 * s**5
    H3 = 0.5 * s**3 - s**4 + 0.5 * s**5
    H4 = -4 * s**3 + 7 * s**4 - 3 * s**5
    H5 = 10 * s**3 - 15 * s**4 + 6 * s**5
    return H0 * p0 + H1 * t0 + H2 * a0 + H3 * a1 + H4 * t1 + H5 * p1


def lid_points(top, P, g2=False):
    pu = P['peakPos'] if top else -P['peakPos'] * 1.67
    ph = (0.62 if top else 0.32) * P['open']
    ai = math.radians(P['innerAngle'] if top else P['innerAngle'] * 0.26)
    ao = math.radians(P['outerAngle'] if top else P['outerAngle'] * 0.68)
    pf = P['archFull'] if top else P['archFull'] * 0.96
    dx, dy, run = math.cos(ai), math.sin(ai), P['innerRun']
    k = np.arange(20)[:, None] / 20
    pts = [np.hstack([-1 + run * dx * k, run * dy * k])]
    q = np.array([-1 + run * dx, run * dy])
    c0, c1 = math.hypot(pu - q[0], ph - q[1]), math.hypot(1 - pu, ph)
    pk = np.array([pu, ph])
    if not g2:
        pts.append(herm3(q, np.array([0.8 * c0 * dx, 0.8 * c0 * dy]), pk, np.array([pf * c0, 0])))
        pts.append(herm3(pk, np.array([pf * c1, 0]), np.array([1.0, 0]), np.array([0.5 * c1 * math.cos(ao), -0.5 * c1 * math.sin(ao)])))
    else:
        # the same ends, tangents and fullness; the peak's curvature shared by both arcs (G2 there), the arc leaving
        # the straight run with no curvature (G2 there too), the outer corner ending with the curvature the cubic had
        # there. The peak's curvature is the mean of the two cubic arcs' own at the peak, per unit length
        t0 = np.array([0.8 * c0 * dx, 0.8 * c0 * dy]); tA = np.array([pf * c0, 0]); tB = np.array([pf * c1, 0])
        t1 = np.array([0.5 * c1 * math.cos(ao), -0.5 * c1 * math.sin(ao)])
        # cubic Hermite second derivatives at the ends: at s=1: 6p0 + 2t0 - 6p1 + 4t1; at s=0: -6p0 - 4t0 + 6p1 - 2t1
        aA = 6 * q + 2 * t0 - 6 * pk + 4 * tA                    # first arc, at the peak
        aB = -6 * pk - 4 * tB + 6 * np.array([1.0, 0]) - 2 * t1   # second arc, at the peak
        kA, kB = aA[1] / (tA[0] ** 2), aB[1] / (tB[0] ** 2)      # curvature at the peak (tangent level)
        kP = 0.5 * (kA + kB)
        aEnd = 6 * pk + 2 * tB - 6 * np.array([1.0, 0]) + 4 * t1  # second arc, at the outer corner (as the cubic)
        pts.append(herm5(q, t0, np.zeros(2), pk, tA, np.array([0, kP * tA[0] ** 2])))
        pts.append(herm5(pk, tB, np.array([0, kP * tB[0] ** 2]), np.array([1.0, 0]), t1, aEnd))
    pts.append(np.array([[1.0, 0]]))
    return np.vstack(pts)


def tab(top, P, g2=False, N=400):
    pts = lid_points(top, P, g2)
    o = np.argsort(pts[:, 0], kind='stable')
    pts = pts[o]
    u = np.linspace(-1, 1, N + 1)
    return u, np.maximum(0, np.interp(u, pts[:, 0], pts[:, 1]))


def place(P, top, g2=False, a=14.26, xc=-1.05):
    """The wet line in mm on the front view, x across (lateral +) from the pupil, z up from the pupil (orbitSpec's
    almond mode: corner line lift below the pupil, tilted; the curve scaled by the half-width a)."""
    pts = lid_points(top, P, g2)
    lift = P['lift'] / RX * a
    xl = xc + pts[:, 0] * a
    zl = -lift + P['tilt'] * xl
    z = zl + (1 if top else -1) * a * np.maximum(0, pts[:, 1])
    return np.stack([xl, z], 1)


def curvature(C):
    d1 = np.gradient(C, axis=0); d2 = np.gradient(d1, axis=0)
    num = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    return num / np.maximum(1e-12, np.hypot(d1[:, 0], d1[:, 1]) ** 3)


# ---------------------------------------------------------------------------------------------------------------
# v3: each lid as a curve whose curvature is one smooth bump along its length (the turning laid out as a beta
# distribution over arc length), so the curve bends most at one place and eases off evenly either side, with no
# straight stretch and no second bend: the "aesthetic curve" idea of industrial design (curvature monotone on each
# side of one maximum; Harada, Yoshimoto and Moriyama 1999; curvature plots as in Farin, Curves and Surfaces for
# CAGD), and the corners left straight (zero curvature where the margins meet). Solved per lid: the curve closes on
# its corner line, its extreme sits where asked across the opening, and the lid crosses the pupil's vertical at the
# asked MRD. "soft" (alpha + beta) sets how spread the bend is (low: round, high: a tighter bend).
DEF3 = dict(tilt=0.092, lift=0.11, mrd1=4.0, mrd2=5.4, peakPos=-1 / 3, lowPos=1 / 3, innerAngle=42, innerAngleLo=22,
            softUp=4.0, softLo=4.0)


def _betacdf(s, al, be):
    """The beta distribution's cumulative at s (even on 0..1), by summing its density (no scipy)."""
    f = s ** (al - 1) * (1 - s) ** (be - 1)
    c = np.cumsum(f)
    return c / c[-1]


def lid3(top, P, a=14.26, xc=-1.05, ret_params=False):
    """The wet line in mm in the front view, inner corner to outer. The curve's turning T and the bend's skew are
    solved (a grid, then damped Gauss-Newton with a line search) so its extreme sits where asked across the opening
    and the lid crosses the pupil's vertical at its MRD; "soft" (alpha + beta of the bend) is the style: low spreads
    the bend along the lid (round), high gathers it near the extreme. The corner angles follow and are reported."""
    tl = P['tilt']; lift = P['lift'] / RX * a
    ue = P['peakPos'] if top else P['lowPos']
    soft = P['softUp'] if top else P['softLo']
    target = P['mrd1'] if top else P['mrd2']
    u_pupil = -xc / a
    s_ = (np.arange(600) + 0.5) / 600

    def curve(v):
        T, skew = v
        al = max(2.0, soft * skew); be = max(2.0, soft * (1 - skew))      # (both >= 2: no curvature at the corners, so they come to a point)
        th = 0.5 * T - T * _betacdf(s_, al, be)
        x = np.concatenate([[0], np.cumsum(np.cos(th))]) / 600
        z = np.concatenate([[0], np.cumsum(np.sin(th))]) / 600
        ang = math.atan2(z[-1], x[-1]); L_ = math.hypot(x[-1], z[-1])
        c, sn = math.cos(-ang), math.sin(-ang)
        return (x * c - z * sn) / L_ * 2 - 1, (x * sn + z * c) / L_ * 2, 0.5 * T - ang, 0.5 * T + ang

    def res(v):
        X, Z, ai, ao = curve(v)
        i = np.argmax(Z + (tl * X if top else -tl * X))      # (the extreme as the front view shows it: level, not over the tilted corner line)
        m = np.interp(u_pupil, X, Z) * a + (-lift if top else lift)
        return np.array([X[i] - ue, (m - target) / a])

    best, v = None, None
    for T in np.linspace(0.3, 3.0, 28):
        for skew in np.linspace(0.05, 0.95, 31):
            q = np.array([T, skew]); e = float(np.sum(res(q) ** 2))
            if best is None or e < best: best, v = e, q
    lo, hi = np.array([0.1, 0.02]), np.array([3.2, 0.98])
    for _ in range(40):
        r = res(v)
        if np.abs(r).max() < 1e-5: break
        J = np.zeros((2, 2))
        for k in range(2):
            d = np.zeros(2); d[k] = 1e-4
            J[:, k] = (res(v + d) - r) / 1e-4
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        e0, lam, moved = float(np.sum(r ** 2)), 1.0, False
        while lam > 1e-3:
            q = np.clip(v + lam * step, lo, hi)
            if float(np.sum(res(q) ** 2)) < e0: v, moved = q, True; break
            lam *= 0.5
        if not moved: break
    X, Z, ai, ao = curve(v)
    xl = xc + X * a
    out = np.stack([xl, -lift + tl * xl + (1 if top else -1) * a * Z], 1)
    return (out, dict(T=float(v[0]), skew=float(v[1]), inner=math.degrees(ai), outer=math.degrees(ao), res=res(v).tolist())) if ret_params else out


def table3(top, P, a=14.26, xc=-1.05, N=400):
    """The creator's lid table for a v3 lid: height over the corner line in half-widths at N + 1 even u."""
    C = lid3(top, P, a, xc)
    lift = P['lift'] / RX * a
    X = (C[:, 0] - xc) / a
    Z = (C[:, 1] - (-lift + P['tilt'] * C[:, 0])) * (1 if top else -1) / a
    u = np.linspace(-1, 1, N + 1)
    o = np.argsort(X)
    return np.maximum(0, np.interp(u, X[o], Z[o]))
