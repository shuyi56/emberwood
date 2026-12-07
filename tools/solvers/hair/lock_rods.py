"""Lock rods: the mechanics of tied hair. A tail is a bundle of sub-locks (wisps); each wisp is an inextensible rod that
bends, carries its hair count along its length, rests on the head and on the other wisps with friction, and is held by
the elastic, by a hand and by pins. Twisting, wrapping and pinning are hand moves applied in order; the shape is what
is left when they finish. Nothing here draws a bun's shape.

Why (John, 2026-12-04: "What foundation are we missing for tying hair", then "Build it"): every bun from w1 to c5 was a
drawn path with a drawn cross-section, so each took the shape of the drawing (four petals in w32, a pastry roll in c5).

Model and sources (SI units inside: metres, kilograms, seconds, newtons):
  - Wisps: hair simulated as a few hundred fibre clusters instead of 10^5 fibres (Plante, Cani and Poulin 2001, "A
    layered wisp model for simulating interactions inside long hair"; Choe, Choi and Ko 2005, "Simulating complex hair
    with robust collision handling"). A wisp's section is round with area n(s) a / phi: n(s) hairs still in it at arc
    length s, a one hair's section, phi its packing.
  - Each wisp is a discrete elastic rod: nodes L0 apart, inextensible, with bending energy 1/2 (EI / L0^3) |x[i-1] - 2 x[i]
    + x[i+1]|^2 (the discrete curvature of Bergou et al. 2008, "Discrete elastic rods", for a straight rest shape).
    EI = n A with A = 8e-9 N m^2 a hair (Goldstein, Warren and Ball 2012, "Shape of a ponytail and the statistical
    physics of hair fiber bundles", PRL 108, 078101: A = E pi d^4 / 64, E 4 GPa, d 79 um): the hairs of a wisp slide on
    each other, so their stiffnesses add (no shear coupling). Mass 65 ug/cm a hair (same paper). Bending length
    (A / lambda g)^(1/3) = 5 cm whatever the hair count.
  - Twist is carried by the bundle, not by each wisp's own frame: the hand's grip turns the wisps' ends about the tail's
    axis and the wisps become helices (a twisted yarn: Hearle, Grosberg and Backer 1969, "Structural mechanics of
    fibers, yarns and fabrics", ch. 4, idealised helical yarn: tan(alpha) = 2 pi r T at radius r for T turns a length).
    A wisp's own torsional stiffness is left out: a bundle of freely sliding hairs has almost none.
  - Squash: a twisted bundle under tension F presses on itself. Summing each fibre's inward line force (its tension
    times its helix curvature sin^2(alpha) / r) over the section gives a mean pressure F tau^2 / (2 pi) for twist rate
    tau (derived here from Hearle's helix; small angles). The packing under pressure p follows van Wyk 1946 ("Note on
    the compressibility of wool", J. Textile Inst. 37): p = k E (phi^3 - phi0^3), phi0 the loose packing (0.165,
    groom.py PACKING, calibrated). Goldstein reports that van Wyk's form fits hair only with k at 0.01 or below and
    uses k = 1e-5: VW_K here.
  - Solver: extended position-based dynamics (Macklin, Mueller and Chentanez 2016, "XPBD"; Mueller et al. 2007,
    "Position based dynamics"; small steps, one pass each: Macklin et al. 2019, "Small steps in physics simulation"):
    stretch as hard distance constraints; bending as an explicit force with the inertial mass scaled for stability
    (bending as a compliant constraint came out 5 to 25% too soft against the exact elastica at any affordable step,
    because the stretch pass undoes it: rejected by self); contact as sphere chains with Coulomb friction applied to the tangential part of each correction
    (Mueller 2007, section 3.5 as used for friction in Macklin et al. 2014, "Unified particle physics").
  - Quasi-static: heavy velocity damping; a hand move is slow, the result is the rest state after it.

    import lock_rods as LR
    S = LR.Sim(X, rod, radius, n_hairs, collide=LR.plane(z=0))      # see the class
    S.step(n)                                                       # advance
Benches and the hand moves (twist, wrap, pin): tools/hair/lock_bench.py.
"""
import numpy as np
from scipy.spatial import cKDTree

HAIR_A = 8e-9                   # N m^2: one hair's bending modulus (Goldstein et al. 2012)
HAIR_LAMBDA = 6.5e-6            # kg/m: one hair's mass per length, 65 ug/cm (Goldstein et al. 2012)
HAIR_AREA = 3.85e-9             # m^2: one hair's section, 70 um (root_solve.HR.HAIR_AREA_MM2)
HAIR_E = 4e9                    # Pa: Young's modulus (Goldstein et al. 2012: "nylon-like")
PHI_LOOSE = 0.165               # loose hair's packing (groom.py PACKING, CALIBRATED)
PHI_MAX = 0.6                   # DRAFT: no hair bundle packs tighter by hand (a tie measures about 0.5, pull_solve.TIE_PACKING)
VW_K = 1e-5                     # van Wyk's constant for hair: the value Goldstein et al. 2012 use (1e-4, a first guess here, left a
#                                 twisted tail at packing 0.17, a rope 60 mm thick that cannot make one turn round its tie: rejected by self)
MU = 0.3                        # DRAFT: hair on hair friction (dry hair on hair is 0.1 to 0.2 along the cuticle, higher
#                                 against it and with product: Robbins, "Chemical and physical behavior of human hair")
G = 9.81


def packing_under(p):
    """van Wyk: the packing of hair under pressure p (Pa)."""
    return float(min((PHI_LOOSE ** 3 + max(p, 0.0) / (VW_K * HAIR_E)) ** (1.0 / 3.0), PHI_MAX))


def twist_pressure(tension, tau):
    """Mean pressure (Pa) inside a bundle under tension (N) twisted at tau (rad/m)."""
    return tension * tau ** 2 / (2 * np.pi)


def wisp_radius(n_hairs, phi=PHI_LOOSE):
    return np.sqrt(np.maximum(n_hairs, 1.0) * HAIR_AREA / (np.pi * phi))


def plane(z=0.0, normal=(0, 0, 1.0)):
    n = np.asarray(normal, float); n = n / np.linalg.norm(n)
    def f(P, r):
        return (P @ n) - z - r, np.broadcast_to(n, P.shape)
    return f


def sphere(centre, R):
    c = np.asarray(centre, float)
    def f(P, r):
        d = P - c; L = np.linalg.norm(d, axis=1)
        return L - R - r, d / np.maximum(L, 1e-12)[:, None]
    return f


def union(*fs):
    def f(P, r):
        best = None
        for g in fs:
            d, n = g(P, r)
            if best is None:
                best = (d.copy(), np.array(n))
            else:
                m = d < best[0]
                best[0][m] = d[m]; best[1][m] = np.asarray(n)[m]
        return best
    return f


class Sim:
    """State: X [M, 3] nodes, rod [M] the rod each node is on (nodes of a rod are consecutive), radius [M], n_hairs [M]
    (the hairs in the wisp at that node). fixed [M] bool nodes are moved only by the caller. collide(P, r) -> (signed gap,
    outward normal) for the body under the hair. gravity: vector m/s^2."""

    def __init__(self, X, rod, radius, n_hairs, collide=None, gravity=(0, 0, -G), dt=1 / 1000.0, iters=2, damp=6.0, mu=MU,
                 mu_body=None, bend_scale=1.0):
        self.X = np.array(X, float); self.V = np.zeros_like(self.X)
        self.rod = np.asarray(rod, int); self.r = np.array(radius, float); self.n = np.array(n_hairs, float)
        M = len(self.X)
        self.fixed = np.zeros(M, bool)
        self.collide = collide; self.g = np.asarray(gravity, float)
        self.dt = dt; self.iters = iters; self.damp = damp; self.mu = mu; self.mu_body = mu if mu_body is None else mu_body
        same = self.rod[1:] == self.rod[:-1]
        self.si = np.where(same)[0]; self.sj = self.si + 1                         # stretch pairs
        self.L0 = np.linalg.norm(self.X[self.sj] - self.X[self.si], axis=1)
        tri = np.where(same[1:] & same[:-1])[0]                                    # bend triples (b-1, b, b+1), b = tri + 1
        self.bi = tri; self.bj = tri + 1; self.bk = tri + 2
        l = 0.5 * (np.linalg.norm(self.X[self.bj] - self.X[self.bi], axis=1) + np.linalg.norm(self.X[self.bk] - self.X[self.bj], axis=1))
        EI = self.n[self.bj] * HAIR_A * bend_scale
        self.b_k = EI / l ** 3                                                     # stiffness of C = x[i-1] - 2 x[i] + x[i+1]
        seglen = np.zeros(M); np.add.at(seglen, self.si, 0.5 * self.L0); np.add.at(seglen, self.sj, 0.5 * self.L0)
        self.m = np.maximum(self.n * HAIR_LAMBDA * seglen, 1e-9)                   # true mass: sets the weight
        # inertial mass, scaled up where the explicit bending force needs it (dt <= 0.35 sqrt(m / k): the stencil's largest
        # eigenvalue is 16 k). Mass scaling changes how fast the rod moves, not where it comes to rest (quasi-static).
        kn = np.zeros(M); np.maximum.at(kn, self.bi, self.b_k); np.maximum.at(kn, self.bj, self.b_k); np.maximum.at(kn, self.bk, self.b_k)
        self.mi = np.maximum(self.m, kn * (dt / 0.35) ** 2)
        self.idx = np.arange(M) - np.r_[0, np.cumsum(np.bincount(self.rod))[:-1]][self.rod]     # index along its rod
        self.s_lam = np.zeros(len(self.si))                                        # stretch multipliers of the last substep (tension = lam / dt^2)
        self.pins = []                                                             # (node, target point)
        self.ext = np.zeros_like(self.X)                                           # external force per node, N
        self.t = 0.0
        self.contact_skip = None
        self.links = None                                                          # (i, j, rest, k): soft ties between rods (a ribbon's
        self.stats = {}                                                            # rods tied side by side), k the share corrected per pass

    # ------------------------------------------------------------------ one substep
    def substep(self):
        dt = self.dt
        w = np.where(self.fixed, 0.0, 1.0 / self.mi)
        X0 = self.X
        C = X0[self.bi] - 2 * X0[self.bj] + X0[self.bk]                             # bending as a force (exact stiffness)
        F = self.m[:, None] * self.g[None] + self.ext
        Fb = -self.b_k[:, None] * C
        F = F.copy()
        np.add.at(F, self.bi, Fb); np.add.at(F, self.bj, -2 * Fb); np.add.at(F, self.bk, Fb)
        V = self.V + dt * F / self.mi[:, None]
        V *= max(0.0, 1.0 - self.damp * dt)
        V[self.fixed] = 0.0
        P = X0 + dt * V
        P[self.fixed] = X0[self.fixed]
        # contacts found once a substep
        rmax = float(self.r.max())
        # pairs among the moving nodes, and moving against fixed; never fixed against fixed (a laid, pinned bun is thousands
        # of fixed nodes in contact: searching their pairs every substep cost five times the rest of the step)
        mv = np.where(~self.fixed)[0]; fx = np.where(self.fixed)[0]
        pr = np.zeros((0, 2), int)
        if len(mv):
            tm_ = cKDTree(P[mv])
            q = tm_.query_pairs(2.0 * rmax, output_type='ndarray')
            pr = np.c_[mv[q[:, 0]], mv[q[:, 1]]] if len(q) else pr
            if len(fx):
                sp = tm_.sparse_distance_matrix(cKDTree(P[fx]), 2.0 * rmax, output_type='ndarray')
                if len(sp):
                    pr = np.vstack([pr, np.c_[mv[sp['i']], fx[sp['j']]]])
        if len(pr):
            a, b = pr[:, 0], pr[:, 1]
            skip = self.contact_skip if self.contact_skip is not None else np.maximum(np.ceil((self.r[a] + self.r[b]) / np.maximum(self.L0.mean(), 1e-9)) + 1, 3)
            keep = (self.rod[a] != self.rod[b]) | (np.abs(self.idx[a] - self.idx[b]) > skip)
            keep &= ~(self.fixed[a] & self.fixed[b])
            a, b = a[keep], b[keep]
        else:
            a = b = np.zeros(0, int)
        rsum = self.r[a] + self.r[b]
        s_lam = np.zeros(len(self.si))
        M = len(P)
        pen_max = 0.0
        for _ in range(self.iters):
            # contacts between wisps (Jacobi, averaged), with friction on the tangential move since the substep's start
            if len(a):
                d = P[a] - P[b]; L = np.linalg.norm(d, axis=1)
                hit = L < rsum
                if hit.any():
                    ah, bh = a[hit], b[hit]; nrm = d[hit] / np.maximum(L[hit], 1e-12)[:, None]; pen = (rsum[hit] - L[hit])
                    pen_max = max(pen_max, float(pen.max()))
                    wa, wb = w[ah], w[bh]; ws = wa + wb; ok = ws > 0
                    corr = np.zeros_like(nrm); corr[ok] = nrm[ok] * (pen[ok] / ws[ok])[:, None]
                    # friction: the relative tangential move, taken back up to mu x the normal correction
                    rel = (P[ah] - X0[ah]) - (P[bh] - X0[bh])
                    relt = rel - (rel * nrm).sum(1)[:, None] * nrm
                    lt = np.linalg.norm(relt, axis=1)
                    f = np.minimum(1.0, self.mu * pen / np.maximum(lt, 1e-12))
                    fr = np.zeros_like(nrm); fr[ok] = -relt[ok] * (f[ok] / ws[ok])[:, None]
                    tot = corr + fr
                    D = np.zeros_like(P); cnt = np.zeros(M)
                    np.add.at(D, ah, tot * wa[:, None]); np.add.at(D, bh, -tot * wb[:, None])
                    np.add.at(cnt, ah, 1); np.add.at(cnt, bh, 1)
                    P += D / np.maximum(cnt, 1)[:, None]
            # the body
            if self.collide is not None:
                gap, nb = self.collide(P, self.r)
                hit = (gap < 0) & ~self.fixed
                if hit.any():
                    push = -gap[hit]
                    P[hit] += nb[hit] * push[:, None]
                    rel = P[hit] - X0[hit]
                    relt = rel - (rel * nb[hit]).sum(1)[:, None] * nb[hit]
                    lt = np.linalg.norm(relt, axis=1)
                    f = np.minimum(1.0, self.mu_body * push / np.maximum(lt, 1e-12))
                    P[hit] -= relt * f[:, None]
            # ties between rods (soft, Jacobi): rods of one ribbon held at their places across it
            if self.links is not None:
                li, lj, l0, lk = self.links
                d = P[lj] - P[li]; L = np.linalg.norm(d, axis=1); u = d / np.maximum(L, 1e-12)[:, None]
                wi, wj = w[li], w[lj]; ws = wi + wj; ok = ws > 0
                c = np.where(ok, lk * (L - l0) / np.where(ok, ws, 1.0), 0.0)
                D = np.zeros_like(P); cnt = np.zeros(M)
                np.add.at(D, li, u * (c * wi)[:, None]); np.add.at(D, lj, -u * (c * wj)[:, None])
                np.add.at(cnt, li, 1); np.add.at(cnt, lj, 1)
                P += D / np.maximum(cnt, 1)[:, None]
            # stretch last (hard): one Newton step of every rod's distance constraints at once, a tridiagonal solve per rod
            # (Deul et al. 2018, "Direct position-based solver for stiff rods"). Gauss-Seidel passes left a 60 node chain
            # under 3 N stretched 9 to 14%: rejected by self.
            for _n in range(2):
                dl = self._stretch_direct(P, w)
                s_lam = s_lam - dl
            for node, tgt in self.pins:
                P[node] = tgt
        P[self.fixed] = X0[self.fixed]
        self.V = (P - X0) / dt
        self.V[self.fixed] = 0.0
        self.X = P
        self.s_lam = s_lam
        self.t += dt
        self.stats = dict(contacts=int(len(a)), pen_max=pen_max)

    def _stretch_setup(self):
        nrod = int(self.rod.max()) + 1
        cnt = np.bincount(self.rod[self.si], minlength=nrod)                       # stretch pairs per rod
        self._sn = int(cnt.max())
        first = np.r_[0, np.cumsum(cnt)[:-1]]
        pos = np.arange(len(self.si)) - first[self.rod[self.si]]                   # place of each pair along its rod
        row = np.cumsum(cnt > 0) - 1                                               # only rods that have pairs get a row (a laid bun
        self._srow = row[self.rod[self.si]]; self._scol = pos                      # rides as thousands of one-node rods: empty rows
        self._smap = np.full((int((cnt > 0).sum()), self._sn), -1)                 # cost 70% of the step)
        self._smap[self._srow, self._scol] = np.arange(len(self.si))

    def _stretch_direct(self, P, w):
        if not hasattr(self, '_smap'):
            self._stretch_setup()
        mp = self._smap; ok = mp >= 0; q = np.where(ok, mp, 0)
        i = self.si[q]; j = self.sj[q]
        d = P[j] - P[i]; L = np.linalg.norm(d, axis=2); u = d / np.maximum(L, 1e-12)[..., None]
        C = np.where(ok, L - self.L0[q], 0.0)
        wi = np.where(ok, w[i], 0.0); wj = np.where(ok, w[j], 0.0)
        diag = wi + wj
        dead = diag <= 0
        diag = np.where(dead, 1.0, diag); C = np.where(dead, 0.0, C)
        off = np.zeros_like(diag)                                                  # A[k, k+1] = -w(shared node) u_k . u_k+1
        off[:, :-1] = -wj[:, :-1] * (u[:, :-1] * u[:, 1:]).sum(2) * (ok[:, :-1] & ok[:, 1:])
        n = self._sn
        cp = np.zeros_like(diag); dp = np.zeros_like(diag)                         # Thomas, all rods at once
        rhs = -C
        cp[:, 0] = off[:, 0] / diag[:, 0]; dp[:, 0] = rhs[:, 0] / diag[:, 0]
        for k in range(1, n):
            den = diag[:, k] - off[:, k - 1] * cp[:, k - 1]
            den = np.where(np.abs(den) < 1e-30, 1e-30, den)
            cp[:, k] = off[:, k] / den
            dp[:, k] = (rhs[:, k] - off[:, k - 1] * dp[:, k - 1]) / den
        lam = np.zeros_like(diag); lam[:, -1] = dp[:, -1]
        for k in range(n - 2, -1, -1):
            lam[:, k] = dp[:, k] - cp[:, k] * lam[:, k + 1]
        lam = np.where(ok & ~dead, lam, 0.0)
        np.add.at(P, j[ok], (u * (wj * lam)[..., None])[ok])
        np.add.at(P, i[ok], -(u * (wi * lam)[..., None])[ok])
        out = np.zeros(len(self.si)); out[mp[ok]] = lam[ok]
        return out

    def step(self, n=1):
        for _ in range(n):
            self.substep()

    # ------------------------------------------------------------------ measures
    def tension(self, seg):
        """Tension (N) in stretch pairs seg (indices into si), from the last substep."""
        return self.s_lam[seg] / self.dt ** 2

    def stretch(self):
        L = np.linalg.norm(self.X[self.sj] - self.X[self.si], axis=1)
        return float(np.abs(L / self.L0 - 1).max())

    def kinetic(self):
        return float(0.5 * (self.mi * (self.V ** 2).sum(1)).sum())

    def bend_radius_min(self):
        C = self.X[self.bi] - 2 * self.X[self.bj] + self.X[self.bk]
        l = 0.5 * (np.linalg.norm(self.X[self.bj] - self.X[self.bi], axis=1) + np.linalg.norm(self.X[self.bk] - self.X[self.bj], axis=1))
        k = np.linalg.norm(C, axis=1) / l ** 2
        return float(1.0 / max(k.max(), 1e-9)), self.r[self.bj][np.argmax(k)]

    def overlap(self):
        """Worst overlap between wisps as a share of their radii' sum, and into the body (m)."""
        tree = cKDTree(self.X)
        pr = tree.query_pairs(2.0 * float(self.r.max()), output_type='ndarray')
        worst = 0.0
        if len(pr):
            a, b = pr[:, 0], pr[:, 1]
            keep = (self.rod[a] != self.rod[b]) | (np.abs(self.idx[a] - self.idx[b]) > 3 * np.ceil((self.r[a] + self.r[b]) / self.L0.mean()))
            a, b = a[keep], b[keep]
            if len(a):
                L = np.linalg.norm(self.X[a] - self.X[b], axis=1)
                worst = float(np.max(1 - L / (self.r[a] + self.r[b])))
        body = 0.0
        if self.collide is not None:
            gap, _ = self.collide(self.X, self.r)
            body = float(max(0.0, -gap[~self.fixed].min()))
        return max(worst, 0.0), body


def bundle(base, axis, n_alive, wisps, seg, phi=PHI_LOOSE, launch=None):
    """A straight tail as hex-packed wisps. base: the tie's centre; axis: the tail's direction; n_alive(s): hairs still in the
    tail at arc length s (m); wisps: how many (1, 7, 19, 37: full hex rings); seg: node spacing (m).
    Returns X, rod, radius, n_hairs, and each wisp's (ring index, angle) for the hair mapping."""
    axis = np.asarray(axis, float); axis /= np.linalg.norm(axis)
    e1 = np.cross(axis, [0, 0, 1.0]);
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.array([1.0, 0, 0])
    e1 /= np.linalg.norm(e1); e2 = np.cross(axis, e1)
    # hex lattice points, nearest first
    pts = []
    R = 6
    for q in range(-R, R + 1):
        for r_ in range(-R, R + 1):
            pts.append((q + 0.5 * r_, np.sqrt(3) / 2 * r_))
    pts = np.array(pts); o = np.argsort(np.hypot(pts[:, 0], pts[:, 1]), kind='stable'); pts = pts[o][:wisps]
    s = np.arange(4000) * seg
    nal = np.array([n_alive(v) for v in s])
    last = int(np.argmax(nal < 0.03 * nal[0])) if (nal < 0.03 * nal[0]).any() else len(nal)
    s = s[:last]; nal = nal[:last]
    nw = nal / wisps
    rw = wisp_radius(nw, phi(s) if callable(phi) else phi)
    X = []; rod = []; rad = []; nh = []
    for k, (u, v) in enumerate(pts):
        off = (u * e1[None] + v * e2[None]) * (2 * rw[:, None])                     # the lattice closes up as the wisps thin
        X.append(np.asarray(base, float)[None] + axis[None] * s[:, None] + off)
        rod.append(np.full(len(s), k)); rad.append(rw); nh.append(nw)
    return np.concatenate(X), np.concatenate(rod), np.concatenate(rad), np.concatenate(nh), pts, s
