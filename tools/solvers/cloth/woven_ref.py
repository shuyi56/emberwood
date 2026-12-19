"""The numpy reference of woven_rs (the Rust core of woven.py): the same constraints, in the same order, one at a time.
Slow (a Python loop per constraint): only for the step-for-step check on small sheets (tools/solvers/tests/
test_woven.py) and for the finite-difference checks of the gradients. The same API as woven_rs.Sheet."""
import math

import numpy as np


class Sheet:
    def __init__(self, x, w):
        self.x = np.array(x, float)
        self.p = self.x.copy()
        self.w = np.array(w, float)
        self.tris, self.hinges, self.ties, self.sews, self.floors, self.floor_tris = [], [], [], [], [], []
        self.mirror = np.zeros(0, np.int64)
        self.body = None
        self.s = dict(gravity=(0.0, 0.0, -9.81), damping=0.02, iterations=4, sew_lo=1e-3, sew_hi=0.0, sew_secs=0.3,
                      floor_alpha=0.0)
        self.t = 0.0

    # --- building (as woven_rs)
    def add_tris(self, T, dinv, alpha, lock):
        for k in range(len(T)):
            self.tris.append((tuple(int(v) for v in T[k]), np.array(dinv[k], float), np.array(alpha[k], float),
                              float(lock[k])))

    def add_hinges(self, H, rest, alpha):
        for k in range(len(H)):
            self.hinges.append((tuple(int(v) for v in H[k]), float(rest[k]), float(alpha[k])))

    def add_ties(self, I, J, rest, alpha, kind):
        for k in range(len(I)):
            self.ties.append((int(I[k]), int(J[k]), float(rest[k]), float(alpha[k]), int(kind[k])))

    def add_sews(self, a, b0, b1, t):
        for k in range(len(a)):
            self.sews.append((int(a[k]), int(b0[k]), int(b1[k]), float(t[k])))

    def add_floors(self, i, j, gap, tris):
        for k in range(len(i)):
            self.floors.append((int(i[k]), int(j[k]), float(gap[k])))
        self.floor_tris += [tuple(int(v) for v in t) for t in tris]

    def set_mirror(self, i):
        self.mirror = np.asarray(i, np.int64)

    def set_body(self, p, n, gap, friction, reach):
        from scipy.spatial import cKDTree
        n = np.asarray(n, float)
        self.body = dict(p=np.asarray(p, float), n=n / np.linalg.norm(n, axis=1, keepdims=True), gap=gap,
                         friction=friction, reach=reach, tree=cKDTree(np.asarray(p, float)))

    def set(self, gravity, damping, iterations, sew_lo, sew_hi, sew_secs, floor_alpha):
        self.s.update(gravity=tuple(gravity), damping=damping, iterations=iterations, sew_lo=sew_lo, sew_hi=sew_hi,
                      sew_secs=sew_secs, floor_alpha=floor_alpha)

    @property
    def pos(self):
        return self.x.copy()

    @pos.setter
    def pos(self, x):
        self.x = np.array(x, float)
        self.p = self.x.copy()

    # --- the constraints
    def _apply(self, idx, grads, c, at, lam):
        den = at + sum(self.w[i] * g @ g for i, g in zip(idx, grads))
        if den < 1e-30:
            return lam
        dl = (-c - at * lam) / den
        for i, g in zip(idx, grads):
            if self.w[i] > 0:
                self.x[i] += self.w[i] * dl * g
        return lam + dl

    def _f(self, v, d):
        e1 = self.x[v[1]] - self.x[v[0]]
        e2 = self.x[v[2]] - self.x[v[0]]
        return e1 * d[0] + e2 * d[2], e1 * d[1] + e2 * d[3]

    def _tri(self, k, h2, lam):
        v, d, al, lock = self.tris[k]
        c1, c2 = (d[0], d[2]), (d[1], d[3])
        for m, col in ((0, c1), (1, c2)):
            f = self._f(v, d)[m]
            l = np.linalg.norm(f)
            if l < 1e-12:
                continue
            u = f / l
            g1, g2 = u * col[0], u * col[1]
            lam[4 * k + m] = self._apply(v, [-(g1 + g2), g1, g2], l - 1.0, al[m] / h2, lam[4 * k + m])
        for m in (2, 3):
            f1, f2 = self._f(v, d)
            l1, l2 = np.linalg.norm(f1), np.linalg.norm(f2)
            if l1 < 1e-12 or l2 < 1e-12:
                continue
            u1, u2 = f1 / l1, f2 / l2
            c = float(np.clip(u1 @ u2, -1.0, 1.0))
            if m == 2:
                cval, sg = c, 1.0
            else:
                over = abs(c) - math.sin(lock)
                if over <= 0:
                    lam[4 * k + 3] = 0.0
                    continue
                cval, sg = over, math.copysign(1.0, c)
            kk = sg
            df1 = (u2 - c * u1) * kk / l1
            df2 = (u1 - c * u2) * kk / l2
            g1 = df1 * c1[0] + df2 * c2[0]
            g2 = df1 * c1[1] + df2 * c2[1]
            lam[4 * k + m] = self._apply(v, [-(g1 + g2), g1, g2], cval, al[m] / h2, lam[4 * k + m])

    def hinge_angle(self, v):
        x3, x4, x1, x2 = self.x[v[0]], self.x[v[1]], self.x[v[2]], self.x[v[3]]
        e = x4 - x3
        el = np.linalg.norm(e)
        n1 = np.cross(x1 - x3, x1 - x4)
        n2 = np.cross(x2 - x4, x2 - x3)
        a1, a2 = n1 @ n1, n2 @ n2
        if el < 1e-12 or a1 < 1e-24 or a2 < 1e-24:
            return None
        m1, m2 = n1 / math.sqrt(a1), n2 / math.sqrt(a2)
        th = math.atan2(np.cross(m1, m2) @ (e / el), m1 @ m2)
        u1 = n1 * el / a1
        u2 = n2 * el / a2
        u3 = n1 * ((x1 - x4) @ e) / el / a1 + n2 * ((x2 - x4) @ e) / el / a2
        u4 = -(n1 * ((x1 - x3) @ e) / el / a1 + n2 * ((x2 - x3) @ e) / el / a2)
        return th, [-u3, -u4, -u1, -u2]

    def _hinge(self, k, h2, lam, base):
        v, rest, al = self.hinges[k]
        r = self.hinge_angle(v)
        if r is None:
            return
        th, g = r
        c = th - rest
        if c > math.pi:
            c -= 2 * math.pi
        elif c < -math.pi:
            c += 2 * math.pi
        lam[base + k] = self._apply(v, g, c, al / h2, lam[base + k])

    def _tie(self, k, h2, lam, base):
        i, j, rest, al, kind = self.ties[k]
        d = self.x[j] - self.x[i]
        l = np.linalg.norm(d)
        if l < 1e-12:
            return
        c = l - rest
        if (kind == 1 and c < 0) or (kind == 2 and c > 0):
            lam[base + k] = 0.0
            return
        u = d / l
        lam[base + k] = self._apply((i, j), [-u, u], c, al / h2, lam[base + k])

    def _sew(self, k, at, lam, base):
        a, b0, b1, t = self.sews[k]
        q = self.x[b0] * (1 - t) + self.x[b1] * t
        d = self.x[a] - q
        l = np.linalg.norm(d)
        if l < 1e-12:
            return
        u = d / l
        if b0 == b1:
            lam[base + k] = self._apply((a, b0), [u, -u], l, at, lam[base + k])
        else:
            lam[base + k] = self._apply((a, b0, b1), [u, -(1 - t) * u, -t * u], l, at, lam[base + k])

    def _normals(self):
        N = np.zeros_like(self.x)
        for f in self.floor_tris:
            nr = np.cross(self.x[f[1]] - self.x[f[0]], self.x[f[2]] - self.x[f[0]])
            for i in f:
                N[i] += nr
        l = np.linalg.norm(N, axis=1, keepdims=True)
        return np.where(l > 1e-20, N / np.maximum(l, 1e-30), N)

    def _floor(self, k, h2, lam, base, N):
        i, j, gap = self.floors[k]
        n = N[j]
        c = (self.x[i] - self.x[j]) @ n - gap
        if c >= 0:
            lam[base + k] = 0.0
            return
        lam[base + k] = self._apply((i, j), [n, -n], c, self.s['floor_alpha'] / h2, lam[base + k])

    def _collide(self, neutral):
        b = self.body
        for i in range(len(self.x)):
            if self.w[i] == 0:
                continue
            d, j = b['tree'].query(self.x[i], k=1, distance_upper_bound=b['reach'])
            if not np.isfinite(d):
                continue
            nr = b['n'][j]
            depth = (self.x[i] - b['p'][j]) @ nr
            if depth >= b['gap']:
                continue
            push = nr * (b['gap'] - depth)
            q = self.x[i] + push
            if neutral:
                self.p[i] += push
            nl = np.linalg.norm(push)
            if b['friction'] > 0 and nl > 1e-12:
                sv = q - self.p[i]
                sv = sv - (sv @ nr) * nr
                sl = np.linalg.norm(sv)
                hold = b['friction'] * nl
                q = q - sv * (1.0 if sl <= hold else hold / max(sl, 1e-12))
            self.x[i] = q
            if neutral:
                vn = (self.x[i] - self.p[i]) @ nr
                if vn < 0:
                    self.p[i] += vn * nr

    def step(self, h, neutral=False):
        s = self.s
        keep = (1.0 - s['damping']) ** (h * 60.0)
        g = np.asarray(s['gravity'], float)
        live = self.w > 0
        v = (self.x[live] - self.p[live]) * keep
        self.p[live] = self.x[live]
        self.x[live] += v + g * h * h
        nt, nh, nti, ns, nf = len(self.tris), len(self.hinges), len(self.ties), len(self.sews), len(self.floors)
        lam = np.zeros(4 * nt + nh + nti + ns + nf)
        h2 = h * h
        fr = min(self.t / max(s['sew_secs'], 1e-9), 1.0)
        sew_at = (s['sew_lo'] + (s['sew_hi'] - s['sew_lo']) * fr) / h2
        bh, bt, bs, bf = 4 * nt, 4 * nt + nh, 4 * nt + nh + nti, 4 * nt + nh + nti + ns
        for it in range(s['iterations']):
            N = self._normals() if nf else None
            order = range(nt) if it % 2 == 0 else range(nt - 1, -1, -1)
            for k in order:
                self._tri(k, h2, lam)
            for k in range(nh):
                self._hinge(k, h2, lam, bh)
            for k in range(nti):
                self._tie(k, h2, lam, bt)
            for k in range(ns):
                self._sew(k, sew_at, lam, bs)
            for k in range(nf):
                self._floor(k, h2, lam, bf, N)
            self.x[self.mirror, 0] = 0.0
        if self.body is not None:
            self._collide(neutral)
        self.x[self.mirror, 0] = 0.0
        self.p[self.mirror, 0] = 0.0
        self.t += h
        return float(np.linalg.norm(self.x - self.p, axis=1).max())

    def settle(self, h, most, tol, damping=None):
        was = self.s['damping']
        if damping is not None:
            self.s['damping'] = damping
        hist, k = [], 0
        while k < most:
            far = self.step(h, True)
            k += 1
            if k % 10 == 0:
                hist.append(far)
                if far < tol:
                    break
        self.s['damping'] = was
        self.p = self.x.copy()
        return k, hist

    def tri_measures(self):
        out = []
        for v, d, _, _ in self.tris:
            f1, f2 = self._f(v, d)
            l1, l2 = np.linalg.norm(f1), np.linalg.norm(f2)
            out.append((l1 - 1, l2 - 1, math.asin(np.clip(f1 @ f2 / max(l1 * l2, 1e-24), -1, 1))))
        return np.array(out)

    def hinge_angles(self):
        return np.array([(self.hinge_angle(v) or (np.nan,))[0] for v, _, _ in self.hinges])

    def hinge_grad(self, k):
        r = self.hinge_angle(self.hinges[k][0])
        return np.zeros((4, 3)) if r is None else np.array(r[1])
