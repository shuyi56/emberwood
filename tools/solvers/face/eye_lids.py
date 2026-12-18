"""The eyelids for the traced eye (eye_trace.py), solved in 3D on the eyeball (study round 2, 2026-12-18).

The two lid margins are curves on the lids' bed (the ball with its cornea, and past the ball the socket's tissue out to
the corners): the upper an upward arc, the lower a downward one, both wrapping back round the ball toward the corners.
They are not an outline drawn in the front view. Each is the bed cut by a plane through the two corners: the tarsal
plate is a band slung between the canthal tendons and drawn over the ball, and a tight band over a ball lies in a
plane. The plane's tilt is solved so the margin passes the measured distance over (under) the pupil; where the arc
peaks, how it wraps in depth and how it rides over the cornea then follow from the ball, and are gauged, not set. The lid is
then a solid standing off the bed along the ball's normal, so its margin is a strip square to the ball (the lesson of
docs/faces/eye-shape.md, section 4), with a rounded front lip.

Frame: eye_trace.py's (mm, eyeball centre at the origin, +z out, +y up). This is the subject's right eye: the nose is
toward +x (the viewer's right), the temple toward -x.

    import eye_lids; L = eye_lids.Lids(EYE, geometry(EYE))
    L.march(o, d, tmax)        nearest hit of each ray with the lids (inf: none)
    L.solid(p)                 the solid's radius along each point's direction, the material, mm into the lid
    python3 tools/solvers/face/eye_lids.py OUT      the solve's gauges (lids.json) and the section sheet (lid-sections.png)
"""
import json
import math
import os
import sys

import numpy as np

LID = dict(
    fissure=27.5,                 # corner to corner, mm (docs/faces/eye-shape.md: 25.1 to 31 by method; Rana 2023, Jayaratne 2013)
    nasal_share=0.537,            # the inner corner's share of it from the pupil (the creator: a quarter of the IPD in, 1.1 ball radii out)
    mrd1=4.0, mrd2=5.4,           # pupil centre to the upper and lower margin (Rana 2023 3.6 / 5.0; Vaca 2021 4.54 / 5.93)
    outer_up=2.0,                 # the outer corner above the inner (Vaca 2021 2.55; van den Bosch 1999 1.9)
    line_below=1.3,               # the corner line under the pupil at the pupil (the creator's ORBIT_LIFE.lift)
        margin_t=2.0,                 # the margin's thickness (Entokey, Anatomy of the Eyelids)
    canthus_r_med=1.0, canthus_r_lat=0.4,   # the corners' radii: the creator's ORBIT_LIFE ("slightly rounded" medial, "more acute" lateral)
    inner='caruncle',             # the inner corner: 'caruncle' (the lids wrap the tear lake's body, below) or 'point' (both planes through the corner)
    lacus_tip_r=1.0,              # the U at the inner corner (docs/faces/eye-shape.md section 7: 1.0 mm, the floor for a corner that holds the lacus)
    caruncle_size=[3.0, 5.0],     # the body the lids wrap, broad and high (Levy 2009, in docs/faces/eye-shape.md section 7): the top of Valencia's range
    caruncle_seen=[1.8, 3.7, 1.5],   # the caruncle's own swell: across, vertical, height (the middle of Valencia 2019: 1.1-2.5, 2.3-5.0, 1.5-3.0 mm)
    caruncle_at=2.2,              # PROVISIONAL: its centre from the corner's tip, along the lake
    lake_len=6.0,                 # the lids' lacrimal part: corner to punctum 6.0 upper, 6.5 lower (Messiha 2017); the lids lie on the ball lateral of it (PMC3566239)
    plica_at=4.2, lake_dip=0.6,   # PROVISIONAL: the plica's fold from the tip, and how far the lake's floor lies under the lids' bed
    conj=[0.72, 0.50, 0.46],      # PROVISIONAL: the lake's lining, scene linear
    caruncle_cover=0.5,           # PROVISIONAL: how much of the caruncle's height each lid lies over
    caruncle_deep=1.2, caruncle_back=1.0,   # PROVISIONAL: its half-depth, and its centre behind the lids' bed
    bed='tight',                  # 'tight': the cone from each corner (kept). 'swell': the rejected first bed
    taper=3.0,                    # PROVISIONAL: the reach, from a corner, over which the margin thins to a fifth
    lip_r=0.6,                    # the front lip's rounding (the creator: 0.3 of the thickness)
    crease=8.0,                   # the upper crease over the margin (PMC5586704, women 7.98)
    crease_d=0.6, fold=1.5, cheek=1.0,    # PROVISIONAL: the crease's depth, the fold over it and the lower lid's swell
    outer_z=3.6,                  # the outer corner ahead of the ball's centre (docs/face/eye-socket-seating.md, measured on the guide head)
    inner_z=8.0,                  # the inner corner 5 mm behind the cornea's apex: nasion 10 mm ahead of the cornea (Mowlavi 2003) and 15 mm ahead of the medial canthus (Rohrich 2020), both in docs/faces/sculpt-study.md; the sculpt itself reads 2.9 mm
    caruncle_w=5.0,               # the creator's; no source found
    skin=[0.52, 0.34, 0.27], margin=[0.56, 0.30, 0.26], caruncle=[0.55, 0.22, 0.20],     # PROVISIONAL: albedos, scene linear
)
RB = 21.5                        # a sphere holding all of the lids


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Lids:
    def __init__(self, E, G, P=None):
        self.E, self.G, self.P = E, G, dict(LID, **(P or {})); P = self.P
        xn, xt = P['fissure'] * P['nasal_share'], -P['fissure'] * (1 - P['nasal_share']); tilt = P['outer_up'] / P['fissure']
        yn, yt = -P['line_below'] - tilt * xn, -P['line_below'] - tilt * xt
        self.target_n, self.target_t = np.array([xn, yn, P['inner_z']]), np.array([xt, yt, P['outer_z']])      # the measured corners
        self.corner_n, self.corner_t = self.target_n.copy(), self.target_t.copy()                              # the planes' hinge points
        self.k_n = self.k_t = 0.0; self.tip_n, self.tip_t = self.target_n, self.target_t; self.r_n = self.r_t = 0.0
        self.car = P['inner'] == 'caruncle'
        if self.car:
            # the tear lake as the body the two lids wrap: a 1 mm ball at the corner's tip and, 1.5 mm further in, a ball
            # the size of the caruncle less what the lids lie over, joined (a round cone). The lids' margins come to it in
            # tangent, run along it, and meet round its tip.
            a1 = math.atan2(xn, P['inner_z']) - 0.25; b1 = math.asin(yn / np.linalg.norm(self.target_n))
            e = self.bed(np.array([a1]), np.array([b1]))[0] * np.array([math.cos(b1) * math.sin(a1), math.sin(b1), math.cos(b1) * math.cos(a1)]) - self.target_n
            e /= np.linalg.norm(e); self.r0 = P['lacus_tip_r']; self.r1 = 0.5 * P['caruncle_size'][1] - P['caruncle_cover']
            self.c0 = self.target_n + self.r0 * e; self.c1 = self.target_n + (self.r0 + 0.5 * P['caruncle_size'][0]) * e
        self._planes()
        if P['canthus_r_lat'] > 0:
            # the outer corner (and, with inner 'point', the inner): the two lids joined by a fillet (a smooth maximum of
            # their depths, of reach k), k solved so the join's tightest radius is the corner's, and the hinge point moved
            # out until the rounded tip sits on the measured corner (the creator's rule for its 2D wet line, here on the bed)
            ends = ((False, P['canthus_r_lat']),) if self.car else ((True, P['canthus_r_med']), (False, P['canthus_r_lat']))
            for _ in range(8):
                for nasal, want in ends:
                    lo, hi = 0.02, 7.0      # (past 7 the fillet reaches the pupil's margins and the hinge runs away)
                    for _ in range(22):
                        k = 0.5 * (lo + hi); setattr(self, 'k_n' if nasal else 'k_t', k); r, tip = self._tip(nasal)
                        lo, hi = (k, hi) if r < want else (lo, k)
                    if nasal: self.tip_n, self.r_n = tip, r
                    else: self.tip_t, self.r_t = tip, r
                e_n, e_t = (0 * self.target_n if self.car else self.target_n - self.tip_n), self.target_t - self.tip_t
                if max(np.linalg.norm(e_n), np.linalg.norm(e_t)) < 0.01: break
                self.corner_n, self.corner_t = self.corner_n + e_n, self.corner_t + e_t; self._planes()
        if self.car: self.r_n, _ = self._tip(True)

    def _planes(self):
        """each margin is the bed cut by a plane through the two hinge points and the margin's point over (under) the
        pupil: the tarsal plate is a band slung between the two canthal tendons and drawn over the ball, and a band
        drawn tight over a ball lies in a plane. The plane's tilt is the one unknown; the pupil's point sets it."""
        P = self.P
        self.an, self.at = math.atan2(self.corner_n[0], self.corner_n[2]), math.atan2(self.corner_t[0], self.corner_t[2])
        self.bn, self.bt = math.asin(self.corner_n[1] / np.linalg.norm(self.corner_n)), math.asin(self.corner_t[1] / np.linalg.norm(self.corner_t))
        for top, y in ((True, P['mrd1']), (False, -P['mrd2'])):
            lo, hi = (0.0, 1.2) if top else (-1.2, 0.0)
            for _ in range(50):
                b = 0.5 * (lo + hi); r = self.bed(np.array([0.0]), np.array([b]))[0]
                lo, hi = (b, hi) if r * math.sin(b) < y else (lo, b)
            M = r * np.array([0.0, math.sin(b), math.cos(b)])
            if self.car:      # through the outer hinge point and the pupil's point, and tangent to the caruncle's ball
                A = self.corner_t; w = (M - A) / np.linalg.norm(M - A); e1 = np.cross(w, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(w, e1)
                ca, cb = e1 @ (self.c1 - A), e2 @ (self.c1 - A); ph0, dph = math.atan2(cb, ca), math.acos(-self.r1 / math.hypot(ca, cb))
                ns = [math.cos(ph) * e1 + math.sin(ph) * e2 for ph in (ph0 + dph, ph0 - dph)]
                n = max(ns, key=lambda v: v[1]) if top else min(ns, key=lambda v: v[1])
            else:
                n = np.cross(self.corner_t - self.corner_n, M - self.corner_n); n /= np.linalg.norm(n); n = n * np.sign(n[1]) * (1 if top else -1)
            if top: self.n_up, self.m_up = n, M
            else: self.n_lo, self.m_lo = n, M
        self.pA = self.corner_t if self.car else self.corner_n
        if self.car:      # the planes' wedge ends at the plane through the two points of tangency
            h = np.cross(self.n_up, self.n_lo); self.n_half = h / np.linalg.norm(h) * np.sign(h[0])

    def _tip(self, nasal):
        """the opening's outline round one corner, traced from a point inside: its tightest radius and its tip (3D)"""
        sg = 1.0 if nasal else -1.0; a0 = (self.an if nasal else self.at) - sg * 0.35
        b0 = self.bt + (self.bn - self.bt) * (a0 - self.at) / (self.an - self.at)
        psi = np.linspace(-1.9, 1.9, 161); ca, sa = sg * np.cos(psi), np.sin(psi); lo = np.zeros(len(psi)); hi = np.full(len(psi), 0.9)
        for _ in range(40):
            m = 0.5 * (lo + hi); ins = self.depth(a0 + m * ca, b0 + m * sa)[0] > 0
            hi = np.where(ins, m, hi); lo = np.where(ins, lo, m)
        al, be = a0 + hi * ca, b0 + hi * sa; r = self.bed(al, be)
        X = np.stack([r * np.cos(be) * np.sin(al), r * np.sin(be), r * np.cos(be) * np.cos(al)], 1)
        A, B, C = X[:-8], X[4:-4], X[8:]; ab, bc, ca_ = np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1), np.linalg.norm(A - C, axis=1)
        area = 0.5 * np.linalg.norm(np.cross(B - A, C - A), axis=1); rad = ab * bc * ca_ / np.maximum(4 * area, 1e-12)
        setattr(self, 'trace_n' if nasal else 'trace_t', X)
        it = int(np.argmax(sg * X[:, 0])); dist = np.linalg.norm(X - X[it], axis=1); ang = float('nan')
        i1 = [i for i in range(2, it) if dist[i] >= 1.5 > dist[i + 1]]; i2 = [i for i in range(it + 1, len(X) - 2) if dist[i] < 1.5 <= dist[i + 1]]
        if i1 and i2:
            t1, t2 = X[i1[-1] - 2] - X[i1[-1] + 2], X[i2[0] + 2] - X[i2[0] - 2]
            ang = math.degrees(math.acos(np.clip(t1 @ t2 / np.linalg.norm(t1) / np.linalg.norm(t2), -1, 1)))
        setattr(self, 'ang_n' if nasal else 'ang_t', ang)
        return float(rad.min()), X[np.argmax(sg * X[:, 0])]

    # ---- the bed: the surface the lids lie on, as a radius along a direction from the eyeball's centre
    def ball(self, u):
        """the eyeball's radius along unit directions u: the globe, the cornea's conicoid inside the limbus"""
        E, G = self.E, self.G; R, Q, za = E['cornea_R'], E['cornea_Q'], G['za']
        A = u[:, 0] ** 2 + u[:, 1] ** 2 + (1 + Q) * u[:, 2] ** 2; B = 2 * u[:, 2] * (R - (1 + Q) * za); C = (1 + Q) * za * za - 2 * R * za
        t = (-B + np.sqrt(np.clip(B * B - 4 * A * C, 0, None))) / (2 * A)
        return np.where(u[:, 2] * E['globe_r'] > G['zl'], np.maximum(t, E['globe_r']), E['globe_r'])

    def tissue(self, u):
        """past the ball: the lids drawn tight from the ball to each corner. From a corner the tight surface is the cone
        of the corner's tangents to the globe (with the globe, the convex hull of ball and corners), so the bed has no
        valley between ball and corner. Along a direction at angle th from the corner's, the cone's radius is
        R / sin(th + g), sin g = R / the corner's distance; it meets the globe at th = 90 degrees - g, in tangent."""
        R = self.E['globe_r']; out = np.full(len(u), R)
        if self.P['bed'] == 'swell':      # the first bed, kept for the comparison sheet: a swell of the radius toward each corner. It leaves a valley.
            al = np.arctan2(u[:, 0], u[:, 2]); an, at = math.atan2(self.corner_n[0], self.corner_n[2]), math.atan2(self.corner_t[0], self.corner_t[2])
            return R + (np.linalg.norm(self.corner_n) - R) * sstep(math.radians(30), an, al) + (np.linalg.norm(self.corner_t) - R) * sstep(math.radians(40), -at, -al)
        for c in (self.corner_n, self.corner_t):
            cl = np.linalg.norm(c); g = math.asin(R / cl); th = np.arccos(np.clip(u @ (c / cl), -1, 1))
            cone = np.where(th < math.pi / 2 - g, R / np.sin(np.minimum(th, math.pi / 2 - g) + g), R)
            if c is self.corner_n and self.P['inner'] == 'caruncle':
                # "the lids leave the ball only at the tear lake": the tight surface holds from the corner to the puncta
                # (lake_len), and gives way to the ball over the next few mm
                L = self.P['lake_len']; cone = R + (cone - R) * sstep(L + 5.5, L - 2.0, np.linalg.norm(u * cone[:, None] - c, axis=1))
            out = np.maximum(out, cone)
        return out

    def bed(self, al, be):
        u = np.stack([np.cos(be) * np.sin(al), np.sin(be), np.cos(be) * np.cos(al)], 1)
        return np.maximum(self.ball(u), self.tissue(u))

    # ---- the margins
    def into(self, al, be):
        """mm along the bed from each margin into its lid (negative in the opening), for directions (azimuth, elevation)"""
        u = np.stack([np.cos(be) * np.sin(al), np.sin(be), np.cos(be) * np.cos(al)], 1); r = self.bed(al, be); q = u * r[:, None] - self.pA
        du = (q @ self.n_up) / np.sqrt(np.clip(1 - (u @ self.n_up) ** 2, 0.09, None))
        dl = (q @ self.n_lo) / np.sqrt(np.clip(1 - (u @ self.n_lo) ** 2, 0.09, None))
        return du, dl, r, u

    def depth(self, al, be):
        """mm into the lids from the opening's outline (negative in the opening): the two lids' depths joined by a
        fillet of reach k (k_n at the nose's corner, k_t at the temple's). Also which lid, the bed's radius, the direction."""
        du, dl, bed, u = self.into(al, be)
        k = self.k_t + (self.k_n - self.k_t) * sstep(-0.3, 0.3, al)
        if self.car: k = self.k_t * (1 - sstep(-0.6, -0.2, al))
        d = np.maximum(du, dl) + np.where(k > 1e-6, np.clip(k - np.abs(du - dl), 0, None) ** 2 / np.maximum(4 * k, 1e-6), 0)
        if self.car:      # the wedge up to the points of tangency, joined with the tear lake's round cone
            b3 = u * bed[:, None]
            d = np.minimum(np.maximum(d, (b3 - self.c1) @ self.n_half), self._round_cone(b3))
        d = np.maximum(d, np.maximum(-1e9 if self.car else al - self.an, self.at - al) * bed)      # (no opening past the hinge points; the tear lake closes itself)
        return d, du > dl, bed, u

    def _round_cone(self, p):
        """distance to the hull of the caruncle's ball (c1, r1) and the tip's (c0, r0) (Quilez, round cone)"""
        a, b, r1, r2 = self.c1, self.c0, self.r1, self.r0; ba = b - a; l2 = ba @ ba; rr = r1 - r2; a2 = l2 - rr * rr; il2 = 1.0 / l2
        pa = p - a; y = pa @ ba; z = y - l2; x2 = np.sum((pa * l2 - ba[None] * y[:, None]) ** 2, 1); y2 = y * y * l2; z2 = z * z * l2
        k = np.sign(rr) * rr * rr * x2
        return np.where(np.sign(z) * a2 * z2 > k, np.sqrt(x2 + z2) * il2 - r2,
                        np.where(np.sign(y) * a2 * y2 < k, np.sqrt(x2 + y2) * il2 - r1, (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1))

    def margin_points(self, top, n=500, lash=False):
        """a margin as a 3D curve on the bed, temple to nose (lash: the lash line, the margin's thickness out)"""
        al = np.linspace(self.at, self.an, n); lo = self.bt + (self.bn - self.bt) * (al - self.at) / (self.an - self.at); hi = lo + (1.3 if top else -1.3)
        ok = self.depth(al, lo)[0] < 0
        for _ in range(45):
            m = 0.5 * (lo + hi); ins = self.depth(al, m)[0] > 0
            hi = np.where(ins, m, hi); lo = np.where(ins, lo, m)
        al, be = al[ok], (0.5 * (lo + hi))[ok]; r = self.bed(al, be) + (self.P['margin_t'] if lash else 0)
        return np.stack([r * np.cos(be) * np.sin(al), r * np.sin(be), r * np.cos(be) * np.cos(al)], 1)

    # ---- the solid
    def solid(self, p):
        """along each point's direction: the radius the lids (or the caruncle) reach, 0 where the eye is bare; the
        material (1 skin, 2 margin, 3 caruncle); mm into the lid from its margin"""
        P = self.P; r = np.linalg.norm(p, axis=1); u = p / r[:, None]
        al = np.arctan2(u[:, 0], u[:, 2]); be = np.arcsin(np.clip(u[:, 1], -1, 1))
        d, top, bed, _ = self.depth(al, be)
        ball = self.ball(u); tis = self.tissue(u); self.a_tip = math.atan2(self.tip_n[0], self.tip_n[2])
        b3 = u * bed[:, None]      # the margin thins to a fifth where the two lids meet (docs/faces/eye-shape.md, section 4)
        thin = 0.2 + 0.8 * sstep(0.0, P['taper'], np.minimum(np.linalg.norm(b3 - self.tip_n, axis=1), np.linalg.norm(b3 - self.tip_t, axis=1)))
        dc = np.clip(d, 0, None); lip = P['lip_r'] * thin
        T = P['margin_t'] * thin - lip + np.sqrt(np.clip(lip * lip - (lip - np.minimum(dc, lip)) ** 2, 0, None))
        T = T + np.where(top, P['fold'] * sstep(P['crease'], P['crease'] + 5, dc) - P['crease_d'] * np.exp(-((dc - P['crease']) / 1.2) ** 2),
                         -0.4 * sstep(1.5, 5, dc) + (P['cheek'] + 0.4) * sstep(6, 13, dc))
        mat_in = 3
        if self.car:
            # the opening's floor as one surface: the ball; at the plica a fold up to the lake's floor, which lies a little
            # under the lids' bed and meets it at the opening's outline; on that floor the caruncle's swell
            b3 = u * bed[:, None]; e = (self.c1 - self.c0) / np.linalg.norm(self.c1 - self.c0); sl = (b3 - self.target_n) @ e
            nb = self.c1 / np.linalg.norm(self.c1); v = np.cross(nb, e); v /= np.linalg.norm(v)
            fold = 1 - sstep(P['plica_at'] - 0.8, P['plica_at'] + 0.8, sl)
            w, hgt, hi = P['caruncle_seen']; q = ((sl - P['caruncle_at']) / (0.5 * w)) ** 2 + (((b3 - self.target_n) @ v) / (0.5 * hgt)) ** 2
            swell = hi * np.clip(1 - q, 0, None) ** 0.9
            car = ball + (bed - ball) * fold - P['lake_dip'] * fold * sstep(0, 0.8, -d) + swell
            mat_in = np.where(swell > 0.05, 3, 4)
        else:
            car = self.E['globe_r'] + (tis - self.E['globe_r']) * 0.8 * sstep(self.a_tip - P['caruncle_w'] / 15.0, self.a_tip - 0.03, al) * np.sqrt(sstep(0, 1.2, -d))
        car = np.where(car > ball + 0.05, car, 0)
        S = np.where(d > 0, bed + T, car)
        mat = np.where(d > 0, np.where(d < 1.0, 2, 1), mat_in)
        return S, mat, d, r

    def inside(self, p):
        S, _, _, r = self.solid(p)
        return r < S

    def march(self, o, d, tmax=None, step=0.3):
        """the nearest hit of each ray o + t d with the lids, t in (0, tmax): stepped, then halved 7 times"""
        n = len(o); hit = np.full(n, np.inf)
        b = np.einsum('ij,ij->i', o, d); c = np.einsum('ij,ij->i', o, o) - RB * RB; disc = b * b - c
        sq = np.sqrt(np.clip(disc, 0, None)); t0 = np.maximum(-b - sq, 1e-4); t1 = -b + sq
        if tmax is not None: t1 = np.minimum(t1, tmax)
        idx = np.nonzero((disc > 0) & (t1 > t0))[0]
        if not len(idx): return hit
        t = t0[idx].copy(); lo_all, hi_all, id_all = [], [], []
        first = True
        while len(idx):
            ins = self.inside(o[idx] + t[:, None] * d[idx])
            if ins.any():
                id_all.append(idx[ins]); hi_all.append(t[ins]); lo_all.append(t[ins] if first else t[ins] - step)
            keep = ~ins & (t + step < t1[idx])
            idx, t = idx[keep], t[keep] + step; first = False
        if not id_all: return hit
        ids = np.concatenate(id_all); lo = np.concatenate(lo_all); hi = np.concatenate(hi_all)
        for _ in range(7):
            m = 0.5 * (lo + hi); ins = self.inside(o[ids] + m[:, None] * d[ids])
            hi = np.where(ins, m, hi); lo = np.where(ins, lo, m)
        hit[ids] = hi
        return hit

    def normal(self, p, h=0.03):
        """the solid's outward normal at surface points, by differences of r - S"""
        f = lambda q: (lambda s: s[3] - s[0])(self.solid(q))
        g = np.stack([f(p + h * e) - f(p - h * e) for e in np.eye(3)], 1)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)

    def gauges(self):
        up, lo = self.margin_points(True), self.margin_points(False)
        def bends(c, sign):      # the share of the curve that bends the right way in the front view (upper: down at its ends)
            x, y = c[:, 0], c[:, 1]; k = np.gradient(np.gradient(y, x), x)
            return float(np.mean(sign * k[5:-5] < 1e-4))
        at0 = lambda c: float(np.interp(0.0, c[:, 0], c[:, 1]))
        lim = self.E['limbus_r']
        return dict(
            fissure_width_mm=float(self.tip_n[0] - self.tip_t[0]), corner_radius_nasal_mm=self.r_n, corner_radius_temporal_mm=self.r_t, fillet_reach_mm=[self.k_n, self.k_t],
            lids_angle_1p5mm_from_tip_deg=[getattr(self, 'ang_n', None), getattr(self, 'ang_t', None)],
            tip_nasal=self.tip_n.tolist(), tip_temporal=self.tip_t.tolist(), fissure_height_at_pupil_mm=at0(up) - at0(lo), mrd1_mm=at0(up), mrd2_mm=-at0(lo),
            outer_corner_above_inner_mm=float(self.tip_t[1] - self.tip_n[1]),
            upper_peak_x_mm=float(up[np.argmax(up[:, 1]), 0]), upper_peak_y_mm=float(up[:, 1].max()),
            lower_low_x_mm=float(lo[np.argmin(lo[:, 1]), 0]), lower_low_y_mm=float(lo[:, 1].min()),
            upper_covers_cornea_mm=lim - at0(up), lower_covers_cornea_mm=lim + at0(lo),
            upper_bends_down_share=bends(up, 1), lower_bends_up_share=bends(lo, -1),
            upper_depth_range_mm=[float(up[:, 2].min()), float(up[:, 2].max())], lower_depth_range_mm=[float(lo[:, 2].min()), float(lo[:, 2].max())],
            upper_margin_depth_at_pupil_mm=float(np.interp(0.0, up[:, 0], up[:, 2])), lower_margin_depth_at_pupil_mm=float(np.interp(0.0, lo[:, 0], lo[:, 2])),
            upper_arc_length_mm=float(np.linalg.norm(np.diff(up, axis=0), axis=1).sum()), lower_arc_length_mm=float(np.linalg.norm(np.diff(lo, axis=0), axis=1).sum()),
            solved=dict(upper_plane_normal=self.n_up.tolist(), lower_plane_normal=self.n_lo.tolist(), planes_apart_deg=math.degrees(math.acos(-float(self.n_up @ self.n_lo))), hinge_nasal=self.corner_n.tolist(), hinge_temporal=self.corner_t.tolist()))

    def section_sheet(self, path):
        """the contour sheet: the two margins from the front and from above, a vertical cut through the pupil and a
        level cut through the corners"""
        from PIL import Image, ImageDraw, ImageFont
        s = 22; W, H = 2 * 20 * s, 2 * 15 * s; im = Image.new('RGB', (2 * W, 2 * H + 30), (250, 250, 248)); dr = ImageDraw.Draw(im)
        try: fo = ImageFont.load_default(size=15)
        except TypeError: fo = ImageFont.load_default()
        E, G = self.E, self.G; up, lo = self.margin_points(True), self.margin_points(False); lu, ll = self.margin_points(True, lash=True), self.margin_points(False, lash=True)
        def panel(k, title, ax, ay, y0):
            ox, oy = (k % 2) * W, (k // 2) * H + 30
            P = lambda q: (ox + W / 2 + q[ax] * s, oy + H / 2 - (q[ay] - y0) * s)
            dr.rectangle([ox, oy, ox + W - 1, oy + H - 1], outline=(200, 200, 200)); dr.text((ox + 8, oy + 6), title, fill=(20, 20, 20), font=fo)
            return P
        th = np.linspace(0, 2 * math.pi, 300)
        P = panel(0, 'Front: wet lines (blue upper, red lower), corners traced (green), lash lines (pale)', 0, 1, 0)
        for c, col in ((lu, (150, 180, 240)), (ll, (240, 170, 160)), (up, (30, 90, 200)), (lo, (210, 50, 40))):
            dr.line([P(q) for q in c], fill=col, width=2)
        for c in (getattr(self, 'trace_n', None), getattr(self, 'trace_t', None)):
            if c is not None: dr.line([P(q) for q in c], fill=(20, 140, 60), width=2)
        for r in (E['limbus_r'], E['pupil_r']):
            dr.line([P((r * math.cos(t), r * math.sin(t), 0)) for t in th], fill=(120, 120, 120), width=1)
        P = panel(1, 'From above: the same curves wrap back round the ball (z up the page)', 0, 2, 8)
        dr.line([P((E['globe_r'] * math.sin(t), 0, E['globe_r'] * math.cos(t))) for t in np.linspace(-1.5, 1.5, 200)], fill=(160, 160, 160), width=1)
        for c, col in ((lu, (150, 180, 240)), (ll, (240, 170, 160)), (up, (30, 90, 200)), (lo, (210, 50, 40))):
            dr.line([P(q) for q in c], fill=col, width=2)

        def cut(k, title, dirs, ax, ay, y0):
            P = panel(k, title, ax, ay, y0)
            u = dirs / np.linalg.norm(dirs, axis=1, keepdims=True); ball = self.ball(u); S = self.solid(u * 30.0)[0]
            dr.line([P(q) for q in u * ball[:, None]], fill=(120, 120, 120), width=2)
            seg = []
            for q, sv, bv in zip(u, S, ball):
                if sv > 0: seg.append(P(q * sv))
                else:
                    if len(seg) > 1: dr.line(seg, fill=(200, 110, 60), width=3)
                    seg = []
            if len(seg) > 1: dr.line(seg, fill=(200, 110, 60), width=3)
        b = np.linspace(-1.25, 1.25, 1500)
        cut(2, 'Vertical cut through the pupil (side view, z right): ball grey, lids orange', np.stack([0 * b, np.sin(b), np.cos(b)], 1), 2, 1, 0)
        a = np.linspace(-1.45, 1.25, 1500); bl = self.bt + (self.bn - self.bt) * (a - self.at) / (self.an - self.at)
        cut(3, 'Level cut along the corner line (from above, nose right): ball grey, lids and caruncle orange', np.stack([np.cos(bl) * np.sin(a), np.sin(bl), np.cos(bl) * np.cos(a)], 1), 0, 2, 8)
        dr.text((8, 6), 'Eyelids solved on the eyeball, %d px per mm' % s, fill=(20, 20, 20), font=fo)
        im.save(path)


def compare_beds(E, G, path):
    """before and after: the lids' bed along the corner line from above, and the margins from the front, for the swell
    bed (a valley between ball and corner) and the tight bed (convex). No corner fillet in either."""
    from PIL import Image, ImageDraw, ImageFont
    s = 24; W, H = 38 * s, 17 * s; im = Image.new('RGB', (2 * W, 2 * H + 30), (250, 250, 248)); dr = ImageDraw.Draw(im)
    try: fo = ImageFont.load_default(size=15)
    except TypeError: fo = ImageFont.load_default()
    for k, (kind, name) in enumerate((('swell', 'Before: support swells toward the corners'), ('tight', 'After: support drawn tight from ball to corner'))):
        L = Lids(E, G, dict(bed=kind, inner='point', canthus_r_med=0.0, canthus_r_lat=0.0)); g = L.gauges(); up, lo = L.margin_points(True), L.margin_points(False)
        a = np.linspace(L.at, L.an, 900); bl = L.bt + (L.bn - L.bt) * (a - L.at) / (L.an - L.at); r = L.bed(a, bl)
        bedc = np.stack([r * np.cos(bl) * np.sin(a), r * np.sin(bl), r * np.cos(bl) * np.cos(a)], 1)
        th = np.linspace(-1.35, 1.3, 300); ball = np.stack([E['globe_r'] * np.sin(th), 0 * th, E['globe_r'] * np.cos(th)], 1)
        ox = k * W
        P = lambda q: (ox + W / 2 + (q[0] - 1) * s, 30 + H * 0.82 - (q[2] - 3) * s)
        dr.line([P(q) for q in ball], fill=(170, 170, 170), width=1); dr.line([P(q) for q in bedc], fill=(40, 40, 40), width=3)
        dr.line([P(q) for q in up], fill=(30, 90, 200), width=2); dr.line([P(q) for q in lo], fill=(210, 50, 40), width=2)
        dr.text((ox + 8, 36), name + '. From above: support along the corner line (black), ball (grey), margins', fill=(20, 20, 20), font=fo)
        P = lambda q: (ox + W / 2 + (q[0] - 1) * s, 30 + H + H / 2 - (q[1] + 0.5) * s)
        for c, col in ((up, (30, 90, 200)), (lo, (210, 50, 40))): dr.line([P(q) for q in c], fill=col, width=2)
        for rr in (E['limbus_r'], E['pupil_r']): dr.line([P((rr * math.cos(t), rr * math.sin(t), 0)) for t in np.linspace(0, 6.3, 200)], fill=(150, 150, 150), width=1)
        dr.text((ox + 8, 36 + H), 'Front: upper margin bends the wrong way over %.0f %% of its length, lower over %.0f %%' % (100 * (1 - g['upper_bends_down_share']), 100 * (1 - g['lower_bends_up_share'])), fill=(20, 20, 20), font=fo)
        dr.rectangle([ox, 30, ox + W - 1, 30 + 2 * H - 1], outline=(200, 200, 200))
    dr.text((8, 6), 'Same lid solve (a plane through both corners, tilt from the pupil distances), two support surfaces', fill=(20, 20, 20), font=fo)
    im.save(path)


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import eye_trace as et
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    L = Lids(et.EYE, et.geometry(et.EYE)); g = L.gauges()
    json.dump(g, open(os.path.join(out, 'lids.json'), 'w'), indent=1); L.section_sheet(os.path.join(out, 'lid-sections.png'))
    compare_beds(et.EYE, et.geometry(et.EYE), os.path.join(out, 'lid-support-before-after.png'))
    print(json.dumps(g, indent=1))
