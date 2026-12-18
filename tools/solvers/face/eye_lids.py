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
    lip_r=0.6,                    # the front lip's rounding (the creator: 0.3 of the thickness)
    crease=8.0,                   # the upper crease over the margin (PMC5586704, women 7.98)
    crease_d=0.6, fold=1.5, cheek=1.0,    # PROVISIONAL: the crease's depth, the fold over it and the lower lid's swell
    outer_z=3.6,                  # the outer corner ahead of the ball's centre (docs/face/eye-socket-seating.md, measured on the guide head)
    inner_z=8.0,                  # PROVISIONAL: the inner corner ahead of the centre (that doc: no measured depth exists)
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
        self.corner_n, self.corner_t = np.array([xn, yn, P['inner_z']]), np.array([xt, yt, P['outer_z']])
        self.an, self.at = math.atan2(xn, P['inner_z']), math.atan2(xt, P['outer_z'])
        self.bn, self.bt = math.asin(yn / np.linalg.norm(self.corner_n)), math.asin(yt / np.linalg.norm(self.corner_t))
        # each margin is the bed cut by a plane through the two corners and the margin's point over (under) the pupil:
        # the tarsal plate is a band slung between the two canthal tendons and drawn over the ball, and a band drawn
        # tight over a ball lies in a plane. The plane's tilt is the one unknown; the pupil's point sets it.
        self.n_up = self.n_lo = None
        for top, y in ((True, P['mrd1']), (False, -P['mrd2'])):
            lo, hi = (0.0, 1.2) if top else (-1.2, 0.0)
            for _ in range(50):
                b = 0.5 * (lo + hi); r = self.bed(np.array([0.0]), np.array([b]))[0]
                lo, hi = (b, hi) if r * math.sin(b) < y else (lo, b)
            M = r * np.array([0.0, math.sin(b), math.cos(b)])
            n = np.cross(self.corner_t - self.corner_n, M - self.corner_n); n /= np.linalg.norm(n)
            if top: self.n_up, self.m_up = n * np.sign(n[1]), M
            else: self.n_lo, self.m_lo = -n * np.sign(n[1]), M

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
        for c in (self.corner_n, self.corner_t):
            cl = np.linalg.norm(c); g = math.asin(R / cl); th = np.arccos(np.clip(u @ (c / cl), -1, 1))
            out = np.maximum(out, np.where(th < math.pi / 2 - g, R / np.sin(np.minimum(th, math.pi / 2 - g) + g), R))
        return out

    def bed(self, al, be):
        u = np.stack([np.cos(be) * np.sin(al), np.sin(be), np.cos(be) * np.cos(al)], 1)
        return np.maximum(self.ball(u), self.tissue(u))

    # ---- the margins
    def into(self, al, be):
        """mm along the bed from each margin into its lid (negative in the opening), for directions (azimuth, elevation)"""
        u = np.stack([np.cos(be) * np.sin(al), np.sin(be), np.cos(be) * np.cos(al)], 1); r = self.bed(al, be); q = u * r[:, None] - self.corner_n
        du = (q @ self.n_up) / np.sqrt(np.clip(1 - (u @ self.n_up) ** 2, 0.09, None))
        dl = (q @ self.n_lo) / np.sqrt(np.clip(1 - (u @ self.n_lo) ** 2, 0.09, None))
        return du, dl, r, u

    def margin_points(self, top, n=400, lash=False):
        """a margin as a 3D curve on the bed, temple to nose (lash: the lash line, the margin's thickness out)"""
        al = np.linspace(self.at, self.an, n); lo = self.bt + (self.bn - self.bt) * (al - self.at) / (self.an - self.at); hi = lo + (1.3 if top else -1.3)
        for _ in range(45):
            m = 0.5 * (lo + hi); du, dl, _, _ = self.into(al, m); ins = (du if top else dl) > 0
            hi = np.where(ins, m, hi); lo = np.where(ins, lo, m)
        be = 0.5 * (lo + hi); r = self.bed(al, be) + (self.P['margin_t'] if lash else 0)
        return np.stack([r * np.cos(be) * np.sin(al), r * np.sin(be), r * np.cos(be) * np.cos(al)], 1)

    # ---- the solid
    def solid(self, p):
        """along each point's direction: the radius the lids (or the caruncle) reach, 0 where the eye is bare; the
        material (1 skin, 2 margin, 3 caruncle); mm into the lid from its margin"""
        P = self.P; r = np.linalg.norm(p, axis=1); u = p / r[:, None]
        al = np.arctan2(u[:, 0], u[:, 2]); be = np.arcsin(np.clip(u[:, 1], -1, 1))
        du, dl, bed, _ = self.into(al, be); top = du > dl
        d = np.maximum(np.maximum(du, dl), np.maximum(al - self.an, self.at - al) * bed)      # (no opening past the corners)
        ball = self.ball(u); tis = self.tissue(u)
        dc = np.clip(d, 0, None); lip = P['lip_r']
        T = P['margin_t'] - lip + np.sqrt(np.clip(lip * lip - (lip - np.minimum(dc, lip)) ** 2, 0, None))
        T = T + np.where(top, P['fold'] * sstep(P['crease'], P['crease'] + 5, dc) - P['crease_d'] * np.exp(-((dc - P['crease']) / 1.2) ** 2),
                         -0.4 * sstep(1.5, 5, dc) + (P['cheek'] + 0.4) * sstep(6, 13, dc))
        car = self.E['globe_r'] + (tis - self.E['globe_r']) * 0.8 * sstep(self.an - P['caruncle_w'] / 15.0, self.an - 0.1, al) * np.sqrt(sstep(0, 1.2, -d))
        car = np.where(car > ball + 0.05, car, 0)
        S = np.where(d > 0, bed + T, car)
        mat = np.where(d > 0, np.where(d < 1.0, 2, 1), 3)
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
            fissure_width_mm=float(up[-1, 0] - up[0, 0]), fissure_height_at_pupil_mm=at0(up) - at0(lo), mrd1_mm=at0(up), mrd2_mm=-at0(lo),
            outer_corner_above_inner_mm=float(up[0, 1] - up[-1, 1]),
            upper_peak_x_mm=float(up[np.argmax(up[:, 1]), 0]), upper_peak_y_mm=float(up[:, 1].max()),
            lower_low_x_mm=float(lo[np.argmin(lo[:, 1]), 0]), lower_low_y_mm=float(lo[:, 1].min()),
            upper_covers_cornea_mm=lim - at0(up), lower_covers_cornea_mm=lim + at0(lo),
            upper_bends_down_share=bends(up, 1), lower_bends_up_share=bends(lo, -1),
            upper_depth_range_mm=[float(up[:, 2].min()), float(up[:, 2].max())], lower_depth_range_mm=[float(lo[:, 2].min()), float(lo[:, 2].max())],
            upper_margin_depth_at_pupil_mm=float(np.interp(0.0, up[:, 0], up[:, 2])), lower_margin_depth_at_pupil_mm=float(np.interp(0.0, lo[:, 0], lo[:, 2])),
            upper_arc_length_mm=float(np.linalg.norm(np.diff(up, axis=0), axis=1).sum()), lower_arc_length_mm=float(np.linalg.norm(np.diff(lo, axis=0), axis=1).sum()),
            solved=dict(upper_plane_normal=self.n_up.tolist(), lower_plane_normal=self.n_lo.tolist(), planes_apart_deg=math.degrees(math.acos(-float(self.n_up @ self.n_lo))), corner_nasal=self.corner_n.tolist(), corner_temporal=self.corner_t.tolist()))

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
        P = panel(0, 'Front: wet lines (blue upper, red lower), lash lines (pale), limbus and pupil', 0, 1, 0)
        for c, col in ((lu, (150, 180, 240)), (ll, (240, 170, 160)), (up, (30, 90, 200)), (lo, (210, 50, 40))):
            dr.line([P(q) for q in c], fill=col, width=2)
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


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import eye_trace as et
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    L = Lids(et.EYE, et.geometry(et.EYE)); g = L.gauges()
    json.dump(g, open(os.path.join(out, 'lids.json'), 'w'), indent=1); L.section_sheet(os.path.join(out, 'lid-sections.png'))
    print(json.dumps(g, indent=1))
