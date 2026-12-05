"""Benches for the lock mechanics (tools/solvers/hair/lock_rods.py), run before any bun is tied with it (John, 2026-12-04:
"Build it"). Each bench has a number to hit that does not come from this code.

  elastica   one wisp clamped level, hanging: its tip against the exact heavy elastica (EI th'' = w (L - s) cos th,
             solved by scipy's solve_bvp), at 5, 10 and 25 cm (1, 2 and 5 bending lengths).
  ponytail   Goldstein, Warren and Ball 2012, eq. 3: l^3 R'''' - (L - s) R'' + R' - Pi(R) = 0, Pi = Pi0 (1 - R / R*),
             Pi0 0.85, R* 6 cm for their 9500-hair switch, clamp radius 4 mm at 17 deg. Solved for their switch and for
             the Warden's tail (R* scaled by sqrt(N / 9500): the same hair per area at zero pressure). Gives the
             packing a free hanging tail has by distance from the tie: the check on PHI_LOOSE (0.165, calibrated).
  twist      the Warden's tail as 19 wisps, held out straight under tension and twisted by the hand: the outer wisps'
             helix angle against Hearle's tan(alpha) = 2 pi r T, the rope's thickness, its shortening against the
             ideal yarn's (1 + sec(alpha)) / 2 (Hearle et al. 1969, ch. 4).
  wrap       the twisted tail wound round its tie on a 90 mm sphere (the back of a head) by a hand that circles the
             tie keeping the pull, then pinned and let go: laps, overlaps, stretch, bend radius, the bun's size.

    python3 tools/hair/lock_bench.py GATHER.npz OUT --cache DIR [elastica] [ponytail] [twist] [wrap] [--quick]
Stages cached (stage_cache): 'lb-twist' (the twisted state), 'lb-wrap' (the wound, pinned state), keyed on the tail, the
settings and lock_rods' code. Views: back, side, top (colour-coded by wisp ring, and clay).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'solvers', 'hair'))
import lock_rods as LR  # noqa: E402
import stage_cache as SC  # noqa: E402

MM = 1.0 / 235.0                # scalp_field.MM (head heights per mm); the gather is in head heights
HAIR_MM_RULE_CM3 = 100.0        # bun_wind.BUN_HAIR_CM3
WISPS = 19                      # two hex rings round a centre wisp
SEG = 0.005                     # m
GRIP_M = 0.30                   # the hand holds the tail here: 63% of the hair is still in it (the rest has ended inside)
TIE_PACKING = 0.5               # pull_solve.TIE_PACKING
OPEN_M = 0.04                   # bun_pony.OPEN_MM: the bundle opens from the tie's packing to loose over this
PULL_N = 3.0                    # DRAFT: the hand's pull on the tail (the tail weighs 1.7 N; a firm hold, not a yank)
TWIST_TURNS = 2.0               # DRAFT: "twist the ponytail" until it is a firm rope (hair.com, AOL: research.md 7.17). One turn
#                                 (reference-bun2's loosened loops, strands 12 deg off their band) is the twist left after
#                                 loosening, not the twist wound with
TWIST_RATE = 0.25               # turns a second (slow: quasi-static)
PRESS_LAG = 2.1                 # rad: the second hand follows a third of a turn behind
WRAP_RATE = 0.08                # turns a second round the tie
SLIDE_BACK = 0.04               # m
SLIDE_GAIN, SLIDE_MAX = 0.05, 0.03   # m/s per N short of its share, and the fastest a lock slides (numerical: sets how fast, not where)
HEAD_R = 0.09                   # m: the back of the head as a sphere for the bench
PIN_EVERY_M = 0.025             # herhairdo, classic chignon: pins at the outer edge "every inch"


def tail_from_gather(path):
    G = np.load(path, allow_pickle=True)
    hp = G['head_paths'].astype(float); wh = G['hairs'][G['tied']].astype(float)
    way = np.linalg.norm(np.diff(hp, axis=1), axis=2).sum(1) / MM
    hair_mm = float(round(HAIR_MM_RULE_CM3 * 1000 / (wh.sum() * LR.HAIR_AREA * 1e6) + (way * wh).sum() / wh.sum()))
    rem = np.maximum(hair_mm - way, 5.0) / 1000.0
    o = np.argsort(rem); srt = rem[o]; cw = np.cumsum(wh[o][::-1])[::-1]
    return (lambda s: float(np.interp(s, srt, cw, left=cw[0], right=0.0))), float(wh.sum()), hair_mm


# ---------------------------------------------------------------------------------------------- drawing
PAL = [(0xe0, 0xa3, 0x2c), (0x2c, 0xa0, 0x6e), (0x9b, 0x4f, 0xd0), (0x2f, 0xc4, 0xd6), (0xd8, 0x3a, 0x6a), (0x8f, 0xd1, 0x3a), (0x4a, 0x6f, 0xd8)]


def draw(X, r, rod, views, path, title='', coded=True, size=420, extra=None, head=None, col_id=None):
    """Orthographic views of the wisps as sphere chains, painter sorted. views: (label, right axis, up axis, toward-eye axis)."""
    from PIL import Image, ImageDraw
    tiles = []
    lo = X.min(0) - r.max() * 2; hi = X.max(0) + r.max() * 2
    span = float((hi - lo).max()); mid = 0.5 * (lo + hi)
    for label, ax_r, ax_u, ax_e in views:
        im = Image.new('RGB', (size, size + 18), (245, 245, 247)); d = ImageDraw.Draw(im)
        sc = (size - 20) / span
        def px(P):
            return size / 2 + (P @ ax_r - mid @ ax_r) * sc, 18 + size / 2 - (P @ ax_u - mid @ ax_u) * sc
        if head is not None:
            c, R = head
            x, y = px(c); d.ellipse([x - R * sc, y - R * sc, x + R * sc, y + R * sc], fill=(214, 208, 200))
        # denser beads along each rod for a continuous look
        Xd = []; rd = []; kd = []
        for k in np.unique(rod):
            m = np.where(rod == k)[0]
            for f in (0.0, 0.5):
                Xd.append(X[m[:-1]] * (1 - f) + X[m[1:]] * f); rd.append(r[m[:-1]] * (1 - f) + r[m[1:]] * f); kd.append(np.full(len(m) - 1, k if col_id is None else col_id[m[0]]))
        Xd = np.concatenate(Xd); rd = np.concatenate(rd); kd = np.concatenate(kd)
        depth = Xd @ ax_e
        dn = (depth - depth.min()) / max(np.ptp(depth), 1e-9)
        for q in np.argsort(depth):
            x, y = px(Xd[q]); R = rd[q] * sc
            base = np.array(PAL[int(kd[q]) % len(PAL)] if coded else (176, 176, 176), float)
            sh = 0.55 + 0.45 * dn[q]
            d.ellipse([x - R, y - R, x + R, y + R], fill=tuple(int(v) for v in base * sh * 0.62))
            d.ellipse([x - R * 0.78, y - R * 0.78 - R * 0.08, x + R * 0.78, y + R * 0.78 - R * 0.08], fill=tuple(int(v) for v in base * sh * 0.85))
            d.ellipse([x - R * 0.45, y - R * 0.55, x + R * 0.35, y + R * 0.25], fill=tuple(int(min(255, v)) for v in base * sh * 1.0))
        if extra is not None:
            for P_, col in extra:
                x, y = px(P_); d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=col, outline=(0, 0, 0))
        # 20 mm scale bar
        d.line([10, size + 8, 10 + 0.02 * sc, size + 8], fill=(0, 0, 0), width=2); d.text((14 + 0.02 * sc, size + 2), '20 mm', fill=(0, 0, 0))
        d.text((6, 3), label, fill=(0, 0, 0))
        tiles.append(im)
    W = sum(t.width for t in tiles)
    sheet = Image.new('RGB', (W, tiles[0].height + (16 if title else 0)), 'white')
    x = 0
    for t in tiles:
        sheet.paste(t, (x, 16 if title else 0)); x += t.width
    if title:
        ImageDraw.Draw(sheet).text((6, 2), title, fill=(0, 0, 0))
    sheet.save(path)
    return sheet


def sections(X, r, rod, path, head, title=''):
    """Contour sheet: cuts through the wound bun (wisps cut by the plane drawn as their discs), the head's outline, 20 mm bar."""
    from PIL import Image, ImageDraw
    size = 420; tiles = []
    c, R = head
    cuts = (('midline cut (x = 0): head to the right', 0, 0.0, 1, 2), ('level cut through the tie (y = 0)', 1, 0.0, 0, 2), ('cut 25 mm below the tie (y = -25 mm)', 1, -0.025, 0, 2))
    span = 0.2
    for label, ax, at, a1, a2 in cuts:
        im = Image.new('RGB', (size, size + 18), (245, 245, 247)); d = ImageDraw.Draw(im); sc = size / span
        def px(u, v):
            return size / 2 + u * sc, 18 + size * 0.75 - v * sc
        # the head's circle in this plane
        dd = at - c[ax]; rc = np.sqrt(max(R * R - dd * dd, 0))
        x, y = px(c[a1], c[a2]); d.ellipse([x - rc * sc, y - rc * sc, x + rc * sc, y + rc * sc], fill=(214, 208, 200))
        off = np.abs(X[:, ax] - at); m = np.where(off < r)[0]
        for q in m:
            rr = np.sqrt(r[q] ** 2 - off[q] ** 2) * sc; x, y = px(X[q, a1], X[q, a2])
            col = PAL[int(rod[q]) % len(PAL)]
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=col, outline=tuple(int(v * 0.6) for v in col))
        d.line([10, size + 8, 10 + 0.02 * sc, size + 8], fill=(0, 0, 0), width=2); d.text((14 + 0.02 * sc, size + 2), '20 mm', fill=(0, 0, 0)); d.text((6, 3), label, fill=(0, 0, 0))
        tiles.append(im)
    sheet = Image.new('RGB', (size * len(tiles), size + 34), 'white')
    for k, t in enumerate(tiles):
        sheet.paste(t, (k * size, 16))
    ImageDraw.Draw(sheet).text((6, 2), title, fill=(0, 0, 0))
    sheet.save(path)


EX, EY, EZ = np.eye(3)
VIEWS3 = (('from behind (down the tie axis)', EX, EY, EZ), ('from her side', -EZ, EY, EX), ('from above', EX, EZ, -EY))


# ---------------------------------------------------------------------------------------------- bench: elastica
def bench_elastica(out):
    from scipy.integrate import solve_bvp
    ell = (LR.HAIR_A / (LR.HAIR_LAMBDA * LR.G)) ** (1 / 3)
    rows = []
    for L in (0.05, 0.10, 0.25):
        def f(s, y):
            return np.vstack([y[1], (L - s) * np.cos(y[0]) / ell ** 3])
        s = np.linspace(0, L, 400)
        sol = solve_bvp(f, lambda a, b: np.array([a[0], b[1]]), s, np.vstack([-1.2 * s / L, -1.2 / L * (1 - s / L)]), max_nodes=50000, tol=1e-6)
        th = sol.sol(s)[0]
        ex = float(np.sum(np.cos(th[:-1]) * np.diff(s))); ez = float(np.sum(np.sin(th[:-1]) * np.diff(s)))
        for seg in (0.005, 0.0025):
            n = int(round(L / seg)) + 2
            X = np.c_[(np.arange(n) - 1) * seg, np.zeros(n), np.zeros(n)]
            S = LR.Sim(X, np.zeros(n, int), np.full(n, 0.005), np.full(n, 4000.0), damp=3.0)
            S.fixed[:2] = True
            S.step(int(20 / S.dt))
            err = float(np.hypot(S.X[-1, 0] - ex, S.X[-1, 2] - ez) / L)
            rows.append(dict(L_cm=L * 100, seg_mm=seg * 1000, tip_mm=[round(S.X[-1, 0] * 1000, 1), round(S.X[-1, 2] * 1000, 1)],
                             exact_mm=[round(ex * 1000, 1), round(ez * 1000, 1)], err_share_of_L=round(err, 3), stretch=round(S.stretch(), 4)))
            print('elastica', rows[-1], file=sys.stderr)
    return dict(bending_length_cm=round(ell * 100, 2), rows=rows, worst_err=max(r['err_share_of_L'] for r in rows if r['seg_mm'] == 5.0))


# ---------------------------------------------------------------------------------------------- bench: Goldstein's ponytail
def goldstein(N, L, Rc, theta_c_deg=17.0):
    from scipy.integrate import solve_bvp
    ell = (LR.HAIR_A / (LR.HAIR_LAMBDA * LR.G)) ** (1 / 3)
    Pi0 = 0.85; Rs = 0.06 * np.sqrt(N / 9500.0)
    def f(s, y):
        return np.vstack([y[1], y[2], y[3], ((L - s) * y[2] - y[1] + Pi0 * (1 - y[0] / Rs)) / ell ** 3])
    def bc(a, b):
        return np.array([a[0] - Rc, a[1] - np.tan(np.radians(theta_c_deg)), b[2], b[3]])
    s = np.linspace(0, L, 300)
    g = np.vstack([Rc + 0.2 * s, np.full_like(s, 0.2), np.zeros_like(s), np.zeros_like(s)])
    sol = solve_bvp(f, bc, s, g, max_nodes=100000, tol=1e-5)
    return s, sol.sol(s)[0], sol.status


def bench_ponytail(n_alive, N, out):
    rep = {}
    s, R, st = goldstein(9500, 0.25, 0.004)
    rep['their_switch_9500_hairs_25cm'] = dict(status=int(st), R_mm_at_cm={int(c): round(float(np.interp(c / 100, s, R)) * 1000, 1) for c in (0, 5, 10, 15, 20, 25)})
    Rc = float(np.sqrt(N * LR.HAIR_AREA / (np.pi * TIE_PACKING)))
    L = 0.35
    s, R, st = goldstein(N, L, Rc)
    phi = np.array([n_alive(v) for v in s]) * LR.HAIR_AREA / (np.pi * R ** 2)
    rep['warden_tail'] = dict(status=int(st), hairs=round(N), clamp_radius_mm=round(Rc * 1000, 1),
                              R_mm_at_cm={int(c): round(float(np.interp(c / 100, s, R)) * 1000, 1) for c in (0, 5, 10, 15, 20, 25, 30)},
                              packing_at_cm={int(c): round(float(np.interp(c / 100, s, phi)), 3) for c in (0, 2, 5, 10, 15, 20, 25, 30)},
                              phi_loose_used=LR.PHI_LOOSE)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(s * 100, R * 1000); ax[0].set_xlabel('cm below the tie'); ax[0].set_ylabel("tail's radius, mm"); ax[0].set_title("Goldstein's ponytail equation, the Warden's tail", fontsize=9)
    ax[1].plot(s * 100, phi); ax[1].axhline(LR.PHI_LOOSE, color='r', ls='--', label='PHI_LOOSE 0.165 (calibrated)'); ax[1].set_ylim(0, 0.6)
    ax[1].set_xlabel('cm below the tie'); ax[1].set_ylabel('packing'); ax[1].legend(fontsize=8); ax[1].set_title('packing of the free hanging tail', fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(out, 'bench-ponytail.png'), dpi=90)
    return rep


# ---------------------------------------------------------------------------------------------- the hand
class Hand:
    """A rigid grip on the wisps' last nodes. c: its centre; (e1, e2, d): its frame, d along the tail; psi: its turn about
    d (the twist it has put in). The grip nodes sit at c + rot(psi)(offsets)."""

    def __init__(self, S, grip, axis):
        self.S = S; self.grip = np.array(grip).copy()
        self.c = S.X[grip].mean(0)
        d = np.asarray(axis, float); self.d = d / np.linalg.norm(d)
        e1 = np.cross(self.d, [0.0, 1.0, 0.0]);
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.array([1.0, 0, 0])
        self.e1 = e1 / np.linalg.norm(e1); self.e2 = np.cross(self.d, self.e1)
        off = S.X[grip] - self.c
        self.off = np.stack([off @ self.e1, off @ self.e2, off @ self.d], -1)
        self.psi = 0.0
        self.T = 0.0
        # the stretch pair just before each grip run (the last free segment of each wisp)
        first = {}
        for g in grip:
            k = S.rod[g]
            first[k] = min(first.get(k, g), g)
        self.seg = np.array([np.where(S.sj == g)[0][0] for g in first.values()])
        self.seg_rod = np.array(list(first.keys()))
        self.feed = np.zeros(int(S.rod.max()) + 1)                              # each wisp's length drawn through the hand (m)
        self.Tk = np.zeros(len(self.seg))
        S.fixed[grip] = True

    def aim(self, d, max_rad=0.002):
        """Turn the frame toward axis d by at most max_rad a call, carrying e1, e2 by the smallest rotation (no twist added)."""
        d = d / np.linalg.norm(d)
        v = np.cross(self.d, d); s_ = np.linalg.norm(v); c_ = float(self.d @ d)
        ang = float(np.arctan2(s_, c_))
        if ang > max_rad and s_ > 1e-9:
            k = v / s_
            d = self.d * np.cos(max_rad) + np.cross(k, self.d) * np.sin(max_rad)
            v = np.cross(self.d, d); s_ = np.linalg.norm(v); c_ = float(self.d @ d)
        if s_ > 1e-9:
            k = v / s_
            def rot(u):
                return u * c_ + np.cross(k, u) * s_ + k * (k @ u) * (1 - c_)
            self.e1 = rot(self.e1); self.e2 = rot(self.e2)
            self.e1 -= d * (self.e1 @ d); self.e1 /= np.linalg.norm(self.e1); self.e2 = np.cross(d, self.e1)
        self.d = d

    def place(self, scale=1.0):
        cs, sn = np.cos(self.psi), np.sin(self.psi)
        a = (self.off[:, 0] * cs - self.off[:, 1] * sn) * scale; b = (self.off[:, 0] * sn + self.off[:, 1] * cs) * scale
        ax = self.off[:, 2] + self.feed[self.S.rod[self.grip]]
        self.S.X[self.grip] = self.c + a[:, None] * self.e1 + b[:, None] * self.e2 + ax[:, None] * self.d
        self.S.V[self.grip] = 0.0

    def pull(self):
        """The tail's pull on the hand (N), smoothed."""
        tk = self.S.tension(self.seg)
        self.Tk += 0.02 * (tk - self.Tk)
        self.T = float(self.Tk.sum())
        return self.T

    def slide(self, pull_n, dt):
        """Slack hair slides through the hand: a stylist's hand runs down the tail as it twists, so every lock ends up taut
        (in a twisted yarn the inner fibres are shorter paths: Hearle et al. 1969, fibre migration). Each wisp is drawn
        through, or let back out, until it carries its share of the pull. It can come back out by SLIDE_BACK at most: that
        much hair is still in the tail past the hand (26% of the hairs reach 40 cm, the hand holds at 30)."""
        share = pull_n / len(self.seg)
        f = self.feed[self.seg_rod] + np.clip(SLIDE_GAIN * (share - self.Tk), -SLIDE_MAX, SLIDE_MAX) * dt
        self.feed[self.seg_rod] = np.maximum(f, -SLIDE_BACK)


    def regrip(self, seg_len):
        """Hair that has slid a whole segment through the hand is let go: the grip moves one node nearer the root on that
        lock and the node that passed the hand hangs free beyond it. Without this the slid nodes were carried out past the
        hand in a straight line (150 mm in the one-tail tie: rejected by self). A lock that is already held down right behind
        the hand cannot give any more."""
        S = self.S; changed = False
        for n_, k in enumerate(self.seg_rod):
            while self.feed[k] >= seg_len:
                sl = np.where(S.rod[self.grip] == k)[0]
                lo = int(self.grip[sl].min())
                if S.idx[lo] <= 4 or S.fixed[lo - 1]:
                    self.feed[k] = 0.999 * seg_len; break
                S.fixed[int(self.grip[sl].max())] = False
                self.grip[sl] = self.grip[sl] - 1
                S.fixed[self.grip[sl]] = True
                self.feed[k] -= seg_len
                self.seg[n_] = np.where(S.sj == lo - 1)[0][0]
                changed = True
        return changed

    def at(self):
        """Each rod's lower grip node's index along its rod (-1 for rods the hand does not hold)."""
        S = self.S; g = np.full(int(S.rod.max()) + 1, -1)
        for k in self.seg_rod:
            g[k] = int(S.idx[self.grip[S.rod[self.grip] == k]].min())
        return g


def build_tail(n_alive, N, axis=(0, 0, 1.0)):
    phi = lambda s: TIE_PACKING + (LR.PHI_LOOSE - TIE_PACKING) * np.clip(s / OPEN_M, 0, 1) ** 2 * (3 - 2 * np.clip(s / OPEN_M, 0, 1))
    al = lambda s: n_alive(s) if s <= GRIP_M + 2 * SEG else 0.0
    X, rod, rad, nh, pts, s = LR.bundle((0, 0, 0), axis, al, WISPS, SEG, phi=phi)
    return X, rod, rad, nh, pts, s


def set_packing(S, s_of, n_alive_w, phi_len):
    """Wisp radii for a packing phi_len past the tie's opening (the tie itself stays at its own)."""
    u = np.clip(s_of / OPEN_M, 0, 1); u = u * u * (3 - 2 * u)
    phi = TIE_PACKING + (phi_len - TIE_PACKING) * u
    S.r = LR.wisp_radius(n_alive_w, phi)


def run_twist(n_alive, N, out, log):
    X, rod, rad, nh, pts, s = build_tail(n_alive, N)
    S = LR.Sim(X, rod, rad, nh, gravity=(0, -LR.G, 0), damp=8.0)
    S.fixed[S.idx < 2] = True
    grip = np.where(S.idx >= S.idx.max() - 1)[0]
    H = Hand(S, grip, (0, 0, 1.0))
    s_of = s[S.idx]
    rec = []
    L0 = float(H.c[2])
    turns = 0.0; t_end = TWIST_TURNS / TWIST_RATE
    nsteps = int((t_end + 4.0) / S.dt)
    for it in range(nsteps):
        if turns < TWIST_TURNS:
            turns = min(TWIST_TURNS, turns + TWIST_RATE * S.dt)
        H.psi = 2 * np.pi * turns
        T = H.pull()
        H.c = H.c + H.d * np.clip(0.02 * (PULL_N - T), -0.05, 0.05) * S.dt          # hold the pull: give or take along the axis
        H.slide(PULL_N, S.dt)
        Lnow = float(H.c[2])
        tau = 2 * np.pi * turns / max(Lnow, 1e-6)
        phi = LR.packing_under(LR.twist_pressure(max(T, 0.0), tau))
        if it % 20 == 0:
            set_packing(S, s_of, S.n, phi)
        H.place(scale=float(np.sqrt(LR.PHI_LOOSE / phi)))
        S.step(1)
        if it % 250 == 0:
            log('twist t %.2f turns %.2f pull %.2f N len %.1f mm phi %.3f stretch %.4f KE %.1e contacts %d' % (S.t, turns, T, Lnow * 1000, phi, S.stretch(), S.kinetic(), S.stats['contacts']))
    return dict(X=S.X, r=S.r, rod=S.rod, n=S.n, idx=S.idx, s=s, pts=pts, hand=dict(c=H.c, d=H.d, e1=H.e1, e2=H.e2, psi=H.psi, off=H.off, T=H.T, feed=H.feed, Tk=H.Tk), L0=L0, turns=turns, phi=phi, grip=grip)


def measure_twist(St):
    """Against the rope's own centre line (the mean of the wisps at each node index: the rope sags under its weight)."""
    X, rod, idx = St['X'], St['rod'], St['idx']
    K = int(rod.max()) + 1; n = int(idx.max()) + 1
    P = X.reshape(K, n, 3); Rw = St['r'].reshape(K, n)
    cl = P.mean(0); tg = np.gradient(cl, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))]
    L = float(arc[-1]); L0 = St['L0']
    lo, hi = int(n * 0.35), int(n * 0.8)
    rel = P - cl[None]; rel -= (rel * tg[None]).sum(2)[..., None] * tg[None]
    rr = np.linalg.norm(rel, axis=2)
    d = np.gradient(P, axis=1); d /= np.linalg.norm(d, axis=2, keepdims=True)
    ang = np.degrees(np.arccos(np.clip((d * tg[None]).sum(2), -1, 1)))
    ring = np.hypot(St['pts'][:, 0], St['pts'][:, 1])
    tau = 2 * np.pi * St['turns'] / L
    out = {}; alphas = {}
    for name, sel in (('centre', ring < 0.1), ('ring1', (ring > 0.9) & (ring < 1.1)), ('ring2', ring > 1.5)):
        r_ = float(rr[sel, lo:hi].mean())
        alphas[name] = dict(helix_deg=round(float(ang[sel, lo:hi].mean()), 1), radius_mm=round(r_ * 1000, 1), hearle_deg=round(float(np.degrees(np.arctan(tau * r_))), 1))
    out['helix'] = alphas
    out['rope_radius_mm'] = round(float(np.percentile((rr + Rw)[:, lo:hi], 95)) * 1000, 1)
    out['rope_length_mm'] = round(L * 1000, 1)
    out['slid_through_hand_mm_min_max'] = [round(float(St['hand']['feed'].min()) * 1000, 1), round(float(St['hand']['feed'].max()) * 1000, 1)]
    out['pull_share_min_max_N'] = [round(float(St['hand']['Tk'].min()), 3), round(float(St['hand']['Tk'].max()), 3)]
    out['packing_in_wisps'] = round(float(St['phi']), 3); out['pull_N'] = round(float(St['hand']['T']), 2); out['turns'] = St['turns']
    hairs_mid = float(St['n'].reshape(K, n)[:, lo:hi].mean(1).sum())
    out['rope_packing_overall'] = round(hairs_mid * LR.HAIR_AREA / (np.pi * (out['rope_radius_mm'] / 1000) ** 2), 3)
    out['close_packed_radius_mm'] = round(float(np.sqrt(hairs_mid * LR.HAIR_AREA / (np.pi * St['phi'] * 0.80))) * 1000, 1)   # 19 discs in a circle fill 0.80
    return out


# ---------------------------------------------------------------------------------------------- bench: wrap
def run_wrap(St, out, log, turns_max=3.0):
    head_c = np.array([0, 0, -HEAD_R])
    S = LR.Sim(St['X'], St['rod'], St['r'], St['n'], collide=LR.sphere(head_c, HEAD_R), gravity=(0, -LR.G, 0), damp=8.0)
    S.fixed[S.idx < 2] = True
    H = Hand(S, St['grip'], St['hand']['d'])
    H.c = St['hand']['c'].copy(); H.e1 = St['hand']['e1']; H.e2 = St['hand']['e2']; H.psi = St['hand']['psi']; H.off = St['hand']['off']; H.T = St['hand']['T']; H.feed = St['hand']['feed'].copy(); H.Tk = St['hand']['Tk'].copy()
    sc = float(np.sqrt(LR.PHI_LOOSE / St['phi']))
    rope_r = measure_twist(St)['rope_radius_mm'] / 1000.0
    def surf_z(rho):
        return np.sqrt(max(HEAD_R ** 2 - rho ** 2, 0.0)) - HEAD_R
    # phase A: lay the tail down, from held out along the axis to lying toward -y (hanging side), keeping its length
    L = float(np.linalg.norm(H.c))
    th0 = -np.pi / 2
    rcap = 0.8 * HEAD_R
    el_end = float(np.arctan2(surf_z(rcap) + rope_r * 1.05, L))                 # the hand ends beside the head, the tail clear of it
    nA = int(3.0 / S.dt)
    for it in range(nA):
        f = (it + 1) / nA; f = f * f * (3 - 2 * f)
        el = (np.pi / 2) * (1 - f) + el_end * f                                     # elevation off the tie's tangent plane
        rho = L * np.cos(el); z = L * np.sin(el)
        T = H.pull()
        L += np.clip(0.02 * (PULL_N - T), -0.05, 0.05) * S.dt
        H.slide(PULL_N, S.dt)
        H.c = np.array([rho * np.cos(th0), rho * np.sin(th0), z])
        back = S.X[(S.idx == S.idx.max() - 8)].mean(0)
        H.aim(H.c - back)
        H.place(scale=sc); S.step(1)
        if it % 500 == 0:
            log('lay t %.2f pull %.2f L %.1f stretch %.4f KE %.1e' % (S.t, T, L * 1000, S.stretch(), S.kinetic()))
    # phase B: circle the tie, keeping the pull by giving radius; the hand stays on the head
    rho = float(np.hypot(H.c[0], H.c[1])); th = th0; wound = 0.0; zh = float(H.c[2])
    pressed = np.zeros(len(S.X), bool); S.damp = 3.0
    it = 0
    rho_stop = 1.3 * rope_r
    while wound < turns_max and rho > rho_stop and it < int(60 / S.dt):
        T = H.pull()
        rho += np.clip(0.03 * (PULL_N - T), -0.03, 0.03) * S.dt
        H.slide(PULL_N, S.dt)
        dth = 2 * np.pi * WRAP_RATE * S.dt
        th += dth; wound += dth / (2 * np.pi)
        # the second hand: what has been wound is pressed onto the head a third of a turn behind the winding hand, and
        # stays pressed (a stylist winds with one hand and holds the forming bun flat with the other)
        if it % 10 == 0:
            ri = np.hypot(S.X[:, 0], S.X[:, 1]); lag = np.mod(th - np.arctan2(S.X[:, 1], S.X[:, 0]), 2 * np.pi)
            press = (lag > PRESS_LAG) & (lag < PRESS_LAG + 2.0) & ~S.fixed & (S.idx < S.idx.max() - 4) & (ri < 0.8 * rho)
            S.fixed[press] = True; pressed |= press
        zl = surf_z(min(rho, rcap)) + rope_r * 1.05
        zh += np.clip(zl - zh, -0.05 * S.dt, 0.05 * S.dt)
        H.c = np.array([rho * np.cos(th), rho * np.sin(th), zh])
        back = S.X[(S.idx == S.idx.max() - 6)].mean(0)
        H.aim(H.c - back)
        H.place(scale=sc); S.step(1)
        if it % 500 == 0:
            log('wrap t %.2f wound %.2f rho %.1f mm pull %.2f stretch %.4f KE %.1e contacts %d pen %.1f mm' % (S.t, wound, rho * 1000, T, S.stretch(), S.kinetic(), S.stats['contacts'], S.stats['pen_max'] * 1000))
        it += 1
    wound_end = wound
    # tuck and pin: the end goes down onto the head beside the bun and is pinned; pins round the outer lap every inch
    S.step(int(0.5 / S.dt))
    rr = np.hypot(S.X[:, 0], S.X[:, 1])
    free_ = S.idx >= 2
    outer = rr > np.percentile(rr[free_], 80)
    ang = np.arctan2(S.X[:, 1], S.X[:, 0])
    pins = []
    rim = float(np.percentile(rr[free_], 95))
    npin = max(4, int(round(2 * np.pi * rim / PIN_EVERY_M)))
    for q in range(npin):
        a0 = -np.pi + (q + 0.5) * 2 * np.pi / npin
        m = np.where(outer & (np.abs(np.angle(np.exp(1j * (ang - a0)))) < np.pi / npin) & free_)[0]
        if len(m):
            pins.append(int(m[np.argmin(S.X[m, 2])]))                               # the lowest outer node there: pinned to the base
    pins = np.array(sorted(set(pins)), int)
    S.fixed[pressed] = False                                                       # the second hand lets go; the pins hold
    S.fixed[pins] = True                                                           # (the grip stays fixed: the tucked, pinned end)
    X_held = S.X.copy()
    S.damp = 4.0
    for it in range(int(4.0 / S.dt)):
        S.step(1)
        if it % 1000 == 0:
            log('settle t %.2f KE %.1e moved %.2f mm' % (S.t, S.kinetic(), float(np.linalg.norm(S.X - X_held, axis=1).max()) * 1000))
    moved = np.linalg.norm(S.X - X_held, axis=1)
    return dict(X=S.X, X_held=X_held, pressed=pressed, r=S.r, rod=S.rod, n=S.n, idx=S.idx, pins=pins, grip=St['grip'], wound=wound_end, rope_r=rope_r,
                settle_moved_mm=[float(np.percentile(moved, 50)) * 1000, float(moved.max()) * 1000], S_stats=dict(stretch=S.stretch(), ke=S.kinetic(), bend=S.bend_radius_min(), overlap=S.overlap()))


def measure_wrap(W):
    X, r = W['X'], W['r']
    free = W['idx'] >= 2
    head_c = np.array([0, 0, -HEAD_R])
    h = np.linalg.norm(X - head_c, axis=1) - HEAD_R                                 # height over the head
    rr = np.hypot(X[:, 0], X[:, 1])
    rep = dict(turns_wound=round(W['wound'], 2), rope_radius_mm=round(W['rope_r'] * 1000, 1),
               bun_width_mm=round(float(np.ptp(X[free, 0]) + 2 * r.mean()) * 1000, 1), bun_height_mm=round(float(np.ptp(X[free, 1]) + 2 * r.mean()) * 1000, 1),
               bun_depth_mm=round(float((h + r)[free].max()) * 1000, 1),
               stretch_worst=round(W['S_stats']['stretch'], 4), bend_radius_min_mm=round(W['S_stats']['bend'][0] * 1000, 1),
               wisp_radius_there_mm=round(float(W['S_stats']['bend'][1]) * 1000, 1),
               overlap_worst_share=round(W['S_stats']['overlap'][0], 3), into_head_mm=round(W['S_stats']['overlap'][1] * 1000, 2),
               pins=int(len(W['pins'])), settle_moved_mm_p50_max=[round(v, 2) for v in W['settle_moved_mm']])
    # laps stacked: the height over the head by distance from the axis
    rep['height_over_head_mm_by_radius'] = {('%d-%d' % (a, b)): round(float(np.percentile((h + r)[(rr * 1000 >= a) & (rr * 1000 < b)], 95)) * 1000, 1)
                                            for a, b in ((0, 15), (15, 30), (30, 45), (45, 60), (60, 80)) if ((rr * 1000 >= a) & (rr * 1000 < b)).any()}
    return rep


def main():
    a = sys.argv[1:]
    gather, out = a[0], a[1]
    os.makedirs(out, exist_ok=True)
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    os.makedirs(cache, exist_ok=True)
    which = [w for w in ('elastica', 'ponytail', 'twist', 'wrap') if w in a] or ['elastica', 'ponytail', 'twist', 'wrap']
    n_alive, N, hair_mm = tail_from_gather(gather)
    rep_path = os.path.join(out, 'lock-bench.json')
    rep = json.load(open(rep_path)) if os.path.exists(rep_path) else {}
    rep['tail'] = dict(hairs=round(N), hair_mm=hair_mm, alive_share_at_cm={int(c): round(n_alive(c / 100) / N, 2) for c in (10, 20, 30, 40)},
                       weight_N=round(float(sum(n_alive(v) for v in np.arange(0, 0.5, 0.001)) * 0.001 * LR.HAIR_LAMBDA * LR.G), 2))
    log = lambda m: print(m, file=sys.stderr, flush=True)
    code = SC.file_key(LR.__file__)
    consts = repr(sorted((k, repr(v)) for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, tuple))))
    tm = {}
    if 'elastica' in which:
        t = time.time(); rep['elastica'] = bench_elastica(out); tm['elastica_s'] = round(time.time() - t, 1)
    if 'ponytail' in which:
        t = time.time(); rep['ponytail'] = bench_ponytail(n_alive, N, out); tm['ponytail_s'] = round(time.time() - t, 1)
    if 'twist' in which or 'wrap' in which:
        t = time.time()
        tkey = (code, consts, round(N), hair_mm, SC.src_key(__import__('inspect').getsource(run_twist)), SC.src_key(__import__('inspect').getsource(Hand)), SC.src_key(__import__('inspect').getsource(build_tail)))
        St = SC.cached(cache, 'lb-twist', tkey, lambda: run_twist(n_alive, N, out, log), keep=4)
        tm['twist_s'] = round(time.time() - t, 1)
        rep['twist'] = measure_twist(St)
        log('twist %s' % rep['twist'])
        views = (('from the side', EZ, EX, -EY), ('from above', EZ, -EY, -EX), ('down the axis', EX, EY, EZ))
        draw(St['X'], St['r'], St['rod'], views, os.path.join(out, 'bench-twist-coded.png'), 'twist: %.1f turn under %.1f N, wisps colour-coded' % (St['turns'], PULL_N))
        draw(St['X'], St['r'], St['rod'], views, os.path.join(out, 'bench-twist-clay.png'), 'twist, clay', coded=False)
    if 'wrap' in which:
        t = time.time()
        W = SC.cached(cache, 'lb-wrap', (tkey, SC.src_key(__import__('inspect').getsource(run_wrap))), lambda: run_wrap(St, out, log), keep=4)
        tm['wrap_s'] = round(time.time() - t, 1)
        rep['wrap'] = measure_wrap(W)
        log('wrap %s' % rep['wrap'])
        head = (np.array([0, 0, -HEAD_R]), HEAD_R)
        ex = [(W['X'][p], (255, 255, 255)) for p in W['pins']]
        draw(W['X'], W['r'], W['rod'], VIEWS3, os.path.join(out, 'bench-wrap-coded.png'), 'wrap: wound %.2f turns, pinned (white dots), let go; wisps colour-coded' % W['wound'], extra=ex, head=head)
        draw(W['X'], W['r'], W['rod'], VIEWS3, os.path.join(out, 'bench-wrap-clay.png'), 'wrap, clay', coded=False, head=head)
        sections(W['X'], W['r'], W['rod'], os.path.join(out, 'bench-wrap-sections.png'), head, 'wrap: section cuts (each disc is one wisp cut by the plane)')
        np.savez_compressed(os.path.join(out, 'bench-wrap-state.npz'), X=W['X'], r=W['r'], rod=W['rod'], n=W['n'], idx=W['idx'], pins=W['pins'])
    tm['stages'] = SC.report()
    rep['timing'] = tm
    json.dump(rep, open(rep_path, 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))


if __name__ == '__main__':
    main()
