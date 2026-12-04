"""The low chignon TIED, not drawn: the one-tie gather's tail split into sections, each twisted into a rope and wound round
the tie by the lock mechanics (tools/solvers/hair/lock_rods.py, hand moves from lock_bench.py), on the head's own hair
as the surface; pinned, let go and settled. Every hair then rides its wisp from the tie to its own end (John,
2026-12-04: "Build it", then "Go"; research.md 7.23).

Why sections: her whole tail as one rope is 52 mm thick and makes one turn (lock_bench wrap). The chignon photo shows
laps 14 to 22 mm wide; the sources divide the tail (Oprah, "The Undone Chignon": "Divide the tail into four sections ...
twist and wind hair up near the base"; Aveda: "Twist up 2 inch sections"). SECTIONS = 3 gives ropes about 23 mm thick.

Order of work (a stylist's): clip the other sections away; twist one (hand at GRIP_M, the ends past the hand left free);
lay it down toward its own side; wind it round the tie, the second hand pressing what is wound; pin its end; next
section, wound round what is already there. Then pins every inch along each rope (herhairdo: 20 to 25 pins), the hands
let go, and it settles under gravity.

    python3 tools/hair/bun_tie.py HEAD GATHER.npz OUT --field-cache DIR --cache DIR [--quick] [--no-render]
      OUT/tie-wisps-coded.png, tie-wisps-clay.png, tie-wisps-sections.png   the wisps (cheap views, section cuts)
      OUT/tie-clay.png        every hair, clay (photo angle, back, side)
      OUT/tie-section.png     bun_wind's section cuts of the hair
      OUT/tie.json, tie-paths.npz, tie-smooth.png
Stages cached (stage_cache): field, body distance field, coil frame, head hair height ('undergrid'), the wisps' start
('tie-wisps'), each section's wind ('tie-sec', keyed on the sections before it), the settle ('tie-settle'), the hairs
('tie-hairs').
"""
import gzip
import inspect
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'solvers', 'hair')); sys.path.insert(0, os.path.join(HERE, '..', 'gauges', 'hair'))
import scalp_field as SF  # noqa: E402
import ponytail_flow as PF  # noqa: E402
import part_lift as PL  # noqa: E402
import bun_gather as BG  # noqa: E402
import bun_wind as BW  # noqa: E402
import lock_rods as LR  # noqa: E402
import lock_bench as LB  # noqa: E402

MM = SF.MM
SECTIONS = 3                    # see the docstring
WISPS = 7                       # a section as a centre wisp and six round it
SEG = 0.005
CLOSE_M = 0.08                  # the pressing hand closes on the winding hand over the last 8 cm of free length (DRAFT)
SWEEP_S = 2.5; SWEEP_G = 40.0   # the ends are smoothed round for 2.5 s with forty times their weight (six left them standing out: t2) (DRAFT: a hand's stroke, not measured)
GRIP_M = 0.28                   # the hand's hold: three quarters of the hair is still in the tail there
PULL_N = 1.0                    # per section: lock_bench.PULL_N (3 N, DRAFT) shared over three
TWIST_TURNS = 2.0               # lock_bench.TWIST_TURNS (DRAFT)
TWIST_RATE = 0.25
WRAP_RATE = 0.08
PRESS_LAG = 2.1                 # lock_bench.PRESS_LAG
SPIN = 1.0                      # counter-clockwise seen from behind (bun_wind.SPIN; the photo does not show the hand)
PIN_EVERY_M = 0.025             # herhairdo: pins "every inch"
TIE_PACKING = LB.TIE_PACKING
OPEN_M = LB.OPEN_M
HAND_CLAMP_M = 0.075            # the winding hand does not drop below the head hair's height this far from the tie
SETTLE_S = 4.0


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def heightfield(g1_mm, H_mm):
    """collide(P, r) over the head hair's surface z = H(x, y) in the coil frame (metres)."""
    g0 = g1_mm[0] / 1000.0; st = (g1_mm[1] - g1_mm[0]) / 1000.0; n = len(g1_mm)
    H = H_mm / 1000.0
    gx, gy = np.gradient(H, st)
    def sample(x, y):
        u = np.clip((x - g0) / st, 0, n - 1.001); v = np.clip((y - g0) / st, 0, n - 1.001)
        i = u.astype(int); j = v.astype(int); fu = u - i; fv = v - j
        def bl(A):
            return A[i, j] * (1 - fu) * (1 - fv) + A[i + 1, j] * fu * (1 - fv) + A[i, j + 1] * (1 - fu) * fv + A[i + 1, j + 1] * fu * fv
        return bl(H), bl(gx), bl(gy)
    def f(P, r):
        h, dx, dy = sample(P[:, 0], P[:, 1])
        nrm = np.stack([-dx, -dy, np.ones_like(dx)], -1); nl = np.linalg.norm(nrm, axis=1)
        return (P[:, 2] - h) / nl - r, nrm / nl[:, None]
    f.height = lambda x, y: float(sample(np.atleast_1d(float(x)), np.atleast_1d(float(y)))[0][0])
    return f


def assign(rc, wh, rem):
    """Each tied hair's section (a wedge of equal hair round the tie) and wisp (k-means of its place in the tie)."""
    a0, b0 = BW.even_section(rc[:, 0], rc[:, 1], wh)                              # the tie's section, evened, in a unit disc
    ang = np.arctan2(b0, a0)
    o = np.argsort(ang, kind='stable'); ca = (np.cumsum(wh[o]) - 0.5 * wh[o]) / wh.sum()
    sec = np.empty(len(wh), int); sec[o] = np.minimum((ca * SECTIONS).astype(int), SECTIONS - 1)
    wisp = np.zeros(len(wh), int)
    P = np.c_[a0, b0]
    for q in range(SECTIONS):
        m = np.where(sec == q)[0]
        c = P[m].mean(0)
        th = np.arange(WISPS - 1) * 2 * np.pi / (WISPS - 1)
        cen = np.vstack([c, c + 0.25 * np.c_[np.cos(th), np.sin(th)]])
        for _ in range(25):
            lab = np.argmin(((P[m][:, None] - cen[None]) ** 2).sum(2), axis=1)
            for k in range(WISPS):
                if (lab == k).any():
                    cen[k] = np.average(P[m][lab == k], axis=0, weights=wh[m][lab == k])
        wisp[m] = q * WISPS + lab
    return sec, wisp, P


def start_wisps(P, wisp, wh, rem, tie_r):
    """The wisps standing straight out of the tie: X, rod, radius, n_hairs, and each wisp's base place (m)."""
    nw = SECTIONS * WISPS
    s = np.arange(0, float(rem.max()) + SEG, SEG)
    X = []; rod = []; rad = []; nh = []; base = np.zeros((nw, 2)); keep_len = []
    for k in range(nw):
        m = wisp == k
        b = np.average(P[m], axis=0, weights=wh[m]) * tie_r
        base[k] = b
        o = np.argsort(rem[m]); srt = rem[m][o]; cw = np.cumsum(wh[m][o][::-1])[::-1]
        n_al = np.interp(s, srt, cw, left=cw[0], right=0.0)
        last = int(np.argmax(n_al < 0.04 * n_al[0])) if (n_al < 0.04 * n_al[0]).any() else len(s)
        last = max(last, int(GRIP_M / SEG) + 4)
        n_al = np.maximum(n_al[:last], 0.04 * n_al[0]); ss = s[:last]
        phi = TIE_PACKING + (LR.PHI_LOOSE - TIE_PACKING) * sm(0, OPEN_M, ss)
        r = LR.wisp_radius(n_al, phi)
        spread = np.sqrt(TIE_PACKING / phi)                                         # the bundle opens as it leaves the tie
        X.append(np.c_[b[0] * spread, b[1] * spread, ss]); rod.append(np.full(last, k)); rad.append(r); nh.append(n_al)
    return np.concatenate(X), np.concatenate(rod), np.concatenate(rad), np.concatenate(nh), base


def grip_index(rod):
    """Where the hand holds a section: just short of its shortest wisp's end, so the whole twist is wound and only the
    last wisps' ends pass the hand (t1 held at 280 mm and left 100 to 180 mm of every section hanging: rejected by self)."""
    return int(np.bincount(rod).min()) - 4


def wind_section(q, W0, frozen, coll, grav, log):
    """Twist, lay and wind section q with the sections before it (frozen: X, r) in place. Returns its nodes and marks."""
    own = (W0['rod'] // WISPS) == q
    X = W0['X'][own].copy(); rod_l = W0['rod'][own] - q * WISPS; rad = W0['r'][own].copy(); nh = W0['n'][own]
    nF = len(frozen['X'])
    Xa = np.vstack([X, frozen['X']]) if nF else X
    ra = np.r_[rad, frozen['r']] if nF else rad
    # frozen nodes ride as one-node rods (no stretch or bend pairs), fixed
    roda = np.r_[rod_l, WISPS + np.arange(nF)]
    na = np.r_[nh, np.full(nF, 1000.0)]
    S = LR.Sim(Xa, roda, ra, na, collide=coll, gravity=grav, damp=8.0)
    n_own = len(X); ownm = np.arange(len(Xa)) < n_own
    S.fixed[~ownm] = True
    S.fixed[ownm & (S.idx < 2)] = True
    gi = grip_index(rod_l)
    grip = np.where(ownm & ((S.idx == gi) | (S.idx == gi + 1)))[0]
    c0 = X[(S.idx[:n_own] < 2)].mean(0)
    H = LB.Hand(S, grip, (0, 0, 1.0))
    s_of = S.idx[:n_own] * SEG
    def set_phi(phi_len):
        phi = TIE_PACKING + (phi_len - TIE_PACKING) * sm(0, OPEN_M, s_of)
        S.r[:n_own] = LR.wisp_radius(nh, phi)
    # ---- twist
    turns = 0.0; phi = LR.PHI_LOOSE
    for it in range(int((TWIST_TURNS / TWIST_RATE + 3.0) / S.dt)):
        turns = min(TWIST_TURNS, turns + TWIST_RATE * S.dt)
        H.psi = 2 * np.pi * turns * SPIN
        T = H.pull()
        H.c = H.c + H.d * np.clip(0.02 * (PULL_N - T), -0.05, 0.05) * S.dt
        H.slide(PULL_N, S.dt)
        tau = 2 * np.pi * turns / max(float(np.linalg.norm(H.c - c0)), 1e-6)
        phi = LR.packing_under(LR.twist_pressure(max(T, 0.0), tau))
        if it % 20 == 0:
            set_phi(phi)
        H.place(scale=float(np.sqrt(LR.PHI_LOOSE / phi))); S.step(1)
        if it % 2000 == 0:
            log('sec %d twist t %.1f turns %.2f pull %.2f phi %.3f stretch %.4f KE %.1e' % (q, S.t, turns, T, phi, S.stretch(), S.kinetic()))
    sc = float(np.sqrt(LR.PHI_LOOSE / phi))
    core = ownm & (S.idx > 8) & (S.idx < gi - 4)
    cl = np.array([S.X[ownm & (S.idx == i)].mean(0) for i in range(9, gi - 4)])
    rope_r = float(np.percentile(np.linalg.norm(S.X[core].reshape(WISPS, -1, 3) - cl[None], axis=2) + S.r[core].reshape(WISPS, -1), 90))
    # ---- lay it down toward its own side
    th0 = float(np.arctan2(c0[1], c0[0])) if np.hypot(c0[0], c0[1]) > 1e-4 else -np.pi / 2
    def top_under(x, y):
        """What the hand rides on at (x, y): the head hair, or what is already wound there."""
        rr = np.hypot(x, y); k = min(1.0, HAND_CLAMP_M / max(rr, 1e-9))
        h = coll.height(x * k, y * k)
        fx = S.fixed & ~np.isin(np.arange(len(S.X)), grip) & ((~ownm) | (S.idx >= 2))
        if fx.any():
            d = np.hypot(S.X[fx, 0] - x, S.X[fx, 1] - y) < rope_r
            if d.any():
                h = max(h, float((S.X[fx, 2] + S.r[fx])[d].max()))
        return h
    L = float(np.linalg.norm(H.c - c0))
    nA = int(3.0 / S.dt)
    for it in range(nA):
        f = (it + 1) / nA; f = f * f * (3 - 2 * f)
        zt = top_under(c0[0] + L * np.cos(th0), c0[1] + L * np.sin(th0)) + rope_r * 1.05 - c0[2]
        el = (np.pi / 2) * (1 - f) + float(np.arctan2(zt, L)) * f
        T = H.pull()
        L += np.clip(0.02 * (PULL_N - T), -0.05, 0.05) * S.dt
        H.slide(PULL_N, S.dt)
        H.c = c0 + np.array([L * np.cos(el) * np.cos(th0), L * np.cos(el) * np.sin(th0), L * np.sin(el)])
        H.aim(H.c - S.X[ownm & (S.idx == gi - 8)].mean(0))
        H.place(scale=sc); S.step(1)
    # ---- wind it round the tie
    rho = float(np.hypot(H.c[0], H.c[1])); th = float(np.arctan2(H.c[1], H.c[0])); wound = 0.0; zh = float(H.c[2])
    pressed = np.zeros(len(S.X), bool); S.damp = 3.0
    it = 0; why = 'time'
    while it < int(80 / S.dt):
        T = H.pull()
        rho += np.clip(0.10 * (PULL_N - T), -0.10, 0.03) * S.dt                    # the hand gives way as fast as the second lap takes hair
        H.slide(PULL_N, S.dt)                                                       # (31 cm a turn at 50 mm radius: 25 mm/s at this rate)
        dth = SPIN * 2 * np.pi * WRAP_RATE * S.dt
        th += dth; wound += abs(dth) / (2 * np.pi)
        if it % 10 == 0:
            ri = np.hypot(S.X[:, 0], S.X[:, 1]); lag = np.mod(SPIN * (th - np.arctan2(S.X[:, 1], S.X[:, 0])), 2 * np.pi)
            # the hand has reached the bun: what is laid at its own angle is a rope's width away
            laid = S.fixed & ~np.isin(np.arange(len(S.X)), grip) & ((~ownm) | (S.idx >= 2))
            near = laid & (np.abs(np.angle(np.exp(1j * (np.arctan2(S.X[:, 1], S.X[:, 0]) - th)))) < 0.4)
            r_laid = float((ri[near] + S.r[near]).max()) if near.any() else 0.0
            r_stop = max(r_laid + 1.0 * rope_r, 1.3 * rope_r)
            # the pressing hand closes up on the winding hand as the free length runs out, so the last of the twist is laid
            lagf = float(np.clip((rho - r_stop) / CLOSE_M, 0.12, 1.0))
            press = (lag > PRESS_LAG * lagf) & (lag < PRESS_LAG + 2.0) & ~S.fixed & ownm & (S.idx < gi - 5) & (ri < (0.8 + 0.18 * (1 - lagf)) * rho)
            S.fixed[press] = True; pressed |= press
            # nothing left to wind: the pressing hand is at the winding hand (pressed to within 3 cm of the grip, or the pull has
            # risen past what the free length can give). t2 pressed up to the grip and the rigid hand tore the last segment.
            if (pressed[:n_own] & (S.idx[:n_own] >= gi - 7)).any() or T > 6.0 * PULL_N:
                why = 'wound to its end'; break
            if rho < r_stop:
                why = 'reached the bun'; break
            if wound > 4.0:
                why = 'four turns'; break
        zl = top_under(rho * np.cos(th), rho * np.sin(th)) + rope_r * 1.05
        zh += np.clip(zl - zh, -0.05 * S.dt, 0.05 * S.dt)
        H.c = np.array([rho * np.cos(th), rho * np.sin(th), zh])
        H.aim(H.c - S.X[ownm & (S.idx == gi - 6)].mean(0))
        H.place(scale=sc); S.step(1)
        if it % 2000 == 0:
            log('sec %d wind t %.1f wound %.2f rho %.0f mm pull %.2f stretch %.4f KE %.1e pen %.1f mm' % (q, S.t, wound, rho * 1000, T, S.stretch(), S.kinetic(), S.stats['pen_max'] * 1000))
        it += 1
    # ---- the end: the hand lowers it onto the bun and it is pinned there; the free ends past the hand come to rest
    for it in range(int(1.5 / S.dt)):                                             # (the pull is kept while it lowers: lowered blind, the taut
        T = H.pull()                                                               # end stretched 53%: rejected by self)
        rho += np.clip(0.03 * (PULL_N - T), -0.03, 0.03) * S.dt
        H.slide(PULL_N, S.dt)
        zl = top_under(rho * np.cos(th), rho * np.sin(th)) + rope_r * 0.6
        zh += np.clip(zl - zh, -0.03 * S.dt, 0.03 * S.dt)
        H.c = np.array([rho * np.cos(th), rho * np.sin(th), zh])
        H.place(scale=sc); S.step(1)
    # ---- the ends past the hand are smoothed round the bun in the winding direction and down onto it, then pinned
    ends = np.where(ownm & (S.idx > gi + 1))[0]
    S.fixed[ownm & (S.idx >= 2) & (S.idx < gi)] = True
    if len(ends):
        for it in range(int(SWEEP_S / S.dt)):
            p = S.X[ends]; rr = np.maximum(np.hypot(p[:, 0], p[:, 1]), 1e-6)
            tang = SPIN * np.c_[-p[:, 1] / rr, p[:, 0] / rr, np.zeros(len(p))]
            inw = -np.c_[p[:, 0] / rr, p[:, 1] / rr, np.zeros(len(p))]
            S.ext[:] = 0.0
            S.ext[ends] = SWEEP_G * LR.G * S.m[ends, None] * (tang + 0.5 * inw + np.array([0, 0, -0.6]))
            S.step(1)
        S.ext[:] = 0.0
    log('sec %d done: wound %.2f turns (%s), rope radius %.1f mm, packing %.3f, stretch %.4f' % (q, wound, why, rope_r * 1000, phi, S.stretch()))
    return dict(X=S.X[:n_own].copy(), r=S.r[:n_own].copy(), pressed=pressed[:n_own], grip=grip, wound=wound, why=why, rope_r=rope_r, phi=phi,
                feed=H.feed.copy(), stretch=S.stretch(), gi=gi)


def wisp_sections(X, r, col_id, coll, path, title):
    """Contour sheet of the wound wisps: three cuts, each wisp the plane crosses drawn as its disc in its section's colour,
    the head hair's surface as a line, 20 mm bar. Coil frame: x across, y up the head, z out of the head."""
    from PIL import Image, ImageDraw
    size = 460; span = 0.24; sc = size / span; tiles = []
    cuts = (('midline cut (x = 0): up the head to the right, out of the head up', 0, 0.0, 1), ('level cut through the tie (y = 0): across', 1, 0.0, 0),
            ('level cut 30 mm below the tie', 1, -0.03, 0), ('level cut 30 mm above the tie', 1, 0.03, 0))
    for label, ax, at, a1 in cuts:
        im = Image.new('RGB', (size, size // 2 + 30), (245, 245, 247)); d = ImageDraw.Draw(im)
        def px(u, v):
            return size / 2 + u * sc, 18 + size // 2 * 0.8 - v * sc
        us = np.linspace(-span / 2, span / 2, 121)
        hs = [coll.height(at, u) if ax == 0 else coll.height(u, at) for u in us]
        d.line([px(u, h) for u, h in zip(us, hs)], fill=(120, 110, 100), width=2)
        off = np.abs(X[:, ax] - at)
        for q in np.where(off < r)[0]:
            rr = np.sqrt(r[q] ** 2 - off[q] ** 2) * sc; x, y = px(X[q, a1], X[q, 2])
            col = LB.PAL[int(col_id[q]) % len(LB.PAL)]
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=col, outline=tuple(int(v * 0.6) for v in col))
        d.line([10, size // 2 + 20, 10 + 0.02 * sc, size // 2 + 20], fill=(0, 0, 0), width=2); d.text((14 + 0.02 * sc, size // 2 + 14), '20 mm', fill=(0, 0, 0))
        d.text((6, 3), label, fill=(0, 0, 0)); tiles.append(im)
    sheet = Image.new('RGB', (size * 2, (size // 2 + 30) * 2 + 16), 'white')
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % 2) * size, 16 + (k // 2) * (size // 2 + 30)))
    ImageDraw.Draw(sheet).text((6, 2), title, fill=(0, 0, 0)); sheet.save(path)


def settle_all(W0, secs, coll, grav, log):
    X = np.vstack([s['X'] for s in secs]); r = np.concatenate([s['r'] for s in secs])
    S = LR.Sim(X, W0['rod'], r, W0['n'], collide=coll, gravity=grav, damp=4.0)
    # rest lengths are the wisps' own (a slid grip shifted nodes; lengths between nodes are as simulated)
    S.fixed[S.idx < 2] = True
    gis = np.array([s['gi'] for s in secs])[S.rod // WISPS]
    S.fixed[(S.idx == gis) | (S.idx == gis + 1)] = True                           # each rope's end pinned where the hand left it
    cnt = np.bincount(S.rod)
    S.fixed[S.idx == cnt[S.rod] - 1] = True                                       # and each wisp's tip tucked
    pins = []
    step = int(round(PIN_EVERY_M / SEG))
    for q in range(SECTIONS):                                                      # along each rope, every inch: its lowest wisp is pinned to the base
        for i in range(step, secs[q]['gi'] - 2, step):
            m = np.where((S.rod // WISPS == q) & (S.idx == i))[0]
            pins.append(int(m[np.argmin(S.X[m, 2])]))
    pins = np.array(pins); S.fixed[pins] = True
    X0 = S.X.copy()
    for it in range(int(SETTLE_S / S.dt)):
        S.step(1)
        if it % 1000 == 0:
            log('settle t %.1f KE %.1e moved %.1f mm' % (S.t, S.kinetic(), float(np.linalg.norm(S.X - X0, axis=1).max()) * 1000))
    mv = np.linalg.norm(S.X - X0, axis=1)
    return dict(X=S.X, r=S.r, pins=pins, moved_mm=[float(np.percentile(mv, 50)) * 1000, float(np.percentile(mv, 95)) * 1000, float(mv.max()) * 1000],
                stretch=S.stretch(), ke=S.kinetic(), bend=S.bend_radius_min(), overlap=S.overlap())


def hairs_on_wisps(Xw, rw, rod, idx, wisp, P, base, tie_r, rem, ring_c, c0_coil):
    """Every tied hair past its tie in the coil frame (m): its wisp's centre line plus its own place in the wisp's section,
    carried along by parallel transport and scaled with the wisp's radius, to its own length. NaN past its end."""
    n = len(wisp); K = int(np.ceil(rem.max() / SEG)) + 2
    out = np.full((n, K, 3), np.nan)
    for k in np.unique(wisp):
        c = Xw[rod == k]; r = rw[rod == k]
        t = np.gradient(c, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
        e1 = np.zeros_like(c); e1[0] = np.array([1.0, 0, 0]) - t[0] * t[0, 0]; e1[0] /= np.linalg.norm(e1[0])
        for i in range(1, len(c)):                                                 # parallel transport
            v = e1[i - 1] - t[i] * (e1[i - 1] @ t[i]); e1[i] = v / np.linalg.norm(v)
        e2 = np.cross(t, e1)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        m = np.where(wisp == k)[0]
        off = (P[m] * tie_r - base[k])                                             # place in the wisp at the tie (m)
        off = off / max(float(np.percentile(np.linalg.norm(off, axis=1), 95)), 1e-9)   # in wisp radii
        off = off / np.maximum(np.linalg.norm(off, axis=1, keepdims=True), 1.0)    # inside the wisp's disc
        for q, h in enumerate(m):
            s = np.arange(0, min(rem[h], arc[-1]) + 1e-9, SEG)
            if rem[h] < arc[-1] and (len(s) == 0 or s[-1] < rem[h] - 1e-6):
                s = np.r_[s, rem[h]]
            cc = np.stack([np.interp(s, arc, c[:, j]) for j in range(3)], -1)
            a1 = np.stack([np.interp(s, arc, e1[:, j]) for j in range(3)], -1); a2 = np.stack([np.interp(s, arc, e2[:, j]) for j in range(3)], -1)
            rr = np.interp(s, arc, r) * 0.9
            p = cc + (off[q, 0] * a1 + off[q, 1] * a2) * rr[:, None]
            # the first 15 mm blends from the hair's own place in the tie
            p0 = np.array([ring_c[h, 0], ring_c[h, 1], ring_c[h, 2]])
            w = sm(0.0, 0.015, s)[:, None]
            p = p * w + (p0[None] + (cc - cc[0]) ) * (1 - w)
            out[h, :len(s)] = p
    return out


def main():
    a = sys.argv[1:]
    head, gather, out = a[0], a[1], a[2]
    os.makedirs(out, exist_ok=True)
    PF.HEAD = head
    PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'field')
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import front_locks as FL
    import loose_hang as LH
    import root_solve as RS
    import stage_cache as SC
    FL.install(); PL.install(); PL.TIE_Z = BG.BUN_Z; PL.sections = BG.temple_sections
    tm = {}; t0 = time.time()
    B = PF.build(head)
    HR = RS.HR
    body = json.load(gzip.open(head))['bodies']['mannequin']
    sdf = LH.body_sdf(B['surf'], body, cache, SC.arr_key(B['surf'].u, B['surf'].r))
    G = np.load(gather, allow_pickle=True)
    C, nrm = G['base'].astype(float), G['normal'].astype(float)
    T = C - nrm * BG.BASE_OFF_MM * MM
    ex = np.array([1.0, 0, 0]); up = PF.unit(np.array([0, 0, 1.0]) - nrm[2] * nrm)
    M = SC.cached(cache, 'coilframe', (SC.arr_key(T, nrm), BW.GRID_MM, BW.GRID_HALF_MM, SC.fn_key(BW.coil_map)),
                  lambda: BW.coil_map(T, ex, up, nrm, sdf, HR), keep=2)
    hp = G['head_paths'].astype(float); tied = G['tied']
    wh = G['hairs'][tied].astype(float)
    way = np.linalg.norm(np.diff(hp, axis=1), axis=2).sum(1) / MM
    hair_mm = float(round(BW.BUN_HAIR_CM3 * 1000 / (wh.sum() * BW.HAIR_AREA_MM2) + (way * wh).sum() / wh.sum()))
    rem = np.maximum(hair_mm - way, 5.0) / 1000.0
    ring = hp[:, -1]

    def under_grid():                                                             # bun_chignon's: the head hair's height under the bun
        arc = np.c_[np.zeros(len(hp)), np.cumsum(np.linalg.norm(np.diff(hp, axis=1), axis=2), axis=1)] / MM
        keep = ~(arc[:, -1:] - arc < 15.0)
        cc = BW.to_coil(M, hp[keep])
        Hm = M['zskin'].copy()
        ok = (np.abs(cc[:, 0]) < BW.GRID_HALF_MM) & (np.abs(cc[:, 1]) < BW.GRID_HALF_MM) & (cc[:, 2] < 40) & (cc[:, 2] > -100)
        i = np.round((cc[ok, 0] - M['g1'][0]) / BW.GRID_MM).astype(int); j = np.round((cc[ok, 1] - M['g1'][0]) / BW.GRID_MM).astype(int)
        np.maximum.at(Hm, (i, j), cc[ok, 2])
        from scipy.ndimage import maximum_filter, gaussian_filter
        return gaussian_filter(maximum_filter(Hm, size=5), 1.5)
    Hm = SC.cached(cache, 'undergrid', (SC.arr_key(hp), SC.arr_key(M['zskin']), SC.src_key(inspect.getsource(under_grid))), under_grid, keep=2)
    from scipy.ndimage import gaussian_filter
    Hs = gaussian_filter(Hm, 6.0)
    coll = heightfield(M['g1'], Hs)
    grav = LR.G * np.array([0.0, -up[2], -nrm[2]])                                # world down (0, 0, -1) in the coil frame
    tm['field_s'] = round(time.time() - t0, 1)
    log = lambda m: print(m, file=sys.stderr, flush=True)
    c0 = BW.to_coil(M, C[None])[0] / 1000.0                                       # the tie's centre, coil frame, m
    rc = (BW.to_coil(M, ring) - BW.to_coil(M, C[None])[0])
    tie_r = float(np.sqrt(wh.sum() * LR.HAIR_AREA / (np.pi * TIE_PACKING)))
    consts = repr(sorted((k, repr(v)) for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, tuple))))
    code = (SC.file_key(LR.__file__), SC.src_key(inspect.getsource(LB.Hand)), consts)

    def wisps0():
        sec, wisp, P = assign(rc, wh, rem)
        X, rod, r, n, base = start_wisps(P, wisp, wh, rem, tie_r)
        X = X + c0[None]
        return dict(X=X, rod=rod, r=r, n=n, base=base, sec=sec, wisp=wisp, P=P)
    t1 = time.time()
    W0 = SC.cached(cache, 'tie-wisps', (SC.arr_key(hp, wh, rem), code, SC.src_key(inspect.getsource(assign)), SC.src_key(inspect.getsource(start_wisps))), wisps0, keep=3)
    secs = []; key = (SC.arr_key(W0['X'], W0['r']), SC.arr_key(Hs), code, SC.src_key(inspect.getsource(wind_section)), SC.src_key(inspect.getsource(heightfield)))
    for q in range(SECTIONS):
        frozen = dict(X=np.vstack([s['X'] for s in secs]) if secs else np.zeros((0, 3)), r=np.concatenate([s['r'] for s in secs]) if secs else np.zeros(0))
        key = (key, q)
        secs.append(SC.cached(cache, 'tie-sec', key, lambda: wind_section(q, W0, frozen, coll, grav, log), keep=8))
    tm['wind_s'] = round(time.time() - t1, 1); t2 = time.time()
    ST = SC.cached(cache, 'tie-settle', (key, SC.src_key(inspect.getsource(settle_all))), lambda: settle_all(W0, secs, coll, grav, log), keep=4)
    tm['settle_s'] = round(time.time() - t2, 1)
    rodw = W0['rod']; idxw = np.arange(len(rodw)) - np.r_[0, np.cumsum(np.bincount(rodw))[:-1]][rodw]
    # the wisps: cheap views and section cuts (contour inspection before any hair render)
    views = (('from behind (down the tie axis)', LB.EX, LB.EY, LB.EZ), ('from her right side', LB.EZ, LB.EY, -LB.EX), ('from above', LB.EX, LB.EZ, -LB.EY))
    secrod = rodw // WISPS
    ex_ = [(ST['X'][p], (255, 255, 255)) for p in ST['pins']]
    LB.draw(ST['X'], ST['r'], rodw, views, os.path.join(out, 'tie-wisps-coded.png'), 'tied chignon, wisps: one colour per section; pins white', extra=ex_, col_id=secrod)
    LB.draw(ST['X'], ST['r'], rodw, views, os.path.join(out, 'tie-wisps-clay.png'), 'tied chignon, wisps, clay', coded=False)
    wisp_sections(ST['X'], ST['r'], secrod, coll, os.path.join(out, 'tie-wisps-sections.png'), 'tied chignon, section cuts: one colour per section, grey line = the head hair')
    rep = dict(hair_mm=hair_mm, sections=[dict(turns_wound=round(s['wound'], 2), stopped=s['why'], rope_radius_mm=round(s['rope_r'] * 1000, 1), packing=round(s['phi'], 3),
                                               slid_mm_min_max=[round(float(s['feed'].min()) * 1000, 1), round(float(s['feed'].max()) * 1000, 1)]) for s in secs],
               settle=dict(moved_mm_p50_p95_max=[round(v, 1) for v in ST['moved_mm']], stretch=round(ST['stretch'], 5), kinetic=ST['ke'],
                           bend_radius_min_mm=round(ST['bend'][0] * 1000, 1), wisp_overlap_worst_share=round(ST['overlap'][0], 3), into_head_hair_mm=round(ST['overlap'][1] * 1000, 2)),
               pins=int(len(ST['pins'])) + SECTIONS)
    Xb = ST['X']; fr = idxw >= 2
    rep['bun_mm'] = dict(width=round(float(np.ptp(Xb[fr, 0])) * 1000 + 2 * float(ST['r'].mean()) * 1000, 1),
                         height=round(float(np.ptp(Xb[fr, 1])) * 1000 + 2 * float(ST['r'].mean()) * 1000, 1),
                         depth=round(float((Xb[:, 2] + ST['r'] - np.array([coll.height(x, y) for x, y in Xb[:, :2]]))[fr].max()) * 1000, 1),
                         photo=dict(width=round(0.891 * 156, 1), height=round(0.704 * 156, 1)))
    json.dump(rep, open(os.path.join(out, 'tie.json'), 'w'), indent=1, default=float)
    log(json.dumps(rep, default=float))
    if '--wisps-only' in a:
        return
    # every hair on its wisp
    t3 = time.time()
    ring_c = BW.to_coil(M, ring) / 1000.0
    Hc = SC.cached(cache, 'tie-hairs', (SC.arr_key(ST['X'], ST['r']), SC.arr_key(W0['wisp'], rem), SC.src_key(inspect.getsource(hairs_on_wisps))),
                   lambda: hairs_on_wisps(ST['X'], ST['r'], rodw, idxw, W0['wisp'], W0['P'], W0['base'], tie_r, rem, ring_c, c0).astype(np.float32), keep=3)
    tm['hairs_s'] = round(time.time() - t3, 1)
    Xh = BW.to3d(M, Hc[..., 0] * 1000, Hc[..., 1] * 1000, Hc[..., 2] * 1000)
    paths = []
    for k in range(len(hp)):
        b = Xh[k]; b = b[~np.isnan(b[:, 0])]
        paths.append(np.vstack([hp[k], b[1:]]).astype(float))
    grp_names = np.array(['side_r_front', 'side_l_rear', 'side_l_front', 'side_r_rear'])
    group = grp_names[W0['sec'] % 4].astype('U12')
    kept = np.where(G['groups'] == 'kept')[0]
    paths += [p.astype(float) for p in G['paths'][kept]]
    group = np.r_[group, np.array(['kept'] * len(kept))]
    hairs = np.r_[wh, G['hairs'][kept]]
    full = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / MM for p in paths[:len(hp)]])
    rep['hair_length_drawn_over_cut_p5_p50_p95'] = [round(float(v), 3) for v in np.percentile(full / hair_mm, [5, 50, 95])]
    allb = Xh.reshape(-1, 3); allb = allb[~np.isnan(allb[:, 0])].astype(float)
    dsk = HR._sample(sdf, allb)[0] / MM
    rep['bun_points_inside_skin_share'] = round(float((dsk < 0).mean()), 4)
    np.savez_compressed(os.path.join(out, 'tie-paths.npz'), paths=np.array(paths, dtype=object), group=group, hairs=hairs)
    import bun_smooth as BSM
    bun, headp, wb_, wh_ = BSM.split(np.array(paths, dtype=object), group, hairs, G)
    srep, SMd = BSM.measure(bun, wb_)
    rep['smooth'] = srep
    BSM.sheet(SMd, srep, os.path.join(out, 'tie-smooth.png'))
    rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'tie.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))
    if '--no-render' in a:
        return
    t4 = time.time()
    BW.section_sheet(head, paths, group, C, nrm, out)
    os.replace(os.path.join(out, 'bun-wind-section.png'), os.path.join(out, 'tie-section.png'))
    BW.render(B, head, paths, group, hairs, out, 'tie-coded', coded=True, quick=True)
    BW.render(B, head, paths, group, hairs, out, 'tie-clay', coded=False, quick='--quick' in a)
    tm['render_s'] = round(time.time() - t4, 1); tm['stages'] = SC.report()
    rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'tie.json'), 'w'), indent=1, default=float)
    print('timing', tm, file=sys.stderr)


if __name__ == '__main__':
    main()
