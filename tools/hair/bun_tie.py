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
SECTIONS = 1                    # one tail (L'Oreal, Wella: the tail is kept whole). Three ropes wound in turn stacked outward: t1, t2
WISPS = 7                       # a centre lock and six round it. John, 2026-12-05: back to the fewer locks (19 closed the gaps, lay 11, but read too tight)
SEG = 0.005
CLOSE_M = 0.08                  # the pressing hand closes on the winding hand over the last 8 cm of free length (DRAFT)
SWEEP_S = 2.5; SWEEP_G = 40.0   # the ends are smoothed round for 2.5 s with forty times their weight (six left them standing out: t2) (DRAFT: a hand's stroke, not measured)
GRIP_M = 0.28                   # the hand's hold: three quarters of the hair is still in the tail there
PULL_N = 3.0                    # lock_bench.PULL_N (DRAFT)
PRESS_NODE_N = 0.02             # no node takes more than this of the press (a lone node under 2 N flew off: t3)
PRESS_N = 2.0                   # the pressing hand's push on what is laid (DRAFT: a light press, not measured)
TWIST_TURNS = 1.6               # DRAFT. 2 turns read too tight (John, lay 11), 1.25 too loose and rough (lay 13); half a turn did not bind (t3, t4)
                                # migration); half a turn left the band's inner locks slack and the wind stopped at 0.88 turn (t3, t4)
TWIST_RATE = 0.25
WRAP_RATE = 0.08
PRESS_LAG = 2.1                 # lock_bench.PRESS_LAG
SPIN = 1.0                      # counter-clockwise seen from behind (bun_wind.SPIN; the photo does not show the hand)
PIN_EVERY_M = 0.025             # herhairdo: pins "every inch"
TIE_PACKING = LB.TIE_PACKING
OPEN_M = LB.OPEN_M
HAND_CLAMP_M = 0.075            # the winding hand does not drop below the head hair's height this far from the tie
SETTLE_S = 4.0
TWIST_LINE_Z = 0.80             # DRAFT: the twist's own line is the mean of the side hair rooted below this (just above the ear)
TWIST_SIDE_TURNS_PER_M = 11.4   # MEASURED on reference-chignon5: about 1.5 turns show over the twist's 132 mm
TWIST_OVER_DEG = 170.0          # DRAFT: how far round the bun each twist is wrapped before it is pinned under (Cut Out + Keep step 10)
SIDE_SHARE = 2.0 / 3.0          # ghd "twisted low knot" step 6: "Split the whole head into three sections, and tie the middle section":
                                # a third of the hair each (three sections is the source, equal thirds the reading). John, 2026-12-05:
                                # "you only took two thin locks, you need to gather a lot more hair first" (11% then 25.5% a side before)
TWIST_UNDER_DEG = 150.0         # DRAFT: how far round under the bun an under piece runs to its grip "at the other side" (ghd step 10)
# ghd steps 8 to 11: each side split in two; her left: the piece nearest the bun over, the remaining piece under; her right:
# the first piece under, the final piece over. (side, piece, route), in the order they are laid.
STRANDS = ((1, 'rear', 'over'), (1, 'front', 'under'), (-1, 'rear', 'under'), (-1, 'front', 'over'))
TWIST_SIDE_PHI = LR.PHI_LOOSE   # a twisted piece at loose packing ("gently pull on the edges for a softer, fuller twist"): a sixth of the
                                # hair comes to the photo's 19 mm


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
    """Twist, lay and wind section q with the sections before it (frozen: X, r) in place, in passes: the hand holds just short
    of the shortest lock's end and winds until that is laid and pinned, then takes the longer locks' ends further down and
    wraps them on round the base, until every lock is laid (L'Oreal Paris, classic chignon, step 6: "wrap the loose ends
    around the base of the bun ... tuck the ends under and secure"). Returns its nodes and marks."""
    own = (W0['rod'] // WISPS) == q
    X = W0['X'][own].copy(); rod_l = W0['rod'][own] - q * WISPS; rad = W0['r'][own].copy(); nh = W0['n'][own]
    nF = len(frozen['X'])
    Xa = np.vstack([X, frozen['X']]) if nF else X
    ra = np.r_[rad, frozen['r']] if nF else rad
    roda = np.r_[rod_l, WISPS + np.arange(nF)]                                    # frozen nodes ride as one-node rods, fixed
    na = np.r_[nh, np.full(nF, 1000.0)]
    S = LR.Sim(Xa, roda, ra, na, collide=coll, gravity=grav, damp=8.0)
    n_own = len(X); ownm = np.arange(len(Xa)) < n_own
    S.fixed[~ownm] = True
    S.fixed[ownm & (S.idx < 2)] = True
    cnt = np.bincount(rod_l, minlength=WISPS)
    gi = grip_index(rod_l)
    grip = np.where(ownm & ((S.idx == gi) | (S.idx == gi + 1)))[0]
    held = np.zeros(len(S.X), bool)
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
        H.slide(PULL_N, S.dt); H.regrip(SEG)
        tau = 2 * np.pi * turns / max(float(np.linalg.norm(H.c - c0)), 1e-6)
        phi = LR.packing_under(LR.twist_pressure(max(T, 0.0), tau))
        if it % 20 == 0:
            set_phi(phi)
        H.place(scale=float(np.sqrt(LR.PHI_LOOSE / phi))); S.step(1)
        if it % 2000 == 0:
            log('sec %d twist t %.1f turns %.2f pull %.2f phi %.3f stretch %.4f KE %.1e' % (q, S.t, turns, T, phi, S.stretch(), S.kinetic()))
    sc = float(np.sqrt(LR.PHI_LOOSE / phi))
    gmin = int(H.at()[:WISPS].min())
    core = ownm & (S.idx > 8) & (S.idx < gmin - 4)
    cl = np.array([S.X[ownm & (S.idx == i)].mean(0) for i in range(9, gmin - 4)])
    rope_r0 = float(np.percentile(np.linalg.norm(S.X[core].reshape(WISPS, -1, 3) - cl[None], axis=2) + S.r[core].reshape(WISPS, -1), 90))
    cur = dict(H=H, rope_r=rope_r0)
    th0 = float(np.arctan2(c0[1], c0[0])) if np.hypot(c0[0], c0[1]) > 1e-4 else -np.pi / 2

    def top_under(x, y):
        """What the hand rides on at (x, y): the head hair, or what is already wound there."""
        rr = np.hypot(x, y); k = min(1.0, HAND_CLAMP_M / max(rr, 1e-9))
        h = coll.height(x * k, y * k)
        fx = S.fixed & ~np.isin(np.arange(len(S.X)), cur['H'].grip) & ((~ownm) | (S.idx >= 2))
        if fx.any():
            d = np.hypot(S.X[fx, 0] - x, S.X[fx, 1] - y) < cur['rope_r']
            if d.any():
                h = max(h, float((S.X[fx, 2] + S.r[fx])[d].max()))
        return h

    # ---- lay it down toward its own side
    L = float(np.linalg.norm(H.c - c0))
    nA = int(3.0 / S.dt)
    for it in range(nA):
        f = (it + 1) / nA; f = f * f * (3 - 2 * f)
        zt = top_under(c0[0] + L * np.cos(th0), c0[1] + L * np.sin(th0)) + rope_r0 * 1.05 - c0[2]
        el = (np.pi / 2) * (1 - f) + float(np.arctan2(zt, L)) * f
        T = H.pull()
        L += np.clip(0.02 * (PULL_N - T), -0.05, 0.05) * S.dt
        H.slide(PULL_N, S.dt); H.regrip(SEG)
        H.c = c0 + np.array([L * np.cos(el) * np.cos(th0), L * np.cos(el) * np.sin(th0), L * np.sin(el)])
        H.aim(H.c - S.X[ownm & (S.idx == gmin - 8)].mean(0))
        H.place(scale=sc); S.step(1)
    pressed = np.zeros(len(S.X), bool); S.damp = 3.0
    tot = dict(wound=0.0)

    def wind(H, lo, wn, pull_n, scale, tag):
        """One pass: the hand (H, holding nodes gi, gi+1 of the wisps in mask wn) winds round the tie; the other hand presses
        what is laid flat on the head and holds it. Free nodes are lo < idx < gi of those wisps."""
        rope_r = cur['rope_r']
        rho = float(np.hypot(H.c[0], H.c[1])); th = float(np.arctan2(H.c[1], H.c[0])); zh = float(H.c[2]); wound = 0.0
        rod_c = np.minimum(S.rod, WISPS - 1)
        act = ownm & wn & (S.idx > lo[rod_c])
        it = 0; why = 'time'
        while it < int(60 / S.dt):
            T = H.pull()
            rho += np.clip(0.10 * (pull_n - T), -0.10, 0.03) * S.dt               # the hand gives way as fast as the second lap takes hair
            H.slide(pull_n, S.dt); H.regrip(SEG)                                                 # (31 cm a turn at 50 mm radius: 25 mm/s at this rate)
            dth = SPIN * 2 * np.pi * WRAP_RATE * S.dt
            th += dth; wound += abs(dth) / (2 * np.pi)
            if it % 10 == 0:
                ri = np.hypot(S.X[:, 0], S.X[:, 1]); lag = np.mod(SPIN * (th - np.arctan2(S.X[:, 1], S.X[:, 0])), 2 * np.pi)
                # the hand has reached the bun: what is laid at its own angle is a rope's width away
                gix = np.r_[H.at()[:WISPS]][rod_c]                               # where the hand holds each node's lock now
                laid = S.fixed & ~np.isin(np.arange(len(S.X)), H.grip) & ((~ownm) | (S.idx >= 2))
                near = laid & (np.abs(np.angle(np.exp(1j * (np.arctan2(S.X[:, 1], S.X[:, 0]) - th)))) < 0.4)
                r_laid = float((ri[near] + S.r[near]).max()) if near.any() else 0.0
                r_stop = max(r_laid + 1.0 * rope_r, 1.3 * rope_r)
                # the pressing hand closes up on the winding hand as the free length runs out, so the last of the twist is laid
                lagf = float(np.clip((rho - r_stop) / CLOSE_M, 0.12, 1.0))
                inside = ri < (0.8 + 0.18 * (1 - lagf)) * rho
                free = act & ~S.fixed & (S.idx < gix - 5) & inside
                # the flat of the pressing hand: what is laid but not yet held is pushed down on the head
                zone = free & (lag > 0.3 * PRESS_LAG * lagf) & (lag <= PRESS_LAG * lagf)
                S.ext[:] = 0.0
                if zone.any():
                    S.ext[zone, 2] = -min(PRESS_N / int(zone.sum()), PRESS_NODE_N)
                press = free & (lag > PRESS_LAG * lagf) & (lag < PRESS_LAG + 2.0)
                S.fixed[press] = True; pressed[press] = True
                # nothing left to wind: the pressing hand is at the winding hand, or the pull has risen past what the free
                # length can give (t2 pressed up to the grip and the rigid hand tore the last segment)
                if (pressed & act & (S.idx >= gix - 7)).any() or T > 6.0 * max(pull_n, 0.5):
                    why = 'wound to its end'; break
                if rho < r_stop:
                    why = 'reached the bun'; break
                if wound > 4.0:
                    why = 'four turns'; break
            zl = top_under(rho * np.cos(th), rho * np.sin(th)) + rope_r * 1.05
            zh += np.clip(zl - zh, -0.05 * S.dt, 0.05 * S.dt)
            H.c = np.array([rho * np.cos(th), rho * np.sin(th), zh])
            gx_ = H.at()[:WISPS][rod_c]
            H.aim(H.c - S.X[act & (S.idx == np.maximum(gx_ - 6, lo[rod_c] + 1))].mean(0))
            H.place(scale=scale); S.step(1)
            if it % 2000 == 0:
                log('sec %d %s t %.1f wound %.2f rho %.0f mm pull %.2f stretch %.4f KE %.1e pen %.1f mm' % (q, tag, S.t, wound, rho * 1000, T, S.stretch(), S.kinetic(), S.stats['pen_max'] * 1000))
            it += 1
        S.ext[:] = 0.0
        # the hand lowers the end onto the bun, keeping the pull (lowered blind, the taut end stretched 53%: rejected by self)
        for it in range(int(1.5 / S.dt)):
            T = H.pull()
            rho += np.clip(0.03 * (pull_n - T), -0.03, 0.03) * S.dt
            H.slide(pull_n, S.dt); H.regrip(SEG)
            zl = top_under(rho * np.cos(th), rho * np.sin(th)) + rope_r * 0.6
            zh += np.clip(zl - zh, -0.03 * S.dt, 0.03 * S.dt)
            H.c = np.array([rho * np.cos(th), rho * np.sin(th), zh])
            H.place(scale=scale); S.step(1)
        gix = H.at()[:WISPS][rod_c]
        S.fixed[act & (S.idx < gix)] = True                                       # pinned
        held[H.grip] = True
        tot['wound'] += wound
        return why

    why = wind(H, np.ones(WISPS, int), np.ones(len(S.X), bool), PULL_N, sc, 'wind')
    whys = [why]; feed = H.feed.copy(); n0 = float(nh[S.idx[:n_own] == 2].sum())
    # ---- the locks' ends past the hand (the inner locks of the band have the most): taken further down and wrapped on round
    # the base, pass after pass
    prev = H.at()[:WISPS] + 1
    for p in range(1, 7):
        rem_ = cnt - 1 - prev
        A = np.where(rem_ > 8)[0]
        if not len(A):
            break
        wn = np.isin(S.rod, A) & ownm
        rod_c = np.minimum(S.rod, WISPS - 1)
        S.fixed[ownm & ~wn & (S.idx > prev[rod_c])] = True                        # the locks that end here lie where the hand left them
        gk = prev + int(rem_[A].min()) - 3
        grip2 = np.where(wn & ((S.idx == gk[rod_c]) | (S.idx == gk[rod_c] + 1)))[0]
        lo_n = wn & (S.idx == gk[rod_c]); hi_n = wn & (S.idx == gk[rod_c] + 1)
        axis = S.X[hi_n].mean(0) - S.X[lo_n].mean(0)
        if np.linalg.norm(axis) < 1e-6:
            axis = np.array([0, 0, 1.0])
        H2 = LB.Hand(S, grip2, axis); cur['H'] = H2
        n_here = float(nh[lo_n[:n_own]].sum())
        cur['rope_r'] = max(float(LR.wisp_radius(np.array([n_here]), phi)[0]) * 1.3, 0.004)
        whys.append(wind(H2, prev, wn, max(PULL_N * n_here / n0, 0.1), 1.0, 'ends %d' % p))
        g2 = H2.at()[:WISPS]
        prev = np.where(g2 >= 0, g2 + 1, prev)
    # ---- the tips past the last hold are smoothed round in the winding direction and down, then tucked
    ends = np.where(ownm & ~S.fixed)[0]
    if len(ends):
        for it in range(int(SWEEP_S / S.dt)):
            p_ = S.X[ends]; rr = np.maximum(np.hypot(p_[:, 0], p_[:, 1]), 1e-6)
            tang = SPIN * np.c_[-p_[:, 1] / rr, p_[:, 0] / rr, np.zeros(len(p_))]
            inw = -np.c_[p_[:, 0] / rr, p_[:, 1] / rr, np.zeros(len(p_))]
            S.ext[:] = 0.0
            S.ext[ends] = SWEEP_G * LR.G * S.m[ends, None] * (tang + 0.5 * inw + np.array([0, 0, -0.6]))
            S.step(1)
        S.ext[:] = 0.0
    log('sec %d done: wound %.2f turns (%s), rope radius %.1f mm, packing %.3f, stretch %.4f' % (q, tot['wound'], ', '.join(whys), rope_r0 * 1000, phi, S.stretch()))
    return dict(X=S.X[:n_own].copy(), r=S.r[:n_own].copy(), pressed=pressed[:n_own], held=held[:n_own], wound=tot['wound'], why=', '.join(whys), rope_r=rope_r0, phi=phi,
                feed=feed, stretch=S.stretch(), gi=gi)


# The lay on a measured spiral (John's choice after five rounds of scripted hands failed, rejections 395 to 399).
# Photo (ref4, unit = head top to earlobe = 156 mm): bun 0.891 x 0.704 units, eye 0.083 units below the bun's centre.
# 2026-12-05, reference-chignon5 (John's photo of the bun grown from the head hair): bun 0.648 x 0.658 units, the tie under
# its upper third so the head hair rolls in over it (Cut Out + Keep: the tail is rolled up underneath itself). The earlier
# photo (ref4) was 0.891 x 0.704 with the eye 0.083 below the centre.
LAY = dict(bun_w=0.648 * 0.156, bun_h=0.658 * 0.156, centre_y=-0.658 * 0.156 / 6,
           seat=0.65,                  # DRAFT: the rope's centre this many of its radii above the head hair (0.9 left it standing off: lay 6)
           ramp=0.6 * np.pi,           # DRAFT: the rope leaves the tie and reaches the loop over the first 108 degrees
           smooth_s=0.0, stroke_n=0.004, squeeze_n=0.05, lay_s=14.0, press_node_n=0.02,
           front_m=0.06, clamp_s=0.4, clamp_n=0.08, tuck=0.35)   # DRAFT: the bend front's length, a pin's clamp (0.08 N a lock, 0.4 s; 0.15 N
           # pushed the solver's locks 0.67 of a width into each other: lay 11), and how far the tip turns in   # DRAFT press: 0.004 N a node did not flatten the rope (lay 6: 78 mm deep)


def twist_rope(W0, grav, log):
    """The whole tail twisted TWIST_TURNS by a hand near its end, standing straight out of the tie (the bench's twist, on
    her own tail). No weight while it is held up: the 3 N pull is 60 times the tail's weight."""
    X = W0['X'].copy(); rod = W0['rod']; nh = W0['n']
    S = LR.Sim(X, rod, W0['r'].copy(), nh, collide=None, gravity=(0, 0, 0), damp=8.0)
    S.fixed[S.idx < 2] = True
    gi = grip_index(rod)
    grip = np.where((S.idx == gi) | (S.idx == gi + 1))[0]
    c0 = X[S.idx < 2].mean(0)
    H = LB.Hand(S, grip, (0, 0, 1.0))
    s_of = S.idx * SEG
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
            S.r[:] = LR.wisp_radius(nh, TIE_PACKING + (phi - TIE_PACKING) * sm(0, OPEN_M, s_of))
        H.place(scale=float(np.sqrt(LR.PHI_LOOSE / phi))); S.step(1)
        if it % 2000 == 0:
            log('twist t %.1f turns %.2f pull %.2f phi %.3f stretch %.4f KE %.1e' % (S.t, turns, T, phi, S.stretch(), S.kinetic()))
    core = (S.idx > 8) & (S.idx < gi - 4)
    cl = np.array([S.X[S.idx == i].mean(0) for i in range(9, gi - 4)])
    # the rope's radius: at each place along its axis, the farthest lock's outer edge from the section's centre (median along it).
    # Measured against a centreline taken by node index it read 37.6 mm for a 27 mm rope (locks on a helix are out of step).
    # (the farthest lock at each place read 27 mm, set by one stray lock; the locks stand as a touching ring of seven whose
    # outer edge is at 21 mm, so the 75th percentile of centre distance + lock radius is used: lay 7)
    zi = np.round(S.X[:, 2] / SEG).astype(int); zi -= zi[S.idx < 2].min(); prof = np.zeros(int(zi.max()) + 1)
    for i in range(len(prof)):
        m = zi == i
        if m.sum() >= 2:
            cn = S.X[m].mean(0); prof[i] = float(np.percentile(np.hypot(*(S.X[m, :2] - cn[:2]).T) + S.r[m], 75))
        elif m.sum() == 1:
            prof[i] = float(S.r[m][0])
    for i in range(1, len(prof)):
        prof[i] = prof[i] if prof[i] > 0 else prof[i - 1]
    prof = np.convolve(np.pad(prof, 4, mode='edge'), np.ones(9) / 9, mode='valid')
    rope_r = float(np.median(prof[int(0.05 / SEG):int(0.2 / SEG)]))
    log('twisted: %.2f turns, rope radius %.1f mm, packing %.3f, stretch %.4f' % (turns, rope_r * 1000, phi, S.stretch()))
    return dict(X=S.X.copy(), r=S.r.copy(), rope_r=rope_r, prof=prof, phi=phi, gi=gi, feed=H.feed.copy(), grip=grip, stretch=S.stretch())


def spiral_path(c0, rope_r, prof, n_seg, coll, lay):
    """The rope's centreline laid: out of the tie, once round a loop sized from the photo's bun less the rope's own width, and
    the thinning end on round the same loop UNDER the first lap (L'Oreal step 6: the ends go round the base and are tucked
    under the bun), so the first lap is lifted there by the end's thickness. It lies in the head hair's surface, not on it:
    the centre is `seat` rope radii above it, the press and contact flatten the rest. Returns n_seg + 1 points SEG apart."""
    a0 = max(lay['bun_w'] / 2 - rope_r, 0.6 * rope_r); b0 = max(lay['bun_h'] / 2 - rope_r, 0.6 * rope_r)
    th = np.linspace(0, 6 * np.pi, 6000)
    u = sm(0, lay['ramp'], th)
    ang = -np.pi / 2 + SPIN * th                                                   # it sets off down the head, as a tail hangs
    x = c0[0] + u * a0 * np.cos(ang)
    y = c0[1] + lay['centre_y'] * u + u * b0 * np.sin(ang)                         # the tie sits in the eye, 13 mm below the bun's centre
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    rl = np.interp(arc / SEG, np.arange(len(prof)), prof, right=prof[-1])          # the rope's radius where it passes each angle
    # the thin tip turns in toward the eye as it runs out, so it ends on the bun and not past its edge (lay 11: one lock's tip
    # stood 30 mm out of the outline). Tucked from where the rope is under half its radius, by up to tuck of the loop's size.
    k = 1.0 - lay['tuck'] * (1.0 - sm(0.2, 0.5, rl / rope_r)) * (th > np.pi)
    x = c0[0] + u * k * a0 * np.cos(ang)
    y = c0[1] + lay['centre_y'] * u + u * k * b0 * np.sin(ang)
    two = int(np.searchsorted(th, 2 * np.pi))
    r_under = np.zeros_like(th)                                                    # the end's radius lying under each place of the first lap
    r_under[:len(th) - two] = np.where(arc[two:] <= n_seg * SEG, rl[two:], 0.0)
    r_under[two:] = 0.0
    h = np.array([coll.height(xx, yy) for xx, yy in zip(x, y)])
    under = th >= 2 * np.pi
    r_first = np.zeros_like(th); r_first[two:] = rl[:len(th) - two]                # the first lap's radius under each place of the end
    zc = h + lay['seat'] * rl + np.where(under, 2 * lay['seat'] * r_first, 0.0)    # laid in order, the end rides over the first lap
    z = c0[2] + (zc - c0[2]) * sm(0, 0.5 * lay['ramp'], th)
    P = np.c_[x, y, z]
    out = [P[0]]; j = 1
    for k in range(n_seg):                                                         # walk it in chords of exactly SEG
        prev = out[-1]
        while j < len(P) - 1 and np.linalg.norm(P[j] - prev) < SEG:
            j += 1
        a_ = P[j - 1]; ab = P[j] - a_; f = a_ - prev
        A = ab @ ab; B = 2 * (f @ ab); C = f @ f - SEG * SEG
        t = (-B + np.sqrt(max(B * B - 4 * A * C, 0.0))) / (2 * A) if A > 0 else 1.0
        out.append(a_ + float(np.clip(t, 0, 1)) * ab)
    return np.array(out), (a0, b0)


def lay_on_spiral(W0, TW, coll, grav, lay, log):
    """Bend the twisted rope from straight onto the spiral without stretching it: each segment's direction turns from the
    tie's axis to the spiral's (the same share of its angle every step), the rope's sections are carried rigidly with their
    segment, and the lock solver runs all the while (contact with the head hair and between laps, inextensible locks, so
    the locks slide to their own lengths). Then it is pinned. No hands."""
    X = TW['X'].copy(); rod = W0['rod']; nh = W0['n']
    S = LR.Sim(X, rod, TW['r'].copy(), nh, collide=coll, gravity=grav, damp=8.0)
    S.fixed[S.idx < 2] = True
    c0 = X[S.idx < 2].mean(0); rope_r = TW['rope_r']
    # a node's section is its place along the rope's axis, not along its own lock: a lock on a helix is longer than the rope
    # (by index, the guide stretched the rope along the curve 6 times over: lay 2, rejected by self)
    st = np.maximum(np.round((X[:, 2] - c0[2]) / SEG).astype(int), 0)
    nst = int(st.max()) + 1
    C1, (a0, b0) = spiral_path(c0, rope_r, TW['prof'], nst, coll, lay)
    t1 = np.diff(C1, axis=0) / SEG; t1 /= np.linalg.norm(t1, axis=1)[:, None]      # nst segment directions
    ez = np.array([0, 0, 1.0])
    ang = np.arccos(np.clip(t1 @ ez, -1, 1)); axs = np.cross(ez, t1); an = np.linalg.norm(axs, axis=1)
    axs = np.where(an[:, None] > 1e-9, axs / np.maximum(an, 1e-9)[:, None], np.array([1.0, 0, 0]))
    def curve(lam):
        a = ang * lam                                                               # lam: one value, or one per segment
        t = ez[None] * np.cos(a)[:, None] + np.cross(axs, ez[None]) * np.sin(a)[:, None]
        return np.vstack([c0, c0 + np.cumsum(t * SEG, axis=0)])
    # the hand keeps its hold on the end all the way down: its nodes ride the guide rigidly, so the rope keeps the pull and the
    # twist that bind it (let go, the locks drifted apart into a 147 mm deep tangle: lay 5, rejected by self)
    hand = np.isin(np.arange(len(S.X)), TW['grip']); root = S.fixed.copy()
    S.fixed[hand] = True
    n = int(lay['lay_s'] / S.dt); Cp = curve(0.0); mv = ~S.fixed; car = ~root
    # the rope as twisted stands on its own centreline, not exactly on the axis: carry the offset
    kx = axs[st]
    cnt_st = np.maximum(np.bincount(st, minlength=nst), 1)[:, None]
    def centres():
        c = np.zeros((nst, 3)); np.add.at(c, st, S.X); return c / cnt_st
    def hold(Gd):
        # each section's centre is drawn to its guide point; the pull is smoothed along the rope so neighbouring sections
        # are never moved apart (snapping each to the bare curve stretched the locks 2.9x in one step: lay 3, rejected by self)
        d = Gd - centres()
        k = np.ones(7) / 7.0
        d = np.stack([np.convolve(np.pad(d[:, j], 3, mode='edge'), k, mode='valid') for j in range(3)], -1)
        S.X[mv] += 0.5 * d[st][mv]
    Gd = centres()                                                                  # the guide starts on the rope as twisted
    # The rope goes down from the tie outward: a bend front runs along it, the part behind the front lies on the spiral, the
    # part ahead is still held out straight by the hand. Behind the front each pin (an inch apart) clamps the rope: its locks
    # are squeezed together and pushed onto the head (or onto what is already pinned there: contact decides), held so for
    # clamp_s, then fixed. Laid whole, let go and pinned afterwards, the locks were no longer a rope: air between them and the
    # upper half 40 to 80 mm off the head (lay 9, John: "why do they look detached").
    wn = lay['front_m'] / SEG; pin_st = int(round(PIN_EVERY_M / SEG))
    is_pin = (st % pin_st == 0) & (st >= 4)
    clamp_n = int(lay['clamp_s'] / S.dt); t_clamp = np.full(nst, -1)
    lam_p = np.zeros(nst); pinned = np.zeros(len(S.X), bool)
    def lam_at(f):
        F = f * (nst + wn + 2 * pin_st + 8)
        return sm(0.0, wn, F - np.arange(nst))
    for it in range(n):
        lam_n = lam_at((it + 1) / n)
        Cn = curve(lam_n)
        dl = lam_n - lam_p
        da = (ang * dl)[st]
        rel = S.X - Cp[st]
        cs = np.cos(da)[:, None]; sn = np.sin(da)[:, None]
        rel = rel * cs + np.cross(kx, rel) * sn + kx * (kx * rel).sum(1)[:, None] * (1 - cs)
        car = ~root & ~pinned
        mv = ~S.fixed
        S.X[car] = (Cn[st] + rel)[car]
        dg = ang * dl; gr = Gd - Cp[:nst]; cg = np.cos(dg)[:, None]; sg = np.sin(dg)[:, None]
        Gd = Cn[:nst] + gr * cg + np.cross(axs, gr) * sg + axs * (axs * gr).sum(1)[:, None] * (1 - cg)
        Cp = Cn; lam_p = lam_n
        # the clamps: stations wholly down start their clamp; after clamp_s they are fixed
        down = lam_n >= 1.0
        start = down & (t_clamp < 0) & (np.arange(nst) % pin_st == 0) & (np.arange(nst) >= 4)
        t_clamp[start] = it
        clamping = (t_clamp >= 0) & (it - t_clamp < clamp_n)
        done = (t_clamp >= 0) & (it - t_clamp >= clamp_n)
        newly = done[st] & is_pin & ~pinned & ~S.fixed
        S.fixed[newly] = True; pinned |= newly
        mv = ~S.fixed
        S.ext[:] = 0.0
        S.ext[mv, 2] = -lay['press_node_n'] * lam_n[st][mv]                        # a light press on what is down
        cl = clamping[st] & mv
        if cl.any():
            cen = centres()
            to = cen[st] - S.X; to[:, 2] = 0.0; dn = np.linalg.norm(to, axis=1)   # squeezed together across the head, pushed onto it
            sq = to / np.maximum(dn, 1e-9)[:, None] * np.minimum(lay['clamp_n'], lay['clamp_n'] * dn / 0.005)[:, None]
            S.ext[cl] = sq[cl]; S.ext[cl, 2] = -lay['clamp_n']
        S.step(1)
        # the guide holds each unpinned section's centre on the curve (the locks stay free to turn, slide and pack round it)
        hold(Gd)
        if it % 1000 == 0:
            log('lay t %.1f down %d of %d pinned %d stretch %.4f KE %.1e pen %.1f mm' % (S.t, int(down.sum()), nst, int(pinned.sum()), S.stretch(), S.kinetic(), S.stats['pen_max'] * 1000))
    # the smoothing stroke before the pins (DRAFT, experimental: forces chosen to act, not measured). The hand lets go; each
    # lock is drawn along the rope toward its end and squeezed toward the rope's axis, pressed on the head, so a lock that
    # is too long for its path gives its slack to its tip and one that is too short draws its tip back. Carried rigidly
    # round the bend and pinned as they were, two locks stood 119 mm high and stretch was 15% (lay 7, rejected by self).
    S.fixed[hand] = False; mv = ~S.fixed
    tg = np.gradient(C1[:nst], axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1), 1e-9)[:, None]
    for it in range(int(lay['smooth_s'] / S.dt)):
        cen = centres()
        to = cen[st] - S.X; dn = np.linalg.norm(to, axis=1)
        sq = to / np.maximum(dn, 1e-9)[:, None] * np.minimum(lay['squeeze_n'], lay['squeeze_n'] * dn / 0.01)[:, None]
        S.ext[:] = 0.0
        S.ext[mv] = (lay['stroke_n'] * tg[st] + sq)[mv]
        S.ext[mv, 2] -= lay['press_node_n']
        S.step(1)
        hold(Gd)
        if it % 1000 == 0:
            log('smooth t %.1f stretch %.4f KE %.1e' % (S.t, S.stretch(), S.kinetic()))
    S.ext[:] = 0.0
    held = (S.idx == TW['gi']) | (S.idx == TW['gi'] + 1)
    cen = centres()
    off = np.linalg.norm(cen - C1[:nst], axis=1)
    log('laid: stretch %.4f, off the spiral p50 %.1f max %.1f mm, loop centreline %.0f x %.0f mm' % (S.stretch(), np.median(off) * 1000, off.max() * 1000, 2 * a0 * 1000, 2 * b0 * 1000))
    return dict(X=S.X.copy(), r=S.r.copy(), pressed=np.zeros(len(S.X), bool), held=held, wound=0.0, why='laid on the spiral', rope_r=rope_r, phi=TW['phi'],
                feed=TW['feed'], stretch=S.stretch(), gi=TW['gi'], path=C1, pin_nodes=np.where(((st % int(round(PIN_EVERY_M / SEG)) == 0) & (st >= 4)) | (st >= nst - 2))[0], off_mm=[float(np.median(off)) * 1000, float(off.max()) * 1000])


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
    S.fixed[np.concatenate([s['held'] for s in secs])] = True                     # each hold pinned where the hand left it
    cnt = np.bincount(S.rod)
    S.fixed[S.idx == cnt[S.rod] - 1] = True                                       # and each wisp's tip tucked
    pins = []
    step = int(round(PIN_EVERY_M / SEG))
    for q in range(SECTIONS):                                                      # along each rope, every inch: its lowest wisp is pinned to the base
        for i in range(step, int(S.idx[S.rod // WISPS == q].max()) - 2, step):
            m = np.where((S.rod // WISPS == q) & (S.idx == i))[0]
            pins.append(int(m[np.argmin(S.X[m, 2])]))
    if 'pin_nodes' in secs[0]:
        # a hairpin goes through the rope: every lock is held at each pin's place, an inch apart (herhairdo). One lock pinned
        # per place let the other six spring 108 mm off the head (lay 4, rejected by self): a lock bends under its own weight
        # over 5 cm (Goldstein 2012), so a 4 cm loop does not hold itself.
        pins = list(secs[0]['pin_nodes'])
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
    # Each lock's hairs fill its share of the rope, out to the neighbouring locks: seven round solver locks leave air between
    # them that hair does not (drawn inside the solver radius the bun read as seven cords: lay 6, John). The share is 0.58 of
    # the mean distance to the three nearest nodes of other locks (the corner of a hexagonal cell), between 1 and 2 lock radii.
    from scipy.spatial import cKDTree
    fill = rw.copy()
    for k in np.unique(rod):
        mk = rod == k
        d, _ = cKDTree(Xw[~mk]).query(Xw[mk], k=3)
        f = np.clip(0.58 * d.mean(1), rw[mk], 2.0 * rw[mk])
        fill[mk] = np.convolve(np.pad(f, 3, mode='edge'), np.ones(7) / 7, mode='valid')
    for k in np.unique(wisp):
        c = Xw[rod == k]; r = fill[rod == k]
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
            rr = np.interp(s, arc, r)
            p = cc + (off[q, 0] * a1 + off[q, 1] * a2) * rr[:, None]
            # the first 15 mm blends from the hair's own place in the tie
            p0 = np.array([ring_c[h, 0], ring_c[h, 1], ring_c[h, 2]])
            w = sm(0.0, 0.015, s)[:, None]
            p = p * w + (p0[None] + (cc - cc[0]) ) * (1 - w)
            out[h, :len(s)] = p
    return out


def side_twists(hp_side, wh_side, piece, hair_mm, M, Xb, rb, coll, cloud, log):
    """The two side sections as twists (Cut Out + Keep, "twist wrap chignon", steps 9 to 12: each side is twisted, laid across
    the top of the bun, wrapped round the far side and pinned under it; ghd "twisted low knot": twisted backwards and looped
    over the bun). Geometry, not a solve (DRAFT): each twist is a rope of the section's own hairs at loose packing (van Wyk
    start, PHI_LOOSE: "gently pull on the edges for a softer, fuller twist"), its hairs on helices at the turns measured
    on the photo (Hearle: tan(angle) = 2 pi r T). Each hair keeps its own swept-back line from its root until it comes
    nearest the twist, joins it there and runs on with it to its own length. Xb, rb: the laid bun's lock nodes (coil, m).
    piece: 'rear' (nearest the bun) or 'front' per hair; the four strands and their routes are STRANDS.
    Returns paths (head units), each hair's design group and a report."""
    from scipy.spatial import cKDTree
    out = [None] * len(hp_side); side = np.where(hp_side[:, 0, 0] > 0, 1, -1); rep = {}; grp = np.array([''] * len(hp_side)).astype('U12')
    bx = Xb[:, 0] * 1000; by = Xb[:, 1] * 1000; bz = (Xb[:, 2] + rb) * 1000
    cx, cy = float(np.median(bx)), float((by.max() + by.min()) / 2); W = float(bx.max() - bx.min()); Hh = float(by.max() - by.min())
    tree = cKDTree(np.c_[bx, by])
    def bun_top(x, y):
        # the bun's surface there: the 75th percentile of the lock tops within 14 mm (the highest single lock put the twist
        # 80 mm off the head on one stray lock: grown 1, rejected by self)
        idx = tree.query_ball_point([x, y], 14.0)
        h = coll.height(x / 1000, y / 1000) * 1000
        return max(h, float(np.percentile(bz[idx], 75))) if idx else h
    ctree = cKDTree(cloud)
    lines = []
    for sgn, pc, route in STRANDS:
        m = (side == sgn) & (piece == pc)
        grp[m] = 'side_%s_%s' % ('l' if sgn > 0 else 'r', pc)
        if not m.any():
            continue
        n_h = float(wh_side[m].sum()); r_tw = float(np.sqrt(n_h * LR.HAIR_AREA / TWIST_SIDE_PHI / np.pi)) * 1000   # mm
        low = m & (hp_side[:, 0, 2] < TWIST_LINE_Z)                                # the twist rolls up along the section's lower edge, above the ear
        L = np.average(hp_side[low], axis=0, weights=wh_side[low])                # that edge's own mean line, head units
        S = L[4]
        # the bun's top on this twist's own side, then over the top to the far side and under
        tfr = np.linspace(0, 1, 60)
        if route == 'over':
            ph0 = np.radians(90.0 - sgn * 25.0); ph = ph0 + sgn * np.radians(np.linspace(0, TWIST_OVER_DEG, 60))
            ox = cx + 0.72 * W / 2 * np.cos(ph); oy = cy + 0.72 * Hh / 2 * np.sin(ph)
            oz = np.array([bun_top(x, y) for x, y in zip(ox, oy)]) + 0.8 * r_tw
            hz = np.array([coll.height(x / 1000, y / 1000) * 1000 for x, y in zip(ox, oy)]) + 0.8 * r_tw
            oz = oz + (hz - oz) * sm(0.8, 1.0, tfr)                               # the end is tucked under
        else:
            # under: from the bun's own side just below its widest, round its lower rim on the head hair to the far side,
            # lying against the rim (its centre 0.6 of its radius outside the bun's edge)
            ph0 = np.radians(90.0 - sgn * 105.0); ph = ph0 - sgn * np.radians(np.linspace(0, TWIST_UNDER_DEG, 60))
            ox = cx + (W / 2 + 0.6 * r_tw) * np.cos(ph); oy = cy + (Hh / 2 + 0.6 * r_tw) * np.sin(ph)
            oz = np.array([coll.height(x / 1000, y / 1000) * 1000 for x, y in zip(ox, oy)]) + 0.8 * r_tw
        for prev in lines:                                                        # a later twist rides over an earlier one where they cross
            d, _ = cKDTree(prev[:, :2]).query(np.c_[ox, oy]); oz = oz + 1.6 * r_tw * (1 - sm(0.5 * r_tw, 2.5 * r_tw, d))
        over = np.c_[ox, oy, oz]
        E1 = BW.to3d(M, over[0, 0], over[0, 1], over[0, 2])
        c = np.array([0.0, 0.05, 0.5]); uS = S - c; uE = E1 - c; rS = np.linalg.norm(uS); rE = np.linalg.norm(uE); uS /= rS; uE /= rE
        om = np.arccos(np.clip(uS @ uE, -1, 1)); t = np.linspace(0, 1, 80)[:, None]
        arcp = (np.sin((1 - t) * om) * uS + np.sin(t * om) * uE) / np.sin(om) * (rS + (rE - rS) * t) + c   # straight over the head (a great arc)
        # laid on the head hair: at each place its distance from the head's centre is that of the swept hair there, plus most
        # of its own radius (a great arc with the ends' radii alone stood off the head behind the ear: grown 1)
        _, nb = ctree.query(arcp, k=8)
        rad = np.median(np.linalg.norm(cloud[nb] - c, axis=2), axis=1) + 0.7 * r_tw * MM
        u_ = arcp - c; ru = np.linalg.norm(u_, axis=1)
        bl = sm(0.0, 0.25, 1 - t[:, 0])[:, None]                                  # the last quarter runs up onto the bun
        arcp = c + u_ / ru[:, None] * (ru * (1 - bl[:, 0]) + rad * bl[:, 0])[:, None]
        onh = BW.to_coil(M, arcp)
        g = BW.GRID_HALF_MM - 6
        inb = (np.abs(onh[:, 0]) < g) & (np.abs(onh[:, 1]) < g)
        hh = np.array([coll.height(x / 1000, y / 1000) * 1000 if k else -1e9 for (x, y), k in zip(onh[:, :2], inb)])
        onh[:, 2] = np.maximum(onh[:, 2], hh + 0.8 * r_tw)                         # never under the head hair
        cl = np.vstack([onh[:-1], over])
        cl[:, 2] = np.convolve(np.pad(cl[:, 2], 4, mode='edge'), np.ones(9) / 9, mode='valid')
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cl, axis=0), axis=1))]
        sa = np.arange(0, arc[-1], 2.0); cl = np.stack([np.interp(sa, arc, cl[:, j]) for j in range(3)], -1)
        L_head = float(np.interp(79, np.arange(len(arc)), arc))
        lines.append(cl[int(L_head / 2.0):])
        tg = np.gradient(cl, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        e1 = np.zeros_like(cl); v = np.array([0, 0, 1.0]) - tg[0] * tg[0, 2]; e1[0] = v / np.linalg.norm(v)
        for i in range(1, len(cl)):
            v = e1[i - 1] - tg[i] * (e1[i - 1] @ tg[i]); e1[i] = v / np.linalg.norm(v)
        e2 = np.cross(tg, e1)
        ktree = cKDTree(cl[:int(L_head / 2.0)])
        rng = np.random.default_rng(7 + len(lines))
        cl_h = BW.to3d(M, cl[:, 0], cl[:, 1], cl[:, 2])                            # the twist's line, head units
        n_on = int(L_head / 2.0)
        joined = []
        for h in np.where(m)[0]:
            # A hair sweeps back from its root to meet the twist: it joins as far along as it started away from it (a 45 degree
            # approach), over the head in a straight line. Following its old line to the tie first and turning onto the twist
            # where it came nearest made a V at the temple and a knot where the twist starts (grown 2, rejected by self).
            R0 = hp_side[h, 0]
            d0, j0 = ktree.query(BW.to_coil(M, R0[None])[0])
            a_s = int(min(j0 + d0 / 2.0, n_on - 1))
            J = cl_h[a_s]
            u0 = R0 - c; u1 = J - c; r0_ = np.linalg.norm(u0); r1_ = np.linalg.norm(u1); u0 /= r0_; u1 /= r1_
            om_ = float(np.arccos(np.clip(u0 @ u1, -1, 1)))
            ns = max(int(om_ * (r0_ + r1_) / 2 / MM / 3.0), 2); tt = np.linspace(0, 1, ns + 1)[:, None]
            app = ((np.sin((1 - tt) * om_) * u0 + np.sin(tt * om_) * u1) / max(np.sin(om_), 1e-9) * (r0_ + (r1_ - r0_) * tt) + c) if om_ > 1e-4 else np.repeat(R0[None], 2, 0)
            _, nb_ = ctree.query(app, k=6)
            lift = np.maximum(np.median(np.linalg.norm(cloud[nb_] - c, axis=2), axis=1), np.linalg.norm(app - c, axis=1) * 0)   # on the swept hair
            ua = app - c; ra = np.linalg.norm(ua, axis=1); w_ = np.sin(np.pi * tt[:, 0])
            app = c + ua / ra[:, None] * (ra * (1 - w_) + np.maximum(ra, lift) * w_)[:, None]
            own = BW.to_coil(M, app)
            used = float(np.linalg.norm(np.diff(own, axis=0), axis=1).sum())
            left = hair_mm - used
            k_end = min(len(cl), a_s + int(max(left, 0) / 2.0 / 1.12) + 1)        # a helix is longer than its rope (cos of the helix angle)
            ii = np.arange(a_s, k_end)
            rho = r_tw * np.sqrt(rng.uniform(0.02, 1.0)); th0 = rng.uniform(0, 2 * np.pi)
            th = th0 - sgn * 2 * np.pi * TWIST_SIDE_TURNS_PER_M * (ii - a_s) * 0.002
            tw_p = cl[ii] + rho * (np.cos(th)[:, None] * e1[ii] + np.sin(th)[:, None] * e2[ii])
            b = sm(0.0, 25.0, (ii - a_s) * 2.0)[:, None]                          # it joins over 25 mm
            tw_p = cl[ii] * (1 - b) + tw_p * b
            pth = np.vstack([own, tw_p[1:]])
            out[h] = BW.to3d(M, pth[:, 0], pth[:, 1], pth[:, 2]); joined.append(float(d0))
        rep[('L' if sgn > 0 else 'R') + ' ' + pc + ' ' + route] = dict(hairs=round(n_h), twist_width_mm=round(2 * r_tw, 1), on_head_mm=round(L_head, 1), length_mm=round(float(sa[-1]), 1),
                                              helix_deg=round(float(np.degrees(np.arctan(2 * np.pi * r_tw / 1000 * TWIST_SIDE_TURNS_PER_M))), 1),
                                              root_to_twist_mm_p50_p95=[round(float(v), 1) for v in np.percentile(joined, [50, 95])] if joined else None)
    log('side twists: %s' % json.dumps(rep))
    return out, grp, rep


def main():
    a = sys.argv[1:]
    if '--lay10' in a:
        # John, 2026-12-05: lay 10 (commit 94691cf) is the better baseline. Its lay settings, kept with the photo-5 outline:
        # two turns of twist, a 0.15 N clamp a lock, and no tuck of the end under the first lap (lay 12 and 13 added it).
        global TWIST_TURNS
        TWIST_TURNS = 2.0
        LAY.update(clamp_n=0.15, tuck=0.0)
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
    # The side sections stay out of the tie (ghd "twisted low knot": the head in three, only the middle tied; Cut Out + Keep
    # "twist wrap chignon": the sides parted off "from the part down to the ear"). Frame: z up, +y the back of the head,
    # +x her left. They are twisted back over the bun afterwards (side_twists).
    side_all = np.zeros(len(hp), bool)
    if '--sides' in a:
        # partings run from the crown: a section is a sector of root azimuth about the crown, sized by hair count
        yc = float(np.average(hp[:, 0, 1], weights=wh))
        ang = np.degrees(np.arctan2(np.abs(hp[:, 0, 0]), -(hp[:, 0, 1] - yc)))    # 0 at the front centre, 180 at the nape
        o = np.argsort(ang); cw = np.cumsum(wh[o]) / wh.sum()
        a_side = float(ang[o][np.searchsorted(cw, SIDE_SHARE)]); a_half = float(ang[o][np.searchsorted(cw, SIDE_SHARE / 2)])
        side_all = ang < a_side
        piece_side = np.where(ang[side_all] < a_half, 'front', 'rear')
        print('sections: partings at %.1f and %.1f degrees from the front centre; middle %.1f%%, each side piece %.1f%%' % (a_half, a_side, 100 * wh[~side_all].sum() / wh.sum(), 100 * wh[side_all].sum() / wh.sum() / 4), file=sys.stderr)
    hp_side, wh_side, way_side = hp[side_all], wh[side_all], way[side_all]
    hp, wh, way = hp[~side_all], wh[~side_all], way[~side_all]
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
    if '--hands' in a:                                                             # the scripted hands (t1 to t5, rejected)
        secs = []; key = (SC.arr_key(W0['X'], W0['r']), SC.arr_key(Hs), code, SC.src_key(inspect.getsource(wind_section)), SC.src_key(inspect.getsource(heightfield)))
        for q in range(SECTIONS):
            frozen = dict(X=np.vstack([s['X'] for s in secs]) if secs else np.zeros((0, 3)), r=np.concatenate([s['r'] for s in secs]) if secs else np.zeros(0))
            key = (key, q)
            secs.append(SC.cached(cache, 'tie-sec', key, lambda: wind_section(q, W0, frozen, coll, grav, log), keep=8))
    else:
        TW = SC.cached(cache, 'tie-twist', (SC.arr_key(W0['X'], W0['r']), code, SC.src_key(inspect.getsource(twist_rope))), lambda: twist_rope(W0, grav, log), keep=3)
        key = (SC.arr_key(TW['X'], TW['r']), SC.arr_key(Hs), SC.file_key(LR.__file__), repr(sorted(LAY.items())), SC.src_key(inspect.getsource(lay_on_spiral)),
               SC.src_key(inspect.getsource(spiral_path)), SC.src_key(inspect.getsource(heightfield)))
        secs = [SC.cached(cache, 'tie-lay', key, lambda: lay_on_spiral(W0, TW, coll, grav, LAY, log), keep=6)]
    tm['wind_s'] = round(time.time() - t1, 1); t2 = time.time()
    ST = SC.cached(cache, 'tie-settle', (key, SC.src_key(inspect.getsource(settle_all))), lambda: settle_all(W0, secs, coll, grav, log), keep=4)
    tm['settle_s'] = round(time.time() - t2, 1)
    rodw = W0['rod']; idxw = np.arange(len(rodw)) - np.r_[0, np.cumsum(np.bincount(rodw))[:-1]][rodw]
    # the wisps: cheap views and section cuts (contour inspection before any hair render)
    views = (('from behind (down the tie axis)', LB.EX, LB.EY, LB.EZ), ('from her right side', LB.EZ, LB.EY, -LB.EX), ('from above', LB.EX, LB.EZ, -LB.EY))
    secrod = rodw // WISPS
    ex_ = [(ST['X'][p], (255, 255, 255)) for p in ST['pins']]
    LB.draw(ST['X'], ST['r'], rodw, views, os.path.join(out, 'tie-wisps-coded.png'), 'tied chignon, locks colour-coded; pins white', extra=ex_, col_id=secrod if SECTIONS > 1 else rodw)
    LB.draw(ST['X'], ST['r'], rodw, views, os.path.join(out, 'tie-wisps-clay.png'), 'tied chignon, wisps, clay', coded=False)
    wisp_sections(ST['X'], ST['r'], secrod if SECTIONS > 1 else rodw, coll, os.path.join(out, 'tie-wisps-sections.png'), 'tied chignon, section cuts: locks colour-coded, grey line = the head hair')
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
    group = np.array(['middle'] * len(hp)).astype('U12')                           # the bun: one design part; the twists get their own colours
    n_bun = len(paths)
    if len(hp_side):
        tw, tside, rep['side_twists'] = SC.cached(cache, 'tie-twists', (SC.arr_key(hp_side, wh_side), SC.arr_key(ST['X'], ST['r']), hair_mm, TWIST_SIDE_TURNS_PER_M, TWIST_OVER_DEG, TWIST_UNDER_DEG, TWIST_SIDE_PHI, TWIST_LINE_Z, STRANDS, SC.arr_key(piece_side == 'rear'),
                                                                      SC.src_key(inspect.getsource(side_twists))),
                                                  lambda: side_twists(hp_side, wh_side, piece_side, hair_mm, M, ST['X'], ST['r'], coll, G['head_paths'][::3, :135:3].reshape(-1, 3).astype(float), log), keep=3)
        paths += [np.asarray(p, float) for p in tw]
        group = np.r_[group, tside]
    kept = np.where(G['groups'] == 'kept')[0]
    paths += [p.astype(float) for p in G['paths'][kept]]
    group = np.r_[group, np.array(['kept'] * len(kept))]
    hairs = np.r_[wh, wh_side, G['hairs'][kept]]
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
