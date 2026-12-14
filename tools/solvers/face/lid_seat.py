#!/usr/bin/env python3
"""Lid seat: the lids re-laid as a thin shell on the eyeball (John 2026-12-14: "the goal should be a nearly fully
connected eyeball"). EXPERIMENTAL preview solve, read and fitted on the Warden.

The fault it answers (thread "Research how to seat eyes in sockets", sheet /mnt/project-files/eye-seating/): the lid's
edge was a 3 to 6 mm shelf and the lash line stood 3.4 to 6.5 mm off the ball all the way round, with no lid lying on
the ball at all.

    python3 tools/solvers/face/lid_seat.py GEO.json OUT.json [--cache DIR] [--mesh nt|head]

GEO.json is tools/face-creator/dump-geo.cjs's dump (the drawn head `nt`, the old head, the eyeballs; page units,
three.js axes). OUT.json is the table tools/face-creator/apply-lid-seat.py puts in the page: the one-time reading of
each eye (the curves and each lid point's place across the lid), the bounds, and the fitted values. OUT_placed.npz
holds the placed points, for checking the page against this file.

The method (Pinskiy and Miller 2009, "Realistic eye motion using procedural geometric methods", Disney): the lid is
worked in spherical coordinates about the eye's centre and its surface sits at "the sum of the eye ball radius and
thickness of the skin". The paper gives the construction and no numbers; the numbers are below. Nothing is smoothed
after placement: every point is placed by one formula from smooth curves round the ring.

The eyeball is the master. Per eye:
1. the wet line W(theta): where the skin crosses the ball, a fitted periodic curve (kept where it is, so the opening
   and the caruncle do not change), and its outward tangent G(theta);
2. the margin: the skin between the wet line and the lash line becomes a strip MARGIN thick, square to the ball, with
   a rounded front lip (lidLip);
3. the platform: from the lash line the lid's front lies on the ball as a shell, MARGIN thick easing to lidThick, for
   lidShowUp / lidShowLo;
4. the fold: past the platform the skin eases back to the face's own surface over BFS / FOLD_LO / FOLD_SIDE;
5. the slide: lidUp / lidLo move a whole lid along its meridians toward the pupil, riding the cornea (ReA).

Fixed numbers (flag: S sourced, E experimental):
  MARGIN   2.0 mm  S  Entokey, Anatomy of the Eyelids: "the margin of each eyelid is about 2 mm thick"
  BFS      9.4 mm  S  Rajabi 2017 (PMC5533483): crease to brow at mid-pupil 9.40 +/- 3.12 mm; the upper fold is back on
                      the face's own surface lidShowUp + BFS from the lash line
  FOLD_LO 11, FOLD_SIDE 8 mm  E  the skin length over which the lower lid and the outer corner return to the face
  FILM     0.15 mm E  the margin's back edge stands this far off the ball so the two surfaces never coincide (the
                      lid wiper's contact is about 0.1 mm, Knop 2011, PMC3077527)
  NOSE zone        E  untouched from 162 to 205 degrees round the opening (the caruncle and lacus: the lids leave the
                      ball there in life, Gray's), eased in over 125..162 and 205..238
The free parameters, their bounds and sources are in FREE below; the page's lid sliders are exactly these, with the
bounds as their ranges, so no setting leaves them. `fit` finds the values inside the bounds that move the face's
current lid points least (John: fit the parameters to the Warden's eyes, not the model to the shape).

Stages are cached in --cache DIR keyed on the dump, the mesh and this file's text: the reading (ray casts, 3 to 4
minutes) is one stage, the fit and the table (seconds) the other. Check the result with
tools/gauges/face/lid_standoff.py and tools/gauges/face/eye_views.cjs.
"""
import hashlib, json, os, sys, base64
import numpy as np

K = 219 / 8.6      # mm per page unit (the head is 8.6 units, 219 mm, chin to crown)
MARGIN = 2.0      # mm, sourced and fixed (Entokey)
BFS = 9.4      # mm, sourced and fixed (Rajabi 2017)
END_UP, END_LO, END_SIDE = 13.1, 16.0, 12.0      # mm from the lash line to where the region ends on the face's own surface: up, the brow's lower edge (Rajabi 2017: platform 3.71 + crease to brow 9.40 = 13.1; the brow itself is not moved); down and at the side, E
EASE = 0.75      # the share of that length after which the profile eases onto the face's own surface
NOSE = (125.0, 162.0, 205.0, 238.0)
FILM = 0.15      # mm: the margin's back edge stands this far off the ball, so the two surfaces never lie in one another (E)
# The free parameters: name: (start, low bound, high bound, what it is and where the bounds come from). The page's lid
# controls are these, with these ranges, so no setting can leave the bounds.
FREE = dict(
    lidShowUp=(3.71, 2.07, 5.35, 'upper lid platform, lash line to the fold\'s edge, mm: Rajabi 2017 3.71 +/- 1.64 (1 sd)'),
    lidShowLo=(4.0, 4.0, 5.1, 'lower lid lying on the ball, mm: the lower plate, 4 mm (Entokey) to 5.1 mm (Kakizaki, PMC4536062)'),
    lidThick=(1.84, 1.5, 2.5, 'lid thickness at the crease, mm: skin and orbicularis 0.57 + aponeurosis 0.39 + Mueller and conjunctiva 0.88 = 1.84 (ultrasound biomicroscopy, PubMed 26914446); range experimental'),
    foldThick=(2.0, 1.14, 3.0, 'thickness of the fold of skin that hangs over the crease, mm: at least the skin and orbicularis doubled, 2 x 0.57 (PubMed 26914446); the fat in it and the upper end experimental'),
    hollowUp=(1.0, 0.0, 6.0, 'hollow under the brow, mm behind the straight line from the fold to the brow: up to the crease tuck\'s own depth, 6.2 mm on this face (derived); the eyeball and lid under it stop it sooner. No published depth: experimental'),
    hollowLo=(0.5, 0.0, 3.0, 'hollow under the lower lid, mm behind the straight line from the lid to the cheek: experimental; check: the under-eye 3 mm behind the cornea (Yaremchuk)'),
    lidLip=(0.6, 0.3, 1.0, 'radius of the margin\'s rounded front lip, mm: under half the margin; experimental'),
    mrd1=(4.0, 3.2, 4.8, 'upper lid edge above the pupil centre, mm: MRD1 4.0 +/- 0.8 (eye-shape.md, Rana 2023, Vaca 2021)'),
    mrd2=(5.4, 4.4, 6.4, 'lower lid edge below the pupil centre, mm: MRD2 5.4 +/- 1.0'),
    openW=(26.7, 24.9, 28.5, 'eye opening, corner to corner, mm: 26.7 +/- 1.8, women at 25 (van den Bosch 1999)'),
    enIn=(15.2, 13.9, 16.5, 'inner corner in from the pupil centre, mm: half of (eye spacing 61.1 less inner corner to inner corner 30.7 +/- 2.6, PMC9029890)'),
    enDown=(3.7, 2.6, 4.8, 'inner corner below the pupil centre, mm: 3.7 +/- 1.1 (van den Bosch 1999)'),
    exUp=(1.9, 0.5, 3.3, 'outer corner above the inner corner, mm: 1.9 +/- 1.4 (van den Bosch 1999)'),
    peakUp=(-0.35, -0.8, 2.7, 'upper lid peak across from the pupil, mm (temporal +): -0.35 +/- 0.45, European adults (Br J Ophthalmol 2023 107:6, Bezier curves; sign not stated, so read as over the pupil); women of an Asian population 1.67 +/- 1.02 temporal (PMC12132956), the upper bound'),
    lowLo=(1.0, 0.0, 2.5, 'lower lid lowest point across from the pupil, mm (temporal +): slightly temporal of the pupil, at the inferior limbus (PMC5330800, no number given): 1.0 experimental'))
MRD1, MRD2 = (4.0, 0.8), (5.4, 1.0)
SLIDE = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0])      # mm of arc out from the wet line at which the ball's radius is tabled (a lid slid toward the pupil rides up the cornea)
REACH = 40.0      # mm round the ball that is read
Q = 1e-5      # page units per int16 step


def outline(pr):
    """the eye opening's outline seen from the front, about the pupil centre (x toward the ear, y up, mm), as a table
    (angle in degrees, rising; distance from the centre). Each lid's edge rises off the corner line by a cubic that is
    zero at both corners, h = (1 - s^2)(A + B s) in s = -1 (inner) .. 1 (outer): through MRD1 over the pupil (MRD2
    under it) with its extreme where the front view puts it, peakUp (lowLo) across from the pupil. B = 0 is the old
    parabola between the corners (Malbouisson 2000), whose extreme fell at the corners' midpoint, 1 mm nasal of the
    pupil for the upper lid and 3.9 mm nasal for the lower, where the measured lids have it over the pupil and just
    temporal of it (lid contour gauge, tools/gauges/face/lid_contour_gauge.py). Cubic Bezier lids: Br J Ophthalmol
    2023 107:6; PMC12132956."""
    xen, yen = -pr['enIn'], -pr['enDown']; xex, yex = xen + pr['openW'], yen + pr['exUp']; xm, hw = 0.5 * (xen + xex), 0.5 * pr['openW']; s0 = -xm / hw
    yl = lambda q: yen + (yex - yen) * 0.5 * (q + 1); g = 0.5 * (yex - yen)      # (the corner line, and its slope per unit s)

    def lid(target, top, xp):
        # unknowns A, B: h(s0) = target off the corner line; d/ds (line + sign h) = 0 at sp
        sp = (xp - xm) / hw; sg = 1.0 if top else -1.0
        M = np.array([[1 - s0 * s0, (1 - s0 * s0) * s0], [-2 * sp, 1 - 3 * sp * sp]]); rhs = np.array([target, -sg * g])
        A, B = np.linalg.solve(M, rhs); return lambda q: (1 - q * q) * (A + B * q)
    hu = lid(pr['mrd1'] - yl(s0), True, pr.get('peakUp', xm)); hl = lid(pr['mrd2'] + yl(s0), False, pr.get('lowLo', xm))
    su, sl = np.linspace(1, -1, 65), np.linspace(-1, 1, 65)[1:]
    x = np.r_[xm + hw * su, xm + hw * sl]; y = np.r_[yl(su) + hu(su), yl(sl) - hl(sl)]
    return np.degrees(np.unwrap(np.arctan2(y, x))), np.hypot(x, y)


def sm(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1); return t * t * t * (t * (t * 6 - 15) + 10)


def fit_ball(E):
    from scipy.optimize import least_squares
    apex = E[np.argmax(E[:, 2])]; m = np.hypot(E[:, 0] - apex[0], E[:, 1] - apex[1]) > 7.5
    p = least_squares(lambda p: np.linalg.norm(E[m] - p[:3], axis=1) - p[3], [apex[0], apex[1], apex[2] - 12, 12]).x
    return p[:3], p[3]


def ball_radius(E, EF, c, D):
    """the eyeball's radius along each direction D from its centre (the cornea's bulge included)"""
    import trimesh
    m = trimesh.Trimesh(E, EF, process=False); R = np.zeros(len(D))
    for a in range(0, len(D), 4000):
        loc, ri, _ = m.ray.intersects_location(np.repeat(c[None], len(D[a:a + 4000]), 0), D[a:a + 4000], multiple_hits=True)
        np.maximum.at(R, ri + a, np.linalg.norm(loc - c, axis=1))
    return R


def cast(mesh, c, D, last=True):
    """the skin's radius along each direction from the ball's centre: the outermost crossing (0 where there is none)"""
    R = np.zeros(len(D))
    for a in range(0, len(D), 4000):
        loc, ri, _ = mesh.ray.intersects_location(np.repeat(c[None], len(D[a:a + 4000]), 0), D[a:a + 4000], multiple_hits=True)
        np.maximum.at(R, ri + a, np.linalg.norm(loc - c, axis=1))
    return R


def ring_fit(th, val, TH, sig):
    """a value known at scattered ring angles as a smooth periodic function of the ring angle (kernel fit, sig degrees)"""
    w = np.exp(-0.5 * (((TH[:, None] - th[None] + 180) % 360 - 180) / sig) ** 2); return (w * val).sum(1) / np.maximum(w.sum(1), 1e-12)


def solve_eye(V, F, N, E, EF, side, log=print):
    """V, F: the head in mm (three.js axes: x across, y up, z front). Returns (index, new positions).

    One smooth map of space in the eyeball's own coordinates, with no step that reads the mesh's triangles for a
    decision (round 1 found the lash line vertex by vertex from the normals and the edge came out serrated; John
    2026-12-14: "dont fair, solve the coupling properly"). The lid's section before, at ring angle th, is the wet
    point W(th) on the ball, the shelf out to the lash point L(th), then the lid's front. W, L and the front's
    direction are curves fitted round the ring; a skin point's place is (th, s): s its distance from L, negative on
    the shelf. Its new place is a formula in (th, s), so a smooth skin stays smooth and the edges are the curves."""
    import trimesh
    c, r = fit_ball(E)
    loc = np.nonzero(np.linalg.norm(V - c, axis=1) < REACH)[0]; g2l = -np.ones(len(V), int); g2l[loc] = np.arange(len(loc))
    P = V[loc]; d = P - c; rho = np.linalg.norm(d, axis=1); U = d / rho[:, None]
    Re = ball_radius(E, EF, c, U); Re[Re == 0] = r; out = rho >= Re
    f = F[(g2l[F] >= 0).all(1)]; skin = trimesh.Trimesh(P, g2l[f], process=False)
    f = g2l[f]; e = np.unique(np.sort(np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], 1), axis=0)
    # the wet line: where the skin crosses the ball, as a curve round the ring
    j = e[out[e[:, 0]] != out[e[:, 1]]]; a, b = np.where(out[j[:, 0]], j[:, 1], j[:, 0]), np.where(out[j[:, 0]], j[:, 0], j[:, 1])
    ha, hb = rho[a] - Re[a], rho[b] - Re[b]; s = ha / (ha - hb); Wu = P[a] + s[:, None] * (P[b] - P[a]) - c; Wu /= np.linalg.norm(Wu, axis=1)[:, None]
    a0 = Wu.mean(0); a0 /= np.linalg.norm(a0); ex = np.array([side, 0, 0.]); ex -= ex @ a0 * a0; ex /= np.linalg.norm(ex); ey = np.cross(a0, ex)
    if ey[1] < 0: ey = -ey
    th = np.degrees(np.arctan2(Wu @ ey, Wu @ ex)) % 360; ph = np.degrees(np.arccos(np.clip(Wu @ a0, -1, 1)))
    TH = np.arange(0, 360, 0.5); nT = len(TH); PH = ring_fit(th, ph, TH, 2.0); t_, p_ = np.radians(TH), np.radians(PH)
    W = np.cos(p_)[:, None] * a0 + np.sin(p_)[:, None] * (np.cos(t_)[:, None] * ex + np.sin(t_)[:, None] * ey)
    tau = np.roll(W, -1, 0) - np.roll(W, 1, 0); G = np.cross(tau, W); G /= np.linalg.norm(G, axis=1)[:, None]
    G *= np.sign((G * (W - a0)).sum(1))[:, None]      # (on the ball, square to the wet line, away from the opening)
    ReW = ball_radius(E, EF, c, W); ReW[ReW == 0] = r
    # the lash line: along each meridian square to the wet line, the first place the lid stands over the ball, seen
    # from the ball's centre (the shelf overhangs the wet line, so it lies inside it), and the lid's front beyond it
    A = np.arange(-5.0, 4.0, 0.1); ang = A / r
    Dq = (np.cos(ang)[None, :, None] * W[:, None, :] + np.sin(ang)[None, :, None] * G[:, None, :]).reshape(-1, 3)
    Hq = (cast(skin, c, Dq) - r).reshape(nT, len(A)); lid = Hq > 0.3
    k0 = np.argmax(lid, 1); has = lid.any(1) & (k0 > 0); kk = np.clip(k0 + 2, 0, len(A) - 1)      # (two steps in from the edge: a ray that grazes the lip reads low)
    aL = A[k0]; hL = Hq[np.arange(nT), kk]; k1 = np.clip(k0 + 12, 0, len(A) - 1); h1 = Hq[np.arange(nT), k1]      # (the front 1.2 mm of arc on)
    good = has & (hL < 12) & (h1 > 0.05) & (h1 < 20)      # (beside the nose the skin runs onto the ball with no shelf: a lash line that is barely off the ball is still that meridian's own reading)
    fit = lambda v, sg=5.0: ring_fit(TH[good], v[good], TH, sg)
    AL, HL, H1 = fit(aL), fit(hL), fit(h1)
    q = lambda arc: np.cos(arc / r)[:, None] * W + np.sin(arc / r)[:, None] * G
    Wp = c + W * ReW[:, None]; Lp = c + q(AL) * (r + HL)[:, None]; F1 = c + q(AL + 1.2) * (r + H1)[:, None]
    FD = F1 - Lp; FD /= np.linalg.norm(FD, axis=1)[:, None]; depth = np.linalg.norm(Lp - Wp, axis=1)
    log('eye %+d: centre %s, radius %.2f mm; wet line %.0f to %.0f deg from the axis; lash line %d of %d meridians read, %.1f to %.1f mm off the ball (p50 %.1f), shelf %.1f to %.1f mm deep'
        % (side, np.round(c, 1), r, PH.min(), PH.max(), good.sum(), nT, HL.min(), HL.max(), np.median(HL), depth.min(), depth.max()))
    # every skin point's ring angle: the nearest wet-line direction, between the samples
    i0 = np.zeros(len(P), int)
    for k in range(0, len(P), 4000): i0[k:k + 4000] = np.argmax(U[k:k + 4000] @ W.T, 1)
    dm, d0, dp = (U * W[(i0 - 1) % nT]).sum(1), (U * W[i0]).sum(1), (U * W[(i0 + 1) % nT]).sum(1)
    den = dm - 2 * d0 + dp; fx = np.where(np.abs(den) > 1e-12, 0.5 * (dm - dp) / np.where(np.abs(den) > 1e-12, den, 1), 0).clip(-0.5, 0.5)
    ia = np.where(fx < 0, (i0 - 1) % nT, i0); ib = (ia + 1) % nT; w = np.where(fx < 0, 1 + fx, fx)[:, None]
    lerp = lambda T: T[ia] * (1 - w if T.ndim > 1 else 1 - w[:, 0]) + T[ib] * (w if T.ndim > 1 else w[:, 0])
    unit = lambda X: X / np.linalg.norm(X, axis=1)[:, None]
    thf = (TH[ia] + 0.5 * w[:, 0]) % 360; Wf, Gf, FDf = unit(lerp(W)), unit(lerp(G)), unit(lerp(FD)); Rf, Wpf, Lpf, dpf = lerp(ReW), lerp(Wp), lerp(Lp), lerp(depth)
    # the point's place across the lid: on the shelf (its share f of the way from the wet line to the lash line) or
    # on the front (its distance t from the lash line), by which of the two it lies nearer
    sd = Lpf - Wpf; sl = np.maximum((sd * sd).sum(1), 1e-9); fsh = (((P - Wpf) * sd).sum(1) / sl).clip(0, 1); dsh = np.linalg.norm(P - (Wpf + fsh[:, None] * sd), axis=1)
    tf = np.maximum(((P - Lpf) * FDf).sum(1), 0); dfr = np.linalg.norm(P - (Lpf + tf[:, None] * FDf), axis=1)
    onshelf = (dsh < dfr) & (dsh < 2.5); t = np.linalg.norm(P - Lpf, axis=1)      # (the front curves away from its first direction, so far points can lie nearer the shelf's line: they are front all the same)
    # where the region ends on the face's own surface: per ring angle, the surface's point and direction at the end
    # distance from the lash line, in the meridian's own plane (along W, along G), by a local line fit to the skin's
    # points there (3 degrees round the ring, 1 mm along the surface). No rays: the old shelf overhangs the centre
    upT = np.sin(t_); wuT = sm(-0.35, 0.35, upT); endT = END_SIDE + (END_LO + (END_UP - END_LO) * wuT - END_SIDE) * np.abs(upT)
    fr = np.nonzero(out & ~onshelf & (t < END_LO + 4))[0]; dF, tF, thF = d[fr], t[fr], thf[fr]; Ee = np.zeros((nT, 4))
    for i in range(nT):
        dth = (thF - TH[i] + 180) % 360 - 180; m = np.abs(dth) < 9; x = tF[m] - endT[i]; wg = np.exp(-0.5 * (dth[m] / 3.0) ** 2 - 0.5 * x * x)
        pq = np.c_[dF[m] @ W[i], dF[m] @ G[i]]; sw = wg.sum(); xm = (wg * x).sum() / sw; pm = (wg[:, None] * pq).sum(0) / sw
        bsl = (wg[:, None] * (x - xm)[:, None] * (pq - pm)).sum(0) / max((wg * (x - xm) ** 2).sum(), 1e-9)
        Ee[i] = np.r_[pm - bsl * xm, bsl / np.linalg.norm(bsl)]
    sP = t; Et = Ee[:, 2:]; Ee = Ee[:, :2]
    ReA = np.stack([ball_radius(E, EF, c, q(np.full(nT, x))) for x in SLIDE], 1); ReA[ReA == 0] = r
    yW = W[:, 1] * ReW; xW = np.abs(W[:, 0] * ReW); ku = np.where((TH > 20) & (TH < 160), xW, 1e9).argmin(); kl = np.where((TH > 200) & (TH < 340), xW, 1e9).argmin()
    mrd1, mrd2 = yW[ku], -yW[kl]      # (the lids' heights over and under the ball's centre, on its own vertical)
    near = out & (onshelf | (sP < lerp(endT)))
    log('   MRD1 %.2f, MRD2 %.2f mm; %d points in the lids' % (mrd1, mrd2, near.sum()))
    return dict(side=side, c=c, r=r, W=W, G=G, ReA=ReA, idx=loc[near], P=P[near], ia=ia[near], w=w[near, 0], onshelf=onshelf[near], fsh=fsh[near], dsh=dsh[near], t=sP[near], E=np.c_[Ee, Et], mrd1=mrd1, mrd2=mrd2)


def place(an, pr):
    """the region's points where the model puts them, for the free parameters pr (the page's lidSeatAdd is this, line for line).

    Each meridian's section is one path in the meridian's plane, from the wet line out: up the margin, round the lip,
    along the lid on the eyeball's shell to the crease, round the fold that hangs over the crease (a roll that
    overhangs the platform), then one curve through the hollow to the face's own surface at the rim. A point keeps its
    share of the way along that path."""
    c, r, W, G, ReA, P, E = an['c'], an['r'], an['W'], an['G'], an['ReA'], an['P'], an['E']; nT = len(W); ia = an['ia']; ib = (ia + 1) % nT; w = an['w'][:, None]
    unit = lambda X: X / np.linalg.norm(X, axis=1)[:, None]
    thf = (ia * (360.0 / nT) + (360.0 / nT) * w[:, 0]) % 360; Wf, Gf = unit(W[ia] * (1 - w) + W[ib] * w), unit(G[ia] * (1 - w) + G[ib] * w)
    up = np.sin(np.radians(thf)); tip = sm(0, 20, np.minimum(np.abs((thf + 180) % 360 - 180), np.abs(thf - 180)))      # (0 at the canthus tips)
    wu = sm(-0.35, 0.35, up)      # (upper lid 1, lower lid 0, eased through the corners so nothing switches on a line)
    show = (pr['lidShowLo'] + (pr['lidShowUp'] - pr['lidShowLo']) * wu) * (0.4 + 0.6 * tip)
    send = END_SIDE + (END_LO + (END_UP - END_LO) * wu - END_SIDE) * np.abs(up)
    wn = 1.0      # (the whole ring is placed: the nose side has its own reading and the opening's outline runs through the inner corner)
    # the lids slid on the ball: the wet line moved along its own meridian, toward the pupil for a positive slide
    # the opening's outline: each meridian's wet point is slid along the ball to where the outline crosses it, seen
    # from the front about the pupil centre. Past the ball's edge the slide carries on round the ball
    oa, orh = outline(pr); thz = np.degrees(np.arctan2(Wf[:, 1], an['side'] * Wf[:, 0])); rT = np.interp((thz - oa[0]) % 360 + oa[0], oa, orh)
    dl = r * (np.arccos(np.clip(Wf[:, 2], -1, 1)) - np.arcsin(np.minimum(rT / r, 1)) - np.maximum(rT - r, 0) / r); cd, sd = np.cos(dl / r), np.sin(dl / r)
    W2, G2 = cd[:, None] * Wf - sd[:, None] * Gf, sd[:, None] * Wf + cd[:, None] * Gf
    fs = np.clip((-dl - SLIDE[0]) / (SLIDE[1] - SLIDE[0]), 0, len(SLIDE) - 1 - 1e-6); js = fs.astype(int); ws = fs - js
    Ra = lambda i: ReA[i, js] * (1 - ws) + ReA[i, js + 1] * ws
    Rf = Ra(ia) * (1 - w[:, 0]) + Ra(ib) * w[:, 0]
    LIP = pr['lidLip']; half = 0.25 * np.pi * LIP; Lm = MARGIN - FILM - LIP + half; tL = pr['lidThick']
    nz = 1 - sm(NOSE[0] - 30, NOSE[0], thf) * (1 - sm(NOSE[3], NOSE[3] + 30, thf))      # (the fold and the hollows run out toward the nose before the untouched zone's ease begins: a roll faded by blending positions crumples)
    rf = np.maximum(0.5 * pr['foldThick'] * wu * tip * nz, 1e-4)      # (the fold's roll: none on the lower lid or at the corners)
    A1 = np.maximum(show + rf, LIP + 0.2); sg1 = A1 - LIP + half      # (the platform runs under the roll to the crease)
    # the roll's top, where the fold's front starts, and the region's end on the face, both in the slid meridian's plane
    bT = A1 / (r + MARGIN); RT = r + (Rf - r) * np.exp(-A1 / 1.5) + tL + 2 * rf; Tp, Tq = RT * np.cos(bT), RT * np.sin(bT); tTp, tTq = -np.sin(bT), np.cos(bT)
    El = E[ia] * (1 - w) + E[ib] * w; Ep, Eq = El[:, 0] * cd - El[:, 1] * sd, El[:, 0] * sd + El[:, 1] * cd; tEp, tEq = El[:, 2] * cd - El[:, 3] * sd, El[:, 2] * sd + El[:, 3] * cd
    chp, chq = Ep - Tp, Eq - Tq; Lc = np.hypot(chp, chq); a0 = W.mean(0); a0 /= np.linalg.norm(a0); ap, aq = W2 @ a0, G2 @ a0; dt = (ap * chp + aq * chq) / Lc; np_, nq = -(ap - dt * chp / Lc), -(aq - dt * chq / Lc)      # (the hollow goes into the orbit: the eye's axis reversed, less its part along the line. It is not a unit vector: where the line runs along the axis there is no hollow to make, and nothing flips)
    D = (pr['hollowLo'] + (pr['hollowUp'] - pr['hollowLo']) * wu) * (0.4 + 0.6 * tip) * nz / 0.75
    B1p, B1q = Tp + 0.2 * Lc * tTp + np_ * D, Tq + 0.2 * Lc * tTq + nq * D; B2p, B2q = Ep - 0.35 * Lc * tEp + np_ * D, Eq - 0.35 * Lc * tEq + nq * D
    L3 = 0.5 * (Lc + np.hypot(B1p - Tp, B1q - Tq) + np.hypot(B2p - B1p, B2q - B1q) + np.hypot(Ep - B2p, Eq - B2q)); Lt = sg1 + np.pi * rf + L3
    onshelf, s0 = an['onshelf'], an['t']; sg = np.where(onshelf, -(1 - an['fsh']) * Lm, s0 * Lt / send); act = np.where(onshelf, True, s0 < send)
    # 1: margin, lip and platform on the shell; 2: the roll; both as (arc along the shell, height over the ball)
    s1 = np.minimum(sg, sg1); phi = np.clip(s1 / LIP + 0.25 * np.pi, 0, 0.5 * np.pi)
    arc = LIP * (1 - np.cos(phi)) + np.maximum(s1 - half, 0); hgt = MARGIN - LIP + LIP * np.sin(phi) + np.minimum(s1 + half, 0)
    hgt = np.maximum(hgt + (tL - MARGIN) * np.clip(arc / show, 0, 1), FILM)
    psi = np.clip((sg - sg1) / rf, 0, np.pi); arc = arc - rf * np.sin(psi); hgt = hgt + rf * (1 - np.cos(psi))
    rad = r + (Rf - r) * np.exp(-arc / 1.5) + hgt; be = arc / (r + MARGIN); p, q = rad * np.cos(be), rad * np.sin(be)
    # 3: the fold's front, the hollow and the rim: one curve from the roll's top to the face's own surface. The eyeball
    # with the lid on it bounds the hollow: the curve cannot come nearer the centre than the ball plus the lid
    u = np.clip((sg - sg1 - np.pi * rf) / L3, 0, 1); v = 1 - u
    cp = v ** 3 * Tp + 3 * v * v * u * B1p + 3 * v * u * u * B2p + u ** 3 * Ep; cq = v ** 3 * Tq + 3 * v * v * u * B1q + 3 * v * u * u * B2q + u ** 3 * Eq
    cr = np.hypot(cp, cq); rm = r + tL; k = (0.5 * (cr + rm + np.sqrt((cr - rm) ** 2 + 0.25)) - 0.25 * np.exp(-np.maximum(cr - rm, 0))) / cr      # (a soft floor that fades out away from the ball)
    on3 = sg > sg1 + np.pi * rf; p, q = np.where(on3, cp * k, p), np.where(on3, cq * k, q)
    bn = np.cross(Wf, Gf); off = np.where(onshelf, 0.0, ((P - c) * bn).sum(1))      # (a front point keeps its distance out of its meridian's plane: far from the lid the nearest wet-line direction is not the point's own plane)
    X = c + p[:, None] * W2 + q[:, None] * G2 + off[:, None] * bn
    bl = np.where(onshelf, sm(1.5, 2.5, an['dsh']), sm(EASE, 1.0, s0 / send))      # (shelf: a point far off its line is not margin skin; front: onto the face's own surface at the end)
    X = X + (P - X) * bl[:, None]
    return P + (X - P) * (wn * act)[:, None]


def bounds(an):
    """the free parameters' bounds"""
    return {k: (v[1], v[2]) for k, v in FREE.items()}


def sourced(ans, log=print):
    """the free parameters at their sources' central values; the lid slides put MRD1 and MRD2 on their means"""
    B = bounds(ans[0]); pr = {k: float(np.clip(v[0], *B[k])) for k, v in FREE.items()}
    for k in pr: log('   %-10s %6.2f   (bounds %.2f to %.2f)  %s' % (k, pr[k], B[k][0], B[k][1], FREE[k][3]))
    return pr, B


def fit(ans, log=print):
    """the free parameters nearest the eyes as they are: the least mean squared move of the lids' points, inside the bounds"""
    from scipy.optimize import minimize
    B = bounds(ans[0]); keys = list(FREE); x0 = np.array([np.clip(FREE[k][0], *B[k]) for k in keys])
    cost = lambda x: sum(((place(a, dict(zip(keys, x))) - a['P']) ** 2).sum() for a in ans) / sum(len(a['P']) for a in ans)
    res = minimize(cost, x0, bounds=[B[k] for k in keys], method='L-BFGS-B')
    pr = dict(zip(keys, [float(v) for v in res.x]))
    log('fit: rms move %.3f mm at the start values, %.3f mm fitted' % (cost(x0) ** 0.5, res.fun ** 0.5))
    for k in keys: log('   %-10s %6.2f   (bounds %.2f to %.2f)%s  %s' % (k, pr[k], B[k][0], B[k][1], '  AT A BOUND' if min(abs(pr[k] - B[k][0]), abs(pr[k] - B[k][1])) < 1e-3 else '', FREE[k][3]))
    return pr, B


def normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V)
    for i in range(3): np.add.at(N, F[:, i], n)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]


def b64(a, t): return base64.b64encode(np.ascontiguousarray(a, t).tobytes()).decode()


def main(geo, out, cache=None, mesh='nt', do_fit=False):
    src = open(__file__, 'rb').read(); src = src[src.index(b'\nK = '):src.index(b'\ndef place(')]      # (the reading's own code: a change to the placement does not read the face again)
    key = hashlib.sha1(open(geo, 'rb').read() + src + mesh.encode()).hexdigest()[:16]
    cf = cache and os.path.join(cache, 'lid_read_%s.npz' % key)
    if cf and os.path.exists(cf):
        z = np.load(cf, allow_pickle=True); ans = list(z['ans']); print('reading: cached', cf)
    else:
        d = json.load(open(geo)); V = np.array(d[mesh]['v'], float).reshape(-1, 3) * K; F = np.array(d[mesh]['f']).reshape(-1, 3); ans = []
        for ey in d['eyes']:
            E = np.array(ey['v'], float).reshape(-1, 3) * K; EF = np.array(ey['f']).reshape(-1, 3)
            ans.append(solve_eye(V, F, None, E, EF, 1 if E[:, 0].mean() > 0 else -1))
        if cf: os.makedirs(cache, exist_ok=True); np.savez(cf, ans=np.array(ans, dtype=object))
        nV = len(V)
    nV = len(json.load(open(geo))[mesh]['v']) // 3
    pr, B = fit(ans) if do_fit else sourced(ans)
    eyes = [dict(side=int(a['side']), c=[float(v) for v in a['c']], r=float(a['r']), nT=len(a['W']), count=len(a['idx']), W=b64(a['W'], '<f4'), G=b64(a['G'], '<f4'), ReA=b64(a['ReA'], '<f4'),
                 idx=b64(a['idx'], '<u4'), P=b64(a['P'], '<f4'), ia=b64(a['ia'], '<u2'), w=b64(a['w'], '<f4'), onshelf=b64(a['onshelf'], 'u1'), fsh=b64(a['fsh'], '<f4'), dsh=b64(a['dsh'], '<f4'), t=b64(a['t'], '<f4'), E=b64(a['E'], '<f4'),
                 mrd1=float(a['mrd1']), mrd2=float(a['mrd2'])) for a in ans]
    json.dump(dict(key=key, mesh=mesh, n=nV, mm=K, fit=pr, bounds={k: [float(B[k][0]), float(B[k][1])] for k in B}, notes={k: FREE[k][3] for k in FREE},
                   const=dict(MARGIN=MARGIN, END_UP=END_UP, END_LO=END_LO, END_SIDE=END_SIDE, EASE=EASE, NOSE=NOSE, FILM=FILM, SLIDE=[float(v) for v in SLIDE]), eyes=eyes), open(out, 'w'))
    new = np.concatenate([place(a, pr) for a in ans]); idx = np.concatenate([a['idx'] for a in ans])
    np.savez(os.path.splitext(out)[0] + '_placed.npz', idx=idx, new=new)
    print('wrote', out, len(idx), 'points')


if __name__ == '__main__':
    a = sys.argv[1:]; cache = a[a.index('--cache') + 1] if '--cache' in a else None
    main(a[0], a[1], cache, a[a.index('--mesh') + 1] if '--mesh' in a else 'nt', '--fit' in a)
