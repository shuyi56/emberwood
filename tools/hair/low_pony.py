"""A simple low ponytail from the standard hair profile (John 2026-12-13: "begin a thread on pulling back hair and how
to do it on blender, use the standard hair as the base"; "begin with a simple low ponytail").

    python3 tools/hair/low_pony.py HEAD.json.gz SETTLED.npz GROOM.npz OUT [--quick] [--cache DIR]

HEAD: the Blender hair head as a creator-format head (blender_head.py; the accepted settle's head-blender.json.gz).
SETTLED, GROOM: the accepted standard profile (settled.npz for each guide's root and length, groom.npz for the hair
count). Nothing about the standard hair changes except where it goes: every guide keeps its root, its exit angle and
its length; the brush moves it to the tie.

How a stylist makes it, and the stage that does each step here:

1. Place the tie (stage `tie`). A low ponytail is secured "at the very nape of the neck" (Patrick Wilson, SheerLuxe,
   "How to create a sleek, low ponytail"), and the nape is "the area at the back of the neck below the occipital bone"
   (Milady reference points, as open-exam-prep's cosmetology guides quote them). Measured on our head: the back
   midline profile, the occipital bone's prominence (the most posterior point, opisthocranion) and the nape hairline
   (the lowest midline root). The band's lower edge sits on the nape hairline, so the nape hair goes up into it and
   none is left below the band; its centre is one bundle radius above that.
2. The band's size (stage `tie`). The gathered bundle's radius from packing: r = sqrt(N a / (pi phi)), N the hair count
   (groom.npz total), a one hair's section (80 um shaft, scalp_field.SHAFT_UM), phi the packing in a tight band (0.5,
   tie_funnel.py; Goldstein, Warren & Ball 2012 give 0.95 at a hard clamp, our photo's loose tie read 0.2).
3. Brush every section to the tie with tension (stage `paths`). Under tension a hair lies on the shortest way over the
   head to where it is held, so each guide runs along the great arc from its root to its place on the band, seen from
   the skull's centre and laid on the skin (ponytail recipe, step 3: arcs to one point never cross and never turn
   back, so the rank around the head is kept). Its place on the band keeps its bearing round the tie. Hair from above
   the ear is brushed over the ear's top and down behind it (the ear lanes of the recipe, step 5).
4. The layers (stage `paths`). A hair emerges under the hair already brushed over its root, so at any point the
   hair from further away lies on top: height = the hair that has travelled less than it, by area and packing
   (recipe step 6: the lift is the stack's thickness, flux x one hair's section / packing). Packing rises from loose
   (0.165, groom.py) to the band's over the last 60 mm (recipe, DRAFT). The hair leaves the skin at its own exit
   angle on the standard profile's natural curve h = T(1 - (1 - s/L)^2), L = 2T / tan(exit): pulled-back hair has
   no styled lift (brushed flat, "off base", Zoltan, eHair College lesson 5).
5. Into the band (stage `paths`): a cubic from the scalp line into the bundle's axis, matched in place and direction,
   over the last 34 mm (recipe tie.ring_mm, DRAFT). Outer hair (from further away) at the band's edge, inner hair
   nearer its centre.
6. The tail (stage `paths`): what is left of each hair's length, straight down the bundle's axis; Blender hangs it
   (blender_settle.py --hold, the head held as brushed and the tail settled from the band, which clamps it).

Hair too short to reach the band is reported, not stretched: it is the short front layer a real low ponytail leaves
out. Stages are cached on their own inputs (stage_cache). --quick draws front, side and back only.
"""
import argparse
import inspect
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stage_cache as SC  # noqa: E402

MM = 1 / 219.0                    # HH per mm
SHAFT_MM = 0.080                  # SOURCED: scalp_field.SHAFT_UM, 80 um
PHI_BAND = 0.5                    # DRAFT (tie_funnel.py): packing in a tight elastic band
PHI_LOOSE = 0.165                 # CALIBRATED: groom.py PACKING, combed hair on the head
PHI_RISE_MM = 60.0                # DRAFT (warden-ponytail.yaml root_lift.packing_rise_mm)
RING_MM = 34.0                    # DRAFT (warden-ponytail.yaml tie.ring_mm): the handover into the band
STEP_MM = 2.5                     # standard profile root rule: 2.5 mm along the strand near the root
STACK_RHO_MM = 6.0                # TOOL: the disc the stack is measured in (well over the 4.6 mm guide spacing)
CLEAR_MM = 1.0                    # standard profile: no node within 1 mm of the skin
EAR_CLEAR_MM = 4.0                # DRAFT (standard profile EAR_CLEAR_MM 3 plus 1 for the stack under it)
EAR_LANE_MM = 4.0                 # DRAFT (ponytail recipe ear.lanes_mm 5): spacing of the lanes over the ear
EAR_DRAPE_MM = 12.0               # DRAFT: the lift over the ear is smoothed over this (round 1: 25 mm with a max filter, a shelf)
PART = 'none'                     # STYLE: 'none' slicked straight back; 'centre' the part kept (John's photo, 2026-12-13)
PART_DEG = 35.0                   # DRAFT: with a part, hair at the part is combed this far round the head, down its own side,
                                  # before it turns back (the photo reads 36 deg below the horizontal on top and 62 deg
                                  # above the ear in its own 3/4 camera, to be compared on a same-camera render)
PART_W_DEG = 50.0                 # DRAFT: the move fades with the root's own bearing from the part (order kept: 35/50 < 1)
PART_TURN_MM = 60.0               # DRAFT: the hair turns from the part's comb to the band's over this length
PART_FADE_Y = (0.0, 0.25)         # CREATOR (standard profile PART_BACK, widened): the part's fan fades out behind the crown
EAR = 'over'                      # STYLE: 'over' the ear's top covered; 'behind' tucked behind the ear (Aveda: "tuck the
                                  # front sections behind the ears"), the whole ear showing
EAR_FLOW_FADE_FRONT = 0.3         # DRAFT: in front of the ear (upstream) it fades over this
EAR_FLOW_FADE = 0.8               # DRAFT: the ear's disturbance of the comb fades over this many ear radii beyond it
EVEN = 1.0                        # DRAFT: how far the brush evens the lines round the head by the band (see arc_lines)
EAR_TUCK_MM = 2.0                 # DRAFT: tucked hair's clearance from the ear's attachment
TIE_DROP_MM = 0.0                 # MEASURED for the photo: the tie below the nape hairline (it reads 0.2 head below the
                                  # earlobe along the head's axis, +-0.05: 61 mm below our hairline)
TAIL_MM = None                    # STYLE: None keeps each hair's standard length. A number lengthens the hair for this
                                  # style (John 2026-12-13, decision card): every hair runs this far past the band, a
                                  # one-length tail. The photo's tail is cropped at 0.85 head (186 mm) below the tie
WHORL = 'none'                    # STYLE: 'flow' the crown whorl kept in the pull (John 2026-12-18: "the hair is saying it
                                  # wants a crown whorl"): the comb near the whorl is the flow of the pull past a source
                                  # with a vortex on it (docs/hair/root-patterns-and-guide-compression.md: a whorl is a
                                  # source plus a vortex). 'none': every hair on its meridian, the whorl ignored
WHORL_P = None                    # the whorl's point on the skin (scalp_field.build's, set in main)
PULL = 'fan'                      # 'fan': the meridians of arc_lines (rounds v1 to w2). 'flow': the pull solved as a flow
                                  # of hair (pull_field.py: continuity to the tie, the part a barrier with sources, the
                                  # whorl's vortex carried to the band), the band taken by where each line arrives and
                                  # the tail twisted by the arriving swirl (John 2026-12-18, "the tail has to obey the
                                  # whorl", "rethink tail and pull location")
PULL_BASES = None                 # the flow's scalp lines (set in main, a cached stage)
TWIST_LEN_MM = 45.0               # EXPERIMENTAL: the tail keeps the arriving swirl over about one bending length (groom.py
                                  # 4.5 cm; Goldstein, Warren & Ball 2012), then hangs
WHORL_A_MM = 3.0                  # EXPERIMENTAL: the source's stagnation distance a = m / (2 pi U): the saddle (the "cross")
                                  # sits a in front of the whorl, and the opening behind it is 2 pi a (19 mm) wide, closing
                                  # as the lines converge on the band. Round w1 used a = r / pi (6.4 mm, the whorl's 20 mm
                                  # radius as the half-width): a 40 mm channel ran from the crown to the band with only the
                                  # whorl's own roots in it. A whorl's bare centre is a few mm across
WHORL_SWIRL_DEG = 60.0            # EXPERIMENTAL: the spiral's angle off radial, Gamma / m = tan(angle). scalp_field turns
                                  # the growth 90 deg at the centre, falling to 0 over its radius; 60 keeps a visible spiral
                                  # against the pull. Clockwise seen from outside (Schmidt 2008, 83.9%)
WHORL_FADE_MM = 50.0              # DRAFT: the whorl's disturbance fades (Gaussian) beyond this, as the ear's does
TAIL_TILT = 0.35                  # DRAFT: the tail's first direction, down and this much out along the skin normal
                                  # (Blender's settle decides where it really hangs)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def load(head, settled, groom):
    import gzip
    H = json.load(gzip.open(head))
    P = np.array(H['head']['p'], float).reshape(-1, 3); N = np.array(H['head']['n'], float).reshape(-1, 3)
    ears = [(np.array(e['p'], float).reshape(-1, 3), np.array(e['n'], float).reshape(-1, 3)) for e in H['ears']]
    S = np.load(settled); X = S['X'].astype(float); n = S['n']; st = np.r_[0, np.cumsum(n)]
    G = [X[st[i]:st[i + 1]] for i in range(len(n))]
    total = float(np.load(groom)['total'])
    return P, N, ears, G, total


def stage_tie(P, N, G, total):
    """The skull's centre, and the band: centre, axis, radius, with the landmarks it was placed from."""
    R = np.array([g[0] for g in G])
    top = R[R[:, 2] > 0.6]                                # sphere fit to the scalp above the ears
    A = np.c_[2 * top, np.ones(len(top))]; b = (top ** 2).sum(1)
    c = np.linalg.lstsq(A, b, rcond=None)[0][:3]
    mid = P[(np.abs(P[:, 0]) < 0.012) & (P[:, 1] > 0)]
    zs = np.arange(0.0, 1.0, 0.01)
    back = np.array([mid[np.abs(mid[:, 2] - z) < 0.008][:, 1].max() if (np.abs(mid[:, 2] - z) < 0.008).any() else np.nan
                     for z in zs])
    k_op = int(np.nanargmax(back)); z_op = zs[k_op]
    z_nape_hair = float(R[np.abs(R[:, 0]) < 0.04][:, 2].min())
    r_b = np.sqrt(total * np.pi * (SHAFT_MM / 2) ** 2 / (np.pi * PHI_BAND)) * MM      # HH
    tree = cKDTree(P)
    ok = ~np.isnan(back)
    z_low = z_nape_hair - TIE_DROP_MM * MM
    zc = z_low + r_b
    for _ in range(6):                                    # the band's lowest point on the nape hairline (less the drop)
        yb = np.interp(zc, zs[ok], back[ok])
        _, i = tree.query([0, yb, zc]); n0 = unit(N[i] * [0, 1, 1])
        T0 = np.array([0, yb, zc]); Tc = T0 + n0 * r_b
        zc += z_low + r_b - Tc[2]
    # where the hair leaves the scalp: the band's place with no drop (a dropped tie hangs below the hairline; the hair
    # is still brushed to the nape, then runs down to the tie. Arcs drawn straight to a tie on the neck went over the face)
    zs_ = z_nape_hair + r_b
    for _ in range(6):
        ybs = np.interp(zs_, zs[ok], back[ok])
        _, i = tree.query([0, ybs, zs_]); ns = unit(N[i] * [0, 1, 1])
        T0s = np.array([0, ybs, zs_]); Tcs = T0s + ns * r_b
        zs_ += z_nape_hair + r_b - Tcs[2]
    axis = unit(np.array([0, 0, -1.0]) + TAIL_TILT * n0)
    return dict(c=c, Tc=Tc, T0=T0, T0s=T0s, Tcs=Tcs, n0=n0, axis=axis, r_b=r_b, z_op=float(z_op), y_op=float(back[k_op]),
                z_nape_hair=z_nape_hair, profile=np.c_[zs, back])


def skin_lookup(P, N, c):
    D = unit(P - c); tree = cKDTree(D); rad = np.linalg.norm(P - c, axis=1)

    def at(U):
        d, i = tree.query(unit(U), k=6)
        w = 1 / np.maximum(d, 1e-6); w /= w.sum(1, keepdims=True)
        r = (rad[i] * w).sum(1); nn = unit((N[i] * w[..., None]).sum(1))
        return c + unit(U) * r[:, None], nn
    return at


def slerp_path(a, b, step):
    """Directions along the great arc from a to b (unit vectors), about `step` apart (radians)."""
    ang = np.arccos(np.clip((a * b).sum(), -1, 1)); m = max(int(np.ceil(ang / step)), 1)
    t = np.linspace(0, 1, m + 1)
    if ang < 1e-6:
        return np.repeat(a[None], len(t), 0)
    s = np.sin(ang)
    return (np.sin((1 - t) * ang)[:, None] * a + np.sin(t * ang)[:, None] * b) / s


def ear_depth_fn(ears):
    trees = [(Pe, Ne, cKDTree(Pe)) for Pe, Ne in ears]

    def depth(X):
        out = -np.ones(len(X))
        for Pe, Ne, t in trees:
            d, i = t.query(X); dep = ((Pe[i] - X) * Ne[i]).sum(1)
            out = np.where(d < 15 * MM, np.maximum(out, dep), out)
        return out
    return depth


def stage_paths(P, N, ears, G, total, T, exits):
    c, Tc, ax, r_b = T['c'], T['Tc'], T['axis'], T['r_b']
    at = skin_lookup(P, N, c); depth = ear_depth_fn(ears)
    R = np.array([g[0] for g in G]); Ls = np.array([np.linalg.norm(np.diff(g, axis=0), axis=1).sum() for g in G])
    # each hair's place on the band: its bearing round the axis kept (order), depth by how far it travels (outer = further)
    e1 = unit(np.cross(ax, [1.0, 0, 0])); e2 = np.cross(ax, e1)
    v = R - Tc; bear = np.arctan2(v @ e2, v @ e1)
    far = np.linalg.norm(R - Tc, axis=1); q = (np.argsort(np.argsort(far)) + 0.5) / len(far)
    ringR = r_b * np.sqrt(0.15 + 0.85 * q)
    ring = Tc + ringR[:, None] * (np.cos(bear)[:, None] * e1 + np.sin(bear)[:, None] * e2)
    # the band pushes in on the skin side: the ring point is never closer to the skin than CLEAR (handled by the settle)
    global SKIN_N
    SKIN_N = N
    EARS_P[:] = [e[0] for e in ears]
    if PULL_BASES is not None:
        bases, gl, c2 = PULL_BASES, None, None
    else:
        bases, gl, c2 = arc_lines(P, R, T['T0s'], c, at, depth)
    wps = [(depth(b) > -EAR_CLEAR_MM * MM - 2 * MM).any() or None for b in bases]
    # skin points, arc length so far, and the stack over each
    Sk, Nk, sl = [], [], []
    for i, S in enumerate(bases):
        # the scalp line stops where the handover into the band starts (RING_MM outside the band's radius): every arc
        # ends at the band's skin point, so counting the stack up to it piled all 2,014 guides into one disc (v4's hump)
        far_ = np.linalg.norm(S - T['Tcs'], axis=1) > r_b + RING_MM * MM
        k = len(S) if far_.all() else max(int(np.argmin(far_)), 2)
        S = S[:k]
        _, nn = at(S - c)
        Sk.append(S); Nk.append(nn)
        sl.append(np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))])
    twist = 0.0
    if PULL_BASES is not None:
        # the band takes each hair where its line arrives (the flow's lines never cross, so the order round the band is
        # the flow's), outer by how far it travelled; and the arriving swirl sets the tail's twist
        ends = np.array([S_[-1] for S_ in Sk]); prev = np.array([S_[-2] for S_ in Sk])
        v = ends - Tc; v = v - np.outer(v @ ax, ax); bear = np.arctan2(v @ e2, v @ e1)
        far = np.array([s_[-1] for s_ in sl]); q = (np.argsort(np.argsort(far)) + 0.5) / len(far)
        ringR = r_b * np.sqrt(0.15 + 0.85 * q)
        ring = Tc + ringR[:, None] * (np.cos(bear)[:, None] * e1 + np.sin(bear)[:, None] * e2)
        t_ = unit(ends - prev); e_in = unit(-v); e_tg = np.cross(ax, e_in)
        tana = (t_ * e_tg).sum(1) / np.maximum(np.abs((t_ * e_in).sum(1)), 0.2)
        twist = float(np.mean(tana)) * TWIST_LEN_MM * MM / r_b          # radians over the tail, the bundle turning as one
    hpg = total / len(G); a_hair = np.pi * (SHAFT_MM / 2) ** 2           # mm^2
    allP = np.concatenate(Sk); allS = np.concatenate(sl); allL = np.concatenate([np.full(len(s), s[-1]) for s in sl])
    dseg = STEP_MM
    toend = allL - allS                                                  # mm-free: HH left to the band
    phi = PHI_LOOSE + (PHI_BAND - PHI_LOOSE) * np.clip(1 - (toend + RING_MM * MM) / (PHI_RISE_MM * MM), 0, 1)
    tree = cKDTree(allP); rho = STACK_RHO_MM * MM
    H = np.zeros(len(allP)); Htot = np.zeros(len(allP))
    vol = dseg * hpg * a_hair                                           # mm^3 per neighbour point
    for c0 in range(0, len(allP), 4000):                                # in chunks: the lists near the band are long
        nb = tree.query_ball_point(allP[c0:c0 + 4000], rho)
        for kk, js in enumerate(nb):
            k = c0 + kk; js = np.asarray(js); den = np.pi * STACK_RHO_MM ** 2 * phi[k]
            Htot[k] = len(js) * vol / den
            H[k] = ((allS[js] < allS[k]).sum() + 0.5) * vol / den
    off = np.r_[0, np.cumsum([len(s) for s in Sk])]
    lines, meta = [], []
    for i in range(len(G)):
        S, nn, s = Sk[i], Nk[i], sl[i]
        h = H[off[i]:off[i + 1]] * MM                                    # HH
        Th = max(float(np.median(h[: max(len(h) // 4, 2)])), 0.5 * MM)
        Lr = 2 * Th / np.tan(np.radians(exits[i]))
        f = np.where(s < Lr, 1 - (1 - np.minimum(s / max(Lr, 1e-9), 1)) ** 2, 1.0)
        B = S + nn * (CLEAR_MM * MM + h * f)[:, None]
        # into the band: cut the scalp line RING_MM before the ring point, cubic Hermite to it along the axis
        # the hair leaves the head where a straight span to the band clears the skin (a taut hair bridges the nape's
        # hollow instead of following it): the first point, past a third of the line, whose chord to the band stays
        # CLEAR_MM off the skin. A lowered tie in round 2 left a corner where the scalp line met the drop
        p1 = ring[i]; j = len(B) - 1
        for jj in range(max(len(B) // 3, 1), len(B)):
            qs = B[jj] + np.linspace(0.1, 0.9, 9)[:, None] * (p1 - B[jj])
            sk, _ = at(qs - c)
            if (np.linalg.norm(qs - c, axis=1) >= np.linalg.norm(sk - c, axis=1) + CLEAR_MM * MM).all():
                j = jj; break
        j = max(j, 1)
        p0 = B[j]; t0 = unit(B[j] - B[j - 1])
        Lh = np.linalg.norm(p1 - p0)
        u = np.linspace(0, 1, max(int(Lh / (STEP_MM * MM)), 3) + 1)[1:, None]
        hm = ((2 * u ** 3 - 3 * u ** 2 + 1) * p0 + (u ** 3 - 2 * u ** 2 + u) * Lh * t0 + (-2 * u ** 3 + 3 * u ** 2) * p1
              + (u ** 3 - u ** 2) * Lh * ax)
        head = np.r_[B[:j + 1], hm]
        hl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(head, axis=0), axis=1))]
        rest = Ls[i] - hl[-1] if TAIL_MM is None else TAIL_MM * MM
        if rest <= 0:                                                    # too short: it ends on the way, not held
            k = int(np.searchsorted(hl, Ls[i]))
            lines.append(head[:max(k, 2)]); meta.append(dict(reach=False, hold=hl[min(k, len(hl) - 1)], wp=wps[i] is not None))
            continue
        nt = max(int(rest / (5 * MM)), 1)
        tail = ring[i] + ax * np.linspace(0, rest, nt + 1)[1:, None]
        if twist:
            st_ = np.linspace(0, rest, nt + 1)[1:]
            psi = twist * (1 - np.exp(-st_ / (TWIST_LEN_MM * MM)))
            rr = ring[i] - Tc; a_ = rr @ e1; b_ = rr @ e2
            tail = Tc + ax * st_[:, None] + (a_ * np.cos(psi) - b_ * np.sin(psi))[:, None] * e1 + (a_ * np.sin(psi) + b_ * np.cos(psi))[:, None] * e2
        lines.append(np.r_[head, tail]); meta.append(dict(reach=True, hold=hl[-1], wp=wps[i] is not None))
    return lines, meta, dict(H_top=Htot, pole=gl, c2=c2, twist=twist)


EARS_P = []
SKIN_N = None


def whorl_flow(th, be, w_fan, rad):
    """A line's way past the crown whorl. In a flat chart round the whorl (x along the comb toward the band, y round
    the head; mm), the comb is a uniform stream U and the whorl a source m with a vortex Gamma on it, so the complex
    velocity is dw/dz = U + (m - i Gamma) / (2 pi (z - z_w)) (Milne-Thomson, Theoretical Hydrodynamics: the Rankine
    half-body, with circulation). Streamlines of one field never cross: hair rooted round the whorl leaves it in a
    spiral (its own growth, source plus vortex) and is carried back by the pull, and hair brushed back from the front
    parts round it at the stagnation point a = m / (2 pi U) in front of it, instead of being laid straight over it.
    The disturbance fades beyond WHORL_FADE_MM. The line is re-traced from where it comes within 1.5 fades of the
    whorl to where it has passed it, and runs on its meridian from there."""
    thw, bew = float(w_fan[0][0]), float(w_fan[1][0])
    sb = np.sin(thw)
    a = WHORL_A_MM; m_ = 2 * np.pi * a
    # (the fan's x, y round the whorl as seen from outside is left-handed: y = +beta is the character's left, x back,
    # so the clockwise whorl seen from outside turns counterclockwise in (x, y): Gamma > 0)
    G_ = m_ * np.tan(np.radians(WHORL_SWIRL_DEG))
    X = (th - thw) * rad / MM; Y = (be - bew) * rad * sb / MM
    d = np.hypot(X, Y); R0 = 1.5 * WHORL_FADE_MM
    if d.min() > R0:
        return th, be
    k = int(np.argmax(d <= R0))
    z = complex(X[k], Y[k]); h = STEP_MM * 0.5
    pts = [z]
    for _ in range(4000):
        r = abs(z)
        win = np.exp(-(r / WHORL_FADE_MM) ** 2)
        dw = 1.0 + win * (m_ - 1j * G_) / (2 * np.pi * (z if r > 1e-6 else 1e-6))
        u, v = dw.real, -dw.imag; nv = np.hypot(u, v)
        if nv < 1e-6:                                   # (on the stagnation point: the pull decides)
            u, v, nv = 1.0, 0.0, 1.0
        z = z + h * complex(u, v) / nv
        pts.append(z)
        if z.real > 0 and abs(z) > R0:
            break
        if thw + z.real * MM / rad >= np.pi - 1e-6:
            break
    pts = np.array(pts)
    tn = np.minimum(thw + pts.real * MM / rad, np.pi); bn = bew + pts.imag * MM / (rad * sb)
    if tn[-1] < np.pi - 1e-6:
        m2 = max(int(np.ceil((np.pi - tn[-1]) * rad / (STEP_MM * MM))), 2)
        tail = np.linspace(tn[-1], np.pi, m2 + 1)[1:]
        tn = np.r_[tn, tail]; bn = np.r_[bn, np.full(len(tail), bn[-1])]
    return np.r_[th[:k], tn], np.r_[be[:k], bn]


def arc_lines(P, R, T0, c, at, depth):
    """Brushed back with tension, a hair lies on the shortest way over the head to the band. Each line is the great arc
    from its root to the band round a centre c2 halfway between the band's point on the skin and a pole on the face:
    the pole is then the arcs' one antipode, so every scalp root has a single arc and the arcs fan back from the face
    like meridians and meet only at the band (the recipe's funnel, step 3: arcs to one point never cross and never turn
    back). The pole is the front hairline's centre, so the front hair leaves the hairline square to it. Round the skull
    centre itself the front hairline was antipodal to a nape tie and its arcs went down over the face (v1); geodesic
    streamlines on the mesh merged into trunks (v3). A line that would go through the ear is lifted over it: moved out
    from the skull centre until it clears the ear by EAR_CLEAR_MM, the lift smoothed along the line so it drapes."""
    from scipy.ndimage import gaussian_filter1d
    ear_centres = sorted([e.mean(0) for e in EARS_P], key=lambda e: e[0])
    # the pole: the front hairline's own centre, so each front hair leaves the hairline square to it, as it is
    # brushed straight back (round 1's pole at the glabella, 51 mm below the hairline, fanned the front hair apart and
    # opened a bare line on the midline). The hairline: the front-most root in each 5 degree bearing across the front
    # (from the skull centre, bearings within 70 degrees of straight ahead); its circle fitted on the sphere round c
    # (a plane fit: the circle's axis through c is the pole's direction)
    th = np.degrees(np.arctan2(R[:, 0] - c[0], -(R[:, 1] - c[1])))
    hl = []
    for b0 in np.arange(-70, 70, 5):
        m = (th >= b0) & (th < b0 + 5) & (R[:, 1] < c[1])
        if m.any():
            u = unit(R[m] - c); hl.append(R[m][np.argmin(u[:, 2])])
    hl = np.array(hl); U = unit(hl - c)
    Uc = U - U.mean(0); ax_ = np.linalg.svd(Uc)[2][2]
    if (ax_ @ U.mean(0)) < 0:
        ax_ = -ax_
    gl, _ = at(ax_[None]); gl = gl[0]
    # the fan's coordinates: seen from c2 (halfway between the pole's skin point and the band's), the pole and the
    # band are opposite, theta the angle from the pole, beta the bearing round the pole-band axis (0 the midline over
    # the top). A line of constant beta is a meridian: the straight-back comb. Lines are laid on the skin along rays
    # from c2, so each starts at its own root (v5 and v6 projected from the skull centre: the lines started 3.6 and
    # 11.8 mm off their roots, median)
    c2 = 0.5 * (gl + T0)
    at2 = skin_lookup(P, SKIN_N, c2)
    e3 = unit(T0 - c2); e_up = unit(np.array([0, 0, 1.0]) - e3[2] * e3); e_x = np.cross(e_up, e3)
    if e_x[0] < 0:
        e_x = -e_x
    rad = np.linalg.norm(T0 - c2)

    def fan(u):
        u = unit(u - c2)
        return np.arccos(np.clip(-(u @ e3), -1, 1)), np.arctan2(u @ e_x, u @ e_up)
    # the ears in the fan's plane (behind: John's photo). Near an ear the hair is a flow past an obstacle: the line
    # x, y round the ear (x along the comb, y up toward the top), scaled so the ear's footprint plus EAR_TUCK_MM is the
    # unit circle, and the comb's velocity there is potential flow past a cylinder with circulation,
    # dw/dz = U (1 - 1/z^2) + i 2U / z (Milne-Thomson, Theoretical Hydrodynamics, flow past a circular cylinder with
    # circulation Gamma = -4 pi U a: both stagnation points meet at the bottom, so all the flow goes over the top).
    # Streamlines of one field never cross and never meet at a point, and an affine scale keeps that. The disturbance
    # is faded out beyond the ear (Gaussian, EAR_FLOW_FADE radii) so the comb far from it is the fan's own
    ears_fan = []
    if EAR == 'behind':
        for Pe in EARS_P:
            U_ = unit(Pe - c2); tE = np.arccos(np.clip(-(U_ @ e3), -1, 1)); bE = np.arctan2(U_ @ e_x, U_ @ e_up)
            thE = 0.5 * (tE.min() + tE.max()); beE = 0.5 * (bE.min() + bE.max())
            sb = np.sin(thE); s_up = -np.sign(beE)
            xs = (tE - thE) * rad; ys = (bE - beE) * rad * sb * s_up
            ears_fan.append((thE, beE, sb, s_up, np.abs(xs).max() + EAR_TUCK_MM * MM, np.abs(ys).max() + EAR_TUCK_MM * MM))
    out = []; TB = []
    for r in R:
        u = unit(r - c2)
        th0 = np.arccos(np.clip(-(u @ e3), -1, 1)); be0 = np.arctan2(u @ e_x, u @ e_up)
        m = max(int(np.ceil((np.pi - th0) * rad / (STEP_MM * MM))), 2)
        th = np.linspace(th0, np.pi, m + 1); be = np.full(m + 1, be0)
        if PART == 'centre':
            # the part kept: hair by the part is combed down its own side before it turns back, so its bearing moves
            # out from the midline over the first PART_TURN_MM. The move shrinks with the root's own bearing
            # (PART_DEG exp(-|beta| / PART_W_DEG)), a map that keeps the order round the head, and fades out behind
            # the crown, where the part ends
            t = np.clip((r[1] - PART_FADE_Y[0]) / (PART_FADE_Y[1] - PART_FADE_Y[0]), 0, 1); fade = 1 - t * t * (3 - 2 * t)
            sgn = 1.0 if be0 >= 0 else -1.0
            d = sgn * np.radians(PART_DEG) * np.exp(-abs(be0) / np.radians(PART_W_DEG)) * fade
            q = np.clip((th - th0) * rad / (PART_TURN_MM * MM), 0, 1)
            be = be0 + d * q * q * (3 - 2 * q)
        if ears_fan:
            ear = [e for e in ears_fan if np.sign(e[1]) == np.sign(be0)]
            if ear:
                thE, beE, sb, s_up, ax_e, ay_e = ear[0]
                z0 = complex((th0 - thE) * rad / ax_e, (be0 - beE) * rad * sb * s_up / ay_e)
                if abs(z0) > 1.0:                       # (a root under the ear's footprint keeps the fan's comb)
                    slope = np.gradient(be, th)
                    T_, B_ = [th0], [be0]; tc, bc = th0, be0; h = STEP_MM * MM
                    for _ in range(4 * m):
                        if tc >= np.pi - 1e-6:
                            break
                        sl_ = np.interp(tc, th, slope)
                        dx, dy = 1.0, sl_ * sb * s_up                     # the fan's comb, metres
                        z = complex((tc - thE) * rad / ax_e, (bc - beE) * rad * sb * s_up / ay_e)
                        bx, by = dx / ax_e, dy / ay_e; nb = np.hypot(bx, by); bx, by = bx / nb, by / nb
                        # (in front of the ear the disturbance fades faster: its upwash lifted the temple hair off
                        # the skin in front of the ear and left it thin there, John 2026-12-13 "why is the front bare")
                        fd = EAR_FLOW_FADE if z.real >= 0 else EAR_FLOW_FADE_FRONT
                        win = np.exp(-(max(abs(z) - 1.0, 0.0) / fd) ** 2)
                        dw = -1.0 / z ** 2 + 2j / z
                        ux, uy = bx + win * dw.real, by - win * dw.imag
                        vx, vy = ux * ax_e, uy * ay_e; nv = np.hypot(vx, vy)
                        if nv < 1e-9:
                            break
                        tc = min(tc + h * vx / nv / rad, np.pi)
                        bc = bc + h * vy / nv / (rad * sb * s_up)
                        T_.append(tc); B_.append(bc)
                    th, be = np.array(T_), np.array(B_)
                    if th[-1] < np.pi - 1e-6:
                        th = np.r_[th, np.pi]; be = np.r_[be, be[-1]]
        if WHORL == 'flow' and WHORL_P is not None:
            th, be = whorl_flow(th, be, fan(WHORL_P[None]), rad)
        TB.append((th, be))
    # Brushed even (John 2026-12-13, the hump at the back corner of the head: "not tight enough"). Each line kept its
    # own bearing all the way, so the hair lay where the roots are thick: with the part, 242 lines crossed 15 deg of
    # bearing at +-30 deg (z 0.68) against 155 on the midline and 70 at the sides, and the stack there stood 14 mm
    # (p90; 19 worst) against 7 beside it. A brush under tension leaves no ridge ("keep tension with the brush and your
    # hands", Patrick Wilson; brushing smooth is brushing the bumps sideways into the hollows): behind the ears the
    # lines move round the head, keeping their order (so none cross), toward an even spacing round the band, by
    # EVEN (0: as before; 1: even at the band), eased in along the way from the back of the ear to the band.
    # Round 2 moved the lines earlier (ease out, 1 - (1 - u)^2): the pile left +-30 deg and jammed at +-60 deg, where
    # the ears leave it no room (p90 12.6 mm there, 17.5 worst, against round 1's 10.1 and 14.1). Kept: the smoothstep.
    if EVEN > 0 and len(TB) > 2:
        bf = np.array([b[-1] for _, b in TB])
        rk = np.argsort(np.argsort(bf))
        bt = -np.pi + 2 * np.pi * (rk + 0.5) / len(bf)
        th_s = max([e[0] + e[4] / rad for e in ears_fan], default=0.0)
        for i, (th, be) in enumerate(TB):
            t0_ = max(th[0], th_s)
            u_ = np.clip((th - t0_) / max(np.pi - t0_, 1e-9), 0, 1)
            TB[i] = (th, be + EVEN * (bt[i] - bf[i]) * u_ * u_ * (3 - 2 * u_))
    for r, (th, be) in zip(R, TB):
        dirs = -np.cos(th)[:, None] * e3 + np.sin(th)[:, None] * (np.cos(be)[:, None] * e_up + np.sin(be)[:, None] * e_x)
        S, _ = at2(dirs); S[0] = r
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))]      # evenly STEP_MM along the line
        tt = np.arange(0, sl[-1], STEP_MM * MM)
        S = np.c_[[np.interp(tt, sl, S[:, k]) for k in range(3)]].T
        dep = depth(S)
        if EAR == 'over' and (dep > -EAR_CLEAR_MM * MM).any():
            rr = np.linalg.norm(S - c, axis=1); lift = np.zeros(len(S))
            for _ in range(60):
                Sx = c + unit(S - c) * (rr + lift)[:, None]
                bad = depth(Sx) > -EAR_CLEAR_MM * MM
                if not bad.any():
                    break
                lift[bad] += 1.0 * MM
            # smoothed and cleared again (as standard_profile.over_ear): a drape over the ear, no wider than it, so
            # the hair goes back onto the head behind the ear (round 1's wide lift left a shelf behind the ears)
            k = max(int(EAR_DRAPE_MM / STEP_MM), 1)
            for _ in range(4):
                lift = gaussian_filter1d(lift, k / 2)
                Sx = c + unit(S - c) * (rr + lift)[:, None]
                bad = depth(Sx) > -EAR_CLEAR_MM * MM
                if not bad.any():
                    break
                for _ in range(30):
                    lift[bad] += 1.0 * MM
                    Sx = c + unit(S - c) * (rr + lift)[:, None]
                    bad = depth(Sx) > -EAR_CLEAR_MM * MM
                    if not bad.any():
                        break
            S = c + unit(S - c) * (rr + lift)[:, None]
        out.append(S)
    return out, gl, c2

def gauges(T, lines, meta, ears, P):
    depth = ear_depth_fn(ears)
    reach = np.array([m['reach'] for m in meta]); hold = np.array([m['hold'] for m in meta])
    X = np.concatenate([l[: max(int(np.searchsorted(np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))], m['hold'])), 2)]
                        for l, m in zip(lines, meta)])
    tree = cKDTree(P); d, _ = tree.query(X)
    hh = 219.0
    return dict(
        tie=dict(centre_hh=np.round(T['Tc'], 4).tolist(), radius_mm=round(T['r_b'] * hh, 1),
                 opisthocranion_z_hh=T['z_op'], nape_hairline_z_hh=round(T['z_nape_hair'], 4),
                 tie_below_occiput_mm=round((T['z_op'] - T['Tc'][2]) * hh, 1),
                 tie_above_nape_hairline_mm=round((T['Tc'][2] - T['z_nape_hair']) * hh, 1)),
        guides=len(lines), reach_band=int(reach.sum()), too_short=int((~reach).sum()),
        over_ear=int(sum(m['wp'] for m in meta)),
        held_length_mm=np.round(np.percentile(hold * hh, [10, 50, 90]), 1).tolist(),
        head_part_off_skin_mm=dict(p50=round(float(np.median(d) * hh), 2), p90=round(float(np.percentile(d, 90) * hh), 2),
                                   min=round(float(d.min() * hh), 2)),
        inside_ear_points=int((depth(X) > 0).sum()))


def draw(P, T, lines, meta, out, quick):
    import matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    views = [('front', 0, 2, 1, False), ('side', 1, 2, 0, False), ('back', 0, 2, 1, True)]
    if not quick:
        views.append(('top', 0, 1, 2, False))
    fig, axs = plt.subplots(1, len(views), figsize=(6 * len(views), 7.5))
    rng = np.random.default_rng(1)
    sub = rng.choice(len(lines), min(900, len(lines)), replace=False)
    for axp, (nm, a, b, dep, flip) in zip(axs, views):
        sk = P[::7]
        sgn = -1 if nm == 'front' else 1
        axp.scatter(sk[:, a] * (-1 if flip else 1), sk[:, b], s=0.3, c='#c9c2b8')
        for i in sub:
            l = lines[i]; m = meta[i]
            hl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]
            k = int(np.searchsorted(hl, m['hold']))
            col = '#2a6fdb' if m['reach'] and not m['wp'] else ('#e08a00' if m['wp'] else '#d6246e')
            if nm in ('front', 'back'):
                vis = (l[:, 1] * sgn) > -0.02 if nm == 'back' else l[:, 1] < 0.1
            else:
                vis = l[:, 0] > -0.05
            Lp = np.where(vis[:, None], l, np.nan)
            axp.plot(Lp[:k + 1, a] * (-1 if flip else 1), Lp[:k + 1, b], lw=0.35, c=col, alpha=0.8)
            axp.plot(Lp[k:, a] * (-1 if flip else 1), Lp[k:, b], lw=0.35, c='#6b6b6b', alpha=0.5)
        tc = T['Tc']; axp.scatter([tc[a] * (-1 if flip else 1)], [tc[b]], s=60, c='#00a651', zorder=5)
        axp.set_aspect('equal'); axp.set_title(nm); axp.set_ylim(-0.9, 1.15)
    fig.suptitle('Low ponytail lines: blue to the band, orange over the ear, magenta too short, grey tail (Blender hangs it); green the band')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'pony-lines.png'), dpi=110); plt.close(fig)


def draw_tie(T, out):
    import matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    pr = T['profile']; fig, ax = plt.subplots(figsize=(5, 7))
    ax.plot(pr[:, 1], pr[:, 0], c='#555'); ax.grid(True, lw=0.3)
    ax.axhline(T['z_op'], c='#2a6fdb', lw=0.8); ax.text(0.2, T['z_op'] + 0.01, 'opisthocranion (occipital prominence)')
    ax.axhline(T['z_nape_hair'], c='#d6246e', lw=0.8); ax.text(0.2, T['z_nape_hair'] - 0.03, 'nape hairline (lowest midline root)')
    tc = T['Tc']; ax.add_patch(plt.Circle((tc[1], tc[2]), T['r_b'], fill=False, ec='#00a651', lw=1.5))
    ax.set_xlabel('y (HH, back +)'); ax.set_ylabel('z (HH)'); ax.set_aspect('equal'); ax.set_title('Back midline and the band')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'tie-placement.png'), dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('settled'); ap.add_argument('groom'); ap.add_argument('out')
    ap.add_argument('--quick', action='store_true'); ap.add_argument('--cache', default=None)
    ap.add_argument('--part', default='none', choices=('none', 'centre')); ap.add_argument('--ear', default='over', choices=('over', 'behind'))
    ap.add_argument('--tie-drop-mm', type=float, default=0.0)
    ap.add_argument('--tail-mm', type=float, default=None, help='lengthen: every hair runs this far past the band')
    ap.add_argument('--even', type=float, default=None, help='0..1: the lines brushed even round the head by the band')
    ap.add_argument('--whorl', default='none', choices=('none', 'flow'), help="flow: the crown whorl kept in the pull")
    ap.add_argument('--release', nargs='?', const='temple', default=None, help='part off a section to let out (pony_frame_locks.SECTIONS: temple, back)')
    ap.add_argument('--pull', default='fan', choices=('fan', 'flow'), help="flow: the pull solved as a flow of hair (pull_field.py)")
    a = ap.parse_args()
    global PART, EAR, TIE_DROP_MM, TAIL_MM, EVEN, WHORL, WHORL_P
    PART, EAR, TIE_DROP_MM, TAIL_MM, WHORL = a.part, a.ear, a.tie_drop_mm, a.tail_mm, a.whorl
    if WHORL != 'none':
        # the whorl where the growth field puts it (scalp_field.build: on the vertex site's arc, right of the midline)
        import scalp_field as SF
        WHORL_P = SC.cached(a.cache or os.path.join(a.out, 'cache'), 'whorl',
                            (SC.arr_key(SF.load_head(a.head)), SC.file_key(SF.__file__)),
                            lambda: SF.build(SF.Surface(SF.load_head(a.head)), n=20000)['whorl'])
    EVEN = EVEN if a.even is None else a.even
    os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'cache')
    P, N, ears, G, total = load(a.head, a.settled, a.groom)
    lines_npz = os.path.join(os.path.dirname(os.path.abspath(a.settled)), 'lines.npz')
    exits = np.load(lines_npz)['exit'] if os.path.exists(lines_npz) else np.full(len(G), 35.0)
    hk = SC.arr_key(P, N, *[e[0] for e in ears]); gk = SC.arr_key(np.concatenate(G))
    T = SC.cached(cache, 'tie', (hk, gk, total, PHI_BAND, SHAFT_MM, TAIL_TILT, TIE_DROP_MM, SC.src_key(inspect.getsource(stage_tie))),
                  lambda: stage_tie(P, N, G, total))
    global PULL, PULL_BASES
    PULL = a.pull
    if PULL == 'flow':
        import pull_field as PF_
        PF_.RELEASE = bool(a.release)
        if a.release:
            import pony_frame_locks as PFL_
            PFL_.SECTION = a.release
        import tie_map as TM
        import scalp_field as SF
        Sk_ = SC.cached(cache, 'skin', (hk, SC.file_key(SF.__file__), TM.N_SKIN, TM.Z_LOW), lambda: TM.stage_skin(a.head))
        tie_i = int(np.argmin(np.linalg.norm(Sk_['P'] - T['T0s'], axis=1)))
        ear_pts = [e[0] for e in ears] if EAR == 'behind' else []

        def make_field():
            return PF_.build(Sk_, tie_i, Sk_['whorl'], part=PART, ear_pts=ear_pts)
        Fld = SC.cached(cache, 'pullfield', (SC.arr_key(Sk_['P']), tie_i, PART, EAR, SC.file_key(PF_.__file__), a.release,
                         SC.file_key(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'pony_frame_locks.py')) if a.release else None), make_field)
        surf = SF.Surface(SF.load_head(a.head))
        R_ = np.array([g[0] for g in G])
        PULL_BASES = SC.cached(cache, 'pulltrace', (SC.arr_key(Fld['dir'], R_), SC.file_key(PF_.__file__), SC.arr_key(T['Tcs']), T['r_b'], RING_MM),
                               lambda: PF_.trace(Fld, surf, R_, T['T0s'], T['r_b'] + 0.5 * RING_MM * MM, part=PART))
    lines, meta, extra = SC.cached(cache, 'paths', (hk, gk, SC.arr_key(T['Tc'], T['axis'], exits), total, PHI_LOOSE, PHI_RISE_MM,
                                                     RING_MM, STEP_MM, STACK_RHO_MM, CLEAR_MM, EAR_CLEAR_MM, EAR_LANE_MM, EAR_DRAPE_MM, TAIL_MM, PART, PART_DEG, PART_W_DEG, PART_TURN_MM, PART_FADE_Y, EAR, EAR_TUCK_MM, EAR_FLOW_FADE, EAR_FLOW_FADE_FRONT, EVEN,
                                                     WHORL, None if WHORL_P is None else SC.arr_key(WHORL_P), PULL, None if PULL_BASES is None else SC.arr_key(np.concatenate(PULL_BASES)), TWIST_LEN_MM, WHORL_A_MM, WHORL_SWIRL_DEG, WHORL_FADE_MM, SC.src_key(inspect.getsource(whorl_flow)),
                                                     SC.src_key(inspect.getsource(arc_lines)),
                                                     SC.src_key(inspect.getsource(stage_paths)), SC.src_key(inspect.getsource(slerp_path)),
                                                     SC.src_key(inspect.getsource(skin_lookup)), SC.src_key(inspect.getsource(ear_depth_fn))),
                                   lambda: stage_paths(P, N, ears, G, total, T, exits))
    rep = gauges(T, lines, meta, ears, P)
    rep['tail_twist_deg'] = round(float(np.degrees(extra.get('twist', 0.0))), 1)
    n = np.array([len(l) for l in lines])
    np.savez_compressed(os.path.join(a.out, 'pony-lines.npz'), P=np.concatenate(lines), n=n,
                        hold=np.array([m['hold'] for m in meta]), reach=np.array([m['reach'] for m in meta]))
    draw(P, T, lines, meta, a.out, a.quick); draw_tie(T, a.out)
    rep['stages'] = SC.report()
    json.dump(rep, open(os.path.join(a.out, 'pony.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


def to_groom(settled, groom_in, out, pts=46):
    """The settled lines as a groom for render.py (child hairs, never the guides drawn as rods, for any look
    judgement: the standard profile's retrospective): each guide resampled to `pts` points evenly by length."""
    S = np.load(settled); X = S['X'].astype(float); n = S['n']; st = np.r_[0, np.cumsum(n)]
    Y = np.zeros((len(n), pts, 3))
    for i in range(len(n)):
        g = X[st[i]:st[i + 1]]; sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
        t = np.linspace(0, sl[-1], pts)
        Y[i] = np.c_[[np.interp(t, sl, g[:, k]) for k in range(3)]].T
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, 'groom.npz'), roots=Y[:, 0], X=Y, total=np.load(groom_in)['total'])


def sections(head, settled, out):
    """Section cuts after the settle: three horizontal cuts through the head part (skin and hair), the midline
    (sagittal) cut, and the hair's height over the skin along the midline, the numbers in sections.json."""
    import matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    import gzip
    H = json.load(gzip.open(head)); P = np.array(H['head']['p'], float).reshape(-1, 3)
    S = np.load(settled); X = S['X'].astype(float); n = S['n']; st = np.r_[0, np.cumsum(n)]
    segs = [(X[st[i]:st[i + 1] - 1], X[st[i] + 1:st[i + 1]]) for i in range(len(n))]
    A = np.concatenate([a for a, _ in segs]); B = np.concatenate([b for _, b in segs])
    tree = cKDTree(P); rep = {}
    fig, axs = plt.subplots(1, 4, figsize=(22, 6))
    for ax, z in zip(axs[:3], (0.9, 0.7, 0.5)):
        sk = P[np.abs(P[:, 2] - z) < 0.004]
        m = (A[:, 2] - z) * (B[:, 2] - z) < 0
        t = (z - A[m, 2]) / (B[m, 2] - A[m, 2]); C = A[m] + t[:, None] * (B[m] - A[m])
        d, _ = tree.query(C)
        ax.scatter(sk[:, 0], sk[:, 1], s=0.5, c='#888'); ax.scatter(C[:, 0], C[:, 1], s=1.5, c=d * 219, cmap='viridis', vmin=0, vmax=20)
        ax.set_aspect('equal'); ax.set_title('z %.1f HH: hair over the skin, mm (colour 0-20)' % z)
        rep['z%.1f' % z] = dict(points=int(len(C)), off_skin_mm_p50_p90_max=np.round(np.percentile(d * 219, [50, 90, 100]), 1).tolist())
    ax = axs[3]
    sk = P[np.abs(P[:, 0]) < 0.004]
    m = (A[:, 0]) * (B[:, 0]) < 0
    t = -A[m, 0] / (B[m, 0] - A[m, 0]); C = A[m] + t[:, None] * (B[m] - A[m])
    d, _ = tree.query(C)
    ax.scatter(sk[:, 1], sk[:, 2], s=0.5, c='#888'); ax.scatter(C[:, 1], C[:, 2], s=1.5, c=d * 219, cmap='viridis', vmin=0, vmax=20)
    ax.set_aspect('equal'); ax.set_title('midline cut (side): hair over the skin, mm')
    rep['midline'] = dict(points=int(len(C)), off_skin_mm_p50_p90=np.round(np.percentile(d * 219, [50, 90]), 1).tolist())
    fig.tight_layout(); fig.savefig(os.path.join(out, 'sections.png'), dpi=100); plt.close(fig)
    json.dump(rep, open(os.path.join(out, 'sections.json'), 'w'), indent=1)
    print(json.dumps(rep))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'sections':   # low_pony.py sections HEAD.json.gz SETTLED.npz OUT_DIR
        sections(*sys.argv[2:5]); sys.exit()
    if len(sys.argv) > 1 and sys.argv[1] == 'groom':      # low_pony.py groom SETTLED.npz STANDARD_GROOM.npz OUT_DIR
        to_groom(*sys.argv[2:5])
    else:
        main()
