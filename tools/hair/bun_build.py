"""The messy low bun wound from the gather (bun_gather.py): the middle section's tail as two knotted ropes (the core),
and the four side pieces as twists looped over and under it.

How it is made (the stylists' steps this follows, /mnt/project-files/hair-rebuild/messy-low-bun/research.md):
  - ghd, twisted low knot: the middle section tied in a low pony, "gently twist and wind the middle pony around into a
    loose bun"; each side split in two, "take the section nearest the bun and twist backwards, looping over the bun.
    Secure with a grip at the other side", the other piece "looping under the bun"; the other side under first, then
    over.
  - Aveda, knotted bun: the low pony split in two, the two sections tied in a knot, the knotted sections wrapped into
    a bun and pinned. reference-bun2 shows that knot: one crossing at the bun's middle, an open loop as its left lobe,
    a rope arcing round the bottom right.
  - knotted-bun-research.md: the wraps cross (opposite directions), the first tight and later ones looser and outside.

The model. A rope is a centre line and the hairs of its section laid round it:
  - its hair is the piece's hair past its tie (pull_solve.TIES: the base's disc split left and right for the core's two
    ropes; each side piece's own gather), each hair at its own length (HAIR_MM less its way over the head);
  - its radius at any place is the live hair's section there over ROPE_PACKING, so it tapers as the hairs end;
  - its centre line is authored in the bun's plane (along her left, up the head, height off the skin) as the wrap the
    stylists describe, then relaxed: segments keep their length, ropes keep a rope's thickness apart and their own
    radius off the hair on the head, bends are smoothed;
  - each hair keeps its place in the section (from its place in the tie's disc), turned round the centre line by the
    twist, one turn every TWIST_DIAMS rope diameters, and is cut at its own length.

    python3 tools/hair/bun_build.py HEAD GATHER/bun-gather-paths.npz OUT --field-cache DIR --cache DIR [--quick]
      OUT/bun-build-coded.png   flat design colours: the two core ropes, the four side twists, the inner layer, the kept pieces
      OUT/bun-build-clay.png    clay (not with --quick)
      OUT/bun-build.json        the gauges: the bun's envelope in heads against the photo, packing, overlaps, clearances
      OUT/bun-build-paths.npz   every hair's path, its group, the ropes' centre lines and radii, the grips

Stages cached (stage_cache): the field and the body's distance field (bun_gather's), the relaxed centre lines
('bunropes', keyed on the authored lines, radii and the relax's settings). The hairs on the ropes take about 10 s and
are not cached.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
import ponytail_flow as PF  # noqa: E402
import part_lift as PL  # noqa: E402
import pull_solve as PS  # noqa: E402
import bun_gather as BG  # noqa: E402

MM = SF.MM if hasattr(SF, 'MM') else 1.0 / 219.0

# MEASURED (reference-bun2.measure.json, refmeasure): the bun is 0.64 heads wide, 0.52 high, about 65 mm deep, and
# holds about 100 cm3 of hair at packing 0.17.
PHOTO = dict(width_hh=0.64, height_hh=0.52, depth_mm=65.0, packing=0.17)
# The hair's length is the character's own (part_lift.HAIR_MM, 300 to 340 mm, the shoulder-length cut every Warden
# groom uses). The photo does not give a length: its bun's outline and depth are measured, the hair in it is not (the
# "100 cm3" in research.md section 0 was itself worked from an assumed length). With this length a core rope is about
# 250 mm past the base: the coil and one open loop. A first build at 430 mm needed second and third laps piled on
# the loops and stood 100 mm deep.
HAIR_MM = PL.HAIR_MM
# A rope's packing: loose hair's, 0.165 (ponytail_flow.PHI_LOOSE, CALIBRATED on the groom). The check is the photo's
# outline: this scalp's 68 cm3 of hair past the ties in the photo's 146 x 119 x 65 mm bun is 0.115 over the whole
# outline, gaps between the ropes and the loops' hollows included, so the ropes themselves are loose hair, pulled out
# after pinning (Modern Salon: "pinch and pull the hair around the bun"). A first build at 0.3 made 19 mm ropes that
# read as cords: rejected by self.
ROPE_PACKING = PF.PHI_LOOSE
TWIST_DIAMS = 5.0       # DRAFT: one turn every 5 rope diameters, a lay angle of 32 deg at the rope's surface (ropes are
#                         laid at about 30 to 40 deg; "gently twist")
ON_HAIR_MM = 4.0        # a rope's skin off the scalp: it lies on the gathered hair (bun_gather.BASE_OFF_MM)
EASE_MM = 25.0          # a hair's way from its place in the tie's disc to its place in the rope
SEG_MM = 4.0
# the core's wrap: an ellipse round the base, to the ropes' centre lines. From the photo's envelope less a core rope's
# radius and a side twist's thickness each side: (0.64 x 219 / 2 - 10 - 10, 0.52 x 219 / 2 - 10 - 10) = (50, 37) mm
SIDE_WRAP_MM = (0.64 * 219 / 2, 0.52 * 219 / 2)   # the bun's outline (the photo's): the side twists' outer edge, (70, 57) mm
COIL_LEN_MM = 75.0      # the rope's length in the coil: at 26 mm thick the two arms make one ring round the base, half a
#                         turn each at 1.5 radii, before the outline's 57 mm up and down is reached
LOOP_MM = (24.0, 26.0)  # a loop on the top layer, to its centre line: one lobe of the bun, a 10 mm hollow at its middle
LOOP_OFF_MM = (32.0, 4.0)   # the two lobes side by side, lapping 10 mm at the bun's middle (her right's rope over)
LAP_IN = 0.6
# the stacking pass is off (passes 0): the authored layers are kept and their overlaps gauged. Raising whichever rope
# is the upper one along the skin's normal, eased along the rope, climbed without end in three tries (the raise tilts
# with the skull, so a raised rope moves in the bun's plane and meets new neighbours). EXPERIMENTAL if turned on.
RELAX = dict(passes=0, step=0.6, ease_mm=12.0, gap=0.95, max_radii=8.0)

COL = dict(BG.COL, core_r=(0xe0, 0xa3, 0x2c), core_l=(0xe8, 0x6a, 0x1f))
BG.COL.update(COL)


def sm(a, b, x):
    return PF.sm(a, b, x)


class Frame:
    """The bun's plane on the head: a (toward her left), b (up the head), h (height off the skin)."""

    def __init__(self, C, n, sdf, HR):
        self.n = PF.unit(n); self.ex = np.array([1.0, 0.0, 0.0])
        self.up = PF.unit(np.array([0, 0, 1.0]) - self.n[2] * self.n)
        self.sdf, self.HR = sdf, HR
        d = HR._sample(sdf, C[None])[0][0]
        self.O = C - self.n * d                                          # (the base's place on the skin)

    def place(self, a, b, h):
        """Points at (a, b) mm in the plane, h mm off the skin."""
        p = self.O[None] + (np.outer(a, self.ex) + np.outer(b, self.up)) * MM
        for _ in range(6):
            d, g = self.HR._sample(self.sdf, p)
            g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
            p = p + g * (np.asarray(h) * MM - d)[:, None]
        return p

    def coords(self, p):
        v = (p - self.O) / MM
        return v @ self.ex, v @ self.up, self.HR._sample(self.sdf, p)[0] / MM


def spline(W, seg):
    """A Catmull-Rom line through the way points W [k, 3], resampled every seg."""
    W = np.asarray(W, float)
    P = np.r_[W[:1] * 2 - W[1:2], W, W[-1:] * 2 - W[-2:-1]]
    out = []
    for i in range(len(W) - 1):
        p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
        t = np.linspace(0, 1, 24, endpoint=False)[:, None]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    c = np.r_[np.concatenate(out), W[-1:]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    t = np.arange(0, s[-1], seg)
    return np.c_[[np.interp(t, s, c[:, k]) for k in range(3)]].T


def core_line(fr, sd, r, length):
    """A core rope's authored way, in two layers (the photo's bun is about 65 mm deep, three rope thicknesses; 840 mm of
    a 20 mm rope laid flat in its 146 x 119 mm outline is nearly two layers):
      1. against the head, wound out from the base: the two ropes as the two arms of one spiral, a rope's width apart,
         out to COIL_MM (ghd: "twist and wind the middle pony around into a loose bun"; the first wrap tight);
      2. the rest brought back over the top as the rope's own loop, LOOP_MM about a centre LOOP_OFF_MM to the side its
         arm ends on, a second lap inside the first: the two loops are the bun's two lobes and overlap at its middle,
         her right's rope over her left's there (the photo's one clear crossing; knotted-bun-research: each section
         round its own centre, later wraps looser and outside).
    sd -1: the rope from the base's right half."""
    step = 3.0
    phi = 180.0 if sd < 0 else 0.0
    rr, arc = 1.5 * r / MM, 0.0                                          # (it cannot turn tighter than its own thickness)
    a, b, h = [sd * 5.0], [0.0], [1.0]
    grow = 2 * (2 * r / MM) / (2 * np.pi)                                # two arms: two rope widths a turn, mm per rad
    while arc < COIL_LEN_MM:                                             # 1. the coil
        a.append(rr * np.cos(np.radians(phi))); b.append(rr * np.sin(np.radians(phi))); h.append(1.0)
        dphi = step / rr
        phi += np.degrees(dphi); rr += grow * dphi; arc += step
    cx = np.sign(a[-1]) * LOOP_OFF_MM[0]; cy = np.sign(b[-1]) * LOOP_OFF_MM[1]
    # 2. the loop: on from the coil's end, the same way round, about the lobe's centre
    phi = np.degrees(np.arctan2((b[-1] - cy) / LOOP_MM[1], (a[-1] - cx) / LOOP_MM[0]))
    arc2, n0 = 0.0, len(a)
    while arc + arc2 < length / MM + 30:
        k = 1.0 - (1.0 - LAP_IN) * sm(150.0, 230.0, arc2)
        phi += np.degrees(step * 2 / ((LOOP_MM[0] + LOOP_MM[1]) * k)); arc2 += step
        a.append(cx + LOOP_MM[0] * k * np.cos(np.radians(phi))); b.append(cy + LOOP_MM[1] * k * np.sin(np.radians(phi)))
        inner = sm(-0.2, 0.5, -np.sign(cx) * np.cos(np.radians(phi)))   # (1 on the loop's side toward the bun's middle)
        h.append(1.0 + 2.0 * sm(0.0, 40.0, arc2) + (1.0 if sd < 0 else 0.0) * inner * sm(20.0, 60.0, arc2))
    h = np.array(h) * r / MM + ON_HAIR_MM
    return fr.place(np.array(a)[::3], np.array(b)[::3], h[::3])


def side_line(fr, tie_c, tie_t, sd, route, upper, r, r_core, length):
    """A side twist's authored way: from its gather back over the head to the bun's edge, round the bun's outside (over:
    by the top; under: by the bottom) to the grip on the far side, and on round. upper: it lies on the other twist that
    shares its arc."""
    A, Bv = SIDE_WRAP_MM[0] - r / MM, SIDE_WRAP_MM[1] - r / MM
    W = [tie_c, tie_c + tie_t * 12 * MM]
    a0, b0, _ = fr.coords(W[-1][None])
    phi0 = 150.0 if route == 'over' else 210.0                           # (where it meets the bun, on its own side)
    step = -15.0 if route == 'over' else 15.0
    e0 = np.array([-A * np.cos(np.radians(phi0)), Bv * np.sin(np.radians(phi0))])   # in (toward its own side, up)
    hh0 = fr.coords(W[-1][None])[2][0]
    for f in (0.35, 0.7):                                                # the way over the head to the bun's edge
        W.append(fr.place(np.array([a0[0] * (1 - f) + sd * e0[0] * f]), np.array([b0[0] * (1 - f) + e0[1] * f]),
                          np.array([hh0 * (1 - f) + (r / MM + ON_HAIR_MM) * f]))[0])
    arc, phi, n = 0.0, phi0, 0
    a, b, h = [], [], []
    while arc < length / MM:
        past = sm(150.0, 210.0, abs(phi - phi0))                         # (past the grip on the far side)
        a.append(sd * -A * np.cos(np.radians(phi))); b.append(Bv * np.sin(np.radians(phi)))
        h.append((1.0 + 2.0 * upper + 2.0 * past) * r / MM + ON_HAIR_MM)
        phi += step; arc += np.radians(abs(step)) * 0.5 * (A + Bv); n += 1
    W = np.r_[np.array(W), fr.place(np.array(a), np.array(b), np.array(h))]
    grip = fr.place(np.array([sd * -A * np.cos(np.radians(phi0 + 120 * np.sign(step)))]), np.array([Bv * np.sin(np.radians(phi0 + 120 * np.sign(step)))]),
                    np.array([r / MM + ON_HAIR_MM]))[0]
    return W, grip


def relax(lines, radii, sdf, HR, log=None):
    """The centre lines stacked: where two ropes (or two laps of one) are nearer than their thicknesses, the one further
    off the head is raised along the skin's normal until they clear; the raise is eased along the rope, and each line
    is then stepped at its segment length again. The lines keep their authored way in the bun's plane: a wound bun is
    held by its grips and its own friction, and a free relax of the chains (tried first) unwound every loop within 100
    passes. Returns (lines, report)."""
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter1d
    seg = SEG_MM * MM
    X0 = [l.copy() for l in lines]
    own = np.concatenate([np.full(len(l), k) for k, l in enumerate(X0)])
    idx = np.concatenate([np.arange(len(l)) for l in X0])
    rad = np.concatenate(radii) * MM
    off = np.r_[0, np.cumsum([len(l) for l in X0])]
    P0 = np.concatenate(X0)
    d0, g = HR._sample(sdf, P0)
    g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    up = np.maximum(rad + ON_HAIR_MM * MM - d0, 0)                       # (its own radius off the hair on the head)
    # which lies on which is one fixed order, not read off the heights (read off them, two laps side by side took turns
    # being the upper one and climbed 475 mm; ordered pair by pair, three ropes at one level made a ring of "above"
    # and climbed to the cap): the core by its authored layer (in rope thicknesses), then by rope, then by its place
    # along the rope (a later lap lies on an earlier one); a side twist on the core and on the side twists before it
    layer = np.round((d0 - ON_HAIR_MM * MM - rad) / np.maximum(2 * rad, 1e-9))
    order = np.where(own < 2, layer * 1e6 + own * 1e5 + idx, 1e8 * own + idx)
    worst = 0.0; it = -1
    for it in range(RELAX['passes']):
        P = P0 + g * up[:, None]
        pr = cKDTree(P).query_pairs(2 * rad.max(), output_type='ndarray')
        i, j = pr[:, 0], pr[:, 1]
        need = (rad[i] + rad[j]) * RELAX['gap']
        ok = (own[i] != own[j]) | (np.abs(idx[i] - idx[j]) * seg > 3.0 * need)
        i, j, need = i[ok], j[ok], need[ok]
        v = P[i] - P[j]; d = np.linalg.norm(v, axis=1)
        hit = d < need
        i, j, need, v, d = i[hit], j[hit], need[hit], v[hit], d[hit]
        worst = float(((need - d) / need).max()) if len(d) else 0.0
        if not len(d) or worst < 0.02:
            break
        hi = np.where(order[i] > order[j], i, j); lo = np.where(hi == i, j, i)
        w = P[hi] - P[lo]
        along = (w * g[hi]).sum(1); lat2 = np.maximum((w * w).sum(1) - along ** 2, 0)
        want = np.sqrt(np.maximum(need ** 2 - lat2, 0)) - along          # (the raise that clears this pair)
        add = np.zeros(len(P)); np.maximum.at(add, hi, np.maximum(want, 0))
        up = np.minimum(up + RELAX['step'] * add, RELAX['max_radii'] * rad.max())
        for k in range(len(X0)):                                         # eased along the rope; held at its tie
            u = up[off[k]:off[k + 1]]
            u2 = np.maximum(u, gaussian_filter1d(u, RELAX['ease_mm'] / SEG_MM, mode='nearest'))
            u2[:3] = u[:3] * 0
            up[off[k]:off[k + 1]] = u2
        if os.environ.get('BUN_DEBUG') and it < 14:
            q = int(np.argmax(up)); print(it, 'upmax %.1f' % (up.max() / MM), 'rope', own[q], 'node', idx[q], 'pairs', len(d), 'want max %.1f' % (want.max() / MM), 'd0 %.1f' % (d0[q] / MM), 'gnorm', np.linalg.norm(HR._sample(sdf, P[q][None])[1]), file=sys.stderr)
        if log and it % 20 == 0:
            log('stack pass %d: worst overlap %.2f of a gap, %d pairs' % (it, worst, len(d)))
    P = P0 + g * up[:, None]
    X = []
    for k in range(len(X0)):
        x = P[off[k]:off[k + 1]]
        x = gaussian_filter1d(x, 1.0, axis=0, mode='nearest'); x[0] = X0[k][0]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
        t = np.minimum(np.arange(len(x)) * seg, s[-1])
        X.append(np.c_[[np.interp(t, s, x[:, c]) for c in range(3)]].T)
    P = np.concatenate(X)
    d = HR._sample(sdf, P)[0]
    pr = cKDTree(P).query_pairs(2 * rad.max(), output_type='ndarray')
    i, j = pr[:, 0], pr[:, 1]; need = rad[i] + rad[j]
    ok = (own[i] != own[j]) | (np.abs(idx[i] - idx[j]) * seg > 3.0 * need)
    ov = (1 - np.linalg.norm(P[i] - P[j], axis=1) / need)[ok]
    turn = []
    for x in X:
        t = PF.unit(np.diff(x, axis=0))
        turn.append(np.degrees(np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1))))
    turn = np.concatenate(turn)
    rep = dict(passes=it + 1, worst_overlap_of_gap=round(float(ov.max()) if len(ov) else 0.0, 3), raised_mm_max=round(float(up.max() / MM), 1),
               off_skin_less_radius_mm_min=round(float(((d - rad) / MM).min()), 1),
               bend_radius_mm_min=round(float(SEG_MM / np.radians(max(turn.max(), 1e-6))), 1),
               bend_radius_mm_p5=round(float(SEG_MM / np.radians(max(np.percentile(turn, 95), 1e-6))), 1))
    return X, rep


def frames(x, d1):
    """Parallel transport of d1 along the line x. Returns (t, d1, d2) per node."""
    t = PF.unit(np.gradient(x, axis=0))
    D1 = np.zeros_like(x); d = PF.unit(d1 - (d1 @ t[0]) * t[0])
    for i in range(len(x)):
        d = PF.unit(d - (d @ t[i]) * t[i]); D1[i] = d
    return t, D1, np.cross(t, D1)


def lay(x, rad, q, start, t0, remain, turn_mm, sd):
    """The hairs on a rope. x [M, 3] its centre line, rad [M] (head units), q [n, 2] each hair's place in the unit
    section, start [n, 3] where it leaves its tie, t0 the tie's axis, remain [n] its length left. Returns a list of
    polylines."""
    e2 = PF.unit(np.array([0, 0, 1.0]) - t0[2] * t0); e1 = np.cross(t0, e2)
    t, D1, D2 = frames(x, e1)
    s = np.arange(len(x)) * SEG_MM * MM
    th = sd * 2 * np.pi * s / turn_mm
    ease = sm(0.0, EASE_MM * MM, s)
    out = []
    for k in range(len(q)):
        c, s_ = np.cos(th), np.sin(th)
        u = q[k, 0] * c - q[k, 1] * s_; v = q[k, 0] * s_ + q[k, 1] * c
        p = x + (D1 * u[:, None] + D2 * v[:, None]) * rad[:, None]
        p = (start[k][None] + t0[None] * s[:, None]) * (1 - ease[:, None]) + p * ease[:, None]
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        m = int(np.searchsorted(a, remain[k]))
        out.append(p[:max(m, 2)])
    return out


def main():
    a = sys.argv[1:]
    head, gather, out = a[0], a[1], a[2]
    os.makedirs(out, exist_ok=True)
    PF.HEAD = head
    PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'field')
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import gzip
    import front_locks as FL
    import loose_hang as LH
    import root_solve as RS
    import stage_cache as SC
    import ponytail_render as PR
    FL.install(); PL.install(); PL.TIE_Z = BG.BUN_Z; PL.sections = BG.temple_sections
    tm = {}; t0 = time.time()
    B = PF.build(head)
    HR = RS.HR
    body = json.load(gzip.open(head))['bodies']['mannequin']
    sdf = LH.body_sdf(B['surf'], body, cache, SC.arr_key(B['surf'].u, B['surf'].r))
    tm['field_s'] = round(time.time() - t0, 1)
    D = np.load(gather, allow_pickle=True)
    tied, lab, Hp, hairs = D['tied'], D['lab'], D['head_paths'].astype(float), D['hairs']
    tie_c, tie_t = D['tie_c'], D['tie_t']
    C, nT = D['base'], D['normal']
    fr = Frame(C, nT, sdf, HR)
    keys = SC.point_keys(B['P'])
    L = (HAIR_MM[0] + (HAIR_MM[1] - HAIR_MM[0]) * SC.unit_hash(keys, 53))[tied] * MM
    used = np.linalg.norm(np.diff(Hp, axis=1), axis=2).sum(1)
    remain = np.maximum(L - used, 0)
    end = Hp[:, -1]
    # the ropes: the core's two (the base's disc split left and right), then the four side twists
    ropes = []
    mid = np.where(lab == 0)[0]
    side_of = np.sign((end[mid] - C) @ fr.ex + 1e-12)
    for sd, name in ((-1, 'core_r'), (1, 'core_l')):
        ropes.append(dict(name=name, m=mid[side_of == sd], tie=0, sd=sd))
    for k in range(1, 5):
        nm = str(D['pieces'][k])
        ropes.append(dict(name=nm, m=np.where(lab == k)[0], tie=k, sd=-1 if '_r_' in nm else 1, route=BG.ROUTE[nm]))
    for r in ropes:
        m = r['m']
        r['len'] = float(np.percentile(remain[m], 98))
        s = np.arange(0, r['len'], SEG_MM * MM)
        live = np.array([hairs[tied[m]][remain[m] > s_].sum() for s_ in s])
        r['rad'] = np.maximum(np.sqrt(live * HR.HAIR_AREA_MM2 / ROPE_PACKING / np.pi), 1.5)      # mm
        r['r0'] = float(r['rad'][0])
    r_core = ropes[0]['r0']
    lines, grips = [], {}
    for r in ropes:
        if r['tie'] == 0:
            W = core_line(fr, r['sd'], r['r0'] * MM, r['len'])
            W = np.r_[[tie_c[0] + fr.ex * r['sd'] * 0.4 * r['r0'] * MM], W[1:]]
        else:
            upper = r['name'] in ('side_l_front', 'side_l_rear')
            W, grips[r['name']] = side_line(fr, tie_c[r['tie']], PF.unit(tie_t[r['tie']]), r['sd'], r['route'], upper, r['r0'] * MM, r_core * MM, r['len'])
        x = spline(W, SEG_MM * MM)[:len(r['rad'])]
        r['rad'] = r['rad'][:len(x)]
        lines.append(x)
    t1 = time.time()
    key = (SC.arr_key(*lines, *[r['rad'] for r in ropes]), sorted(RELAX.items()), ON_HAIR_MM, SEG_MM, SC.src_key(__import__('inspect').getsource(relax)))
    X, rrep = SC.cached(cache, 'bunropes', key, lambda: relax(lines, [r['rad'] for r in ropes], sdf, HR, log=lambda m_: print(m_, file=sys.stderr)), keep=2)
    tm['relax_s'] = round(time.time() - t1, 1)
    # the hairs
    t2 = time.time()
    paths = D['paths'].astype(float).copy()                              # (the kept pieces' are the gather's own)
    g = D['groups'].astype(object).copy()
    for r, x in zip(ropes, X):
        m = r['m']; c0 = tie_c[r['tie']]; t0_ = PF.unit(tie_t[r['tie']])
        e2 = PF.unit(np.array([0, 0, 1.0]) - t0_[2] * t0_); e1 = np.cross(t0_, e2)
        v = end[m] - (x[0] if r['tie'] == 0 else c0)
        q = np.c_[v @ e1, v @ e2]
        q = q / max(np.percentile(np.linalg.norm(q, axis=1), 98), 1e-9)
        # a hair's distance from the rope's middle by its length left, the longest at the middle (its angle is the
        # tie's): the hairs still alive at any place then fill a disc of exactly the radius their section gives, and
        # the rope tapers as its outer hairs end. (Placed by the tie's disc alone and scaled by the rope's radius, the
        # survivors were the disc's middle and were shrunk again: a 26 mm rope drew 8 mm wide. Rejected by self.)
        hw = hairs[tied[m]]; o = np.argsort(-remain[m])
        frac = np.zeros(len(m)); frac[o] = (np.cumsum(hw[o]) - 0.5 * hw[o]) / hw.sum()
        q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9) * np.sqrt(frac)[:, None]
        turn = TWIST_DIAMS * 2 * r['r0'] * MM
        pl = lay(x, np.full(len(x), r['r0'] * MM), q, end[m], t0_, remain[m], turn, -r['sd'])
        for k_, i in enumerate(m):
            paths[tied[i]] = PR.resample(np.r_[Hp[i], pl[k_][1:]])
            if r['tie'] == 0 and g[tied[i]] != 'inner':
                g[tied[i]] = r['name']
    tm['hairs_s'] = round(time.time() - t2, 1)
    # gauges: the bun's envelope (every hair past its tie that lies in the bun: within the wrap's reach of the base)
    P = np.concatenate([x for x in X]); rr = np.concatenate([r['rad'] for r in ropes])
    ca, cb, ch = fr.coords(P)
    inb = np.hypot(ca / (SIDE_WRAP_MM[0] * 1.1), cb / (SIDE_WRAP_MM[1] * 1.1)) < 1.0
    w_ = (ca[inb] + rr[inb]).max() - (ca[inb] - rr[inb]).min(); h_ = (cb[inb] + rr[inb]).max() - (cb[inb] - rr[inb]).min()
    dep = (ch[inb] + rr[inb]).max()
    vol_hair = sum(float((hairs[tied[r['m']]] * np.minimum(remain[r['m']] / MM, 1e9)).sum()) for r in ropes) * HR.HAIR_AREA_MM2
    env = 4 / 3 * np.pi * (w_ / 2) * (h_ / 2) * (dep / 2)
    HH = 1.0 / MM
    rep = dict(ropes={r['name']: dict(hairs=round(float(hairs[tied[r['m']]].sum())), radius_mm=round(r['r0'], 1), length_mm=round(r['len'] / MM)) for r in ropes},
               relax=rrep, hair_mm=HAIR_MM, rope_packing=ROPE_PACKING, twist_diams=TWIST_DIAMS,
               bun=dict(width_hh=round(float(w_ / HH), 2), height_hh=round(float(h_ / HH), 2), depth_mm=round(float(dep), 0),
                        hair_cm3=round(vol_hair / 1000, 0), packing=round(float(vol_hair / env), 3)),
               photo=PHOTO, grips={k: [round(float(v), 3) for v in p] for k, p in grips.items()}, timing=tm)
    rep['gaps'] = {k: round(rep['bun'][k] - PHOTO[k], 3) for k in ('width_hh', 'height_hh', 'depth_mm', 'packing')}
    json.dump(rep, open(os.path.join(out, 'bun-build.json'), 'w'), indent=1, default=float)
    np.savez_compressed(os.path.join(out, 'bun-build-paths.npz'), paths=paths.astype(np.float32), groups=g.astype(str), base=C, normal=nT,
                        lines=np.array(X, dtype=object), radii=np.array([r['rad'] for r in ropes], dtype=object), names=np.array([r['name'] for r in ropes]))
    print(json.dumps(rep, default=float))
    t3 = time.time()
    if '--no-render' not in a:
        BG.coded(B, paths, g, out, head, C, name='bun-build-coded')
        if '--quick' not in a:
            PS.render(B, paths, out, head, name='bun-build-clay')
    tm['render_s'] = round(time.time() - t3, 1)
    print('timing', tm, file=sys.stderr)


if __name__ == '__main__':
    main()
