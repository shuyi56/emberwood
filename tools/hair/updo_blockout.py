"""Updo blockout: the hairstyle as solid forms (tubes and sheets) on the head, drawn in clay with no hair.

Why (John 2026-12-06: "Research extensively how to build that updo ... so we don't have to go through all this trouble",
then "do it build the tubes"): games and film build a tied style from a proxy first (Maya XGen Tube Groom: guides
generated from modelled tubes; Epic MetaHuman Groom Bun: a centre curve, Guide To Tube, Tube Fill; 80 Level's real-time
updo: curve tubes with tapered ends), approve its silhouette, and only then put hair on it. The drawn rolls (tries 21
to 32, sandbox r02 to r13) skipped that step, and the simulated hand move (topsy_move t01 to t06) never got the tail
through the gap.

    python3 tools/hair/updo_blockout.py INPUTS.npz ASSET.json BLOCKOUT.json OUT.png [--size 520]

INPUTS.npz is half_up's --snapshot (the tie, the head and the cache). The forms (BLOCKOUT.json, mm from the tie):
  sheet      the combed first section: the head's surface raised by its thickness, from the hairline to the rolls' line
  hollow     the V between the rolls over the join, where the sheet is down at the skin
  rolls      a tube each side from the head's side down to the join, with its strand angle drawn on it
  tail       a tapered, flattened tube down from the join
  left_down  the hair under the rolls, lying on the head (its hanging lengths are not drawn)
Returned by forms(): each tube's centre curve and radii, for the fill that comes after approval.

Drawing: the head is ray-marched through its distance field once per view (cached on disk, stage_cache 'bo-head');
the forms are dense points with normals, z-buffered over it; lambert light plus a screen-space depth shadow so a
recess reads dark. Stages: head march per view (cached), forms (under a second), sheet.
"""
import inspect
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import half_up as HU  # noqa: E402
import stage_cache as SC  # noqa: E402

MM = HU.MM
REF = '/mnt/attach/project-files/hair-rebuild/messy-low-bun/ref9/steps-john-9.png'
PANEL_MM = 1.84; P2_ORIGIN = (137, 0); P2_TIE_PX = (70.0, 79.0)       # roll_sandbox's panel 2 scale and join
VIEWS = ((0.0, 'back', (-100, 100)), (45.0, 'back 3/4', (-110, 130)), (90.0, 'side (back to the left)', (-70, 190)))
ZBOX = (-160, 130)
ELEM = dict(roll_left=4, roll_right=5, tail=6, tail2=7, side_left=9, side_right=10, roll_left_drop=4, roll_right_drop=5, pull_roll_left=3, pull_roll_right=3, pull_tuck=3)
ELEM_RGB = {1: (0.80, 0.80, 0.80), 2: (0.93, 0.80, 0.45), 3: (0.62, 0.42, 0.85), 4: (0.90, 0.25, 0.22), 5: (0.98, 0.58, 0.15),
            6: (0.22, 0.48, 0.90), 7: (0.20, 0.72, 0.35), 8: (0.55, 0.55, 0.55), 9: (0.62, 0.42, 0.85), 10: (0.20, 0.75, 0.80)}
ELEM_NAME = {2: 'first section + scalp layer', 3: 'pulled sides', 4: 'left roll', 5: 'right roll', 6: 'first tail', 7: 'second tail', 9: 'left side roll', 10: 'right side roll'}
RZ = (-160, 190)                                                      # the radial field reaches over the crown (ribbons lie there)
CLAY_HEAD = 0.80; CLAY_HAIR = 0.50


def size_tubes(B):
    """Every tube's thickness from the hair it carries (John 2026-12-06: "the roll should be far thicker than the tail";
    chosen fix: count-based, side rolls looser). Cross-section area = hairs * pi/4 * d^2 / packing. d = 79 um and the
    packing of a hair bundle (0.95 at an elastic, about 0.15 a centimetre away) are Goldstein, Warren and Ball 2012,
    PRL 108 078101. A roll is taken at its packing; a tail is a flattened ellipse of its measured width."""
    S = B.get('sizing')
    if not S:
        return B
    a1 = np.pi / 4 * (S['hair_um'] / 1000.0) ** 2
    def dia(n, phi):
        return 2 * np.sqrt(n * a1 / phi / np.pi)
    for key, n, phi in (('rolls', S['hairs_first'] / 2, S['packing_roll']), ('rolls2', S['hairs_sides'] / 2, S['packing_side_roll'])):
        r = 0.5 * dia(n, phi); ro = B[key]
        ro['radius_tie_mm'] = r; ro['radius_outer_mm'] = S['outer_frac'] * r       # (hair joins the roll along its length)
    fan = bool(B.get('side_fan')) and B.get('stage', 5) < 4                      # (step 2 fan: the sides' spare length joins the first tail)
    for key, n in (('tail', S['hairs_first']), ('tail2', S['hairs_first'] + S['hairs_sides'])):
        ta = B[key]; n = ta.get('hairs', n); A = n * a1 / ta.get('packing', S['packing_tail']); w = 2 * ta['half_width_mm'][1]
        ta['half_depth_mm'] = 2 * A / (np.pi * w)                                # (ellipse: A = pi/4 * w * depth)
    B['rolls2']['ride_mm'] = 2 * B['tail']['half_depth_mm']                       # the side rolls wrap over the first tail
    return B


def basis(az):
    t = np.radians(az)
    return np.array([np.cos(t), -np.sin(t), 0.0]), np.array([0, 0, 1.0]), np.array([-np.sin(t), -np.cos(t), 0.0])


def march_head(sdf, HR, tie, az, xbox, size):
    """Per pixel: where the view ray meets the body (points, normals), by sphere tracing the distance field."""
    r, up, f = basis(az)
    h = size; w = int(round(size * (xbox[1] - xbox[0]) / (ZBOX[1] - ZBOX[0])))
    sx = (np.linspace(xbox[0], xbox[1], w) * MM)[None, :].repeat(h, 0); sz = (np.linspace(ZBOX[1], ZBOX[0], h) * MM)[:, None].repeat(w, 1)
    O = tie[None] + sx.reshape(-1, 1) * r + sz.reshape(-1, 1) * up - 1.2 * f
    t = np.zeros(len(O)); hit = np.zeros(len(O), bool); live = np.ones(len(O), bool)
    for _ in range(90):
        idx = np.where(live)[0]
        if not len(idx):
            break
        d, _g = HR._sample(sdf, O[idx] + t[idx, None] * f)
        got = d < 0.0006
        hit[idx[got]] = True; live[idx[got]] = False
        t[idx[~got]] += np.maximum(d[~got], 0.0015)
        live[idx[t[idx] > 2.4]] = False
    Pp = O + t[:, None] * f
    _d, g = HR._sample(sdf, Pp); n = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    return dict(P=Pp.astype(np.float32), N=n.astype(np.float32), hit=hit, t=t.astype(np.float32), shape=(h, w))


def roll_line_mm(xmm, B):
    return np.maximum(np.abs(xmm) - B['rolls']['end_off_mm'], 0.0) * np.tan(np.radians(B['rolls']['deg']))


BACK_R = None                                                         # (|phi| grid, radius mm of the hair at the rolls' height; set in main)


def roll_z_mm(phi, ro):
    """Height (mm over the tie) of a roll's centre line at azimuth phi (0 straight back). John 2026-12-06: "Build the
    full curve tube from the temples": the roll starts at the temple (start_az) at start_up, wraps round the head and
    reaches the join straight behind. z = start_up * (1 - (1 - u)^shape_p), u = |phi| / start_az: level where it leaves the
    temple (the section is combed back level there), steepest at the join. shape_p is set so the line matches panel 2:
    36 deg off level near the join and 37 mm up at 60 mm out."""
    if 'trace' in ro:
        # John 2026-12-06 "Trace the curve properly and do it": the roll's centre line traced on panel 2 (back view, mm from
        # the join, each side its own trace). Back-view x = R sin(phi) as in the line mode. Past the trace's outer end
        # (the photo's edge of the roll) it carries on round the side to the temple (start_az, start_up), eased in.
        tr = ro['trace']; xs = np.linspace(0, 1, 2)
        xa = np.array([abs(v[0]) for v in tr['left']]); za = np.array([v[1] for v in tr['left']])
        xb_ = np.array([abs(v[0]) for v in tr['right']]); zb = np.array([v[1] for v in tr['right']])
        ap = np.abs(phi); ph_t = np.radians(ro['start_az_deg'])
        xq = (np.interp(ap, *BACK_R) if BACK_R is not None else ro['R_mm']) * np.sin(np.minimum(ap, np.pi / 2))   # (the head's real radius there)
        def side(xx, zz):                                                     # (each side follows its own trace)
            if BACK_R is not None:
                ag = BACK_R[0][BACK_R[0] <= np.pi / 2]; xg = np.interp(ag, *BACK_R) * np.sin(ag)
                ph_end = float(np.interp(xx[-1], np.maximum.accumulate(xg), ag))
            else:
                ph_end = np.arcsin(min(xx[-1] / ro['R_mm'], 1.0))
            e = np.clip((ap - ph_end) / max(ph_t - ph_end, 1e-6), 0, 1); e = e * e * (3 - 2 * e)
            return np.where(ap <= ph_end, np.interp(xq, np.r_[0, xx], np.r_[0, zz]), zz[-1] + (ro['start_up_mm'] - zz[-1]) * e)
        # x < 0 (phi < 0) is the left of the back view
        return np.where(np.asarray(phi) < 0, side(xa, za), side(xb_, zb))
    if 'line_deg' in ro:
        # John 2026-12-06 "Fix the roll angles" (his lines on panel 5: 56 to 61 deg): in the back view the roll is a
        # straight line at line_deg from its crossing (x = R sin(phi) is where the roll shows in the back view, from x0
        # out), until it reaches start_up; from there it runs level round the side to the temple. (A soft minimum,
        # corner_mm, rounds the corner.)
        xb = ro['R_mm'] * np.sin(np.minimum(np.abs(phi), np.pi / 2)) - ro['x0_mm']
        zl = np.tan(np.radians(ro['line_deg'])) * np.maximum(xb, 0.0); k = ro.get('corner_mm', 12.0)
        return -k * np.logaddexp(-zl / k, -ro['start_up_mm'] / k) + k * np.log(1 + np.exp(-ro['start_up_mm'] / k))
    u = np.clip(np.abs(phi) / np.radians(ro['start_az_deg']), 0, 1)
    return ro['start_up_mm'] * (1 - (1 - u) ** ro['shape_p'])


def tube(C, R, step=0.3, normal=None, turn=None, hug=None, cap0=True):
    """Points and normals of a tube round the centre curve C [k, 3] with radii R [k] or [k, 2] (across, deep), and each
    point's (arc length, angle).
    A ribbon (John 2026-12-06: "it begins as sheets at the top and becomes rods as it twists"): normal [k, 3] is the
    head's outward normal under the curve, so the cross-section's long axis lies flat on the head; turn [k] (radians) turns
    the section about the curve; hug [k] (1/mm) bends the flat section round the head (its curvature), fading as it turns."""
    R = np.asarray(R, float); s0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    sn = np.linspace(0, s0[-1], int(s0[-1] / (step * MM)) + 2)                 # (points closer than a pixel: no holes)
    C = np.stack([np.interp(sn, s0, C[:, j]) for j in range(3)], 1)
    R = np.interp(sn, s0, R) if R.ndim == 1 else np.stack([np.interp(sn, s0, R[:, j]) for j in range(2)], 1)
    if normal is not None:
        normal = np.stack([np.interp(sn, s0, normal[:, j]) for j in range(3)], 1); turn = np.interp(sn, s0, turn); hug = np.interp(sn, s0, hug)
    n_around = int(2 * np.pi * R.max() / (step * MM)) + 8
    capl = np.minimum(np.minimum(sn if cap0 else np.full_like(sn, 1e9), sn[-1] - sn) / max(float(np.min(R[[0, -1]])), 1e-9), 1.0)
    capk = np.sqrt(np.clip(1 - (1 - capl) ** 2, 0.0, 1)) + 1e-3                # rounded ends
    R = R * (capk if R.ndim == 1 else capk[:, None])
    T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    a = np.cross(T, [0, 1.0, 0]); a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9); b = np.cross(T, a)
    if normal is not None:
        a = np.cross(T, normal); a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9); b = np.cross(a, T)   # a across the head, b out
        c_, s_ = np.cos(turn)[:, None], np.sin(turn)[:, None]; a, b = c_ * a + s_ * b, -s_ * a + c_ * b
    Rm = R if R.ndim == 1 else R[:, 0]; R = np.stack([R, R], 1) if R.ndim == 1 else R
    th = np.linspace(0, 2 * np.pi, n_around, endpoint=False)
    off = R[:, None, 0:1] * np.cos(th)[None, :, None] * a[:, None] + R[:, None, 1:2] * np.sin(th)[None, :, None] * b[:, None]
    nr = np.cos(th)[None, :, None] * a[:, None] / R[:, None, 0:1] + np.sin(th)[None, :, None] * b[:, None] / R[:, None, 1:2]
    nr /= np.linalg.norm(nr, axis=2, keepdims=True)
    if normal is not None:                                                    # bend the flat section round the head
        xa = R[:, None, 0:1] * np.cos(th)[None, :, None]
        out_ = np.cos(turn)[:, None, None] * b[:, None] + np.sin(turn)[:, None, None] * a[:, None]   # (the head's outward direction)
        off = off - out_ * (hug[:, None, None] * xa ** 2 / 2) * np.cos(turn)[:, None, None] ** 2
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    tq = np.repeat(turn, n_around) if turn is not None else np.zeros(len(C) * n_around)
    yb = (R[:, None, 1] * np.sin(th)[None, :] + R[:, None, 1]).reshape(-1)      # (height over the section's lower face)
    tube.shape = (len(C), n_around)
    return (C[:, None] + off).reshape(-1, 3), nr.reshape(-1, 3), np.repeat(s, n_around), np.tile(th, len(C)), np.repeat(Rm, n_around), tq, yb


def forms(B, tie, sdf, HR, SH):
    """The tubes of the blockout: centre curves (head units) and radii."""
    out = {}
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import gaussian_filter1d
    surf = RegularGridInterpolator((SH['zf'][::-1], SH['phf']), SH['Rhair'][::-1], bounds_error=False, fill_value=None)
    if B.get('paths'):
        # John 2026-12-06 (panel 4, his four loops measured: step4-panel4-reading.png): the forms traced as centre lines in the
        # back view (mm from the knot: x across, z up), laid on the hair's surface. Back-view x maps to the angle round the
        # head through the measured radius (BACK_R); below floor_z the surface is taken at floor_z, so a loop that drops
        # under the occiput hangs plumb instead of following the neck in.
        from scipy.interpolate import CubicSpline
        pk = B['paths']; kz = pk['knot_below_mm']; ag = BACK_R[0][BACK_R[0] <= np.pi / 2]; xg = np.maximum.accumulate(np.interp(ag, *BACK_R) * np.sin(ag))
        for nm, pa in pk['forms'].items():
            pts = np.asarray(pa['points'], float); ch = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            u = np.linspace(0, ch[-1], int(ch[-1] / 1.0) + 2); cs = CubicSpline(ch, pts, bc_type='natural')(u) if len(pts) > 2 else np.stack([np.interp(u, ch, pts[:, j]) for j in range(2)], 1)
            rr = np.interp(u, ch, np.asarray(pa['r_mm'], float)) * MM
            ph = np.sign(cs[:, 0]) * np.interp(np.minimum(np.abs(cs[:, 0]), xg[-1]), xg, ag); Z = tie[2] + (cs[:, 1] - kz) * MM
            Zs = np.maximum(Z, tie[2] + pk['floor_z_mm'] * MM)
            rad = surf(np.stack([Zs, ph], 1)) + rr * (1 - pa.get('sunk', 0.3)) + pa.get('lift_mm', 0.0) * MM
            if pa.get('lift_profile_mm'):                                     # (a tuck: over the knot, then down into the opening)
                lp = np.asarray(pa['lift_profile_mm'], float); rad = rad + np.interp(u, ch, lp) * MM
            if pa.get('bow_mm'):                                              # (John: "the rolls should open up, not on the scalp": the span bows out, held only at its ends)
                e0, e1 = pa.get('bow_ends', [0.0, 1.0]); f_ = u / u[-1]
                rad = rad + (e0 + (e1 - e0) * f_) * pa['bow_mm'] * MM + pa['bow_mm'] * MM * np.sin(np.pi * f_) ** 1.5 * (1 - max(e0, e1) * 0.5)
            C = np.stack([rad * np.sin(ph), SH['yc'] + rad * np.cos(ph), Z], 1)
            C = np.stack([gaussian_filter1d(C[:, j], 3.0, mode='nearest') for j in range(3)], 1)
            if 'half_width_mm' in pa:
                out[nm] = dict(C=C, R=np.stack([np.interp(u, ch, np.asarray(pa['half_width_mm'], float)) * MM, rr], 1), twist_deg=0.0)
            else:
                out[nm] = dict(C=C, R=rr, twist_deg=np.sign(cs[0, 0] + cs[-1, 0] + 1e-9) * pa.get('strand_deg', 17.0))
            if pa.get('on_fan'):
                out[nm]['on_fan'] = float(pa.get('sunk', 0.3))
        return out
    tie2 = tie - np.array([0, 0, B['rolls2']['tie_below_mm'] * MM])
    sets = [(B['rolls'], tie, 'roll', B['tail']['half_depth_mm'])] + ([(B['rolls2'], tie2, 'side', B['tail2']['half_depth_mm'])] if B.get('stage', 5) >= 4 else [])
    for (ro, tie_, pre, tdep), (nm, sg) in [(st, ns) for st in sets for ns in ((st[2] + '_left', -1.0), (st[2] + '_right', 1.0))]:
        # 1. over the head: temple (phi = sg * start_az) to straight behind (phi 0), on the hair's surface
        ph = sg * np.radians(ro['start_az_deg']) * np.linspace(1, 0, 160); Zh = tie_[2] + roll_z_mm(ph, ro) * MM
        # 2. through the join: it crosses to the far side and runs down inside the tail (John: "connect the tubes")
        u = np.linspace(0, 1, 60)[1:]; d = ro['into_tail_mm']
        xc = -sg * ro['tail_off_mm'] * np.sin(0.5 * np.pi * u) * MM; zc = tie_[2] - d * MM * u ** 1.3
        t = np.r_[np.linspace(0, 1, 160) * 0.75, 0.75 + 0.25 * u]                         # 0 temple, 0.75 the join, 1 in the tail
        R = np.interp(t, [0, 0.4, 0.75, 1.0], [ro['radius_temple_mm'], ro['radius_outer_mm'], ro['radius_tie_mm'], 0.65 * ro['radius_tie_mm']]) * MM
        sunk = np.interp(t, [0, 0.2, 0.45, 0.62, 0.75, 1.0], [1.0, 1.0, ro['sunk'], ro['sunk'], ro.get('sunk_join', ro['sunk']), ro.get('sunk_join', ro['sunk'])])  # (the crossing tucks into the opening)                 # flat in the sheet at the temple, a roll from behind the ear
        lift = (1 - sunk) * np.r_[R[:160], R[160:]]
        over = (ro['over_mm'] if sg < 0 else 0.0) * MM * np.exp(-((t - 0.78) / 0.07) ** 2)  # the left one crosses over the right
        over = over + ro.get('ride_mm', 0.0) * MM * np.clip((t - 0.45) / 0.25, 0, 1)        # (the side rolls wrap over the first tail)
        over = over + ro.get('lift_join_mm', 0.0) * MM * np.exp(-((t - 0.76) / 0.08) ** 2)  # (a tail tucked under the crossing lifts it by its own depth)
        rh = surf(np.stack([Zh, ph], 1)) + lift[:160] + over[:160]
        Xh = rh * np.sin(ph); Yh = SH['yc'] + rh * np.cos(ph)
        Yt = np.interp(zc, SH['back_z'][::-1], SH['back_y'][::-1]) + tdep * MM * (0.6 + 0.4 * u) + over[160:]
        wt_ = 0.0 * zc; Yc = (Yh[-1] + over[160:] - over[159]) * (1 - wt_) + Yt * wt_
        C = np.r_[np.stack([Xh, Yh, Zh], 1), np.stack([xc, Yc, zc], 1)]
        C = np.stack([gaussian_filter1d(C[:, j], 2.0, mode='nearest') for j in range(3)], 1)
        out[nm] = dict(C=C, R=R, twist_deg=sg * ro['strand_deg'])
        rb_ = ro.get('ribbon')
        if rb_ and rb_.get('mode') == 'scroll':
            # John 2026-12-06 "fix the deformation": the sheet rolls up like a scroll and stays on the head. The roll line
            # is the sheet's outer edge; the sheet lies on the skull on its inner side, w_top wide. Going down, the outer
            # edge curls over and the sheet winds onto a rod at the line: rolled share sm (0 at twist_from, 1 at the join),
            # the flat part w_top * (1 - sm) wide, the rod's area growing with the hair wound onto it, so its radius is
            # r_join * sqrt(sm). r_join is size_tubes' rod (the sheet's 40,600 hairs packed from 0.32 flat to 0.44 rolled).
            D = 2 * ro['radius_tie_mm']; u_ = np.clip((t - rb_['twist_from']) / (0.75 - rb_['twist_from']), 0, 1); sm = u_ * u_ * (3 - 2 * u_)
            rs = np.where(t <= 0.75, 0.5 * D * np.sqrt(np.maximum(sm, 1e-4)), 0.5 * D * (1 - 0.35 * np.clip((t - 0.75) / 0.25, 0, 1) ** 2)) * MM
            rad = np.stack([np.sin(np.r_[ph, np.zeros(len(u))]), np.cos(np.r_[ph, np.zeros(len(u))]), np.zeros(len(t))], 1)
            sk = surf(np.stack([Zh, ph], 1)) - (SH['Rhair_off'] if 'Rhair_off' in SH else 0.0)
            Cs = np.stack([sk * np.sin(ph), SH['yc'] + sk * np.cos(ph), Zh], 1)                  # the line on the hair under it
            Crod = C.copy(); Crod[:160] = Cs + (rs[:160] + over[:160])[:, None] * rad[:160]
            Crod = np.stack([gaussian_filter1d(Crod[:, j], 2.0, mode='nearest') for j in range(3)], 1)
            out[nm] = dict(C=Crod, R=rs, twist_deg=sg * ro['strand_deg'],
                           flat=dict(C=Cs, n=rad[:160], w=rb_['w_top_mm'] * MM * (1 - sm[:160]), th=rb_['th_top_mm'] * MM, side=sg, r=rs[:160]), draw_from=None)
        elif rb_:
            # the sheet that turns into the rod: flat (w_top x th_top) on the head down to twist_from, then over
            # twist_from..join it turns half a turn about its own line (the side edge rolls over, outward) and closes to
            # the rod (its diameter from size_tubes); past the join it is the rod
            D = 2 * ro['radius_tie_mm']; u_ = np.clip((t - rb_['twist_from']) / (0.75 - rb_['twist_from']), 0, 1); sm = u_ * u_ * (3 - 2 * u_)
            W = (rb_['w_top_mm'] + (D - rb_['w_top_mm']) * sm) * MM; Th = (rb_['th_top_mm'] + (D - rb_['th_top_mm']) * sm) * MM
            ta_ = np.clip((t - 0.75) / 0.25, 0, 1); W = W * (1 - 0.35 * ta_ ** 2); Th = Th * (1 - 0.35 * ta_ ** 2)
            turn = sg * np.pi * rb_['turns'] * 2 * sm
            ext = np.sqrt((0.5 * W * np.sin(turn)) ** 2 + (0.5 * Th * np.cos(turn)) ** 2)  # how far the section stands out from its line
            rad = np.stack([np.sin(np.r_[ph, np.zeros(len(u))]), np.cos(np.r_[ph, np.zeros(len(u))]), np.zeros(len(t))], 1)
            Cr = C.copy(); Cr[:160] = np.stack([Xh, Yh, Zh], 1) - (lift[:160] - ext[:160] * rb_['sit'])[:, None] * rad[:160]
            Cr = np.stack([gaussian_filter1d(Cr[:, j], 2.0, mode='nearest') for j in range(3)], 1)
            out[nm] = dict(C=Cr, R=np.stack([0.5 * W, 0.5 * Th], 1), twist_deg=sg * ro['strand_deg'], normal=rad, turn=turn,
                           hug=np.full(len(t), 1.0 / (ro['R_mm'] * MM)))
    sp = B.get('side_pull') if B.get('stage', 5) < 4 else None
    if sp:
        # John 2026-12-06 "Don't pull into rods, use the sheet and pull tightly and above the rolls": each side's hair stays
        # one flat sheet. From its root band on the side (root: azimuth, mm over the join) it is pulled up and back, tight on
        # the head, rises onto the roll by cover_az and lies over it to the crossing, then runs into the tail with the roll.
        # Its thickness comes from its hair at packing (tight): th = hairs * pi/4 d^2 / packing / width.
        a1 = np.pi / 4 * (B['sizing']['hair_um'] / 1000.0) ** 2; A = B['sizing']['hairs_sides'] / 2 * a1 / sp['packing']   # mm2
        sk2 = RegularGridInterpolator((SH['zf'][::-1], SH['phf']), SH['Rskin'][::-1], bounds_error=False, fill_value=None)
        rbo = B['rolls'].get('ribbon') or {}
        for sg, rn in ((-1.0, 'roll_left'), (1.0, 'roll_right')):
            rl = out[rn]; Cr = rl['C']; Rr_ = np.asarray(rl['R']); Rr_ = Rr_ if Rr_.ndim == 1 else Rr_[:, 1]
            n = 200; v = np.linspace(0, 1, n)
            ph = sg * np.radians(sp['root_az_deg']) * (1 - v)                 # root (side) to straight behind
            aph = np.abs(ph); ro = B['rolls']
            e = np.clip((np.radians(sp['root_az_deg']) - aph) / max(np.radians(sp['root_az_deg'] - sp['cover_az_deg']), 1e-6), 0, 1)
            e = e * e * (3 - 2 * e)                                           # 0 at the root, 1 where it lies on the roll
            zl = roll_z_mm(ph, ro) + sp.get('above_mm', 0.0)
            Z = tie[2] + (sp['root_up_mm'] + (zl - sp['root_up_mm']) * e) * MM
            W = np.interp(v, [0, 1], sp['width_mm']); th = np.maximum(A / W, sp.get('min_th_mm', 1.5))
            # how far out it lies: on the skin at the root, over the roll (its centre's radius plus its radius) along it
            phr = np.arctan2(Cr[:160, 0], Cr[:160, 1] - SH['yc']); rr = np.hypot(Cr[:160, 0], Cr[:160, 1] - SH['yc']) + Rr_[:160]
            o = np.argsort(phr); r_roll = np.interp(ph, phr[o], rr[o], left=np.nan, right=np.nan)
            r_sk = sk2(np.stack([Z, ph], 1)); r_flat = r_sk + rbo.get('th_top_mm', 0.0) * MM
            r_over = np.fmax(np.nan_to_num(r_roll, nan=0.0), r_flat)
            r = r_sk + (r_over - r_sk) * e + 0.5 * th * MM
            C = np.stack([r * np.sin(ph), SH['yc'] + r * np.cos(ph), Z], 1)
            # past the join: down into the tail over the roll's own end
            Ct = Cr[160:] + np.array([0, 1, 0]) * (Rr_[160:, None] + 0.5 * th[-1] * MM)
            C = np.r_[C, Ct]; W = np.r_[W, np.full(len(Ct), W[-1]) * np.linspace(1, 0.7, len(Ct))]; th = np.r_[th, np.full(len(Ct), th[-1])]
            C = np.stack([gaussian_filter1d(C[:, j], 3.0, mode='nearest') for j in range(3)], 1)
            for _ in range(2):                                                # (lies on the roll, never through it: push out where smoothing sank it)
                j = np.argmin(np.linalg.norm(C[:, None] - Cr[None], axis=2), axis=1); dv = C - Cr[j]; dl = np.linalg.norm(dv, axis=1)
                need = Rr_[j] + 0.5 * th * MM; C = np.where((dl < need)[:, None], Cr[j] + dv / np.maximum(dl, 1e-9)[:, None] * need[:, None], C)
                C = np.stack([gaussian_filter1d(C[:, j_], 1.0, mode='nearest') for j_ in range(3)], 1)
            phc = np.arctan2(C[:, 0], C[:, 1] - SH['yc']); rad = np.stack([np.sin(phc), np.cos(phc), np.zeros(len(C))], 1)
            out['pull_' + rn[5:]] = dict(C=C, R=np.stack([0.5 * W * MM, 0.5 * th * MM], 1), twist_deg=sg * sp['strand_deg'], normal=rad,
                                         turn=np.zeros(len(C)), hug=np.full(len(C), 1.0 / (ro['R_mm'] * MM)))
    sl = B.get('side_locks') if B.get('stage', 5) < 4 and not sp else None
    if sl:
        # John 2026-12-06 "Gather into locks and pull back": the side hair gathered into locks. Each starts on the scalp
        # under the plates (root: azimuth, mm over the join), is pulled back round the head to beside the nape (pull_to),
        # and hangs from there. A cubic through those, kept a lock's radius off the skin.
        sk2 = RegularGridInterpolator((SH['zf'][::-1], SH['phf']), SH['Rskin'][::-1], bounds_error=False, fill_value=None)
        a1 = np.pi / 4 * (B['sizing']['hair_um'] / 1000.0) ** 2; nl = len(sl['roots'])
        rL = 0.5 * 2 * np.sqrt(B['sizing']['hairs_sides'] / 2 / nl * a1 / sl['packing'] / np.pi) * MM
        def on_skin(phd, zmm, off):
            ph_ = np.radians(phd); zz_ = tie[2] + zmm * MM; r_ = float(sk2([[zz_, ph_]])[0]) + off
            return np.array([r_ * np.sin(ph_), SH['yc'] + r_ * np.cos(ph_), zz_])
        for sg in (-1.0, 1.0):
            for i, (phd, zmm) in enumerate(sl['roots']):
                P0 = on_skin(sg * phd, zmm, rL); P1 = on_skin(sg * 0.5 * (phd + sl['pull_to'][0]), 0.5 * (zmm + sl['pull_to'][1]), 1.5 * rL)
                P2 = on_skin(sg * sl['pull_to'][0], sl['pull_to'][1], rL + i * 2 * rL)
                P3 = P2 + np.array([sg * sl['spread_mm'] * (i - (nl - 1) / 2) * MM, 0.15 * sl['hang_mm'] * MM, -sl['hang_mm'] * MM])
                u_ = np.linspace(0, 1, 120)[:, None]
                Cl = np.where(u_ < 0.6, ((1 - u_ / 0.6) ** 2) * P0 + 2 * (1 - u_ / 0.6) * (u_ / 0.6) * P1 + (u_ / 0.6) ** 2 * P2,
                              P2 + ((u_ - 0.6) / 0.4) * (P3 - P2))
                q_ = Cl - np.array([0, SH['yc'], 0]); phq = np.arctan2(q_[:, 0], q_[:, 1]); rq = np.hypot(q_[:, 0], q_[:, 1])
                rmin = sk2(np.stack([Cl[:, 2], phq], 1)) + rL; rq = np.maximum(rq, rmin)        # (never through the head)
                Cl = np.stack([rq * np.sin(phq), SH['yc'] + rq * np.cos(phq), Cl[:, 2]], 1)
                Cl = np.stack([gaussian_filter1d(Cl[:, j], 3.0, mode='nearest') for j in range(3)], 1)
                Rl = rL * np.interp(np.linspace(0, 1, 120), [0, 0.12, 0.85, 1.0], [0.5, 1.0, 1.0, 0.6])
                out['lock_%s%d' % ('l' if sg < 0 else 'r', i)] = dict(C=Cl, R=Rl, twist_deg=sg * sl['strand_deg'])
    # the first tail runs into the second tie (panel 4: it is gathered with the sides); the second tail hangs from it
    for nm, ta, tz, pair in (('tail', B['tail'], tie[2], 'roll'),) + ((('tail2', B['tail2'], tie2[2], 'side'),) if (B.get('stage', 5) >= 4 or B.get('side_fan')) else ()):
        n = 200; s = np.linspace(0, 1, n)
        Z = tz - (ta['start_below_mm'] + s * ta['len_mm']) * MM; X = np.zeros(n)
        hw = (ta['half_width_mm'][0] + (ta['half_width_mm'][1] - ta['half_width_mm'][0]) * np.clip(s / 0.67, 0, 1)) * MM
        gth = 0.8 + 0.2 * np.clip(s * ta['len_mm'] / 15.0, 0, 1)               # gathered at its tie, full 15 mm below
        hw = hw * gth; hd = ta['half_depth_mm'] * MM * gth
        if ta.get('end_taper'):                                               # (John 2026-12-06 "the second tail has no ends": the hair's ends thin it to a point)
            e_ = np.clip((s - (1 - ta['end_taper'])) / ta['end_taper'], 0, 1); e_ = 1 - (1 - ta.get('end_frac', 0.2)) * e_ ** ta.get('end_pow', 1.5)   # (end_pow 1: straight sides, a V point)
            hw = hw * e_; hd = hd * (0.3 + 0.7 * e_)
        Y = np.interp(Z, SH['back_z'][::-1], SH['back_y'][::-1]) + hd
        # John 2026-12-06: "the tail should be fit inside the rolls": it comes out of the crossing at the rolls' own depth
        # (the mean depth of the two roll centres where they cross), not from under them
        if pair + '_left' in out:
            Yx = 0.5 * (out[pair + '_left']['C'][160, 1] + out[pair + '_right']['C'][160, 1])
        elif ta.get('tuck'):
            # John 2026-12-06 "Tuck the new tail inside the rolls": no side rolls yet, so the second tail comes out of the first
            # rolls' crossing at their own depth (as the first tail does) and takes the first tail in; the pulled sides meet it
            # at the gather on its surface
            Yx = 0.5 * (out['roll_left']['C'][160, 1] + out['roll_right']['C'][160, 1]) - ta.get('tuck_mm', 0.0) * MM   # (its top under the rolls, not over them)
        else:                                                                 # (step 2 fan: no side rolls; the second tail starts on the first tail's back)
            t1_ = out['tail']; Yx = float(np.interp(tz, t1_['C'][::-1, 2], t1_['C'][::-1, 1])) + float(t1_['R'][:, 1].max()) * 0.5 + hd[0]
        Y[0] = Yx if ta.get('tuck') else max(Yx, Y[0])
        Y = np.maximum(Y, Y[0] - (Z[0] - Z) * np.tan(np.radians(ta.get('fall_in_deg', 20.0))))   # it falls in at most this steeply to the neck, then lies on it
        Yc_ = np.interp(Z, SH['back_z'][::-1], SH['back_y'][::-1]) + hd
        lo = Z < SH['back_z'].min() + 5 * MM
        if lo.any():                                                          # (below the head's field: lie on the body's back, from the body's distance field)
            ys_ = np.linspace(-0.2, 1.2, 281); pts = np.stack([np.zeros((lo.sum(), len(ys_))), ys_[None].repeat(lo.sum(), 0), Z[lo][:, None].repeat(len(ys_), 1)], 2).reshape(-1, 3)
            dd_, _ = HR._sample(sdf, pts); inside = dd_.reshape(lo.sum(), len(ys_)) < 0
            yb_ = np.where(inside.any(1), ys_[np.where(inside, np.arange(len(ys_))[None], -1).max(1)], -1.0)
            Yc_[lo] = np.maximum(Yc_[lo], yb_ + hd[lo] + 1 * MM)
        for _ in range(3):                                                    # (a hair column bends gently: smooth, then keep it out of the body)
            Y = np.maximum(gaussian_filter1d(Y, 20.0, mode='nearest'), Yc_)
        out[nm] = dict(C=np.stack([X, Y, Z], 1), R=np.stack([hw, hd], 1), twist_deg=0.0)
        if nm == 'tail2' and ta.get('flip'):
            # John 2026-12-06 "Tuck the new tail inside the rolls", then "You have to first pull the new tail over the old one":
            # a topsy-tail flip. From the gather (on the old tail's back) the new tail goes up over the old tail and the
            # rolls' crossing, down into the opening above the crossing (the hollow, opened to the tail's width), through
            # behind the crossing on the scalp, out under it, and hangs on the neck with the old tail lying over it.
            fl = ta['flip']; t1 = out['tail']; hd0 = float(hd[0]); r_x = out['roll_left']['C'][160]; rr_x = float(np.atleast_1d(out['roll_left']['R'])[160]) if np.ndim(out['roll_left']['R']) == 1 else float(out['roll_left']['R'][160, 1])
            def sk(zmm):                                                      # the head's back surface straight behind (skin + the hair on it)
                return float(np.interp(tie[2] + zmm * MM, SH['back_z'][::-1], SH['back_y'][::-1]))
            def old_back(zmm):
                return float(np.interp(tie[2] + zmm * MM, t1['C'][::-1, 2], t1['C'][::-1, 1] + t1['R'][::-1, 1]))
            j0_ = int(np.argmin(np.abs(SH['phf'])))
            def skin(zmm):                                                    # the bare skull straight behind (the hole is parted to the scalp)
                return float(np.interp(tie[2] + zmm * MM, SH['zf'][::-1], SH['yc'] + SH['Rskin'][::-1, j0_]))
            hs = hd0 * fl['squeeze']                                          # (flattened in the hole)
            zg = -B['rolls2']['tie_below_mm']
            K = [(zg, old_back(zg) + hd0),                                   # the gather, on the old tail
                 (fl['over_z_mm'], r_x[1] + rr_x + hd0),                     # over the crossing
                 (fl['in_z_mm'], skin(fl['in_z_mm']) + hs + fl['in_lift_mm'] * MM),   # into the opening
                 (fl['behind_z_mm'], min(skin(fl['behind_z_mm']) + hs + 1 * MM, r_x[1] - rr_x - hs)),   # behind the crossing, between it and the scalp
                 (fl['out_z_mm'], skin(fl['out_z_mm']) + hs + 1 * MM)]       # out under it
            if fl.get('end_in'):
                # John 2026-12-06 "Tuck it in now": the gathered tail is short (65 mm), so it goes up over the old tail and the
                # crossing and its end is pushed down into the opening; it ends there, hidden behind the crossing
                K = K[:3] + [(fl['in_z_mm'] - fl['end_dip_mm'], skin(fl['in_z_mm'] - fl['end_dip_mm']) + hs + 1 * MM)]
                if fl.get('from_behind'):
                    # John 2026-12-06 "Back tuck, you should be able to see the rolls": the tail goes in from behind: up under
                    # the crossing, between it and the scalp, and its end comes up into the opening, the rolls over it
                    zb_ = fl['behind_z_mm']
                    g0 = (zg, skin(zg) + hd0 + 1 * MM) if fl.get('gather_under') else K[0]   # (John chose: gather under the old tail, on the neck)
                    K = [g0, (zb_, min(skin(zb_) + hs + 1 * MM, r_x[1] - rr_x - hs)), (fl['in_z_mm'], skin(fl['in_z_mm']) + hs + 1 * MM)]
            Kz = np.array([k[0] for k in K]) * MM + tie[2]; Ky = np.array([k[1] for k in K])
            ch = np.r_[0, np.cumsum(np.hypot(np.diff(Kz), np.diff(Ky)))]
            from scipy.interpolate import CubicSpline
            u = np.linspace(0, ch[-1], 160); Zf = CubicSpline(ch, Kz)(u); Yf = CubicSpline(ch, Ky)(u)
            if fl.get('end_in'):
                sa = np.r_[0, np.cumsum(np.hypot(np.diff(Zf), np.diff(Yf)))]; Lp = sa[-1] / MM
                fr = sa / sa[-1]; sq_ = np.interp(fr, [0, 0.45, 0.7, 1], [1, 1, fl['squeeze'], fl['squeeze']])
                keep = sa / MM <= ta['len_mm']                                 # (the hair ends where its length runs out)
                Zf, Yf, fr, sq_ = Zf[keep], Yf[keep], (sa[keep] / MM) / ta['len_mm'], sq_[keep]
                Cf = np.stack([np.zeros(len(Zf)), Yf, Zf], 1)
                Rf_ = np.stack([np.interp(fr, s, hw) * sq_, np.interp(fr, s, hd) * sq_], 1)
                out[nm] = dict(C=Cf, R=Rf_, twist_deg=0.0); ta['_path_mm'] = round(float(Lp), 1)
                if fl.get('gather_under'):                                    # the old tail lies over the new one (and over the gather)
                    Zo = t1['C'][:, 2]; inr = (Zo <= Cf[:, 2].max()) & (Zo >= Cf[:, 2].min() - 10 * MM)
                    o_ = np.argsort(Cf[:, 2]); top_new = np.interp(Zo, Cf[o_, 2], Cf[o_, 1] + Rf_[o_, 1])
                    need = np.where(inr, top_new + t1['R'][:, 1] + 1 * MM, -1e9); Yo = np.maximum(t1['C'][:, 1], need)
                    for _ in range(3):
                        Yo = np.maximum(gaussian_filter1d(Yo, 6.0, mode='nearest'), need)
                    t1['C'] = np.stack([t1['C'][:, 0], Yo, Zo], 1)
                continue
            Zh = np.linspace(Kz[-1], Kz[-1] - fl['hang_mm'] * MM, 120)[1:]
            Yb = np.array([sk((z_ - tie[2]) / MM) for z_ in Zh]) + hd0
            Yh = np.maximum(Yf[-1] - (Kz[-1] - Zh) * np.tan(np.radians(fl.get('fall_in_deg', 20.0))), Yb)   # (falls in at most this steeply, as the tails do)
            for _ in range(3):
                Yh = np.maximum(gaussian_filter1d(Yh, 12.0, mode='nearest'), Yb)
            Cf = np.stack([np.zeros(len(Zf) + len(Zh)), np.r_[Yf, Yh], np.r_[Zf, Zh]], 1)
            sq = np.r_[np.interp(np.arange(len(Zf)), [0, 60, 90, 130, 159], [1, 1, fl['squeeze'], fl['squeeze'], 1]), np.ones(len(Zh))]
            Rf_ = np.stack([float(hw.max()) * sq, hd0 * np.r_[np.interp(np.arange(len(Zf)), [0, 60, 90, 130, 159], [1, 1, fl['squeeze'], fl['squeeze'], 1]), np.ones(len(Zh))]], 1)
            out[nm] = dict(C=Cf, R=Rf_, twist_deg=0.0)
            # the old tail lies over the new one where both hang
            Yo = t1['C'][:, 1].copy(); Zo = t1['C'][:, 2]
            under = np.interp(Zo, Cf[::-1, 2], Cf[::-1, 1] + Rf_[::-1, 1]) + t1['R'][:, 1]
            low = Zo < Kz[-1]; Yo = np.where(low, np.maximum(Yo, under), Yo)
            for _ in range(3):
                Yo = np.where(low | (Zo < Kz[-1] + 30 * MM), np.maximum(gaussian_filter1d(Yo, 8.0, mode='nearest'), np.where(low, under, -1e9)), Yo)
            t1['C'] = np.stack([t1['C'][:, 0], np.maximum(Yo, t1['C'][:, 1]), Zo], 1)
    fa = B.get('side_fan') if B.get('stage', 5) < 4 else None
    if fa and SH.get('fan') and fa.get('band'):                               # (EXPERIMENTAL, off: the band crumples at the crossing and stands off the tail)
        # the fan's gathered end: from gather_mm out it leaves the head as one flat band a side, lands on top of the
        # crossing (pushed out of both rolls) and runs down the tail's outer face, thinning into it (its 220 mm of spare
        # length is counted in the tail's size)
        a1 = np.pi / 4 * (B['sizing']['hair_um'] / 1000.0) ** 2; A = B['sizing']['hairs_sides'] / 2 * a1 / fa['packing']
        sk2 = RegularGridInterpolator((SH['zf'][::-1], SH['phf']), SH['Rhair'][::-1], bounds_error=False, fill_value=None)
        tl = out['tail']; nt = int(np.searchsorted((tl['C'][0, 2] - tl['C'][:, 2]) / MM, fa['into_tail_mm']))
        for sg, nm in ((-1.0, 'left'), (1.0, 'right')):
            thm = SH['fan'][sg]['theta']; n = 60; v = np.linspace(0, 1, n); rho = fa.get('lead_mm', 6.0) * (1 - v)   # (the fan itself runs in under the rolls' edge to the join; the band comes out on top there)
            W = np.r_[np.full(n, fa['band_mm']), np.full(nt, fa['band_mm'])]
            th = A / W * np.r_[np.ones(n), np.interp(np.linspace(0, 1, nt), [0, 0.5, 1], [1, 0.7, 0.25])]
            Z = tie[2] + rho * np.sin(thm) * MM; r0 = sk2(np.stack([Z, np.zeros(n)], 1))
            ph = sg * rho * np.cos(thm) * MM / r0; r = sk2(np.stack([Z, ph], 1)) + 0.5 * th[:n] * MM * v
            C = np.stack([r * np.sin(ph), SH['yc'] + r * np.cos(ph), Z], 1)
            Ct = tl['C'][:nt] + np.array([sg * 0.25 * fa['band_mm'] * MM, 0, 0]) + np.array([0, 1, 0]) * (tl['R'][:nt, 1:2] + 0.5 * th[n:, None] * MM)
            C = np.r_[C, Ct]
            C = np.stack([gaussian_filter1d(C[:, j], 3.0, mode='nearest') for j in range(3)], 1)
            # on top of whatever lies under it (both rolls and the tail): the highest surface across the band's width at
            # each point of its path, smoothed along it (hair bends gently), never below that surface
            s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[:, [0, 2]], axis=0), axis=1))] / MM
            sn_ = np.linspace(0, s_[-1], int(s_[-1]) + 2); C = np.stack([np.interp(sn_, s_, C[:, j]) for j in range(3)], 1)
            W = np.interp(sn_, s_, W); th = np.interp(sn_, s_, th); top = np.full(len(C), -1e9)
            for on in ('roll_left', 'roll_right', 'tail'):
                Co = out[on]['C']; Ro = np.asarray(out[on]['R']); rx = Ro if Ro.ndim == 1 else Ro[:, 0]; ry = Ro if Ro.ndim == 1 else Ro[:, 1]
                dx = np.maximum(np.abs(C[:, None, 0] - Co[None, :, 0]) - 0.5 * W[:, None] * MM, 0.0); dz = np.abs(C[:, None, 2] - Co[None, :, 2])
                q = (dx / rx[None]) ** 2 + (dz / np.maximum(ry[None], 3 * MM)) ** 2 if on != 'tail' else (dx / rx[None]) ** 2 + (dz / (2 * MM)) ** 2
                top = np.maximum(top, np.where(q < 1, Co[None, :, 1] + ry[None] * np.sqrt(np.clip(1 - q, 0, 1)), -1e9).max(1))
            need = top + 0.5 * th * MM
            Y = np.maximum(C[:, 1], need)
            for _ in range(3):
                Y = np.maximum(gaussian_filter1d(Y, 3.0, mode='nearest'), need)
            C = np.stack([C[:, 0], Y, C[:, 2]], 1)
            phc = np.arctan2(C[:, 0], C[:, 1] - SH['yc']); rad = np.stack([np.sin(phc), np.cos(phc), np.zeros(len(C))], 1)
            out['gather_' + nm] = dict(C=C, R=np.stack([0.5 * W * MM, 0.5 * th * MM], 1), twist_deg=0.0, normal=rad, turn=np.zeros(len(C)),
                                       hug=np.full(len(C), 1.0 / (B['rolls']['R_mm'] * MM)), free=True)        # (free: it keeps its own path, off the skull)
    return out


def fan_layer(SH, F, B):
    """The pulled sides as a taut sheet over the rolls (John 2026-12-06 "this needs to go over, look at panel 3"). On the
    fan's grid: the surface under it (hair, or the roll tubes where they lie there: each tube's outer face along the
    head's radial ray) plus the fan's thickness, then pulled taut along each ray to the gather (the upper hull of
    (rho, radius) with the gather point), so the hair spans from the rolls' tops straight to the hands."""
    fi = SH['fan']; g = fi['grid']; fa = B['side_fan']; PH, ZZ, Rf = g['PH'], g['ZZ'], g['Rf']; cov = g['cover']; yc = g['yc']
    under = g['R'].copy()
    from scipy.spatial import cKDTree
    for nm in ('roll_left', 'roll_right'):
        if nm not in F:
            continue
        C = F[nm]['C']; R = np.asarray(F[nm]['R']); R = R if R.ndim == 1 else R[:, 1]
        if F[nm].get('flat') is not None:
            R = np.maximum(R, F[nm]['R'])
        q = C - np.array([0, yc, 0]); phc = np.arctan2(q[:, 0], q[:, 1]); rc = np.hypot(q[:, 0], q[:, 1])
        k = R > 0.5 * MM; phc, rc, zc, R = phc[k], rc[k], C[k, 2], R[k]
        tr = cKDTree(np.stack([zc, rc * phc], 1)); idx = np.where(cov)
        pts = np.stack([ZZ[idx], Rf[idx] * PH[idx]], 1)
        nb = tr.query_ball_point(pts, r=float(R.max()))
        top = np.full(len(pts), -1e9)
        for i_, lst in enumerate(nb):
            if lst:
                l_ = np.asarray(lst); d2 = (pts[i_, 0] - zc[l_]) ** 2 + (pts[i_, 1] - rc[l_] * phc[l_]) ** 2
                ok = d2 < R[l_] ** 2
                if ok.any():
                    top[i_] = (rc[l_][ok] + np.sqrt(R[l_][ok] ** 2 - d2[ok])).max()
        under[idx] = np.maximum(under[idx], top)
    Rl = under + (g['t'] + fa.get('clear_mm', 1.0)) * MM
    rho, th = fi['rho'], fi['th']; r_g = fi.get('r_g', float(Rf[np.unravel_index(np.argmin(np.abs(ZZ - ZZ.mean())), ZZ.shape)]))
    tbin = np.round(np.degrees(th) / 2.0).astype(int)
    def hull_up(xs, ys):
        hx, hy = [], []
        for x_, y_ in zip(xs, ys):
            while len(hx) >= 2 and (hx[-1] - hx[-2]) * (y_ - hy[-2]) - (hy[-1] - hy[-2]) * (x_ - hx[-2]) >= 0:
                hx.pop(); hy.pop()
            hx.append(x_); hy.append(y_)
        return np.array(hx), np.array(hy)
    Rt = Rl.copy()
    for sg in (-1.0, 1.0):
        sm = cov & ((np.sign(PH) == sg) | (PH == 0))
        for b in np.unique(tbin[sm]):
            mb = sm & (tbin == b); rr_ = rho[mb]; o = np.argsort(rr_)
            hx, hy = hull_up(np.r_[0.0, rr_[o]], np.r_[r_g, Rl[mb][o]])
            Rt[mb] = np.maximum(Rl[mb], np.interp(rr_, hx, hy))
    Pp = np.stack([Rt * np.sin(PH), yc + Rt * np.cos(PH), ZZ], 2)
    Nn = np.cross(np.gradient(Pp, axis=1), np.gradient(Pp, axis=0)); Nn /= np.maximum(np.linalg.norm(Nn, axis=2, keepdims=True), 1e-12)
    rad = np.stack([np.sin(PH), np.cos(PH), np.zeros_like(PH)], 2); Nn *= np.sign((Nn * rad).sum(2, keepdims=True) + 1e-9)
    alb = fi['alb']
    SH['E'] = np.r_[np.broadcast_to(np.asarray(SH.get('E', 2)), (len(SH['P']),)), np.full(int(cov.sum()), 3)]
    SH['P'] = np.r_[SH['P'], Pp[cov]]; SH['N'] = np.r_[SH['N'], Nn[cov]]; SH['A'] = np.r_[SH['A'], alb[cov]]
    fi['over_R'] = Rt; fi['under_R'] = under
    return SH


def radial_body(sdf, HR, tie, yc, dphi=1.0, dz=1.0):
    """The body's radius from the vertical axis (x 0, y yc) on a (z, azimuth) grid: azimuth 0 is straight back, +x at
    +90. NaN where the ray misses."""
    ph = np.radians(np.arange(-180.0, 180.0, dphi)); zz = tie[2] + np.arange(RZ[1], RZ[0] - 1e-9, -dz) * MM
    PH, ZZ = np.meshgrid(ph, zz); D = np.stack([np.sin(PH).ravel(), np.cos(PH).ravel(), np.zeros(PH.size)], 1)
    A = np.stack([np.zeros(PH.size), np.full(PH.size, yc), ZZ.ravel()], 1)
    r = np.full(PH.size, 1.2); live = np.ones(PH.size, bool); hit = np.zeros(PH.size, bool)
    for _ in range(120):
        idx = np.where(live)[0]
        if not len(idx):
            break
        d, _g = HR._sample(sdf, A[idx] + r[idx, None] * D[idx]); got = d < 0.0006
        hit[idx[got]] = True; live[idx[got]] = False
        r[idx[~got]] -= np.maximum(d[~got], 0.0015); live[idx[r[idx] < 0.0]] = False
    return dict(R=np.where(hit, r, np.nan).reshape(PH.shape), ph=ph, z=zz, yc=yc)


def sheet_surface(rb, B, tie, scalp_tree, fine=0.4):
    """The hair's sheet as a surface on a fine (z, azimuth) grid: points, normals, a mask, and the un-notched radius
    (what the tail lies on).
      above the parting   the scalp raised by sheet.over_scalp
      the drape           from the parting down to the rolls' line: the skin raised by sheet.over_hair (pulled to the tie)
      the hollow          the V over the join, down at hollow.floor
      the hair left down  below the rolls' line it HANGS: its radius never comes back in under the head's widest
                          point above it (a hanging sheet is plumb), raised by left_down.over_scalp"""
    from scipy.ndimage import gaussian_filter, zoom
    R = rb['R']; ph, zz, yc = rb['ph'], rb['z'], rb['yc']; miss = np.isnan(R)
    Rs = np.where(miss, 0.0, R); wgt = gaussian_filter((~miss).astype(float), 2.0, mode=('nearest', 'wrap'))
    Rs = gaussian_filter(Rs, 2.0, mode=('nearest', 'wrap')) / np.maximum(wgt, 1e-6)       # (takes the field's lumps out)
    k = max(1, int(round((zz[0] - zz[1]) / MM / fine)))
    Rf = zoom(Rs, k, order=1, mode='nearest'); mf = zoom(miss.astype(float), k, order=1, mode='nearest') > 0.3
    phf = np.linspace(ph[0], ph[-1] + (ph[1] - ph[0]) * (k - 1) / k, Rf.shape[1]); zf = np.linspace(zz[0], zz[-1], Rf.shape[0])
    PH, ZZ = np.meshgrid(phf, zf)
    skin = np.stack([Rf * np.sin(PH), yc + Rf * np.cos(PH), ZZ], 2)
    dn, _ = scalp_tree.query(skin.reshape(-1, 3)); scalp = (dn.reshape(PH.shape) < 7 * MM) & ~mf
    x = (skin[..., 0] - tie[0]) / MM; z = (ZZ - tie[2]) / MM; back = np.cos(PH) > 0
    ipart = int(np.argmin(np.abs(zf - HU.SECTION_Z)))
    col = scalp[max(ipart - 12, 0):ipart + 1].any(0)                          # columns that have hair at the parting
    top = scalp & (ZZ > HU.SECTION_Z)
    below = (ZZ <= HU.SECTION_Z) & col[None, :] & ~mf
    part = (HU.SECTION_Z - tie[2]) / MM
    ro, ro2 = B['rolls'], B['rolls2']; t2 = ro2['tie_below_mm']
    zs = np.minimum(roll_z_mm(PH, ro) - ro['radius_outer_mm'], part)          # first section: pulled up to the first rolls
    zs = np.where(np.abs(PH) >= np.radians(ro['start_az_deg']), part, zs)
    zs2 = np.minimum(roll_z_mm(PH, ro2) - t2 - ro2['radius_outer_mm'], zs)     # the sides: pulled to the side rolls
    if B.get('stage', 5) < 4:
        zs2 = np.full_like(zs, -1e9)                                          # step 2: the sides are not taken up yet
    drape = below & (z > zs)
    mid = below & ~drape & (z > zs2)                                          # combed back to the second tie
    under = below & ~drape & ~mid                                             # under the side rolls
    bare = under & ~((dn.reshape(PH.shape) < 14 * MM) & ~mf)                                                     # skin with no hair growing (the neck): bare
    combed = under & (dn.reshape(PH.shape) < 14 * MM) & ~mf                                                    # hair growing under the roll line is combed UP into it: a thin layer
    u = np.clip((part - z) / 15.0, 0, 1)                                      # (thicknesses blend: no lip at the parting)
    off = np.where(top, B['sheet']['over_scalp_mm'], B['sheet']['over_scalp_mm'] + (B['sheet']['over_hair_mm'] - B['sheet']['over_scalp_mm']) * u)
    off = np.where(mid, B['left_down']['over_scalp_mm'], off)
    off = np.where(combed, B['left_down']['combed_up_mm'], off)
    off = np.where(bare, 0.0, off) * MM
    R0 = Rf + off
    if B.get('stage', 5) < 4 and not B.get('side_fan'):
        # step 2: the side hair is a second sheet under the plates (John 2026-12-06 "Add a second sheet of hair beneath the
        # current plates for the sides"). It lies on the scalp under them, and below the head's widest point it hangs plumb
        # as a curtain each side of the neck, down to its length; the nape between the curtains is bare (panel 2).
        cu = B['side_sheet']; aph = np.abs(PH)
        gat = B.get('side_pull') or B.get('side_locks')                       # (John: pulled back, no hanging curtain)
        if gat:
            cu = dict(cu, hang_mm=-max(0.0, gat['root_layer_to_mm']))
        Rh = np.maximum.accumulate(np.where(z <= zs, Rf, 0.0), axis=0)
        # John 2026-12-06 "The sides are too full to be gathered, look at the picture": panel 2's side hair is one loose lock
        # a side at the head's edge that narrows to a wispy end, not a slab. Below taper_from the curtain narrows toward
        # centre_deg (to 15% of its width at its end), and flare_mm swings it out over the shoulder.
        tp = np.clip((-cu.get('taper_from_mm', 1e9) - z) / max(cu['hang_mm'] - cu.get('taper_from_mm', 1e9), 1e-6), 0, 1) * 0.85 if 'taper_from_mm' in cu else 0.0
        pc = np.radians(cu.get('centre_deg', 0.5 * (cu['from_deg'] + cu['to_deg'])))
        lo = np.radians(cu['from_deg']) + (pc - np.radians(cu['from_deg'])) * tp; hi = np.radians(cu['to_deg']) - (np.radians(cu['to_deg']) - pc) * tp
        inside = (aph >= lo) & (aph <= hi) & (z > -cu['hang_mm'])
        soft = np.clip((aph - lo) / np.radians(8), 0, 1) * np.clip((hi - aph) / np.radians(8), 0, 1) * np.clip((z + cu['hang_mm']) / 15.0, 0, 1)
        Rh_flare = cu.get('flare_mm', 0.0) * MM * np.clip(-z / 60.0, 0, 1) ** 2 * (3 - 2 * np.clip(-z / 60.0, 0, 1)) * np.clip((aph - np.radians(cu['from_deg'])) / max(np.radians(90 - cu['from_deg']), 1e-6), 0, 1)   # (the inner edge hangs plumb, the outer swings out)
        curtain = mid & inside
        if gat:
            curtain = mid & (dn.reshape(PH.shape) < 6 * MM) & ~mf & (aph >= np.radians(cu['from_deg']))   # (the combed layer only where hair grows)
            inside = curtain
        R0 = np.where(curtain, (Rf + B['left_down']['combed_up_mm'] * MM) if gat else (Rh + Rh_flare + cu['th_mm'] * MM * np.sqrt(soft)), R0)
        bare = bare | (mid & ~inside)
        mid = curtain
    fan_info = None
    if B.get('stage', 5) < 4 and B.get('side_fan'):
        # John 2026-12-06 "properly model the sides so you can pull it back" (third correction; diagnosis
        # step2-sides-diagnosis.png), then chose "Straight back, over the crossing". The side hair is modelled from where it
        # grows: every side root (the creator's roots under the roll line) sends its hair straight over the head to the
        # gather point at the join. On the unrolled head (arc round from behind, mm over the join) that is a fan in polar
        # coordinates (rho, theta) about the gather point: the hair through (rho, theta) is the hair rooted further out on
        # the same ray, so the sheet starts at nothing at its outer edge and thickens inward:
        #     thickness = hairs per radian beyond rho * a_hair / packing / max(rho, gather_mm)
        fa = B['side_fan']; rt = scalp_tree.data; a1 = np.pi / 4 * (B['sizing']['hair_um'] / 1000.0) ** 2
        rph = np.arctan2(rt[:, 0], rt[:, 1] - yc); rz = (rt[:, 2] - tie[2]) / MM; rr = np.hypot(rt[:, 0], rt[:, 1] - yc) / MM
        sd = (np.abs(rph) < np.radians(fa['max_az_deg'])) & (rz < np.minimum(roll_z_mm(rph, ro) - ro['radius_outer_mm'], part))
        tb = np.radians(np.arange(-40.0, 92.0, 2.0)); rbins = np.arange(0.0, 182.0, 2.0)
        zg = fa.get('gather_below_mm', 0.0)                                   # (John: "I don't see the second tail": the fan gathers at its own tie, under the join)
        ag = Rf / MM * np.abs(PH); rho_g = np.hypot(ag, z + zg); th_g = np.arctan2(z + zg, ag)
        from scipy.interpolate import RegularGridInterpolator as RGI
        tfan = np.zeros_like(Rf); fan_info = {}
        for sg in (-1.0, 1.0):
            m = sd & (np.sign(rph) == sg); w = B['sizing']['hairs_sides'] / 2 / max(int(m.sum()), 1)
            H, _, _ = np.histogram2d(np.arctan2(rz[m] + zg, rr[m] * np.abs(rph[m])), np.hypot(rr[m] * np.abs(rph[m]), rz[m] + zg), bins=(tb, rbins)); H = gaussian_filter(H * w, (fa['smooth_deg'] / 2.0, 2.0), mode='constant')
            N = np.cumsum(H[:, ::-1], axis=1)[:, ::-1] / (tb[1] - tb[0])        # hairs per radian rooted at or beyond rho
            f = RGI((0.5 * (tb[1:] + tb[:-1]), rbins[:-1]), N, bounds_error=False, fill_value=0.0)
            side = (np.sign(PH) == sg) | (PH == 0)
            t_ = f(np.stack([th_g, rho_g], 2)) * a1 / fa['packing'] / np.maximum(rho_g, fa['gather_mm'])
            tfan = np.where(side, t_, tfan)
            thm = float(np.average(np.arctan2(rz[m], rr[m] * np.abs(rph[m])), weights=None))
            fan_info[sg] = dict(theta=thm, hairs=float(H.sum()), roots=int(m.sum()))
        fanr = (tfan > fa['edge_mm']) & (z <= zs) & (z >= -zg - 2) & ~mf & (np.abs(PH) < np.radians(fa['max_az_deg']))   # (down to the gather: below it there is no pulled hair)
        Rfan = Rf + (fa['root_pile_mm'] * np.clip(tfan / (4 * fa['edge_mm']), 0, 1) + tfan) * MM
        if fa.get('taut', True):
            # pulled tight, each hair is a straight string from where it leaves the head to the hands: it bridges the hollow
            # under the occiput instead of following the skin into the neck (panel 3: the sides span in the air to the
            # gather). Along each ray from the gather the surface is the upper hull of the head (rho, radius) and the gather
            # point (0, r_g); r_g = the skin straight behind at the gather's height + gather_off_mm (the tails it lies over).
            i_g = int(np.argmin(np.abs(zf - (tie[2] - zg * MM)))); j0 = int(np.argmin(np.abs(phf)))
            r_g = Rf[i_g, j0] + fa.get('gather_off_mm', 20.0) * MM
            tbin = np.round(np.degrees(th_g) / 2.0).astype(int)
            def hull_up(xs, ys):
                hx, hy = [], []
                for x_, y_ in zip(xs, ys):
                    while len(hx) >= 2 and (hx[-1] - hx[-2]) * (y_ - hy[-2]) - (hy[-1] - hy[-2]) * (x_ - hx[-2]) >= 0:
                        hx.pop(); hy.pop()
                    hx.append(x_); hy.append(y_)
                return np.array(hx), np.array(hy)
            Rt = Rfan.copy()
            for sg in (-1.0, 1.0):
                sidem = fanr & ((np.sign(PH) == sg) | (PH == 0))
                for b in np.unique(tbin[sidem]):
                    mb = sidem & (tbin == b); rr_ = rho_g[mb]; o = np.argsort(rr_)
                    hx, hy = hull_up(np.r_[0.0, rr_[o]], np.r_[r_g, Rfan[mb][o]])
                    Rt[mb] = np.maximum(Rfan[mb], np.interp(rr_, hx, hy))
            Rfan = Rt
            fan_info['r_g'] = r_g
        R0 = np.where(fanr, Rfan, np.where(mid | combed, Rf, R0))
        bare = (bare | mid | combed) & ~fanr; mid = fanr; below = below | fanr
        fan_info['t_mm'] = tfan; fan_info['region'] = fanr; fan_info['rho'] = rho_g; fan_info['th'] = th_g
        fan_info['alb'] = CLAY_HAIR * (1 - 0.12 * (0.5 + 0.5 * np.cos(np.degrees(th_g) / fa.get('strand_deg', 3.0) * 2 * np.pi)) ** 2)   # (strand lines run to the gather)
    Rn = R0
    for ho, zt in ((B['hollow'], 0.0), (B['hollow2'], -t2)):
        zh = z - zt; reg = ((drape | top) if zt == 0 else mid) & back
        inh = reg & (zh > 0) & (zh < ho['top_mm']) & (np.abs(x) < ho['half_width_per_mm_up'] * zh)
        e1 = np.clip((ho['half_width_per_mm_up'] * zh - np.abs(x)) / (0.6 * ho['half_width_per_mm_up'] * np.maximum(zh, 1e-6) + 2.0), 0, 1); e2 = np.clip((ho['top_mm'] - zh) / (0.45 * ho['top_mm']), 0, 1)
        edge = e1 * e1 * (3 - 2 * e1) * e2 * e2 * (3 - 2 * e2)                # (a soft V that fades out upward)
        Rn = np.where(inh, Rn + (Rf + ho['floor_mm'] * MM - Rn) * edge, Rn)
    below = below & ~bare
    mask = top | below
    Rn = np.where(mask, Rn, Rf)
    Pp = np.stack([Rn * np.sin(PH), yc + Rn * np.cos(PH), ZZ], 2)
    Nn = np.cross(np.gradient(Pp, axis=1), np.gradient(Pp, axis=0)); Nn /= np.maximum(np.linalg.norm(Nn, axis=2, keepdims=True), 1e-12)
    rad = np.stack([np.sin(PH), np.cos(PH), np.zeros_like(PH)], 2); Nn *= np.sign((Nn * rad).sum(2, keepdims=True) + 1e-9)
    i0 = int(np.argmin(np.abs(phf)))
    alb = np.full(Pp.shape[:2], CLAY_HAIR)
    if fan_info:
        alb = np.where(fan_info['region'], fan_info['alb'], alb)
    if fan_info and B['side_fan'].get('over_rolls'):
        # John 2026-12-06 "this needs to go over, look at panel 3": the pulled sides cross OVER the rolls (panel 3 shows the
        # rolls only in the middle V, the side hair covering their outer runs). The covered area: up to the roll line plus
        # the roll and cover_up_mm, from cover_from_mm round from centre outward, down to the gather. Its shape over the
        # rolls is made after the rolls exist (fan_layer), so the rolls still sit on the head, not on the fan.
        fa = B['side_fan']; zlr = roll_z_mm(PH, ro)
        cov = (z <= zlr + ro['radius_outer_mm'] + fa['cover_up_mm']) & (Rf / MM * np.abs(PH) >= (np.maximum(z + fa['gather_below_mm'], 0) / np.tan(np.radians(fa['v_deg'])) if 'v_deg' in fa else fa['cover_from_mm'])) & (z >= -fa['gather_below_mm'] - 2) & ~mf & (np.abs(PH) < np.radians(fa.get('cover_max_az_deg', fa['max_az_deg'])))
        cov = cov | fan_info['region']
        if 'lower_deg' in fa:                                                 # (the pulled sheet's lower edge rises from the gather: what lies under it shows)
            arc_ = Rf / MM * np.abs(PH)
            cov = cov & ((z + fa['gather_below_mm']) >= arc_ * np.tan(np.radians(fa['lower_deg'])) + fa.get('lower_off_mm', 0.0) * np.clip(arc_ / 30.0, 0, 1))
        fan_info.update(grid=dict(PH=PH, ZZ=ZZ, R=Rn, cover=cov, t=np.maximum(fan_info['t_mm'], fa['cover_th_mm']), yc=yc, Rf=Rf))
    return dict(A=alb[mask], P=Pp[mask], N=Nn[mask], back_z=zf, back_y=yc + R0[:, i0], Rhair=R0, Rskin=Rf, zf=zf, phf=phf, yc=yc, fan=fan_info)


def draw_view(head, B, F, SH, tie, az, xbox, size):  # noqa: C901
    r, up, f = basis(az); h, w = head['shape']
    P0 = head['P'].astype(float); N0 = head['N'].astype(float); hit = head['hit']
    depth = np.full(h * w, 1e9); alb = np.full(h * w, 1.0); nrm = np.zeros((h * w, 3)); kind = np.zeros(h * w, int)
    depth[hit] = head['t'][hit]; alb[hit] = CLAY_HEAD; nrm[hit] = N0[hit]; kind[hit] = 1
    elem = np.zeros(h * w, int); elem[hit] = 1                              # (design element per pixel, for the colour-coded pass)
    px_u = (xbox[1] - xbox[0]) * MM / (w - 1)

    def splat(Pp, Nn, a, k_, e=8):
        e = np.broadcast_to(np.asarray(e), (len(Pp),))
        q = Pp - tie; sx = q @ r; sz = q @ up; d = q @ f + 1.2
        ix = np.round((sx - xbox[0] * MM) / px_u).astype(int); iy = np.round((ZBOX[1] * MM - sz) / px_u).astype(int)
        for dx in (0, 1):
            for dy in (0, 1):
                jx, jy = ix + dx, iy + dy; ok = (jx >= 0) & (jx < w) & (jy >= 0) & (jy < h) & ((Nn @ f) < 0.15)
                pid = jy[ok] * w + jx[ok]; dd = d[ok]; o = np.lexsort((dd, pid)); pid, dd = pid[o], dd[o]
                first = np.r_[True, pid[1:] != pid[:-1]]; pid, dd, src = pid[first], dd[first], np.where(ok)[0][o][first]
                win = dd < depth[pid]
                depth[pid[win]] = dd[win]; alb[pid[win]] = a[src[win]]; nrm[pid[win]] = Nn[src[win]]; kind[pid[win]] = k_; elem[pid[win]] = e[src[win]]
    if not os.environ.get('BO_NO_SHEET'):
        splat(SH['P'], SH['N'], SH.get('A', np.full(len(SH['P']), CLAY_HAIR)), 2, SH.get('E', 2))
    for nm, fm in F.items():
        if fm.get('flat') is not None:
            fz = fm['flat']; from scipy.interpolate import RegularGridInterpolator
            sk_ = RegularGridInterpolator((SH['zf'][::-1], SH['phf']), SH['Rskin'][::-1], bounds_error=False, fill_value=None)
            s0_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fz['C'], axis=0), axis=1))]; sn_ = np.linspace(0, s0_[-1], int(s0_[-1] / (0.3 * MM)) + 2)
            fz = dict(fz, C=np.stack([np.interp(sn_, s0_, fz['C'][:, j]) for j in range(3)], 1), n=np.stack([np.interp(sn_, s0_, fz['n'][:, j]) for j in range(3)], 1),
                      w=np.interp(sn_, s0_, fz['w']), r=np.interp(sn_, s0_, fz['r']))                                # (rows closer than a pixel: no gaps)
            Cs = fz['C']; T_ = np.gradient(Cs, axis=0); T_ /= np.linalg.norm(T_, axis=1, keepdims=True)
            a_ = np.cross(T_, fz['n']); a_ /= np.maximum(np.linalg.norm(a_, axis=1, keepdims=True), 1e-9)
            pref = np.array([-fz['side'] * 0.5, 0, 1.0]); a_ *= np.sign(a_ @ pref + 1e-9)[:, None]   # toward the sheet: up and in
            # John 2026-12-06 "Merge the two properly, the plate and the roll": one surface. Across the roll line (a = 0) the
            # height over the skull is the soft union of the sheet (th, on the inner side, rounded at its inner edge) and the
            # rod (a circle of radius r standing on the skull at the line), so the sheet's top runs up over the rod in one
            # piece. Soft union: smax(a, b) = (a + b + sqrt((a - b)^2 + k^2)) / 2 with k = 4 mm.
            rmax, wmax = fz['r'].max(), fz['w'].max(); k_ = 4 * MM
            na = int((rmax + wmax) / (0.3 * MM)) + 2; acr = np.linspace(-rmax, wmax, na)
            A = acr[None, :]; w_ = fz['w'][:, None]; r_ = fz['r'][:, None]; th_ = fz['th']
            ein = np.clip((w_ - A) / (0.5 * th_), 0, 1); hs = np.where((A >= -0.5 * th_) & (A <= w_), th_ * np.sqrt(ein), 0.0)
            hr = np.where(np.abs(A) < r_, r_ + np.sqrt(np.maximum(r_ ** 2 - A ** 2, 0)), 0.0)
            hh = 0.5 * (hs + hr + np.sqrt((hs - hr) ** 2 + k_ ** 2)) - 0.5 * k_
            valid = (hh > 0.3 * MM) & (A >= -r_ * 0.999) & (A <= w_)
            G = Cs[:, None] + a_[:, None] * A[..., None]
            q = G - np.array([0, SH['yc'], 0]); phq = np.arctan2(q[..., 0], q[..., 1])
            rr = sk_(np.stack([G[..., 2].ravel(), phq.ravel()], 1)).reshape(phq.shape) + B['left_down']['over_scalp_mm'] * MM + hh
            G = np.stack([rr * np.sin(phq), SH['yc'] + rr * np.cos(phq), G[..., 2]], 2)
            Ng = np.cross(np.gradient(G, axis=1), np.gradient(G, axis=0)); Ng /= np.maximum(np.linalg.norm(Ng, axis=2, keepdims=True), 1e-12)
            radq = np.stack([np.sin(phq), np.cos(phq), 0 * phq], 2); Ng *= np.sign((Ng * radq).sum(2, keepdims=True) + 1e-9)
            sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Cs, axis=0), axis=1))][:, None] / MM
            onrod = np.clip((hr - hs) / (2 * MM), 0, 1)                            # strands along the sheet, twisted on the rod
            st_sheet = (0.5 + 0.5 * np.cos(2 * np.pi * A / MM / 7.0)) ** 2
            ang = np.arctan2(np.maximum(hh - r_, -r_), A); st_rod = (0.5 + 0.5 * np.cos(7 * (ang - sl * np.tan(np.radians(abs(fm['twist_deg']))) / np.maximum(r_ / MM, 1)))) ** 3
            alb_f = CLAY_HAIR * (1 - 0.12 * (1 - onrod) * st_sheet - 0.22 * onrod * st_rod)
            ok_ = valid & np.isfinite(G).all(2)
            splat(G[ok_], Ng[ok_], alb_f[ok_], 3, ELEM.get(nm, 8))
        df = fm.get('draw_from', 0)                                             # (a merged roll: its tube is drawn only past the join)
        if df is None:
            continue                                                          # (it ends inside the tail)
        Pp, Nn, s, th, Rr, tq, yb = tube(fm['C'][df:], fm['R'][df:], normal=fm.get('normal'), turn=fm.get('turn'), hug=fm.get('hug'), cap0=(df == 0))
        if fm.get('turn') is not None and not fm.get('free'):
            # where the ribbon lies flat it lies ON the hair: each point goes to the hair's surface under it plus its height in
            # the section, so the sheet follows the skull's curves both ways (blended out as it turns over into the rod)
            from scipy.interpolate import RegularGridInterpolator
            sf = RegularGridInterpolator((SH['zf'][::-1], SH['phf']), SH['Rskin'][::-1], bounds_error=False, fill_value=None)   # (on the skull: the hair left down comes out from under it)
            q = Pp - np.array([0, SH['yc'], 0]); phq = np.arctan2(q[:, 0], q[:, 1]); rq = np.hypot(q[:, 0], q[:, 1])
            fl = np.cos(tq) ** 4; rt = sf(np.stack([Pp[:, 2], phq], 1)) + B['left_down']['over_scalp_mm'] * MM + yb
            rn = fl * rt + (1 - fl) * rq
            Pp = np.stack([rn * np.sin(phq), SH['yc'] + rn * np.cos(phq), Pp[:, 2]], 1)
            G = Pp.reshape(tube.shape + (3,))                                   # normals from the laid surface itself
            Ng = np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1)).reshape(-1, 3)
            Ng /= np.maximum(np.linalg.norm(Ng, axis=1, keepdims=True), 1e-12); Ng *= np.sign((Ng * Nn).sum(1, keepdims=True) + 1e-9)
            Nn = np.where((fl > 0.5)[:, None], Ng, Nn)                           # (the turned part keeps the tube's own normals)
            ok_ = np.isfinite(Pp).all(1); Pp, Nn, s, th, Rr, tq = Pp[ok_], Nn[ok_], s[ok_], th[ok_], Rr[ok_], tq[ok_]
        if fm.get('turn') is not None:                                         # the ribbon's strands run along it and turn with it
            fl = np.cos(tq) ** 2
            a = CLAY_HAIR * (1 - 0.22 * (0.5 + 0.5 * np.cos(9 * th)) ** 3 * (0.4 + 0.6 * fl) - 0.22 * (1 - fl) * (0.5 + 0.5 * np.cos(7 * (th - s * np.tan(np.radians(abs(fm['twist_deg']))) / np.maximum(Rr, 1e-9)))) ** 3)
        elif fm['twist_deg']:
            ph = th - s * np.tan(np.radians(fm['twist_deg'])) / np.maximum(Rr, 1e-9)        # (the strand line: Hearle's helix)
            a = CLAY_HAIR * (1 - 0.22 * (0.5 + 0.5 * np.cos(7 * ph)) ** 3)
        else:
            a = CLAY_HAIR * (1 - 0.15 * (0.5 + 0.5 * np.cos(12 * th)) ** 3)
        splat(Pp, Nn, a, 3, ELEM.get(nm, 8))
    D = depth.reshape(h, w); bgm = D > 1e8
    from scipy.ndimage import gaussian_filter
    Df = np.where(bgm, np.nan, D); fill = np.nanmax(Df); Dz = np.where(bgm, fill, D)
    sig = 7 * MM / px_u
    ao = np.clip((Dz - gaussian_filter(Dz, sig)) / (6 * MM), 0, 1)                           # deeper than its surroundings: in shadow
    Lv = np.array([-0.35, 0.0, 0.55]) - 0.75 * f; Lv /= np.linalg.norm(Lv)
    lam = np.clip(nrm @ Lv, 0, 1).reshape(h, w)
    img = alb.reshape(h, w) * (0.32 + 0.68 * lam) * (1 - 0.6 * ao)
    img = np.where(bgm, 0.96, img)
    if B.get('color_pass') or os.environ.get('BO_COLOR'):
        # project rule: a colour-coded draft pass, one flat colour per design element (not materials or anatomy)
        col = np.array([ELEM_RGB.get(i, (0.8, 0.8, 0.8)) for i in range(16)])[elem.reshape(h, w)]
        img = col * ((0.45 + 0.55 * lam) * (1 - 0.5 * ao))[..., None]
        img = np.where(bgm[..., None], 0.96, img)
    return (np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8), kind.reshape(h, w)


def main():
    a = sys.argv[1:]; inp, asset, bfile, out = a[:4]
    size = int(a[a.index('--size') + 1]) if '--size' in a else 520
    tm = {}; t0 = time.time()
    S = np.load(inp, allow_pickle=True); tie = np.asarray(S['tie'], float); head, cache = str(S['head']), str(S['cache'])
    B = size_tubes(json.load(open(bfile)))
    global ZBOX
    ZBOX = tuple(B.get('zbox_mm', ZBOX))                                     # (a longer tail needs a taller frame)
    import root_solve as RS
    from scipy.spatial import cKDTree
    HR = RS.HR; sdf = HU.body_sdf(head, cache)
    roots = SC.cached(cache, 'bo-roots', (os.path.getsize(asset), os.path.basename(asset)), lambda: np.array([s[0] for s in HU.load_asset(asset)[0]]))
    tree = cKDTree(roots); tm['load_s'] = round(time.time() - t0, 1)
    t1 = time.time()
    ys = np.linspace(-0.8, 0.9, 400); dd, _g = HR._sample(sdf, np.stack([np.zeros(400), ys, np.full(400, tie[2] - 40 * MM)], 1))
    yc = float(ys[dd < 0].mean())                                             # the axis: through the neck's middle
    rb = SC.cached(cache, 'bo-radial', (SC.arr_key(tie), head, round(yc, 4), RZ, SC.src_key(inspect.getsource(radial_body))), lambda: radial_body(sdf, HR, tie, yc), keep=4)
    tm['radial_s'] = round(time.time() - t1, 1); t1 = time.time()
    global BACK_R
    zr = (rb['z'] - tie[2]) / MM; band = (zr > 0) & (zr < 60); Rb = np.nanmean(rb['R'][band], axis=0) / MM + B['sheet']['over_hair_mm']
    i0 = np.argmin(np.abs(rb['ph'])); BACK_R = (np.abs(rb['ph'][i0:]), 0.5 * (Rb[i0:] + Rb[i0::-1][:len(rb['ph']) - i0]))
    SH = sheet_surface(rb, B, tie, tree); tm['sheet_s'] = round(time.time() - t1, 1); t1 = time.time()
    F = forms(B, tie, sdf, HR, SH); tm['forms_s'] = round(time.time() - t1, 1)
    if SH.get('fan') and 'grid' in SH['fan']:
        SH = fan_layer(SH, F, B)
        from scipy.interpolate import RegularGridInterpolator as _RGI          # forms that lie ON the pulled sheet (its rolled edge) are seated on it
        g_ = SH['fan']['grid']; top_ = np.where(g_['cover'], SH['fan']['over_R'], g_['R']); zz_ = g_['ZZ'][:, 0]; o_ = np.argsort(zz_)
        it_ = _RGI((zz_[o_], g_['PH'][0]), top_[o_], bounds_error=False, fill_value=None)
        for nm_, f_ in F.items():
            if 'on_fan' in f_:
                C_ = f_['C']; q_ = C_ - np.array([0, g_['yc'], 0]); ph_ = np.arctan2(q_[:, 0], q_[:, 1]); r_ = np.asarray(f_['R']); r_ = r_ if r_.ndim == 1 else r_[:, 1]
                T_ = it_(np.stack([C_[:, 2], ph_], 1)) + r_ * (1 - f_['on_fan']); k_ = np.linspace(0, 1, len(T_))
                from scipy.ndimage import gaussian_filter1d as _g1                  # a twisted strand is taut: a straight run between its seated ends,
                L_ = T_[0] + (T_[-1] - T_[0]) * k_                                  # lifted smoothly only where the sheet under it stands higher
                rn_ = L_ + 1.2 * _g1(np.maximum(T_ - L_, 0), 8.0, mode='nearest'); f_['C'] = np.stack([rn_ * np.sin(ph_), g_['yc'] + rn_ * np.cos(ph_), C_[:, 2]], 1)
    from PIL import Image, ImageDraw
    tiles = []; t1 = time.time(); tm['head_march_s'] = 0.0; kinds = {}
    for az, label, xbox in VIEWS:
        t2 = time.time()
        hd = SC.cached(cache, 'bo-head', (SC.arr_key(tie), head, az, xbox, ZBOX, size, SC.src_key(inspect.getsource(march_head))), lambda: march_head(sdf, HR, tie, az, xbox, size), keep=8)
        tm['head_march_s'] += round(time.time() - t2, 1)
        img, kind = draw_view(hd, B, F, SH, tie, az, xbox, size); kinds[label] = kind
        tiles.append((Image.fromarray(img).convert('RGB'), label))
    tm['draw_s'] = round(time.time() - t1 - tm['head_march_s'], 1)
    # panel 2 at the back view's scale
    rp = B.get('ref_panel', dict(n=2, origin=P2_ORIGIN, tie_px=P2_TIE_PX, mm_per_px=PANEL_MM)); pmm = rp['mm_per_px']
    ref = Image.open(REF).convert('RGB'); cx, cy = rp['origin'][0] + rp['tie_px'][0], rp['origin'][1] + rp['tie_px'][1]
    xb = VIEWS[0][2]; box = (cx + xb[0] / pmm, cy - ZBOX[1] / pmm, cx + xb[1] / pmm, cy - ZBOX[0] / pmm)
    pnl = Image.new('RGB', ref.size, (245, 245, 245)); o = rp['origin']
    pnl.paste(ref.crop((o[0], o[1], o[0] + 137, o[1] + 137)), tuple(o))           # (only this panel: no neighbours in the crop)
    pan = pnl.crop(tuple(int(round(v)) for v in box)).resize(tiles[0][0].size, Image.LANCZOS)
    tiles = [(pan, 'panel %d, same scale as the back view' % rp['n'])] + tiles
    sheet = Image.new('RGB', (sum(t.width for t, _ in tiles) + 8 * (len(tiles) - 1), size + 44), 'white'); d = ImageDraw.Draw(sheet); x = 0
    for t, label in tiles:
        sheet.paste(t, (x, 22)); d.text((x + 6, 5), label, fill=0); x += t.width + 8
    ro = B['rolls']
    r2 = B.get('rolls2') if B.get('stage', 5) >= 4 else None
    d.text((6, size + 26), 'blockout %s: rolls from the temples (%.0f deg round, %.0f mm up), crossing at the join into the tail, %.0f to %.0f mm thick'
           % (os.path.basename(bfile), ro['start_az_deg'], ro['start_up_mm'], 2 * ro['radius_temple_mm'], 2 * ro['radius_tie_mm'])
           + ('; side rolls from %.0f deg, %.0f mm over a second tie %.0f mm lower, %.0f mm thick; second tail %.0f to %.0f mm wide'
              % (r2['start_az_deg'], r2['start_up_mm'], r2['tie_below_mm'], 2 * r2['radius_tie_mm'], 2 * B['tail2']['half_width_mm'][0], 2 * B['tail2']['half_width_mm'][1]) if r2 else ''), fill=0)
    if B.get('color_pass') or os.environ.get('BO_COLOR'):
        d.rectangle([0, size + 22, sheet.width, size + 44], fill='white'); x = 6   # (the key replaces the caption line)
        used = set(ELEM.get(n_, 8) for n_ in F) | set(np.unique(np.asarray(SH.get('E', 2))).tolist())
        for i_, nm_ in ELEM_NAME.items():
            if i_ not in used:
                continue
            c_ = tuple(int(255 * v) for v in ELEM_RGB[i_]); d.rectangle([x, size + 27, x + 12, size + 39], fill=c_); d.text((x + 16, size + 26), nm_, fill=0); x += 30 + 6 * len(nm_)
    sheet.save(out)
    # the blockout measured back from its own back view (the same quantities as the panel's)
    k = kinds['back']; h, w = k.shape; xs = np.linspace(xb[0], xb[1], w); zs = np.linspace(ZBOX[1], ZBOX[0], h)
    rep = dict(timing=tm)
    for zmm in (20, 40):
        row = k[int(np.argmin(np.abs(zs - zmm)))]; mid = np.abs(xs) < 30
        rep['hair_span_mm_at_%d_up' % zmm] = [round(float(xs[row >= 2].min()), 0), round(float(xs[row >= 2].max()), 0)] if (row >= 2).any() else None
    np.savez_compressed(os.path.splitext(out)[0] + '-forms.npz', **{n_ + '_C': f_['C'] for n_, f_ in F.items()}, **{n_ + '_R': f_['R'] for n_, f_ in F.items()})
    rep['sizes_mm'] = dict(first_roll=round(2 * B['rolls']['radius_tie_mm'], 1), side_roll=round(2 * B['rolls2']['radius_tie_mm'], 1),
                           tail=[2 * B['tail']['half_width_mm'][1], round(2 * B['tail']['half_depth_mm'], 1)], tail2=[2 * B['tail2']['half_width_mm'][1], round(2 * B['tail2']['half_depth_mm'], 1)])
    json.dump(rep, open(os.path.splitext(out)[0] + '.json', 'w'), indent=1)
    print(json.dumps(rep))


if __name__ == '__main__':
    main()
