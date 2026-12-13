"""Bangs left down on the low ponytail: the fringe sectioned off before the rest is pulled back, then solved as its own
flow basin (John 2026-12-13: "Don't pull back the bangs", "No draw solve it properly", "Show the field", "Read where
you pull to get seperate section for bangs").

    python3 tools/hair/low_pony_bangs.py HEAD.json.gz GROOM.npz OUT [--quick] [--cache DIR]
    python3 tools/hair/low_pony_bangs.py HEAD.json.gz GROOM.npz OUT --stage field --creator DIR/ponytail.json.gz [--quick]
(DIR/ponytail.json.gz: node tools/render-queue/rq_hair_export.cjs PAGE.html DIR ponytail, the creator's Rogue style)

HEAD is the head the low ponytail was groomed on (standard-profile/blender-head/head-blender.json.gz). GROOM is the
low ponytail's final groom (root_lift.py output: P, n). Stages, each cached on its own inputs (stage_cache):
  section   which roots belong to the fringe: a triangle on the scalp, apex on the midline, partings to the hairline's
            front corners. Everything outside it stays in the ponytail as it was groomed.
  (field)   the bangs' flow field over the scalp and forehead, read off the pulled-back hair beside them; added next.
--quick draws the front, side and 3/4 views only; without it the top and back views are drawn too.

How a stylist takes the section:
  [MIL] Milady reference points (as open-exam-prep's NY cosmetology guide 8.1 quotes them): the fringe area is "the
        triangular section that begins at the apex and ends at the natural front corners of the hairline"; the apex
        is "the highest point on the top of the head".
  [SV]  Sam Villa, twist cut fringe technique: the apex is centred by the bridge of the nose; "comb a diagonal forward
        section to each temple"; for fine hair or a high hairline the apex moves back to gather more hair. So the apex
        is the fringe's depth control, not a fixed landmark.
  [KEN] Kenra, Fringe 101: from the apex "down to the recession, or roughly the ends of each eyebrow".
  [BS]  Bangstyle, how to pick a fringe: "the deeper the triangle, the fuller the bang"; a curtain fringe's centre
        triangle is one inch deep.
  Creator ground truth (CLAUDE.md): the Rogue's fringe ("Ponytail (the rogue's)", rq_hair_export.cjs) roots on one
        row 51 mm behind the trichion along the midline, half the 108 mm to the creator head's apex. ponytail_flow's
        BANG_DEPTH_MM is 60, "the creator's".
So APEX_MM (the apex's distance behind the trichion along the skin) is set from the creator (51 mm), and the full
[MIL] apex (the skull's highest point) is drawn beside it for comparison. Corners: the hairline's frontotemporal knot
(scalp_field.make_hairline, 0.85 of the temporal point's angle), which is where [MIL]'s natural front corner and
[KEN]'s recession are.
"""
import os
import sys
import json
import math
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF
import stage_cache as SC

MM = SF.MM
APEX_MM = 51.0          # MEASURED, creator ground truth: the Rogue's fringe roots behind the trichion (see above)
CORNER_FRAC = 0.85      # DERIVED: the hairline's frontotemporal knot in scalp_field.make_hairline (x tp_th)


def apex_on_midline(surf, trichion, dist_mm):
    """The point on the midline dist_mm behind the trichion, along the skin (dist_mm None: the skull's highest point)."""
    U = SF.unit(np.array([[0, y, 1.0] for y in np.linspace(-0.9, 0.9, 721)]))
    P = surf.point(U)
    top = P[np.argmax(P[:, 2])]
    if dist_mm is None:
        return top
    pp, aa = surf.arc(SF.unit(trichion - SF.CENTRE), SF.unit(top - SF.CENTRE))
    return pp[np.searchsorted(aa, dist_mm * MM)]


def corner_point(surf, hl, th):
    """The hairline's point at angle th round the head."""
    e = np.linspace(-0.5, 1.5, 1600)
    U = SF.unit(np.c_[np.sin(th) * np.cos(e), -np.cos(th) * np.cos(e), np.sin(e)])
    Q = surf.point(U)
    return Q[np.argmin(np.abs(Q[:, 2] - hl(np.array([th]))[0]))]


def section(head, roots, apex_mm=APEX_MM, corner_frac=CORNER_FRAC):
    """The fringe triangle and which roots are in it. The two partings are great arcs from the apex to each corner
    (a comb drawn straight across a round head); a root is in the fringe when it lies in front of both."""
    surf = SF.Surface(SF.load_head(head))
    L = SF.landmarks(surf)
    hl, _ = SF.make_hairline(L)
    tp_th = float(SF.theta(L['temporal_point'][None])[0])
    A = apex_on_midline(surf, L['trichion'], apex_mm)
    CR = corner_point(surf, hl, corner_frac * tp_th)
    CL = CR * np.array([-1.0, 1, 1])
    C = SF.CENTRE
    nR, nL = np.cross(A - C, CR - C), np.cross(CL - C, A - C)
    T = L['trichion']
    inn = (np.sign((roots - C) @ nR) == np.sign((T - C) @ nR)) & (np.sign((roots - C) @ nL) == np.sign((T - C) @ nL)) \
        & (roots[:, 1] < A[1])
    part_R = surf.arc(SF.unit(A - C), SF.unit(CR - C))[0]
    part_L = surf.arc(SF.unit(A - C), SF.unit(CL - C))[0]
    return dict(mask=inn, apex=A, corners=(CL, CR), partings=(part_L, part_R), landmarks=L, tp_th=tp_th)


# --------------------------------------------------------------------------------------------- drawing
VIEWS = {'front': (0.0, 0.0), 'three-quarter': (0.6, 0.1), 'side': (1.5708, 0.0), 'top': (0.0, 1.3), 'back': (3.1416, 0.0)}


def project(P, yaw, pitch):
    """Orthographic view from the front (-y) turned yaw round z toward +x and pitch down from above: (u, v, depth)."""
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    x = cy * P[:, 0] + sy * P[:, 1]
    y = -sy * P[:, 0] + cy * P[:, 1]
    z = P[:, 2]
    v = cp * z - sp * y
    d = cp * y + sp * z            # larger is further from the camera
    return x, v, d


def draw_section(head, roots, sec, alt, out, quick):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    surf = SF.Surface(SF.load_head(head))
    Hp, Hn, _ = surf.sample(60000)
    names = ['front', 'three-quarter', 'side'] + ([] if quick else ['top', 'back'])
    fig, axs = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.8), dpi=110)
    light = SF.unit(np.array([0.4, -0.8, 0.6]))
    m = sec['mask']
    for ax, nm in zip(axs, names):
        yaw, pitch = VIEWS[nm]
        x, v, d = project(Hp, yaw, pitch)
        o = np.argsort(-d)
        shade = 0.55 + 0.4 * np.clip(Hn @ light, 0, 1)
        ax.scatter(x[o], v[o], c=np.c_[shade[o], shade[o], shade[o]], s=2.2, lw=0)
        # roots seen from this side only (a root is hidden when its normal faces away)
        Rn = surf.normals(SF.unit(roots - SF.CENTRE))
        cam = np.array([np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
        vis = (Rn @ cam) > 0.05
        rx, rv, _ = project(roots, yaw, pitch)
        k = vis & ~m
        ax.scatter(rx[k], rv[k], s=1.0, c='#5b7fa6', lw=0, label='pulled back to the tie')
        k = vis & m
        ax.scatter(rx[k], rv[k], s=1.6, c='#e8822a', lw=0, label='fringe section')
        for pts, col, ls in ((sec['partings'][0], '#c8102e', '-'), (sec['partings'][1], '#c8102e', '-'),
                             (alt['partings'][0], '#7a2fb5', '--'), (alt['partings'][1], '#7a2fb5', '--')):
            pn = surf.normals(SF.unit(pts - SF.CENTRE))
            px, pv, _ = project(pts * 1.004, yaw, pitch)
            pv = np.where((pn @ cam) > 0.0, pv, np.nan)
            ax.plot(px, pv, ls, c=col, lw=1.6)
        for P0, col in ((sec['apex'], '#c8102e'), (alt['apex'], '#7a2fb5')):
            px, pv, _ = project(P0[None], yaw, pitch)
            if (surf.normals(SF.unit(P0[None] - SF.CENTRE))[0] @ cam) > 0:
                ax.plot(px, pv, 'o', c=col, ms=5)
        ax.set_title(nm)
        ax.set_aspect('equal'); ax.axis('off')
    axs[0].legend(loc='lower left', fontsize=7, markerscale=5, frameon=False)
    fig.suptitle('Fringe section: red = apex %d mm behind the hairline (the creator Rogue\'s fringe roots), %d roots; '
                 'purple dashed = apex at the skull\'s top (Milady), %d roots' % (APEX_MM, sec['mask'].sum(), alt['mask'].sum()),
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'section-views.png'))
    plt.close(fig)


# --------------------------------------------------------------------------------------------- the field
# The bangs' direction is bangs_flow's blend, t = normalize(w(u) B + (1 - w(u)) D) (ponytail recipe step 4), with B
# read off the low ponytail's own pulled-back hair beside the fringe and D the fall down the forehead turned away from
# the part. The parameters are bangs_flow's curtain set (w0, w1, D's angle FITTED to the curtain photo there), with the
# end heights MEASURED on the creator's Rogue fringe (rogue_ends) and the part at the centre, as hers splits.
TIE_C = np.array([0.0, 0.43332474576152585, 0.38478671409657034])   # the low ponytail's tie (asset tie.c, HH)
TIE_R = 0.07462482077533801                                        # its radius (asset tie.r, HH): 16.3 mm
RING_MM = 34.0          # ponytail_flow.RING_MM: the side flow is read on the scalp, outside the tie's handover ring
FRONT_Y = 0.25          # bangs_flow.side_flow: the side flow's nodes are read on the front half of the head only


def rogue_ends(style, head):
    """The Rogue's fringe measured on the creator's own export (rq_hair_export.cjs ... ponytail), on the creator head:
      part_th          the angle round the head where the fringe splits: midway between the outermost root that sweeps
                       toward -x and the innermost that sweeps toward +x (her strands split cleanly there)
      d_deg            the median angle of the strands below the hairline from straight down, on the skin
      lift_mm          the median of each strand's most stand-off from the skin (the fringe's C)
      edge_above_eye   the centre ends' height above the pupil (roots within 25 mm of the part), HH
      side_below_eye   minus the outer ends' height above the pupil (tips more than 65 mm out), HH; side_x their x"""
    import gzip
    d = json.load(gzip.open(style))
    surf = SF.Surface(SF.load_head(head))
    L = SF.landmarks(surf)
    hl, _ = SF.make_hairline(L)
    eye = L['pupil'][2]
    S = []
    for s in d['strands']:
        p = np.array(s['p']).reshape(-1, 3)
        if not (p[-1, 1] < -0.05 and p[-1, 2] > eye - 0.25 and p[0, 1] < 0.35 and p[0, 2] > 0.95):
            continue
        U = SF.unit(p - SF.CENTRE)
        lift = np.linalg.norm(p - SF.CENTRE, axis=1) - np.linalg.norm(surf.point(U) - SF.CENTRE, axis=1)
        th = SF.theta(p)
        seg = p[p[:, 2] < hl(th)]
        if len(seg) < 3:
            continue
        Nm = SF.unit(surf.normals(SF.unit(seg - SF.CENTRE)).mean(0)[None])[0]
        v = seg[-1] - seg[0]; v = v - (v @ Nm) * Nm
        g = np.array([0, 0, -1.0]); g = g - (g @ Nm) * Nm
        ang = math.degrees(math.atan2(np.cross(g, v) @ Nm, g @ v))
        S.append((th[0], np.sign(p[-1, 0] - p[0, 0]), ang, lift.max(), p[0], p[-1]))
    th0 = np.array([s[0] for s in S]); sx = np.array([s[1] for s in S])
    part = 0.5 * (th0[sx < 0].max() + th0[sx > 0].min())
    cen = [s[5][2] - eye for s in S if abs(s[0] - part) < 0.25]
    side = [(s[5][2] - eye, abs(s[5][0])) for s in S if abs(s[5][0]) > 65 * MM]
    return dict(part_th=float(part), d_deg=float(np.median([abs(s[2]) for s in S])),
                lift_mm=float(np.median([s[3] for s in S]) / MM),
                edge_above_eye=float(np.median(cen)), side_below_eye=-float(np.median([q[0] for q in side])),
                side_x=float(np.median([q[1] for q in side])), n=len(S))


def u_part(X, prm):
    """bangs_flow.u_of with the part on a meridian (a constant angle round the head, as a comb draws it from the apex
    forward) instead of a constant distance: signed distance along the skin from the part, mm."""
    th = SF.theta(X)
    r = np.hypot(X[:, 0] - SF.AXIS[0], X[:, 1] - SF.AXIS[1])
    return (th - prm['part_th']) * r / MM


def side_flow(P, n, fringe):
    """The pulled-back hair's nodes and unit tangents on the scalp: every strand not in the fringe, from its root to
    where it enters the tie's handover ring, front half of the head (bangs_flow.side_flow's rule)."""
    from scipy.spatial import cKDTree
    st = np.r_[0, np.cumsum(n)]
    pts, tan = [], []
    for i in np.where(~fringe)[0]:
        X = P[st[i]:st[i + 1]].astype(float)
        rho = np.linalg.norm(X - TIE_C, axis=1)
        X = X[:np.argmax(rho < TIE_R + RING_MM * MM) or len(X)]
        if len(X) < 3:
            continue
        T = SF.unit(np.gradient(X, axis=0))
        k = X[:, 1] < FRONT_Y
        pts.append(X[k][::2]); tan.append(T[k][::2])
    P2, T2 = np.concatenate(pts), np.concatenate(tan)
    return dict(P=P2, T=T2, tree=cKDTree(P2))


def field_setup(head, roots_f):
    """bangs_flow's B record for the fringe roots: the skin, its shell, the roots laid on the skin, their angle and
    their distance behind the hairline (scalp_field.build's rule), the hairline and the landmarks."""
    import bangs_flow as BF
    surf = SF.Surface(SF.load_head(head))
    L = SF.landmarks(surf)
    hl, _ = SF.make_hairline(L)
    U = SF.unit(roots_f - SF.CENTRE)
    P0 = surf.point(U)
    N = surf.normals(U)
    th = SF.theta(P0)
    slope = np.sqrt(np.clip(1 - N[:, 2] ** 2, 0.05, 1))
    inside = np.maximum(P0[:, 2] - hl(th), 0) / slope / MM
    B = dict(surf=surf, P=P0, th=th, inside_mm=inside, hl=hl, F=dict(landmarks=L))
    B['shell'] = BF.Shell(surf)
    BF._SURF.update(s=surf, L=L)
    return B


def use_rogue(BF, prm):
    """bangs_flow with the Rogue's part (a meridian) and her measured lift."""
    BF.u_of = u_part
    BF.LIFT_MM = (BF.LIFT_MM[0], prm['lift_mm'])


def solve_field(head, roots_f, SFL, prm):
    import bangs_flow as BF
    use_rogue(BF, prm)
    B = field_setup(head, roots_f)
    lines, stag, stop = BF.trace(B, SFL, np.arange(len(roots_f)), prm)
    return dict(lines=lines, stag=stag, stop=stop)


def field_grid(head, sec, B):
    """Points on the shell where the field is drawn: the fringe section and the forehead below it."""
    surf = B['shell']
    L = B['F']['landmarks']
    th = np.linspace(-1.1, 1.1, 46)
    el = np.linspace(-0.25, 1.35, 40)
    TH, EL = np.meshgrid(th, el)
    U = SF.unit(np.c_[(np.sin(TH) * np.cos(EL)).ravel(), (-np.cos(TH) * np.cos(EL)).ravel(), np.sin(EL).ravel()])
    X = surf.point(U)
    keep = (X[:, 1] < sec['apex'][1]) & (X[:, 2] > L['pupil'][2] - 0.02)
    return X[keep]


def field_gauges(B, SFL, lines, stag, prm, ends):
    """Gauges on the traced bangs (the ponytail recipe's bar): stagnation (|w B + (1-w) D| >= STAG_MIN), curl
    (<= 1/BRUSH_R past the root's exit), order kept from root to tip across the fringe (no crossing), and the ends
    against the creator's measured heights."""
    import bangs_flow as BF
    eye = B['F']['landmarks']['pupil'][2]
    u0 = BF.u_of(B['P'], prm)
    tips = np.array([l[-1] for l in lines])
    curl = []
    for l in lines:
        q = BF.resample_mm(l, BF.CURL_STEP_MM)
        if len(q) < BF.ROOT_EXIT_STEPS + 3:
            continue
        T = SF.unit(np.diff(q, axis=0))
        k = np.linalg.norm(np.diff(T, axis=0), axis=1) / BF.CURL_STEP_MM
        kk = k[BF.ROOT_EXIT_STEPS:]
        curl.append((kk.max(), (BF.ROOT_EXIT_STEPS + np.argmax(kk) + 1) * BF.CURL_STEP_MM / max(len(q) * BF.CURL_STEP_MM, 1)) if len(kk) else (0.0, 0.0))
    curl_at = np.array([c[1] for c in curl])
    curl = np.array([c[0] for c in curl])
    # crossings: roots in one row (same depth band) must keep their left-right order at the tips
    swaps, pairs = 0, 0
    band = np.round(B['inside_mm'] / BF.RANK_BAND_MM)
    for b in np.unique(band):
        k = np.where(band == b)[0]
        if len(k) < 2:
            continue
        o = k[np.argsort(u0[k])]
        tx = tips[o, 0]
        swaps += int((np.diff(tx) < -2 * MM).sum()); pairs += len(o) - 1
    cen = np.abs(u0) < 25
    side = np.abs(tips[:, 0]) > 0.75 * ends['side_x']
    L_mm = np.array([np.linalg.norm(np.diff(l, axis=0), axis=1).sum() / MM for l in lines])
    return dict(
        stagnation_min=round(float(stag.min()), 3), stagnation_bound=BF.STAG_MIN,
        curl_max_per_mm=round(float(curl.max()), 4), curl_p90=round(float(np.percentile(curl, 90)), 4),
        curl_bound=round(BF.K_MAX, 4), curl_over=int((curl > BF.K_MAX * 1.05).sum()),
        curl_max_at_share_of_length=round(float(np.median(curl_at[curl > BF.K_MAX * 1.05])), 2) if (curl > BF.K_MAX * 1.05).any() else None,
        order_swaps=swaps, order_pairs=pairs,
        centre_tip_above_eye_mm=round(float(np.median(tips[cen, 2] - eye) / MM), 1) if cen.any() else None,
        centre_target_mm=round(ends['edge_above_eye'] / MM, 1),
        side_tip_above_eye_mm=round(float(np.median(tips[side, 2] - eye) / MM), 1) if side.any() else None,
        side_target_mm=round(-ends['side_below_eye'] / MM, 1),
        length_mm=dict(p10=round(float(np.percentile(L_mm, 10))), p50=round(float(np.median(L_mm))), p90=round(float(np.percentile(L_mm, 90)))))


def draw_field(head, roots, sec, B, SFL, lines, prm, G, out, quick):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import bangs_flow as BF
    surf = SF.Surface(SF.load_head(head))
    Hp, Hn, _ = surf.sample(60000)
    X = field_grid(head, sec, B)
    t, mag, w, u = BF.t_at(B, SFL, X, prm)
    names = ['front', 'three-quarter', 'side'] + ([] if quick else ['top'])
    fig, axs = plt.subplots(1, len(names), figsize=(5.0 * len(names), 5.6), dpi=110)
    light = SF.unit(np.array([0.4, -0.8, 0.6]))
    cmap = plt.get_cmap('viridis')
    for ax, nm in zip(axs, names):
        yaw, pitch = VIEWS[nm]
        cam = np.array([np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
        x, v, d = project(Hp, yaw, pitch)
        o = np.argsort(-d)
        sh = 0.6 + 0.35 * np.clip(Hn @ light, 0, 1)
        ax.scatter(x[o], v[o], c=np.c_[sh[o], sh[o], sh[o]], s=2.0, lw=0)
        # the side flow (pulled back hair), thin blue ticks
        k = np.arange(0, len(SFL['P']), 37)
        Pn = surf.normals(SF.unit(SFL['P'][k] - SF.CENTRE))
        vis = (Pn @ cam) > 0.1
        a0 = SFL['P'][k][vis]; a1 = a0 + SFL['T'][k][vis] * 5 * MM
        px0, pv0, _ = project(a0, yaw, pitch); px1, pv1, _ = project(a1, yaw, pitch)
        ax.plot(np.c_[px0, px1, np.full_like(px0, np.nan)].ravel(), np.c_[pv0, pv1, np.full_like(pv0, np.nan)].ravel(),
                c='#5b7fa6', lw=0.6, alpha=0.45)
        # the bangs' field t at the grid, coloured by w (0: the fall D, 1: the side flow B)
        Xn = surf.normals(SF.unit(X - SF.CENTRE))
        vis = (Xn @ cam) > 0.1
        px, pv, _ = project(X[vis], yaw, pitch)
        tx, tv, _ = project(X[vis] + t[vis] * 7 * MM, yaw, pitch)
        ax.quiver(px, pv, tx - px, tv - pv, color=cmap(w[vis]), angles='xy', scale_units='xy', scale=1,
                  width=0.004, headwidth=3.5, headlength=4)
        # streamlines from a spread of fringe roots
        for i in range(0, len(lines), max(len(lines) // 60, 1)):
            l = lines[i]
            ln = surf.normals(SF.unit(l - SF.CENTRE))
            lx, lv, _ = project(l, yaw, pitch)
            lv = np.where((ln @ cam) > -0.05, lv, np.nan)
            ax.plot(lx, lv, c='#e8822a', lw=0.9)
        for pts in sec['partings']:
            pn = surf.normals(SF.unit(pts - SF.CENTRE))
            qx, qv, _ = project(pts * 1.004, yaw, pitch)
            ax.plot(qx, np.where((pn @ cam) > 0, qv, np.nan), c='#c8102e', lw=1.4)
        ax.set_title(nm); ax.set_aspect('equal'); ax.axis('off')
    sm_ = plt.cm.ScalarMappable(cmap=cmap); sm_.set_array([0, 1])
    cb = fig.colorbar(sm_, ax=axs, fraction=0.012, pad=0.01)
    cb.set_label('w: 0 = falls down the face (D), 1 = follows the pulled-back hair (B)', fontsize=8)
    fig.suptitle('Bangs field on the low ponytail: arrows = field t (colour w), orange = streamlines from fringe roots, '
                 'blue = pulled-back hair, red = partings.  stagnation min %.2f, curl max %.3f/mm (bound %.3f), '
                 'order swaps %d' % (G['stagnation_min'], G['curl_max_per_mm'], G['curl_bound'], G['order_swaps']), fontsize=9)
    fig.savefig(os.path.join(out, 'field-views.png'), bbox_inches='tight')
    plt.close(fig)


def field_stage(head, groom, out, cache, quick, style):
    import bangs_flow as BF
    t0 = time.time()
    z = SC.cached(cache, 'groom', (SC.file_key(__file__), os.path.getsize(groom), int(os.path.getmtime(groom))),
                  lambda: (lambda q: (q['P'].astype(np.float32), q['n']))(np.load(groom)), keep=1)
    P, n = z
    roots = P[np.r_[0, np.cumsum(n)[:-1]]].astype(float)
    hkey = (os.path.getsize(head), int(os.path.getmtime(head)))
    code = SC.module_key(SF) + [SC.fn_key(section), SC.fn_key(apex_on_midline), SC.fn_key(corner_point)]
    sec = SC.cached(cache, 'section', (hkey, SC.arr_key(roots), code, APEX_MM, CORNER_FRAC), lambda: section(head, roots))
    fr = sec['mask']
    ends = SC.cached(cache, 'rogue-ends', (os.path.getsize(style), hkey, SC.fn_key(rogue_ends)), lambda: rogue_ends(style, head))
    prm = dict(BF.PRESETS['curtain'])
    prm.update(part_mm=0.0, part_th=ends['part_th'], d_deg=ends['d_deg'], lift_mm=ends['lift_mm'],
               edge_above_eye=ends['edge_above_eye'], side_below_eye=ends['side_below_eye'])
    use_rogue(BF, prm)
    SFL = SC.cached(cache, 'side-flow', (SC.arr_key(P[::97], n), SC.arr_key(fr), SC.fn_key(side_flow), TIE_R, RING_MM),
                    lambda: side_flow(P, n, fr))
    B = field_setup(head, roots[fr])
    key = (hkey, SC.arr_key(roots[fr]), SC.arr_key(SFL['P'][::50]), sorted(prm.items()), SC.module_key(BF),
           SC.fn_key(field_setup), SC.fn_key(solve_field), SC.fn_key(u_part), SC.fn_key(use_rogue))
    S = SC.cached(cache, 'bang-lines', key, lambda: solve_field(head, roots[fr], SFL, prm))
    G = field_gauges(B, SFL, S['lines'], S['stag'], prm, ends)
    G['parameters'] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in prm.items()}
    G['rogue_ends'] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ends.items()}
    G['fringe_roots'] = int(fr.sum())
    SC.cached(None, 'draw-field', None, lambda: draw_field(head, roots, sec, B, SFL, S['lines'], prm, G, out, quick))
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    json.dump(G, open(os.path.join(out, 'field.json'), 'w'), indent=1, default=float)
    np.savez_compressed(os.path.join(out, 'bang-lines.npz'), lines=np.array([BF.PF_pad(l) for l in S['lines']]),
                        strand=np.where(fr)[0])
    print(json.dumps(G, indent=1, default=float))


def main():
    a = sys.argv[1:]
    head, groom, out = a[0], a[1], a[2]
    quick = '--quick' in a
    stage = a[a.index('--stage') + 1] if '--stage' in a else 'section'
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(os.path.dirname(os.path.abspath(out)), 'cache-lpb')
    os.makedirs(out, exist_ok=True)
    if stage == 'field':
        return field_stage(head, groom, out, cache, quick, a[a.index('--creator') + 1])
    t0 = time.time()
    g = SC.cached(cache, 'groom-roots', (SC.file_key(__file__), os.path.getsize(groom), int(os.path.getmtime(groom))),
                  lambda: (lambda z: (z['P'][np.r_[0, np.cumsum(z['n'])[:-1]]].astype(float), z['n']))(np.load(groom)))
    roots, n = g
    hkey = (os.path.getsize(head), int(os.path.getmtime(head)))
    code = SC.module_key(SF) + [SC.fn_key(section), SC.fn_key(apex_on_midline), SC.fn_key(corner_point)]
    sec = SC.cached(cache, 'section', (hkey, SC.arr_key(roots), code, APEX_MM, CORNER_FRAC),
                    lambda: section(head, roots))
    alt = SC.cached(cache, 'section-full', (hkey, SC.arr_key(roots), code, None, CORNER_FRAC),
                    lambda: section(head, roots, apex_mm=None))
    t1 = time.time()
    SC.cached(None, 'draw', None, lambda: draw_section(head, roots, sec, alt, out, quick))
    C = sec['corners'][1]
    rep = dict(
        fringe_roots=int(sec['mask'].sum()), all_roots=int(len(roots)), share=round(float(sec['mask'].mean()), 4),
        fringe_roots_full_apex=int(alt['mask'].sum()),
        apex=np.round(sec['apex'], 4).tolist(), apex_full=np.round(alt['apex'], 4).tolist(),
        corner=np.round(C, 4).tolist(), corner_x_mm=round(float(C[0] / MM), 1),
        apex_mm_behind_trichion=APEX_MM, times=SC.report(), total_s=round(time.time() - t0, 1))
    np.save(os.path.join(out, 'fringe-mask.npy'), sec['mask'])
    json.dump(rep, open(os.path.join(out, 'section.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
