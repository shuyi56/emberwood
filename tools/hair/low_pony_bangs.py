"""Bangs left down on the low ponytail: the fringe sectioned off before the rest is pulled back, then solved as its own
flow basin (John 2026-12-13: "Don't pull back the bangs", "No draw solve it properly", "Show the field", "Read where
you pull to get seperate section for bangs").

    python3 tools/hair/low_pony_bangs.py HEAD.json.gz GROOM.npz OUT [--quick] [--cache DIR]
    python3 tools/hair/low_pony_bangs.py HEAD.json.gz GROOM.npz OUT --stage field --creator DIR/ponytail.json.gz [--quick]
    python3 tools/hair/low_pony_bangs.py HEAD.json.gz GROOM.npz OUT --stage field2 [--quick]
    python3 tools/hair/low_pony_bangs.py HEAD.json.gz SETTLED.npz STANDARD_GROOM.npz OUT --stage rest [--quick]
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
VIEWS = {'over': (0.0, -1.2), 'front': (0.0, 0.0), 'three-quarter': (0.6, 0.1), 'side': (1.5708, 0.0), 'top': (0.0, 1.3), 'back': (3.1416, 0.0)}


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


# --------------------------------------------------------------------------------------------- round 2: the field's section
# John 2026-12-13: "Use the existing ponytail field as a guide get rid of this old skull". The ponytail field
# (ponytail_flow.py, hair-rebuild/ponytail-flow/field6) already parts the fringe off as its own basin: roots within
# BANG_TH of the front and BANG_DEPTH_MM behind the hairline, front half. Its bangs were solved with bangs_flow's curtain
# set, fitted to that field's photo. Round 2 takes both as they are, and draws on the one mannequin's skin mesh
# (tools/mannequin, skin.npz) as clay instead of the head's point export.
SKIN = '/mnt/project-files/mannequin/skin.npz'
M_PER_HH = 0.219


def field_section(head, roots):
    """ponytail_flow.build's bang basin on our roots: |theta| < BANG_TH, inside the hairline by less than
    BANG_DEPTH_MM (scalp_field.build's distance), front half. Also the section's edge on the skin, for drawing."""
    import ponytail_flow as PF
    surf = SF.Surface(SF.load_head(head))
    L = SF.landmarks(surf)
    hl, _ = SF.make_hairline(L)

    def inside_mm(X):
        U = SF.unit(X - SF.CENTRE)
        N = surf.normals(U)
        slope = np.sqrt(np.clip(1 - N[:, 2] ** 2, 0.05, 1))
        return np.maximum(X[:, 2] - hl(SF.theta(X)), 0) / slope / MM
    th = SF.theta(roots)
    ins = inside_mm(roots)
    mask = (np.abs(th) < PF.BANG_TH) & (ins < PF.BANG_DEPTH_MM) & (roots[:, 1] < 0)
    # the edge: along each meridian, from the hairline up to BANG_DEPTH_MM inside it
    e = np.linspace(-0.3, 1.5, 900)
    back = []
    for t in np.linspace(-PF.BANG_TH, PF.BANG_TH, 61):
        Q = surf.point(SF.unit(np.c_[np.sin(t) * np.cos(e), -np.cos(t) * np.cos(e), np.sin(e)]))
        Q = Q[Q[:, 1] < 0]
        iq = inside_mm(Q)
        on = np.where((Q[:, 2] > hl(np.array([t]))[0]) & (iq < PF.BANG_DEPTH_MM))[0]
        back.append((Q[on[0]], Q[on[-1]]) if len(on) else None)
    edge = [np.array([b[1] for b in back if b is not None])]
    for side in (0, -1):
        b = [q for q in back if q is not None][side]
        edge.append(np.array([b[0] + (b[1] - b[0]) * f for f in np.linspace(0, 1, 20)]))
    return dict(mask=mask, edge=edge, bang_th=PF.BANG_TH, depth_mm=PF.BANG_DEPTH_MM)


# Round 18 (John 2026-12-13, on the side streak's field lines, chose "Redraw the side section along growth"): the
# meridian cut above (|theta| < BANG_TH) crosses the growth stream at the temples, so roots whose hair grows down into
# the fringe's hairline were pulled back up and over, 136 deg against their growth, and the comb lines parted at the
# cut (the pale side streak, rejection 718). A stylist takes a section along the hair's natural fall: [MIL] the fringe
# is the hair that "falls naturally" onto the forehead; Wang, Chang & Nathans 2010 (PMC2976288) and the scalp field:
# a follicle's hair leaves along its growth, so hair parts by itself where growth streams diverge, not on a meridian.
# So the section keeps the creator's cut as it is (BANG_TH, BANG_DEPTH_MM, the ground truth) and adds the roots within
# BANG_DEPTH_MM of the hairline whose growth streamline runs out through the fringe's own hairline (|theta| < BANG_TH).
# Decided on the character's right half and mirrored (the standard's symmetry correction).
GROWTH_SECTION = False     # r18, NOT KEPT: the seam only moved (cover 2 guides within 4 mm against 6 beside it, as before),
                           # and a seam drawn along the hair's fall is the worst case: the fringe's hair runs along it
                           # (across-seam component -0.14) and never lies over it.
# Round 19 (John 2026-12-13: "Think more about the connection between orange and blue what is the issue fundamentally").
# A root is hidden by hair lying over it from upstream. Along the seam the pulled-back hair leaves straight away from it
# (+0.90 across) and cannot come back: the r17 elastica already leaves along growth and reaches 0.17 lambda toward the
# fringe for 1.85 lambda of lift (0.3 mm measured). So only the fringe's hair can cover the seam, and it does so only
# where its fall crosses the seam toward the pulled-back side. The creator's Rogue fringe (rq_hair_export ponytail,
# 143 strands) is sectioned that way: all its roots sit on one row across the top (z 200 to 223 mm), back edge 41 mm
# behind the head's centre plane at the middle and 34 mm at its ends, 55 mm either side, and its side locks fall from
# the row's ends over the temple hair, which is pulled back under them. There is no side edge for the fall to run along.
# So the section is the creator's row: the meridian cut (the hung tail's set, kept whole) plus every root in front of
# the row, the character's right half mirrored. CLAUDE.md: where a measurement and the creator disagree, follow the
# creator; this overrides BANG_TH's 0.75 rad above the row's ends (the row reaches 0.90 rad).
CREATOR_ROW = os.environ.get("LPB_CREATOR_ROW") == "1"   # EXPERIMENTAL, awaiting John: the old pale spot fills (18.8 -> 56.4 hairs per mm)
                           # but a seam opens 10 mm further back (2 guides within 4 mm against 6), swaps 10 -> 17 of 85
CREATOR_ROW_MM = ((0.0, -41.0), (33.0, -41.0), (55.0, -34.0))   # MEASURED on the creator export: (|x|, back edge y), mm
CREATOR_ROW_Z = 0.62       # the cap, as ROOTLIFT_Z: below it there is no fringe root in the creator
GROWTH_STEP_MM = 1.0       # TOOL: streamline step
GROWTH_STEPS = 260         # TOOL: 260 mm, past any root within BANG_DEPTH_MM of the hairline
GROWTH_EXIT_MM = 0.5       # TOOL: the streamline has reached the hairline when it is this close to it


def growth_section(head, roots, cache=None):
    """field_section's mask plus the roots whose growth runs out through the fringe's hairline (see GROWTH_SECTION)."""
    import ponytail_flow as PF
    from scipy.spatial import cKDTree
    sec = field_section(head, roots)
    if CREATOR_ROW:
        ax = np.abs(roots[:, 0]) / MM
        row = np.array(CREATOR_ROW_MM)
        add = (ax <= row[-1, 0]) & (roots[:, 1] / MM < np.interp(ax, row[:, 0], row[:, 1])) & (roots[:, 2] > CREATOR_ROW_Z)
        mirror = cKDTree(roots).query(roots * np.array([-1, 1, 1.0]))[1]
        add = np.where(roots[:, 0] < 0, add, add[mirror]) & ~sec['mask']
        return dict(sec, mask=sec['mask'] | add, added=add, meridian=sec['mask'])
    if not GROWTH_SECTION:
        return sec
    surf = SF.Surface(SF.load_head(SF_HEAD))
    F = SC.cached(cache, 'scalp-field', (os.path.getsize(SF_HEAD), SC.module_key(SF)), lambda: SF.build(surf), keep=1)
    T = cKDTree(F['P']); ins = F['inside'] / MM; on = F['mask']
    th = SF.theta(roots)
    kk = T.query(roots)[1]
    cand = (ins[kk] < PF.BANG_DEPTH_MM) & (roots[:, 1] < 0) & (np.abs(th) < 1.6) & ~sec['mask']
    exit_th = np.full(len(roots), np.nan)
    for i in np.where(cand)[0]:
        q = roots[i].copy()
        for _ in range(GROWTH_STEPS):
            k = T.query(q)[1]
            if not on[k] or ins[k] <= GROWTH_EXIT_MM:
                exit_th[i] = float(SF.theta(q[None])[0]); break
            q = surf.point(SF.unit((q + F['dir'][k] * GROWTH_STEP_MM * MM - SF.CENTRE)[None]))[0]
    add = cand & (np.abs(np.nan_to_num(exit_th, nan=9)) < PF.BANG_TH)
    mirror = cKDTree(roots).query(roots * np.array([-1, 1, 1.0]))[1]
    add = np.where(roots[:, 0] < 0, add, add[mirror])
    add &= ~sec['mask']
    sec = dict(sec, mask=sec['mask'] | add, added=add, exit_theta=exit_th, meridian=sec['mask'])
    return sec


def clay(V, F, yaw, pitch, size, box):
    """The skin as flat clay: a z-buffer rasteriser (per triangle, barycentric tests over its pixel box, all triangles
    at once per pixel offset), smooth vertex normals, a key from the upper left, as the field's own views light it.
    Returns (rgb uint8, depth, to_px)."""
    x, v, d = project(V, yaw, pitch)
    (u0, u1), (v0, v1) = box
    s = (size - 1) / max(u1 - u0, v1 - v0)
    W, H = int((u1 - u0) * s) + 1, int((v1 - v0) * s) + 1
    px, py = (x - u0) * s, (v1 - v) * s
    FN = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    VN = np.zeros_like(V)
    for k in range(3):
        np.add.at(VN, F[:, k], FN)
    VN = SF.unit(VN)
    zb = np.full((H, W), np.inf)
    nb = np.zeros((H, W, 3))
    ax, ay, bx, by, cx, cy = px[F[:, 0]], py[F[:, 0]], px[F[:, 1]], py[F[:, 1]], px[F[:, 2]], py[F[:, 2]]
    den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    ok = np.abs(den) > 1e-9
    x0 = np.floor(np.minimum(np.minimum(ax, bx), cx)).astype(int)
    y0 = np.floor(np.minimum(np.minimum(ay, by), cy)).astype(int)
    span = np.ceil(np.maximum(np.maximum(ax, bx), cx)).astype(int) - x0
    spanY = np.ceil(np.maximum(np.maximum(ay, by), cy)).astype(int) - y0
    big = np.maximum(span, spanY)
    m = min(int(np.percentile(big[ok], 99.9)) + 1, 24)
    for dx in range(m + 1):
        for dy in range(m + 1):
            X = x0 + dx + 0.5; Y = y0 + dy + 0.5
            l1 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / np.where(ok, den, 1)
            l2 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / np.where(ok, den, 1)
            l3 = 1 - l1 - l2
            k = ok & (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6) & (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
            if not k.any():
                continue
            ix, iy = (X[k]).astype(int), (Y[k]).astype(int)
            z = l1[k] * d[F[k, 0]] + l2[k] * d[F[k, 1]] + l3[k] * d[F[k, 2]]
            n = l1[k, None] * VN[F[k, 0]] + l2[k, None] * VN[F[k, 1]] + l3[k, None] * VN[F[k, 2]]
            o = np.lexsort((z, iy * W + ix))
            lin = (iy * W + ix)[o]
            first = np.r_[True, lin[1:] != lin[:-1]]
            lin, z, n = lin[first], z[o][first], n[o][first]
            cur = zb.ravel()[lin]
            w = z < cur
            zb.ravel()[lin[w]] = z[w]
            nb.reshape(-1, 3)[lin[w]] = n[w]
    cy_, sy_, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    cam = np.array([sy_ * cp, -cy_ * cp, sp])
    right = np.array([cy_, sy_, 0.0])
    up = np.cross(right, -cam)
    Lk = SF.unit((cam + 0.55 * up - 0.45 * right)[None])[0]
    nn = SF.unit(nb.reshape(-1, 3) + 1e-12)
    nn = nn * np.where((nn @ cam) < 0, -1.0, 1.0)[:, None]          # (normals of either winding face the camera)
    lam = np.clip(nn @ Lk, 0, 1).reshape(H, W)
    sh = 0.45 + 0.55 * lam
    img = np.full((H, W, 3), 0.93)
    hit = np.isfinite(zb)
    img[hit] = (sh[hit, None] * np.array([0.93, 0.91, 0.88]))
    to_px = lambda P: ((project(P, yaw, pitch)[0] - u0) * s, (v1 - project(P, yaw, pitch)[1]) * s, project(P, yaw, pitch)[2])
    return (img * 255).astype(np.uint8), zb, to_px


def load_skin(zmin):
    z = np.load(SKIN)
    V = z['V'] / M_PER_HH
    F = z['F']
    keep = (V[F][:, :, 2].min(1) > zmin)
    return V, F[keep]


DESIGN = {'tie': '#2f6fb3', 'bangs': '#e8822a', 'edge': '#7a1020', 'band': '#c8102e'}


def draw_field2(roots, P, n, sec, lines, G, out, quick, size=620):
    """The field as the ponytail field draws it: lines only over the clay skin, a flat colour per design element."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    st = np.r_[0, np.cumsum(n)]
    fr = sec['mask']
    zmin = float(P[:, 2].min()) - 0.05
    V, F = load_skin(max(zmin, -0.9))
    names = ['front', 'three-quarter', 'side', 'back'] if quick else ['front', 'three-quarter', 'side', 'back', 'top']
    keep = np.where(~fr)[0][::10]
    pulled = [P[st[i]:st[i + 1]].astype(float) for i in keep]
    ring = TIE_C + TIE_R * np.c_[np.cos(np.linspace(0, 2 * np.pi, 80)), np.zeros(80), np.sin(np.linspace(0, 2 * np.pi, 80))]
    tn = SF.unit(np.array([0.0, 0.23186517627301453, -0.9727479324223126])[None])[0]
    a1 = SF.unit(np.cross(tn, [1.0, 0, 0])[None])[0]
    ring = TIE_C + TIE_R * (np.cos(np.linspace(0, 2 * np.pi, 80))[:, None] * np.array([1.0, 0, 0]) +
                            np.sin(np.linspace(0, 2 * np.pi, 80))[:, None] * a1)
    fig, axs = plt.subplots(1, len(names), figsize=(4.0 * len(names), 6.4), dpi=130)
    for ax, nm in zip(axs, names):
        yaw, pitch = VIEWS[nm]
        allp = np.concatenate(pulled[::5] + [V[::50]])
        x, v, _ = project(allp, yaw, pitch)
        box = ((x.min() - 0.03, x.max() + 0.03), (max(v.min(), zmin) - 0.03, v.max() + 0.03))
        img, zb, to_px = clay(V, F, yaw, pitch, size, box)
        Hh, Ww = zb.shape
        ax.imshow(img, interpolation='lanczos')

        def add(pl, col, lw, segs):
            for p in pl:
                qx, qy, qd = to_px(p)
                ix, iy = np.clip(qx.astype(int), 0, Ww - 1), np.clip(qy.astype(int), 0, Hh - 1)
                vis = qd <= zb[iy, ix] + 0.006
                ok = np.where(vis[:-1] & vis[1:])[0]
                if len(ok):
                    segs[0].extend(np.stack([np.c_[qx[ok], qy[ok]], np.c_[qx[ok + 1], qy[ok + 1]]], 1))
                    segs[1].extend([col] * len(ok)); segs[2].extend([lw] * len(ok))
                    segs[3].extend(0.5 * (qd[ok] + qd[ok + 1]))
        segs = ([], [], [], [])
        add(pulled, DESIGN['tie'], 0.45, segs)
        add(lines[::3], DESIGN['bangs'], 0.5, segs)
        o = np.argsort(-np.array(segs[3]))
        ax.add_collection(LineCollection([segs[0][j] for j in o], colors=[segs[1][j] for j in o],
                                         linewidths=[segs[2][j] for j in o]))
        top = ([], [], [], [])                       # the section's edge and the tie, drawn over the hair
        add([e * 1.01 + SF.CENTRE * -0.01 for e in sec['edge']], DESIGN['edge'], 1.6, top)
        add([ring], DESIGN['band'], 1.8, top)
        if top[0]:
            ax.add_collection(LineCollection(top[0], colors=top[1], linewidths=top[2], zorder=5))
        ax.set_title(nm, fontsize=9); ax.axis('off')
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], c=DESIGN[k], lw=2) for k in ('tie', 'bangs', 'edge', 'band')],
               ['pulled back to the tie (every 10th strand)', 'bangs (own basin, solved; every 3rd line)',
                'the fringe section\'s edge (the ponytail field\'s bang basin)', 'the tie'],
               loc='lower center', ncol=4, fontsize=8, frameon=False)
    fig.suptitle('Low ponytail with the bangs left down: field lines only, on the mannequin\'s clay skin.  '
                 'curl over bound %d of %d, order swaps %d, stagnation min %.2f' %
                 (G['curl_over'], G['fringe_roots'], G['order_swaps'], G['stagnation_min']), fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(os.path.join(out, 'field-views.png'))
    plt.close(fig)


def field_stage2(head, groom, out, cache, quick):
    """Round 2: the ponytail field's bang basin and its curtain bangs, on the mannequin's clay skin."""
    import bangs_flow as BF
    t0 = time.time()
    P, n = SC.cached(cache, 'groom', (SC.file_key(__file__), os.path.getsize(groom), int(os.path.getmtime(groom))),
                     lambda: (lambda q: (q['P'].astype(np.float32), q['n']))(np.load(groom)), keep=1)
    roots = P[np.r_[0, np.cumsum(n)[:-1]]].astype(float)
    hkey = (os.path.getsize(head), int(os.path.getmtime(head)))
    import ponytail_flow as PF
    sec = SC.cached(cache, 'field-section', (hkey, SC.arr_key(roots), SC.module_key(SF), SC.fn_key(field_section),
                                             PF.BANG_TH, PF.BANG_DEPTH_MM), lambda: field_section(head, roots))
    fr = sec['mask']
    prm = dict(BF.PRESETS['curtain'])
    SFL = SC.cached(cache, 'side-flow', (SC.arr_key(P[::97], n), SC.arr_key(fr), SC.fn_key(side_flow), TIE_R, RING_MM),
                    lambda: side_flow(P, n, fr))
    B = field_setup(head, roots[fr])
    key = (hkey, SC.arr_key(roots[fr]), SC.arr_key(SFL['P'][::50]), sorted(prm.items()), SC.module_key(BF),
           SC.fn_key(field_setup), 'curtain-as-is')
    S = SC.cached(cache, 'bang-lines', key, lambda: BF.trace(B, SFL, np.arange(fr.sum()), prm)[:2], keep=4)
    lines, stag = S
    ends = dict(edge_above_eye=prm['edge_above_eye'], side_below_eye=prm['side_below_eye'],
                side_x=float(BF.side_end_point(prm)[0]) if BF.side_end_point(prm) is not None else 0.3)
    G = field_gauges(B, SFL, lines, stag, prm, ends)
    G['parameters'] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in prm.items()}
    G['fringe_roots'] = int(fr.sum())
    G['section'] = dict(bang_th=sec['bang_th'], depth_mm=sec['depth_mm'])
    SC.cached(None, 'draw-clay', None, lambda: draw_field2(roots, P, n, sec, lines, G, out, quick))
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    json.dump(G, open(os.path.join(out, 'field.json'), 'w'), indent=1, default=float)
    np.savez_compressed(os.path.join(out, 'bang-lines.npz'), lines=np.array([BF.PF_pad(l) for l in lines]),
                        strand=np.where(fr)[0])
    print(json.dumps(G, indent=1, default=float))


# --------------------------------------------------------------------------------------------- round 3: the rest field
# John 2026-12-13: "Use the rest field and do the same pullback". The rest field is the accepted standard profile at
# rest (standard-profile/blender-head/accepted/settled.npz, 2,014 guides). The fringe section (the ponytail field's
# bang basin, as round 2) keeps its rest lines; every other guide goes through low_pony.py's own pullback, unchanged
# (tie, paths), with the band sized for the hair it now holds (total x guides pulled / all guides: the bangs are not
# in the band).


# The tail thread's pullback options, exactly (docs/hair/low-ponytail.md, "The tie on the nape": low_pony.py HEAD SETTLED
# GROOM L --part centre --even 1.0 --tie-drop-mm 0 --tail-mm 186)
PULL = dict(PART='centre', EVEN=1.0, TIE_DROP_MM=0.0, TAIL_MM=186.0, EAR=os.environ.get('LPB_EAR', 'behind'))
# EAR 'behind' (round 20, John 2026-12-13: "the solve you forgot to include the obstacles", "How did the other tail keep hair
# above"): low_pony's ear as a flow obstacle (potential flow past a cylinder with circulation, Milne-Thomson: both
# stagnation points at the ear's bottom, so all the side hair goes over the ear's top and tucks behind it; John's photo
# shows the whole ear). Rounds 3 to 19 ran with low_pony's default 'over': 310 lines lay across the ear's face and 45
# passed under the lobe. LPB_EAR=over gives those rounds back.
# Round 14 (John 2026-12-13, on the clay #505: "What is the cross shape at the top", then "Yes" to fading the
# pullback's centre part out at the fringe's corner): hair pulled back into a low ponytail behind a fringe section is
# brushed straight back, with no part behind the section (low_pony.py PART 'none': "slicked straight back"); the
# fringe keeps its own centre part in front. So the part's fan fades out from the fringe section's apex (51 mm behind
# the trichion, y -0.2183: rest-section / section.json) over 20 mm behind it (four guide spacings, 4.6 mm each),
# instead of behind the crown (PART_FADE_Y (0.0, 0.25)).
UNPART_APEX_Y = -0.2183            # section.json 'apex' (the fringe section's back corner, HH)
UNPART_FADE_MM = 20.0              # DRAFT: four guide spacings
PULL_NOPART = dict(PULL, PART_FADE_Y=(UNPART_APEX_Y, UNPART_APEX_Y + UNPART_FADE_MM * 0.0045662))
UNPART_BAND_MM = 45.0              # the change is faded out over this run before the band (the hung tail beyond is kept;
                                   # 45 mm: what a set holds, Iben et al. 2019 via hang_rods)


def rest_stage(head, settled, groom_total, out, cache, quick, pull=None):
    import low_pony as LP
    PULL_ = PULL if pull is None else pull
    for k, v in PULL_.items():
        setattr(LP, k, v)
    t0 = time.time()
    P, N, ears, G, total = LP.load(head, settled, groom_total)
    roots = np.array([g[0] for g in G])
    hkey = (os.path.getsize(head), int(os.path.getmtime(head)))
    import ponytail_flow as PF
    sec = SC.cached(cache, 'rest-section', (hkey, SC.arr_key(roots), SC.module_key(SF), SC.fn_key(field_section),
                                            SC.fn_key(growth_section), GROWTH_SECTION, CREATOR_ROW, CREATOR_ROW_MM, CREATOR_ROW_Z, GROWTH_STEP_MM, GROWTH_STEPS,
                                            GROWTH_EXIT_MM, PF.BANG_TH, PF.BANG_DEPTH_MM),
                    lambda: growth_section(head, roots, cache))
    fr = sec['mask']
    pull = np.where(~fr)[0]
    Gp = [G[i] for i in pull]
    total_p = total * len(pull) / len(G)
    lines_npz = os.path.join(os.path.dirname(os.path.abspath(settled)), 'lines.npz')
    exits = np.load(lines_npz)['exit'] if os.path.exists(lines_npz) else np.full(len(G), 35.0)
    hk = SC.arr_key(P, N, *[e[0] for e in ears]); gk = SC.arr_key(np.concatenate(Gp))
    code = SC.module_key(LP) + [sorted(PULL_.items())]
    T = SC.cached(cache, 'rest-tie', (hk, gk, total_p, code), lambda: LP.stage_tie(P, N, Gp, total_p))
    lines, meta, extra = SC.cached(cache, 'rest-paths', (hk, gk, SC.arr_key(T['Tc'], T['axis'], exits[pull]), total_p, code),
                                   lambda: LP.stage_paths(P, N, ears, Gp, total_p, T, exits[pull]))
    rep = LP.gauges(T, lines, meta, ears, P)
    bangs = [G[i] for i in np.where(fr)[0]]
    surf = SF.Surface(SF.load_head(head))
    eye = SF.landmarks(surf)['pupil'][2]
    tips = np.array([b[-1] for b in bangs])
    Lb = np.array([np.linalg.norm(np.diff(b, axis=0), axis=1).sum() / MM for b in bangs])
    if 'added' in sec:
        rep['section_along_growth'] = dict(meridian=int(sec['meridian'].sum()), added=int(sec['added'].sum()))
    rep['bangs'] = dict(guides=int(fr.sum()), of=len(G), length_mm=np.round(np.percentile(Lb, [10, 50, 90])).tolist(),
                        tip_below_eye_mm=np.round(np.percentile((eye - tips[:, 2]) / MM, [10, 50, 90])).tolist(),
                        tips_in_front_of_face=int((tips[:, 1] < -0.2).sum()))
    rep['band_hairs_share'] = round(len(pull) / len(G), 3)
    # drawing: the pulled-back lines (head held as brushed; the tail straight down the bundle's axis, as low_pony.py
    # leaves it before Blender hangs it) and the bangs at rest
    flat = np.concatenate(lines)
    nn = np.array([len(l) for l in lines])
    G2 = dict(curl_over=0, fringe_roots=int(fr.sum()), order_swaps=0, stagnation_min=1.0)
    SC.cached(None, 'draw-rest', None, lambda: draw_rest(flat, nn, sec, bangs, T, rep, out, quick))
    rep['times'] = SC.report(); rep['total_s'] = round(time.time() - t0, 1)
    json.dump(rep, open(os.path.join(out, 'rest.json'), 'w'), indent=1, default=float)
    np.savez_compressed(os.path.join(out, 'rest-pony-lines.npz'), P=flat, n=nn, bang_P=np.concatenate(bangs),
                        bang_n=np.array([len(b) for b in bangs]), fringe=fr)
    # the pulled-back lines in low_pony.py's own layout, for pony_hang.py (the tail hung with the cheap rod solver)
    np.savez_compressed(os.path.join(out, 'pony-lines.npz'), P=flat, n=nn, hold=np.array([m['hold'] for m in meta]),
                        reach=np.array([m['reach'] for m in meta]))
    print(json.dumps(rep, indent=1, default=float))


def unpart_stage(rest_dir, rest2_dir, tie_settled, out, cache, hung_rest=None):
    """The hung pulled-back lines with the part faded out at the fringe's corner: each line moves by the difference
    between its brushed path without the part (rest2_dir, PULL_NOPART) and with it (rest_dir), matched by arc length,
    faded to nothing over UNPART_BAND_MM before the band, so the hung tail is kept. Writes OUT/settled.npz (X, n)."""
    A = np.load(os.path.join(rest_dir, 'pony-lines.npz')); B = np.load(os.path.join(rest2_dir, 'pony-lines.npz'))
    S = np.load(tie_settled); X, n = S['X'].astype(float), S['n']
    X0 = S['X0'] if 'X0' in S else None
    if hung_rest is not None:              # round 18: the tail was hung with an older, smaller fringe; the roots the
        # section now takes are dropped from the hung lines (the rest of the hang is kept: 1.4% of the band, not re-hung)
        old_fr = np.load(os.path.join(hung_rest, 'rest-pony-lines.npz'))['fringe']
        new_fr = np.load(os.path.join(rest_dir, 'rest-pony-lines.npz'))['fringe']
        assert not (old_fr & ~new_fr).any(), 'the new section must hold the old one'
        keep = ~new_fr[~old_fr]
        st = np.r_[0, np.cumsum(n)]
        X = np.concatenate([X[st[i]:st[i + 1]] for i in np.where(keep)[0]])
        X0 = np.concatenate([X0[st[i]:st[i + 1]] for i in np.where(keep)[0]]) if X0 is not None else None
        n = n[keep]
    sa = np.r_[0, np.cumsum(A['n'])]; sb = np.r_[0, np.cumsum(B['n'])]; sx = np.r_[0, np.cumsum(n)]
    out_X = X.copy(); moved = []
    arcs = lambda L: np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
    for i in range(len(n)):
        a = A['P'][sa[i]:sa[i + 1]].astype(float); b = B['P'][sb[i]:sb[i + 1]].astype(float)
        if np.abs(a - b).max() < 1e-9 if len(a) == len(b) else False:
            continue
        L = X[sx[i]:sx[i + 1]]; s = arcs(L); hold = A['hold'][i]
        ta, tb = arcs(a), arcs(b)
        ss = np.minimum(s, min(ta[-1], tb[-1]))
        d = np.stack([np.interp(ss * tb[-1] / max(ta[-1], 1e-9), tb, b[:, k]) - np.interp(ss, ta, a[:, k]) for k in range(3)], 1)
        w = 1 - BF_sm(hold - UNPART_BAND_MM * MM, hold, s)
        out_X[sx[i]:sx[i + 1]] = L + d * w[:, None]
        moved.append(np.linalg.norm(d * w[:, None], axis=1).max() / MM)
    sdf = glob_sdf(cache)                  # kept off the skin as the moved front lines are (trilinear keep-out, 1.5 mm)
    if sdf is not None:
        idx = [i for i in range(len(n)) if np.abs(out_X[sx[i]:sx[i + 1]] - X[sx[i]:sx[i + 1]]).max() > 0]
        lines = keep_out([out_X[sx[i]:sx[i + 1]] for i in range(len(n))], idx, sdf, iters=6)
        out_X = np.concatenate(lines)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, 'settled.npz'), X=out_X.astype(np.float32), n=n, X0=X0 if X0 is not None else out_X)
    mv = np.array(moved) if moved else np.zeros(1)
    G = dict(lines_moved=int((mv > 0.05).sum()), of=len(n), moved_mm_p50_p90_max=np.round(np.percentile(mv, [50, 90, 100]), 1).tolist())
    import shutil                          # the tie travels with the lines (front and ends read tie.json / tie.npz beside them)
    for f in ('tie.json', 'tie.npz'):
        q = os.path.join(os.path.dirname(os.path.abspath(tie_settled)), f)
        if os.path.exists(q):
            shutil.copy(q, os.path.join(out, f))
    json.dump(G, open(os.path.join(out, 'unpart.json'), 'w'), indent=1)
    print(json.dumps(G))


# Round 14b (John 2026-12-13, "Yes" to laying the hair just behind the fringe's section line forward over it): along
# the section line the pulled-back hair covered 14 strands per 1.5 mm (median) against 39 over the rest of the top,
# and it read as a pale line. Measured cause: the 60 pulled-back roots within 10 mm behind the line grow forward (the
# scalp field's direction, toward the line, at all 60) but their paths left them backward, 154 deg off that direction
# (median): a hair cannot leave its follicle against its growth. The standard profile's root rule is that a hair
# leaves along its growth at its exit angle and the comb then turns it (standard_profile.py; exit [P23]/[W25] in
# scalp_field.py). So each of those hairs now leaves along its growth and turns back over its own root on a circle of
# LAYFWD_R_MM in the plane of its growth and the skin normal (a hair brushed back against its growth stands up at the
# root); it reaches LAYFWD_R (1 - sin exit) forward over the line and joins its old path above its root, which then
# eases down onto the old path over LAYFWD_MERGE_MM. The loop's length comes off the tip, so each hair keeps its length.
LAYFWD_MM = 10.0           # DRAFT: two guide spacings behind the line (the 60 roots measured above)
LAYFWD_R_MM = 6.0          # EXPERIMENTAL: the turn's radius, just over the 5 mm the bend gauges count as a kink
LAYFWD_MERGE_MM = 45.0     # Iben et al. 2019 via hang_rods: what a set holds
LAYFWD_STEP_MM = 1.0       # TOOL: the loop's step
LAYFWD_SMOOTH_MM = 3.0     # TOOL: the join's smoothing (Gaussian sigma)
LAYFWD_SEG_MM = 2.5        # the rod segment the lines are kept at (standard profile root rule, 2.5 mm)


def layfwd_stage(rehang_dir, out, cache, quick):
    t0 = time.time()
    from scipy.spatial import cKDTree
    Z = np.load(os.path.join(rehang_dir, 'rehang-lines.npz'))
    X, n, grp, front = Z['P'].astype(float), Z['n'], Z['grp'], Z['front']
    st = np.r_[0, np.cumsum(n)]
    lines0 = [X[st[i]:st[i + 1]] for i in range(len(n))]
    surf = SF.Surface(SF.load_head(SF_HEAD))
    F = SC.cached(cache, 'scalp-field', (os.path.getsize(SF_HEAD), SC.module_key(SF)), lambda: SF.build(surf), keep=1)
    r0 = np.array([l[0] for l in lines0]); fi = np.where(front)[0]; bi = np.where(~front)[0]
    dj, jj = cKDTree(r0[fi]).query(r0[bi])
    k = cKDTree(F['P']).query(r0[bi])[1]
    g = F['dir'][k]; nrm = F['N'][k]; ex = np.radians(F['exit_deg'][k])
    toward = SF.unit(r0[fi[jj]] - r0[bi])
    sel = (dj < LAYFWD_MM * MM) & (r0[bi, 2] > 0.6) & ((g * toward).sum(1) > 0)
    def build():
        out_l = list(lines0); info = []
        for q in np.where(sel)[0]:
            i = bi[q]; L = lines0[i]; R = LAYFWD_R_MM * MM; e = ex[q]
            gt = SF.unit(g[q] - nrm[q] * (g[q] @ nrm[q]))
            phi = np.linspace(e, np.pi - e, max(int(R * (np.pi - 2 * e) / (LAYFWD_STEP_MM * MM)), 4))
            loop = L[0] + R * ((np.sin(phi) - np.sin(e))[:, None] * gt + (np.cos(e) - np.cos(phi))[:, None] * nrm[q])
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
            off = (loop[-1] - L[0])[None, :] * (1 - BF_sm(0.0, LAYFWD_MERGE_MM * MM, s))[:, None]
            body = L + off
            Ll = R * (np.pi - 2 * e); keep = s <= s[-1] - Ll        # the loop's length off the tip
            new = np.r_[loop, body[1:][keep[1:]]]
            # the loop's end joins the eased path with a corner: resample at LAYFWD_STEP_MM and smooth (Gaussian over
            # LAYFWD_SMOOTH_MM, the root and its first step held), well under the 45 mm bending length
            from scipy.ndimage import gaussian_filter1d
            sn = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(new, axis=0), axis=1))]
            su = np.arange(0.0, sn[-1], LAYFWD_SEG_MM * MM)
            Y = np.stack([np.interp(su, sn, new[:, c]) for c in range(3)], 1)
            Ys = gaussian_filter1d(Y, LAYFWD_SMOOTH_MM / LAYFWD_SEG_MM, axis=0, mode='nearest')
            hold = BF_sm(0.0, 2 * LAYFWD_SEG_MM * MM, su)[:, None]
            Y = Y * (1 - hold) + Ys * hold
            seg = np.linalg.norm(np.diff(Y, axis=0), axis=1)
            Y = np.r_[Y[:1], Y[0] + np.cumsum(np.diff(Y, axis=0) * (LAYFWD_SEG_MM * MM / np.maximum(seg, 1e-12))[:, None], 0)]
            out_l[i] = Y
            info.append((np.degrees(e), R * (1 - np.sin(e)) / MM, 2 * R * np.cos(e) / MM))
        return out_l, np.array(info)
    lines, info = SC.cached(cache, 'layfwd', (SC.arr_key(X, n), LAYFWD_MM, LAYFWD_R_MM, LAYFWD_MERGE_MM, LAYFWD_STEP_MM, LAYFWD_SMOOTH_MM, LAYFWD_SEG_MM,
                                              SC.fn_key(layfwd_stage)), build)
    sdf = glob_sdf(cache)
    if sdf is not None:
        lines = keep_out(lines, list(bi[sel]), sdf, iters=6)
    G = dict(lines_laid_forward=int(sel.sum()),
             exit_deg_p50=round(float(np.median(info[:, 0])), 1), reach_forward_mm_p50=round(float(np.median(info[:, 1])), 1),
             height_over_root_mm_p50=round(float(np.median(info[:, 2])), 1))
    R_ = []
    for i in bi[sel]:
        e_ = np.diff(lines[i], axis=0); ln = np.linalg.norm(e_, axis=1)
        c = (e_[1:] * e_[:-1]).sum(1) / np.maximum(ln[1:] * ln[:-1], 1e-18); a_ = np.arccos(np.clip(c, -1, 1))
        R_ += list(0.5 * (ln[1:] + ln[:-1]) / np.maximum(a_, 1e-9) / MM)
    G['bend_radius_mm_min'] = round(float(np.min(R_)), 1); G['bends_under_5mm'] = int((np.array(R_) < 5).sum())
    os.makedirs(out, exist_ok=True)
    G['cuts'] = part_cuts(lines, grp, surf, F, os.path.join(out, 'cuts.png'), 'Hair behind the section line laid forward over it')
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    json.dump(G, open(os.path.join(out, 'layfwd.json'), 'w'), indent=1, default=float)
    np.savez_compressed(os.path.join(out, 'layfwd-lines.npz'), P=np.concatenate(lines).astype(np.float32),
                        n=np.array([len(l) for l in lines]), grp=grp, front=front, moved=Z['moved'], laid=np.isin(np.arange(len(n)), bi[sel]))
    print(json.dumps(G, indent=1, default=float))


# Round 16 (John 2026-12-13: "Research crown whorls and how that spiral is produced and how it relates to all our
# problems", "The head is become ever more spiraled each step", then "Yes" to this rebuild). A follicle's slope is
# set once, when the growing brain stretches the fetal scalp at 10 to 12 weeks (Smith & Gong 1974; Paul 2016, PMC5008782),
# and a scalp has one point the streams leave, the whorl; a radial point with a sideways component is a whorl, and
# two opposed streams meeting make a cross (Wang, Chang & Nathans 2010, PMC2976288). Measured on r14: the pulled-back
# guides ahead of the crown left the skin 116 deg off their growth (median, first 3 mm; 79 % over 90), so the fringe
# and the pull-back met on the skin as two opposed streams (the pale line, the cross), and the r15 blend then added a
# sideways term at the fringe's corner (a second whorl: pulled-back nodes circling the corner 17 % -> 23 %). The r15
# blend is dropped. EXPERIMENTAL, NOT KEPT in the pipeline (result below). Here every pulled-back guide leaves along its growth at its exit angle (standard profile root
# rule, [P23]/[W25]) and turns into its brushed path on an arc: the tangent goes from the growth direction to the
# path's on a great circle (over the top where they are opposed) at radius ROOTTURN_R_MM. The radius is the
# elastica's boundary layer under the tie's pull, sqrt(EI / T): EI = 8e-9 N m2 (Goldstein, Warren & Ball 2012, the
# ponytail's bending modulus), 7.5 mm is T = 0.14 mN, about 9 hanging hairs' weight (EXPERIMENTAL: no measured tie
# tension; a tight tie, 10 mN, would turn in 1 mm, under the 2.5 mm rod segment). Every guide off its growth by
# more than ROOTTURN_DEG turns at the full radius (a radius scaled down with the disagreement made 174 kinks at the
# root). The path beyond is carried by
# the arc's end and eases back over ROOTTURN_MERGE_MM; the arc's length comes off the tip.
# Result (2026-12-13): roots off their growth 130 -> 23 deg (first 3 mm), section-line cover 32 -> 39 children per 1.5 mm,
# 0 nodes in skin; but every root draws a hook: median turn per guide in the top view 42 -> 172 deg, loops up to 13.6 mm
# high, bends under 5 mm 232 -> 371. Stopped after one round (the key number got worse) and shown to John.
ROOTTURN_R_MM = 7.5        # EXPERIMENTAL: see above. Three rod segments: at 6 mm the 2.5 mm rods drew the arc at 4 to 5 mm (1,693 bends under the 5 mm gauge)
ROOTTURN_DEG = 15.0        # DRAFT: under this disagreement the path already leaves along its growth (the exit angles' own range)
ROOTTURN_PATH_MM = 6.0     # TOOL: the path's direction is read over this run from the root (as the measurement above)
ROOTTURN_MERGE_MM = 45.0   # Iben et al. 2019 via hang_rods: what a set holds
ROOTTURN_STEP_MM = 1.0     # TOOL
ROOTTURN_SMOOTH_MM = 3.0   # TOOL: the join's smoothing (Gaussian sigma)
ROOTTURN_SEG_MM = 2.5      # the rod segment (standard profile root rule)
ROOTTURN_CLEAR_MM = 0.5    # DRAFT: at the root no hair lies under the hair yet (the 1 mm standard clearance is the stack's); a
                           # hair leaving at 15 deg is 0.65 mm up after one segment, so 1.5 mm pushed 1100 arcs into a kink
ROOTTURN_KEEP_N = 30       # TOOL: the keep-out reads the redrawn head of each line only (75 mm at 2.5 mm)
ROOTTURN_Z = 0.6           # the cap: below it the hair hangs beside the head and the comb's direction is the fall's


def root_angles(lines, idx, F, mm=3.0):
    """Each line's first mm against its root's growth direction (deg), and the root's field index."""
    from scipy.spatial import cKDTree
    r = np.array([lines[i][0] for i in idx]); k = cKDTree(F['P']).query(r)[1]
    out = []
    for i, kk in zip(idx, k):
        L = lines[i]; s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
        j = max(min(int(np.searchsorted(s, mm * MM)), len(L) - 1), 1)
        g = SF.unit((F['dir'][kk] - F['N'][kk] * (F['dir'][kk] @ F['N'][kk]))[None])[0]
        v = L[j] - L[0]; v = v - F['N'][kk] * (v @ F['N'][kk])
        out.append(np.degrees(np.arccos(np.clip(v @ g / max(np.linalg.norm(v), 1e-12), -1, 1))))
    return np.array(out), k


def rootturn_stage(rehang_dir, out, cache, quick):
    t0 = time.time()
    from scipy.ndimage import gaussian_filter1d
    Z = np.load(os.path.join(rehang_dir, 'rehang-lines.npz'))
    X, n, grp, front = Z['P'].astype(float), Z['n'], Z['grp'], Z['front']
    st = np.r_[0, np.cumsum(n)]
    lines0 = [X[st[i]:st[i + 1]] for i in range(len(n))]
    surf = SF.Surface(SF.load_head(SF_HEAD))
    F = SC.cached(cache, 'scalp-field', (os.path.getsize(SF_HEAD), SC.module_key(SF)), lambda: SF.build(surf), keep=1)
    r0 = np.array([l[0] for l in lines0])
    bi = np.where((~front.astype(bool)) & (r0[:, 2] > ROOTTURN_Z))[0]
    a0, k = root_angles(lines0, bi, F, ROOTTURN_PATH_MM)

    def build():
        out_l = list(lines0); info = []
        for q, i in enumerate(bi):
            if a0[q] < ROOTTURN_DEG:
                continue
            R = ROOTTURN_R_MM * MM
            L = lines0[i]; nrm = F['N'][k[q]]; e = np.radians(F['exit_deg'][k[q]])
            gt = SF.unit((F['dir'][k[q]] - nrm * (F['dir'][k[q]] @ nrm))[None])[0]
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
            j = max(min(int(np.searchsorted(s, ROOTTURN_PATH_MM * MM)), len(L) - 1), 1)
            t0_ = np.cos(e) * gt + np.sin(e) * nrm
            t1 = SF.unit((L[j] - L[0])[None])[0]
            th = np.arccos(np.clip(t0_ @ t1, -1, 1))
            m = max(int(R * th / (ROOTTURN_STEP_MM * MM)), 3)
            u = np.linspace(0, 1, m + 1)[:, None]
            T = (np.sin((1 - u) * th) * t0_ + np.sin(u * th) * t1) / max(np.sin(th), 1e-9)      # great circle
            T = SF.unit(T)
            # the arc must not dip into the skin: a tangent pointing into the head is laid on the skin
            dn = T @ nrm; T = SF.unit(T - np.minimum(dn, 0)[:, None] * nrm)
            arc = L[0] + np.r_[np.zeros((1, 3)), np.cumsum(0.5 * (T[1:] + T[:-1]) * (R * th / m), 0)]
            off = (arc[-1] - L[0])[None, :] * (1 - BF_sm(0.0, ROOTTURN_MERGE_MM * MM, s))[:, None]
            body = L + off
            keep = s <= s[-1] - R * th
            new = np.r_[arc, body[1:][keep[1:]]]
            sn = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(new, axis=0), axis=1))]
            # only the head of the line is redrawn (the arc and two segments past it); the old nodes follow
            cut = min(int(np.searchsorted(sn, R * th + 4 * ROOTTURN_SEG_MM * MM)), len(new) - 1)
            su = np.arange(0.0, sn[cut] - 0.5 * ROOTTURN_SEG_MM * MM, ROOTTURN_SEG_MM * MM)
            Y = np.stack([np.interp(su, sn, new[:, c]) for c in range(3)], 1)
            Y = np.r_[Y, new[cut:]]
            Ys = gaussian_filter1d(Y, ROOTTURN_SMOOTH_MM / ROOTTURN_SEG_MM, axis=0, mode='nearest')
            # smoothed only round the arc's end, where it meets the carried path (the arc itself is already round)
            jn = R * th / (ROOTTURN_SEG_MM * MM); ii = np.arange(len(Y))
            hold = (BF_sm(jn - 3, jn - 1, ii) * (1 - BF_sm(jn + 2, jn + 4, ii)) * (ii >= 2))[:, None]
            out_l[i] = Y * (1 - hold) + Ys * hold
            info.append((i, np.degrees(th), R / MM, ((arc - L[0]) @ nrm).max() / MM, ((arc - L[0]) @ gt).max() / MM))
        return out_l, np.array(info)
    lines, info = SC.cached(cache, 'rootturn', (SC.arr_key(X, n), ROOTTURN_R_MM, ROOTTURN_DEG, ROOTTURN_PATH_MM, ROOTTURN_MERGE_MM,
                                                ROOTTURN_STEP_MM, ROOTTURN_SMOOTH_MM, ROOTTURN_SEG_MM, ROOTTURN_Z,
                                                SC.fn_key(rootturn_stage), SC.fn_key(root_angles)), build)
    turned = info[:, 0].astype(int)
    sdf = glob_sdf(cache)
    inskin = None
    if sdf is not None:
        lines = SC.cached(cache, 'rootturn-keepout', (SC.arr_key(np.concatenate(lines), np.array([len(l) for l in lines])),
                                                      ROOTTURN_CLEAR_MM, ROOTTURN_KEEP_N, SC.fn_key(keep_out), EAR_KEY),
                          lambda: keep_out(lines, list(turned), sdf, clear_mm=ROOTTURN_CLEAR_MM, iters=6, upto=ROOTTURN_KEEP_N))
        from scipy.ndimage import map_coordinates
        Pn = np.concatenate([lines[i][2:] for i in turned])
        d = map_coordinates(sdf['d'].astype(float), ((Pn - sdf['lo']) / sdf['voxel']).T, order=1, mode='nearest')
        inskin = int((d < 0).sum())
    a1, _ = root_angles(lines, bi, F, 3.0); a0s, _ = root_angles(lines0, bi, F, 3.0)
    ahead = r0[bi, 1] < float(F['whorl'][1])
    G = dict(pulled_back_guides_on_cap=int(len(bi)), turned=int(len(turned)),
             root_vs_growth_deg_first_3mm=dict(
                 before_p50=round(float(np.median(a0s[ahead])), 1), after_p50=round(float(np.median(a1[ahead])), 1),
                 before_over_90_pct=round(float((a0s[ahead] > 90).mean() * 100), 1),
                 after_over_90_pct=round(float((a1[ahead] > 90).mean() * 100), 1), roots_ahead_of_whorl=int(ahead.sum())),
             turn_deg_p50=round(float(np.median(info[:, 1])), 1), radius_mm_p50=round(float(np.median(info[:, 2])), 1),
             height_over_root_mm=[round(float(x), 1) for x in np.percentile(info[:, 3], [50, 90, 100])],
             reach_along_growth_mm_p50=round(float(np.median(info[:, 4])), 1), nodes_in_skin=inskin)
    def bends(LL):                         # over the redrawn head of each line (the tail beyond is the hang's)
        R_ = []
        for i in turned:
            e_ = np.diff(LL[i][:ROOTTURN_KEEP_N], axis=0); ln = np.linalg.norm(e_, axis=1)
            c = (e_[1:] * e_[:-1]).sum(1) / np.maximum(ln[1:] * ln[:-1], 1e-18); a_ = np.arccos(np.clip(c, -1, 1))
            R_ += list(0.5 * (ln[1:] + ln[:-1]) / np.maximum(a_, 1e-9) / MM)
        return round(float(np.min(R_)), 1), int((np.array(R_) < 5).sum())
    G['bend_radius_mm_min_before_after'] = [bends(lines0)[0], bends(lines)[0]]
    G['bends_under_5mm_before_after'] = [bends(lines0)[1], bends(lines)[1]]
    os.makedirs(out, exist_ok=True)
    G['cuts'] = part_cuts(lines, grp, surf, F, os.path.join(out, 'cuts.png'), 'Pulled-back roots leaving along their growth, then turned back')
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    json.dump(G, open(os.path.join(out, 'rootturn.json'), 'w'), indent=1, default=float)
    tm = np.zeros(len(n), bool); tm[turned] = True
    np.savez_compressed(os.path.join(out, 'rootturn-lines.npz'), P=np.concatenate(lines).astype(np.float32),
                        n=np.array([len(l) for l in lines]), grp=grp, front=front, moved=Z['moved'], turned=tm)
    print(json.dumps(G, indent=1, default=float))


# Round 16b (John 2026-12-13, decision card: "Keep r16 and re-hang it"). The turned roots are settled as clamped rods
# (clamped_rods.solve, the hang's own solver and settings): the root's first segment is clamped along its growth, the
# hair past ROOTSETTLE_FREE_MM is held on its brushed path (the hold grows in over ROOTSETTLE_EASE_MM), and between
# them each hair is free under its bending stiffness, gravity, the skin and the stack of the other hair (fill).
ROOTSETTLE_MM = 95.0       # TOOL: the head of each line that is solved (the arc, up to 24 mm, the 45 mm merge, and a held run)
ROOTSETTLE_FREE_MM = 30.0  # DRAFT: free up to here: the longest arc (pi x 7.5 mm = 24 mm) and two segments
ROOTSETTLE_EASE_MM = 30.0  # DRAFT: the hold grows from 0 to 1 over this run


def rootsettle_stage(rootturn_dir, headmesh, body, out, cache, quick):
    import pony_hang as PH
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solvers', 'hair'))
    import clamped_rods as CR
    import hang_rods as HR
    t0 = time.time()
    Z = np.load(os.path.join(rootturn_dir, 'rootturn-lines.npz'))
    X, n, grp, front, turned = Z['P'].astype(float), Z['n'], Z['grp'], Z['front'], Z['turned']
    st = np.r_[0, np.cumsum(n)]
    lines0 = [X[st[i]:st[i + 1]] for i in range(len(n))]
    surf = SF.Surface(SF.load_head(SF_HEAD))
    F = SC.cached(cache, 'scalp-field', (os.path.getsize(SF_HEAD), SC.module_key(SF)), lambda: SF.build(surf), keep=1)
    ti = np.where(turned)[0]
    meshes = PH.load_meshes(headmesh, body)
    PH.BOX = FRONT_BOX
    sdf = SC.cached(cache, 'front-sdf', (SC.arr_key(*[x for m in meshes for x in m]), PH.VOXEL_MM, FRONT_BOX, SC.fn_key(PH.stage_field)),
                    lambda: PH.stage_field(meshes), keep=1)
    seg = PH.SEG_MM * MM
    heads, cut = [], []
    for i in ti:
        l = lines0[i]; s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]
        k = min(int(np.searchsorted(s, ROOTSETTLE_MM * MM)) + 1, len(l))
        heads.append(l[:k]); cut.append(k)
    X0, nn = front_start(heads, seg, untwist=False)
    arc = np.arange(X0.shape[1])[None] * seg / MM
    W = np.clip((arc - ROOTSETTLE_FREE_MM) / ROOTSETTLE_EASE_MM, 0, 1) ** 2 * np.ones((len(nn), 1))
    hp = PH.TOTAL_HAIRS / 2014.0
    rest_i = np.where(~turned)[0]
    under = PH.under_fill([lines0[i] for i in rest_i] + [lines0[i][c - 1:] for i, c in zip(ti, cut)], hp)
    hairs = np.full(len(nn), hp)
    kw = dict(PH.HANG)
    key = (SC.arr_key(X0, nn, hairs, under[0][::7], W), sorted(kw.items()), PH.FILL_REST, CR.BEND_LEN_MM,
           SC.file_key(CR.__file__), SC.file_key(HR.__file__), float(sdf['d'].sum()), 'rootsettle')
    Xh, rep = SC.cached(cache, 'rootsettle', key, lambda: CR.solve(
        X0, nn, sdf, seg, hairs=hairs, under=under, passes=kw['passes'], gravity=kw['gravity'], bend_len=CR.BEND_LEN_MM * MM,
        clear=kw['clear_mm'] * MM, friction=kw['friction'], fill_rest=PH.FILL_REST, fill_voxel=kw['fill_voxel_mm'] * MM, mm=MM,
        styled=(X0.copy(), W)), keep=3)
    lines = list(lines0)
    for j, i in enumerate(ti):
        tail = lines0[i][cut[j]:]
        hd = Xh[j, :nn[j]]
        if len(tail) and np.linalg.norm(tail[0] - hd[-1]) < 0.5 * seg:      # (no stub segment at the splice)
            hd = hd[:-1]
        lines[i] = np.r_[hd, tail] if len(tail) else hd
    os.makedirs(out, exist_ok=True)
    G = dict(solved=int(len(ti)), solve={k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items()
                                         if not isinstance(v, (list, dict, np.ndarray))})
    mv = np.concatenate([np.linalg.norm(Xh[j, :nn[j]] - X0[j, :nn[j]], axis=1) for j in range(len(ti))]) / MM
    G['moved_mm_p50_p90_max'] = np.round(np.percentile(mv, [50, 90, 100]), 2).tolist()

    def gauges(LL):
        h = np.array([(-surf.depth(LL[i][:14]) / MM).max() for i in ti])
        R_ = []
        for i in ti:
            e_ = np.diff(LL[i][:ROOTTURN_KEEP_N], axis=0); ln = np.linalg.norm(e_, axis=1)
            c = (e_[1:] * e_[:-1]).sum(1) / np.maximum(ln[1:] * ln[:-1], 1e-18); a_ = np.arccos(np.clip(c, -1, 1))
            R_ += list(0.5 * (ln[1:] + ln[:-1]) / np.maximum(a_, 1e-9) / MM)
        a, _ = root_angles(LL, ti, F, 3.0)
        Pn = np.concatenate([LL[i][2:ROOTTURN_KEEP_N] for i in ti])
        ix = np.clip(((Pn - sdf['lo']) / sdf['voxel'] + 0.5).astype(int), 0, np.array(sdf['d'].shape) - 1)
        return dict(loop_height_mm_p50_p90_max=np.round(np.percentile(h, [50, 90, 100]), 1).tolist(),
                    bends_under_5mm=int((np.array(R_) < 5).sum()), bend_radius_mm_min=round(float(np.min(R_)), 1),
                    root_vs_growth_deg_p50=round(float(np.median(a)), 1),
                    nodes_in_skin=int((sdf['d'][ix[:, 0], ix[:, 1], ix[:, 2]] < 0).sum()))
    G['before'] = gauges(lines0); G['after'] = gauges(lines)
    G['cuts_before'] = part_cuts(lines0, grp, surf, F, os.path.join(out, 'cuts-before.png'), 'Before: the root turn as drawn')
    G['cuts_after'] = part_cuts(lines, grp, surf, F, os.path.join(out, 'cuts-after.png'), 'After: the turned roots settled as clamped rods')
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    json.dump(G, open(os.path.join(out, 'rootsettle.json'), 'w'), indent=1, default=float)
    np.savez_compressed(os.path.join(out, 'rootsettle-lines.npz'), P=np.concatenate(lines).astype(np.float32),
                        n=np.array([len(l) for l in lines]), grp=grp, front=front, moved=Z['moved'], turned=turned)
    print(json.dumps(G, indent=1, default=float))


# Round 17 (John 2026-12-13: "Diagnose what is wrong with the pullback once you added the whorl", then "Yes" to making
# the pullback read the growth field). Measured on r14: low_pony.stage_paths takes each root's place and length from
# the standard and arcs it over the skin to the tie; the growth direction is not an input (only the exit angle sets
# the rise). On top ahead of the whorl the paths run 153 deg against growth (median, 100 % over 90), and the lift does
# not know it: 1.7 mm at 10 mm along for hair brushed with its growth and against it alike (corr -0.09).
# A hair leaves its follicle along its growth at its exit angle e; the comb then pulls it along the brushed path b.
# Its leaving angle to b is eps = atan2(sin e, cos e cos alpha), alpha the angle between growth and b on the skin
# (salon base control reads the same angle: off base 45 deg no lift, half off base 90 moderate, on base 135 maximum;
# Zoltan, eHair College lesson 5, as in docs/hair/standard-profile.md). Under the comb's and the tie's pull T the hair
# is an elastica, EI theta'' = T sin theta (Euler; theta from b), whose clamped solution is
# tan(theta/4) = tan(eps/4) exp(-s/lambda), lambda = sqrt(EI / T): it stands 2 lambda sin(eps/2) off b's line at its
# root's side and turns tightest at the root, radius lambda / (2 sin(eps/2)) (checked here against a direct
# integration: residual 1e-8, offset and deficit exact). The natural profile already holds hair brushed with its
# growth, so only the difference from eps = e is added: 2 lambda (sin(eps/2) - sin(e/2)). The shift is carried down the
# old path and eased out over ROOTLIFT_MERGE_MM; the length the turn uses comes off the tip.
ROOTLIFT_LAMBDA_MM = 4.0   # EXPERIMENTAL: sqrt(EI/T), EI = 8e-9 N m2 (Goldstein, Warren & Ball 2012); 4 mm is T = 0.5 mN
                           # per hair. No measured comb or tie tension: lift scales with it (on base 145 deg: 5.2 mm at 4)
ROOTLIFT_RUN = 4.0         # TOOL: the turn is drawn over 4 lambda (theta down to 3 deg from 145)
ROOTLIFT_STEP_MM = 1.0     # TOOL: the turn's step (the root radius at 145 deg is 2.1 mm, under the 2.5 mm rod)
ROOTLIFT_PATH_MM = 15.0    # TOOL: the brushed path's direction b is read over this run from the root
ROOTLIFT_MERGE_MM = 45.0   # Iben et al. 2019 via hang_rods: what a set holds
ROOTLIFT_Z = 0.6           # the cap (as ROOTTURN_Z)
ROOTLIFT_CLEAR_MM = 0.5    # as ROOTTURN_CLEAR_MM
# Round 23 (John 2026-12-13, "Yes" to pressing the lift down at the pullback's front edge). Measured on r21: the lift
# stands the hair within 30 mm behind the fringe's edge at 33 deg and 5 mm (9 deg and 1.8 mm before the lift), where
# nothing in front covers its roots. Cover wants it flat there: transplant practice sets exit angles of 5 to 10 deg at
# the temples and 15 to 20 deg at the frontal hairline, shallow angles lying flat "maximise shadow-blocking" (Charles
# Medical Group; StatPearls, Hair Transplantation: 15 to 20 deg frontal); and a sleek ponytail's hairline is gelled and
# brushed flat before it is tied (Davines, slick back ponytail: gel in sections from the front hairline, "brush from
# your hairline back"). So the elastica's added lift is pressed out next to the fringe's edge and eased in behind it.
ROOTLIFT_PRESS_MM = (15.0, 30.0)   # DRAFT: no added lift within 15 mm of the nearest fringe root, all of it from 30 mm


def rootlift_stage(rehang_dir, out, cache, quick):
    t0 = time.time()
    Z = np.load(os.path.join(rehang_dir, 'rehang-lines.npz'))
    X, n, grp, front = Z['P'].astype(float), Z['n'], Z['grp'], Z['front']
    st = np.r_[0, np.cumsum(n)]
    lines0 = [X[st[i]:st[i + 1]] for i in range(len(n))]
    surf = SF.Surface(SF.load_head(SF_HEAD))
    F = SC.cached(cache, 'scalp-field', (os.path.getsize(SF_HEAD), SC.module_key(SF)), lambda: SF.build(surf), keep=1)
    from scipy.spatial import cKDTree
    r0 = np.array([l[0] for l in lines0])
    bi = np.where((~front.astype(bool)) & (r0[:, 2] > ROOTLIFT_Z))[0]
    k = cKDTree(F['P']).query(r0[bi])[1]
    lam = ROOTLIFT_LAMBDA_MM * MM
    fi_ = np.where(front.astype(bool))[0]
    press = (BF_sm(ROOTLIFT_PRESS_MM[0] * MM, ROOTLIFT_PRESS_MM[1] * MM, cKDTree(r0[fi_]).query(r0[bi])[0])
             if len(fi_) and ROOTLIFT_PRESS_MM else np.ones(len(bi)))

    def build():
        out_l = list(lines0); info = []
        for q, i in enumerate(bi):
            L = lines0[i]; nrm = F['N'][k[q]]; e = np.radians(F['exit_deg'][k[q]])
            g = SF.unit((F['dir'][k[q]] - nrm * (F['dir'][k[q]] @ nrm))[None])[0]
            s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
            j = max(min(int(np.searchsorted(s, ROOTLIFT_PATH_MM * MM)), len(L) - 1), 1)
            b = L[j] - L[0]; b = SF.unit((b - nrm * (b @ nrm))[None])[0]
            alpha = np.arccos(np.clip(g @ b, -1, 1))
            t0_ = np.cos(e) * g + np.sin(e) * nrm
            eps = np.arccos(np.clip(t0_ @ b, -1, 1))
            m = SF.unit((t0_ - (t0_ @ b) * b)[None])[0]
            dH = 2 * lam * (np.sin(eps / 2) - np.sin(e / 2))
            # the elastica, eps -> 0 along b, and the natural one, e -> 0; the line takes their difference on its path
            ss = np.arange(0.0, ROOTLIFT_RUN * lam + 1e-12, ROOTLIFT_STEP_MM * MM)
            th = 4 * np.arctan(np.tan(eps / 4) * np.exp(-ss / lam))
            thn = 4 * np.arctan(np.tan(e / 4) * np.exp(-ss / lam))
            seg = np.diff(ss)[:, None]
            el = np.r_[np.zeros((1, 3)), np.cumsum(seg * 0.5 * ((np.cos(th[1:]) + np.cos(th[:-1]))[:, None] * b
                                                               + (np.sin(th[1:]) + np.sin(th[:-1]))[:, None] * m), 0)]
            # the old path's head, resampled at the same steps (its own lie on the skin, the natural lift)
            old = np.stack([np.interp(ss, s, L[:, c]) for c in range(3)], 1)
            nat_off = np.r_[np.zeros((1, 3)), np.cumsum(seg * 0.5 * ((np.cos(thn[1:]) + np.cos(thn[:-1]))[:, None] * b
                                                                    + (np.sin(thn[1:]) + np.sin(thn[:-1]))[:, None] * m), 0)]
            head = old + (el - nat_off) * press[q]
            D = head[-1] - old[-1]                       # carried down the rest of the old path, eased out
            jr = int(np.searchsorted(s, ss[-1]))
            rest = L[jr:]; sr = s[jr:] - ss[-1]
            body = rest + D[None] * (1 - BF_sm(0.0, ROOTLIFT_MERGE_MM * MM, sr))[:, None]
            deficit = 2 * lam * ((1 - np.cos(eps / 2)) - (1 - np.cos(e / 2))) * press[q]
            sb = ss[-1] + np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.r_[head[-1:], body], axis=0), axis=1))][1:]
            keepb = sb <= s[-1] - max(deficit, 0)
            out_l[i] = np.r_[head, body[keepb]]
            info.append((i, np.degrees(alpha), np.degrees(eps), dH / MM, np.degrees(e)))
        return out_l, np.array(info)
    lines, info = SC.cached(cache, 'rootlift', (SC.arr_key(X, n), ROOTLIFT_LAMBDA_MM, ROOTLIFT_RUN, ROOTLIFT_STEP_MM, ROOTLIFT_PATH_MM,
                                                ROOTLIFT_MERGE_MM, ROOTLIFT_Z, ROOTLIFT_PRESS_MM, SC.arr_key(front), SC.fn_key(rootlift_stage)), build)
    sdf = glob_sdf(cache)
    if sdf is not None:
        lines = SC.cached(cache, 'rootlift-keepout', (SC.arr_key(np.concatenate(lines), np.array([len(l) for l in lines])),
                                                      ROOTLIFT_CLEAR_MM, SC.fn_key(keep_out), EAR_KEY),
                          lambda: keep_out(lines, list(bi), sdf, clear_mm=ROOTLIFT_CLEAR_MM, iters=6, upto=40))
    alpha, eps, dH = info[:, 1], info[:, 2], info[:, 3]

    def h_at(LL, mm):
        out_ = []
        for i in bi:
            l = LL[i]; s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]
            j = min(int(np.searchsorted(s, mm * MM)), len(l) - 1)
            out_.append(-surf.depth(l[j:j + 1])[0] / MM)
        return np.array(out_)
    G = dict(lifted=int(len(bi)), lambda_mm=ROOTLIFT_LAMBDA_MM,
             leaving_angle_deg_p10_p50_p90=np.round(np.percentile(eps, [10, 50, 90]), 1).tolist(),
             added_lift_mm_p10_p50_p90_max=np.round(np.percentile(dH, [10, 50, 90, 100]), 2).tolist())
    for mm in (5, 10, 20, 40):
        h0, h1 = h_at(lines0, mm), h_at(lines, mm)
        G['height_at_%d_mm' % mm] = {}
        for lab, msk in (('with growth (<45)', alpha < 45), ('across (45-135)', (alpha >= 45) & (alpha < 135)), ('against (>135)', alpha >= 135)):
            G['height_at_%d_mm' % mm][lab] = [round(float(np.median(h0[msk])), 1), round(float(np.median(h1[msk])), 1), int(msk.sum())]
        G['height_at_%d_mm' % mm]['corr_with_alpha_before_after'] = [round(float(np.corrcoef(alpha, h0)[0, 1]), 2), round(float(np.corrcoef(alpha, h1)[0, 1]), 2)]
    if sdf is not None:
        from scipy.ndimage import map_coordinates
        Pn = np.concatenate([lines[i][2:60] for i in bi])
        d = map_coordinates(sdf['d'].astype(float), ((Pn - sdf['lo']) / sdf['voxel']).T, order=1, mode='nearest')
        G['nodes_in_skin'] = int((d < 0).sum())
    R_ = []
    for i in bi:
        e_ = np.diff(lines[i][:60], axis=0); ln = np.linalg.norm(e_, axis=1)
        c = (e_[1:] * e_[:-1]).sum(1) / np.maximum(ln[1:] * ln[:-1], 1e-18); a_ = np.arccos(np.clip(c, -1, 1))
        R_ += list(0.5 * (ln[1:] + ln[:-1]) / np.maximum(a_, 1e-9) / MM)
    R_ = np.array(R_)
    G['bend_radius_mm_min'] = round(float(R_.min()), 2); G['bends_under_2mm'] = int((R_ < 2).sum())
    os.makedirs(out, exist_ok=True)
    G['cuts'] = part_cuts(lines, grp, surf, F, os.path.join(out, 'cuts.png'), 'r17: the pullback lifted by its angle to the growth (elastica)')
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    json.dump(G, open(os.path.join(out, 'rootlift.json'), 'w'), indent=1, default=float)
    lm = np.zeros(len(n), bool); lm[bi] = True
    np.savez_compressed(os.path.join(out, 'rootlift-lines.npz'), P=np.concatenate(lines).astype(np.float32),
                        n=np.array([len(l) for l in lines]), grp=grp, front=front, moved=Z['moved'], lifted=lm,
                        alpha=np.bincount(bi, alpha, len(n)))
    print(json.dumps(G, indent=1, default=float))


# Round 22 (John 2026-12-13, on r21's full drawing: "Move the locks and show me"). Measured on r21: below 145 mm the
# fringe hangs 14 to 17 mm off the skin over the pulled-back roots in front of the ear (9 to 16 fringe guides over each
# root) and nothing shows; from 145 to 210 mm no fringe guide lies over them (0), and that band is the pale streak.
# The pulled-back hair cannot cover it (its elastica reaches 0.3 mm forward), so the fringe's outer locks are laid back
# over it, as a stylist overlaps sections ("to avoid splits, the curls must overlap", Milady ch. 17; "diagonal or
# slightly staggered boundaries can allow completed lengths to cross a visible division", Bass Brushes). Each outer
# lock (fringe root within OVERLAY_REACH_MM of the nearest pulled-back root, between OVERLAY_Z) leaves its root along
# the pulled-back hair's own comb direction there (so the two read as one direction where they overlap: r21, lines
# that cross on the surface read as tangle), runs past the seam by OVERLAY_PAST_MM at OVERLAY_GAP_MM over the pulled-
# back hair's stack, then turns down into its old fall: the shift at the turn is carried down the old path and eased
# out over OVERLAY_MERGE_MM, so the lock's tip stays where it was; the length the detour uses comes off the tip.
OVERLAY_REACH_MM = 12.0    # DRAFT: two and a half guide spacings (4.6 mm) from the seam: the locks whose root is at the edge
OVERLAY_PAST_MM = 8.0      # DRAFT: past the nearest pulled-back root (the bare band measured 14 mm wide, y -42 to -56)
OVERLAY_Z = (0.62, 0.98)   # the band with no fringe over the pulled-back roots (145 to 215 mm; ROOTLIFT_Z the cap)
OVERLAY_GAP_MM = 1.0       # the standard's clearance over the hair under it (stack_field CLEAR_MM)
OVERLAY_STACK_R_MM = 4.0   # TOOL: the pulled-back stack under a point is read within this radius
OVERLAY_MERGE_MM = 45.0    # Iben et al. 2019 via hang_rods: what a set holds
OVERLAY_TURN_MM = 10.0     # DRAFT: the turn down is smoothed over this (Gaussian sigma); at 6 mm, 39 bends under 5 mm at the turn
OVERLAY_STEP_MM = 1.0      # TOOL


def overlay_stage(rootlift_dir, out, cache, quick):
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter1d
    t0 = time.time()
    Z = np.load(os.path.join(rootlift_dir, 'rootlift-lines.npz'))
    X, n, grp, front = Z['P'].astype(float), Z['n'], Z['grp'], Z['front'].astype(bool)
    st = np.r_[0, np.cumsum(n)]
    lines0 = [X[st[i]:st[i + 1]] for i in range(len(n))]
    surf = SF.Surface(SF.load_head(SF_HEAD))
    F = SC.cached(cache, 'scalp-field', (os.path.getsize(SF_HEAD), SC.module_key(SF)), lambda: SF.build(surf), keep=1)
    R = np.array([l[0] for l in lines0])
    back = np.where(~front)[0]
    TB = cKDTree(R[back])
    d, j = TB.query(R)
    sel = np.where(front & (d < OVERLAY_REACH_MM * MM) & (R[:, 2] > OVERLAY_Z[0]) & (R[:, 2] < OVERLAY_Z[1])
                   & (np.abs(SF.theta(R)) > 0.3))[0]
    # the pulled-back stack: its nodes within 40 mm of their roots, for the height under a point
    Pb = np.concatenate([lines0[i][:16] for i in back]); hb = -surf.depth(Pb)
    TPb = cKDTree(SF.unit(Pb - SF.CENTRE))
    TF = cKDTree(F['P'])

    def comb(i_b):                                       # a pulled-back guide's direction over its first 10 mm, in the skin
        l = lines0[i_b]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]
        k = max(min(int(np.searchsorted(s, 10 * MM)), len(l) - 1), 1); return l[k] - l[0]

    def tangent(p, v):
        nr = F['N'][TF.query(p)[1]]; v = v - (v @ nr) * nr; return v / max(np.linalg.norm(v), 1e-12), nr

    def build():
        out_l = list(lines0); info = []
        for i in sel:
            L = lines0[i]; r = L[0]
            nb = TB.query(r, 3)[1]; ib = back[nb]
            u, _ = tangent(r, np.mean([comb(b) for b in ib], 0))
            to_seam, _ = tangent(r, R[ib].mean(0) - r)
            if u @ to_seam < 0.2:                        # the comb must carry the lock over the seam, not along it
                u, _ = tangent(r, u + to_seam)
            D = (np.linalg.norm(R[ib[0]] - r) + OVERLAY_PAST_MM * MM)
            pts = [r.copy()]; q = r.copy(); v = u.copy(); s_ = 0.0
            while s_ < D:
                v, nr = tangent(q, v)
                q = surf.point(SF.unit((q + v * OVERLAY_STEP_MM * MM - SF.CENTRE)[None]))[0]
                s_ += OVERLAY_STEP_MM * MM; pts.append(q)
            S = np.array(pts)
            # height: the pulled-back stack under each point plus the gap, rising from the root over the first 5 mm
            H = []
            for q in S:
                jj = TPb.query_ball_point(SF.unit((q - SF.CENTRE)[None])[0], OVERLAY_STACK_R_MM * MM / np.linalg.norm(q - SF.CENTRE))
                hh = hb[jj]; hh = hh[hh < 12 * MM]
                H.append((hh.max() if len(hh) else 0.0) + OVERLAY_GAP_MM * MM)
            ss = np.arange(len(S)) * OVERLAY_STEP_MM * MM
            # (the rise spans the way to the first pulled-back root, at least 8 mm: over 5 mm, 39 bends under 5 mm at
            # the root, the lock leaving nearly square to the skin)
            H = np.array(H) * BF_sm(0.0, max(8 * MM, np.linalg.norm(R[ib[0]] - r)), ss)
            H = np.maximum.accumulate(H) if len(H) else H
            N_ = np.array([F['N'][TF.query(q)[1]] for q in S])
            head = S + N_ * H[:, None]
            # the old path, its remainder after the same arc, shifted to the head's end and eased out
            sL = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
            jr = int(np.searchsorted(sL, ss[-1]))
            rest = L[jr:]; sr = sL[jr:] - sL[jr]
            Dv = head[-1] - rest[0]
            body = rest + Dv[None] * (1 - BF_sm(0.0, OVERLAY_MERGE_MM * MM, sr))[:, None]
            Y = np.r_[head, body[1:]]
            # resample at the rod segment, smooth the turn, keep the length
            sy = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]
            seg = 2.5 * MM; t = np.arange(0, min(sy[-1], sL[-1]) + 1e-12, seg)
            Y = np.stack([np.interp(t, sy, Y[:, c]) for c in range(3)], 1)
            k0 = int(round(ss[-1] / seg)); sig = OVERLAY_TURN_MM * MM / seg
            Ys = gaussian_filter1d(Y, sig, axis=0, mode='nearest')
            w = np.exp(-0.5 * ((np.arange(len(Y)) - k0) / (2 * sig)) ** 2); w[:3] = 0
            Y = Y + (Ys - Y) * w[:, None]
            out_l[i] = Y
            info.append((i, D / MM, float(H.max() / MM), float(np.degrees(np.arccos(np.clip(u @ to_seam, -1, 1))))))
        return out_l, np.array(info)
    lines, info = SC.cached(cache, 'overlay', (SC.arr_key(X, n), OVERLAY_REACH_MM, OVERLAY_PAST_MM, OVERLAY_Z, OVERLAY_GAP_MM,
                                               OVERLAY_STACK_R_MM, OVERLAY_MERGE_MM, OVERLAY_TURN_MM, SC.fn_key(overlay_stage)), build)
    sdf = glob_sdf(cache)
    if sdf is not None:
        lines = SC.cached(cache, 'overlay-keepout', (SC.arr_key(np.concatenate(lines), np.array([len(l) for l in lines])),
                                                     SC.fn_key(keep_out), EAR_KEY),
                          lambda: keep_out(lines, list(sel), sdf, iters=6))
    # gauges: fringe guides over the pulled-back roots in front of the ear, by height; bends; skin; tips
    def over_roots(LL):
        O = np.concatenate([LL[i] for i in np.where(front)[0]]); gO = np.repeat(np.where(front)[0], [len(LL[i]) for i in np.where(front)[0]])
        T = cKDTree(SF.unit(O - SF.CENTRE)); res = {}
        for z0, z1 in ((100, 125), (125, 145), (145, 175), (175, 210)):
            m = (~front) & (np.abs(R[:, 0]) > 0.15) & (R[:, 1] < -0.05) & (R[:, 2] / MM > z0) & (R[:, 2] / MM < z1)
            c = [len(np.unique(gO[T.query_ball_point(SF.unit((r - SF.CENTRE)[None])[0], 3 * MM / np.linalg.norm(r - SF.CENTRE))])) for r in R[m]]
            res['%d-%d mm' % (z0, z1)] = [int(m.sum()), float(np.median(c)) if c else None]
        return res
    G = dict(locks_laid=int(len(sel)), of_fringe=int(front.sum()))
    if len(info):
        G['run_mm_p10_p50_p90'] = np.round(np.percentile(info[:, 1], [10, 50, 90]), 1).tolist()
        G['height_mm_p50_max'] = [round(float(np.median(info[:, 2])), 1), round(float(info[:, 2].max()), 1)]
    G['fringe_guides_over_each_pulled_back_root'] = dict(before=over_roots(lines0), after=over_roots(lines))
    R_ = []
    for i in sel:
        e_ = np.diff(lines[i][:60], axis=0); ln = np.linalg.norm(e_, axis=1)
        c = (e_[1:] * e_[:-1]).sum(1) / np.maximum(ln[1:] * ln[:-1], 1e-18); a_ = np.arccos(np.clip(c, -1, 1))
        R_ += list(0.5 * (ln[1:] + ln[:-1]) / np.maximum(a_, 1e-9) / MM)
    R_ = np.array(R_) if R_ else np.array([99.0])
    G['bend_radius_mm_min'] = round(float(R_.min()), 2); G['bends_under_5mm'] = int((R_ < 5).sum())
    if sdf is not None:
        from scipy.ndimage import map_coordinates
        Pn = np.concatenate([lines[i][2:] for i in sel]) if len(sel) else np.zeros((0, 3))
        dd = map_coordinates(sdf['d'].astype(float), ((Pn - sdf['lo']) / sdf['voxel']).T, order=1, mode='nearest') if len(Pn) else np.zeros(0)
        G['nodes_in_skin'] = int((dd < 0).sum())
    tip0 = np.array([lines0[i][-1] for i in sel]); tip1 = np.array([lines[i][-1] for i in sel])
    if len(sel):
        G['tip_moved_mm_p50_max'] = np.round(np.percentile(np.linalg.norm(tip1 - tip0, axis=1) / MM, [50, 100]), 1).tolist()
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    os.makedirs(out, exist_ok=True)
    json.dump(G, open(os.path.join(out, 'overlay.json'), 'w'), indent=1, default=float)
    lm = np.zeros(len(n), bool); lm[sel] = True
    np.savez_compressed(os.path.join(out, 'overlay-lines.npz'), P=np.concatenate(lines).astype(np.float32),
                        n=np.array([len(l) for l in lines]), grp=grp, front=front, moved=Z['moved'], laid=lm)
    print(json.dumps(G, indent=1, default=float))


# Round 24 (John 2026-12-14: "use blender tools to fix", "density wont work", then "what do you suggest" / "ok" to a
# bridge section; card: "Lie down the side, fall before the ear"). Blender's Blend Hair Curves on the part strip
# (r24 preview, bangs-r24) raised the cover only from 35-40 to 39-49 strands and left strands hanging past the ear: a
# deformer mixes shapes, it cannot lay hair from one side across the part. The overlap has to be in the guides. r22 laid
# the fringe's outer locks back and then turned them 150 deg into their old fall (a hairpin standing 10 to 22 mm off the
# head; rejection 719). Here the same locks (fringe roots within OVERLAY_REACH_MM of a pulled-back root, in the band
# 145 to 215 mm where no fringe lies over the pulled-back roots) are combed on a diagonal: at each step the direction is
# the pulled-back hair's own comb there turned BRIDGE_DOWN_DEG toward gravity, in the skin (overlapping sections
# laid on a diagonal across the division: Milady ch. 17 "to avoid splits, the curls must overlap", Bass Brushes
# "diagonal or slightly staggered boundaries can allow completed lengths to cross a visible division"; over-direction
# down and forward, Redken). The lock lies at the pulled-back stack's height plus the standard's 1 mm gap, never
# behind the ear's front edge less BRIDGE_EAR_MM (the obstacle as the pullback's, EAR_OBSTACLE_MM, plus a hand width
# of lock), and once it reaches the ear's top it hangs straight down in front of the ear. No turn back to the old path:
# the whole lock is the new path, its length kept. The locks become their own interpolation groups (grp 3 left, 4 right)
# so no child mixes them with either side (the danglers of the Blend preview).
BRIDGE_REACH_MM = float(os.environ.get('LPB_BRIDGE_REACH', 20.0))   # r27: 20 mm, the reach whose side bands sit closest to the head's density (gauges/hair/side_density.py, sweep 12/16/20/22/24: worst ratio 1.73/1.40/1.21/1.21/1.25, mean deviation 9 % at 20). r26 (John: "Move even more bridge", "the middle lock has more hair to be moved back"): fringe roots within 24 mm of a pulled-back root (87 locks; 12 mm gave 48). Measured on the children: the seam band rises to 62-71 strands per spot (the head's 49-55), the fringe 4-8 mm past the part drops 55 -> 43
BRIDGE_DOWN_DEG = float(os.environ.get('LPB_BRIDGE_DOWN', 35.0))   # r28: 35 deg, from the side density gauge at 20 mm reach (30/35/40/45 deg: worst band 0.82/0.82/0.85/1.21, all other bands within 8 % at 35)
BRIDGE_EAR_MM = 6.0        # DRAFT: the lock keeps this far in front of the ear's front edge
BRIDGE_LAY_MAX_MM = 70.0   # DRAFT: the most a lock lies on the head before it hangs
BRIDGE_SMOOTH_MM = 6.0     # DRAFT: the turn into the hang smoothed over this (Gaussian sigma)
BRIDGE_CLOSE_MM = 3.0      # DRAFT: the fringe's rear edge overlaps the bridge's front by this
BRIDGE_CLOSE_FADE_MM = 30.0  # DRAFT: the push fades in over this much drop
BRIDGE_EXIT_DEG = 17.5     # the frontal hair's exit angle from the skin, 15 to 20 deg (StatPearls; Charles Medical Group)


def bridge_stage(rootlift_dir, out, cache, quick):
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter1d
    import gzip
    t0 = time.time()
    Z = np.load(os.path.join(rootlift_dir, 'rootlift-lines.npz'))
    X, n, grp, front = Z['P'].astype(float), Z['n'], Z['grp'].copy(), Z['front'].astype(bool)
    st = np.r_[0, np.cumsum(n)]
    lines0 = [X[st[i]:st[i + 1]] for i in range(len(n))]
    surf = SF.Surface(SF.load_head(SF_HEAD))
    F = SC.cached(cache, 'scalp-field', (os.path.getsize(SF_HEAD), SC.module_key(SF)), lambda: SF.build(surf), keep=1)
    R = np.array([l[0] for l in lines0])
    back = np.where(~front)[0]
    TB = cKDTree(R[back])
    d, j = TB.query(R)
    sel = np.where(front & (d < BRIDGE_REACH_MM * MM) & (R[:, 2] > OVERLAY_Z[0]) & (R[:, 2] < OVERLAY_Z[1])
                   & (np.abs(SF.theta(R)) > 0.3))[0]
    E = np.concatenate([np.array(e['p'], float).reshape(-1, 3) for e in json.load(gzip.open(EAR_HEAD))['ears']])
    ear_y = E[:, 1].min(); ear_top = E[:, 2].max()
    Pb = np.concatenate([lines0[i][:16] for i in back]); hb = -surf.depth(Pb)
    TPb = cKDTree(SF.unit(Pb - SF.CENTRE))
    TF = cKDTree(F['P'])
    cb = []
    for i_b in back:                                     # each pulled-back guide's comb over its first 10 mm
        l = lines0[i_b]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]
        k = max(min(int(np.searchsorted(s, 10 * MM)), len(l) - 1), 1); cb.append(SF.unit((l[k] - l[0])[None])[0])
    cb = np.array(cb)

    def tangent(p, v):
        nr = F['N'][TF.query(p)[1]]; v = v - (v @ nr) * nr; return v / max(np.linalg.norm(v), 1e-12), nr

    a = np.radians(BRIDGE_DOWN_DEG)
    keepF = np.setdiff1d(np.where(front)[0], sel)

    def build():
        out_l = list(lines0); info = []
        for i in sel:
            L = lines0[i]; r = L[0]
            sL = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
            pts = [r.copy()]; q = r.copy(); s_ = 0.0; v_prev = None
            while s_ < min(BRIDGE_LAY_MAX_MM * MM, 0.8 * sL[-1]) and q[2] > ear_top:
                dd, jj = TB.query(q, 3); w = 1 / np.maximum(dd, 1e-6)
                ub, nr = tangent(q, (cb[jj] * w[:, None]).sum(0))
                dn, _ = tangent(q, np.array([0.0, 0.0, -1.0]))
                v, _ = tangent(q, np.cos(a) * ub + np.sin(a) * dn)
                if q[1] + v[1] * MM > ear_y - BRIDGE_EAR_MM * MM:       # in front of the ear: no further back
                    v = dn
                if v_prev is not None and v @ v_prev < 0.9:           # turn at most 26 deg per mm
                    v, _ = tangent(q, v_prev + v)
                q = surf.point(SF.unit((q + v * MM - SF.CENTRE)[None]))[0]
                s_ += MM; pts.append(q); v_prev = v
            S = np.array(pts); ss = np.arange(len(S)) * MM
            H = []
            for p in S:
                jj = TPb.query_ball_point(SF.unit((p - SF.CENTRE)[None])[0], OVERLAY_STACK_R_MM * MM / np.linalg.norm(p - SF.CENTRE))
                hh = hb[jj]; hh = hh[hh < 12 * MM]
                H.append((hh.max() if len(hh) else 0.0) + OVERLAY_GAP_MM * MM)
            # the stack's height under the lock read in a 4 mm disc jumps from guide to guide: smoothed over 3 mm, so
            # the lock lies over the stack instead of tracing each guide (first draft: 34 bends under 5 mm along the lay)
            # the root leaves the skin at the frontal exit angle (15 to 20 deg: StatPearls; Charles Medical Group), not
            # flat: a smoothstep rise starts tangent to the skin and the keep-out then kinks it (42 bends under 5 mm at
            # nodes 1 and 2 on the first draft, 0 on r23's same locks)
            H = gaussian_filter1d(np.array(H), 3.0, mode='nearest')
            H = np.minimum(H, ss * np.tan(np.radians(BRIDGE_EXIT_DEG)))
            H = np.r_[0.0, gaussian_filter1d(H, 2.0, mode='nearest')[1:]]
            N_ = np.array([F['N'][TF.query(p)[1]] for p in S])
            lay = S + N_ * H[:, None]
            # the rest of the length falls as the fringe beside it falls (r24 first draft: straight down read as rods):
            # the nearest fringe lock left in place on this side, from the node at the lay's end height, moved onto it
            rest = sL[-1] - ss[-1]
            fj = keepF[np.argmin(np.linalg.norm(R[keepF] - r, axis=1) + 9 * (np.sign(R[keepF, 0]) != np.sign(r[0])))]
            Lf = lines0[fj]; kz = int(np.argmin(np.abs(Lf[:, 2] - lay[-1, 2]) + 9 * (np.arange(len(Lf)) < 2)))
            tail = Lf[kz:] - Lf[kz] + lay[-1]
            st_ = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(tail, axis=0), axis=1))]
            if st_[-1] < rest:                               # too short: carry on along its last direction
                e_ = SF.unit((tail[-1] - tail[-2])[None])[0]
                tail = np.r_[tail, tail[-1] + np.outer(np.arange(1, int((rest - st_[-1]) / MM) + 2) * MM, e_)]
            Y = np.r_[lay, tail[1:]]
            sy = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]
            seg = 2.5 * MM; t = np.arange(0, min(sy[-1], sL[-1]) + 1e-12, seg)
            Y = np.stack([np.interp(t, sy, Y[:, c]) for c in range(3)], 1)
            k0 = int(round(ss[-1] / seg)); sig = BRIDGE_SMOOTH_MM * MM / seg
            Ys = gaussian_filter1d(Y, sig, axis=0, mode='nearest')
            ww = np.exp(-0.5 * ((np.arange(len(Y)) - k0) / (2 * sig)) ** 2); ww[:3] = 0
            Y = Y + (Ys - Y) * ww[:, None]
            out_l[i] = Y
            to_b = R[back[TB.query(r)[1]]] - r
            info.append((i, ss[-1] / MM, float(H.max() / MM), float(r[1] / MM), float(S[:, 1].max() / MM)))
        return out_l, np.array(info)
    lines, info = SC.cached(cache, 'bridge', (SC.arr_key(X, n), BRIDGE_REACH_MM, OVERLAY_Z, OVERLAY_GAP_MM, OVERLAY_STACK_R_MM,
                                              BRIDGE_DOWN_DEG, BRIDGE_EAR_MM, BRIDGE_LAY_MAX_MM, BRIDGE_SMOOTH_MM, BRIDGE_EXIT_DEG,
                                              SC.fn_key(bridge_stage)), build)
    sdf = glob_sdf(cache)
    if sdf is not None:
        lines = SC.cached(cache, 'bridge-keepout', (SC.arr_key(np.concatenate(lines), np.array([len(l) for l in lines])),
                                                    SC.fn_key(keep_out), EAR_KEY),
                          lambda: keep_out(lines, list(sel), sdf, iters=6))
    # The fringe left in place closes onto the bridge (r27, John 2026-12-14: "this lock has to be pushed back like you
    # did to fix the new gap"). Measured on r26: from the cheekbone down (z 100 to 0 mm) the fringe's rear edge stands
    # 4 to 12 mm in front of the bridge's front edge, a see-through gap in the side view. Each side's gap is read per
    # 10 mm of height (bridge front-most y less fringe rear-most y), and the fringe's hanging nodes move back by it plus
    # BRIDGE_CLOSE_MM, so the two layers overlap as the sections over the seam do (Milady ch. 17, "the curls must
    # overlap"); none moves where the layers already overlap. The move fades in over the hang's first BRIDGE_CLOSE_FADE_MM
    # of drop below the bridge's lay, lengths restored from the root, keep-out after.
    keepF = np.setdiff1d(np.where(front)[0], sel)
    gidL = np.repeat(np.arange(len(lines)), [len(l) for l in lines]); Pall = np.concatenate(lines)
    isB = np.isin(gidL, sel); isF = np.isin(gidL, keepF)
    zb = np.arange(-0.6, 0.7, 10 * MM); moved_f = 0
    for sd in (-1, 1):
        gap = np.zeros(len(zb))
        for k, z0 in enumerate(zb):
            m = (np.abs(Pall[:, 2] - z0) < 5 * MM) & (Pall[:, 0] * sd > 0)
            if (m & isB).any() and (m & isF).any():
                gap[k] = Pall[m & isB, 1].min() - Pall[m & isF, 1].max()
        push = np.where(gap > 0, gap + BRIDGE_CLOSE_MM * MM, 0.0)
        push = np.convolve(push, np.ones(3) / 3, mode='same')
        ztop = zb[np.nonzero(push)[0].max()] if push.any() else -1
        for i in keepF:
            L = lines[i]
            if L[0, 0] * sd < 0 and abs(L[0, 0]) > 2 * MM:
                continue
            side_ok = L[:, 0] * sd > 0
            t = np.clip((ztop + 5 * MM - L[:, 2]) / (BRIDGE_CLOSE_FADE_MM * MM), 0, 1); w = t * t * (3 - 2 * t)
            dy = np.interp(L[:, 2], zb, push) * w * side_ok
            if dy.max() <= 0:
                continue
            Y = L.copy(); Y[:, 1] += dy
            sl = np.linalg.norm(np.diff(L, axis=0), axis=1)
            for k in range(1, len(Y)):
                e = Y[k] - Y[k - 1]; Y[k] = Y[k - 1] + e * (sl[k - 1] / max(np.linalg.norm(e), 1e-12))
            lines[i] = Y; moved_f += 1
    if sdf is not None and moved_f:
        lines = keep_out(lines, list(keepF), sdf, iters=6)
    grp[sel] = 3 + (R[sel, 0] > 0)                       # the bridge: its own group each side
    G = dict(locks=int(len(sel)), fringe_closed=int(moved_f), of_fringe=int(front.sum()), ear_front_mm=round(float(ear_y / MM), 1), ear_top_mm=round(float(ear_top / MM), 1))
    if len(info):
        G['lay_mm_p10_p50_p90'] = np.round(np.percentile(info[:, 1], [10, 50, 90]), 1).tolist()
        G['height_mm_p50_max'] = [round(float(np.median(info[:, 2])), 1), round(float(info[:, 2].max()), 1)]
        G['rearmost_y_mm_max'] = round(float(info[:, 4].max()), 1)
    # off the skin along each laid lock (the r22 fault: 10 to 22 mm)
    off = [-surf.depth(lines[i][:int(info[k, 1] / 2.5)]) / MM for k, i in enumerate(sel)] if len(sel) else []
    if off:
        offc = np.concatenate(off); G['laid_off_skin_mm_p50_p90_max'] = np.round(np.percentile(offc, [50, 90, 100]), 1).tolist()
    R_ = []
    for i in sel:
        e_ = np.diff(lines[i][:60], axis=0); ln = np.linalg.norm(e_, axis=1)
        c = (e_[1:] * e_[:-1]).sum(1) / np.maximum(ln[1:] * ln[:-1], 1e-18); a_ = np.arccos(np.clip(c, -1, 1))
        R_ += list(0.5 * (ln[1:] + ln[:-1]) / np.maximum(a_, 1e-9) / MM)
    R_ = np.array(R_) if R_ else np.array([99.0])
    G['bend_radius_mm_min'] = round(float(R_.min()), 2); G['bends_under_5mm'] = int((R_ < 5).sum())
    if sdf is not None and len(sel):
        from scipy.ndimage import map_coordinates
        Pn = np.concatenate([lines[i][2:] for i in sel])
        dd = map_coordinates(sdf['d'].astype(float), ((Pn - sdf['lo']) / sdf['voxel']).T, order=1, mode='nearest')
        G['nodes_in_skin'] = int((dd < 0).sum())
    tips = np.array([lines[i][-1] for i in sel]) if len(sel) else np.zeros((0, 3))
    G['tips_behind_ear_front'] = int((tips[:, 1] > ear_y).sum()) if len(tips) else 0
    G['length_change_mm_max'] = round(float(max([abs(np.linalg.norm(np.diff(lines[i], axis=0), axis=1).sum() - np.linalg.norm(np.diff(lines0[i], axis=0), axis=1).sum()) for i in sel] or [0]) / MM), 1)
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    os.makedirs(out, exist_ok=True)
    json.dump(G, open(os.path.join(out, 'bridge.json'), 'w'), indent=1, default=float)
    lm = np.zeros(len(n), bool); lm[sel] = True
    np.savez_compressed(os.path.join(out, 'bridge-lines.npz'), P=np.concatenate(lines).astype(np.float32),
                        n=np.array([len(l) for l in lines]), grp=grp, front=front, moved=Z['moved'], laid=lm)
    print(json.dumps(G, indent=1, default=float))


# Round 29 (John 2026-12-14: "cut everything below the ears", on #518's side curtains). The fringe and the bridge (the
# hair not pulled back) are cut where they pass the ear's lowest point (the head-blender export's ears: z 0.318 HH,
# 69.7 mm), each lock ending at that height (interpolated between nodes); the pulled-back hair and the tail are not
# cut. The children are trimmed to their guides' tips in lpb_blender_render.py (loose ends), so they end there too.
def earcut_stage(bridge_dir, out, cache, quick):
    import gzip
    Z = np.load(os.path.join(bridge_dir, 'bridge-lines.npz'))
    X, n, grp, front = Z['P'].astype(float), Z['n'], Z['grp'], Z['front'].astype(bool)
    st = np.r_[0, np.cumsum(n)]
    E = np.concatenate([np.array(e['p'], float).reshape(-1, 3) for e in json.load(gzip.open(EAR_HEAD))['ears']])
    zc = float(E[:, 2].min()) + EARCUT_OFFSET_MM * MM
    lines = []; cut = 0; cut_mm = []
    for i in range(len(n)):
        L = X[st[i]:st[i + 1]]
        if front[i] and (L[:, 2] < zc).any():
            k = int(np.argmax(L[:, 2] < zc))
            if k >= 2:
                f = (L[k - 1, 2] - zc) / max(L[k - 1, 2] - L[k, 2], 1e-12)
                tip = L[k - 1] + (L[k] - L[k - 1]) * f
                L2 = np.r_[L[:k], tip[None]]
                cut_mm.append((np.linalg.norm(np.diff(L, axis=0), axis=1).sum() - np.linalg.norm(np.diff(L2, axis=0), axis=1).sum()) / MM)
                L = L2; cut += 1
        lines.append(L)
    G = dict(cut_z_mm=round(zc / MM, 1), locks_cut=cut, of_front=int(front.sum()),
             cut_length_mm_p10_p50_p90=np.round(np.percentile(cut_mm, [10, 50, 90]), 1).tolist() if cut_mm else None)
    os.makedirs(out, exist_ok=True)
    json.dump(G, open(os.path.join(out, 'earcut.json'), 'w'), indent=1)
    keep = {k: Z[k] for k in Z.files if k not in ('P', 'n')}
    np.savez_compressed(os.path.join(out, 'earcut-lines.npz'), P=np.concatenate(lines).astype(np.float32),
                        n=np.array([len(l) for l in lines]), **keep)
    print(json.dumps(G, indent=1))


EARCUT_OFFSET_MM = 0.0     # the cut at the ear's lowest point (John: "below the ears")


# Round 29b (John 2026-12-14: "cut everything below the ears", "no only for that one lock", "the green ends where it
# meets the blue flow", "over the ear"). The bridge locks that run over the ear end where they meet the pulled-back
# flow: each bridge lock is cut at its first node within BLUEEND_TOL_MM of a pulled-back guide node below the ear's top
# (the tuck behind the ear), so the lock merges into that flow and does not hang on below it. Locks that never reach
# the pulled-back flow keep their length. Measured on r28: 21 of 87 bridge locks reach it within 3 mm, all at z 128 to
# 129 mm (the ear's top, 129.7).
BLUEEND_TOL_MM = 3.0       # DRAFT
OVER_EAR = os.environ.get('LPB_OVER_EAR', '1') == '1'   # bridge locks that pass over the ear end at it


def blueend_stage(bridge_dir, out, cache, quick):
    import gzip
    from scipy.spatial import cKDTree
    Z = np.load(os.path.join(bridge_dir, 'bridge-lines.npz'))
    X, n, front, laid = Z['P'].astype(float), Z['n'], Z['front'].astype(bool), Z['laid'].astype(bool)
    st = np.r_[0, np.cumsum(n)]; gid = np.repeat(np.arange(len(n)), n)
    E = np.concatenate([np.array(e['p'], float).reshape(-1, 3) for e in json.load(gzip.open(EAR_HEAD))['ears']])
    ztop = float(E[:, 2].max())
    T = cKDTree(X[(~front[gid]) & (X[:, 2] < ztop)])
    TE = {sd: (cKDTree(E[E[:, 0] * sd > 0][:, 1:]), E[E[:, 0] * sd > 0]) for sd in (-1, 1)}

    def over_ear_nodes(L):
        # nodes over the ear: inside its side-view outline (within 2.5 mm, y and z) and no nearer the mid-plane than the
        # ear point under them, so they hide the ear from the side
        sd = 1 if L[0, 0] > 0 else -1; t, Es = TE[sd]
        dd, jj = t.query(L[:, 1:])
        return np.where((L[:, 0] * sd > 0) & (dd < 2.5 * MM) & (np.abs(L[:, 0]) >= np.abs(Es[jj, 0]) - 0.5 * MM))[0]
    only = os.environ.get('LPB_BLUEEND_LOCKS')          # John: "only for that one lock": the marked lock (a guide index)
    only = set(int(x) for x in only.split(',')) if only else None
    lines = []; cut = []
    for i in range(len(n)):
        L = X[st[i]:st[i + 1]]
        if laid[i] and (only is None or i in only):
            d = T.query(L)[0]
            k = np.where((L[:, 2] < ztop) & (d < BLUEEND_TOL_MM * MM))[0]
            if OVER_EAR:                                 # John: "look at what lines flow over the ears and cut": a lock
                ke = over_ear_nodes(L)                   # that passes over the ear ends where it reaches it; one that
                k = ke[:1]                               # only grazes the ear's front keeps its length (John: "keep the
                                                         # one that grazes the ear tip")
            if len(k) and k[0] >= 3:
                cut.append((np.linalg.norm(np.diff(L, axis=0), axis=1).sum() - np.linalg.norm(np.diff(L[:k[0] + 1], axis=0), axis=1).sum()) / MM)
                L = L[:k[0] + 1]
        lines.append(L)
    G = dict(bridge_locks=int(laid.sum()), ended=len(cut), over_ear=OVER_EAR, ear_top_mm=round(ztop / MM, 1),
             cut_length_mm_p10_p50_p90=np.round(np.percentile(cut, [10, 50, 90]), 1).tolist() if cut else None)
    os.makedirs(out, exist_ok=True)
    json.dump(G, open(os.path.join(out, 'blueend.json'), 'w'), indent=1)
    keep = {k: Z[k] for k in Z.files if k not in ('P', 'n')}
    np.savez_compressed(os.path.join(out, 'blueend-lines.npz'), P=np.concatenate(lines).astype(np.float32),
                        n=np.array([len(l) for l in lines]), **keep)
    print(json.dumps(G, indent=1))


# Round 30 (John 2026-12-14: "declump orange"). Measured on r29b: the fringe's guides leave the scalp 4.7 mm apart
# (nearest neighbour, median) and draw together down the lock to 3.0 to 3.4 mm at three quarters of its length (closest
# tenth 1.9 mm): the lock narrows into a rope. Both sides measure the same, so both are spread (the standing symmetry
# rule). The round 6 declump (end_map / end_apply: pairs pushed apart in the plumb plane along the line between them,
# order kept, lengths restored, kept off the skin), with its target spacing set to the fringe's own root spacing
# instead of the packing spacing (1.17 mm), so each lock keeps the width it has at the roots (XGen Clumping's Clump Scale
# ramp to 0: the lock no tighter at the tip than at the root). Only the fringe moves; the weight starts at END_FROM of
# the length as in round 6.
def frdeclump_stage(src_npz, out, cache, quick):
    from scipy.spatial import cKDTree
    Z = np.load(src_npz)
    X, n, front, laid = Z['P'].astype(float), Z['n'], Z['front'].astype(bool), Z['laid'].astype(bool)
    st = np.r_[0, np.cumsum(n)]; gid = np.repeat(np.arange(len(n)), n)
    fr = front & ~laid
    R = X[st[:-1]][fr]
    gap0 = float(np.median(cKDTree(R).query(R, 2)[0][:, 1]) / MM)
    w, gap, over, frac = end_map(X, n, gap0)
    w = w * fr[gid]
    sdf = glob_sdf(cache)
    Y, pushed = end_apply(X, n, w, gap0, sdf, iters=FRDECLUMP_ITERS)
    # The pair pushes are node by node, so the moved lines wiggle (first draft: the lower fringe zigzagged in every
    # view). The move is smoothed along each strand (Gaussian over FRDECLUMP_SMOOTH_MM of arc), so each lock bends
    # gradually into its new place, then the lengths are restored from the root.
    from scipy.ndimage import gaussian_filter1d
    def bends(XX):
        c = 0
        for i in np.where(fr)[0]:
            e_ = np.diff(XX[st[i]:st[i + 1]], axis=0); ln = np.linalg.norm(e_, axis=1)
            a_ = np.arccos(np.clip((e_[1:] * e_[:-1]).sum(1) / np.maximum(ln[1:] * ln[:-1], 1e-18), -1, 1))
            c += int((0.5 * (ln[1:] + ln[:-1]) / np.maximum(a_, 1e-9) / MM < 5).sum())
        return c
    b_raw = bends(Y)
    for i in np.where(fr)[0]:
        a_, b_ = st[i], st[i + 1]; L0 = X[a_:b_]
        seg = np.linalg.norm(np.diff(L0, axis=0), axis=1); sig = FRDECLUMP_SMOOTH_MM * MM / max(np.median(seg), 1e-9)
        ramp = np.clip(np.cumsum(w[a_:b_] > 0) / max(2 * sig, 1), 0, 1)       # the smoothed move eased in from 0
        Dm = gaussian_filter1d(Y[a_:b_] - L0, sig, axis=0, mode='nearest') * (ramp * ramp * (3 - 2 * ramp))[:, None]
        Yi = L0 + Dm
        # lengths restored by resampling the smoothed curve along its own arc at the original spacing (a node-by-node
        # restore folds a curve the smoothing shortened back on itself: 927 kinks), carried on straight past its end
        sy = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Yi, axis=0), axis=1))]; t_ = np.r_[0.0, np.cumsum(seg)]
        Yr = np.stack([np.interp(t_, sy, Yi[:, c]) for c in range(3)], 1)
        over_ = t_ > sy[-1]
        if over_.any():
            e_ = SF.unit((Yi[-1] - Yi[-2])[None])[0]; Yr[over_] = Yi[-1] + np.outer(t_[over_] - sy[-1], e_)
        Y[a_:b_] = Yr
    if sdf is not None:
        LL = keep_out([Y[st[i]:st[i + 1]] for i in range(len(n))], list(np.where(fr)[0]), sdf, iters=4)
        Y = np.concatenate(LL)
    def gaps(XX):
        res = {}
        for f in (0.5, 0.75, 1.0):
            Q = []
            for i in np.where(fr)[0]:
                L = XX[st[i]:st[i + 1]]; sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
                Q.append([np.interp(f * sl[-1], sl, L[:, k]) for k in range(3)])
            Q = np.array(Q); d = cKDTree(Q).query(Q, 2)[0][:, 1] / MM
            res['%.2f' % f] = np.round(np.percentile(d, [10, 50]), 2).tolist()
        return res
    tips0 = X[st[1:] - 1][fr]; tips1 = Y[st[1:] - 1][fr]
    G = dict(target_spacing_mm=round(gap0, 2), fringe_guides=int(fr.sum()), nn_gap_p10_p50_before=gaps(X), after=gaps(Y),
             tip_moved_mm_p50_max=np.round(np.percentile(np.linalg.norm(tips1 - tips0, axis=1) / MM, [50, 100]), 1).tolist(),
             skin_pushes=pushed, bends_under_5mm=dict(before=bends(X), pushed=b_raw, smoothed=bends(Y)))
    os.makedirs(out, exist_ok=True)
    json.dump(G, open(os.path.join(out, 'frdeclump.json'), 'w'), indent=1)
    keep = {k: Z[k] for k in Z.files if k not in ('P', 'n')}
    np.savez_compressed(os.path.join(out, 'frdeclump-lines.npz'), P=Y.astype(np.float32), n=n, **keep)
    print(json.dumps(G, indent=1))


# Round 31 (John 2026-12-14: "cut green until it doesn't interfere with the head silhouette"). Measured on r30 from the
# front: between the temple and the jaw the bridge locks reach 0.47 head units from the mid-plane where everything else
# (skin, pulled-back hair, fringe, tail) reaches 0.39: an 18 mm bell outside the head's outline. A haircut is checked
# against its outline (Milady ch. 16: the perimeter guideline sets the silhouette; hair past it is cut to it), so each
# bridge lock is cut at its first node that leaves that outline in any of SILCUT_VIEWS views turned round the head
# (orthographic, level), the outline being the outermost skin or other hair at that height on that side of the view,
# widened by SILCUT_TOL_MM (the bridge lies one layer, 1 mm gap plus a lock's thickness, over the hair under it).
SILCUT_VIEWS = 24          # TOOL: views every 15 deg round the head
SILCUT_TOL_MM = 2.0        # DERIVED: bridge_stage's 1 mm gap over the stack plus about one lock's thickness
SILCUT_BIN_MM = 3.0        # TOOL: height bins of the outline
SILCUT_POINT_MM = float(os.environ.get('LPB_SILCUT_POINT', 0))   # DRAFT: point cut into the outline (0: blunt, r31)
SILCUT_SEED = 33


def silcut_stage(src_npz, out, cache, quick):
    from scipy.ndimage import maximum_filter1d
    from scipy.spatial import cKDTree
    Z = np.load(src_npz)
    X, n, laid = Z['P'].astype(float), Z['n'], Z['laid'].astype(bool)
    st = np.r_[0, np.cumsum(n)]; gid = np.repeat(np.arange(len(n)), n)
    V, _ = load_skin(float(X[:, 2].min()) - 0.05)
    R = np.r_[V, X[~laid[gid]]]
    z0 = float(min(R[:, 2].min(), X[:, 2].min())); nb = int((max(R[:, 2].max(), X[:, 2].max()) - z0) / (SILCUT_BIN_MM * MM)) + 2
    tol = SILCUT_TOL_MM * MM
    first = np.full(len(n), -1); views_hit = np.zeros(SILCUT_VIEWS, int)
    for k, yaw in enumerate(np.arange(SILCUT_VIEWS) * 2 * np.pi / SILCUT_VIEWS):
        ur, vr, _ = project(R, yaw, 0.0); ug, vg, _ = project(X, yaw, 0.0)
        br = ((vr - z0) / (SILCUT_BIN_MM * MM)).astype(int); bg = ((vg - z0) / (SILCUT_BIN_MM * MM)).astype(int)
        for sd in (-1, 1):
            env = np.zeros(nb); m = ur * sd > 0
            np.maximum.at(env, br[m], ur[m] * sd)
            env = maximum_filter1d(env, 3)                  # one bin each way, so a gap between bins is not an edge
            outside = laid[gid] & (ug * sd > env[bg] + tol)
            for i in np.unique(gid[outside]):
                j = np.where(outside[st[i]:st[i + 1]])[0][0]
                if first[i] < 0 or j < first[i]:
                    first[i] = j
            views_hit[k] += len(np.unique(gid[outside]))
    lines = []; cut = []
    rng = np.random.default_rng(SILCUT_SEED); tr_u = cKDTree(X[~laid[gid] & ~Z['front'].astype(bool)[gid]])
    for i in range(len(n)):
        L = X[st[i]:st[i + 1]]
        if SILCUT_POINT_MM > 0 and laid[i] and tr_u.query(L[-1])[0] < LAYEREND_ON_MM * MM:
            # the outline cut point-cut (round 33): each lock lying on the hair beneath ends a further 0 to
            # SILCUT_POINT_MM short (Milady: point cutting a perimeter), so the outline does not leave a blunt line
            s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
            e_ = s_[first[i]] if first[i] >= 0 else s_[-1]
            e_ = max(e_ - rng.uniform(0, SILCUT_POINT_MM) * MM, LAYEREND_MIN_MM * MM)
            first[i] = min(int(np.searchsorted(s_, e_)), len(L) - 1) if e_ < s_[-1] else first[i]
        if first[i] >= 0:
            k = max(first[i], 3)
            cut.append(np.linalg.norm(np.diff(L[k:], axis=0), axis=1).sum() / MM)
            L = L[:k + 1]
        lines.append(L)
    G = dict(bridge_locks=int(laid.sum()), cut=len(cut), tol_mm=SILCUT_TOL_MM,
             cut_mm_p10_p50_p90=np.round(np.percentile(cut, [10, 50, 90]), 1).tolist() if cut else None,
             locks_outside_per_view=views_hit.tolist())
    os.makedirs(out, exist_ok=True)
    json.dump(G, open(os.path.join(out, 'silcut.json'), 'w'), indent=1)
    keep = {k: Z[k] for k in Z.files if k not in ('P', 'n')}
    np.savez_compressed(os.path.join(out, 'silcut-lines.npz'), P=np.concatenate(lines).astype(np.float32),
                        n=np.array([len(l) for l in lines]), **keep)
    print(json.dumps(G, indent=1))


# Round 32 (John 2026-12-14, on #519's temple: "what do you do when you have layering hair that causes weird problems
# like this", then "make this fixes with proper smoothness gauges of how the fields align"). silcut left the bridge
# locks ending on one curve over the pulled-back hair: a weight line (Milady ch. 16). Measured on r31 with
# tools/gauges/hair/layer_align.py: the green's tips run 65 deg (median) to 107 deg (p90) off the flow beneath them,
# in the head's tangent plane, and neighbouring tips end 3.2 mm apart along their own direction (median). Two of the
# three standard fixes are in the lines here (the third, the tip taper, is a render setting in pony_render.py):
#  1. stagger: each lock is cut a further 0 to LAYEREND_STAGGER_MM (uniform, seeded), so neighbours end at different
#     lengths: point cutting into a layer's ends (Milady: point and slide cutting break a weight line).
#  2. turn into the flow: the lock's last stretch is turned, by a smoothstep weight, from its own direction to the
#     under-layer's local flow (the pulled-back guides' tangents, inverse-square mean of the 8 nearest, in the head's
#     tangent plane), so the end follows the grain it lies on (Fu et al. 2007: one smooth field; where two meet they
#     agree). The stretch is LAYEREND_MM or the turn's angle times LAYEREND_R_MM, whichever is longer, so no bend is
#     tighter than LAYEREND_R_MM (between flow_smooth's set bound 17.5 mm and the free bending length 45 mm). Each node
#     keeps its height off the skin (the keep-out field), so the lock stays one layer over the hair beneath.
LAYEREND_STAGGER_MM = float(os.environ.get('LPB_LAYEREND_STAGGER', 20.0))  # DRAFT: point cutting depth (Milady: cut into the ends)
LAYEREND_MM = 20.0          # DRAFT: the end stretch turned into the flow beneath, at least
LAYEREND_R_MM = 25.0        # DERIVED: the bend radius the turn keeps (> flow_smooth SET_R_MM 17.5)
LAYEREND_MIN_MM = 30.0      # TOOL: a lock never staggered shorter than this
LAYEREND_SEED = 32
# Round 33 (John 2026-12-14, #520's temple: "how do you transfer over these kinks so they read as beautiful lines flowing
# down the head", then "sure"). Round 32 packed a median 55 deg turn into the last 24 mm (radius near 25 mm) after a
# straight diagonal: a hook, and the hooks stacked above the ear. With LPB_LAYEREND_WHOLE the same turn runs from the
# root's lift to the tip: the direction is blended from the lock's own (the fringe's comb laid back) to the flow beneath
# by a smoothstep of the arc, the blended field of Fu et al. 2007 read along each lock, so the curvature rises and falls
# once along the lock (no spike: G2, the curvature comb) and a 55 deg turn over 80 mm bends at about 90 mm radius.
LAYEREND_WHOLE = os.environ.get('LPB_LAYEREND_WHOLE', '0') == '1'
LAYEREND_ROOT_MM = 6.0      # the root's lift kept as it is (BRIDGE_SMOOTH_MM)
LAYEREND_ON_MM = 20.0       # TOOL: a tip with no pulled-back guide this near is hanging free, not lying on a layer
LAYEREND_SMOOTH_MM = 6.0    # TOOL: the height correction smoothed along the strand (as BRIDGE_SMOOTH_MM)


def layerend_stage(src_npz, out, cache, quick):
    from scipy.spatial import cKDTree
    from scipy.ndimage import map_coordinates
    Z = np.load(src_npz)
    X, n, front, laid = Z['P'].astype(float), Z['n'], Z['front'].astype(bool), Z['laid'].astype(bool)
    st = np.r_[0, np.cumsum(n)]; gid = np.repeat(np.arange(len(n)), n)
    T = np.zeros_like(X)
    for i in range(len(n)):
        if n[i] > 1:
            T[st[i]:st[i + 1]] = SF.unit(np.gradient(X[st[i]:st[i + 1]], axis=0))
    und = (~front[gid]) & (~laid[gid]); tree = cKDTree(X[und]); Tu = T[und]
    R0 = X[st[:-1]]; C = np.r_[R0[:, 0].mean(), R0[:, 1].mean(), R0[:, 2].min()]
    def tplane(v, q):
        nr = SF.unit(q - C); return SF.unit(v - (v * nr).sum(-1, keepdims=True) * nr)
    def flow(q):
        d, j = tree.query(q, 8); w = 1.0 / np.maximum(d, 0.5 * MM) ** 2
        return tplane((Tu[j] * w[..., None]).sum(-2), q)
    sdf = glob_sdf(cache)
    D = sdf['d'].astype(float); gd = np.gradient(D, sdf['voxel'])
    def probe(Y):
        c = ((Y - sdf['lo']) / sdf['voxel']).T
        return (map_coordinates(D, c, order=1, mode='nearest'),
                np.stack([map_coordinates(g, c, order=1, mode='nearest') for g in gd], 1))
    rng = np.random.default_rng(LAYEREND_SEED)
    lines = []; cuts = []; turns = []
    for i in range(len(n)):
        L = X[st[i]:st[i + 1]].copy()
        if not laid[i] or len(L) < 4 or tree.query(L[-1])[0] > LAYEREND_ON_MM * MM:
            lines.append(L); continue                    # a lock that hangs free past the hair beneath (the graze locks
                                                         # John kept full length) is not a layer end here
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
        c = min(rng.uniform(0, LAYEREND_STAGGER_MM) * MM, max(s[-1] - LAYEREND_MIN_MM * MM, 0))
        k = max(int(np.searchsorted(s, s[-1] - c)), 3)
        L = L[:k + 1]; s = s[:k + 1]; cuts.append(c / MM)
        tip_t = tplane(SF.unit(L[-1] - L[-2]), L[-1]); f_t = flow(L[-1])
        th = float(np.arccos(np.clip((tip_t * f_t).sum(), -1, 1)))
        Lt = min(max(LAYEREND_MM * MM, th * LAYEREND_R_MM * MM), 0.6 * s[-1])
        if LAYEREND_WHOLE:                               # round 33: the turn spread over the whole lock past its root
            Lt = s[-1] - LAYEREND_ROOT_MM * MM
        j0 = int(np.searchsorted(s, s[-1] - Lt)); j0 = max(j0, 2)
        h0 = probe(L)[0]
        Y = L.copy(); seg = np.linalg.norm(np.diff(L, axis=0), axis=1)
        from scipy.ndimage import gaussian_filter1d
        ks = np.arange(j0 + 1, len(L)); t0 = SF.unit(L[ks] - L[ks - 1])
        u = np.clip((s[ks] - s[j0]) / max(s[-1] - s[j0], 1e-9), 0, 1); w = (u * u * (3 - 2 * u))[:, None]
        sig = LAYEREND_SMOOTH_MM * MM / max(np.median(seg), 1e-9)
        for _ in range(2):                               # the flow read where the lock goes, then again on that path;
            fk = flow(0.5 * (Y[ks] + Y[ks - 1]))         # the target directions smoothed along the strand (the
            fk = np.where(((fk * t0).sum(1) > -0.9)[:, None], fk, t0)      # 8-nearest flow jitters node to node)
            dk = SF.unit(gaussian_filter1d((1 - w) * t0 + w * fk, sig, axis=0, mode='nearest'))
            for m, k_ in enumerate(ks):
                Y[k_] = Y[k_ - 1] + seg[k_ - 1] * dk[m]
        # each node back to its own height off the skin, so the lock stays one layer over the hair beneath; the
        # correction is smoothed along the strand (Gaussian over LAYEREND_SMOOTH_MM: node-by-node it kinked every lock,
        # 75 of 75 under the 17.5 mm set bound) and the lengths restored by resampling along the arc
        for _ in range(3):
            d_, g_ = probe(Y)
            dY = ((h0 - d_) / np.maximum(np.linalg.norm(g_, axis=1), 1e-9))[:, None] * SF.unit(g_)
            dY[:j0 + 1] = 0
            Y = Y + gaussian_filter1d(dY, LAYEREND_SMOOTH_MM * MM / max(np.median(seg), 1e-9), axis=0, mode='nearest') * (np.arange(len(Y)) > j0)[:, None]
        sy = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]
        Y = np.stack([np.interp(np.minimum(s, sy[-1]), sy, Y[:, c_]) for c_ in range(3)], 1) if sy[-1] >= s[-1] else Y
        turns.append((np.degrees(th), Lt / MM))
        lines.append(Y)
    P = np.concatenate(lines); nn = np.array([len(l) for l in lines])
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gauges', 'hair'))
    import layer_align as LA
    tu = np.array(turns)
    G = dict(locks=len(cuts), stagger_mm_p50_max=np.round(np.percentile(cuts, [50, 100]), 1).tolist(),
             turn_deg_p50_p90=np.round(np.percentile(tu[:, 0], [50, 90]), 1).tolist(),
             turn_stretch_mm_p50_max=np.round(np.percentile(tu[:, 1], [50, 100]), 1).tolist(),
             gauge_before=LA.gauge(X, n, front, laid), gauge_after=LA.gauge(P, nn, front, laid))
    os.makedirs(out, exist_ok=True)
    json.dump(G, open(os.path.join(out, 'layerend.json'), 'w'), indent=1)
    keep = {k: Z[k] for k in Z.files if k not in ('P', 'n')}
    np.savez_compressed(os.path.join(out, 'layerend-lines.npz'), P=P.astype(np.float32), n=nn, **keep)
    print(json.dumps(G, indent=1))


# Round 34 (John 2026-12-14, on #523's temple: the green's ends stop on top of the pulled-back hair and cast dark notches;
# "let each lock sink to the hair beneath over its last 15 mm so the ends tuck in instead of stopping on top"). Measured
# on r33 (the render's guides, tools/gauges/hair/layer_align.py --sdf): each layer lock keeps its height off the skin to
# its tip, so its tip stands 2.1 mm (median; p90 4.7 mm) over the pulled-back guides within 15 mm of it: a step whose
# edge the key light shades. In a cut, a lock's ends are thinned by point cutting into them, so the lock's thickness
# runs out over that depth and its last hairs lie in the hair beneath (deep point cutting / point texturizing goes
# 1/2 to 1 inch, 12.7 to 25 mm, into the ends: open-exam-prep, Illinois cosmetology 5.3; Milady ch. 16, texturizing
# blends a weight line). So over its last TUCK_MM each lock's height off the skin falls from its own height to the
# height of the hair beneath at its tip (the median height of the pulled-back guide nodes within TUCK_UNDER_MM), by a
# smootherstep (C2, so the curvature comb has no jump where the sink starts). A drop h over a length L bends at a least
# radius of L^2 / (5.77 h) (the quintic's peak second derivative, 10 / sqrt(3)), so L grows to keep TUCK_R_MM where the
# drop is deep, up to the deep point cut's 25 mm. The lock's path over the skin is kept: only its height changes.
# Measured while building it: r33's tips do not only stand one layer up, they rise 3 to 6 mm off it over their last
# 10 to 20 mm (each lock runs on straight where the skull falls away toward the ear, a ruler laid on a ball), and
# those raised ends stand outside the head's outline in the front view. So the target is read node by node: the end
# keeps the gap it lies at (its median over the TUCK_LAY_MM before the end zone), never more, then sinks to the hair
# beneath by the smootherstep.
TUCK_MM = float(os.environ.get('LPB_TUCK_MM', 15.0))   # JOHN 2026-12-14 (inside the 12.7 to 25 mm point-cut depth)
TUCK_MAX_MM = float(os.environ.get('LPB_TUCK_MAX', 25.4))   # RESEARCH: deep point cutting's 1 inch
TUCK_R_MM = float(os.environ.get('LPB_TUCK_R', 50.0))      # DRAFT: the sink's least bend radius. Tried 17.5 (flow_smooth's
                            # set bound), 35 and 50: comb spikes 37 / 33 / 24 (r33: 13), nodes under 17.5 mm 44 / 35 / 24 (r33: 12);
                            # at 50 the sinks run 16.6 mm (median) to 21 mm, still inside the point cut's 12.7 to 25.4 mm
TUCK_UNDER_MM = 15.0        # TOOL: the hair beneath read within this of the tip (the guides' nodes are 1 to 5 mm away)
TUCK_SMOOTH_MM = 6.0        # TOOL: the normal smoothed along the strand (as LAYEREND_SMOOTH_MM)
TUCK_LAY_MM = 20.0          # TOOL: the stretch before the end whose gap is the lock's own laid height
TUCK_FLOOR_MM = 1.5         # END_CLEAR_MM below: never closer to the skin than the keep-out


def tuck_heights(sdf):
    from scipy.ndimage import map_coordinates
    D = sdf['d'].astype(float); gd = np.gradient(D, sdf['voxel'])
    def probe(Y):
        c = ((Y - sdf['lo']) / sdf['voxel']).T
        return (map_coordinates(D, c, order=1, mode='nearest'),
                np.stack([map_coordinates(g, c, order=1, mode='nearest') for g in gd], 1))
    return probe


def layertuck_lines(X, n, front, laid, sdf):
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter1d
    st = np.r_[0, np.cumsum(n)]; gid = np.repeat(np.arange(len(n)), n)
    probe = tuck_heights(sdf)
    und = (~front[gid]) & (~laid[gid]); tree = cKDTree(X[und]); hu = probe(X[und])[0]
    Y = X.copy(); rows = []
    for i in np.where(laid)[0]:
        a, b = st[i], st[i + 1]; L = X[a:b]
        if len(L) < 4 or not (tree.query(L[-1])[0] < TUCK_UNDER_MM * MM):
            continue                                     # a tip hanging free (the graze locks): nothing to tuck into
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
        seg = max(float(np.median(np.diff(s))), 1e-9); sg = TUCK_SMOOTH_MM * MM / seg
        h, g = probe(L)
        # the hair beneath, read at every node (median height of the pulled-back guide nodes within TUCK_UNDER_MM),
        # smoothed along the strand; where none is near, the lock's own height is kept
        d, j = tree.query(L, 16); ok = d < TUCK_UNDER_MM * MM
        hb = np.array([np.median(hu[j[k][ok[k]]]) if ok[k].any() else np.nan for k in range(len(L))])
        hb = np.where(np.isnan(hb), h, hb); hb = np.maximum(gaussian_filter1d(hb, sg, mode='nearest'), TUCK_FLOOR_MM * MM)
        gap = gaussian_filter1d(h - hb, sg, mode='nearest')   # read off a 1.5 mm voxel field: smoothed, not node by node
        # the gap the lock lies at where it lies (its median over TUCK_LAY_MM before the end); r33's tips rise off it
        # over their last 10 to 20 mm (the lock runs on straight where the skull falls away toward the ear: a ruler on
        # a ball), which is the notch's edge
        lay = (s >= s[-1] - (TUCK_MAX_MM + TUCK_LAY_MM) * MM) & (s < s[-1] - TUCK_MAX_MM * MM)
        g_lay = float(np.clip(np.median(gap[lay]) if lay.any() else 0.0, 0.0, None))
        drop = max(float(gap[-1]), 0.0)
        Lt = min(max(TUCK_MM * MM, math.sqrt(5.77 * TUCK_R_MM * MM * max(min(drop, g_lay), 1e-6))), TUCK_MAX_MM * MM, 0.5 * s[-1])
        u = np.clip((s - (s[-1] - Lt)) / Lt, 0, 1); w = u ** 3 * (u * (6 * u - 15) + 10)
        # the end lies at its laid gap, then sinks to the hair beneath by the smootherstep: only ever lowered; the
        # lowering eased in over the end zone's first TUCK_LAY_MM so it starts at zero
        target = np.minimum(gap, (1 - w) * g_lay)
        v = np.clip((s - (s[-1] - (TUCK_MAX_MM + TUCK_LAY_MM) * MM)) / (TUCK_LAY_MM * MM), 0, 1)
        dh = (gap - target) * v ** 3 * (v * (6 * v - 15) + 10)
        nrm = SF.unit(gaussian_filter1d(g, sg, axis=0, mode='nearest'))
        gl = np.maximum(np.linalg.norm(g, axis=1), 1e-3)
        Y[a:b] = L - (dh / gl)[:, None] * nrm
        rows.append((i, (gap[-1]) / MM, Lt / MM, g_lay / MM))
    return Y, np.array(rows)


def layertuck_stage(src_npz, out, cache, quick):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gauges', 'hair'))
    import layer_align as LA
    t0 = time.time()
    Z = np.load(src_npz)
    X, n, front, laid = Z['P'].astype(float), Z['n'], Z['front'].astype(bool), Z['laid'].astype(bool)
    sdf = glob_sdf(cache)
    key = (SC.arr_key(X, n, front, laid), SC.fn_key(layertuck_lines), SC.fn_key(tuck_heights), SC.fn_key(glob_sdf))
    Y, rows = SC.cached(cache, 'layertuck', key, lambda: layertuck_lines(X, n, front, laid, sdf))
    st = np.r_[0, np.cumsum(n)]
    dl = [abs(np.linalg.norm(np.diff(Y[st[i]:st[i + 1]], axis=0), axis=1).sum()
              - np.linalg.norm(np.diff(X[st[i]:st[i + 1]], axis=0), axis=1).sum()) / MM for i in np.where(laid)[0]]
    tk = rows[rows[:, 1] > 0]
    G = dict(locks_tucked=int(len(tk)), layer_locks=int(laid.sum()),
             drop_mm_p10_p50_p90=np.round(np.percentile(tk[:, 1], [10, 50, 90]), 2).tolist(),
             sink_length_mm_p50_max=np.round(np.percentile(tk[:, 2], [50, 100]), 1).tolist(),
             length_change_mm_max=round(float(max(dl)), 2), tuck_mm=TUCK_MM,
             gauge_before=LA.gauge(X, n, front, laid, sdf=sdf), gauge_after=LA.gauge(Y, n, front, laid, sdf=sdf),
             times=SC.report(), total_s=round(time.time() - t0, 1))
    os.makedirs(out, exist_ok=True)
    json.dump(G, open(os.path.join(out, 'layertuck.json'), 'w'), indent=1)
    keep = {k: Z[k] for k in Z.files if k not in ('P', 'n')}
    np.savez_compressed(os.path.join(out, 'layertuck-lines.npz'), P=Y.astype(np.float32), n=n, **keep)
    print(json.dumps(G, indent=1))


# Round 35 (John 2026-12-14, #524's side view: "spread the outer lock over the entire section framed by the inner ones
# align the fields"). Measured on r34 from the side: the fringe's hanging locks (38 a side) fall in front of the cheek
# as one band, and the long bridge locks that graze the ear (3 a side) fall about 25 mm behind them; the section
# between is covered only by the band's back edge, so it reads see-through. Hair models fill a section between its
# framing curves by interpolating them (Yuksel, Schaefer & Keyser 2009, Hair Meshes: strands fill the volume between a
# section's faces; Fu et al. 2007: the field between drawn directions is the harmonic, here across one dimension the
# linear, blend of its boundaries). So below where each lock leaves the head, the fringe locks of a side are spread
# across the section by their order front to back: lock r of N goes to lerp(front edge, back edge, r / N) at its own
# height, the front edge being the side's frontmost fringe lock and the back edge the mean of the grazing locks, both
# read at that height; so the directions across the section blend from the front edge's to the back edge's and no two
# locks cross. The move eases in by a smootherstep over SPREAD_EASE_MM of height below the point where the lock is
# SPREAD_OFF_MM off the skin, each lock keeps its length (resampled along its new arc), and the skin keep-out applies.
SPREAD_OFF_MM = 5.0        # TOOL: a lock hangs free past this height off the skin
SPREAD_EDGE_SMOOTH_MM = 8.0   # TOOL: the edges read off single locks, smoothed over this height
SPREAD_KERNEL_MM = 3.0      # DRAFT: the locks' distribution across the section smoothed by this (about the fringe's root spacing, 4.7 mm)
SPREAD_SMOOTH_MM = float(os.environ.get('LPB_SPREAD_SMOOTH', 15.0))   # DRAFT: the offset smoothed along each lock (as FRDECLUMP_SMOOTH_MM)
SPREAD_BIN_MM = 3.0         # TOOL: the coverage bins across the section
SPREAD_EASE_MM = 30.0      # DRAFT: the spread eased in over this drop (about two lock widths of the band, 12 mm each)


def spread_lines(X, n, front, laid, sdf, mass=None):
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter1d
    st = np.r_[0, np.cumsum(n)]; gid = np.repeat(np.arange(len(n)), n)
    probe = tuck_heights(sdf)
    und = (~front[gid]) & (~laid[gid]); tree = cKDTree(X[und])
    graze = [i for i in np.where(laid)[0] if tree.query(X[st[i + 1] - 1])[0] > LAYEREND_ON_MM * MM
             and X[st[i + 1] - 1, 2] < X[st[i], 2] - 0.5]          # the long locks that hang past the ear
    Y = X.copy(); info = {}
    def hang(i):                                     # the part of a lock that hangs free (past SPREAD_OFF_MM off the skin)
        L = X[st[i]:st[i + 1]]; off = np.where(probe(L)[0] > SPREAD_OFF_MM * MM)[0]
        return (off[0] if len(off) else len(L)), L
    def at_z(L, z):                                  # a hanging lock's point at height z (its hanging part falls monotonic)
        o = np.argsort(L[:, 2])
        return np.stack([np.interp(z, L[o, 2], L[o, c], left=np.nan, right=np.nan) for c in range(3)], -1)
    dz = 1.0 * MM
    for sd in (-1, 1):
        F = [i for i in np.where(front & ~laid)[0] if X[st[i], 0] * sd > 0]
        G = [i for i in graze if X[st[i], 0] * sd > 0]
        if not F or not G:
            continue
        H = {i: hang(i) for i in F + G}
        zg = np.arange(min(H[i][1][-1, 2] for i in F + G), max(H[i][1][H[i][0], 2] if H[i][0] < len(H[i][1]) else -9 for i in F + G), dz)
        # At each height the side section runs from the frontmost hanging fringe lock (kept where it is) to the grazing
        # locks' mean (the back edge). The locks between are spread by one monotone map of y (front to back, in the
        # side view): y' = front + (back - front) C(y), C the locks' own distribution across the section smoothed by
        # SPREAD_KERNEL_MM (an equalisation: as many locks in each stretch of the section). A monotone map keeps their
        # order at every height, so no two cross; the offsets are smoothed along each lock over SPREAD_EDGE_SMOOTH_MM.
        Fp = np.stack([at_z(H[i][1][H[i][0]:], zg) for i in F])            # (nF, nz, 3)
        Be = np.nanmean(np.stack([at_z(H[g][1][H[g][0]:], zg) for g in G]), 0)
        yb = Be[:, 1]
        Dy = np.full(Fp.shape[:2], np.nan)
        from math import erf
        Phi = np.vectorize(lambda t: 0.5 * (1 + erf(t / math.sqrt(2))))
        for k in range(len(zg)):
            y = Fp[:, k, 1]; m = ~np.isnan(y)
            if m.sum() < 3 or np.isnan(yb[k]) or yb[k] <= np.nanmin(y):
                continue
            yy = y[m]; y0 = yy.min(); wm = (np.ones(len(F)) if mass is None else np.asarray([mass[i] for i in F], float))[m]
            sgm = SPREAD_KERNEL_MM * MM
            # each lock weighted by the hair it carries (its children: the interpolation's own count, --mass), so
            # the section gets as much hair in each stretch, not as many guides
            C = np.array([(wm * Phi((v - yy) / sgm)).sum() for v in yy]) / wm.sum()
            C0 = (wm * Phi((y0 - yy) / sgm)).sum() / wm.sum()
            Dy[m, k] = y0 + (yb[k] - y0) * (C - C0) / max(1 - C0, 1e-9) - yy
        Nf = len(F)
        for r, i in enumerate(F):
            k0, L = H[i]
            if k0 >= len(L) - 2:
                continue
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
            dyz = Dy[r]; okz = ~np.isnan(dyz)
            if okz.sum() < 5:
                continue
            # the map changes in steps where a lock starts or ends at a height: smoothed over height first
            # (nan-aware: Gaussian of the values over Gaussian of the weights)
            sz = SPREAD_SMOOTH_MM * MM / dz
            dyz = gaussian_filter1d(np.where(okz, dyz, 0.0), sz, mode='nearest') / np.maximum(gaussian_filter1d(okz * 1.0, sz, mode='nearest'), 1e-6)
            d = np.interp(L[:, 2], zg[okz], dyz[okz])                        # held past the ends of the section
            seg = max(float(np.median(np.diff(s))), 1e-9)
            z_top = zg[okz][-1]; z0 = min(L[k0, 2], z_top)
            u = np.clip((z0 - L[:, 2]) / (SPREAD_EASE_MM * MM), 0, 1); w = u ** 3 * (u * (6 * u - 15) + 10)
            w[:k0] = 0
            d = gaussian_filter1d(d * w, SPREAD_SMOOTH_MM * MM / seg, mode='nearest') * (w > 0)
            Q = L.copy(); Q[:, 1] += d
            sq = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
            Qr = np.stack([np.interp(np.minimum(s, sq[-1]), sq, Q[:, c]) for c in range(3)], 1)
            ex = s > sq[-1]
            if ex.any():
                e_ = SF.unit((Q[-1] - Q[-2])[None])[0]; Qr[ex] = Q[-1] + np.outer(s[ex] - sq[-1], e_)
            Y[st[i]:st[i + 1]] = Qr
        info[int(sd)] = dict(fringe=Nf, graze=len(G))
    LL = keep_out([Y[st[i]:st[i + 1]] for i in range(len(n))], list(np.where(front & ~laid)[0]), sdf, iters=4)
    return np.concatenate(LL), info, graze


def spread_gauge(P, n, front, laid, graze, sd_list=(-1, 1), mass=None):
    """Across the side section at heights every 10 mm below the cheek: the widest gap between neighbouring locks (front
    to back, in the side view) and the angle between neighbours' tangents; the curvature comb's spikes on the fringe."""
    st = np.r_[0, np.cumsum(n)]
    gaps, angs, holes, fill = [], [], 0, []
    for sd in sd_list:
        ids = [i for i in np.where(front & ~laid)[0] if P[st[i], 0] * sd > 0] + [i for i in graze if P[st[i], 0] * sd > 0]
        for z in np.arange(-0.25, 0.05, 10 * MM):
            pts = []
            for i in ids:
                L = P[st[i]:st[i + 1]]; k = np.argmax(L[:, 2]); D = L[k:]
                if not (D[:, 2].min() < z < D[:, 2].max()):
                    continue
                j = np.where((D[:-1, 2] >= z) & (D[1:, 2] < z))[0]
                if not len(j):
                    continue
                j = j[0]; t = (D[j, 2] - z) / max(D[j, 2] - D[j + 1, 2], 1e-12)
                pts.append((D[j, 1] + t * (D[j + 1, 1] - D[j, 1]), SF.unit((D[j + 1] - D[j])[None])[0], 1.0 if mass is None else float(mass[i])))
            if len(pts) < 3:
                continue
            pts.sort(key=lambda q: q[0]); y = np.array([q[0] for q in pts]); T = np.array([q[1] for q in pts])
            # the hair across the section, front lock to grazing locks, per SPREAD_BIN_MM: a hole is a bin under a
            # quarter of the section's median (the see-through gaps of #524)
            ms = np.array([q[2] for q in pts]); b = np.arange(y[0], y[-1] + SPREAD_BIN_MM * MM, SPREAD_BIN_MM * MM)
            if len(b) > 2:
                hst = np.histogram(y, b, weights=ms)[0]; md = max(np.median(hst), 1e-9)
                holes += int((hst < 0.25 * md).sum()); fill.append(float(hst.min() / md))
            gaps.append(float(np.diff(y).max() / MM))
            angs += np.degrees(np.arccos(np.clip((T[1:] * T[:-1]).sum(1), -1, 1))).tolist()
    pc = lambda v, q: np.round(np.percentile(v, q), 1).tolist() if len(v) else None
    return dict(widest_gap_mm_p50_p90_max=pc(gaps, [50, 90, 100]), neighbour_angle_deg_p50_p90=pc(angs, [50, 90]),
                heights=len(gaps), hair_holes=holes, emptiest_bin_over_median_p10_p50=pc(fill, [10, 50]))


def spread_stage(src_npz, out, cache, quick, MASS=None):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gauges', 'hair'))
    import layer_align as LA
    t0 = time.time()
    Z = np.load(src_npz)
    X, n, front, laid = Z['P'].astype(float), Z['n'], Z['front'].astype(bool), Z['laid'].astype(bool)
    sdf = glob_sdf(cache)
    key = (SC.arr_key(X, n, front, laid), SC.fn_key(spread_lines), SC.fn_key(keep_out), SC.fn_key(glob_sdf))
    mass = np.load(MASS) if MASS else None             # children per guide (tools/hair/lpb_children_count.py)
    key = key + (SC.arr_key(mass),)
    Y, info, graze = SC.cached(cache, 'spread', key, lambda: spread_lines(X, n, front, laid, sdf, mass))
    fl = front & ~laid                                   # the fringe read as the layer for the comb (its own locks)
    cb = lambda P: {k: v for k, v in LA.gauge(P, n, np.zeros_like(fl), fl).items() if k in ('comb_spikes', 'kinks_under_5mm', 'bend_min_radius_mm_p10_min')}
    G = dict(sides=info, mass=bool(MASS), before=dict(spread_gauge(X, n, front, laid, graze, mass=mass), **cb(X)),
             after=dict(spread_gauge(Y, n, front, laid, graze, mass=mass), **cb(Y)), times=SC.report(), total_s=round(time.time() - t0, 1))
    os.makedirs(out, exist_ok=True)
    json.dump(G, open(os.path.join(out, 'spread.json'), 'w'), indent=1)
    keep = {k: Z[k] for k in Z.files if k not in ('P', 'n')}
    np.savez_compressed(os.path.join(out, 'spread-lines.npz'), P=Y.astype(np.float32), n=n, **keep)
    print(json.dumps(G, indent=1))


# Round 36 (John 2026-12-14, #525's side with the temple above the ear circled: "release this hair"). The green bridge
# locks were laid back over the temple and cut at the ear (r29 earcut, 69 of 75) or tucked into the pulled-back hair
# (r34); only the grazing locks (3 a side, kept long in r29b) hang free in front of the ear. Released, a lock falls
# the way the hair beside it falls: its path past the root's lift is the grazing locks' fall, read relative to their
# roots and blended by inverse-square distance between the roots (the field interpolated from its neighbours, Fu et
# al. 2007), joined to its own path over RELEASE_JOIN_MM (its root lift and first turn kept), and as long as the
# grazing locks less a point-cut stagger of 0 to LAYEREND_STAGGER_MM (the same cut as the layer's ends). It keeps its
# group, so its children interpolate with the grazing locks'.
RELEASE_JOIN_MM = 30.0     # DRAFT: about the lock's first turn over the temple
RELEASE_SEED = 36


def release_lines(X, n, front, laid, sdf):
    from scipy.spatial import cKDTree
    st = np.r_[0, np.cumsum(n)]; gid = np.repeat(np.arange(len(n)), n)
    und = (~front[gid]) & (~laid[gid]); tree = cKDTree(X[und])
    graze = [i for i in np.where(laid)[0] if tree.query(X[st[i + 1] - 1])[0] > LAYEREND_ON_MM * MM
             and X[st[i + 1] - 1, 2] < X[st[i], 2] - 0.5]
    rel = [i for i in np.where(laid)[0] if i not in graze]
    rng = np.random.default_rng(RELEASE_SEED)
    arc = lambda L: np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
    lines = [X[st[i]:st[i + 1]] for i in range(len(n))]
    for i in rel:
        L = lines[i]; sd = np.sign(L[0, 0]); G = [g for g in graze if np.sign(X[st[g], 0]) == sd]
        if not G:
            continue
        d = np.array([np.linalg.norm(X[st[g]] - L[0]) for g in G]); wg = 1 / np.maximum(d, 1 * MM) ** 2; wg /= wg.sum()
        seg = float(np.median(np.diff(arc(L))))
        Lg = sum(wg[k] * arc(X[st[g]:st[g + 1]])[-1] for k, g in enumerate(G))
        Ln = max(Lg - rng.uniform(0, LAYEREND_STAGGER_MM) * MM, arc(L)[-1])
        t = np.arange(0, Ln + 1e-9, seg)
        def rel_path(g):                                  # a grazing lock's fall relative to its root, at arc t
            Q = X[st[g]:st[g + 1]]; s = arc(Q); tt = np.minimum(t, s[-1])
            P = np.stack([np.interp(tt, s, Q[:, c]) for c in range(3)], 1)
            ex = t > s[-1]
            if ex.any():
                P[ex] = Q[-1] + np.outer(t[ex] - s[-1], SF.unit((Q[-1] - Q[-2])[None])[0])
            return P - Q[0]
        T = L[0] + sum(wg[k] * rel_path(g) for k, g in enumerate(G))
        s0 = arc(L); own = np.stack([np.interp(np.minimum(t, s0[-1]), s0, L[:, c]) for c in range(3)], 1)
        u = np.clip(t / (RELEASE_JOIN_MM * MM), 0, 1); w = u ** 3 * (u * (6 * u - 15) + 10)
        Q = own * (1 - w)[:, None] + T * w[:, None]
        sq = arc(Q); Q = np.stack([np.interp(np.minimum(t, sq[-1]), sq, Q[:, c]) for c in range(3)], 1)
        lines[i] = Q
    LL = keep_out(lines, rel, sdf, iters=4)
    return LL, rel, graze


def release_stage(src_npz, out, cache, quick):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gauges', 'hair'))
    import layer_align as LA
    t0 = time.time()
    Z = np.load(src_npz)
    X, n, front, laid = Z['P'].astype(float), Z['n'], Z['front'].astype(bool), Z['laid'].astype(bool)
    sdf = glob_sdf(cache)
    key = (SC.arr_key(X, n, front, laid), SC.fn_key(release_lines), SC.fn_key(keep_out), SC.fn_key(glob_sdf))
    LL, rel, graze = SC.cached(cache, 'release', key, lambda: release_lines(X, n, front, laid, sdf))
    nn = np.array([len(l) for l in LL]); P = np.concatenate(LL)
    lay = np.zeros_like(laid); lay[rel] = True
    cb = lambda PP, NN: {k: v for k, v in LA.gauge(PP, NN, np.zeros_like(laid), lay).items() if k in ('comb_spikes', 'kinks_under_5mm', 'bend_min_radius_mm_p10_min', 'comb_peak_over_median_p50_p90')}
    tips = np.array([l[-1, 2] for k, l in enumerate(LL) if k in rel]) / MM
    G = dict(released=len(rel), grazing=len(graze), tip_z_mm_p10_p50_p90=np.round(np.percentile(tips, [10, 50, 90]), 0).tolist(),
             before=cb(X, n), after=cb(P, nn), times=SC.report(), total_s=round(time.time() - t0, 1))
    os.makedirs(out, exist_ok=True)
    json.dump(G, open(os.path.join(out, 'release.json'), 'w'), indent=1)
    keep = {k: Z[k] for k in Z.files if k not in ('P', 'n')}
    np.savez_compressed(os.path.join(out, 'release-lines.npz'), P=P.astype(np.float32), n=nn, **keep)
    print(json.dumps(G, indent=1))


# Round 37 (John 2026-12-14, #526's side close-up: "cut to chin", then "go back to old density"). The side curtain
# (the fringe, the released and the grazing locks) is cut at the chin: the menton, the chin's lowest point on the
# midline (the skin's lowest point at |x| < 4 mm and more than 70 mm in front of the head's centre plane), measured on
# the one mannequin's skin. Each lock ends where it first passes below that height, a further 0 to CHIN_POINT_MM
# short (point cutting a perimeter, Milady ch. 16, as SILCUT_POINT_MM), so the line is soft, not blunt.
CHIN_POINT_MM = 10.0       # DRAFT: point-cut depth into the perimeter (half the layer ends' 20 mm: a perimeter line)
CHIN_SEED = 37


def chin_height():
    V, _ = load_skin(-0.5); Vm = V / MM
    m = (np.abs(Vm[:, 0]) < 4) & (Vm[:, 1] < -70) & (Vm[:, 2] > -40)
    return float(Vm[m, 2].min()) * MM


# Round 38 (John 2026-12-14, #527's front view: "cut until right before the line breaks with the face"). In the front
# view the curtain's inner edge lies along the face's outline down to the jaw, then the jaw turns in toward the chin
# and the outline parts from the hair. Measured on r36 in 4 mm bands (front half of the head; the hair's inner edge is
# the 2nd percentile of |x| over the side locks' nodes): the gap is -1 to -3 mm (hair over the face's edge) down to
# z 32 mm, then 1.4 to 2.7 mm at 28 mm and 16 mm by 8 mm. --at face cuts at the height where the gap first passes
# FACE_BREAK_MM on either side, read from the top.
FACE_BREAK_MM = 1.0        # TOOL: past about one strand clump's width the hair reads as leaving the face


def face_break_height(X, n, front, laid):
    V, _ = load_skin(-0.5); st = np.r_[0, np.cumsum(n)]
    side = np.zeros(len(X), bool)
    for i in np.where(front | laid)[0]:
        side[st[i]:st[i + 1]] = True
    zs = np.arange(0.5, -0.05, -1 * MM); prev = None
    for z in zs:
        sk = (np.abs(V[:, 2] - z) < 2 * MM) & (V[:, 1] < 0); hs = side & (np.abs(X[:, 2] - z) < 2 * MM)
        gaps = []
        for sd in (-1, 1):
            f = V[sk & (V[:, 0] * sd > 0), 0]; h = X[hs & (X[:, 0] * sd > 0), 0]
            if len(f) and len(h):
                gaps.append(np.percentile(np.abs(h), 2) - np.abs(f).max())
        if gaps and max(gaps) > FACE_BREAK_MM * MM:
            return float(prev if prev is not None else z)
        if gaps:
            prev = z
    return chin_height()


def chincut_stage(src_npz, out, cache, quick, at='chin', inner_frac=0.0, inner_at='face'):
    t0 = time.time()
    Z = np.load(src_npz)
    X, n, front, laid = Z['P'].astype(float), Z['n'], Z['front'].astype(bool), Z['laid'].astype(bool)
    st = np.r_[0, np.cumsum(n)]; rng = np.random.default_rng(CHIN_SEED)
    # --at z<mm>: a height John marks (round 38b: #527's front view marked just under the eyes, read off the sheet as
    # 99.5 mm: panel row 204 of 640, frame 0.235 to -0.19 m)
    zc = face_break_height(X, n, front, laid) if at == 'face' else (float(at[1:]) * MM if at.startswith('z') else chin_height())
    # Round 38c (John 2026-12-14: "cut only the outer layers and keep the inner layers so they should instead as wispy
    # frame locks"). The layers are read where the locks cross the cut height: each lock's height off the skin there
    # (measured on r36: the released bridge locks lie 1.6 to 3.6 mm off the skin, the fringe over them at 8 to 9 mm).
    # The innermost INNER_FRAC of each side (lowest off the skin) are the frame locks: they are cut at inner_at
    # (the face break, John's earlier mark) instead, so they hang below the outer layer's line as a few long wisps.
    zin = {i: zc for i in range(len(n))}; inner = []
    if inner_frac > 0:
        sdf = glob_sdf(cache); probe = tuck_heights(sdf)
        z_in = face_break_height(X, n, front, laid) if inner_at == 'face' else (float(inner_at[1:]) * MM if inner_at.startswith('z') else chin_height())
        for sd in (-1, 1):
            hs = []
            for i in np.where(front | laid)[0]:
                L = X[st[i]:st[i + 1]]
                if np.sign(L[0, 0]) != sd:
                    continue
                j = np.where((L[:-1, 2] >= zc) & (L[1:, 2] < zc))[0]
                if len(j):
                    hs.append((probe(L[j[0]][None])[0][0], i))
            hs.sort()
            for _, i in hs[:int(round(inner_frac * len(hs)))]:
                zin[i] = z_in; inner.append(int(i))
    lines = []; cut = []
    for i in range(len(n)):
        L = X[st[i]:st[i + 1]]; zc_i = zin[i]
        if (front[i] or laid[i]) and (L[:, 2] < zc_i).any():
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
            j = int(np.argmax(L[:, 2] < zc_i))
            e = max(s[j] - rng.uniform(0, CHIN_POINT_MM) * MM, s[min(3, len(s) - 1)])
            k = max(int(np.searchsorted(s, e)), 3)
            cut.append((s[-1] - s[k]) / MM); L = L[:k + 1]
        lines.append(L)
    nn = np.array([len(l) for l in lines]); P = np.concatenate(lines)
    tips = np.array([l[-1, 2] for i, l in enumerate(lines) if front[i] or laid[i]]) / MM
    G = dict(at=at, cut_z_mm=round(zc / MM, 1), inner_locks=len(inner), inner_cut_z_mm=round(float(next(iter(zin[i] for i in inner), zc)) / MM, 1), locks_cut=len(cut), cut_mm_p10_p50_p90=np.round(np.percentile(cut, [10, 50, 90]), 0).tolist(),
             side_tip_z_mm_p10_p50_p90=np.round(np.percentile(tips, [10, 50, 90]), 1).tolist(), inner=inner, total_s=round(time.time() - t0, 1))
    os.makedirs(out, exist_ok=True)
    json.dump(G, open(os.path.join(out, 'chincut.json'), 'w'), indent=1)
    keep = {k: Z[k] for k in Z.files if k not in ('P', 'n')}
    np.savez_compressed(os.path.join(out, 'chincut-lines.npz'), P=P.astype(np.float32), n=nn, **keep)
    print(json.dumps(G, indent=1))


# Round 39 (John 2026-12-14, #530: "make the sides longer hide the ears", "smooth curves so they follow the face
# contours better", "only in the front view that is"). Measured on r36: the ear spans y -3 to 32 mm, z 70 to 130 mm
# and reaches 84 mm out from the mid-plane; at z 110 mm the fringe falls at y -81 to -33 and the bridge locks at -32 to
# -4, so the ear's back two thirds are bare; in front view the curtain hangs straight off the temple and stands up to
# 20 mm off the cheek. Two moves on the side curtain's locks:
#  1. over the ear (side view): the bridge and frame locks of a side are fanned back, in their front-to-back order,
#     across EAR_COVER_Y at the ear's top, from the fringe's back edge to the ear's back edge, so the side has no gap and
#     covers the ear (a bob's side is combed down over the ear; Milady ch. 16: the perimeter guide below the ear). The
#     shift ramps in along each lock from its root to the ear's top by smootherstep, a rotation about the root, so the
#     lock bends back at a slant (at most 35 mm over 60 to 90 mm of fall) and never turns horizontal;
#  2. along the face (front view only): each node's target |x| is the head's outermost |x| beside it (skin and ears in
#     a 2 mm slab at the node's y and z) plus CONTOUR_CLEAR_MM plus CONTOUR_HUG of its present stand-off. That target
#     is then made smooth from the top down as hair hangs: an upper envelope (the target's Gaussian along the lock, never
#     below the clearance, repeated), and below the widest point the curtain may lean in no faster than CONTOUR_LEAN
#     (a hanging lock goes straight down off its last support, so it cannot follow the neck in under the jaw).
#     Only x moves in this step, so the side view keeps step 1's paths.
CONTOUR_EAR_TOP_MM = 130.0 # MEASURED: the ear's top
EAR_COVER_Y = (-32.0, 30.0) # MEASURED: the fringe's back edge at z 110 (-33 mm) to the ear's back edge (32 mm) less 2
CONTOUR_HUG = 0.5          # DRAFT: half the stand-off kept
CONTOUR_CLEAR_MM = 3.0     # DRAFT: over the keep-out's 1.5 mm, a lock's own half-thickness
CONTOUR_ENV_MM = 15.0      # DRAFT: the envelope's Gaussian along the lock (sigma)
CONTOUR_FINAL_MM = 8.0     # DRAFT: the last smoothing of the move along the lock (sigma)
CONTOUR_LEAN = 0.35        # DRAFT: inward lean per unit of fall below the widest point (about 19 deg off vertical)


def contour_lines(X, n, front, laid, groups):
    from scipy.ndimage import gaussian_filter1d, maximum_filter
    import gzip
    st = np.r_[0, np.cumsum(n)]
    V, _ = load_skin(-0.5)
    H = json.load(gzip.open(EAR_HEAD)); E = np.concatenate([np.array(e['p'], float).reshape(-1, 3) for e in H['ears']])
    S = np.r_[V, E]
    gy = np.arange(-0.6, 0.4, 2 * MM); gz = np.arange(-0.3, 0.9, 2 * MM)
    surf = {}
    for sd in (-1, 1):
        m = S[:, 0] * sd > 0; iy = ((S[m, 1] - gy[0]) / (2 * MM)).astype(int); iz = ((S[m, 2] - gz[0]) / (2 * MM)).astype(int)
        ok = (iy >= 0) & (iy < len(gy)) & (iz >= 0) & (iz < len(gz))
        A = np.zeros((len(gy), len(gz))); np.maximum.at(A, (iy[ok], iz[ok]), np.abs(S[m, 0][ok]))
        surf[sd] = maximum_filter(A, size=3)
    def sx(sd, y, z):
        iy = np.clip(((y - gy[0]) / (2 * MM)).astype(int), 0, len(gy) - 1); iz = np.clip(((z - gz[0]) / (2 * MM)).astype(int), 0, len(gz) - 1)
        return surf[sd][iy, iz]
    arc = lambda L: np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
    ztop = CONTOUR_EAR_TOP_MM * MM
    Y = X.copy()
    for sd in (-1, 1):
        cover = [i for i in range(len(n)) if groups[i] in (4, 5, 6, 7) and np.sign(X[st[i], 0]) == sd]
        def y_at(i, z):
            L = X[st[i]:st[i + 1]]; j = np.where((L[:-1, 2] >= z) & (L[1:, 2] < z))[0]
            return L[j[0], 1] if len(j) else np.nan
        yr = np.array([y_at(i, ztop) for i in cover]); okc = np.isfinite(yr)
        order = [cover[k] for k in np.argsort(yr) if okc[k]]
        for r, i in enumerate(order):
            L = X[st[i]:st[i + 1]]; s = arc(L)
            ty = (EAR_COVER_Y[0] + (EAR_COVER_Y[1] - EAR_COVER_Y[0]) * (r + 0.5) / len(order)) * MM
            k = np.where(L[:, 2] < ztop)[0][0]
            u = np.clip(s / max(s[k], 1e-6), 0, 1); w = u ** 3 * (u * (6 * u - 15) + 10)
            Y[st[i]:st[i + 1], 1] = L[:, 1] + w * (ty - L[k, 1])
        for i in [i for i in range(len(n)) if groups[i] > 0 and np.sign(X[st[i], 0]) == sd]:
            L = Y[st[i]:st[i + 1]].copy(); s = arc(L)
            seg = max(float(np.median(np.diff(s))), 1e-9)
            floor = sx(sd, L[:, 1], L[:, 2]) + CONTOUR_CLEAR_MM * MM
            ax = np.abs(L[:, 0])
            t = floor + np.maximum(ax - floor, 0) * CONTOUR_HUG
            # the root's own stand-off is kept at the root and eased into the target over the first 40 mm
            u = np.clip(s / (40 * MM), 0, 1); w = u * u * (3 - 2 * u)
            t = ax + w * (t - ax)
            e = t.copy()
            for _ in range(12):
                e = np.maximum(gaussian_filter1d(e, CONTOUR_ENV_MM * MM / seg, mode='nearest'), floor * (w > 0.99) + t * (w <= 0.99))
            kmax = int(np.argmax(np.where(L[:, 2] > 60 * MM, e, -1)))
            for k in range(kmax + 1, len(e)):
                dz = max(L[k - 1, 2] - L[k, 2], 0.0)
                e[k] = max(e[k], e[k - 1] - CONTOUR_LEAN * dz, floor[k])
            e = np.maximum(gaussian_filter1d(e, CONTOUR_FINAL_MM * MM / seg, mode='nearest'), floor)
            e = ax + w * (e - ax)          # the root and its first 40 mm keep their place
            L[:, 0] = sd * e
            # the whole move (fan and hug) smoothed along the lock once more, so neither leaves a corner
            D = gaussian_filter1d(L - X[st[i]:st[i + 1]], CONTOUR_FINAL_MM * MM / seg, axis=0, mode='nearest')
            D[0] = 0
            Q = X[st[i]:st[i + 1]] + D; sq = arc(Q); s0 = arc(X[st[i]:st[i + 1]])
            Qr = np.stack([np.interp(np.minimum(s0, sq[-1]), sq, Q[:, c]) for c in range(3)], 1)
            ex = s0 > sq[-1]
            if ex.any():
                Qr[ex] = Q[-1] + np.outer(s0[ex] - sq[-1], SF.unit((Q[-1] - Q[-2])[None])[0])
            Y[st[i]:st[i + 1]] = Qr
    return Y


def contour_stage(src_npz, out, cache, quick, groups_npy):
    t0 = time.time()
    Z = np.load(src_npz)
    X, n, front, laid = Z['P'].astype(float), Z['n'], Z['front'].astype(bool), Z['laid'].astype(bool)
    groups = np.load(groups_npy)
    sdf = glob_sdf(cache)
    Y = contour_lines(X, n, front, laid, groups)
    st = np.r_[0, np.cumsum(n)]
    LL = keep_out([Y[st[i]:st[i + 1]] for i in range(len(n))], list(np.where(groups > 0)[0]), sdf, iters=4)
    P = np.concatenate(LL)
    G = dict(locks=int((groups > 0).sum()), moved_mm_p50_p90_max=np.round(np.percentile(np.linalg.norm(P - X, axis=1)[np.repeat(groups > 0, n)] / MM, [50, 90, 100]), 1).tolist(),
             total_s=round(time.time() - t0, 1))
    os.makedirs(out, exist_ok=True)
    json.dump(G, open(os.path.join(out, 'contour.json'), 'w'), indent=1)
    keep = {k: Z[k] for k in Z.files if k not in ('P', 'n')}
    np.savez_compressed(os.path.join(out, 'contour-lines.npz'), P=P.astype(np.float32), n=n, **keep)
    print(json.dumps(G, indent=1))


# Round 40 (John 2026-12-14, #532 rejected: "this is worse go back only touch the front hair you just need to hide the
# ear from the front view with the bangs"). Back to r38c (#530); the side sections, the frame wisps, the tail and the
# density stay as they are. Only the outer fringe locks (groups 1/2, not the wisps) change, and only in x:
# measured on r36's full fringe the outermost lock stands at |x| 78.6 / 80.9 / 82.9 mm at z 130 / 110 / 100, while the
# ear reaches 83.6 / 84.3 / 84.2 (EAR_HEAD, 10 mm bins) and still 70 mm at z 70, so its rim shows beside the bangs in
# front view. At each height the side's fringe is stretched in |x| from its inner edge so its outermost lock lies at the
# ear's outermost |x| plus COVER_CLEAR_MM (never narrowed), eased in from COVER_TOP_MM to the ear's top and held below
# the lobe; the stretch is smoothed in height and along each lock. Those locks are then cut at COVER_CUT_MM, under the
# lobe (Milady ch. 16: a perimeter that covers the ear is taken below the lobe), point cut as the chin cut.
# Round 40b (John: "go back except like this outer lock fall and regrow to full length", circling #533's outer lock):
# --full keeps the same fall over the ear and leaves those locks uncut, at r36's full length.
COVER_TOP_MM = 150.0       # MEASURED: 20 mm above the ear's top (130 mm)
COVER_CLEAR_MM = 3.0       # DRAFT: a lock's half-thickness over the rim
COVER_LOBE_MM = 68.0       # MEASURED: the ear's lowest point (the 60 to 70 mm bin reaches |x| 59, the next 70)
COVER_CUT_MM = 60.0        # DRAFT: under the lobe by 8 mm, the point cut taking up to CHIN_POINT_MM more
COVER_SMOOTH_MM = 10.0     # DRAFT: the stretch smoothed in height (sigma) and the move along each lock


def fringecover_stage(full_npz, base_npz, groups_npy, out, cache, cut_mm=COVER_CUT_MM):
    from scipy.ndimage import gaussian_filter1d
    import gzip
    t0 = time.time()
    A = np.load(full_npz); C = np.load(base_npz); g = np.load(groups_npy)
    XA, nA = A['P'].astype(float), A['n']; XC, nC = C['P'].astype(float), C['n']
    sa = np.r_[0, np.cumsum(nA)]; sc = np.r_[0, np.cumsum(nC)]
    H = json.load(gzip.open(EAR_HEAD)); E = np.concatenate([np.array(e['p'], float).reshape(-1, 3) for e in H['ears']])
    zb = np.arange(-0.1, 0.8, 2 * MM)
    def earx(sd):
        m = E[:, 0] * sd > 0; r = np.zeros(len(zb))
        iz = ((E[m, 2] - zb[0]) / (2 * MM)).astype(int); np.maximum.at(r, iz, np.abs(E[m, 0]))
        from scipy.ndimage import maximum_filter1d
        return maximum_filter1d(r, 5)
    outer = [i for i in range(len(nA)) if g[i] in (1, 2)]
    lines = [XC[sc[i]:sc[i + 1]] for i in range(len(nC))]
    rng = np.random.default_rng(CHIN_SEED); G = dict(locks=len(outer))
    for sd in (-1, 1):
        S = [i for i in outer if np.sign(XA[sa[i], 0]) == sd]
        ex = earx(sd)
        lo = np.full(len(zb), np.nan); hi = np.full(len(zb), np.nan)
        for k, z in enumerate(zb):
            xs = []
            for i in S:
                L = XA[sa[i]:sa[i + 1]]; j = np.where((L[:-1, 2] >= z) & (L[1:, 2] < z))[0]
                if len(j): xs.append(abs(L[j[0], 0]))
            if len(xs) > 3: lo[k], hi[k] = np.percentile(xs, 2), max(xs)
        ok = np.isfinite(lo)
        lo = np.interp(zb, zb[ok], lo[ok]); hi = np.interp(zb, zb[ok], hi[ok])
        tgt = ex + COVER_CLEAR_MM * MM
        held = zb < COVER_LOBE_MM * MM; kl = np.argmin(np.abs(zb - COVER_LOBE_MM * MM))
        tgt[held] = tgt[kl]
        k = np.maximum((tgt - lo) / np.maximum(hi - lo, 1 * MM), 1.0)
        u = np.clip((COVER_TOP_MM * MM - zb) / (20 * MM), 0, 1); k = 1 + (k - 1) * u * u * (3 - 2 * u)
        k = gaussian_filter1d(k, COVER_SMOOTH_MM / 2, mode='nearest'); k = np.maximum(k, 1.0)
        G['stretch_%s_max' % ('R' if sd < 0 else 'L')] = round(float(k.max()), 2)
        for i in S:
            L = XA[sa[i]:sa[i + 1]].copy()
            ax = np.abs(L[:, 0]); kk = np.interp(L[:, 2], zb, k); ll = np.interp(L[:, 2], zb, lo)
            dx = np.where(ax > ll, (ax - ll) * (kk - 1), 0.0) * sd
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]; seg = max(float(np.median(np.diff(s))), 1e-9)
            dx = gaussian_filter1d(dx, COVER_SMOOTH_MM * MM / seg, mode='nearest'); dx[0] = 0
            L[:, 0] += dx
            if cut_mm is not None and (L[:, 2] < cut_mm * MM).any():
                j = int(np.argmax(L[:, 2] < cut_mm * MM))
                e = max(s[j] - rng.uniform(0, CHIN_POINT_MM) * MM, s[3]); L = L[:max(int(np.searchsorted(s, e)), 3) + 1]
            lines[i] = L
    sdf = glob_sdf(cache)
    lines = keep_out(lines, outer, sdf, iters=4)
    nn = np.array([len(l) for l in lines]); P = np.concatenate(lines)
    tips = np.array([lines[i][-1, 2] for i in outer]) / MM
    G.update(tip_z_mm_p10_p50_p90=np.round(np.percentile(tips, [10, 50, 90]), 1).tolist(), total_s=round(time.time() - t0, 1))
    os.makedirs(out, exist_ok=True)
    json.dump(G, open(os.path.join(out, 'fringecover.json'), 'w'), indent=1)
    keep = {kk: C[kk] for kk in C.files if kk not in ('P', 'n')}
    np.savez_compressed(os.path.join(out, 'fringecover-lines.npz'), P=P.astype(np.float32), n=nn, **keep)
    print(json.dumps(G, indent=1))


FRDECLUMP_ITERS = 24       # DRAFT: relaxation passes (round 6's 12, doubled for the wider target)
FRDECLUMP_SMOOTH_MM = 15.0  # DRAFT: the move smoothed along the strand over this arc (sigma)


# Round 15 (John 2026-12-13: "How do you get these fields to blend more smoothly what's the missing transition",
# "Study more on this subject and show some field lines", "Show the new guides"). Hair models grow every strand from
# one smooth direction field: Fu et al. 2007 (Sketching hairstyles) fill the field between the drawn directions by
# Laplacian interpolation, and soften even a parting with a Gaussian profile on each side; Yu 2001 sums local fields,
# and a smooth field has only point singularities (Zhang et al. 2006, vector field design: sources, sinks, saddles;
# Poincare-Hopf). Measured on r14: 221 one-millimetre cells along the section line turned over 45 deg from their
# neighbour (up to 161): a line of flips, the pale line, with three flips meeting at the fringe's corner (the diamond).
# The draft field: each side's comb (inverse-distance mean of its guides' first 3 to 20 mm), fixed beyond BLEND_BAND_MM/2
# of the line, the line itself combed down the side (the two combs' sum turned toward the side, BLEND_SIDE), and the
# band between filled by Laplacian relaxation (Fu 2007). 9 cells over 45 deg, all at the corner, a source point.
# Guides rooted in the band are grown along it on the skin at the natural level's height, then join the guide whose
# path they reach (moved onto their end, merging over 45 mm as the zigzag's taken hairs do), and take its group.
BLEND_BAND_MM = 15.0       # DRAFT: the transition band's width (Fu 2007's parting profile reaches about 2 sigma)
BLEND_SIDE = 0.7           # DRAFT: the line's pull toward the side of the head, against the two combs' sum
BLEND_TRACE_MM = 40.0      # DRAFT: how far a band guide follows the field before it joins a guide (the field lines shown)
BLEND_STEP_MM = 1.0        # TOOL
BLEND_H_MM = 1.7           # the natural level's height on top after the relift (relift.json: 1.7 / 1.7 / 1.8 mm)
BLEND_MERGE_MM = 45.0      # Iben et al. 2019 via hang_rods: what a set holds (as ZIG_MERGE_MM)
BLEND_GRID_MM = 1.0        # TOOL: the field's grid


def blend_field(lines, front, zl):
    """The draft field on a grid in the fringe's tangent plane (mm): returns (gx, gy, F[...,2], s_of(uv), uv(), frame)."""
    from scipy.spatial import cKDTree
    c, e1, e2, pc, rb = zl['c'], zl['e1'], zl['e2'], zl['pc'], zl['rb']
    uv = lambda Q: np.c_[(Q - c) @ e1, (Q - c) @ e2] / MM
    roots, dirs, fr = [], [], []
    for i, L in enumerate(lines):
        if L[0, 2] < 0.6:
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))] / MM
        a = uv(L[[min(np.searchsorted(s, 3), len(L) - 1), min(np.searchsorted(s, 20), len(L) - 1)]]); d = a[1] - a[0]
        roots.append(uv(L[:1])[0]); dirs.append(d / max(np.linalg.norm(d), 1e-9)); fr.append(front[i])
    roots, dirs, fr = np.array(roots), np.array(dirs), np.array(fr)
    gx = np.arange(-80, 80.01, BLEND_GRID_MM); gy = np.arange(-50, 70.01, BLEND_GRID_MM)
    GX, GY = np.meshgrid(gx, gy); G = np.c_[GX.ravel(), GY.ravel()]

    def s_of(Q2):
        ph = np.arctan2(Q2[:, 0], Q2[:, 1]); return np.interp(ph, pc, rb) / MM - np.hypot(Q2[:, 0], Q2[:, 1])

    def idw(src, val, k=4):
        d, j = cKDTree(src).query(G, k=k); w = 1 / np.maximum(d, 0.5) ** 2; v = (val[j] * w[..., None]).sum(1)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    vf, vb = idw(roots[fr], dirs[fr]), idw(roots[~fr], dirs[~fr])
    sg = s_of(G)
    cur = np.where((sg > 0)[:, None], vf, vb)
    fixed = np.abs(sg) > BLEND_BAND_MM / 2; online = (np.abs(sg) < 0.8) & (np.abs(G[:, 0]) > 1.0)
    lat = np.c_[np.sign(G[:, 0]), np.zeros(len(G))]
    mid = vf + vb + BLEND_SIDE * lat; mid /= np.linalg.norm(mid, axis=1, keepdims=True)
    V = cur.copy(); V[~fixed] = 0; V[online] = mid[online]
    fx = (fixed | online).reshape(GX.shape); A = V.reshape(GX.shape + (2,)).copy()
    for _ in range(4000):
        B = A.copy(); B[1:-1, 1:-1] = 0.25 * (A[2:, 1:-1] + A[:-2, 1:-1] + A[1:-1, 2:] + A[1:-1, :-2]); A = np.where(fx[..., None], A, B)
    return dict(gx=gx, gy=gy, F=A, cur=cur.reshape(GX.shape + (2,)), c=c, e1=e1, e2=e2, pc=pc, rb=rb)


def blend_stage(rehang_dir, zig_dir, out, cache, quick):
    from scipy.spatial import cKDTree
    from scipy.ndimage import map_coordinates
    t0 = time.time()
    Z = np.load(os.path.join(rehang_dir, 'rehang-lines.npz'))
    X, n, grp, front = Z['P'].astype(float), Z['n'], Z['grp'].copy(), Z['front'].copy()
    st = np.r_[0, np.cumsum(n)]
    lines0 = [X[st[i]:st[i + 1]] for i in range(len(n))]
    zl = dict(np.load(os.path.join(zig_dir, 'zig-line.npz')))
    surf = SF.Surface(SF.load_head(SF_HEAD))
    BFd = SC.cached(cache, 'blend-field', (SC.arr_key(X, n), SC.arr_key(zl['rb']), BLEND_BAND_MM, BLEND_SIDE, BLEND_GRID_MM,
                                           SC.fn_key(blend_field)), lambda: blend_field(lines0, front, zl))
    c, e1, e2 = BFd['c'], BFd['e1'], BFd['e2']; gx, gy, A = BFd['gx'], BFd['gy'], BFd['F']
    uv = lambda Q: np.c_[(Q - c) @ e1, (Q - c) @ e2] / MM
    s_of = lambda Q2: np.interp(np.arctan2(Q2[:, 0], Q2[:, 1]), BFd['pc'], BFd['rb']) / MM - np.hypot(Q2[:, 0], Q2[:, 1])

    def field(Q):
        q = uv(Q[None])[0]; cx = (q[0] - gx[0]) / BLEND_GRID_MM; cy = (q[1] - gy[0]) / BLEND_GRID_MM
        v = np.array([map_coordinates(A[..., k], [[cy], [cx]], order=1, mode='nearest')[0] for k in (0, 1)])
        d3 = v[0] * e1 + v[1] * e2
        Uq = SF.unit(Q - SF.CENTRE); d3 = d3 - Uq * (d3 @ Uq)
        nv = np.linalg.norm(d3); return d3 / nv if nv > 1e-6 else None

    def on_skin(Q, h):
        Uq = SF.unit(Q - SF.CENTRE); return surf.point(Uq[None])[0] + Uq * h

    r0 = np.array([l[0] for l in lines0])
    band = (np.abs(s_of(uv(r0))) < BLEND_BAND_MM / 2) & (r0[:, 2] > 0.6)
    others = np.where(~band)[0]
    oN = np.concatenate([lines0[i] for i in others]); oI = np.repeat(others, [len(lines0[i]) for i in others])
    oK = np.concatenate([np.arange(len(lines0[i])) for i in others])
    kd = cKDTree(oN)

    def build():
        out_l = list(lines0); g2 = grp.copy(); f2 = front.copy(); donors = {}
        for i in np.where(band)[0]:
            p = lines0[i][0].copy(); tr = [p]; h = BLEND_H_MM * MM
            for k in range(int(BLEND_TRACE_MM / BLEND_STEP_MM)):
                d = field(p)
                if d is None:
                    break
                hk = h * BF_sm(0.0, 5.0, (k + 1) * BLEND_STEP_MM)      # leave the root and rise to the lay height over 5 mm
                p = on_skin(p + d * BLEND_STEP_MM * MM, hk); tr.append(p)
            tr = np.array(tr); dend = SF.unit(tr[-1] - tr[-4])
            dd, jj = kd.query(tr[-1], k=40)
            best = None
            for d_, j_ in zip(dd, jj):
                gi, kk = oI[j_], oK[j_]
                L = lines0[gi]
                if kk + 1 >= len(L):
                    continue
                dj = SF.unit(L[kk + 1] - L[kk]); sc = d_ / MM + 10.0 * (1 - dj @ dend)
                if best is None or sc < best[0]:
                    best = (sc, gi, kk)
            _, gi, kk = best
            rest = lines0[gi][kk:]
            sr = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(rest, axis=0), axis=1))]
            body = rest + (tr[-1] - rest[0])[None, :] * BF_sm(BLEND_MERGE_MM * MM, 0.0, sr)[:, None]
            new = np.r_[tr, body[1:]]
            from scipy.ndimage import gaussian_filter1d
            sn = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(new, axis=0), axis=1))]
            su = np.arange(0.0, sn[-1], 2.5 * MM)
            Y = np.stack([np.interp(su, sn, new[:, q]) for q in range(3)], 1)
            Ys = gaussian_filter1d(Y, 1.2, axis=0, mode='nearest'); Ys[0] = Y[0]          # the root stays on its follicle
            seg = np.linalg.norm(np.diff(Ys, axis=0), axis=1)
            Ys = np.r_[Ys[:1], Ys[0] + np.cumsum(np.diff(Ys, axis=0) * (2.5 * MM / np.maximum(seg, 1e-12))[:, None], 0)]
            L0 = np.linalg.norm(np.diff(lines0[i], axis=0), axis=1).sum()               # a hair keeps its own length
            out_l[i] = Ys[:max(int(L0 / (2.5 * MM)) + 1, 2)]
            g2[i] = grp[gi]; f2[i] = front[gi]; donors[int(i)] = int(gi)
        return out_l, g2, f2, donors
    lines, grp2, front2, donors = SC.cached(cache, 'blend', (SC.arr_key(X, n), SC.arr_key(A), BLEND_TRACE_MM, BLEND_STEP_MM,
                                                             BLEND_H_MM, BLEND_MERGE_MM, SC.fn_key(blend_stage)), build)
    sdf = glob_sdf(cache)
    if sdf is not None:
        lines = keep_out(lines, list(np.where(band)[0]), sdf, iters=6)
    G = dict(band_guides=int(band.sum()), changed_side=int((front2 != front).sum()),
             fringe_to_back=int((front & ~front2).sum()), back_to_fringe=int((~front & front2).sum()))
    R_ = []
    for i in np.where(band)[0]:
        e_ = np.diff(lines[i], axis=0); ln = np.linalg.norm(e_, axis=1)
        cc = (e_[1:] * e_[:-1]).sum(1) / np.maximum(ln[1:] * ln[:-1], 1e-18); a_ = np.arccos(np.clip(cc, -1, 1))
        R_ += list(0.5 * (ln[1:] + ln[:-1]) / np.maximum(a_, 1e-9) / MM)
    R_ = np.array(R_); G['band_bend_radius_mm_p1_min'] = [round(float(np.percentile(R_, 1)), 1), round(float(R_.min()), 1)]
    G['band_bends_under_5mm'] = int((R_ < 5).sum())
    L0 = np.array([np.linalg.norm(np.diff(lines0[i], axis=0), axis=1).sum() for i in np.where(band)[0]]) / MM
    L1 = np.array([np.linalg.norm(np.diff(lines[i], axis=0), axis=1).sum() for i in np.where(band)[0]]) / MM
    G['band_length_change_mm_p10_p50_p90'] = np.round(np.percentile(L1 - L0, [10, 50, 90])).tolist()
    os.makedirs(out, exist_ok=True)
    F = SC.cached(cache, 'scalp-field', (os.path.getsize(SF_HEAD), SC.module_key(SF)), lambda: SF.build(surf), keep=1)
    G['cuts'] = part_cuts(lines, grp2, surf, F, os.path.join(out, 'cuts.png'), 'Band guides grown along the blended field')
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    json.dump(G, open(os.path.join(out, 'blend.json'), 'w'), indent=1, default=float)
    np.savez_compressed(os.path.join(out, 'blend-lines.npz'), P=np.concatenate(lines).astype(np.float32), n=np.array([len(l) for l in lines]),
                        grp=grp2, front=front2, moved=Z['moved'], band=band)
    print(json.dumps(G, indent=1, default=float))


def draw_rest(flat, nn, sec, bangs, T, rep, out, quick, size=620, label=None, title=None, every=2):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    st = np.r_[0, np.cumsum(nn)]
    pulled = [flat[st[i]:st[i + 1]] for i in range(0, len(nn), every)]
    zmin = float(min(flat[:, 2].min(), min(b[:, 2].min() for b in bangs))) - 0.05
    V, F = load_skin(max(zmin, -0.9))
    ax_ = T['axis']; e1 = SF.unit(np.cross(ax_, [1.0, 0, 0])[None])[0]; e2 = np.cross(ax_, e1)
    w = np.linspace(0, 2 * np.pi, 80)
    ring = T['Tc'] + T['r_b'] * (np.cos(w)[:, None] * e1 + np.sin(w)[:, None] * e2)
    names = ['front', 'three-quarter', 'side', 'back'] if quick else ['front', 'three-quarter', 'side', 'back', 'top']
    fig, axs = plt.subplots(1, len(names), figsize=(4.0 * len(names), 6.4), dpi=130)
    for ax, nm in zip(axs, names):
        yaw, pitch = VIEWS[nm]
        allp = np.concatenate(pulled[::5] + bangs + [V[::50]])
        x, v, _ = project(allp, yaw, pitch)
        box = ((x.min() - 0.03, x.max() + 0.03), (max(v.min(), zmin) - 0.03, v.max() + 0.03))
        img, zb, to_px = clay(V, F, yaw, pitch, size, box)
        Hh, Ww = zb.shape
        ax.imshow(img, interpolation='lanczos')

        def add(pl, col, lw, segs):
            for p in pl:
                qx, qy, qd = to_px(p)
                ix, iy = np.clip(qx.astype(int), 0, Ww - 1), np.clip(qy.astype(int), 0, Hh - 1)
                vis = qd <= zb[iy, ix] + 0.006
                ok = np.where(vis[:-1] & vis[1:])[0]
                if len(ok):
                    segs[0].extend(np.stack([np.c_[qx[ok], qy[ok]], np.c_[qx[ok + 1], qy[ok + 1]]], 1))
                    segs[1].extend([col] * len(ok)); segs[2].extend([lw] * len(ok)); segs[3].extend(0.5 * (qd[ok] + qd[ok + 1]))
        segs = ([], [], [], [])
        add(pulled, DESIGN['tie'], 0.45, segs)
        add(bangs, DESIGN['bangs'], 0.6, segs)
        o = np.argsort(-np.array(segs[3]))
        ax.add_collection(LineCollection([segs[0][j] for j in o], colors=[segs[1][j] for j in o], linewidths=[segs[2][j] for j in o]))
        top = ([], [], [], [])
        add([e * 1.01 + SF.CENTRE * -0.01 for e in sec['edge']], DESIGN['edge'], 1.6, top)
        add([ring], DESIGN['band'], 1.8, top)
        if top[0]:
            ax.add_collection(LineCollection(top[0], colors=top[1], linewidths=top[2], zorder=5))
        ax.set_title(nm, fontsize=9); ax.axis('off')
    fig.legend([Line2D([], [], c=DESIGN[k], lw=2) for k in ('tie', 'bangs', 'edge', 'band')],
               [label or 'pulled back (low_pony.py on the rest field; every 2nd guide; tail unhung)', 'front locks',
                'the fringe section (the ponytail field\'s bang basin)', 'the tie'], loc='lower center', ncol=4, fontsize=8, frameon=False)
    b = rep['bangs']
    fig.suptitle(title) if title else fig.suptitle('Rest field, same pullback, bangs left down: %d of %d guides in the fringe; bang tips %s mm below the eye '
                 '(p10/50/90); band radius %.1f mm' % (b['guides'], b['of'], b['tip_below_eye_mm'], rep['tie']['radius_mm']), fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(os.path.join(out, 'rest-views.png'))
    plt.close(fig)


# --------------------------------------------------------------------------------------------- round 4: the tail
# John 2026-12-13: "solve for the tail", "Do it exactly like how it was done by the tail thread". The tail thread's
# chain (docs/hair/low-ponytail.md, "The tie on the nape"): low_pony.py --part centre --even 1.0 --tie-drop-mm 0
# --tail-mm 186 (PULL above), pony_hang.py --merge (the merged rod hang), pony_envelope.py --mesh, pony_tie.py. Those
# run as they are; this stage only draws their result with the bangs at rest, on the clay skin.


def tail_stage(settled, rest_dir, out, quick):
    S = np.load(settled)
    X, n = S['X'].astype(float), S['n']
    st = np.r_[0, np.cumsum(n)]
    R = np.load(os.path.join(rest_dir, 'rest-pony-lines.npz'))
    bst = np.r_[0, np.cumsum(R['bang_n'])]
    bangs = [R['bang_P'][bst[i]:bst[i + 1]] for i in range(len(R['bang_n']))]
    flat = X
    rep = json.load(open(os.path.join(rest_dir, 'rest.json')))
    T = dict(Tc=np.array(rep['tie']['centre_hh']), r_b=rep['tie']['radius_mm'] * MM,
             axis=SF.unit(np.array([0.0, 0.156, -0.988])[None])[0])
    tj = os.path.join(os.path.dirname(os.path.abspath(settled)), 'tie.json')
    if os.path.exists(tj):
        t = json.load(open(tj))
        T = dict(Tc=np.array(t['band_centre']), r_b=t['bundle_r_mm'] * MM, axis=np.array(t['axis']))
    sec = dict(edge=[])
    rest_sec = os.path.join(rest_dir, 'rest-pony-lines.npz')
    os.makedirs(out, exist_ok=True)
    hj = os.path.join(os.path.dirname(os.path.abspath(settled)), '..', os.path.basename(os.path.dirname(os.path.abspath(settled))), 'hang.json')
    every = 1 if len(n) < 600 else 2
    draw_rest(flat, n, sec, bangs, T, rep, out, quick, every=every,
              label='pulled back and the tail hung (pony_hang.py --merge, the tail thread\'s chain)%s' % ('' if every == 1 else '; every 2nd strand'),
              title='Low ponytail, bangs left down at rest, tail solved with the merged rod hang (%d strands drawn)' % len(n[::every]))
    os.replace(os.path.join(out, 'rest-views.png'), os.path.join(out, 'tail-views.png'))


# --------------------------------------------------------------------------------------------- round 5: the front locks
# John 2026-12-13: "Fix the twists on the front locks". Measured on the rest lines of the 145 fringe strands: roots in
# the same row (within 6 mm, heights within 2 mm) swap their order across the head 0 / 5 / 16 / 43 % of the time at
# 60 / 100 / 150 / 200 mm, while each side's panel narrows from 57 mm to 18 mm: the strands wind round each other.
# Cause, upstream: the rest field was settled in Blender's Hair Dynamics, which has no hair-on-hair contact (the
# standard profile's retrospective), so a panel that gathers over the collarbone collapses through itself. The fix is
# the solve the tail thread uses for its tail (clamped_rods: a rod's bending at the hair's 5 cm bending length, gravity,
# the hair's fill of space against itself and against the pulled-back hair as a fixed fill, Goldstein, Warren & Ball
# 2012), started from the rest lines untwisted (front_start). (A first try started each strand straight down from its
# exit: the strands fell through the face, 67 nodes inside, and hung as a sheet over it. Not kept.)
FRONT_SYMMETRIC = True      # standard-profile.md section 5, symmetry correction (John 2026-12-13: "Mirror the orange side")
FRONT_KEEP_MM = 12.5        # DERIVED: 5 rod segments; the root's exit and lift (standard profile root rule, 2.5 mm steps)
FRONT_BOX = ((-0.62, -0.78, -1.0), (0.62, 1.0, 1.2))   # the field's box (HH): the whole head, face included


def front_start(bangs, seg, untwist=True):
    """The rest lines untwisted, as the start of the hang. Each strand is resampled to rod segments; then on each side
    of the part, at every step along the length, the positions the strands hold are handed back out in the order of
    their roots round the head (a hanging panel is a sheet: its order across stays its roots' order, the ponytail
    recipe's "0 rank swaps"). The displacement this makes is smoothed along each strand (Gaussian, 8 mm: the curtain
    bangs lesson, smooth the displacement, never the positions), and the root's first FRONT_KEEP_MM is left as it lies."""
    from scipy.ndimage import gaussian_filter1d
    out = []
    for b in bangs:
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(b, axis=0), axis=1))]
        t = np.arange(0, s[-1] + 1e-9, seg)
        out.append(np.c_[[np.interp(t, s, b[:, k]) for k in range(3)]].T)
    N = max(len(q) for q in out)
    nn = np.array([len(q) for q in out])
    X0 = np.zeros((len(out), N, 3))
    for i, q in enumerate(out):
        X0[i, :len(q)] = q; X0[i, len(q):] = q[-1]
    if not untwist:              # (the sweep holds the rest lines' upper part, which is not crossed: 0 swaps to 60 mm)
        return X0, nn
    roots = X0[:, 0]
    th0 = SF.theta(roots)
    Y = X0.copy()
    k0 = int(round(FRONT_KEEP_MM * MM / seg)) + 1
    for side in (-1, 1):
        idx = np.where(np.sign(th0) == side)[0]
        order = idx[np.argsort(th0[idx])]
        for j in range(k0, N):
            live = order[nn[order] > j]
            if len(live) < 2:
                continue
            lat = SF.theta(X0[live, j])
            Y[live, j] = X0[live[np.argsort(lat)], j]
    D = Y - X0
    sig = 8.0 * MM / seg
    for i in range(len(nn)):
        d = gaussian_filter1d(D[i, :nn[i]], sig, axis=0, mode='nearest')
        d[:k0] *= np.linspace(0, 1, k0)[:, None]
        Y[i, :nn[i]] = X0[i, :nn[i]] + d
        Y[i, nn[i]:] = Y[i, nn[i] - 1]
        # (segment lengths are left to the solver, which restores them every pass: re-chaining them here from the root
        # carried each step's turn down the strand and crossed 3 to 8 neighbour pairs again)
    return Y, nn


def swaps(lines, roots, smm_list=(60, 100, 150, 200)):
    """Same-row neighbours (roots within 6 mm, heights within 2 mm) whose order across the head is swapped at each
    length along the strand: the twist gauge."""
    from scipy.spatial import cKDTree
    th = SF.theta(roots)
    pairs = [(a, b) for a, b in cKDTree(roots).query_pairs(6 * MM) if abs(roots[a, 2] - roots[b, 2]) < 2 * MM]

    def at(l, smm):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))] / MM
        return None if s[-1] < smm else np.array([np.interp(smm, s, l[:, k]) for k in range(3)])
    out = {}
    for smm in smm_list:
        f = t = 0
        for a, b in pairs:
            pa, pb = at(lines[a], smm), at(lines[b], smm)
            if pa is None or pb is None:
                continue
            t += 1; f += ((th[b] - th[a]) * (SF.theta(pb[None])[0] - SF.theta(pa[None])[0]) < 0)
        out[str(smm)] = '%d of %d' % (f, t)
    return out


def front_stage(rest_dir, tie_settled, headmesh, body, out, cache, quick):
    import pony_hang as PH
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solvers', 'hair'))
    import clamped_rods as CR
    import hang_rods as HR
    t0 = time.time()
    R = np.load(os.path.join(rest_dir, 'rest-pony-lines.npz'))
    bst = np.r_[0, np.cumsum(R['bang_n'])]
    bangs = [R['bang_P'][bst[i]:bst[i + 1]].astype(float) for i in range(len(R['bang_n']))]
    if FRONT_SYMMETRIC:                    # the standard's symmetry correction for a set, centre-parted section
        import standard_profile as SP
        bangs = SP.symmetric_set(bangs)
    roots = np.array([b[0] for b in bangs])
    S = np.load(tie_settled); Xp, npp = S['X'].astype(float), S['n']
    meshes = PH.load_meshes(headmesh, body)
    PH.BOX = FRONT_BOX
    sdf = SC.cached(cache, 'front-sdf', (SC.arr_key(*[x for m in meshes for x in m]), PH.VOXEL_MM, FRONT_BOX, SC.fn_key(PH.stage_field)),
                    lambda: PH.stage_field(meshes), keep=1)
    seg = PH.SEG_MM * MM
    X0, nn = front_start(bangs, seg, untwist=not SWEEP)
    hp = PH.TOTAL_HAIRS / 2014.0                         # hairs per guide of the standard profile
    ps = np.r_[0, np.cumsum(npp)]
    under = PH.under_fill([Xp[ps[i]:ps[i + 1]] for i in range(len(npp))], hp)
    hairs = np.full(len(nn), hp)
    kw = dict(PH.HANG)
    key = (SC.arr_key(X0, nn, hairs, under[0][::7]), sorted(kw.items()), PH.FILL_REST, CR.BEND_LEN_MM,
           SC.file_key(CR.__file__), SC.file_key(HR.__file__), float(sdf['d'].sum()), FRONT_KEEP_MM)
    sty = sweep_hold(X0, nn, seg) if SWEEP else None
    if SWEEP:
        key = key + ('sweep', SC.arr_key(sty[1]), SC.fn_key(sweep_hold))
    if NO_HANG:
        X, rep = X0, dict(note='untwisted rest lines, not hung')
    else:
      X, rep = SC.cached(cache, 'front-hang', key, lambda: CR.solve(
        X0, nn, sdf, seg, hairs=hairs, under=under, passes=kw['passes'], gravity=kw['gravity'], bend_len=CR.BEND_LEN_MM * MM,
        clear=kw['clear_mm'] * MM, friction=kw['friction'], fill_rest=PH.FILL_REST, fill_voxel=kw['fill_voxel_mm'] * MM, mm=MM,
        styled=sty), keep=4)
    lines = [X[i, :nn[i]] for i in range(len(nn))]
    Pl = np.concatenate([l[int(round(FRONT_KEEP_MM * MM / seg)) + 1:] for l in lines])
    ix = np.clip(((Pl - sdf['lo']) / sdf['voxel'] + 0.5).astype(int), 0, np.array(sdf['d'].shape) - 1)
    dsk = sdf['d'][ix[:, 0], ix[:, 1], ix[:, 2]]
    G = dict(nodes_in_skin_past_root=int((dsk < 0).sum()), clearance_mm_min=round(float(dsk.min() / MM), 2), strands=len(lines), before=swaps(bangs, roots), after=swaps(lines, roots),
             solve={k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items() if not isinstance(v, (list, dict, np.ndarray))})
    eye = SF.landmarks(SF.Surface(SF.load_head(SF_HEAD)))['pupil'][2] if os.path.exists(SF_HEAD) else 0.532
    tips = np.array([l[-1] for l in lines])
    G['tip_below_eye_mm'] = np.round(np.percentile((eye - tips[:, 2]) / MM, [10, 50, 90])).tolist()
    G['panel_width_mm'] = {}
    for zc in (0.45, 0.3, 0.15, 0.0):
        for side in (-1, 1):
            P = np.concatenate([l[np.abs(l[:, 2] - zc) < 0.006] for l in lines if np.sign(l[0, 0]) == side] or [np.zeros((0, 3))])
            if len(P):
                G['panel_width_mm']['z%.2f %s' % (zc, 'R' if side < 0 else 'L')] = round(float(np.ptp(P[:, 0]) / MM), 1)
    rep_rest = json.load(open(os.path.join(rest_dir, 'rest.json')))
    tj = json.load(open(os.path.join(os.path.dirname(os.path.abspath(tie_settled)), 'tie.json')))
    T = dict(Tc=np.array(tj['band_centre']), r_b=tj['bundle_r_mm'] * MM, axis=np.array(tj['axis']))
    os.makedirs(out, exist_ok=True)
    SC.cached(None, 'draw-front', None, lambda: draw_rest(Xp, npp, dict(edge=[]), lines, T, rep_rest, out, quick, every=2,
              label='pulled back, tail hung (the tail thread\'s chain); every 2nd strand',
              title=('Front locks untwisted (rest lines, order across kept)' if NO_HANG else 'Front locks swept aside (held to their rest lines until past the face edge, then hung with the fill)' if SWEEP else 'Front locks re-hung with the rod solver and hair-on-hair fill') + ': same-row swaps %s (before %s) at 60/100/150/200 mm'
                    % (' / '.join(v.split(' ')[0] for v in G['after'].values()), ' / '.join(v.split(' ')[0] for v in G['before'].values()))))
    os.replace(os.path.join(out, 'rest-views.png'), os.path.join(out, 'front-views.png'))
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    json.dump(G, open(os.path.join(out, 'front.json'), 'w'), indent=1, default=float)
    np.savez_compressed(os.path.join(out, 'front-lines.npz'), P=np.concatenate(lines), n=nn)
    print(json.dumps(G, indent=1, default=float))


SF_HEAD = '/mnt/project-files/mannequin/head.json.gz'
NO_HANG = '--no-hang' in sys.argv
SWEEP = '--sweep' in sys.argv
# The sweep (John chose "Sweep aside like the rest field"): each front lock held to its untwisted rest line by a soft
# set (hang_rods' `styled`, Iben et al. 2019's soft constraint to the groom), at part_lift's set pull per pass, over the
# length the rest line takes to pass the face's edge (part_lift.NAT_FACE_TH: hair rooted in front of the ear crosses
# the skin to the side until it is past the face's edge, so it falls beside the face, not over it), easing to free
# over SWEEP_FADE_MM after that. The length below hangs under gravity, the fill and the body.
SWEEP_W = 0.3                   # part_lift.NAT_SET_W: the set's pull per pass (DRAFT there)
FACE_TH = 0.95                  # part_lift.NAT_FACE_TH (rad round the head from the front)
SWEEP_FADE_MM = 45.0            # Iben et al. 2019 via hang_rods: what a blow-dried set holds, 45 mm


def sweep_hold(X0, nn, seg):
    W = np.zeros(X0.shape[:2])
    for i in range(len(nn)):
        th = np.abs(SF.theta(X0[i, :nn[i]]))
        past = np.where(th > FACE_TH)[0]
        k = past[0] if len(past) else nn[i]
        arc = np.arange(nn[i]) * seg / MM
        a0 = k * seg / MM
        W[i, :nn[i]] = SWEEP_W * (1 - np.clip((arc - a0) / SWEEP_FADE_MM, 0, 1))
    return X0.copy(), W


# --------------------------------------------------------------------------------------------- round 6: declump the ends
# John 2026-12-13: "Declump maps for the locks at the ends". Measured on the swept front locks and the hung tail: the
# guides crowd together toward their tips. Tail: nearest neighbour 1.21 mm at half length, 0.22 mm at the tip (9 guides
# within 3 mm); front: 3.5 mm at half length, 2.8 mm at the tip, the closest tenth 0.8 mm. A hung lock draws in to a
# point (the rods converge under gravity and the fill), the "pencil tip" the creator's cheap locks also have (each
# ribbon 11 mm wide pinches to 2 mm over its last tenth).
# The map: XGen's Clumping modifier sets a lock's tightness along its length with a Clump Scale ramp (root at its left,
# tip at its right; Autodesk Maya help, "XGen interactive grooming Clump modifier attributes"). Here the ramp is a weight
# w along each strand, 0 up to END_FROM of its length and eased in over a hair's bending length (45 mm, groom.py), so
# the roots, the head and the tie never move. What it acts on is read off the hair with the stack model (stack_field,
# declump.py): a guide carries 45 hairs (90 826 over 2 014) of 80 um shafts at PACKING 0.165, so it needs 1.37 mm2 of
# a lock's section, a spacing of 1.17 mm (end_gap0). Guides closer than that hold their hair packed tighter than a loose
# lock can be. The pinch map is (spacing / gap to the nearest other guide)^2. The declump pushes such pairs apart in the
# plumb plane, each along the line between them (a pair cannot pass through itself: the order across the lock is kept),
# then restores the lengths from the root and keeps the hair 1.5 mm off the skin. (A first try scaled each lock about
# its middle by the stack ratio: it moved hair 30 mm, opened the tips 8.6 degrees, past the 7 degree limit, and pressed
# the tail into the back. Not kept.)
END_R_MM = 6.0              # stack_field.R_MM: the radius the stack is counted in
END_FROM = 0.4              # MEASURED on this groom: the tips' crowding starts between 30 and 50 % of the length
END_BEND_MM = 45.0          # groom.py: a lone hair holds a shape over about 4.5 cm
END_K_MAX = 2.5             # declump.K_MAX
END_ZBIN = 0.05             # declump.Z_BIN (11 mm): a lock's middle per height
END_CLEAR_MM = 1.5          # declump.CLEAR_MM / loose_hang
END_ITERS = 12              # DRAFT: relaxation passes (stops early once no pair is closer than the spacing)
END_OPEN_DEG = 7.0          # bangs_creator_asset's limit on a lock's opening half angle at the tip


def end_stack(X, gid, hp):
    """Per node: the stack thickness, mm (distinct guides within END_R_MM in 3D x hairs per guide over 2R, x A/PACKING),
    (end_map averages the map over the same neighbourhood, so it is smooth across a lock and no hair crosses another)."""
    import stack_field as SFD
    from scipy.spatial import cKDTree
    nbs = cKDTree(X).query_ball_point(X, END_R_MM * MM)
    return np.array([len(np.unique(gid[nb])) for nb in nbs], float) * hp / (2 * END_R_MM) * SFD.A_HAIR_MM2 / SFD.PACKING


def end_gap0(hp):
    """A guide's share of a packed lock's section, as a spacing: sqrt(hairs per guide x A_hair / PACKING), mm. With the
    standard profile's 45 hairs a guide (90 826 over 2 014), 80 um shafts and PACKING 0.165: 1.17 mm. Guides closer than
    this hold their hair packed tighter than a loose lock can be (stack_field's packing)."""
    import stack_field as SFD
    return float(np.sqrt(hp * SFD.A_HAIR_MM2 / SFD.PACKING))


def end_map(X, n, gap0):
    """The declump map, per node: w in 0..1, the share of the packing spacing the node is pushed back to. 0 before
    END_FROM of the strand's length, then eased in over END_BEND_MM (a lone hair's bending length), so the roots, the head
    and the tie never move; and the gap to the nearest other guide (mm) and the overpacking (gap0 / gap)^2 >= 1, the map
    John sees: where a lock pinches."""
    from scipy.spatial import cKDTree
    st = np.r_[0, np.cumsum(n)]
    gid = np.repeat(np.arange(len(n)), n)
    frac = np.zeros(len(X)); w = np.zeros(len(X))
    for i in range(len(n)):
        a, b = st[i], st[i + 1]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[a:b], axis=0), axis=1))] / MM
        frac[a:b] = s / max(s[-1], 1e-9)
        r = np.clip((s - END_FROM * s[-1]) / END_BEND_MM, 0, 1)
        w[a:b] = r * r * (3 - 2 * r)
    d, j = cKDTree(X).query(X, 12)
    other = gid[j] != gid[:, None]
    gap = np.where(other, d, np.inf).min(1) / MM
    over = np.clip((gap0 / np.maximum(gap, 1e-3)) ** 2, 1, None)
    return w, gap, over, frac


def end_apply(X, n, w, gap0, sdf, iters=END_ITERS):
    """The declump: near the ends, guides closer than the packing spacing are pushed apart in the plumb plane, each pair
    along the line between them (a pair never passes through itself, so the order across a lock is kept), by the map's
    weight; Jacobi passes with the lengths restored from the root and the hair kept out of the skin after each."""
    from scipy.spatial import cKDTree
    st = np.r_[0, np.cumsum(n)]
    gid = np.repeat(np.arange(len(n)), n)
    L = [np.linalg.norm(np.diff(X[st[i]:st[i + 1]], axis=0), axis=1) for i in range(len(n))]
    mv = w > 1e-6
    live = np.unique(gid[mv])
    gd = np.stack(np.gradient(sdf['d'].astype(float), sdf['voxel']), -1)
    g0 = gap0 * MM
    Y = X.copy(); pushed = 0
    for _ in range(iters):
        pr = cKDTree(Y).query_pairs(g0, output_type='ndarray')
        pr = pr[(gid[pr[:, 0]] != gid[pr[:, 1]]) & (mv[pr[:, 0]] | mv[pr[:, 1]])]
        if not len(pr):
            break
        v = Y[pr[:, 0]] - Y[pr[:, 1]]; v[:, 2] = 0
        dl = np.linalg.norm(v, axis=1)
        u = v / np.maximum(dl, 1e-9)[:, None]
        push = 0.5 * np.clip(g0 - dl, 0, None)[:, None] * u
        D = np.zeros_like(Y); C = np.zeros(len(Y))
        np.add.at(D, pr[:, 0], push * w[pr[:, 0], None]); np.add.at(D, pr[:, 1], -push * w[pr[:, 1], None])
        np.add.at(C, pr[:, 0], 1); np.add.at(C, pr[:, 1], 1)
        Y += D / np.maximum(np.sqrt(C), 1)[:, None]
        ix = np.clip(((Y - sdf['lo']) / sdf['voxel'] + 0.5).astype(int), 0, np.array(sdf['d'].shape) - 1)
        dd = sdf['d'][ix[:, 0], ix[:, 1], ix[:, 2]].astype(float); gr = gd[ix[:, 0], ix[:, 1], ix[:, 2]]
        bad = mv & (dd < END_CLEAR_MM * MM)
        pushed += int(bad.sum())
        Y[bad] += ((END_CLEAR_MM * MM - dd[bad]) / np.maximum(np.linalg.norm(gr[bad], axis=1), 1e-9))[:, None] * SF.unit(gr[bad])
        for i in live:
            a, b = st[i], st[i + 1]
            for k in range(1, b - a):
                e = Y[a + k] - Y[a + k - 1]
                Y[a + k] = Y[a + k - 1] + e * (L[i][k - 1] / max(np.linalg.norm(e), 1e-12))
    return Y, pushed


def end_gauges(X, n, grp, T, frac, names, gap0):
    from scipy.spatial import cKDTree
    st = np.r_[0, np.cumsum(n)]
    gnode = np.repeat(grp, n)
    tips = X[st[1:] - 1]
    out = {}
    for g, nm in names.items():
        m = gnode == g
        e = m & (frac > 0.85)
        tg = tips[grp == g]
        d, _ = cKDTree(tg).query(tg, 2)
        w3 = np.array([len(x) - 1 for x in cKDTree(tg).query_ball_point(tg, 3 * MM)])
        out[nm] = dict(stack_end_mm_p50_p90=np.round(np.percentile(T[e], [50, 90]), 2).tolist(),
                       stack_body_mm=round(float(np.median(T[m & (frac > 0.3) & (frac < 0.6)])), 2),
                       tip_gap_mm_p10_p50=np.round(np.percentile(d[:, 1] / MM, [10, 50]), 2).tolist(),
                       tips_closer_than_packing=round(float((d[:, 1] / MM < gap0 * 0.95).mean()), 3),
                       tips_within_3mm_mean=round(float(w3.mean()), 1))
    return out


def ends_stage(front_dir, tie_settled, headmesh, body, out, cache, quick):
    import pony_hang as PH
    t0 = time.time()
    Fz = np.load(os.path.join(front_dir, 'front-lines.npz')); S = np.load(tie_settled)
    Xf, nf = Fz['P'].astype(float), Fz['n']; Xt, nt = S['X'].astype(float), S['n']
    X = np.r_[Xf, Xt]; n = np.r_[nf, nt]
    st = np.r_[0, np.cumsum(n)]
    rootx = X[st[:-1], 0]
    grp = np.r_[np.where(rootx[:len(nf)] < 0, 0, 1), np.full(len(nt), 2)]      # 0 front, her right; 1 front, left; 2 tail
    names = {0: 'front R', 1: 'front L', 2: 'tail'}
    gid = np.repeat(np.arange(len(n)), n)
    hp = PH.TOTAL_HAIRS / 2014.0
    T = SC.cached(cache, 'ends-stack', (SC.arr_key(X, n), hp, END_R_MM, SC.fn_key(end_stack)), lambda: end_stack(X, gid, hp), keep=2)
    gap0 = end_gap0(hp)
    w, gap, over, frac = SC.cached(cache, 'ends-map', (SC.arr_key(X, n), gap0, END_FROM, END_BEND_MM, SC.fn_key(end_map)),
                                   lambda: end_map(X, n, gap0))
    meshes = PH.load_meshes(headmesh, body)
    PH.BOX = FRONT_BOX
    sdf = SC.cached(cache, 'front-sdf', (SC.arr_key(*[x for m in meshes for x in m]), PH.VOXEL_MM, FRONT_BOX, SC.fn_key(PH.stage_field)),
                    lambda: PH.stage_field(meshes), keep=1)
    Y, pushed = SC.cached(cache, 'ends-apply', (SC.arr_key(X, n, w), gap0, END_ITERS, END_CLEAR_MM, float(sdf['d'].sum()), SC.fn_key(end_apply)),
                          lambda: end_apply(X, n, w, gap0, sdf))
    T2 = SC.cached(cache, 'ends-stack', (SC.arr_key(Y, n), hp, END_R_MM, SC.fn_key(end_stack)), lambda: end_stack(Y, gid, hp), keep=2)
    w2, gap2, over2, _ = SC.cached(cache, 'ends-map', (SC.arr_key(Y, n), gap0, END_FROM, END_BEND_MM, SC.fn_key(end_map)),
                                   lambda: end_map(Y, n, gap0))
    G = dict(packing_gap_mm=round(gap0, 2), before=end_gauges(X, n, grp, T, frac, names, gap0), after=end_gauges(Y, n, grp, T2, frac, names, gap0))
    ends = frac > 0.85
    G['overpacked_end_nodes'] = dict(before=round(float((over[ends] > 1.1).mean()), 3), after=round(float((over2[ends] > 1.1).mean()), 3))
    mvd = np.linalg.norm(Y - X, axis=1) / MM
    G['move_mm_max'] = round(float(mvd.max()), 1); G['move_mm_p99'] = round(float(np.percentile(mvd[w > 0], 99)), 2)
    tipm = mvd[st[1:] - 1]
    Ls = np.array([np.linalg.norm(np.diff(X[st[i]:st[i + 1]], axis=0), axis=1).sum() / MM for i in range(len(n))])
    G['open_half_deg_max'] = round(float(np.degrees(np.arctan((tipm / np.maximum(Ls * (1 - END_FROM), 1)).max()))), 2)
    G['open_limit_deg'] = END_OPEN_DEG
    lines = [Y[st[i]:st[i + 1]] for i in range(len(nf))]
    roots = Xf[np.r_[0, np.cumsum(nf)[:-1]]]
    G['front_swaps_before'] = swaps([X[st[i]:st[i + 1]] for i in range(len(nf))], roots)
    G['front_swaps_after'] = swaps(lines, roots)
    ix = np.clip(((Y - sdf['lo']) / sdf['voxel'] + 0.5).astype(int), 0, np.array(sdf['d'].shape) - 1)
    dsk = sdf['d'][ix[:, 0], ix[:, 1], ix[:, 2]]
    G['moved_nodes_in_skin'] = int(((dsk < 0) & (mvd > 0.01)).sum()); G['skin_pushes'] = pushed
    G['length_change_max_mm'] = round(float(np.abs(np.array([np.linalg.norm(np.diff(Y[st[i]:st[i + 1]], axis=0), axis=1).sum() / MM for i in range(len(n))]) - Ls).max()), 3)
    sp = np.minimum(over, 4.0)
    os.makedirs(out, exist_ok=True)
    SC.cached(None, 'draw-ends', None, lambda: draw_ends(X, Y, n, over, over2, w, out, quick, G))
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    json.dump(G, open(os.path.join(out, 'ends.json'), 'w'), indent=1, default=float)
    np.savez_compressed(os.path.join(out, 'ends-lines.npz'), P=Y, n=n, grp=grp, weight=w, overpack=over, overpack_after=over2, stack_before=T, stack_after=T2)
    print(json.dumps(G, indent=1, default=float))


def draw_ends(X, Y, n, over, over2, w, out, quick, G, size=520):
    """Three rows on the clay skin: the overpacking before ((packing gap / gap to the nearest other guide)^2: where the
    lock ends pinch), the declump map (its weight along each strand), the overpacking after. Lines are coloured by value
    (a gauge, not a design element)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    st = np.r_[0, np.cumsum(n)]
    names = ['front', 'side', 'back'] if quick else ['front', 'three-quarter', 'side', 'back']
    zmin = float(X[:, 2].min()) - 0.05
    V, F = load_skin(max(zmin, -0.9))
    rows = [('pinch before: (packing gap / gap)^2', X, np.log2(np.minimum(over, 16)), 'inferno', 0, 4),
            ('declump map: weight along the lock', X, w, 'viridis', 0, 1),
            ('pinch after: (packing gap / gap)^2', Y, np.log2(np.minimum(over2, 16)), 'inferno', 0, 4)]
    fig, axs = plt.subplots(3, len(names), figsize=(3.3 * len(names) + 1.6, 9.6), dpi=130)
    fig.subplots_adjust(left=0.01, right=0.86, top=0.91, bottom=0.01, wspace=0.02, hspace=0.06)
    for c, nm in enumerate(names):
        yaw, pitch = VIEWS[nm]
        allp = np.r_[X[::7], V[::50]]
        x, v, _ = project(allp, yaw, pitch)
        box = ((x.min() - 0.03, x.max() + 0.03), (max(v.min(), zmin) - 0.03, v.max() + 0.03))
        img, zb, to_px = clay(V, F, yaw, pitch, size, box)
        Hh, Ww = zb.shape
        for r, (lab, P, val, cm, lo, hi) in enumerate(rows):
            ax = axs[r, c]
            ax.imshow(img, interpolation='lanczos')
            qx, qy, qd = to_px(P)
            ix, iy = np.clip(qx.astype(int), 0, Ww - 1), np.clip(qy.astype(int), 0, Hh - 1)
            vis = qd <= zb[iy, ix] + 0.006
            seg = np.ones(len(P) - 1, bool); seg[st[1:-1] - 1] = False
            ok = np.where(seg & vis[:-1] & vis[1:])[0]
            segs = np.stack([np.c_[qx[ok], qy[ok]], np.c_[qx[ok + 1], qy[ok + 1]]], 1)
            o = np.argsort(-(qd[ok] + qd[ok + 1]))
            cmap = plt.get_cmap(cm)
            col = cmap(np.clip((0.5 * (val[ok] + val[ok + 1]) - lo) / max(hi - lo, 1e-9), 0, 1))
            ax.add_collection(LineCollection(segs[o], colors=col[o], linewidths=0.4))
            ax.axis('off')
            if r == 0:
                ax.set_title(nm, fontsize=10)
            if c == len(names) - 1:
                cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi)), ax=axs[r, :].tolist(), shrink=0.85, fraction=0.04, pad=0.01, label=lab)
                if r != 1:
                    cb.set_ticks([0, 1, 2, 3, 4]); cb.set_ticklabels(['1 (packed)', '2', '4', '8', '16+'])
    b, a = G['before'], G['after']
    fig.suptitle('Declump at the lock ends (packing gap %.2f mm): tip gap p50 tail %.2f -> %.2f mm, front R/L %.2f/%.2f -> %.2f/%.2f mm;\n'
                 'end nodes overpacked %.0f%% -> %.0f%%'
                 % (G['packing_gap_mm'], b['tail']['tip_gap_mm_p10_p50'][1], a['tail']['tip_gap_mm_p10_p50'][1], b['front R']['tip_gap_mm_p10_p50'][1],
                    b['front L']['tip_gap_mm_p10_p50'][1], a['front R']['tip_gap_mm_p10_p50'][1], a['front L']['tip_gap_mm_p10_p50'][1],
                    100 * G['overpacked_end_nodes']['before'], 100 * G['overpacked_end_nodes']['after']), fontsize=10)
    fig.savefig(os.path.join(out, 'ends-maps.png'))
    plt.close(fig)


# --------------------------------------------------------------------------------------------- round 7: the section line
# John 2026-12-13 (on the Blender clay, request #499): "How is this bald spot typically fixed by stylists", then "Show
# the new lines". Measured over the scalp (hairs per mm passing within 20 mm of the skin, hairline_gap's rule): behind
# the fringe's side edge, 50 to 80 mm inside the hairline, 11 hairs/mm from the Blender children (19 from the guides)
# against 180 elsewhere. Cause: the fringe leaves the line forward and the pulled-back hair leaves it backward, so the
# strip just behind the line is covered only by its own roots. A stylist hides a section line with a zigzag parting
# (locks from each side taken across), the rule bangs_creator_asset.py --join-zigzag already uses on the creator
# Rogue: by 5 mm root cell, roots within 16 mm of the other set cross with a share of 0.5 at the line falling to 0
# at 16 mm, each taking a nearby hair's path of the other set, moved to its own root and merging into it over 45 mm.
# Here it runs along the whole line, the sides included (the creator kept it to the rear join), since the spot is at
# the side edge. Applied to the solved lines (the swept front locks after the end declump and the hung tail), so no
# solve is re-run: a taken hair follows a hung neighbour.
ZIG_MM = 16.0               # bangs_creator_asset.JOIN_ZIG_MM (DRAFT there): no root further than this from the line crosses
ZIG_MERGE_MM = 45.0         # bangs_creator_asset.JOIN_MERGE_MM
COVER_R_MM = 6.0            # the guides' spacing: a scalp point counts the guides within this, laid on the skin
COVER_OFF_MM = 20.0         # hairline_gap.HL_OFF_MM: hair this far off the skin still hides it
COVER_MIN = 4.0             # hairline_gap.HL_COVER: hairs per mm for a cell to read as covered


# Round 12 (John 2026-12-13, on the clay #504: "Fix the zigzag"). Measured on the children of #504 (scalp points with
# no hair within 1.5 mm): 141 bare points on top, 112 of them within 8 mm of both root sets, i.e. on the section line;
# the round-7 rule had moved only 38 of 2,014 guides, in random 5 mm cells, so the line was still one straight strip
# with blotches eaten out of it. A stylist's zigzag is a drawn line, not a scatter: the comb's tail runs along the
# parting in alternate strokes, each "at least an inch" (hairstylecamp.com, How to do a zigzag part), and the triangle
# of hair on each side is combed back across the straight line (hairfinder.com, Basic hair parting techniques). So:
# the section line is found (the midpoints between the two root sets, ordered round the fringe), a triangle wave of
# 25.4 mm strokes is drawn along it, and every root on the far side of the wave crosses, all of them, taking a hair's
# path of the other set (moved to its own root, merging over ZIG_MERGE_MM as before).
ZIG_STROKE_MM = 25.4        # one stroke of the comb: "take the comb back at least an inch" (hairstylecamp.com)
ZIG_ANGLE = 45.0            # DRAFT: a stroke's angle to the line; the tooth is stroke x sin deep and stroke x cos wide (18 mm)
ZIG_TAPER_MM = 15.0         # DRAFT: the teeth fade out over this run at each end of the line (the hairline)
ZIG_DONOR_MAX = 2           # DRAFT: no more than this many taken hairs on one hair's path (no ropes)
ZIG_GUIDES_CROSS = os.environ.get("LPB_ZIG_CROSS") == "1"    # (env LPB_ZIG_CROSS=1 to try; r17 2026-12-13: on the lifted roots it still left the corner bare, cover 35 -> 31, tips past the eye 206 -> 299 mm, not kept) Round 12b: with the guides crossing, the re-hang got worse (tight bends 0 -> 19, lock crossings at
# 200 mm 12 of 47 -> 31 of 79), and at 4.5 mm between guides a tooth is one or two guides deep. Strand modelers put the
# part in hair generation, not in the guides (Houdini Guide Partition into Hair Generate: sidefx.com/forum/topic/82559,
# /89987, "the partition changes how hair generation interpolates between guides, it doesn't alter the guides"), and
# keep the guides beside a part a little back from it. So the guides stay, the tooth line is written out
# (zig-line.npz) and pony_blender_interp.py (PONY_PART) sorts each child root by the side of the line it lies on.


def zig_line(r0, front):
    """The section line between the two root sets: a polyline round the fringe (ordered by bearing about the fringe's
    middle, in the plane across its skull radius), with its arc length. Returns (bearing, radius in that plane, arc
    length in HH) at 72 bearings, and the frame (middle, e1, e2)."""
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter1d
    fi, bi = np.where(front)[0], np.where(~front)[0]
    d1, j1 = cKDTree(r0[bi]).query(r0[fi]); d2, j2 = cKDTree(r0[fi]).query(r0[bi])
    near = 12.0 * MM
    mid = np.r_[0.5 * (r0[fi[d1 < near]] + r0[bi[j1[d1 < near]]]), 0.5 * (r0[bi[d2 < near]] + r0[fi[j2[d2 < near]]])]
    c = r0[fi].mean(0); nrm = SF.unit(c - SF.CENTRE)
    e1 = SF.unit(np.cross(nrm, [0.0, 1.0, 0.0])); e2 = np.cross(nrm, e1)
    q = mid - c; ph = np.arctan2(q @ e1, q @ e2); rho = np.hypot(q @ e1, q @ e2)
    lo, hi = np.percentile(ph, [1, 99])
    edges = np.linspace(lo, hi, 73); k = np.clip(np.digitize(ph, edges) - 1, 0, 71)
    pc = 0.5 * (edges[:-1] + edges[1:]); ok = np.bincount(k, minlength=72) > 0
    rb = np.interp(pc, pc[ok], (np.bincount(k, rho, 72)[ok] / np.bincount(k, minlength=72)[ok]))
    rb = gaussian_filter1d(rb, 2.0, mode='nearest')
    if FRONT_SYMMETRIC:                  # the section is set symmetric (standard-profile.md section 5), so its part line is
        # too: the line's radius averaged with its mirror (x -> -x is bearing -> -bearing, e1 lying along x), on a grid
        # symmetric about bearing 0. (r13: the line came from the pulled-back roots, which are not mirror-placed, and
        # the teeth were 3.2 mm out of step left to right, 5.3 at most: John 2026-12-13 "Asymmetry in blue why".)
        lim = max(-pc[0], pc[-1]); g = np.linspace(-lim, lim, 72)
        f = lambda x: np.interp(x, pc, rb)
        pc, rb = g, 0.5 * (f(g) + f(-g))
    xy = np.c_[rb * np.sin(pc), rb * np.cos(pc)]
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    return pc, rb, t, (c, e1, e2)


def zig_wave(r0, front):
    """Each root's signed distance to the section line (HH, + on the fringe's side), its arc length along the line,
    and the tooth line's offset there (the triangle wave, + toward the fringe)."""
    pc, rb, t, (c, e1, e2) = zig_line(r0, front)
    q = r0 - c; ph = np.arctan2(q @ e1, q @ e2); rho = np.hypot(q @ e1, q @ e2)
    s = np.interp(ph, pc, rb) - rho                     # + inside the fringe's section (measured across the skull radius)
    tt = np.interp(ph, pc, t)
    depth = ZIG_STROKE_MM * np.sin(np.radians(ZIG_ANGLE)) * MM; half = ZIG_STROKE_MM * np.cos(np.radians(ZIG_ANGLE)) * MM
    u = (tt - 0.5 * t[-1]) / (2 * half)                 # teeth laid out from the middle of the line, mirrored left to right
    tri = 2 * np.abs(2 * (u - np.floor(u + 0.5))) - 1   # -1 .. 1
    end = np.minimum(tt, t[-1] - tt) / (ZIG_TAPER_MM * MM)
    w = 0.5 * depth * tri * BF_sm(0.0, 1.0, end)
    inside = (ph >= pc[0]) & (ph <= pc[-1])
    return s, tt, np.where(inside, w, 0.0), inside


def zig_cross(X, n, front, seed=17):
    """The zigzag: returns the new lines (list), the new front mask and which guides crossed (+1 taken forward into the
    fringe, -1 taken back). A root crosses when it lies on the other side of the tooth line from its own set."""
    from scipy.spatial import cKDTree
    st = np.r_[0, np.cumsum(n)]
    L = [X[st[i]:st[i + 1]] for i in range(len(n))]
    r0 = np.array([l[0] for l in L])
    s, tt, w, inside = zig_wave(r0, front)
    reach = (np.abs(s) < ZIG_MM * MM) & inside
    out = list(L); fr = front.copy(); moved = np.zeros(len(n), int)
    for mine, other in ((False, True), (True, False)):
        take = (front == mine) & reach & ((s > w) if not mine else (s < w))
        oi = np.where(front == other)[0]
        dj, nn = cKDTree(r0[oi]).query(r0, k=8)
        used = np.zeros(len(n), int)
        for i in np.where(take)[0][np.argsort(dj[take, 0])]:
            free = [oi[q] for q in nn[i] if used[oi[q]] < ZIG_DONOR_MAX]
            j = free[0] if free else oi[nn[i, 0]]
            used[j] += 1
            pj = L[j]
            sj = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pj, axis=0), axis=1))] / MM
            out[i] = pj + (r0[i] - pj[0])[None, :] * BF_sm(ZIG_MERGE_MM, 0.0, sj)[:, None]
            fr[i] = other; moved[i] = 1 if other else -1
    return out, fr, moved


def keep_out(lines, idx, sdf, clear_mm=END_CLEAR_MM, iters=4, upto=None):
    """The given lines kept off the skin: a node under the clearance goes out along the field's gradient, then the
    segment lengths are restored from the root. The field and its gradient are read trilinearly (a nearest-voxel read
    left a 1.5 mm staircase: wiggles of 20 to 70 degrees on hair lying 2 mm off the skin)."""
    from scipy.ndimage import map_coordinates
    D = sdf['d'].astype(float)
    gd = np.gradient(D, sdf['voxel'])

    def probe(Y):
        c = ((Y - sdf['lo']) / sdf['voxel']).T
        return (map_coordinates(D, c, order=1, mode='nearest'),
                np.stack([map_coordinates(g, c, order=1, mode='nearest') for g in gd], 1))
    out = list(lines)
    for i in idx:
        Y = out[i].copy(); L = np.linalg.norm(np.diff(Y, axis=0), axis=1)
        for _ in range(iters):
            d, g = probe(Y)
            bad = d < clear_mm * MM; bad[:2] = False
            if upto is not None:
                bad[upto:] = False
            if not bad.any():
                break
            Y[bad] += ((clear_mm * MM - d[bad]) / np.maximum(np.linalg.norm(g[bad], axis=1), 1e-9))[:, None] * SF.unit(g[bad])
            for k in range(1, len(Y)):
                e = Y[k] - Y[k - 1]
                Y[k] = Y[k - 1] + e * (L[k - 1] / max(np.linalg.norm(e), 1e-12))
        out[i] = Y
    return out


def BF_sm(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def scalp_cover(lines, hp, surf, F):
    """Hairs per mm over each scalp point: the guides whose nodes lie within COVER_R_MM of it, laid on the skin along
    the skull's radius (as the eye sees it from outside), each counted once, x hairs per guide over 2R."""
    from scipy.spatial import cKDTree
    X = np.concatenate(lines); g = np.repeat(np.arange(len(lines)), [len(l) for l in lines])
    ok = (X[:, 2] > 0.3) & (-surf.depth(X) < COVER_OFF_MM * MM)
    U = SF.unit(X[ok] - SF.CENTRE); g = g[ok]
    sp = np.where(F['mask'])[0]
    Us = SF.unit(F['P'][sp] - SF.CENTRE); rad = np.linalg.norm(F['P'][sp] - SF.CENTRE, axis=1)
    t = cKDTree(U)
    c = np.array([len(np.unique(g[nb])) for nb in t.query_ball_point(Us, COVER_R_MM * MM / rad)], float)
    return sp, c * hp / (2 * COVER_R_MM)


def zig_stage(ends_dir, out, cache, quick):
    import pony_hang as PH
    t0 = time.time()
    E = np.load(os.path.join(ends_dir, 'ends-lines.npz'))
    X, n, grp = E['P'].astype(float), E['n'], E['grp']
    front = grp < 2
    st = np.r_[0, np.cumsum(n)]
    lines0 = [X[st[i]:st[i + 1]] for i in range(len(n))]
    if ZIG_GUIDES_CROSS:
        lines, fr, moved = SC.cached(cache, 'zig', (SC.arr_key(X, n, grp), ZIG_MM, ZIG_STROKE_MM, ZIG_ANGLE, ZIG_TAPER_MM, ZIG_DONOR_MAX, ZIG_MERGE_MM, SC.fn_key(zig_cross), SC.fn_key(zig_wave), SC.fn_key(zig_line)),
                                     lambda: zig_cross(X, n, front))
        sdf_f = glob_sdf(cache)
        lines = SC.cached(cache, 'zig-keep-out', (SC.arr_key(*lines), float(sdf_f['d'].sum()), END_CLEAR_MM, SC.fn_key(keep_out), EAR_KEY),
                          lambda: keep_out(lines, np.where(moved != 0)[0], sdf_f))
    else:                                  # the tooth line sorts the children in hair generation; the guides stay
        lines, fr, moved = lines0, front.copy(), np.zeros(len(n), int)
        sdf_f = glob_sdf(cache)
    r0 = np.array([l[0] for l in lines0])
    pc, rb, tl, (zc, ze1, ze2) = zig_line(r0, front)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, 'zig-line.npz'), pc=pc, rb=rb, t=tl, c=zc, e1=ze1, e2=ze2,
             depth=ZIG_STROKE_MM * np.sin(np.radians(ZIG_ANGLE)) * MM, half=ZIG_STROKE_MM * np.cos(np.radians(ZIG_ANGLE)) * MM,
             taper=ZIG_TAPER_MM * MM, reach=ZIG_MM * MM)
    surf = SF.Surface(SF.load_head(SF_HEAD))
    F = SC.cached(cache, 'scalp-field', (os.path.getsize(SF_HEAD), SC.module_key(SF)), lambda: SF.build(surf), keep=1)
    hp = PH.TOTAL_HAIRS / 2014.0
    sp, c0 = SC.cached(cache, 'cover', (SC.arr_key(X, n), COVER_R_MM, COVER_OFF_MM, SC.fn_key(scalp_cover)), lambda: scalp_cover(lines0, hp, surf, F))
    _, c1 = SC.cached(cache, 'cover', (SC.arr_key(*lines), COVER_R_MM, COVER_OFF_MM, SC.fn_key(scalp_cover)), lambda: scalp_cover(lines, hp, surf, F))
    th, ins = F['theta'][sp], F['inside'][sp] / MM
    spot = (np.abs(th) > 0.3) & (np.abs(th) < 0.9) & (ins > 45) & (ins < 90)
    rest = (ins > 45) & (ins < 150) & ~spot
    G = dict(taken_forward=int((moved > 0).sum()), taken_back=int((moved < 0).sum()),
             front_guides=dict(before=int(front.sum()), after=int(fr.sum())),
             cover_spot_hairs_per_mm_p10_p50=dict(before=np.round(np.percentile(c0[spot], [10, 50]), 1).tolist(), after=np.round(np.percentile(c1[spot], [10, 50]), 1).tolist()),
             cover_elsewhere_p10_p50=np.round(np.percentile(c0[rest], [10, 50]), 1).tolist(),
             scalp_points_under_min=dict(before=int((c0 < COVER_MIN).sum()), after=int((c1 < COVER_MIN).sum())), cover_min=COVER_MIN)
    if sdf_f is not None:
        P = np.concatenate([l[5:] for l in lines])
        ix = np.clip(((P - sdf_f['lo']) / sdf_f['voxel'] + 0.5).astype(int), 0, np.array(sdf_f['d'].shape) - 1)
        G['nodes_in_skin_past_root'] = int((sdf_f['d'][ix[:, 0], ix[:, 1], ix[:, 2]] < 0).sum())
    os.makedirs(out, exist_ok=True)
    SC.cached(None, 'draw-zig', None, lambda: draw_zig(lines, fr, moved, F, sp, c0, c1, out, quick, G))
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    json.dump(G, open(os.path.join(out, 'zig.json'), 'w'), indent=1, default=float)
    np.savez_compressed(os.path.join(out, 'zig-lines.npz'), P=np.concatenate(lines).astype(np.float32), n=np.array([len(l) for l in lines]),
                        front=fr, moved=moved, grp=np.where(fr, np.where(np.array([l[0, 0] for l in lines]) < 0, 0, 1), 2))
    print(json.dumps(G, indent=1, default=float))


# Round 20 (John 2026-12-13: "the solve you forgot to include the obstacles", "How did the other tail keep hair
# above"). The tail's own solve treats the ear as an obstacle twice: low_pony.arc_lines moves a line that would enter
# the ear out until it clears it by EAR_CLEAR_MM (4 mm: standard profile's 3 plus 1 for the stack under it), and the
# Blender settle has the ears as colliders. The stages added here kept hair off the front stage's skin field only, and
# that field does not hold the ear (half the ear's surface points lie over 2.3 mm outside it, a twentieth 11 mm):
# after unpart, nodes within 4 mm of the ear went from 43 to 93. So the keep-out's field now has the ear in it: the
# distance to the head export's ear points, less (EAR_OBSTACLE_MM - 1 mm), so a 1 mm keep-out clears the ear by 4 mm.
EAR_HEAD = '/mnt/project-files/hair-rebuild/standard-profile/blender-head/head-blender.json.gz'   # low_pony.load's ears
EAR_OBSTACLE_MM = 2.0 if os.environ.get('LPB_EAR', 'behind') == 'behind' else 4.0   # low_pony.EAR_TUCK_MM (tucked behind
                           # the ear: 2 mm from its attachment) or EAR_CLEAR_MM (over the ear's top: 4 mm). At 4 mm with
                           # the hair tucked, 94 nodes of the tuck itself read as inside the obstacle.
EAR_KEY = ('ear', EAR_OBSTACLE_MM)


def glob_sdf(cache):
    import glob, pickle
    f = sorted(glob.glob(os.path.join(cache, 'front-sdf-*.pkl')), key=os.path.getmtime)
    if not f:
        return None
    sdf = pickle.load(open(f[-1], 'rb'))
    if not os.path.exists(EAR_HEAD):
        return sdf

    def with_ears():
        import gzip
        from scipy.spatial import cKDTree
        H = json.load(gzip.open(EAR_HEAD))
        E = np.concatenate([np.array(e['p'], float).reshape(-1, 3) for e in H['ears']])
        D = sdf['d'].astype(np.float32).copy(); v = sdf['voxel']; pad = (EAR_OBSTACLE_MM + 8.0) * MM
        for side in (-1, 1):
            Es = E[E[:, 0] * side > 0]
            lo = np.maximum(np.floor((Es.min(0) - pad - sdf['lo']) / v).astype(int), 0)
            hi = np.minimum(np.ceil((Es.max(0) + pad - sdf['lo']) / v).astype(int) + 1, np.array(D.shape))
            gi = np.stack(np.meshgrid(*[np.arange(lo[k], hi[k]) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
            de = cKDTree(Es).query(sdf['lo'] + gi * v)[0] - (EAR_OBSTACLE_MM - 1.0) * MM
            sub = D[gi[:, 0], gi[:, 1], gi[:, 2]]
            D[gi[:, 0], gi[:, 1], gi[:, 2]] = np.minimum(sub, de)
        return dict(sdf, d=D)
    return SC.cached(cache, 'keepout-sdf-ears', (os.path.basename(f[-1]), os.path.getsize(EAR_HEAD), EAR_KEY, SC.fn_key(glob_sdf)),
                     with_ears, keep=1)


ZIG_COL = {'back': '#2f6fb3', 'front': '#e8822a', 'fwd': '#7fbf3f', 'bk': '#b23ab0'}


def draw_zig(lines, fr, moved, F, sp, c0, c1, out, quick, G, size=560):
    """Top row: the lines, a flat colour per design element (pulled back, front locks, taken forward, taken back).
    Bottom row: the scalp cover after (hairs per mm, red under COVER_MIN), on the skin with no hair."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    names = ['front', 'side', 'over', 'back'] if quick else ['front', 'three-quarter', 'side', 'over', 'back']
    allX = np.concatenate(lines)
    zmin = float(allX[:, 2].min()) - 0.05
    V, Fc = load_skin(max(zmin, -0.9))
    fig, axs = plt.subplots(2, len(names), figsize=(3.4 * len(names), 9.4), dpi=130)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.07, wspace=0.02, hspace=0.05)
    cmap = plt.get_cmap('magma')
    for c, nm in enumerate(names):
        yaw, pitch = VIEWS[nm]
        x, v, _ = project(np.r_[allX[::9], V[::50]], yaw, pitch)
        box = ((x.min() - 0.03, x.max() + 0.03), (max(v.min(), zmin) - 0.03, v.max() + 0.03))
        img, zb, to_px = clay(V, Fc, yaw, pitch, size, box)
        Hh, Ww = zb.shape
        segs, cols, ds, lws = [], [], [], []
        for i, l in enumerate(lines):
            k = 'fwd' if moved[i] > 0 else 'bk' if moved[i] < 0 else ('front' if fr[i] else 'back')
            qx, qy, qd = to_px(l)
            ix, iy = np.clip(qx.astype(int), 0, Ww - 1), np.clip(qy.astype(int), 0, Hh - 1)
            vis = qd <= zb[iy, ix] + 0.006
            ok = np.where(vis[:-1] & vis[1:])[0]
            segs.extend(np.stack([np.c_[qx[ok], qy[ok]], np.c_[qx[ok + 1], qy[ok + 1]]], 1)); cols.extend([ZIG_COL[k]] * len(ok))
            ds.extend(0.5 * (qd[ok] + qd[ok + 1])); lws.extend([0.9 if moved[i] else 0.4] * len(ok))
        o = np.argsort(-np.array(ds))
        ax = axs[0, c]; ax.imshow(img, interpolation='lanczos')
        ax.add_collection(LineCollection([segs[j] for j in o], colors=[cols[j] for j in o], linewidths=[lws[j] for j in o]))
        ax.set_title(nm, fontsize=10); ax.axis('off')
        ax = axs[1, c]; ax.imshow(img, interpolation='lanczos')
        Q = F['P'][sp]
        qx, qy, qd = to_px(Q)
        ix, iy = np.clip(qx.astype(int), 0, Ww - 1), np.clip(qy.astype(int), 0, Hh - 1)
        vis = qd <= zb[iy, ix] + 0.004
        val = np.log10(np.maximum(c1, 1))
        col = cmap(np.clip(val / 2.5, 0, 1)); col[c1 < COVER_MIN] = (0.85, 0.05, 0.05, 1)
        ax.scatter(qx[vis], qy[vis], c=col[vis], s=2.2, linewidths=0)
        ax.axis('off')
    fig.legend([Line2D([], [], c=ZIG_COL[k], lw=2) for k in ('back', 'front', 'fwd', 'bk')],
               ['pulled back', 'front locks', 'taken forward across the line (pulled-back root, front-lock path)',
                'taken back across the line (fringe root, pulled-back path)'], loc='lower center', ncol=4, fontsize=8, frameon=False)
    fig.text(0.5, 0.5, 'scalp cover after, hairs per mm (log scale, 1 to 300; red under %d)' % COVER_MIN, ha='center', fontsize=9)
    cs = G['cover_spot_hairs_per_mm_p10_p50']
    fig.suptitle('Zigzag across the fringe\'s section line: %d taken forward, %d taken back; cover behind the side edge p10/p50 %s -> %s hairs/mm (elsewhere p50 %s)'
                 % (G['taken_forward'], G['taken_back'], cs['before'], cs['after'], G['cover_elsewhere_p10_p50'][1]), fontsize=10)
    fig.savefig(os.path.join(out, 'zig-lines.png'))
    plt.close(fig)


# --------------------------------------------------------------------------------------------- round 8: lay on the stack
# John 2026-12-13, on the Blender clay (#500): "Fix the parting line read why flow is clumped here", then "Ok" to the
# diagnosis. Section cuts at 20 and 40 mm behind the hairline: the hair over the part stood 5 to 12 mm off the skin in
# separate sheets, 0 to 4 hairs/mm within 2 mm of it; at 60 mm it lay flat. Cause: the lines keep the standard profile's
# lift, whose height is the stack of the full groom under them (standard-profile.md section 2: T is the hair stack
# under it, 6.6 mm on top), but the fringe was taken out and swept away from the part, so that stack is gone. The
# profile's own rule, applied to the hair as it now lies: a node's height off the skin is the stack of the hair that
# lies under it at that place (stack_field: hairs per mm across x A_hair / PACKING), plus the 1 mm clearance; a node
# is only ever lowered. The new heights are eased along each strand (over LAY_EASE_MM), then the lengths restored.
LAY_R_MM = 6.0              # stack_field.R_MM
LAY_CLEAR_MM = 1.0          # standard-profile.md section 3: minimum 1 mm clearance
LAY_EASE_MM = 5.0           # DRAFT: two rod segments; the height change is smoothed along the strand over this
LAY_TH = 1.2                # the front of the head: rad round from the front (the fringe and the section line)
LAY_INSIDE_MM = 120.0       # and this far inside the hairline


def lay_heights(lines, surf, F, hp):
    """New heights (mm) for every node on the front of the head: the stack of the other guides' nodes that lie lower
    within LAY_R_MM across (laid on the skin along the skull's radius)."""
    import stack_field as SFD
    from scipy.spatial import cKDTree
    X = np.concatenate(lines); gid = np.repeat(np.arange(len(lines)), [len(l) for l in lines])
    h = -surf.depth(X) / MM
    U = SF.unit(X - SF.CENTRE); rad = np.linalg.norm(X - SF.CENTRE, axis=1)
    sp = np.where(F['mask'])[0]
    _, j = cKDTree(SF.unit(F['P'][sp] - SF.CENTRE)).query(U)
    th, ins = F['theta'][sp][j], F['inside'][sp][j] / MM
    on = (X[:, 2] > 0.3) & (h < 25) & (np.abs(th) < LAY_TH) & (ins < LAY_INSIDE_MM)
    per = hp * SFD.A_HAIR_MM2 / (SFD.PACKING * 2 * LAY_R_MM)       # mm of stack one guide adds
    t = cKDTree(U[(X[:, 2] > 0.3) & (h < 25)]); idx = np.where((X[:, 2] > 0.3) & (h < 25))[0]
    # (only on top: standard-profile.md section 2 holds the lift in the top section, full above a skin normal n_z of 0.5
    # and gone below 0.25; down the sides the front locks hang beside the face, they do not lie on a stack)
    nz = np.zeros(len(X)); nz[on] = surf.normals(U[on])[:, 2]
    wt = BF_sm(0.25, 0.5, nz)
    on &= wt > 0
    hn = h.copy()
    for i in np.where(on)[0]:
        nb = idx[t.query_ball_point(U[i], LAY_R_MM * MM / rad[i])]
        below = nb[(h[nb] < h[i]) & (gid[nb] != gid[i])]
        hn[i] = h[i] + wt[i] * (min(h[i], len(np.unique(gid[below])) * per + LAY_CLEAR_MM) - h[i])
    return h, hn, on


def lay_apply(lines, surf, h, hn):
    """Each node moved along the skull's radius to its new height (the change eased along the strand), lengths restored
    from the root."""
    out = []; k = 0
    for l in lines:
        m = len(l); dh = (hn[k:k + m] - h[k:k + m]); k += m
        if not np.any(dh < -1e-6):
            out.append(l); continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))] / MM
        w = np.exp(-0.5 * ((s[:, None] - s[None, :]) / LAY_EASE_MM) ** 2); w /= w.sum(1, keepdims=True)
        dh = np.minimum(w @ dh, 0); dh[0] = 0
        U = SF.unit(l - SF.CENTRE)
        Y = l + U * (dh * MM)[:, None]
        L = np.linalg.norm(np.diff(l, axis=0), axis=1)
        for i in range(1, m):
            e = Y[i] - Y[i - 1]; Y[i] = Y[i - 1] + e * (L[i - 1] / max(np.linalg.norm(e), 1e-12))
        dep = surf.depth(Y); bad = dep > -LAY_CLEAR_MM * MM; bad[0] = False
        Y[bad] -= SF.unit(Y[bad] - SF.CENTRE) * (dep[bad] + LAY_CLEAR_MM * MM)[:, None]
        out.append(Y)
    return out


def part_cuts(lines, grp, surf, F, out, title, ins_list=(20, 40, 60)):
    """Coronal cuts across the part: skin and guide nodes (grey skin; blue pulled back, orange front R, red front L)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sp = np.where(F['mask'])[0]; th = F['theta'][sp]; ins = F['inside'][sp] / MM; Q = F['P'][sp]
    Hv = SF.load_head(SF_HEAD)
    X = np.concatenate(lines); gl = np.repeat(grp, [len(l) for l in lines])
    fig, axs = plt.subplots(1, len(ins_list), figsize=(5 * len(ins_list), 4.6), dpi=120)
    rep = {}
    for ax, ic in zip(axs, ins_list):
        k = np.argmin(np.abs(th) * 300 + np.abs(ins - ic)); y0 = Q[k, 1]
        hv = Hv[np.abs(Hv[:, 1] - y0) < 1.8 * MM]
        m = np.abs(X[:, 1] - y0) < 1.5 * MM
        ax.scatter(hv[:, 0] / MM, hv[:, 2] / MM, s=1, c='0.6')
        for L, c in ((2, '#2f6fb3'), (0, '#e8822a'), (1, '#c0392b')):
            mm = m & (gl == L); ax.scatter(X[mm, 0] / MM, X[mm, 2] / MM, s=5, c=c)
        hh = -surf.depth(X[m & (np.abs(X[:, 0]) < 25 * MM)]) / MM
        rep['%d mm' % ic] = dict(height_mm_p50_p90=np.round(np.percentile(hh, [50, 90]), 1).tolist() if len(hh) else None)
        zc = Q[k, 2] / MM
        ax.set_xlim(-70, 70); ax.set_ylim(zc - 45, zc + 25); ax.set_aspect('equal')
        ax.set_title('%d mm behind the hairline at the part' % ic, fontsize=9)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(out); plt.close(fig)
    return rep


def lay_stage(zig_dir, out, cache, quick):
    import pony_hang as PH
    t0 = time.time()
    Z = np.load(os.path.join(zig_dir, 'zig-lines.npz'))
    X, n, grp = Z['P'].astype(float), Z['n'], Z['grp']
    st = np.r_[0, np.cumsum(n)]
    lines0 = [X[st[i]:st[i + 1]] for i in range(len(n))]
    surf = SF.Surface(SF.load_head(SF_HEAD))
    F = SC.cached(cache, 'scalp-field', (os.path.getsize(SF_HEAD), SC.module_key(SF)), lambda: SF.build(surf), keep=1)
    hp = PH.TOTAL_HAIRS / 2014.0
    h, hn, on = SC.cached(cache, 'lay-heights', (SC.arr_key(X, n), LAY_R_MM, LAY_CLEAR_MM, LAY_TH, LAY_INSIDE_MM, hp, SC.fn_key(lay_heights)),
                          lambda: lay_heights(lines0, surf, F, hp))
    lines = SC.cached(cache, 'lay-apply', (SC.arr_key(X, n, hn), LAY_EASE_MM, LAY_CLEAR_MM, SC.fn_key(lay_apply)), lambda: lay_apply(lines0, surf, h, hn))
    os.makedirs(out, exist_ok=True)
    G = dict(nodes_considered=int(on.sum()), nodes_lowered=int((hn < h - 0.05).sum()),
             lowered_mm_p50_p90_max=np.round(np.percentile((h - hn)[hn < h - 0.05], [50, 90, 100]), 1).tolist())
    G['cuts_before'] = part_cuts(lines0, grp, surf, F, os.path.join(out, 'cuts-before.png'), 'Before: the zigzag lines')
    G['cuts_after'] = part_cuts(lines, grp, surf, F, os.path.join(out, 'cuts-after.png'), 'After: each node at the stack of the hair under it (+1 mm)')
    sp, c0 = SC.cached(cache, 'cover', (SC.arr_key(X, n), COVER_R_MM, COVER_OFF_MM, SC.fn_key(scalp_cover)), lambda: scalp_cover(lines0, hp, surf, F))
    COVER_OFF = COVER_OFF_MM
    G['note'] = 'cover within %g mm of the skin is unchanged by a lay that only lowers hair; within 2 mm below' % COVER_OFF
    Xa = np.concatenate(lines); Xb = X
    for nm, XX in (('before', Xb), ('after', Xa)):
        hh = -surf.depth(XX) / MM
        G['height_near_part_20_45mm_p50_p90_' + nm] = None
    ix = None
    sdf_f = glob_sdf(cache)
    if sdf_f is not None:
        P = np.concatenate([l[5:] for l in lines])
        ix = np.clip(((P - sdf_f['lo']) / sdf_f['voxel'] + 0.5).astype(int), 0, np.array(sdf_f['d'].shape) - 1)
        G['nodes_in_skin_past_root'] = int((sdf_f['d'][ix[:, 0], ix[:, 1], ix[:, 2]] < 0).sum())
    for k in [k for k in G if k.startswith('height_near')]:
        del G[k]
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    json.dump(G, open(os.path.join(out, 'lay.json'), 'w'), indent=1, default=float)
    np.savez_compressed(os.path.join(out, 'lay-lines.npz'), P=np.concatenate(lines).astype(np.float32), n=n, grp=grp, front=Z['front'], moved=Z['moved'])
    print(json.dumps(G, indent=1, default=float))


# --------------------------------------------------------------------------------------------- round 9: the lift transform
# John 2026-12-13: "What needs to change about the root lift make the proper transform from standard". The standard
# profile was accepted at the half-off-base level (profile-half_off_base.json: T = T_nat + r = 25.6 mm, a blow-dried
# set on a 19 mm round brush, Zoltan, eHair College lesson 5), and its heights are lambda x T of the full groom
# (standard_profile.stage_stack). The pullback (low_pony.py) already moves the pulled-back hair to the natural level
# ("brushed flat, off base") and re-stacks it on its new courses. The front locks did not get that transform: they kept
# the standard's set lift and its full-groom stack, so with the fringe swept away from the part they stood 5 to 14 mm
# over nothing. The transform here is the same one, for the front locks: their courses as they now lie (the lines laid on
# the skin), every head course in the stack (front locks and pulled-back hair), standard_profile.stage_stack at the
# natural level (T = lambda x the hair passing there, rising from the root at the follicle's exit angle on
# h = T(1 - (1 - s/L)^2), L = 2T / tan(exit)). Only the front locks take the new heights; past the head they keep their
# hang, moved by the change at the head's edge, eased out over RELIFT_JOIN_MM.
RELIFT_LEVEL = 'natural'    # low_pony.py's level for this style (off base: no set)
RELIFT_OFF_MM = 30.0        # a node is on the head while it lies within this of the skin and the skin faces up (z > 0.25)
RELIFT_SMOOTH = 1.5         # TOOL: Gaussian sigma in nodes (3.75 mm), well under the 45 mm bending length
RELIFT_NZ = 0.25            # standard_profile.LIFT_ZONE_NZ[0]: the top section; below it the hair hangs beside the face
RELIFT_NEAR_MM = 25.0       # TOOL: the stack is counted within 2.5 R_MM (15 mm) of a node; 25 mm keeps every course that can count
RELIFT_JOIN_MM = 20.0       # DRAFT: the hang below the head follows the head's change, eased out over this


def relift_courses(lines, surf, F):
    """Per guide, its head part as a standard-profile course: the line laid on the skin along the skull's radius, the
    skin normals, the arc (mm), the root's exit angle, and the node count on the head."""
    from scipy.spatial import cKDTree
    kd = cKDTree(F['P'])
    M, nh = [], []
    for l in lines:
        h = -surf.depth(l) / MM
        nz = surf.normals(SF.unit(l - SF.CENTRE))[:, 2]
        on = (h < RELIFT_OFF_MM) & (l[:, 2] > 0.25) & (nz > RELIFT_NZ)
        k = int(np.argmin(on)) if not on.all() else len(l)
        k = max(k, 2)
        U = SF.unit(l[:k] - SF.CENTRE)
        # (the skin's radius is read from the nearest scalp points: smoothed along the course over two segments, so its
        # sub-mm bumps and the finite-difference normals do not come back as wiggles in the hair)
        from scipy.ndimage import gaussian_filter1d
        C = gaussian_filter1d(surf.point(U), 2.0, axis=0, mode='nearest'); C[0] = l[0]
        N = SF.unit(gaussian_filter1d(surf.normals(U), 2.0, axis=0, mode='nearest'))
        sarc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))] / MM
        ex = float(F['exit_deg'][kd.query(l[0])[1]])
        M.append(dict(course=C, course_n=N, s=sarc, w=np.zeros(k), shape_s=np.zeros(k), exit=ex))
        nh.append(k)
    return M, np.array(nh)


def relift_apply(lines, M, nh, Xs, front):
    out = []
    for i, l in enumerate(lines):
        if not front[i]:
            out.append(l); continue
        k = nh[i]; Y = l.copy(); Y[:k] = Xs[i]
        if k < len(l):
            d = Xs[i][-1] - l[k - 1]
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l[k - 1:], axis=0), axis=1))][1:] / MM
            Y[k:] = l[k:] + d[None, :] * BF_sm(RELIFT_JOIN_MM, 0.0, s)[:, None]
        out.append(Y)
    return out


def relift_stage(zig_dir, out, cache, quick):
    import pony_hang as PH
    import standard_profile as SP
    t0 = time.time()
    Z = np.load(os.path.join(zig_dir, 'zig-lines.npz'))
    X, n, grp, front = Z['P'].astype(float), Z['n'], Z['grp'], Z['front']
    st = np.r_[0, np.cumsum(n)]
    lines0 = [X[st[i]:st[i + 1]] for i in range(len(n))]
    surf = SF.Surface(SF.load_head(SF_HEAD))
    F = SC.cached(cache, 'scalp-field', (os.path.getsize(SF_HEAD), SC.module_key(SF)), lambda: SF.build(surf), keep=1)
    hp = PH.TOTAL_HAIRS / 2014.0
    M, nh = SC.cached(cache, 'relift-courses', (SC.arr_key(X, n), RELIFT_OFF_MM, SC.fn_key(relift_courses)), lambda: relift_courses(lines0, surf, F))
    # the stack the front locks lie in: every course that comes within RELIFT_NEAR_MM of a front lock's course, cut
    # where it leaves that neighbourhood (its arc still counts from its own root; the dense band at the tie is not
    # needed and its neighbour lists ran out of memory)
    from scipy.spatial import cKDTree
    fk = cKDTree(np.concatenate([M[i]['course'] for i in np.where(front)[0]]))
    Ms, idx = [], []
    for i, m in enumerate(M):
        near = fk.query(m['course'])[0] < RELIFT_NEAR_MM * MM
        if front[i]:
            Ms.append(m); idx.append(i); continue
        if not near.any():
            continue
        k = len(near) - int(np.argmax(near[::-1]))
        Ms.append({kk: (v[:k] if isinstance(v, np.ndarray) and len(v) == len(near) else v) for kk, v in m.items()}); idx.append(i)
    Xs_, meta = SC.cached(cache, 'relift-stack', (SC.arr_key(*[m['course'] for m in Ms]), RELIFT_LEVEL, round(hp, 3), SC.src_key(__import__('inspect').getsource(SP.stage_stack)),
                                                 SP.ARC_SOFT_MM, SP.CLEAR_MM, SP.T_NAT_MM),
                         lambda: SP.stage_stack(SF_HEAD, None, Ms, RELIFT_LEVEL, hp))
    Xs = [None] * len(M)
    for j, i in enumerate(idx):
        Xs[i] = Xs_[j]
    G0 = dict(stack_guides=len(Ms), stack_nodes=int(sum(len(m['s']) for m in Ms)))
    lines = relift_apply(lines0, M, nh, Xs, front)
    # the new heights carry the skin's sub-mm bumps (its radius is read from a point cloud) as 20 to 60 degree wiggles
    # over 2.5 mm segments: each front lock is smoothed along its length (Gaussian over RELIFT_SMOOTH nodes, the root
    # held) and kept off the skin by the colliders' smooth distance field, twice (TOOL)
    from scipy.ndimage import gaussian_filter1d
    fi = np.where(front)[0]
    sdf_k = glob_sdf(cache)
    for _ in range(2):
        for i in fi:
            l = lines[i]; Y = gaussian_filter1d(l, RELIFT_SMOOTH, axis=0, mode='nearest')
            wr = BF_sm(0.0, 4.0, np.arange(len(l)))[:, None]      # (the root's rise on the profile's curve is kept)
            lines[i] = l + wr * (Y - l)
        if sdf_k is not None:
            lines = keep_out(lines, fi, sdf_k, iters=6)
    fair_rep = dict(smooth_nodes=RELIFT_SMOOTH, passes=2)
    os.makedirs(out, exist_ok=True)
    # gauges: height off the skin at 5 / 10 / 20 / 40 mm along the front locks on top (the profile's own gauge)
    def heights(L):
        r = {}
        for smm in (5, 10, 20, 40):
            hs = []
            for i in np.where(front)[0]:
                l = L[i]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))] / MM
                if s[-1] > smm:
                    p = np.array([np.interp(smm, s, l[:, c]) for c in range(3)])
                    if p[2] > 0.7:
                        hs.append(-surf.depth(p[None])[0] / MM)
            r['%d mm' % smm] = np.round(np.percentile(hs, [50, 90]), 1).tolist() if hs else None
        return r
    G = dict(G0, level=RELIFT_LEVEL, front_heights_on_top_p50_p90=dict(standard_kept=heights(lines0), transformed=heights(lines)))
    G['cuts_before'] = part_cuts(lines0, grp, surf, F, os.path.join(out, 'cuts-before.png'), 'Before: front locks with the standard\'s half-off-base lift')
    G['cuts_after'] = part_cuts(lines, grp, surf, F, os.path.join(out, 'cuts-after.png'), 'After: the standard\'s stack rule on the new courses, natural level')
    sdf_f = glob_sdf(cache)
    if sdf_f is not None:
        P = np.concatenate([l[5:] for l in lines])
        ix = np.clip(((P - sdf_f['lo']) / sdf_f['voxel'] + 0.5).astype(int), 0, np.array(sdf_f['d'].shape) - 1)
        G['nodes_in_skin_past_root'] = int((sdf_f['d'][ix[:, 0], ix[:, 1], ix[:, 2]] < 0).sum())
    kink = []
    for i in np.where(front)[0]:
        e = np.diff(lines[i], axis=0); ln = np.linalg.norm(e, axis=1)
        c = (e[1:] * e[:-1]).sum(1) / np.maximum(ln[1:] * ln[:-1], 1e-18); kink.append(np.degrees(np.arccos(np.clip(c, -1, 1))).max())
    G['fair'] = fair_rep
    G['front_turn_per_node_deg_p99_max'] = np.round(np.percentile(kink, [99, 100]), 1).tolist()
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    json.dump(G, open(os.path.join(out, 'relift.json'), 'w'), indent=1, default=float)
    np.savez_compressed(os.path.join(out, 'relift-lines.npz'), P=np.concatenate(lines).astype(np.float32), n=n, grp=grp, front=front, moved=Z['moved'])
    print(json.dumps(G, indent=1, default=float))


# --------------------------------------------------------------------------------------------- round 10: re-hang the locks
# John 2026-12-13: "Yes" to re-hanging the front locks from the transformed top. The relift left the hang below the top
# section where the old lift had hung it, a shelf at the temples (x 45 to 60 mm, z 185 in the 20 mm cut). The hang is
# solved again as round 5 solved it (clamped_rods: bending at the hair's 5 cm bending length, gravity, the hair's fill
# of space against itself and against the pulled-back hair; Goldstein, Warren & Ball 2012), started from the relift
# lines with the hang moved whole by the top's change (no fade, so no shelf in the start), the top section pinned to
# its new heights and the rest held by the same soft sweep (part_lift's set: 0.3 a pass until past the face's edge,
# gone over 45 mm, Iben et al. 2019).
def rehang_stage(relift_dir, headmesh, body, out, cache, quick):
    import pony_hang as PH
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solvers', 'hair'))
    import clamped_rods as CR
    import hang_rods as HR
    t0 = time.time()
    Z = np.load(os.path.join(relift_dir, 'relift-lines.npz'))
    X, n, grp, front = Z['P'].astype(float), Z['n'], Z['grp'], Z['front']
    st = np.r_[0, np.cumsum(n)]
    lines0 = [X[st[i]:st[i + 1]] for i in range(len(n))]
    surf = SF.Surface(SF.load_head(SF_HEAD))
    F = SC.cached(cache, 'scalp-field', (os.path.getsize(SF_HEAD), SC.module_key(SF)), lambda: SF.build(surf), keep=1)
    fi = np.where(front)[0]
    # the top section of each front lock (relift_courses' rule) and its hang moved whole by the top's change
    starts, ktop = [], []
    for i in fi:
        l = lines0[i]
        h = -surf.depth(l) / MM; nz = surf.normals(SF.unit(l - SF.CENTRE))[:, 2]
        on = (h < RELIFT_OFF_MM) & (l[:, 2] > 0.25) & (nz > RELIFT_NZ)
        k = int(np.argmin(on)) if not on.all() else len(l); k = max(k, 2)
        starts.append(l); ktop.append(k)
    meshes = PH.load_meshes(headmesh, body)
    PH.BOX = FRONT_BOX
    sdf = SC.cached(cache, 'front-sdf', (SC.arr_key(*[x for m in meshes for x in m]), PH.VOXEL_MM, FRONT_BOX, SC.fn_key(PH.stage_field)),
                    lambda: PH.stage_field(meshes), keep=1)
    seg = PH.SEG_MM * MM
    X0, nn = front_start(starts, seg, untwist=False)
    sty_t, W = sweep_hold(X0, nn, seg)
    for j, k in enumerate(ktop):
        arc_top = np.linalg.norm(np.diff(starts[j][:k], axis=0), axis=1).sum()
        W[j, :int(arc_top / seg) + 1] = 1.0                     # (the top section pinned at its new heights)
    hp = PH.TOTAL_HAIRS / 2014.0
    pulled = [lines0[i] for i in np.where(~front)[0]]
    under = PH.under_fill(pulled, hp)
    hairs = np.full(len(nn), hp)
    kw = dict(PH.HANG)
    key = (SC.arr_key(X0, nn, hairs, under[0][::7], W), sorted(kw.items()), PH.FILL_REST, CR.BEND_LEN_MM,
           SC.file_key(CR.__file__), SC.file_key(HR.__file__), float(sdf['d'].sum()), 'rehang')
    Xh, rep = SC.cached(cache, 'rehang', key, lambda: CR.solve(
        X0, nn, sdf, seg, hairs=hairs, under=under, passes=kw['passes'], gravity=kw['gravity'], bend_len=CR.BEND_LEN_MM * MM,
        clear=kw['clear_mm'] * MM, friction=kw['friction'], fill_rest=PH.FILL_REST, fill_voxel=kw['fill_voxel_mm'] * MM, mm=MM,
        styled=(sty_t, W)), keep=3)
    lines = list(lines0)
    for j, i in enumerate(fi):
        lines[i] = Xh[j, :nn[j]]
    os.makedirs(out, exist_ok=True)
    G = dict(solve={k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items() if not isinstance(v, (list, dict, np.ndarray))})
    roots = np.array([lines0[i][0] for i in fi])
    G['swaps_before'] = swaps([lines0[i] for i in fi], roots); G['swaps_after'] = swaps([lines[i] for i in fi], roots)
    G['cuts_before'] = part_cuts(lines0, grp, surf, F, os.path.join(out, 'cuts-before.png'), 'Before: the relift (top laid, old hang)')
    G['cuts_after'] = part_cuts(lines, grp, surf, F, os.path.join(out, 'cuts-after.png'), 'After: the front locks re-hung from the new top')
    P = np.concatenate([lines[i][5:] for i in fi])
    ix = np.clip(((P - sdf['lo']) / sdf['voxel'] + 0.5).astype(int), 0, np.array(sdf['d'].shape) - 1)
    G['front_nodes_in_skin_past_root'] = int((sdf['d'][ix[:, 0], ix[:, 1], ix[:, 2]] < 0).sum())
    R = []
    for i in fi:
        e = np.diff(lines[i], axis=0); ln = np.linalg.norm(e, axis=1)
        c = (e[1:] * e[:-1]).sum(1) / np.maximum(ln[1:] * ln[:-1], 1e-18); a = np.arccos(np.clip(c, -1, 1))
        R += list(0.5 * (ln[1:] + ln[:-1]) / np.maximum(a, 1e-9) / MM)
    G['front_bends_under_5mm'] = int((np.array(R) < 5).sum())
    from scipy.spatial import cKDTree
    for nm, L in (('before', lines0), ('after', lines)):
        tips = np.array([L[i][-1] for i in fi]); d = cKDTree(tips).query(tips, 2)[0][:, 1] / MM
        G['front_tip_gap_mm_p10_p50_' + nm] = np.round(np.percentile(d, [10, 50]), 2).tolist()
    eye = SF.landmarks(surf)['pupil'][2]
    G['tip_below_eye_mm'] = np.round(np.percentile((eye - np.array([lines[i][-1][2] for i in fi])) / MM, [10, 50, 90])).tolist()
    G['times'] = SC.report(); G['total_s'] = round(time.time() - t0, 1)
    json.dump(G, open(os.path.join(out, 'rehang.json'), 'w'), indent=1, default=float)
    np.savez_compressed(os.path.join(out, 'rehang-lines.npz'), P=np.concatenate(lines).astype(np.float32), n=np.array([len(l) for l in lines]),
                        grp=grp, front=front, moved=Z['moved'])
    print(json.dumps(G, indent=1, default=float))


def main():
    a = sys.argv[1:]
    head, groom, out = a[0], a[1], a[2]
    quick = '--quick' in a
    stage = a[a.index('--stage') + 1] if '--stage' in a else 'section'
    if stage == 'front':                   # REST_DIR TIE_SETTLED.npz OUT --stage front --headmesh H --body B
        return front_stage(a[0], a[1], a[a.index('--headmesh') + 1], a[a.index('--body') + 1], a[2],
                           a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'rehang':                  # RELIFT_DIR OUT --stage rehang --headmesh H --body B
        return rehang_stage(a[0], a[a.index('--headmesh') + 1], a[a.index('--body') + 1], a[1],
                            a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'relift':                  # ZIG_DIR OUT --stage relift (the standard's lift transformed: natural level, stack on the new courses)
        return relift_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'lay':                     # ZIG_DIR OUT --stage lay (heights from the stack under the hair)
        return lay_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'zig':                     # ENDS_DIR OUT --stage zig (the zigzag across the fringe's section line)
        return zig_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'ends':                    # FRONT_DIR TIE_SETTLED.npz OUT --stage ends --headmesh H --body B
        return ends_stage(a[0], a[1], a[a.index('--headmesh') + 1], a[a.index('--body') + 1], a[2],
                          a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'tail':                    # SETTLED.npz REST_DIR OUT --stage tail (draws the hung tail with the bangs)
        return tail_stage(a[0], a[1], a[2], quick)
    if stage == 'blend':                   # REHANG_DIR ZIG_DIR OUT --stage blend (band guides grown along the blended field)
        return blend_stage(a[0], a[1], a[2], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'overlay':                 # ROOTLIFT_DIR OUT --stage overlay (outer fringe locks laid back over the side seam)
        return overlay_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'fringecover':             # FULL.npz BASE.npz OUT --stage fringecover --groups G.npy (bangs over the ear, front view)
        return fringecover_stage(a[0], a[1], a[a.index('--groups') + 1], a[2], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache',
                                 None if '--full' in a else COVER_CUT_MM)   # round 40b: --full leaves the bangs at full length
    if stage == 'contour':                 # LINES.npz OUT --stage contour --groups G.npy (side over the ears, along the face)
        return contour_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick, a[a.index('--groups') + 1])
    if stage == 'chincut':                 # LINES.npz OUT --stage chincut (the side curtain cut at the chin)
        return chincut_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick,
                             a[a.index('--at') + 1] if '--at' in a else 'chin',
                             float(a[a.index('--inner-frac') + 1]) if '--inner-frac' in a else 0.0,
                             a[a.index('--inner-at') + 1] if '--inner-at' in a else 'face')
    if stage == 'release':                 # LINES.npz OUT --stage release (bridge locks released to hang with the grazing locks)
        return release_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'spread':                  # LINES.npz OUT --stage spread --cache C (fringe spread over the side section)
        return spread_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick,
                            a[a.index('--mass') + 1] if '--mass' in a else None)
    if stage == 'layertuck':               # LINES.npz OUT --stage layertuck --cache C (layer ends sunk into the hair beneath)
        return layertuck_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'layerend':                # LINES.npz OUT --stage layerend --cache C (layer ends staggered, turned into the flow)
        return layerend_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'silcut':                  # LINES.npz OUT --stage silcut (bridge locks cut to the head's outline)
        return silcut_stage(a[0], a[1], None, quick)
    if stage == 'frdeclump':               # LINES.npz OUT --stage frdeclump (the fringe spread to its root spacing)
        return frdeclump_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'blueend':                 # BRIDGE_DIR OUT --stage blueend (bridge locks end where they meet the pulled-back flow)
        return blueend_stage(a[0], a[1], None, quick)
    if stage == 'earcut':                  # BRIDGE_DIR OUT --stage earcut (fringe and bridge cut at the ear's lowest point)
        return earcut_stage(a[0], a[1], None, quick)
    if stage == 'bridge':                  # ROOTLIFT_DIR OUT --stage bridge (outer fringe locks laid diagonally over the side seam)
        return bridge_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'rootlift':                # REHANG_DIR OUT --stage rootlift (lift by the angle to the growth: tensioned elastica)
        return rootlift_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'rootsettle':              # ROOTTURN_DIR OUT --stage rootsettle --headmesh H --body B
        return rootsettle_stage(a[0], a[a.index('--headmesh') + 1], a[a.index('--body') + 1], a[1],
                                a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'rootturn':                # REHANG_DIR OUT --stage rootturn (pulled-back roots leave along their growth)
        return rootturn_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'layfwd':                  # REHANG_DIR OUT --stage layfwd (hair behind the section line laid forward over it)
        return layfwd_stage(a[0], a[1], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache', quick)
    if stage == 'unpart':                  # REST_DIR REST2_DIR TIE_SETTLED.npz OUT --stage unpart [--hung-rest OLD_REST_DIR]
        return unpart_stage(a[0], a[1], a[2], a[3], a[a.index('--cache') + 1] if '--cache' in a else '/tmp/lpb-cache',
                            a[a.index('--hung-rest') + 1] if '--hung-rest' in a else None)
    if stage == 'rest2':                   # HEAD SETTLED.npz STANDARD_GROOM.npz OUT --stage rest2 (the part faded at the fringe)
        out = a[3]
        cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(os.path.dirname(os.path.abspath(out)), 'cache-lpb')
        os.makedirs(out, exist_ok=True)
        return rest_stage(head, groom, a[2], out, cache, quick, pull=PULL_NOPART)
    if stage == 'rest':                    # HEAD SETTLED.npz STANDARD_GROOM.npz OUT --stage rest
        out = a[3]
        cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(os.path.dirname(os.path.abspath(out)), 'cache-lpb')
        os.makedirs(out, exist_ok=True)
        return rest_stage(head, groom, a[2], out, cache, quick)
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(os.path.dirname(os.path.abspath(out)), 'cache-lpb')
    os.makedirs(out, exist_ok=True)
    if stage == 'field2':
        return field_stage2(head, groom, out, cache, quick)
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
