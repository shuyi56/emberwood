"""h35 (John: "Add more parallel lines now to fill the head"): the long layered hair behind the curtain bangs, as guide
lines parallel to each other from the part to the nape, each cut to its layer from the photo.

    python3 blender/hair/curtain/layers.py HEADMESH BODY.npz REF.measure.json TRACED.json BANGS.npz OUT_DIR --cache DIR

BANGS.npz is nested.py's output (the bangs, part 0); it is copied through and the layers are added as part 1.

How a line is laid. Natural distribution (Pivot Point Fundamentals, Cosmetology, "distribution": hair combed from a
part falls away from it at 90 deg and then with gravity): from its root on the part row (x = PART_HALF_MM) it leaves
the part sideways, its direction the sum of a sideways pull that fades over SIDE_FADE_MM and gravity, projected onto
the hair's shell (SHELL_LAYER_MM, the bang's root lift; h38).
Where a straight fall no longer meets the shell the line has left the head: it hangs, bending into gravity, held off
the body by the long hair's clearance (guides.LAYER_MM). Lines next to each other on the part start the same way and
meet the same field, so they lie parallel and do not cross. Below the head they are hung as ropes (guides.hang).

Lengths: the photo's layers (ref-curtain.measure.json, refmeasure, in photo pixels on the chin-to-apex scale nested.py
uses): the face-frame flick (flick_l/flick_r, y 572 to 624), the shoulder flick (sflick, 772), tier1 (870), tier2
(993) and the hem (hem_l/hem_r, 1127); see tier_py for which line takes which.
"""
import json, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import guides as GD
import fill_lines as FL
SC = GD.SC
sys.modules['__main__'].Collider = GD.Collider
MM = GD.MM

ROOT_STEP_MM = 6.0      # roots along the part row: the bang triangle's own column spacing (nested.COL_MM)
SIDE_FADE_MM = 45.0     # the sideways pull from the part fades over this length. EXPERIMENTAL
STEP_MM = 2.0
# h38 (John: "Push the hairline in properly", "far too outside compared to the red"). The long hair lay on
# guides.shell_mm, the photo's volume (24 to 30 mm over the crown, 11 at the hairline), so it stood 30 mm over the red
# bang lines where they meet at the part. It now lies on the bang's own root lift, 9 mm (guides.BANG_LIFT_MM, the round
# brush's lift at the part), all over the head: inside the 8.3 mm measured for a lying layer over the back
# (ranger-foundations.md 5) plus a millimetre. The photo's crown volume is given up for this (John over the photo).
SHELL_LAYER_MM = 9.0
HAIRLINE_LOW = 0.55     # HH: below this the head's shell gives way to the body clearance (guides.SHELL_Z[0])


# h39 (John: "More lift"). Root lift as a blow-dry elevation (Pivot Point Fundamentals, as guides.py cites it): flat
# gives none, on-base full volume (the photo's shell, guides.shell_mm: 11 mm at the hairline to 30 at the crown), half
# off-base medium. The lift is now the medium one, halfway between the flat 9 mm and the photo's full shell at each
# height: 10 mm at the hairline, 16.5 at the vertex, 19.5 over the crown. SOURCED rule, halfway STYLE.
def shell_mm(z):
    z = np.asarray(z, float)
    return 0.5 * (SHELL_LAYER_MM + np.maximum(GD.shell_mm(z), SHELL_LAYER_MM))
# the photo's layer ends (photo y px) against where the root sits along the part, from the bang's apex (0) to the
# nape (1). The y values are REF; their order front to back is EXPERIMENTAL.
# Front section (read on the photo's front view, from the silhouette inward): the face-frame flick at the cheek (flick_*,
# y 572 to 624) right behind the bang, then the hair in front of the shoulders, shortest at the outside (the shoulder
# flick, sflick 772, the widest) and longest inside by the neck (hem 1127), tiers 870 and 993 between. guides.long_guides
# lays the face-side roots inside by the neck and the crown-side ones out to the shoulder's edge, so the lengths run
# from the hem behind the face frame to the shoulder flick at the ear line. Back section (not in the photo): the crown
# at tier2, the nape at the hem, longest at the back (long layers). Positions REF; the order EXPERIMENTAL.
FRAME_LINES, FRAME_PY = 2, 598.0


def tier_py(kind, n):
    if kind == 'front':
        rest = np.interp(np.linspace(0, 1, max(n - FRAME_LINES, 1)), [0, 0.35, 0.7, 1], [1127.0, 993.0, 870.0, 772.0])
        return list(np.r_[np.full(min(FRAME_LINES, n), FRAME_PY), rest][:n])
    return list(np.linspace(993.0, 1127.0, n))


# h40 (John: "your lifts are not curves they are just lines", "Preserve the same curve as the bangs"). Section cuts on
# h39: the long lines left the scalp straight (back 56 deg for 12 to 20 mm, front 90 deg for 10 mm) and met the hair's
# surface at a corner of 44 to 75 deg; the bangs turn 9 deg at most per point. The root is now the bangs' own lift
# (john_lines.build_line as nested.py calls it): one cubic (guides.lift_arc, G1 at both ends) out of the scalp at
# EXIT_DEG leaning the way the line goes, over, and onto the line LIFT_EASE_MM along it in the line's direction there.
EXIT_DEG, LIFT_EASE_MM = 60.0, 18.0          # john_lines.EXIT_DEG, nested.EASE_MM


def root_arc(r0, n0, F):
    """F: the line on the hair's surface (the root not in it). Returns the line with the bangs' lift arc from r0."""
    F = GD.resample(np.asarray(F), 2 * MM)
    if len(F) < 6:
        return np.r_[[r0], F]
    sF = np.r_[0, np.cumsum(np.linalg.norm(np.diff(F, axis=0), axis=1))]
    k = int(np.clip(np.searchsorted(sF, LIFT_EASE_MM * MM), 2, len(F) - 2))
    tl = F[k + 1] - F[k - 1]; tl /= np.linalg.norm(tl)
    e = GD.tilt(n0, F[k] - r0, EXIT_DEG)
    return GD.resample(np.r_[GD.lift_arc(r0, e, F[k], tl, 24), F[k + 1:]], 2 * MM)


def part_row(col, tr, sd):
    """The scalp along x = sd * PART_HALF_MM from the forehead over the top to the nape, with arc length from the
    hairline (mm)."""
    th = np.radians(np.linspace(-10, 250, 1400))
    D = np.stack([np.zeros_like(th), -np.cos(th), np.sin(th)], 1); S = col.surface(D)
    for _ in range(3):
        D = S - GD.HC; D[:, 0] = sd * FL.PART_HALF_MM * MM; S = col.surface(D)
    S[:, 0] = sd * FL.PART_HALF_MM * MM
    # drop the radius map's dropouts at the pole (points that fall back to the head's centre)
    r = np.linalg.norm(S - GD.HC, axis=1); S = S[r > 0.7 * np.median(r)]
    for _ in range(3):
        mid = np.r_[S[:1], 0.5 * (S[:-2] + S[2:]), S[-1:]]
        S = S[np.linalg.norm(S - mid, axis=1) < 5 * MM]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))]
    s0 = np.interp(tr, S[:300, 2], s[:300])
    return S, (s - s0) / MM


def nape_s(roots, S, s_mm):
    """Arc length of the nape hairline on the part row: the lowest scalp root near the midline at the back."""
    back = roots[(np.abs(roots[:, 0]) < 0.03) & (roots[:, 1] > 0.05)]
    zn = back[:, 2].min()
    k = np.where((S[:, 1] > 0) & (S[:, 2] <= zn))[0]
    return s_mm[k[0]] if len(k) else s_mm[-1]


# h44 (John: "One more seam remains fix it", the back view circled down the centre). Measured on h43's built hair, back
# view: 0 hairs per 2 mm column across x -17 to +17 mm from z 80 down (the neck and back), 300 piled at x +-20, and 3 to
# 5 against 100 over the back of the head. Cause: the part ran from the forehead to the nape and every back line was
# combed sideways off it, so each left the head at least 15 mm off the centre (x 20 at z 0 for all the nape lines).
# A worn part ends at the crown; behind it the hair falls from the crown with gravity (natural fall: "gravity
# determines where the hair settles", Pivot Point's 0 deg). The crown is taken where the scalp turns from the top
# plane to the back plane (the vertex transition point of hair-restoration planning, Beehner: the scalp's normal 45 deg
# back from vertical; the whorl lies there). The sideways pull now fades to nothing across the crown over
# CROWN_FAN_MM (the lines fan from sideways to straight down, as hair does round the whorl). Fan width EXPERIMENTAL.
CROWN_TILT_DEG, CROWN_FAN_MM = 45.0, 50.0


def crown_s(S, s_mm):
    """Arc length (mm) on the part row where the row's tangent dips CROWN_TILT_DEG below horizontal, behind the top."""
    k = np.arange(5, len(S) - 5)
    t = S[k + 5] - S[k - 5]; tilt = np.degrees(np.arctan2(-t[:, 2], t[:, 1]))
    ok = np.where((S[k, 1] > 0) & (tilt >= CROWN_TILT_DEG) & (tilt < 120))[0]
    return float(s_mm[k[ok[0]]])


# h71 (John: "Add the inner layer to the hair as well, research how to get a proper inner layer"). Section cuts of h70
# at the jaw and neck (z 60 to -20 mm): the back mass's inside face stood 15 to 25 mm behind the back of the neck and
# the sides were single sheets with a hollow between them, so from the front the neck showed through where both
# references (curtain.jpg, layered2.png) show a dark mass of hair beside and behind it. Cause: every back line, the
# nape's too, was laid on the full lifted shell (shell_mm, 9 to 19 mm) and hung 10 mm off the skin, so the hair rooted
# lowest stood as far out as the hair from the crown. Real hair stacks by root order: a hair lies on the hair rooted
# below it along its way down, so its height over the scalp at a point is the hair rooted between its root and that
# point: zero at its own root, the whole stack only for the crown's hair (layered and interior/"invisible" layers are
# the under hair that supports the top as scaffolding: Stylist, invisible layers; the nape and interior sections of
# salon sectioning, Pivot Point). With an even root density along the fall that is the share s / (a0 + s) of the
# stack (s the line's own way from its root, a0 the scalp's arc from the crown to its root). STACK_MIN_MM: a hair's
# own lying gap. Rule SOURCED (stacking by root order); the even-density share is the model's simplification.
STACK_MIN_MM = 1.5


def stack_frac(s, a0):
    """The share of the full stack under a line at arc length s (mm) from its root, a0 (mm) below the crown."""
    return np.clip(np.asarray(s, float) / (np.asarray(a0, float) + np.asarray(s, float) + 1e-9), 0, 1)


def crown_arc(r0, cpt):
    """a0: the scalp's arc (mm) from the crown point cpt down to r0 (0 at or above the crown)."""
    u, v = r0 - GD.HC, cpt - GD.HC
    if r0[2] >= cpt[2] or r0[1] <= 0:
        return 0.0
    ang = np.arccos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))
    return float(ang * np.linalg.norm(u) / MM)


def lay(col, r0, n0, sd, cf=1.0, a0=0.0):
    """The line on the head: from the root, sideways off the part and down with gravity on the hair's shell, until a
    straight fall no longer meets the shell (it leaves the head there). Returns the points on the head. cf scales the
    sideways pull (1 on the part, 0 behind the crown)."""
    lat = np.array([sd, 0.0, 0.0]) * cf; down = np.array([0.0, 0.0, -1.0])
    sl = [0.0]
    gap = lambda p: max(shell_mm(p[2]) * float(stack_frac(sl[0], a0)), STACK_MIN_MM) * MM if a0 > 0 else shell_mm(p[2]) * MM
    d0 = lat + (1 - cf) * np.array([0.0, 0.7, -0.7]); d0 = d0 - n0 * (d0 @ n0); d0 /= np.linalg.norm(d0)
    P = [r0, r0 + n0 * 0.6 * gap(r0) + d0 * 0.4 * gap(r0)]
    s, d = 0.0, d0
    for _ in range(400):
        p = P[-1]; D = p - GD.HC; nr = D / np.linalg.norm(D)
        w = np.exp(-s / (SIDE_FADE_MM * MM))
        g = w * lat + down
        g -= nr * (g @ nr)
        if np.linalg.norm(g) < 1e-6: g = d
        d = 0.6 * d + 0.4 * g / np.linalg.norm(g); d /= np.linalg.norm(d)
        q = p + d * STEP_MM * MM
        Rh, r = col.head_r(q - GD.HC)
        if r < Rh + gap(q):
            q = GD.HC + (q - GD.HC) / r * (Rh + gap(q))            # rests on the shell
        s += np.linalg.norm(q - p); P.append(q); sl[0] = s / MM
        f = q + down * 6 * MM; Rf, rf = col.head_r(f - GD.HC)
        if rf >= Rf + gap(f) and q[2] < GD.HC[2] and s > 1.5 * LIFT_EASE_MM * MM:      # h40: room for the lift arc first
            break                                               # a straight fall from here misses the head: it leaves
    return root_arc(r0, n0, np.array(P[2:]))


def hang(Pinit, held, col, clear, it=2500, bias=None, flare=None, mu=0.0, sfrac=None):
    """guides.hang (inextensible ropes under gravity, pushed out of head and body, on the lifted shell over the head),
    with the held points given per rope: the line laid on the head stays as laid, only the fall below it hangs.
    2500 passes: at guides.hang's 400 a 90-node rope was still swinging (end 157 mm behind its rest; settled by 2000)."""
    P = Pinit.copy(); Pp = P.copy()
    g = np.array([0, 0, -1.0]) * 2e-4
    L = np.linalg.norm(np.diff(Pinit, axis=1), axis=2)
    free = (~held).astype(float)[..., None]
    for _ in range(it):
        V = (P - Pp) * 0.96; Pp = P.copy()
        acc = g[None, None] + (bias[:, None] * 2e-4 if bias is not None else 0)
        P += (V + acc) * free
        for _ in range(4):
            d = P[:, 1:] - P[:, :-1]; l = np.linalg.norm(d, axis=2) + 1e-12
            corr = d * (0.5 * (l - L) / l)[..., None]
            fa = free[:, :-1]; fb = free[:, 1:]; tot = np.maximum(fa + fb, 1e-9)
            P[:, :-1] += corr * 2 * fa / tot
            P[:, 1:] -= corr * 2 * fb / tot
        c = clear if flare is None else clear + flare[:, None] * GD.bump(P[..., 2])
        sh = shell_mm(P[..., 2]) * MM if sfrac is None else np.maximum(shell_mm(P[..., 2]) * sfrac, STACK_MIN_MM) * MM
        c = np.maximum(c, sh * (P[..., 2] > HAIRLINE_LOW))
        Q = col.push(P, c)
        if mu > 0:                                       # Coulomb friction at contact, position-based (h62): the
            dn = Q - P; n = np.linalg.norm(dn, axis=-1)  # slide since the last pass is held while it is under mu
            hit = n > 1e-9                               # times the push out of the surface
            if hit.any():
                nv = dn[hit] / n[hit][:, None]
                dt = Q[hit] - Pp[hit]; dt = dt - (dt * nv).sum(-1, keepdims=True) * nv
                k = np.clip(mu * n[hit] / (np.linalg.norm(dt, axis=-1) + 1e-12), 0, 1)
                Q[hit] -= dt * k[:, None]
        P = np.where(held[..., None], Pinit, Q)
    return P


# Dry hair's static friction is about 0.2 to 0.4 (Robbins, Chemical and Physical Behavior of Human Hair, ch. 9: hair on
# hair, with and against the cuticle); against skin and cloth taken at the top of that range. EXPERIMENTAL.
HAIR_MU = 0.4


def ropes(col, heads, roots, zend, kind, natural=False, a0=None):
    """guides.long_guides' start ropes from where each line leaves the head: the front hair in front of the shoulder,
    spread from the neck (face side) to the shoulder's edge (crown side) (REF: the photo's front hair lies from hem x
    0.20 H by the neck out to sflick 0.71 H), the back hair down the back; then hung, cut to its layer and flicked."""
    n = len(heads)
    sd = np.sign([h[-1][0] for h in heads])
    u_init = np.linspace(0, 1, n) if n > 1 else np.zeros(1)
    G, held = [], []
    for i, H in enumerate(heads):
        H = GD.resample(H); lv = H[-1]
        if kind == 'back':
            xs = np.clip(lv[0] * (1.0 if natural else 1.3), -0.55, 0.55)     # h66: a natural fall starts plumb
            cps = [lv, np.array([lv[0] * 1.15, max(lv[1], 0.0) + 0.12, 0.45]), np.array([xs, 0.30, -0.35]), np.array([xs, 0.30, zend[i] - 0.4])]
        else:
            xs = 0.24 + 0.40 * u_init[i]
            cps = [lv, np.array([sd[i] * max(abs(lv[0]) + 0.06, 0.43), min(lv[1], 0.0) - 0.05, 0.40]), np.array([sd[i] * xs, -0.36, -0.30]),
                   np.array([sd[i] * xs, -0.46, zend[i] - 0.4])]
        T = GD.resample(GD.catmull(cps, 16))
        C = np.r_[H, T[1:]]; G.append(C); held.append(len(H))
    N = max(len(c) for c in G)
    P = np.stack([np.r_[c, c[-1] + np.outer(np.arange(1, N - len(c) + 1) * GD.SEG, [0, 0, -1])] for c in G])
    Hm = np.zeros(P.shape[:2], bool)
    for i, k in enumerate(held): Hm[i, :k] = True
    clear = np.full(P.shape[:2], BODY_CLEAR_MM * MM)             # h38: as the front lines (was LAYER_MM's 16 mm)
    sfrac = None
    if a0 is not None:                                   # h71: stacked by root order, off the head and off the body
        sP = np.c_[np.zeros(n), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), axis=1)] / MM
        sfrac = stack_frac(sP, np.asarray(a0)[:, None])
        clear = np.maximum(BODY_CLEAR_MM * sfrac, STACK_MIN_MM) * MM
    if kind == 'back':
        bias = np.c_[np.zeros(n), np.full(n, 0.04), np.zeros(n)]; flare = None
    else:
        bias = np.c_[np.zeros(n), np.full(n, -0.06), np.zeros(n)]; flare = np.full(n, GD.FLARE_EXTRA)
    if natural:                                          # h47: gravity and contact only
        bias = None; flare = None
    # h66 (John, h65's back view: "Outer most locks are falling out"). The outer back lines (rooted just behind the
    # ear, above it) ran in a straight line from the head out past the arm (x 160 to 194 mm at z -65 to -170): their
    # starting lay went out 1.3 times the head's width, through the shoulder, and the push threw them to the arm's
    # outside; and a frictionless rope that does land on the trapezius slides down its 22 to 28 deg slope (measured on
    # the collider: top z -84 at x 75 to -124 at x 165) and off the shoulder's edge. So a natural fall starts plumb,
    # resolves contact the shortest way out of the body (up, on the shoulder's top: guides.Collider.push), and holds
    # there with hair's friction (HAIR_MU, Robbins ch. 9).
    P = hang(P, Hm, col, clear, bias=bias, flare=flare, mu=HAIR_MU if natural and kind == 'back' else 0.0, sfrac=sfrac)
    out = []
    for i in range(n):
        C = P[i]
        below = np.where(C[:, 2] < zend[i])[0]; below = below[below > held[i]]
        C = C[:below[0] + 1] if len(below) else C
        nf = max(int(GD.TIP_LEN / GD.SEG), 3)          # guides.long_guides' flick: the end out and up (round brush). STYLE
        if len(C) > nf + 4 and not natural:
            o = np.array([C[-1, 0], C[-1, 1] - (0.05 if kind == 'back' else 0.0), 0.0]); o /= np.linalg.norm(o) + 1e-9
            w = np.linspace(0, 1, nf) ** 2
            C = C.copy(); C[-nf:] += (w[:, None] * (o[None] * 0.9 + np.array([0, 0, 0.5]))) * GD.TIP_LEN * 0.55
        out.append(C)
    return out


# ---- h36 (John: "Keep following the red lines then change, bend inwards like the reference picture") -----------------
# The front section is no longer hung: its lines are drawn in the photo's front view and laid on head and body, as the
# bangs are. Traced on curtain.jpg (photo px, the picture's right side, the bangs' master side; mirrored for the other):
# A, the line right behind the bang: the bang's own traced edge (traced_lines_g09 'right', to its point 50, before its
#    flick) moved OUT_PX outside it, then on down past the jaw and turning in to the first layer's tip (tier1, 390 870);
# B, the hair's outline: over the top from hair_top, out to the cheek (hair_out_r 607 520), in a little at the neck,
#    out to the shoulder (sflick_r 695 772) and turning in to the hem (hem_r 458 1123).
# The lines between are A and B blended at equal fractions of their length (nested.blend), so each one follows the
# bang's sweep at the top and bends in at the bottom, the tips stepping from tier1 through tier2 (440 993) to the hem.
# Landmarks REF (refmeasure); the points between them are read off the photo by eye: EXPERIMENTAL.
OUT_PX = 8.0
A_TAIL = [(500, 545), (512, 590), (518, 640), (516, 700), (505, 760), (480, 815), (440, 852), (392, 872)]
B_PX = [(366, 196), (420, 200), (480, 215), (530, 255), (565, 310), (590, 370), (605, 440), (612, 520), (608, 590), (604, 650),
        (625, 715), (660, 770), (685, 820), (680, 890), (655, 960), (610, 1030), (550, 1085), (500, 1112), (458, 1123)]
FRONT_STEP_MM = 3.0     # front roots along the part (h41, John: "closer together"; was 4). EXPERIMENTAL
# h41 (John: "fill the gap between the bangs and hair"). Section cuts on h40: at the brow and temple (z 140 to 160 mm)
# the bang's outer line stands 20 mm and more off the skin (the round brush's lift) while the first long line lay on
# the long hair's 10 mm shell, 10 to 12 mm from the red: the skin showed between them. The lines next to the bang now
# take the bang's own lift and hand it down to the long hair's shell over BANG_BLEND_MM of lines (smoothstep), so the
# two sections meet without a step.
BANG_BLEND_MM = 25.0    # EXPERIMENTAL
HANG_R_MM = 150.0       # the fall between head, shoulder and chest spans hollows as a taut line: bridge_depth's radius. EXPERIMENTAL
BODY_CLEAR_MM = 10.0    # off the skin below the head's shell: inside guides.LAYER_MM (5 to 16)


# h38 (John: "You drew the lines far too outside compared to the red", "Push the hairline in properly"). h36 blended
# from just outside the bang to the photo's outline, 87 mm outside the bang's edge at eye level, so the lines left the
# red ones at once. Now they are parallel copies of the bang's outer line, FRONT_GAP_MM apart (nested.STEP_MM, the
# spacing of the bang's own lines): the family's outer line is that copy STEP * (n - 1) out, squeezed to half the step
# at the part (the head's top leaves 33 mm between the bang's top and the shell's, against 64 mm for full steps) and to
# full by TOP_EASE_PX down. Below the jaw the outer line still joins the photo's outline (shoulder flick, hem), so the
# lines still bend in. This sits inside the photo's outline above the jaw (John's call over the photo; the gap is
# reported with the build).
FRONT_GAP_MM, TOP_EASE_PX, PX_PER_MM = 4.0, 150.0, 461.0 / 265.0


def offset(A, d):
    t = np.gradient(A, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[t[:, 1], -t[:, 0]]
    if nrm[len(A) // 3, 0] < 0: nrm = -nrm
    from scipy.ndimage import gaussian_filter1d as gf
    nrm = np.c_[gf(nrm[:, 0], 6, mode='nearest'), gf(nrm[:, 1], 6, mode='nearest')]; nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    return A + nrm * d[:, None]


def front_family(master_px, n, to_hh, sil_z, sil_x):
    """In HH, the picture's right side (x > 0). Inner line A: just outside the bang's edge, then down and in to tier1.
    Outer line B (h38): the head's own front outline on the 9 mm shell over the top and down to its widest point,
    straight down from there (hanging hair does not follow the jaw in), then out to the photo's shoulder flick and in
    to the hem. Lines between: A and B blended at equal fractions of their length."""
    M = np.array(master_px[:51], float)
    t = np.gradient(M, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[t[:, 1], -t[:, 0]]                      # photo y is down: this is to the line's outside (right and up)
    if nrm[len(M) // 2, 0] < 0: nrm = -nrm
    w = np.minimum(np.arange(len(M)) / 6.0, 1)[:, None]
    A = to_hh(np.r_[M + nrm * OUT_PX * w, np.array(A_TAIL, float)])
    A = FL.arc(GD.catmull(np.c_[A, np.zeros(len(A))], 8)[:, :2], 500)
    hx = np.maximum.accumulate(sil_x[::-1])[::-1] + shell_mm(sil_z) * MM     # widest at or above each height
    ztop = sil_z[np.argmax(sil_x > 0)] if (sil_x > 0).any() else sil_z[-1]
    zs = np.linspace(sil_z.max() + shell_mm(sil_z.max()) * MM, GD.HC[2] - 0.45, 40)
    up = np.c_[np.interp(zs, sil_z, hx, left=hx[0], right=0.0), zs]
    up[0, 0] = 0.0
    low = to_hh(np.array([p for p in B_PX if p[1] >= 715], float))
    low = low[low[:, 1] < up[-1, 1] - 0.05]
    B = np.r_[up, low]
    B = FL.arc(GD.catmull(np.c_[B, np.zeros(len(B))], 8)[:, :2], 500)
    return [(1 - u) * A + u * B for u in np.linspace(0, 1, n)]


# h78 (John: "It completely ruined the hair rethink the problem", then "Rebuild front as one cut"). Diagnosis
# (diag/h78-diagnosis.png): the bang was a drawn, swept section and the face frame behind it a separate hung one. The
# face-frame lines followed the bang only over the head (TURN_MM), then dropped plumb where they left it (h47's ropes)
# and were binned into two tiers, so 194 of them ended in one pile at the bang's end (z 30 to 75, x 90 to 130 mm),
# heading down at about 60 deg below horizontal while the bang ends level: the 49 deg crossing and the pale tuft.
# Every fix from h72 to h77 moved that seam. In the salon the fringe and the face frame are one section: a triangle
# from the top of the head to the outer eye corners, combed forward and cut to one stationary guide at the nose tip,
# and the face frame behind it over-directed to the same guide, so each parting further from the guide keeps more
# length and the ends lie on one continuous line (Sam Villa, "How to create curtain bangs"; the 180 deg stationary-
# guide rule, h44). Measured on curtain.jpg (refmeasure landmarks): the bang's outer line ends level at (568, 529); the
# face frame behind it carries the same C-shaped sweep and flicks out at flick_r (641, 624), and the outermost frame
# layer at sflick_r (695, 772). So every front line now runs from the bang's own traced curve (just outside it) to the
# hair's outline, and ends on that one cut line, the end point running from the bang's end to sflick with its distance from the guide
# (root order along the part). Landmarks REF; the blend between the bang's line and the outline is EXPERIMENTAL.
FRAME_OUT_PX = [(366, 196), (420, 200), (480, 215), (530, 255), (565, 310), (590, 370), (605, 440), (612, 520),
                (608, 590), (604, 650), (625, 715), (660, 760), (695, 772)]    # B_PX to the shoulder flick, sflick_r REF


def frame_family(master_px, n, to_hh, sil_z, sil_x):
    """In HH, the picture's right side (x > 0): n lines from just outside the bang to the hair's outline. Line 0 is the
    bang's traced outer line OUT_PX outside it, to its end (568, 529); the last is the photo's outline over the head and
    the cheek, out to the shoulder flick (sflick_r). Between them, the two blended at equal fractions of their length,
    so every line has the bang's C-shaped sweep, lies outside the one before, and ends on the one cut line from the
    bang's end to the shoulder flick: the further back along the part, the longer (the stationary-guide order)."""
    M = np.array(master_px, float)
    t = np.gradient(M, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
    nrm = np.c_[t[:, 1], -t[:, 0]]
    if nrm[len(M) // 2, 0] < 0: nrm = -nrm
    w = np.minimum(np.arange(len(M)) / 6.0, 1)[:, None]
    A = to_hh(M + nrm * OUT_PX * w)
    A = FL.arc(GD.catmull(np.c_[A, np.zeros(len(A))], 8)[:, :2], 500)
    # round 2 tried the head's own outline here (front_family's B) to stop the outer lines standing 30 mm outside the
    # mass (a fin at y +20, x 135 to 150, z 140 to 20). The bang's end (x 115 mm at z 75) then lay outside the outer
    # line and every line pinched through x 85 between z 100 and 60, so it is back to the photo's outline.
    B = to_hh(np.array(FRAME_OUT_PX, float))
    B = FL.arc(GD.catmull(np.c_[B, np.zeros(len(B))], 8)[:, :2], 500)
    return [(1 - u) * A + u * B for u in np.linspace(0, 1, n)]


def depth_point(col, x, z, w_bang=0.0):
    """The point at front view (x, z) on the hair's surface seen from the front: the first point along the view ray
    that is at the hair's clearance off the head (its shell) or the body. None where the ray meets neither.
    w_bang: how much of the bang's own lift (john_lines GAP_MM, the round brush) this line takes (h41)."""
    import john_lines as JLb
    ys = np.linspace(-0.9, 0.35, 501)
    P = np.stack([np.full_like(ys, x), ys, np.full_like(ys, z)], 1)
    base = max(shell_mm(z), BODY_CLEAR_MM)
    c = (base + w_bang * max(np.interp(z, JLb.GAP_Z, JLb.GAP_MM) - base, 0.0)) * MM
    hit = np.linalg.norm(col.push(P, c) - P, axis=1) > 1e-9
    k = np.argmax(hit)
    return P[k - 1] if hit.any() and k > 0 else None


TURN_MM = (40.0, 110.0)      # where the bang's curve hands over to the photo's fall. EXPERIMENTAL


def lay_front(col, P2, r0, n0, red, w_bang=0.0):
    import john_lines as JLb
    pts = [depth_point(col, x, z, w_bang) for x, z in P2]
    ok = np.array([q is not None for q in pts]); i = np.arange(len(pts))
    y = np.interp(i, i[ok], [q[1] for q in pts if q is not None])            # past every outline: carried along the line
    F = np.c_[P2[:, 0], y, P2[:, 1]]
    F = JLb.bridge_depth(F, P2, R_mm=HANG_R_MM)
    g = shell_mm(r0[2]) * MM
    # h40: over the head the line is the bang's own outer line (the red one rooted at the bang's apex), turned back
    # round the head's side-to-side axis to this root: the same curve, lift and sweep as the bangs, parallel to them in
    # 3D. (The front-view family cannot say where along the part a line starts: every line began at the part's front,
    # and a root 60 mm behind swung forward to meet it.) From TURN_MM[0] to TURN_MM[1] along it, it eases onto the
    # family's line (the photo's fall past the cheek and the turn in to the chest).
    a0 = np.arctan2(red[0, 2] - GD.HC[2], -(red[0, 1] - GD.HC[1])); a1 = np.arctan2(r0[2] - GD.HC[2], -(r0[1] - GD.HC[1]))
    da = a1 - a0; c, sn = np.cos(da), np.sin(da)
    Rr = red - GD.HC; Rr = np.c_[Rr[:, 0], Rr[:, 1] * c + Rr[:, 2] * sn, -Rr[:, 1] * sn + Rr[:, 2] * c] + GD.HC
    Rr = GD.resample(Rr + (r0 - Rr[0]), 2 * MM)
    F = GD.resample(F, 2 * MM)
    k0, k1 = int(TURN_MM[0] / 2), int(TURN_MM[1] / 2)
    if len(Rr) > k1 + 2:
        km = (k0 + k1) // 2
        jf = int(np.argmin(np.linalg.norm(F[:len(F) // 2] - Rr[km], axis=1)))
        idx = np.arange(k0, k1); w = (idx - k0) / (k1 - k0); w = w * w * (3 - 2 * w)
        fi = np.clip(jf + (idx - km), 0, len(F) - 1)
        C = np.r_[Rr[:k0], (1 - w[:, None]) * Rr[idx] + w[:, None] * F[fi], F[fi[-1] + 1:]]
        C = GD.resample(C, 2 * MM)
    else:
        C = root_arc(r0, n0, F)
    sC = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    cl = np.minimum(sC / (15 * MM), 1) * BODY_CLEAR_MM * MM
    for _ in range(20):
        C[1:] = col.push(C[1:], cl[1:])
        for _ in range(2):
            C[3:-1] = 0.5 * C[3:-1] + 0.25 * (C[2:-2] + C[4:])
    return C


# h37: Interpolate Curves gives each hair the shape of its nearest guides, offset to its own root. With every guide
# rooted on the part, a hair rooted at the temple took the part line's 80 mm sweep out from its own root and stood
# 60 mm wide of the photo's outline at eye level (h37 first build, front view at the photo's scale). The hair under a
# line grows from the scalp the line passes over and lies along it from there on (the same comb), so each line gets
# under-guides: from the scalp point under every UNDER_STEP_MM of its way over the head, up to the line, then along it.
UNDER_STEP_MM = 12.0


def under_guides(col, tr, lines):
    out = []
    for C in lines:
        D = C - GD.HC; Rh, r = col.head_r(D)
        on = (r - Rh) < (shell_mm(C[:, 2]) + 4.0) * MM
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))] / MM
        last = -1e9
        for i in range(len(C) - 2):
            if not on[i] or s[i] < 10.0 or s[i] - last < UNDER_STEP_MM:
                continue
            if not on[i:].any() or C[i, 2] < GD.HC[2] - 0.35:
                break
            sp = col.surface(C[i] - GD.HC)
            if sp[2] < GD.hairline_z(GD.azimuth(sp), tr):
                continue
            nr = (sp - GD.HC) / np.linalg.norm(sp - GD.HC)
            out.append((root_arc(sp, nr, C[i:]), sp)); last = s[i]
    return out


# h42 (John: "Gaps there", the second gap beside the bangs; diagnosis first, rejection 549). In the built hair a strip
# 6 to 8 mm wide just outside each bang had no long hair at all from the part to eye level: no long guide was rooted
# along the bang section's edge (they root on the part), so Interpolate Curves moved each hair rooted beside the bang
# out by its root's offset from the part, 17 mm at z 170. Lines are now rooted along that edge, EDGE_OUT_MM outside the
# bang's own roots every EDGE_STEP_MM: each is the first long line (the bang's outer curve) moved to its root, the move
# fading to EDGE_KEEP of itself over EDGE_FADE_MM, so they leave the scalp beside the bang and lie along its edge.
EDGE_OUT_MM, EDGE_STEP_MM, EDGE_FADE_MM, EDGE_KEEP = 4.5, 4.0, 60.0, 0.3     # EXPERIMENTAL
# h43 (h42 measured): the edge lines lay along the first long line, 4-8 mm outside the bang guide at z 180, and the
# built hair kept a 5-6 mm bare strip between the bang's hair edge (x 41) and the long hair (x 47). Interpolate Curves
# gives each child its nearest guides' shape moved by its root offset (Blender manual, Interpolate Curves node), so
# the strip fills only if a guide lies in it. Each edge line now copies the nearest bang guide's own path (the same
# curve as the bang, as John asked at h40), its root offset shrinking to EDGE_HUG of itself over EDGE_HUG_MM, at the
# bang's own clearance less EDGE_TUCK_MM so it lies just under the bang's edge (stylists blend curtain bangs into the
# first face-framing layer, not beside it), and leaves the bang for the long line over the bang's last EDGE_LEAVE.
EDGE_HUG, EDGE_HUG_MM, EDGE_TUCK_MM, EDGE_LEAVE = 0.15, 20.0, 1.5, 0.4                # EXPERIMENTAL
# h72: the edge lines left the bang over its last 40%, from z 175 down, exactly where the slit beside the bang opened
# (diagnosis above behind_bangs). The face frame carries the fringe's sweep to its end (Sam Villa), so they now stay
# on the bang's path and depth to its end.
EDGE_LEAVE = 0.0


def edge_lines(col, roots, nrm, bang_roots, base, r_base, bang_g=None, bang_r=None):
    from scipy.spatial import cKDTree
    d, _ = cKDTree(bang_roots).query(roots)
    cand = np.where((d > EDGE_OUT_MM * MM - 1.5 * MM) & (d < EDGE_OUT_MM * MM + 1.5 * MM) & (roots[:, 1] < -0.1) &
                    (np.sign(roots[:, 0]) == np.sign(bang_roots[0, 0])) & (np.abs(roots[:, 0]) > 4 * MM))[0]
    cand = cand[np.argsort(-roots[cand, 2])]
    pick = []
    for i in cand:                                       # an even pick along the strip, EDGE_STEP_MM apart
        if all(np.linalg.norm(roots[i] - roots[j]) >= EDGE_STEP_MM * MM for j in pick):
            pick.append(i)
    base = GD.resample(base, 2 * MM)
    sb = np.r_[0, np.cumsum(np.linalg.norm(np.diff(base, axis=0), axis=1))] / MM
    w = np.clip(sb / EDGE_FADE_MM, 0, 1); w = 1 - (1 - EDGE_KEEP) * w * w * (3 - 2 * w)
    out = []
    btree = cKDTree(bang_r) if bang_g is not None else None
    for i in pick:
        e, ne = roots[i], nrm[i]
        C = base + (e - r_base)[None] * w[:, None]
        cb = None
        if btree is not None:                            # h43: the nearest bang guide's own curve
            gb = GD.resample(bang_g[btree.query(e)[1]], 2 * MM); rb = gb[0]
            s_b = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gb, axis=0), axis=1))]
            h = np.clip(s_b / (EDGE_HUG_MM * MM), 0, 1); h = 1 - (1 - EDGE_HUG) * h * h * (3 - 2 * h)
            Bc = gb + (e - rb)[None] * h[:, None]
            Rh, r = col.head_r(gb - GD.HC); cb = np.maximum(r - Rh - EDGE_TUCK_MM * MM, 1 * MM)
            n = min(len(Bc), len(C)); L = s_b[n - 1]
            t = np.clip((s_b[:n] - (1 - EDGE_LEAVE) * L) / max(EDGE_LEAVE * L, 1e-9), 0, 1) if EDGE_LEAVE > 0 else np.zeros(n)
            wb = 1 - t * t * (3 - 2 * t)
            tail = C[n:]
            if len(tail):                                # h72: past the bang's end, its offset eases off along the line
                st = np.cumsum(np.r_[0, np.linalg.norm(np.diff(tail, axis=0), axis=1)])
                off = (Bc[n - 1] - C[n - 1]) * wb[-1]
                tail = tail + off[None] * np.exp(-st / (BANG_CARRY_MM * MM))[:, None]
            C = np.r_[Bc[:n] * wb[:, None] + C[:n] * (1 - wb[:, None]), tail]
            cb = np.r_[cb[:n] * wb, np.zeros(len(C) - n)]; wb = np.r_[wb, np.zeros(len(C) - n)]
        C = root_arc(e, ne, C[4:])
        sC = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        cl = np.minimum(sC / (15 * MM), 1) * BODY_CLEAR_MM * MM
        if cb is not None:                               # the bang's clearance where the line follows the bang
            k = len(C) - len(cb)
            wq = np.r_[np.ones(k), wb] if k >= 0 else wb[-k:]; cq = np.r_[np.full(k, cb[0]), cb] if k >= 0 else cb[-k:]
            cl = np.minimum(cl, wq * cq + (1 - wq) * BODY_CLEAR_MM * MM)
        for _ in range(10):
            C[1:] = col.push(C[1:], cl[1:])
            C[3:-1] = 0.5 * C[3:-1] + 0.25 * (C[2:-2] + C[4:])
        out.append((C, e))
    return out


# h44 (John: "start research on a layered cut and begin working on building it"). The long-layered (increase-layered,
# 180 deg) cut, as the cosmetology texts give it (the four basic haircuts: blunt 0, graduated 45, uniform 90, long
# layers 180; hairfinder.com "How to layer long hair"; Sam Villa "Long layering and face framing"):
#   - a STATIONARY guide is cut at the top of the head; every other section is raised to vertical (180 deg) and brought
#     to it, and cut where the guide ends. Sections further from the guide travel further, so they keep more length:
#     shortest at the top, longer toward the outside;
#   - the perimeter (outside) length is kept: the layers show around it.
# So a hair rooted at r is cut at length |c - r|, c the guide's cut point straight above the apex at the guide's length
# L_top; and no line is made longer than the photo's perimeter (its present end). L_top is not the fringe's length
# here (hairfinder: "if your fringe is short you may want the top layers longer than the fringe"; the bangs are 180 to
# 257 mm, the photo's shortest long layer is far below them): it is read off the photo, the top hair ending at the
# shoulder flick (sflick, y 772, the photo's shortest layer behind the face frame; LAYER_TOP_PY). SOURCED rule, REF
# length. This replaces tier_py's by-eye order of which line takes which tier (EXPERIMENTAL until now).
LAYER_TOP_PY = 772.0
# h45 (John: "Build the layered cut"). The photo measured again for its layers (refmeasure landmarks, photo px; mm from
# the chin at 1.76 px per mm):
#   tier      ends at y    z mm    where / how the ends turn
#   cheek     572-624     +34     the widest outline (x 106 / 641): pointed locks flicked OUT and a little up
#   shoulder  772         -65     the outline's second step (x 41 / 695): flicked OUT and up
#   tier1     870        -121     in front of the shoulder: ends turned IN toward the neck
#   tier2     993        -191     turned IN
#   hem      1123-1131   -267     turned IN and under, meeting in a V at the centre
# So the cut has five separate tiers, not a continuous run of lengths, and the shortest long layer ends at the cheek,
# not the shoulder: that is the texts' own rule for the top guide ("usually set by the fringe if you have long bangs",
# hairfinder; the bangs are 180 to 257 mm). The 180 deg rule still says which root gets which length; each line's end
# is then taken to the nearest photo tier (layers are cut section by section, each section to one length, Sam Villa),
# never longer than the perimeter. LAYER_TOP_PY is 598 (the cheek flicks' mean). REF.
# The ends are finished as a round-brush blow-dry leaves them: the last stretch wraps the brush and keeps its arc. A
# large round brush for long hair is 43 to 53 mm across; the out-flicks take its radius (FLICK_R_MM 25) through
# FLICK_DEG; the in-turned tiers are a wider, shallower turn read off the photo (TURN_R_MM, TURN_DEG: EXPERIMENTAL).
LAYER_TOP_PY = 598.0
TIER_PY = [598.0, 772.0, 870.0, 993.0]            # above the hem; the first OUT_TIERS flick out, the rest turn in
OUT_TIERS = 2
FRONT_TIERS = 2
INNER_U, INNER_LOCK_Z_MM, INNER_R_MM, INNER_DEG = 0.35, [-84.0, -134.0, -175.0], 110.0, 40.0
# h56 (John, back to h54: "just move the inner locks slightly down"): each set of inner locks 20 mm lower (was -64,
# -114, -155). h55's rebuilt curves are set aside. John's direct value.
# h54 (John: "The locks need to drape down more, too horizontal"). h53's hooks turned toward 74 deg off vertical
# (nearly flat) and crossed the neck as a band. A lock hanging from the mass under its own weight stays steep: the
# reference's locks end 35 to 45 deg off vertical (layered2.png, the three inner locks each side, measured on their
# last 30 mm). Now each turns toward INNER_END_DEG off vertical on a wider arc (drop R sin a = 70 mm, reach
# R (1 - cos a) = 26 mm), so it hangs in rather than across. REF angle; radius EXPERIMENTAL.
INNER_END_DEG = 40.0
END_VAR_MM, END_R_MM, END_DEG = 35.0, (70.0, 130.0), (20.0, 45.0)
INNER_DROP_MM = 55.0
# h48 (John: "From this current settle build the inward curves now"). The settled (hung) lines stay as they are; only
# the ends of the three lower tiers turn in, each along one arc tangent to where it hangs. Measured on the photo
# (1.76 px per mm): tier1's end (A_TAIL 505,760 -> 392,872) turns from 24 to 67 deg off vertical over 74 mm (radius
# about 70 mm); a hem lock (620,1000 -> 458,1123) turns about 55 deg over 115 mm (radius about 115 mm). One arc for
# all: TURN_R_MM 90, TURN_DEG 60 (REF, the mean). The cheek and shoulder tiers stay straight (no out-flick asked).
FLICK_R_MM, FLICK_DEG, TURN_R_MM, TURN_DEG = 25.0, 0.0, 90.0, 60.0


def end_turn(col, C, u, R_mm, deg):
    """The last R * angle of the line re-laid as an arc of radius R turning toward direction u."""
    seg = float(np.median(np.linalg.norm(np.diff(C, axis=0), axis=1)))
    m = int(min(R_mm * MM * np.radians(deg) / seg, len(C) - 12))
    if m < 3:
        return C
    i0 = len(C) - 1 - m
    t = C[i0] - C[i0 - 2]; t /= np.linalg.norm(t)
    u = u / np.linalg.norm(u); dth = seg / (R_mm * MM); P = [C[i0]]
    for _ in range(m):
        ax = np.cross(t, u); na = np.linalg.norm(ax)
        if na > 1e-6 and np.arccos(np.clip(t @ u, -1, 1)) > dth:
            ax /= na
            t = t * np.cos(dth) + np.cross(ax, t) * np.sin(dth) + ax * (ax @ t) * (1 - np.cos(dth))
        P.append(P[-1] + t * seg)
    P = np.array(P)
    if P[-1, 1] < 0 and C[i0, 1] < 0:                    # h49: in front, clear the body forward only (a radial push
        for _ in range(60):                              # threw some turned ends outward, 78 deg corners)
            Q = col.push(P, 3 * MM); bad = np.linalg.norm(Q - P, axis=1) > 1e-5
            if not bad.any(): break
            P[bad, 1] -= 2 * MM
        y = P[:, 1]
        for _ in range(30):
            ys = y.copy(); ys[1:-1] = 0.5 * y[1:-1] + 0.25 * (y[:-2] + y[2:]); y = np.minimum(y, ys)
        y = y + np.linspace(1, 0, len(y)) ** 2 * (C[i0, 1] - y[0]); P[:, 1] = np.minimum(P[:, 1], y)
    else:
        P = col.push(P, 3 * MM)
    return np.r_[C[:i0], P]


# h46 (John: "Too much twist here", the hair in front of both shoulders circled). Measured on h45's lines (the 68 that
# lie in front of the chest at z -100): each runs BACK along the jaw and neck and then forward over the collarbone, y
# -77 at z 120, -28 at z 0, -72 at z -100 (a 50 mm dip toward the neck), so the sheet turns through 90 deg between the
# jaw and the collarbone and 99% of the strand pairs swap left/right order in the front view between z 60 and 20: the
# twist John sees. Cause: below the head the lines were laid on the neck's surface (its clearance), and hair does not
# follow a hollow under tension or gravity; it spans it (a hanging strand lies on the convex hull of what it rests on,
# as a draped cloth bridges between support points: Baraff & Witkin 1998 contact, the taut-string rule bridge_depth
# already uses above). So below the jaw each front line's depth is the front of its convex hull in the side view:
# y(z) never further back than the straight chord between the points it rests on.
def bridge_front(C, z0):
    """Front lines: below z0 (the jaw), replace y by the lower (forward) convex hull of the (z, y) side profile."""
    k = np.where(C[:, 2] < z0)[0]
    if len(k) < 6 or C[-1, 1] > 0 or np.any(np.diff(C[k[0]:, 2]) > 0.002):
        return C
    i0 = k[0]; Z = C[i0:, 2]; Y = C[i0:, 1]
    hull = [0]
    for j in range(1, len(Z)):                           # monotone chain on z descending, keep the forward (min y) side
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            yc = Y[a] + (Y[j] - Y[a]) * (Z[b] - Z[a]) / (Z[j] - Z[a] - 1e-12)     # the chord a-j at b's height
            if Y[b] >= yc:                                # b lies behind the chord: not on the forward hull
                hull.pop()
            else:
                break
        hull.append(j)
    hz, hy = Z[hull][::-1], Y[hull][::-1]
    Yh = np.minimum(Y, np.interp(Z, hz, hy))
    for _ in range(6):
        Yh[1:-1] = 0.5 * Yh[1:-1] + 0.25 * (Yh[:-2] + Yh[2:])
    C = C.copy(); C[i0:, 1] = np.minimum(Y, Yh)
    return C


# h46, the second half of the twist. Bridged, the lines no longer dip toward the neck, but in the front view every line
# that ends on the chest still sits in one 8 mm band at the jaw (x 82 to 90 mm at z 60; the lines lie on the head's
# outline plus shell, h38) and fans out to 69 to 187 mm on the chest 80 mm lower: the sheet turns from edge-on to
# face-on across the neck, and 99% of the line pairs swap sides between z 60 and z 20 (the face-side lines lie over the
# cheek, outside the ones from behind the ear, and end inside them). In the photo the hair beside the jaw is already
# a band 50 mm wide in front view (refmeasure: the inner edge A_TAIL x 518 px, the outline hair_out_r 607 px, 1.76 px
# per mm), so the fan opens from the ear down, not under the jaw. So each line that ends in front keeps the left-right
# place it has on the chest (its rank there) all the way up to the ear: at each height x = the band's inner edge plus
# rank times the band's width, the width opening from FAN_TOP_MM above the jaw to the chest's width (smoothstep). REF
# for the 50 mm at the jaw; the smoothstep EXPERIMENTAL.
FAN_Z_MM = (130.0, -60.0)          # the fan opens from ear height (HC is 136) to the chest, where the order is settled


def fan_front(G, col):
    zt, zc = FAN_Z_MM[0] * MM, FAN_Z_MM[1] * MM
    def x_at(C, z):
        k = np.where((C[:-1, 2] - z) * (C[1:, 2] - z) <= 0)[0]
        if not len(k): return None
        i = k[0]; t = (z - C[i, 2]) / (C[i + 1, 2] - C[i, 2] + 1e-12); return C[i] + t * (C[i + 1] - C[i])
    idx, xc = [], []
    for j, C in enumerate(G):
        p = x_at(C, zc); q = x_at(C, zt)
        if p is not None and q is not None and p[1] < 0:
            idx.append(j); xc.append(abs(p[0]))
    if len(idx) < 3:
        return G
    rank = np.argsort(np.argsort(xc)) / (len(idx) - 1.0)
    zs = np.linspace(zt, zc, 60)
    X = np.array([[abs(x_at(G[j], z)[0]) if x_at(G[j], z) is not None else np.nan for z in zs] for j in idx])
    inner = np.nanmin(X, 0); width = np.nanmax(X, 0) - inner
    t = np.clip((zt - zs) / (zt - zc), 0, 1); W = width[-1] * t * t * (3 - 2 * t)
    W = np.maximum(W, 0)
    G = list(G)
    for r, j in zip(rank, idx):
        C = G[j].copy(); sx = np.sign(C[np.argmin(np.abs(C[:, 2] - zc)), 0]) or 1.0
        tgt = np.interp(C[:, 2], zs[::-1], (inner + r * W)[::-1])
        w = np.clip((zt - C[:, 2]) / (30 * MM), 0, 1) * np.clip((C[:, 2] - (zc - 60 * MM)) / (60 * MM), 0, 1)
        w = w * w * (3 - 2 * w)
        C[:, 0] = sx * (np.abs(C[:, 0]) + w * (tgt - np.abs(C[:, 0])))
        G[j] = C
    return G


def layer_cut(col, G, R, apex, z_top, levels, ear_y, z_hem=-9.0, fwd=None, ufw=None):
    """Cut every line by the 180 deg rule, to the photo's tiers, and turn its end. L_top: the arc length of the line
    rooted nearest the apex down to z_top."""
    k = int(np.argmin([np.linalg.norm(r - apex) for r in R]))
    C = G[k]; sC = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    below = np.where(C[:, 2] < z_top)[0]
    L_top = float(sC[below[0]] if len(below) else sC[-1])
    c = apex + np.array([0, 0, L_top])
    # h45b: taking each line to the tier nearest its 180 deg length left the front with no hem at all and the lower
    # tiers only at the outline (built hair, tips: none below z -200 in front; the photo's front has all five). The
    # rule gives the ORDER (further from the guide = longer); the photo gives the tiers. So each section (front of the
    # ear line, behind it) is divided into equal steps of the distance to the guide, as a cut takes equal partings,
    # the nearest step cut to the cheek tier and the furthest left at the perimeter.
    dist = np.array([np.linalg.norm(c - r) for r in R]); front = np.array([r[1] < ear_y for r in R])
    tier_of = np.zeros(len(R), int); nt = len(levels) + 1
    fwd = np.zeros(len(R), bool) if fwd is None else fwd
    # h50: the front quadrants are the face frame only: the two short tiers (cheek, shoulder), in equal steps
    lo, hi = dist[front].min(), dist[front].max()
    tier_of[front] = np.minimum(((dist[front] - lo) / (hi - lo + 1e-9) * FRONT_TIERS).astype(int), FRONT_TIERS - 1)
    tier_of[front] = -1                                  # h78: the front section is cut by frame_family's one line
    # the back is not in the photo, so there the rule alone decides: each line to the tier nearest its 180 deg length,
    # which keeps the bulk at the perimeter (equal steps put 27% of all hair's ends at neck height and left the back's
    # hem stringy: h45b's tips)
    for i in np.where(~front)[0]:
        C = G[i]; sC = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        n = int(np.searchsorted(sC, dist[i])) + 1
        tier_of[i] = int(np.argmin(np.abs(np.array(levels) - C[n - 1, 2]))) if n < len(C) else nt - 1
    if fwd.any():                                        # the forward (inner back) layer: the long tiers, lowest roots longest
        lo, hi = dist[fwd].min(), dist[fwd].max()
        q = np.argsort(np.argsort(dist[fwd])) / max(fwd.sum() - 1.0, 1.0)
        tier_of[fwd] = np.where(q < FWD_SHARE[0], nt - 3, np.where(q < FWD_SHARE[1], nt - 2, nt - 1))
    # h53 (John: "More inner locks", strokes on h52's front view). His three strokes run down the inner edge of the
    # shoulder hair from about jaw level and hook in to near the chest's centre line (2 to 14 mm from it), ending at
    # about z -64, -114 and -155 mm (front view, 2.2 px per mm from the head's height). So the inner part of the
    # forward layer (INNER_U of the band, next to the neck) is cut into locks at those heights, lower roots longer,
    # each hooking in on an arc that carries it the 35 to 40 mm from the band's inner edge (48 mm) to the centre:
    # radius INNER_R_MM through INNER_DEG (R(1 - cos a) = 40 mm). Heights and reach from John's strokes; arc EXPERIMENTAL.
    ufw = np.ones(len(R)) if ufw is None else ufw
    inner = fwd & (ufw < INNER_U)
    inner_z = np.full(len(R), np.nan)
    if inner.any():
        ii = np.where(inner)[0]; o = ii[np.argsort(-np.array([R[i][2] for i in ii]))]
        for k, i in enumerate(o):
            inner_z[i] = INNER_LOCK_Z_MM[min(k * len(INNER_LOCK_Z_MM) // len(o), len(INNER_LOCK_Z_MM) - 1)] * MM
    out, tips, tiers = [], [], []
    # h47: bridge_front and fan_front (h46) are no longer applied: the hung lines need neither
    for C, r, ti in zip(G, R, tier_of):
        if ti < 0:
            out.append(C); tips.append(C[-1, 2]); tiers.append(ti); continue
        if ti < len(levels):
            b = np.where(C[:, 2] < levels[ti])[0]; b = b[b > 8]
            if len(b): C = C[:b[0] + 1]
            else: ti = len(levels)
        if ti == len(levels):                            # h47: hung straight, the drawn lengths overshoot the photo's hem
            b = np.where(C[:, 2] < z_hem)[0]; b = b[b > 8]
            if len(b): C = C[:b[0] + 1]
        if not np.isnan(inner_z[len(out)]):
            b = np.where(C[:, 2] < inner_z[len(out)] + INNER_DROP_MM * MM)[0]; b = b[b > 8]      # the hook drops about 25 mm (measured on the built lines)
            if len(b): C = C[:b[0] + 1]
            sx = np.sign(C[-1, 0]) if abs(C[-1, 0]) > 1e-6 else 1.0
            C = end_turn(col, C, np.array([-sx * np.sin(np.radians(INNER_END_DEG)), -0.1, -np.cos(np.radians(INNER_END_DEG))]), INNER_R_MM, INNER_DEG)
            out.append(C); tips.append(C[-1, 2]); tiers.append(1); continue
        if fwd[len(out)]:
            # h52 (John: "Add the inward curving locks now from the front"). layered2.png: in front of the shoulder
            # the layers above the hem end in separate locks hooked in toward the neck and chest (at z -75, -140 and
            # -210 mm), each 20 to 30 mm wide where it leaves the mass and tapering to a point, its last 50 to 95 mm
            # turning in 50 to 60 deg: the same arc as curtain.jpg's in-turned tiers (TURN_R_MM, TURN_DEG, h48). The
            # hem keeps the long sweep to the V. The lock itself (width, point) is build.py's LAYERS clump.
            # h57 (John, strokes on h56's front over the long ends on the chest: "vary the ends slightly different
            # lengths and curve"). Each forward lock now gets its own length and its own in-turn, seeded by its
            # index: shortened by 0 to END_VAR_MM, and turned in on a radius and angle drawn from END_R_MM and
            # END_DEG (the hem included, which had no turn). Point-cutting into the ends leaves uneven lengths so the
            # ends separate into pieces (Sam Villa's long layering, point cut at 45 deg); the angles span the
            # reference's 35 to 60 deg in-turns (h48, h54). Ranges EXPERIMENTAL.
            rv = np.random.default_rng(GD.SEED + 57 + len(out))
            cutv = rv.uniform(0, END_VAR_MM) * MM
            sC = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
            C = C[:max(int(np.searchsorted(sC, sC[-1] - cutv)) + 1, 10)]
            sx = np.sign(C[-1, 0]) if abs(C[-1, 0]) > 1e-6 else 1.0
            a = np.radians(rv.uniform(*END_DEG) if ti == len(levels) else TURN_DEG)
            C = end_turn(col, C, np.array([-sx * np.sin(a), -0.1, -np.cos(a)]) if ti == len(levels) else np.array([-sx, 0.15, -0.35]),
                         rv.uniform(*END_R_MM), np.degrees(a) if ti == len(levels) else rv.uniform(0.6, 1.0) * TURN_DEG)
            out.append(C); tips.append(C[-1, 2]); tiers.append(ti); continue
        tip = C[-1]; sx = np.sign(tip[0]) if abs(tip[0]) > 1e-6 else 1.0
        if ti < OUT_TIERS:
            o = np.array([tip[0], tip[1], 0.0]); o /= np.linalg.norm(o) + 1e-9
            C = end_turn(col, C, o + np.array([0, 0, 0.45]), FLICK_R_MM, FLICK_DEG)
        elif tip[1] < 0:                                 # in front of the shoulder: in toward the neck
            C = end_turn(col, C, np.array([-sx, 0.15, -0.35]), TURN_R_MM, TURN_DEG)
        else:                                            # down the back: in and under
            C = end_turn(col, C, np.array([-0.5 * sx, -1.0, -0.35]), TURN_R_MM, TURN_DEG)
        out.append(C); tips.append(C[-1, 2]); tiers.append(ti)
    return out, L_top, np.array(tips), np.array(tiers)


# h49 (John, strokes on h48's front view over the hair from the cheek to the collarbone, both sides: "straighten and
# bend this part"). Measured on h48's built hair: settled, the front hair slants out over the shoulder, its inner edge
# from x 72 mm at z 60 to 87 at z -60 and 125 at z -100 (the shoulder's slope pushes it out), where the photo's inner
# edge runs straight down at 80 to 88 mm from z 10 to z -58 and only then bends in (A_TAIL). So below where it leaves
# the head each front line now keeps the x it has there (straight down in the front view, eased in over
# STRAIGHT_EASE_MM), and is brought forward, in front of the shoulder and chest, only as far as the body's clearance
# needs (hair combed in front of the shoulder). The inward bend is the tier's end arc (h48). John's stroke; REF check
# against the photo's inner edge.
STRAIGHT_EASE_MM = 30.0


def straighten_front(col, C, z_rel):
    k = np.where(C[:, 2] < z_rel)[0]
    if len(k) < 6:
        return C
    i0 = int(k[0]); C = C.copy()
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C[i0:], axis=0), axis=1))]
    w = np.clip(s / (STRAIGHT_EASE_MM * MM), 0, 1); w = w * w * (3 - 2 * w)
    x0, y0 = C[i0, 0], min(C[i0, 1], 0.0)
    seg = float(np.median(np.linalg.norm(np.diff(C, axis=0), axis=1)))
    P = np.stack([np.full(len(s), x0), np.full(len(s), y0), C[i0, 2] - np.arange(len(s)) * seg], 1)   # a plumb line
    # h51: not plumb (h49) but out round the cheek on the reference's outline (FRONT_OUT), one curve from the release
    zo = [t[0] for t in FRONT_OUT][::-1]; xo = [t[1] for t in FRONT_OUT][::-1]
    zq = P[:, 2] / MM; wo = np.clip((C[i0, 2] / MM - zq) / max(C[i0, 2] / MM - 0.0, 40.0), 0, 1); wo = wo * wo * (3 - 2 * wo)
    xt = np.sign(x0) * (abs(x0) / MM + wo * np.maximum(np.interp(zq, zo, xo) - abs(x0) / MM, 0.0)) * MM
    P[:, 0] = C[i0:, 0] + w * (xt - C[i0:, 0]); P[:, 1] = C[i0:, 1] + w * (y0 - C[i0:, 1])
    P[:, 2] = C[i0:, 2] + w * (P[:, 2] - C[i0:, 2])
    cl = BODY_CLEAR_MM * MM
    for _ in range(80):                                  # forward only, until clear of head and body
        Q = col.push(P, cl); bad = np.linalg.norm(Q - P, axis=1) > 1e-5
        if not bad.any(): break
        P[bad, 1] -= 2 * MM
    y = P[:, 1].copy()
    for _ in range(40):                                  # the forward envelope, smoothed (never back into the body)
        ys = y.copy(); ys[1:-1] = 0.5 * y[1:-1] + 0.25 * (y[:-2] + y[2:]); y = np.minimum(y, ys)
    for _ in range(10):
        y[1:-1] = np.minimum(y[1:-1], 0.5 * y[1:-1] + 0.25 * (y[:-2] + y[2:]) + 0.0)
    P[:, 1] = y
    C = bridge_front(np.r_[C[:i0], P], z_rel)            # no steps in depth: the forward hull of the side profile
    return GD.resample(C, seg)


# h50 (John, with a second reference, ref/layered2.png: "Hair resting on the shoulders comes from the inner layer from
# the back while the shoulder resting hair are curved; study the layered cut more"; "Remodel the guidelines").
# The cut, studied again. A long layered cut is sectioned in four by the centre part and the ear-to-ear parting (Sam
# Villa, "Long layering and face framing"; the texts' "four working areas"): the two FRONT quadrants are cut as the
# face frame, the shortest hair, starting between cheekbone and jaw; the two BACK quadrants carry the length, cut from
# short to long away from the face, the centre back the longest. The lower partings of the back quadrants (the
# "inner" layer: behind the ear and the sides of the nape) are released first and lie underneath; being the longest
# hair nearest the shoulder, they are what falls forward over it. Until h49 I had the front quadrants supply all the
# hair in front of the shoulder, which is why it had to be drawn across or stood as a column.
# layered2.png measured (px; chin y 1255, centre x 600, 3.02 px per mm from the face height; heights below the chin
# scaled by 0.834 so its hem meets curtain.jpg's -267 mm):
#   the shoulder hair's INNER edge hugs the neck: 48 mm from the centre from the chin to z -67, 43 at -125, 27 at -180,
#     20 at the hem; its OUTER edge: 127 mm at z -12, 123 at -67, 149 at -125 (on the shoulder), 144 at -180, 116 at
#     -233, turning in to the V at the hem. One long curve, out over the shoulder and in to the centre: no straight
#     run, no corner;
#   the face frame (front quadrants) ends between z +35 and -15, 125 mm out, and the next front layer at about -75.
# REF for the edges; which root takes which place across the band (nape side inside, ear side outside) follows from
# where the root is and is EXPERIMENTAL.
FWD_INNER = [(120, 60), (40, 52), (0, 48), (-67, 48), (-125, 43), (-180, 27), (-267, 20), (-300, 18)]       # (z mm, |x| mm)
FWD_OUTER = [(120, 95), (40, 110), (-12, 127), (-67, 123), (-125, 149), (-180, 144), (-233, 116), (-267, 60), (-300, 45)]
FWD_Y = [(40, 5), (0, -15), (-40, -45), (-80, -60), (-300, -60)]       # depth the fall heads for before contact (z, y mm)
# h60 (John, the side view's shoulder hair circled: "The hair falls like a rod which is wrong"). Cuts of h59: the
# forward band is a sheet 77 to 100 mm deep at the ear but 30 mm at the jaw and 16 mm in front of the shoulder, with
# 50 mm of empty air between it and the back mass: FWD_Y is one depth per height, read off a front-view photo that
# cannot give depth, so every strand landed on one line. A section of hair laid over the shoulder keeps its root order
# front to back and drapes across the shoulder's top (the trapezius ridge) as a sheet: so each forward strand's depth
# runs from FWD_Y (the band's front roots, in front of the shoulder) to FWD_Y_BACK (its back roots, on top of the
# shoulder, meeting the back mass) by where its root lies in the band. FWD_Y_BACK EXPERIMENTAL (from h59's cuts: the
# back mass at y 50 to 60 mm over the shoulder, the shoulder's front at y -30 below z -60).
CONTACT_R_MM = 40.0     # h63: the fillet where a strand meets the chest. EXPERIMENTAL
SIDE_LAND_Z = -40.0     # h64: where the side section lands on the shoulder (the collarbone line, h59's cuts). EXPERIMENTAL
SIDE_LEAN = [(60, 12), (0, 12), (-131, 12), (-167, 6), (-300, 6)]   # (z mm, deg forward of vertical), REF side_024b
# h63 (John, after h59 to h61 and the h62 experiment: "Go back to 58 and fix the sides properly", then chose "comb it
# by one rule, no solve"). The side section is combed, not solved (CLAUDE.md: styled hair holds its shape only as
# combed; the h62 rope solve slid off the shoulder). One rule for the whole section: roots only from the band behind
# the ear (h59), each strand's depth by its root's place front to back (h60), a straight span from where it leaves
# the head to its contact on the shoulder and chest (h61), and a round contact, not a corner (h63).
FWD_Y_BACK = [(40, 45), (0, 40), (-40, 25), (-80, -15), (-140, -40), (-300, -50)]
BACK_GRID_MM = 14.0
# h51 (John: "Move more hair from the sides to the inner layers and properly curve the fronts"). h50 sent only the low
# roots behind the ear forward: 5,000 of 32,000 hairs a side. The sides of the head, up to the parietal ridge (the
# widest line of the head, where the cut's side sections end: Pivot Point's "crest area") and from FWD_Y_MM in front
# of the ear line back, now go forward too. Ridge height and the front limit EXPERIMENTAL.
FWD_ROOT = dict(x_min_mm=35.0, z_max_above_hc_mm=55.0, y_front_mm=45.0, y_back_mm=40.0)
# h59 (John, the hair from the jaw to the shoulder circled in h58's 3/4 view: "Fix this bad twist", "it's always been
# there"). Cuts of h58's built hair coloured by root: of the 12,600 hairs that land in front of the shoulder, half
# were rooted 40 to 100 mm behind the ear, nearly at the occiput, and ran diagonally forward round the side of the
# neck while the face frame fell outward over the shoulder: the two groups swapped places in front of the shoulder
# (13% neighbour swaps from z 120 to 60). In a long layered cut the hair that falls in front of the shoulder is the
# side-back section just behind the ear; the back section behind it falls down the back (Pivot Point's sectioning:
# the side sections end at the line from the crest down behind the ear). So only roots from y_front_mm in front of
# the ear line to y_back_mm behind it go forward; the rest are hung down the back. Band depth EXPERIMENTAL.


def fwd_root(r, ear_y):
    return (ear_y - FWD_ROOT['y_front_mm'] * MM < r[1] < ear_y + FWD_ROOT['y_back_mm'] * MM
            and abs(r[0]) > FWD_ROOT['x_min_mm'] * MM and r[2] < GD.HC[2] + FWD_ROOT['z_max_above_hc_mm'] * MM)
FWD_SHARE = (0.2, 0.5)         # of the forward layer by its distance from the top guide: 20% end at tier1, 30% at tier2, half at the hem (layered2.png: most of the shoulder hair runs to the V). EXPERIMENTAL
# the fronts (the face frame), layered2.png: from the part the pieces run out round the cheek and end flicked at the
# jaw on the outline, 95 mm out at ear height, 120 at z 35, 127 at the jaw, 123 at z -66. REF.
FRONT_OUT = [(120, 95), (35, 120), (0, 127), (-66, 123), (-300, 123)]                # the back's inner layer: behind the ear, low, off the centre


def body_front(col, X, Z, y_lo=-0.9, y_hi=0.5, n=141):
    """Front-most y (HH) inside the head or body at each (x, z), probing depths from y_lo to y_hi; y_hi where none."""
    Y = np.linspace(y_lo, y_hi, n)
    Pq = np.stack([np.broadcast_to(X[:, None], (len(Z), n)), np.broadcast_to(Y[None], (len(Z), n)), np.broadcast_to(Z[:, None], (len(Z), n))], -1).reshape(-1, 3)
    inside = (np.linalg.norm(col.push(Pq, 0.0) - Pq, axis=1) > 1e-7).reshape(len(Z), n)
    first = np.where(inside.any(1), inside.argmax(1), n - 1)
    return Y[first]


def forward_lines(col, G, R, ear_y):
    """The back quadrants' inner layer, re-laid forward over the shoulder on the reference's curve."""
    fi = lambda T, z: np.interp(z, [t[0] for t in T][::-1], [t[1] for t in T][::-1])
    idx = [j for j, r in enumerate(R) if fwd_root(r, ear_y)]
    if not idx:
        return G, np.zeros(len(G), bool), np.ones(len(G))
    az = np.array([np.arctan2(abs(R[j][0]), R[j][1] - ear_y) for j in idx])       # 0 toward the nape, 90 deg at the ear line
    u = (az - az.min()) / (az.max() - az.min() + 1e-9)
    G = list(G); fwd = np.zeros(len(G), bool); uu_all = np.ones(len(G))
    for uu, j in zip(u, idx):
        C = G[j]; Rh, r = col.head_r(C - GD.HC)
        off = np.where((r - Rh) > (shell_mm(C[:, 2]) + 4.0) * MM)[0]
        k = int(off[0]) if len(off) else len(C) - 1
        k = min(max(k, 1), len(C) - 1); p0 = C[k]; sx = np.sign(p0[0]) or 1.0
        zs = np.arange(p0[2] / MM, -300.0, -2.0)
        if len(zs) < 10:
            continue
        w = np.clip((zs[0] - zs) / max(zs[0] + 10.0, 40.0), 0, 1); w = w * w * (3 - 2 * w)
        xf = fi(FWD_INNER, zs) + uu * (fi(FWD_OUTER, zs) - fi(FWD_INNER, zs))
        x = abs(p0[0]) / MM + (xf - abs(p0[0]) / MM) * w
        v = np.clip((R[j][1] - (ear_y - FWD_ROOT['y_front_mm'] * MM)) / ((FWD_ROOT['y_front_mm'] + FWD_ROOT['y_back_mm']) * MM), 0, 1)
        # h64 (John, on h63's side view: "straight rod from the side needs to be fixed"; second time on the rod).
        # Side cuts of h63: every shoulder strand leaned 19 to 20 deg at every height, the strands near parallel
        # (+-4 to 6 deg), the band 24 to 26 mm deep below the chin (h60 had 36 to 46): straight spans (h61's taut
        # string) and the body support of h63, which moved the band's back strands forward onto one line. A lock is
        # a stiff rod held at two ends: it leaves the head along the skull (straight down) and lands along the body,
        # and between them it takes the smooth rest curve of an elastica (Audoly and Pomeau ch. 3), here its cubic
        # Hermite (tangent at both ends). Measured on the side reference (ref/side_024b.jpg, hairfinder lookbook 024,
        # an AI-generated image: grid, head height 306 px = 219 mm): the front edge of the hair over the shoulder
        # leans 12 deg forward from the chin to z -131 and eases to 6 deg by z -167 (SIDE_LEAN), and the side is
        # one hair mass from front to back. So: each strand lands at SIDE_LAND_Z at the depth its root's place in
        # the band gives (FWD_Y to FWD_Y_BACK, h60), arriving along the reference's lean, and below follows that
        # lean. The body only stops a strand going inside it (the clearance pass below), it no longer sets depth.
        yl = lambda zz: fi(FWD_Y, zz) + v * (fi(FWD_Y_BACK, zz) - fi(FWD_Y, zz))
        y0 = p0[1] / MM; z0 = zs[0]; ZL = min(SIDE_LAND_Z, z0 - 30.0)
        lean = np.tan(np.radians(fi(SIDE_LEAN, zs)))
        y = np.empty_like(zs); lo = zs <= ZL
        yL = float(yl(ZL))
        y[lo] = yL - np.r_[0, np.cumsum(0.5 * (lean[lo][1:] + lean[lo][:-1]) * -np.diff(zs[lo]))]
        hi = ~lo; Lz = z0 - ZL; t = (z0 - zs[hi]) / Lz
        m1 = -float(np.tan(np.radians(fi(SIDE_LEAN, ZL)))) * Lz
        y[hi] = (2 * t**3 - 3 * t**2 + 1) * y0 + (-2 * t**3 + 3 * t**2) * yL + (t**3 - t**2) * m1
        # below the landing the strand lies on the chest where it stands further forward than the lean (h64's first
        # run left that to the forward-only push, which folded 24% of strands over 30 deg in 20 mm at z -40 to
        # -100), rounded over CONTACT_R_MM (h63's rule)
        if lo.sum() > 3:
            from scipy.ndimage import gaussian_filter1d
            yb = np.minimum(y[lo], body_front(col, sx * x[lo] * MM, zs[lo] * MM) / MM - BODY_CLEAR_MM)
            yb = gaussian_filter1d(np.minimum.accumulate(yb), CONTACT_R_MM / 4.0, mode='nearest')
            y[lo] = np.minimum(y[lo], yb)
        P = np.c_[sx * x, y, zs] * MM
        sP = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        cl = np.minimum(sP / (15 * MM), 1) * BODY_CLEAR_MM * MM
        lowm = P[:, 2] < -40 * MM                        # on the chest the body is cleared forward only, so the line
        for _ in range(12):                              # keeps its place across the band (a radial push moved the
            Q = col.push(P, cl)                          # inner lines 50 mm out over the breast)
            P[~lowm] = Q[~lowm]; bad = lowm & (np.linalg.norm(Q - P, axis=1) > 1e-5)
            for _ in range(40):
                if not bad.any(): break
                P[bad, 1] -= 2 * MM
                Q = col.push(P, cl); bad = lowm & (np.linalg.norm(Q - P, axis=1) > 1e-5)
            y = P[:, 1].copy(); P[2:-1] = 0.5 * P[2:-1] + 0.25 * (P[1:-2] + P[3:]); P[lowm, 1] = np.minimum(P[lowm, 1], y[lowm])
        P[1:-1, 0] = 0.5 * P[1:-1, 0] + 0.25 * (P[:-2, 0] + P[2:, 0])
        Cn = GD.resample(np.r_[C[:k], P], 2 * MM)
        m = min(k + 25, len(Cn) - 1)                     # h51: the join between the run on the head and the fall, and the
        for _ in range(8):                               # root's lift, eased (corners of 30 to 87 deg 10 to 21 mm from the root)
            Cn[2:m] = 0.5 * Cn[2:m] + 0.25 * (Cn[1:m - 1] + Cn[3:m + 1])
        G[j] = Cn; fwd[j] = True; uu_all[j] = uu
    return G, fwd, uu_all


# h57b (John: "Inner bangs need to be outside, not inside: layering is wrong", the bangs circled). Measured on h57's
# guides: of the long hair's points that lie over the bang area (within 6 mm of a bang guide on the head), 89% sit at
# or above the bangs: 17.7 mm off the scalp against the bangs' 10.6. In a cut the bangs are the top layer at the face:
# the fringe section is taken out first and combed down over everything (Sam Villa, the face frame "separated" and
# detailed last; the triangle section lies on top). So wherever long hair passes under the bangs it is held
# BANG_UNDER_MM inside the bangs' height there, fading out over BANG_FADE_MM round the bang area, never below
# 2 mm off the scalp. SOURCED rule; the gap EXPERIMENTAL.
BANG_UNDER_MM, BANG_NEAR_MM, BANG_FADE_MM = 3.0, 6.0, 12.0


# h58 (John, both bang tips circled on h57's front: "Bang still not lying over"; second time, so measured first).
# Front-view depth buffer of h57's built hair: above z 110 mm the bangs are in front everywhere; from z 60 to 100 the
# long hair is in front of the bang in 30 to 38% of the overlap, by a median 26 to 31 mm. The top-view cuts show why:
# the bang tips sweep out and BACK (y -80 to -40 mm) while the face-frame lines rooted just behind them hang plumb
# from in front of the forehead (y -100) and, where under_bangs' height clamp stopped dead at HC - 0.25, jump 30 mm
# forward in one step (guide 730: y -67 at z 97, -90 at z 82). Height over the scalp is the wrong measure at the
# cheek: the crossing is 30 mm off the skin. The rule is the stacking order a cut makes, seen along the view: the
# fringe is the top layer and the face frame lies under it and carries on its sweep below its ends (Sam Villa's
# face-frame and fringe sections; the long-layer guide is combed out and back from the face). So every long-hair
# point whose front-view position lies on the bangs (their guides, each extended BANG_EXT_MM past its tip along
# its last direction) is held BANG_BEHIND_MM behind the bang along the view (+y), fading at the footprint's edge over
# BANG_FADE_MM, and the push is carried down the strand, decaying over BANG_CARRY_MM of its length, so it leaves the
# bang's ends along their sweep and does not snap forward again. SOURCED order; the gap, extension and carry
# EXPERIMENTAL.
BANG_ZFADE = 0.12
BANG_BEHIND_MM, BANG_EXT_MM, BANG_CARRY_MM = 3.0, 25.0, 80.0
# h72 (John, front 3/4 with the slit beside her right bang circled: "Fill in the missing hair here"; a repeat of the
# h42 gap, so diagnosed first and shown to John). Section cuts of h71 at z 125 to 195: the bang's outer edge 13 to 17
# mm off the forehead, the long hair's front edge beside it 5 to 10 mm off, so 7 to 12 mm of open depth faced the 3/4
# camera and 220 mm2 of temple showed through it. The rule above only held the long hair BEHIND the bang; the cut's
# rule is that the face frame lies right under the fringe and carries its sweep (the same sources), so the long hair
# in the bang's footprint is now also brought FORWARD to just behind it, and the fade round the footprint eases the
# depth back to the hair's own, a slope instead of a step. Only hair in front of the head's centre (y < 0) within
# BANG_PULL_MAX_MM behind the bang is pulled: hair further back belongs to the back of the head. EXPERIMENTAL limit.
BANG_PULL_MAX_MM = 30.0
# round 2: the guides beside the bang came forward but the hair grown from them did not: Interpolate Curves gives each
# hair the mean of its 4 nearest guides, and with only the first row pulled the hairs between it and the row behind
# stayed 10 to 20 mm back (z 145, x -54: bang guides at y -102 to -88, long hair -83 to -68). The pull now reaches
# BANG_PULL_NEAR_MM fully and fades over BANG_PULL_FADE_MM outside the footprint (two guide rows, 14 mm apart at the
# temple), so the rows the hairs interpolate between all carry the bang's depth. EXPERIMENTAL widths.
BANG_PULL_NEAR_MM, BANG_PULL_FADE_MM = 12.0, 24.0


def behind_bangs(col, G, bangs):
    from scipy.spatial import cKDTree
    F = []
    for b in bangs:
        t = b[-1] - b[-4]; t /= np.linalg.norm(t) + 1e-12
        ext = b[-1] + np.outer(np.linspace(0, BANG_EXT_MM * MM, 12)[1:], t)
        F.append(np.r_[b, ext])
    F = np.concatenate(F)
    tree = cKDTree(F[:, [0, 2]])
    out = []
    for C in G:
        dd, j = tree.query(C[:, [0, 2]])
        dist = dd / MM
        w = np.clip(1 - (dist - BANG_NEAR_MM) / BANG_FADE_MM, 0, 1); w = w * w * (3 - 2 * w)
        tgt = F[j, 1] + BANG_BEHIND_MM * MM
        pull = (C[:, 1] > tgt) & (C[:, 1] < 0) & (C[:, 1] - tgt < BANG_PULL_MAX_MM * MM)        # h72: forward too
        wp = np.clip(1 - (dist - BANG_PULL_NEAR_MM) / BANG_PULL_FADE_MM, 0, 1); wp = wp * wp * (3 - 2 * wp)
        dy = np.where(C[:, 1] < tgt, w * (tgt - C[:, 1]), np.where(pull, wp * (tgt - C[:, 1]), 0.0))
        back = dy > 0
        if not (np.abs(dy) > 1e-6).any():
            out.append(C); continue
        seg = np.r_[0, np.linalg.norm(np.diff(C, axis=0), axis=1)]
        for i in range(1, len(dy)):                      # carried down the strand, decaying (either way)
            c = dy[i - 1] * np.exp(-seg[i] / (BANG_CARRY_MM * MM))
            dy[i] = max(dy[i], c) if c >= 0 else min(dy[i], c) if dy[i] <= 0 else dy[i]
        for _ in range(6):
            sm = 0.5 * dy[1:-1] + 0.25 * (dy[:-2] + dy[2:])
            dy[1:-1] = np.where(dy[1:-1] >= 0, np.maximum(dy[1:-1], sm), np.minimum(dy[1:-1], sm))
        P = C.copy(); P[:, 1] += dy
        out.append(col.push(P, 3 * MM))
    return out


def under_bangs(col, G, bangs):
    from scipy.spatial import cKDTree
    B = np.concatenate(bangs)
    DB = B - GD.HC; Rb, rb = col.head_r(DB); ub = DB / rb[:, None]; hb = rb - Rb
    tree = cKDTree(ub); R0 = float(np.median(Rb))
    out = []
    for C in G:
        D = C - GD.HC; Rh, r = col.head_r(D); u = D / r[:, None]; h = r - Rh
        dd, j = tree.query(u)
        dist = dd * R0 / MM
        w = np.clip(1 - (dist - BANG_NEAR_MM) / BANG_FADE_MM, 0, 1); w = w * w * (3 - 2 * w)
        # h58: faded out over BANG_ZFADE below HC - 0.25 instead of cut off there (the hard cut left a 30 mm step)
        wz = np.clip((C[:, 2] - (GD.HC[2] - 0.25 - BANG_ZFADE)) / BANG_ZFADE, 0, 1); w = w * wz * wz * (3 - 2 * wz)
        tgt = np.maximum(hb[j] - BANG_UNDER_MM * MM, 2 * MM)
        hn = np.where(h > tgt, h + w * (tgt - h), h)
        if np.allclose(hn, h):
            out.append(C); continue
        dh = hn - h
        for _ in range(6):
            dh[1:-1] = np.minimum(dh[1:-1], 0.5 * dh[1:-1] + 0.25 * (dh[:-2] + dh[2:]))
        out.append(C + u * dh[:, None])
    return out


# h68 (John: "How do you break the perfect crown with loose strands"; then "Yes" to the plan). Every long hair lay on
# one offset shell over the skull with 0.6 mm of fine noise, so the crown's outline traced the skull exactly. A real
# crown breaks up three ways, each copied here:
#  1. loose strands: at any time about 10% of scalp hairs are resting or regrowing (telogen 10 to 15%, anagen 85 to
#     90%: Paus and Cotsarelis, NEJM 1999), so a share of short hairs stand off the mass. FLY_FRAC of the crown's and
#     the part's roots get a short hair (FLY_LEN_MM) that leaves the scalp FLY_TILT_DEG off the surface, turned up to
#     FLY_TWIST_DEG off the comb (across the part at the part), and bends down under its weight on a radius of
#     FLY_R_MM (a lone hair holds its shape over about 45 mm: CLAUDE.md, hair grooms);
#  2. an uneven surface: each guide over the crown lifted off the shell by its own LOCK_LIFT_MM, plus one broad wave
#     (WAVE_MM across, WAVE_AMP_MM high) over the top layer, both fading out where the hair leaves the head;
#  3. the part loosened: the part's flyaways cross it (1, above).
# Shares, lengths, lifts and wave EXPERIMENTAL; the resting share SOURCED.
# Round 2: at a 30 to 60 deg lift on a 60 to 150 mm bend the loose hairs stood 50 to 100 mm off the head, a halo
# filling the background in every view. A flyaway on a real head stands about 5 to 30 mm off the mass: it leaves
# close to the comb and the skull falls away under it. Now 10 to 25 deg off the surface, bending on 30 to 70 mm.
# h70 (John: "More flyaways like this less fuzzy white", a photo of a shaggy cut with the crown circled). Measured on
# the photo (head top to chin 660 px = 1 HH, so 0.33 mm a pixel): the circled flyaways are 6 to 10 distinct locks, not
# lone hairs, rising 12 to 20 mm (median about 17) over the mass and arcing over 50 to 90 mm before they lie back
# down, the same dark brown as the mass. Lone 64 um fibres are under a pixel wide and show only their highlight, so
# 617 of them read as a white fuzz. Now LOCKS: LOCK_N lifted locks from the crown, each LOCK_HAIRS hairs (a 3 mm root
# patch at 200 to 300 hairs per cm2 holds 14 to 21: Robbins, Chemical and Physical Behavior of Human Hair, ch. 1)
# around one path, spread LOCK_SPREAD_MM at the root and gathered at the tip like the clumps; the path's lift and
# bend are set so the lock peaks LOCK_RISE_MM off the mass (checked in info['lock_rise_mm']). The lone hairs stay at a
# quarter of the h68 share. Counts and spreads EXPERIMENTAL; rise and span MEASURED (photo); hairs per lock SOURCED.
# Round 4: a plot of the strands showed the white fuzz was the lone hairs (40 to 120 mm, arcing 30 to 50 mm off the
# mass), not the locks, which sat brown on the crown. The lone hairs are dropped (FLY_FRAC 0), and each lock ends where
# it comes back down onto the mass after its peak, so it reads as a lifted arc and not a hair hanging past the head.
FLY_FRAC, FLY_LEN_MM, FLY_TILT_DEG, FLY_TWIST_DEG, FLY_R_MM = 0.0, (40.0, 120.0), (10.0, 25.0), 30.0, (30.0, 70.0)
# Round 2: at 14 to 22 hairs on a 2 mm spread the locks rendered as single bright threads (too sparse to cover their
# own width) and the ones from the crown's edge flew out sideways past the temples; the photo's are on the top. Now a
# 4 mm root patch (25 to 40 hairs at 200 to 300 per cm2, Robbins) gathered tighter, from the top of the crown only.
# Round 3: 25 to 40 hairs on 1.6 mm still covered only about 0.8 of the lock's width, so the light caught each fibre's
# highlight and 44 to 49% of the loose-hair pixels were lighter than the backdrop (the photo: 6%). A 5 mm root patch
# holds about 50 hairs (Robbins); gathered to 1.2 mm they cover the lock twice over and show the hair's own colour.
LOCK_N, LOCK_HAIRS, LOCK_SPREAD_MM, LOCK_LEN_MM = 16, (40, 60), (1.2, 0.4), (70.0, 120.0)
LOCK_TILT_DEG, LOCK_R_MM, LOCK_TWIST_DEG = (8.0, 16.0), (30.0, 50.0), 25.0
# h71 (John: "Read up on how you properly model that effect", then "do both changes"). The h70 arcs were drawn on bend
# radii chosen to hit the photo's rise. Now they are what makes them in a real head: short hairs that hold their lift.
#  - the length: a hair bends under its own weight over the elastic-gravity length ELL_MM = (A / lambda g)^(1/3), 5 cm
#    (Goldstein, Warren and Ball, PRL 2012: E 4 GPa, d 79 um, 65 ug/cm). Hair at 1 to 2.5 of that keeps the angle it
#    leaves the scalp at and curls over at its end; long hair (5 and more) lies flat. At 0.35 to 0.44 mm a day (Robbins
#    ch. 1) the growing-out hairs of the crown reach 50 to 120 mm (LOCK_LEN_MM) in 4 to 10 months; a shag cuts the crown
#    short the same way (SalonCentric, shag layers).
#  - the start: the follicle's exit angle, 35 deg over the mid-scalp (Park 2023 citing Unger 2004, guides.exit_dir), up
#    to the 60 deg of on-base root lift (Pivot Point, guides.CROWN_EXIT_DEG): LOCK_EXIT_DEG.
#  - the shape: a clamped elastica under its own weight (Kirchhoff rod, planar in the plane of its start and gravity),
#    with an intrinsic curvature of rms 0.39 per cm (Goldstein: <kappa0^2> 0.15 cm^-2), resting on the outer hair (the
#    lifted shell) where it comes down on it. Solved by minimising bending plus gravity energy (scipy L-BFGS).
#  - the strays: a tenth of each lock's hairs leave it with ten times the noise (XGen's stray setting, 10% at noise 10
#    against 1; Pixar RenderMan's groom: flyaways as a masked frizz on the groom's own clumps): LOCK_STRAY.
ELL_MM, KAPPA0_RMS, LOCK_EXIT_DEG, LOCK_STRAY = 50.0, 0.039, (35.0, 60.0), 0.10
# round 2: one curvature held along the whole rod curled 60 to 120 mm hairs up and over themselves (a 0.039 per mm curl
# turns a 100 mm hair 220 deg, as much as its weight does: L^2 / (2 ell^3 kappa0) = 1.0). Goldstein's figure is the
# mean square of a curvature that wanders along the hair, and is smaller near the root; it is now a smooth random
# curvature along the rod (correlation KAPPA_CORR_MM, EXPERIMENTAL) with that rms, ramping up over the first 20 mm.
KAPPA_CORR_MM, LOCK_TOP_MM = 15.0, (12.0, 30.0)
LOCK_LEN_MM = (50.0, 120.0)
# round 4: rooted at the part at the free follicle's 35 to 60 deg, the solved rods rose 30 to 67 mm (a 50 mm hair at
# 45 deg droops only 6 mm: its own weight barely bends a hair shorter than ELL_MM, which matches the rod in free space,
# tip deflection L^4 / 8 ell^3). Inside the hair a root is held down by its neighbours: Goldstein measures the launch
# angle where the bundle leaves its confinement at 17 deg. A short hair leaving the mass starts between that and the
# free follicle's 35 deg; and the photo's arcs span 50 to 90 mm, which the solved rods give at 70 to 120 mm.
LOCK_EXIT_DEG, LOCK_LEN_MM = (17.0, 35.0), (70.0, 120.0)
# STOPPED after round 4 (the stopping rule): the rise went 19, 30, 30, 9.5 mm (median over the mass) and each round
# moved the fault (sideways rods, a mohawk on the part, tip loops and rods thrown out behind the head by the contact
# surface). Diagnosis: the free rod is right (tip sag matches L^4 / 8 ell^3), the contact is not: a short hair at the
# crown is held in and on the hair round it (friction, entanglement), and the guides' outermost point is a poor stand-in
# for that surface. LOCK_SOLVE off keeps the h70 drawn locks until John decides; the solver stays for the next try.
LOCK_SOLVE = False


def elastica(col, r0, d0, L, k0, n_seg=None, surf=None):
    """A clamped rod from r0 (HH), leaving along d0, length L (HH), under its own weight; intrinsic curvature k0 (1/mm).
    Returns its points (HH). Planar in the vertical plane through d0."""
    from scipy.optimize import minimize
    Lm = L / MM; n_seg = n_seg or max(int(Lm / 3.0), 8); ds = Lm / n_seg
    up = np.array([0, 0, 1.0]); h = d0 - up * (d0 @ up); nh = np.linalg.norm(h)
    e1 = h / nh if nh > 1e-6 else np.array([1.0, 0, 0])
    th0 = float(np.arctan2(d0 @ up, d0 @ e1))
    sgrid = (np.arange(n_seg) + 0.5) * ds

    def pts(th):
        t = np.r_[th0, th]
        steps = np.c_[np.cos(t), np.sin(t)] * ds
        q = np.r_[[[0, 0]], np.cumsum(steps, axis=0)]
        return r0 + (q[:, :1] * e1 + q[:, 1:] * up) * MM

    def energy(th):
        t = np.r_[th0, th]; kap = np.diff(t) / ds
        P = pts(th)
        E = 0.5 * np.sum((kap - k0) ** 2) * ds + np.sum((P[1:, 2] - r0[2]) / MM) * ds / ELL_MM ** 3
        D = P - GD.HC
        if surf is None:
            Rh, r = col.head_r(D); lim = (Rh + shell_mm(P[:, 2]) * MM)
        else:                                                # h71 round 3: the outer hair as built (the guides)
            r = np.linalg.norm(D, axis=1); lim = surf(D / r[:, None])
        pen = np.clip(lim - r, 0, None) / MM * (np.r_[0, sgrid] > 25.0)   # rests on the outer hair past its first 25 mm
        return E + 50.0 * np.sum(pen ** 2) / ELL_MM ** 2
    x0 = np.full(n_seg - 1, th0) + np.cumsum(np.full(n_seg - 1, -0.02))
    res = minimize(energy, x0, method='L-BFGS-B', options=dict(maxiter=400))
    return pts(res.x)
LOCK_LIFT_MM, WAVE_MM, WAVE_AMP_MM = (0.0, 4.0), 40.0, 2.0
PART_BAND_MM = 15.0


# h75 (John chose "Stagger the bang's ends" after h74's diagnosis). Every bang guide ended in one band, z 61 to 74 mm,
# at one depth (y -36), so all 1,956 hairs a side ended and flicked out together at the cheek: the pale clumps and the
# thin fill below them. Measured on curtain.jpg with a 20 px grid (hair_top to chin 461 px = 1 HH = 219 mm, 0.475 mm a
# pixel): the bang's ends run from the cheekbone at the face's edge (photo y about 495) to the outer flicks at the
# jaw's level (about 585), a spread of 90 px = BANG_END_SPREAD_MM, the shortest beside the face and the longest
# outside, the curtain cut's diagonal (shortest at the centre, longer to the sides). Each side's guides are ranked by
# how far out their tip lies; the outermost keep their length and flick, the innermost end BANG_END_SPREAD_MM higher,
# cut where they first come down to that height (so the inner ones lose the flick, which only the outer ends show in
# the photo). MEASURED spread; the ranking by tip position is the cut's rule.
BANG_END_SPREAD_MM = 43.0
BANG_STAGGER = False   # h76 (John: "Fix it properly so you can get the old bang shape"): the stagger is off


def stagger_bangs(bz):
    G = bz['guides'].copy()
    for sd in (-1, 1):
        ii = np.where((bz['side'] == sd) & (bz['part'] == 0))[0]
        tips = [G[i][~np.isnan(G[i][:, 0])][-1] for i in ii]
        ax = np.abs([t[0] for t in tips]); u = np.argsort(np.argsort(ax)) / max(len(ii) - 1, 1)
        z_out = tips[int(np.argmax(ax))][2]              # the spread is measured up from the outermost end
        for i, uk, t in zip(ii, u, tips):
            g = G[i][~np.isnan(G[i][:, 0])]
            z_end = max(t[2], z_out + (1 - uk) * BANG_END_SPREAD_MM / 1000.0)
            top = int(np.argmax(g[:, 2]))
            below = np.where(g[top:, 2] <= z_end)[0]
            if len(below) and (1 - uk) > 1e-6:
                k = top + int(below[0])
                if k > 0 and g[k - 1, 2] != g[k, 2]:              # end exactly at z_end, between the two points
                    f = (g[k - 1, 2] - z_end) / (g[k - 1, 2] - g[k, 2]); g = np.r_[g[:k], [g[k - 1] + f * (g[k] - g[k - 1])]]
                else:
                    g = g[:k + 1]
            G[i] = np.nan; G[i][:len(g)] = g
    return G


def crown_breakup(col, G, SD, seed=68):
    """2: per-guide lift and a broad wave over the top of the head, fading out below the crown and off the head."""
    rng = np.random.default_rng(seed)
    K = rng.normal(size=(6, 3)); K /= np.linalg.norm(K, axis=1)[:, None]; ph = rng.uniform(0, 2 * np.pi, 6)
    out = []
    for C, sd in zip(G, SD):
        if sd == 0:
            out.append(C); continue
        D = C - GD.HC; Rh, r = col.head_r(D); u = D / r[:, None]
        on = np.clip(1 - ((r - Rh) / MM - 12.0) / 12.0, 0, 1)            # on the head (within ~12 mm of it), fading off
        top = np.clip((C[:, 2] - (GD.HC[2] - 0.05)) / 0.15, 0, 1)        # the top layer: from just below the head centre
        lift = rng.uniform(*LOCK_LIFT_MM)
        wave = np.mean(np.cos((C / (WAVE_MM * MM)) @ K.T * 2 * np.pi + ph), axis=1) * WAVE_AMP_MM * np.sqrt(2)
        dh = (lift + wave) * MM * on * top
        dh = np.maximum(dh, -0.5 * MM)
        out.append(C + u * dh[:, None])
    return out


def flyaways(col, lr, ls, G, R, SD, seed=681):
    """1 and 3: short loose hairs from the crown and the part, laid as stiff rods bending down."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    top = lr[:, 2] > GD.HC[2] + 0.2
    part = (np.abs(lr[:, 0]) < PART_BAND_MM * MM) & (lr[:, 1] < 0.25) & (lr[:, 2] > GD.HC[2])
    cand = np.where(top | part)[0]
    pick = cand[rng.random(len(cand)) < FLY_FRAC]
    gi = [i for i in range(len(G)) if SD[i] != 0]
    gt = cKDTree(np.array([R[i] for i in gi]))
    out, side = [], []
    for k in pick:
        r0 = lr[k]; D = r0 - GD.HC; n = D / np.linalg.norm(D)
        C = G[gi[gt.query(r0)[1]]]; j = min(6, len(C) - 1)
        comb = C[j] - C[0]; comb -= n * (comb @ n); comb /= np.linalg.norm(comb) + 1e-12
        if part[k]:                                       # at the part: across it
            comb = np.array([-np.sign(r0[0]) or 1.0, 0, 0]) * 0.7 + comb * 0.3; comb -= n * (comb @ n); comb /= np.linalg.norm(comb)
        tw = np.radians(rng.uniform(-FLY_TWIST_DEG, FLY_TWIST_DEG))
        b = np.cross(n, comb); comb = comb * np.cos(tw) + b * np.sin(tw)
        a = np.radians(rng.uniform(*FLY_TILT_DEG)); d = n * np.sin(a) + comb * np.cos(a)
        L = rng.uniform(*FLY_LEN_MM) * MM; Rb = rng.uniform(*FLY_R_MM) * MM; st = 2 * MM
        P = [r0.copy()]; down = np.array([0, 0, -1.0])
        for _ in range(int(L / st)):
            ax = np.cross(d, down); na = np.linalg.norm(ax)
            if na > 1e-6:
                ax /= na; th = st / Rb
                d = d * np.cos(th) + np.cross(ax, d) * np.sin(th) + ax * (ax @ d) * (1 - np.cos(th))
            q = P[-1] + d * st
            Q = col.push(q[None], np.array([3 * MM]))[0]
            if np.linalg.norm(Q - q) > 0:                 # touching the head: slide along it, keep going down
                d = Q - P[-1]; d /= np.linalg.norm(d) + 1e-12; q = Q
            P.append(q)
        out.append(np.array(P)); side.append(int(ls[k]))
    return out, np.array(side)


def grow(col, r0, d, L, Rb, st=2 * MM, clear=3 * MM):
    """A stiff path from r0 along d, bending down on radius Rb, sliding along the head where it touches it."""
    P = [r0.copy()]; down = np.array([0, 0, -1.0])
    for _ in range(int(L / st)):
        ax = np.cross(d, down); na = np.linalg.norm(ax)
        if na > 1e-6:
            ax /= na; th = st / Rb
            d = d * np.cos(th) + np.cross(ax, d) * np.sin(th) + ax * (ax @ d) * (1 - np.cos(th))
        q = P[-1] + d * st
        Q = col.push(q[None], np.array([clear]))[0]
        if np.linalg.norm(Q - q) > 0:
            d = Q - P[-1]; d /= np.linalg.norm(d) + 1e-12; q = Q
        P.append(q)
    return np.array(P)


def crown_locks(col, lr, ls, G, R, SD, crown=None, seed=701):
    """h70: a few lifted locks over the crown, each many hairs on one arcing path (see LOCK_N)."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    cand = np.where((lr[:, 2] > GD.HC[2] + 0.27) & (ls == 1))[0]      # her left's crown; mirrored below
    if crown is not None and LOCK_SOLVE:
        # h71 round 2: a short hair stands free only where no longer hair lies over its root, the top of the stack
        # (stacking by root order, stack_frac): along the part and round the crown's whorl. Rooted on the side of the
        # top, the solved rods left the head sideways and stood 60 mm out past the hair, where the long hair from the
        # part lies over them on a real head. LOCK_TOP_MM: half the part's lift band and the whorl's radius. EXPERIMENTAL
        top = (np.abs(lr[:, 0]) < LOCK_TOP_MM[0] * MM) | (np.linalg.norm(lr - crown, axis=1) < LOCK_TOP_MM[1] * MM)
        cand = np.where(top & (ls == 1) & (lr[:, 2] > GD.HC[2] + 0.2))[0]
    # spaced apart: farthest-point picks among the crown roots
    pick = [cand[rng.integers(len(cand))]]
    for _ in range(LOCK_N // 2 - 1):
        dd = np.min(np.linalg.norm(lr[cand][:, None] - lr[pick][None], axis=2), axis=1)
        pick.append(cand[int(np.argmax(dd))])
    gi = [i for i in range(len(G)) if SD[i] != 0]
    gt = cKDTree(np.array([R[i] for i in gi]))
    GP = np.concatenate([G[i] for i in gi]) - GD.HC; mr = np.linalg.norm(GP, axis=1); mt = cKDTree(GP / mr[:, None])
    # h71 round 3: the rods rest on the hair as built, not on the lifted shell: the shell stands 16 to 19 mm over the
    # part, where the hair really parts down to the scalp, and to clear it the solved rods stood straight up (a 60 mm
    # mohawk), its penalty outweighing their weight. The surface is the guides' outermost point round each direction.
    def surf(U):
        _, j = mt.query(U, k=12); return mr[j].max(axis=1)
    out, side, rise = [], [], []
    for mir in (1.0, -1.0):
        rng = np.random.default_rng(seed)                                 # same draws both sides: a mirrored pair
        for k in pick:
            r0 = lr[k] * np.array([mir, 1, 1]); D = r0 - GD.HC; n = D / np.linalg.norm(D)
            C = G[gi[gt.query(r0)[1]]]; j = min(6, len(C) - 1)
            comb = C[j] - C[0]; comb -= n * (comb @ n); comb /= np.linalg.norm(comb) + 1e-12
            tw = np.radians(rng.uniform(-LOCK_TWIST_DEG, LOCK_TWIST_DEG)) * mir
            b = np.cross(n, comb); comb = comb * np.cos(tw) + b * np.sin(tw); b = np.cross(n, comb)
            a = np.radians(rng.uniform(*(LOCK_EXIT_DEG if LOCK_SOLVE else LOCK_TILT_DEG))); d0 = n * np.sin(a) + comb * np.cos(a)
            L = rng.uniform(*LOCK_LEN_MM) * MM
            ns = max(int(L / MM / 3.0), 8); sg = np.arange(ns - 1) * 3.0
            w = rng.normal(size=ns + 40); kk = np.exp(-0.5 * (np.arange(-20, 21) * 3.0 / KAPPA_CORR_MM) ** 2)
            k0 = np.convolve(w, kk, 'same')[20:20 + ns - 1]; k0 *= KAPPA0_RMS / (k0.std() + 1e-9) * np.clip(sg / 20.0, 0, 1)
            Cn = elastica(col, r0, d0, L, k0, surf=surf) if LOCK_SOLVE else grow(col, r0, d0, L, rng.uniform(*LOCK_R_MM) * MM)
            Dc = Cn - GD.HC; rr = np.linalg.norm(Dc, axis=1); top = Cn[:, 2] > GD.HC[2] + 0.1
            if mir > 0 and top.any():                    # rise over the mass (the guides' outer surface), on the top
                nb = mt.query_ball_point(Dc[top] / rr[top, None], 0.07)
                hv = [(rr[top][i] - mr[j].max()) / MM for i, j in enumerate(nb) if j]
                if hv: rise.append(float(max(hv)))
            # end the lock where it lands back on the mass after its peak (within 2 mm of the guides' surface)
            nb = mt.query_ball_point(Dc / rr[:, None], 0.07)
            hm_ = np.array([(rr[i] - mr[j].max()) / MM if j else 99.0 for i, j in enumerate(nb)])
            ip = int(np.argmax(hm_)); land = np.where(hm_[ip:] < 2.0)[0]
            if len(land):
                Cn = Cn[:max(ip + land[0] + 1, 4)]
            nh = int(rng.integers(*LOCK_HAIRS))
            u = np.linspace(0, 1, len(Cn))[:, None]
            for _h in range(nh):
                ang = rng.uniform(0, 2 * np.pi); rad = np.sqrt(rng.uniform()) 
                off = (comb * 0 + b * np.cos(ang) + n * np.sin(ang) * 0.5) * rad
                spread = (LOCK_SPREAD_MM[0] * (1 - u) + LOCK_SPREAD_MM[1] * u) * MM
                fr = 10.0 if LOCK_SOLVE and rng.random() < LOCK_STRAY else 1.0   # h71: a tenth stray from the lock
                H = Cn + off[None] * spread * fr ** 0.5 + rng.normal(size=3)[None] * 0.3 * MM * u * fr
                cut = max(3, int(len(H) * rng.uniform(0.75, 1.0)))        # ends feathered, not one blunt cut
                out.append(H[:cut]); side.append(int(np.sign(mir)))
    return out, np.array(side), rise



def build(col, roots, nrm, tr, to_z, bang_apex_s, ear_y, to_hh, master_px, sil, red, bang_roots, bang_gr):
    from scipy.spatial import cKDTree
    G, R, SD, INFO = [], [], [], {}
    tree = cKDTree(roots)
    for sd in (-1, 1):
        S, s_mm = part_row(col, tr, sd)
        sn = nape_s(roots, S, s_mm)
        sc = crown_s(S, s_mm)
        root = lambda sr: np.array([np.interp(sr, s_mm, S[:, c]) for c in range(3)])
        # the front section is in front of the ear-to-ear parting over the crown (salon sectioning, Pivot Point
        # Fundamentals): it falls in front of the shoulder, as the photo's hair does; behind it, the back section
        s_ear = float(s_mm[np.argmax((S[:, 1] >= ear_y) & (s_mm > bang_apex_s))])
        sf = np.arange(bang_apex_s + FRONT_STEP_MM, s_ear, FRONT_STEP_MM)
        fam = frame_family(master_px, len(sf), to_hh, *sil)                 # h78 (was front_family)
        for kk, (sr, Lpx) in enumerate(zip(sf, fam)):
            wb = float(np.clip(1 - kk * FRONT_STEP_MM / BANG_BLEND_MM, 0, 1)); wb = wb * wb * (3 - 2 * wb)
            r0 = root(sr); n0 = nrm[tree.query(r0)[1]]
            P2 = FL.arc(Lpx, 260) * np.array([sd, 1.0])
            # h38: the photo family's top stands up to 33 mm over the head; each line's top is brought down to its own
            # root's height on the 9 mm shell (the front view of where it lies over the part), the part above eye
            # level scaled into that span, so the lines leave the part where their roots are
            zt = (r0 + n0 * shell_mm(r0[2]) * MM)[2]; ze = GD.HC[2]; zm = P2[:, 1].max()
            if zm > zt:
                up = P2[:, 1] > ze; P2[up, 1] = ze + (P2[up, 1] - ze) * (zt - ze) / (zm - ze)
            G.append(lay_front(col, P2, r0, n0, red[sd], wb)); R.append(r0); SD.append(sd)
        nf0 = len(G) - len(sf)
        # h47 (John, after the twist came back: "Let the hair settle naturally", "No bending"). Section cuts of h46's
        # built hair: the front hair is one sheet 3 to 9 mm thick whose axis in top view turns 83 -> 53 -> 76 deg from
        # the ear to the chest as it wraps round the shoulder, its inner edge 17 mm (z 20) to 84 mm (z -120) outside
        # the photo's. Every path below the head was drawn (the photo family's sweep, the fan, the end turns), not
        # hung. Now each front line keeps only what lies on the head and is hung from there as an inextensible rope
        # under gravity with contact on head and body (ropes/hang, as the back always was), with no forward bias, no
        # flare and no flick. Its length is the drawn line's own.
        # h78: the front section is one styled section with the bang (drawn and set, as the bang is), not hung:
        # h47's ropes made its lines drop plumb where they left the head. The lines keep the drawn length: their
        # ends are the cut (frame_family), so layer_cut leaves them as they are.
        edge = edge_lines(col, roots, nrm, bang_roots[np.sign(bang_roots[:, 0]) == sd], G[nf0], R[nf0], *bang_gr[sd])
        sb = np.arange(sf[-1] + ROOT_STEP_MM, sn - 0.5 * ROOT_STEP_MM, ROOT_STEP_MM)
        Hs, Rs, a0s = [], [], []
        for sr in sb:
            r0 = root(sr); n0 = nrm[tree.query(r0)[1]]
            cf = float(np.clip((sc + 0.5 * CROWN_FAN_MM - sr) / CROWN_FAN_MM, 0, 1)); cf = cf * cf * (3 - 2 * cf)
            r0[0] *= cf                                  # behind the crown there is no part: the row closes onto the midline
            a0s.append(max(sr - sc, 0.0))
            Hs.append(lay(col, r0, n0, sd, cf, a0s[-1])); Rs.append(r0)
        Z = np.array([to_z(py) for py in tier_py('back', len(Hs))])
        G += ropes(col, Hs, Rs, Z, 'back', a0=a0s); R += Rs; SD += [sd] * len(Rs)
        for C, r in edge:
            G.append(C); R.append(r); SD.append(sd)
        # h50: since h44 the back lines run down the centre, and no guide was rooted on the back quadrants' sides at all
        # (roots behind the ear line: 0 beyond |x| 10 mm below z 200). A grid of roots over them, BACK_GRID_MM apart,
        # each laid from its root with gravity alone; the low, lateral ones are the inner layer (forward_lines), the
        # rest hang down the back.
        cand = np.where((roots[:, 1] > ear_y) & (roots[:, 0] * sd > 12 * MM))[0]
        cand = cand[np.argsort(-roots[cand, 2])]; pick = []
        for i in cand:
            if all(np.linalg.norm(roots[i] - roots[j]) >= BACK_GRID_MM * MM for j in pick):
                pick.append(i)
        Hg, Rg, Hf, Rf, Ag = [], [], [], [], []
        cpt = root(sc)
        for i in pick:
            a0g = crown_arc(roots[i], cpt)
            try:
                H = lay(col, roots[i].copy(), nrm[i], sd, 0.0, a0g)
            except Exception:
                continue
            if len(H) < 6:
                continue
            inner = fwd_root(roots[i], ear_y)
            (Hf if inner else Hg).append(H); (Rf if inner else Rg).append(roots[i].copy())
            if not inner: Ag.append(a0g)
        if Hg:
            G += ropes(col, Hg, Rg, np.full(len(Hg), to_z(1127.0)), 'back', natural=True, a0=Ag); R += Rg; SD += [sd] * len(Rg)
        G += Hf; R += Rf; SD += [sd] * len(Rf)
        n_main = sum(1 for v in SD if v == sd)
        subs = under_guides(col, tr, G[-n_main:])
        for C, r in subs:
            G.append(C); R.append(r); SD.append(sd)
        n_side = n_main + len(subs)
        apex = S[np.argmax(S[:, 2])]
        Gs, fwd, ufw = forward_lines(col, G[-n_side:], R[-n_side:], ear_y)
        cut, L_top, tips, tiers = layer_cut(col, Gs, R[-n_side:], apex, to_z(LAYER_TOP_PY), [to_z(p) for p in TIER_PY], ear_y, to_z(1127.0), fwd, ufw)
        G[-n_side:] = cut
        INFO[str(sd)] = dict(forward=int(fwd.sum()), back_grid=len(Rg) + len(Rf), front=len(sf), back=len(sb), edge=len(edge), under=len(subs), nape_s_mm=round(float(sn), 1), crown_s_mm=round(sc, 1), layer_top_mm=round(L_top / MM, 1),
                             tier_lines=[int((tiers == i).sum()) for i in range(len(TIER_PY) + 1)], tier_z_mm=[round(float(to_z(p)) / MM) for p in TIER_PY], ear_s_mm=round(s_ear, 1))
    # h65 (John: "Get the same fullness for the left side like the right"). Mirrored front-view density of h64: her
    # right 24 to 39% thinner in front of the shoulder from the chin to z -180. Both sides run the same code, but every
    # per-strand choice (tier by rank of distance to the crown, inner lock by order, the root grid, the zigzag border,
    # the under guides) is made per side on its own list, so the two sides are cut differently: of the hairs rooted in
    # her right's band 1,100 end above z -60 against 90 on her left. Mirroring only the forward locks (first try)
    # left the other guides there unequal (-27 to -37% still). A layered cut is cut to match on both sides (the
    # stylist cross-checks the two sides' lengths: Sam Villa, Pivot Point), so the long hair is built once, on her
    # left, and her right is its mirror (x -> -x). The bangs keep their own sides.
    keep = [i for i in range(len(G)) if SD[i] != -1]
    src = [i for i in keep if SD[i] == 1]
    mir = np.array([-1.0, 1.0, 1.0])
    G = [G[i] for i in keep] + [G[i] * mir for i in src]
    R = [R[i] for i in keep] + [R[i] * mir for i in src]
    SD = [SD[i] for i in keep] + [-1] * len(src)
    INFO['-1'] = dict(INFO['1'], mirrored_from='1')
    return G, R, SD, INFO


LAYER_DENSITY = 1.5     # samples asked per mm^2 of skin (the even sampler returns about a third: 0.5 hairs per mm^2 on the scalp, the bangs draw 2). EXPERIMENTAL


BACK_DENSITY = 2.0      # EXPERIMENTAL


MID_ZIG_MM, MID_ZIG_PERIOD_MM = 7.0, 28.0


def layer_roots(parts, tr, bang_roots, crown):
    import trimesh
    from scipy.spatial import cKDTree
    P, F = parts[0]
    m = trimesh.Trimesh(P, F, process=False)
    area = m.area * 219 ** 2
    pts, fi = trimesh.sample.sample_surface_even(m, int(area * LAYER_DENSITY * BACK_DENSITY * 0.5), seed=GD.SEED + 37)
    nrm = m.face_normals[fi]
    keep = (pts[:, 2] > GD.hairline_z(GD.azimuth(pts), tr)) & ((nrm[:, 2] > -0.35) | (pts[:, 1] > GD.NAPE_BACK_Y))   # h71
    # h44 (John: "more hair at the back to fill it"): the back half keeps every sample (1 hair per mm^2; a scalp carries
    # about 2, Jimenez & Ruifernandez 1999: 124 to 200 follicular-unit hairs per cm^2), the front half one in BACK_DENSITY
    keep &= (pts[:, 1] > 0) | (np.random.default_rng(GD.SEED + 41).random(len(pts)) < 1.0 / BACK_DENSITY)
    pts = pts[keep]
    d, _ = cKDTree(bang_roots).query(pts)
    pts = pts[d > 3 * MM]
    # h44: behind the crown there is no part, but the two sides are built as two hair objects whose clumps (14 mm) never
    # cross their border, which left a line down the back's centre (35 to 50% fewer hairs in the 2 mm column on x = 0).
    # The border there zigzags +-MID_ZIG_MM (half a clump; a zigzag parting is the salon way to hide a part line) with
    # a period of MID_ZIG_PERIOD_MM down the head, so the two sides' clumps interleave. EXPERIMENTAL.
    zc = crown[2]; amp = np.clip((zc - pts[:, 2]) / (20 * MM), 0, 1) * (pts[:, 1] > 0) * MID_ZIG_MM * MM
    side = np.where(pts[:, 0] + amp * np.sin(2 * np.pi * pts[:, 2] / (MID_ZIG_PERIOD_MM * MM)) >= 0, 1, -1)
    return pts, side


def main():
    import argparse, inspect
    ap = argparse.ArgumentParser(); [ap.add_argument(n) for n in ('headmesh', 'body', 'ref', 'traced', 'bangs', 'out')]; ap.add_argument('--cache', required=True)
    a = ap.parse_args()
    sheet = json.load(open(a.ref))
    parts = SC.cached(a.cache, 'head', ['v1', os.path.getsize(a.headmesh), os.path.getmtime(a.headmesh)], lambda: GD.load_head(a.headmesh))
    head = GD.measure_head(parts[0]); tr = head['trichion']
    B = np.load(a.body); bv = B['body_v'] / GD.M_PER_HH
    col = SC.cached(a.cache, 'collider', [SC.fn_key(GD.head_map), SC.fn_key(GD.body_map), SC.arr_key(parts[0][0], bv)], lambda: GD.Collider(GD.head_map(parts), GD.body_map(bv)))
    roots, nrm = SC.cached(a.cache, 'scalp', [SC.fn_key(GD.scalp), SC.fn_key(GD.hairline_z), tr, SC.arr_key(parts[0][0])], lambda: GD.scalp(parts, col, tr))
    L = sheet['landmarks']; yap, ych = L['bang_apex'][1], L['chin'][1]
    to_z = lambda py: tr * (1 - (py - yap) / (ych - yap))                      # nested.to_hh's height
    bz = dict(np.load(a.bangs)); red = {}
    if BANG_STAGGER: bz['guides'] = stagger_bangs(bz)
    for sd in (-1, 1):                                   # the bang's outer line: the one rooted furthest back on the part
        ii = np.where((bz['side'] == sd) & (bz['part'] == 0))[0]; i = ii[np.argmax(bz['roots'][ii, 1])]
        g = bz['guides'][i]; red[sd] = g[~np.isnan(g[:, 0])] / GD.M_PER_HH
    bang_gr = {sd: ([g[~np.isnan(g[:, 0])] / GD.M_PER_HH for g in bz['guides'][(bz['side'] == sd) & (bz['part'] == 0)]],
                    bz['roots'][(bz['side'] == sd) & (bz['part'] == 0)] / GD.M_PER_HH) for sd in (-1, 1)}
    src = inspect.getsource(sys.modules[__name__])
    # h70: the crown break-up, flyaways and locks run after this stage, so their block is left out of its key (a change
    # to a lock no longer rebuilds the 140 s layers stage)
    src = src[:src.index('# h68 (John: "How do you break')] + src[src.index('\ndef build(col, roots'):]
    H = abs(L[sheet['unit']['b']][1] - L[sheet['unit']['a']][1]); x0 = L['chin'][0]; k = tr / ((ych - yap) / H)
    to_hh = lambda P: np.c_[(P[:, 0] - x0) / H * k, tr - (P[:, 1] - yap) / H * k]          # nested.to_hh
    master_px = json.load(open(a.traced))['right']
    V = parts[0][0]; zb = np.linspace(V[:, 2].min(), V[:, 2].max(), 120)          # the skin's front outline (no ears)
    sil = (zb, np.array([np.abs(V[np.abs(V[:, 2] - z) < 0.006, 0]).max() if (np.abs(V[:, 2] - z) < 0.006).any() else 0.0 for z in zb]))
    import john_lines as JLb
    ear_y = float(np.r_[parts[3][0][:, 1], parts[4][0][:, 1]].mean())          # the ears' centre, front to back
    G, R, SD, info = SC.cached(a.cache, 'layers', [src, SC.fn_key(GD.shell_mm), SC.fn_key(GD.Collider.push), SC.fn_key(JLb.bridge_depth), tr, ear_y, SC.arr_key(roots), json.dumps(master_px), SC.arr_key(*sil), SC.arr_key(red[-1], red[1], bz['child_roots'], bz['guides'])],
                               lambda: build(col, roots, nrm, tr, to_z, FL.SECTION_MM, ear_y, to_hh, master_px, sil, red, bz['child_roots'] / GD.M_PER_HH, bang_gr))
    BG = [g[~np.isnan(g[:, 0])] / GD.M_PER_HH for g in bz['guides'][bz['part'] == 0]]
    # h78: behind_bangs (h58, h72) held and pulled the long hair to the bang along the view, a patch on the seam
    # between two sections; with the front one section it is off. under_bangs (h57b, the stacking order) stays.
    G = under_bangs(col, G, BG)
    d = dict(np.load(a.bangs)); d['guides'] = bz['guides']
    # h37 (John: "Build the hair now"): the long hair's own roots, every scalp point outside the bang's section (the
    # bangs' child roots, with a 3 mm margin), at LAYER_DENSITY, each with the side of the part it falls to
    Sp, sp_mm = part_row(col, tr, 1); crown = np.array([np.interp(crown_s(Sp, sp_mm), sp_mm, Sp[:, c]) for c in range(3)])
    lr, ls = SC.cached(a.cache, 'layer_roots', [SC.fn_key(layer_roots), SC.arr_key(parts[0][0], d['child_roots'], crown), BACK_DENSITY, MID_ZIG_MM, MID_ZIG_PERIOD_MM],
                       lambda: layer_roots(parts, tr, d['child_roots'] / GD.M_PER_HH, crown))
    # h65: the child roots mirrored too (her left's onto her right), so Interpolate Curves grows the same hairs from
    # the same guides on both sides: with the guides alone mirrored her right was still 63% thinner at z -120 to -180.
    lr = np.r_[lr[ls == 1], lr[ls == 1] * np.array([-1.0, 1.0, 1.0])]; ls = np.r_[ls[ls == 1], -ls[ls == 1]]
    d['layer_roots'] = lr * GD.M_PER_HH; d['layer_side'] = ls
    G = crown_breakup(col, G, SD)                         # h68
    FA, FS = flyaways(col, lr, ls, G, R, SD)
    LK, LS, rise = crown_locks(col, lr, ls, G, R, SD, crown)     # h70, h71
    FK = np.r_[np.zeros(len(FA), int), np.ones(len(LK), int)]
    FA = list(FA) + LK; FS = np.r_[FS, LS].astype(int)
    if FA:
        mf = max(len(c) for c in FA); FAa = np.full((len(FA), mf, 3), np.nan)
        for i, c in enumerate(FA): FAa[i, :len(c)] = c * GD.M_PER_HH
        d['flyaway_strands'] = FAa; d['flyaway_side'] = FS; d['flyaway_kind'] = FK
    info['flyaways'] = int((FK == 0).sum()); info['lock_hairs'] = int((FK == 1).sum())
    info['lock_rise_mm'] = [round(float(np.percentile(rise, q)), 1) for q in (10, 50, 90)]
    gb = d['guides']; nb = len(gb)
    m = max(gb.shape[1], max(len(c) for c in G)); A = np.full((nb + len(G), m, 3), np.nan)
    A[:nb, :gb.shape[1]] = gb
    for i, c in enumerate(G): A[nb + i, :len(c)] = c * GD.M_PER_HH
    d['guides'] = A
    d['part'] = np.r_[d['part'], np.ones(len(G), int)]
    d['side'] = np.r_[d['side'], SD]
    d['roots'] = np.r_[d['roots'], np.array(R) * GD.M_PER_HH]
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'guides.npz'), **d)
    info['times'] = SC.report() if hasattr(SC, 'report') else None
    json.dump(info, open(os.path.join(a.out, 'layers.json'), 'w'), indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
