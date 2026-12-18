"""The pull of a tied style as a flow of hair over the head (John 2026-12-18: "rethink tail and pull location ... how do
you make the pull follow the curves"; the cross at the crown, the seam behind the whorl, "the tail has to obey the
whorl").

Three faults of the drawn pull (low_pony.arc_lines: meridians of a fan round a chosen pole) had one cause: the lines
were placed, not carried. Moving a line does not move hair, so a point source at the whorl opened a wake that only the
whorl's own roots filled (the seam), a part that fades by root position crossed neighbours (the cross), and the band
took each hair by its root's bearing whatever way it arrived (the tail ignored the whorl).

Here the pull is a flow of hair on the skin, solved once:
  1. Continuity. Every root is a source of its own hair (scalp_field density x area) and the tie is the one sink, so
     the flux of hair is conserved: div F = rho. With F = -grad(Phi) this is one Poisson problem, L Phi = rho - Q
     delta_tie (the hair's drain to the tie; the stack thickens evenly toward it, so no wake and no bunching: a stylist
     brushing smooth "wiggles the tail comb back, smoothing away any problems", Morgan Roy, Aveda, in Fashion). The
     flow lines follow the head's curves because the Laplacian is the skin's own (a point-cloud Laplacian, as
     tie_map.py). Flow lines of one field never cross.
  2. The part is a barrier: no edge of the Laplacian crosses it (Houdini's Part Guides and MetaHuman's parting lines
     keep interpolation to one side), with a line of extra sources along it so the hair leaves it (a part is a line of
     sources: docs/hair/root-patterns-and-guide-compression.md).
  3. The whorl is a vortex, with its counter-vortex at the tie: on a closed surface the vorticity sums to zero, so the
     whorl's circulation is carried to the band and the hair arrives there turning (the tail obeys the whorl). A small
     source at the whorl opens its saddle in front of it (the cross a whorl always has).
  4. The ears are holes in the skin graph (the hair goes behind them, John's photo).

    F = pull_field.build(S, tie_idx, whorl, part=..., ears=...)        S from tie_map.stage_skin
    lines = pull_field.trace(F, surf, roots, stop_point, stop_radius)

Flags: WHORL_A_MM, WHORL_SWIRL_DEG EXPERIMENTAL (as low_pony); PART_SHARE EXPERIMENTAL; EAR_TUCK_MM DRAFT.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.spatial import cKDTree

import scalp_field as SF

MM = SF.MM
WHORL_A_MM = 0.0          # EXPERIMENTAL: the whorl's extra source, stagnation a = m / (2 pi U) in front of it. 0 since f3:
                          # a source that carries no hair opens a Rankine half-body behind it, 2 pi a wide far downstream
                          # (the Rankine half-body: width m / U = 2 pi a), filled by nothing: at a = 3 mm the 19 mm seam behind the whorl (f1, f2).
                          # The whorl's roots are already sources of their own hair in rho, so the saddle in front of the
                          # whorl comes from them
WHORL_A_VORTEX_MM = 3.0   # EXPERIMENTAL (low_pony WHORL_A_MM): the swirl's strength, Gamma = tan(swirl) 2 pi a U
WHORL_SWIRL_DEG = 60.0    # EXPERIMENTAL (low_pony): Gamma / m = tan(angle), clockwise seen from outside [SDK08]
PART_SHARE = 0.12         # EXPERIMENTAL: the part's line of sources carries this share of the hair it parts
PART_END_Y = 0.25         # CREATOR (low_pony PART_FADE_Y[1]): the straight part runs from the front hairline to here
PART_CURVE = True         # John 2026-12-18 ("get a proper curve shape", "no zig zags"): the centre part bends into the whorl
PART_BEND_Y = (-0.10, 0.10)  # MEASURED: the growth field's dividing line (growth's x component turning from - to + across
                          # the midline) is at the midline in front and 15 to 20 mm on the whorl's side from y 0.05 to
                          # 0.20 (-19.9, -19.2, -17.4, -14.7 mm); the whorl is 14.9 mm off. So the part leaves the
                          # midline at y -0.10 and reaches the whorl's x by y 0.10 in one smoothstep (one S, C1, no
                          # zig-zag), then runs straight back into the whorl, where it ends (a part on a whorled head
                          # runs into the whorl: the whorl decides where the hair falls, Schwarzkopf)
EAR_TUCK_MM = 4.0         # DRAFT (low_pony EAR_TUCK_MM 2 + the stack): the hole round each ear's attachment
K_NEIGH = 10
PART_EVEN = False         # EXPERIMENTAL, off: psi = w G1 zero on the part made the sides 0.24 to 5.5 (f7) against 0.7 to 1.75 (f5): the G1 grad w term is a jet along the ramp
PART_EVEN_MM = 12.0       # DRAFT: the swirl eases back in over this either side of the part (the whorl is 16 mm off it)
RELEASE = False           # face-framing locks let out (pony_frame_locks.py): their section is parted off, a hole in the
                          # pull like an ear, so the tied side hair runs smoothly round its edge (the stylist sections
                          # the piece out before gathering: "pluck out a section", Glam; John 2026-12-18 "continuity
                          # and smoothness with the side"). A blend of pull and gravity across the edge (tried first)
                          # sent the tied hair next to it down the face
SYMMETRY = True           # John 2026-12-18 ("use symmetry as a condition"): the continuity field is made mirror-even


def part_x(y, pc):
    """The part's x at height-free y (HH): 0 in front, the whorl's x past the bend (smoothstep), or 0 for a straight part."""
    if pc is None:
        return np.zeros_like(np.asarray(y, float))
    y0, y1, xw, _ = pc
    u = np.clip((np.asarray(y, float) - y0) / (y1 - y0), 0, 1)
    return xw * u * u * (3 - 2 * u)


def part_zone(P, pc):
    y_end = PART_END_Y if pc is None else pc[3]
    return (P[..., 1] < y_end) & (P[..., 2] > 0.62)


def part_side(P, pc):
    return np.sign(P[..., 0] - part_x(P[..., 1], pc))


def mirror_even(P, v, live):
    """The even part of a tangent field under the mirror x -> -x: (v(p) + M v(Mp)) / 2, Mp's value by inverse-distance
    blend of its 4 nearest live samples."""
    idx = np.where(live)[0]
    d, j = cKDTree(P[idx]).query(P * [-1.0, 1.0, 1.0], 4)
    w = 1.0 / np.maximum(d, 1e-9) ** 2; w /= w.sum(1, keepdims=True)
    vm = (v[idx][j] * w[..., None]).sum(1) * [-1.0, 1.0, 1.0]
    return np.where(live[:, None], 0.5 * (v + vm), v)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def graph(P, cut=None):
    d, j = cKDTree(P).query(P, K_NEIGH + 1)
    j = j[:, 1:]; d = d[:, 1:]
    sig = np.median(d)
    i = np.repeat(np.arange(len(P)), K_NEIGH); j = j.ravel(); w = np.exp(-(d.ravel() / sig) ** 2)
    if cut is not None:
        w = w * ~cut(i, j)
    W = sp.coo_matrix((w, (i, j)), shape=(len(P),) * 2).tocsr()
    W = W.maximum(W.T)
    return (sp.diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()


def gradient(P, N, f, k=K_NEIGH, keep=None):
    """Moving least squares gradient of f in each point's tangent plane (neighbours restricted to `keep`)."""
    tree = cKDTree(P)
    _, j = tree.query(P, k + 1)
    out = np.zeros((len(P), 3))
    for i in range(len(P)):
        jj = j[i, 1:]
        if keep is not None:
            jj = jj[keep(np.full(len(jj), i), jj)]
        if len(jj) < 3:
            continue
        A = P[jj] - P[i]; A = A - np.outer(A @ N[i], N[i])
        out[i] = np.linalg.pinv(A, rcond=1e-6) @ (f[jj] - f[i])
    return out


def solve(L, rhs, pin):
    """L x = rhs with x[pin] = 0 (L is singular: the constant)."""
    n = L.shape[0]
    free = np.ones(n, bool); free[pin] = False
    x = np.zeros(n)
    A = L[free][:, free].tocsc()
    x[free] = sla.spsolve(A + 1e-9 * sp.identity(A.shape[0], format='csc'), rhs[free])
    return x


def build(S, tie_idx, whorl, part='none', ear_pts=()):
    """The pull's direction at every skin sample (unit tangent), and its parts for the gauges."""
    P, N = S['P'], S['N']
    n = len(P)
    hair = S['density'] * S['area'] * S['mask']
    # the ears: holes (the skin under each ear's attachment, plus the tuck)
    live = np.ones(n, bool)
    for E in ear_pts:
        # the ear's footprint on the skin: each ear point carried in to the skin along its ray from the skull's centre
        # (the ear stands up to 18 mm off the head, so the skin under it is far from the ear's own points)
        u = unit(E - SF.CENTRE)
        Pu = unit(P - SF.CENTRE)
        d, _ = cKDTree(u).query(Pu)
        live &= d * np.linalg.norm(P - SF.CENTRE, axis=1) > EAR_TUCK_MM * MM
    # the domain is the hair itself: the scalp (scalp_field mask), not the bare skin of the face and neck. On the whole skin
    # (round f1) the drain found the shortest way under the ear, down the cheek and along the jaw (356 of 2014 lines
    # dipped to z 0.18); the stylist's line is the other way: "from the chin, along the jaw, straight back behind the
    # ears" above the hairline (the stylists' jawline rule, see docs/hair/low-ponytail.md), so the hairline is a wall the hair runs along (Neumann)
    live &= S['mask'].astype(bool)
    if RELEASE:
        import pony_frame_locks as PFL
        live &= ~PFL.section_mask(P, P[~S['mask'].astype(bool)])
    if not live[tie_idx]:
        raise ValueError('the tie is off the scalp')
    # the part: a barrier on the midline from the front hairline back to PART_END_Y, above the ears
    pc = (PART_BEND_Y[0], PART_BEND_Y[1], float(whorl[0]), float(whorl[1])) if (part == 'centre' and PART_CURVE) else None
    on_part = part_zone(P, pc) if part == 'centre' else np.zeros(n, bool)
    sideP = part_side(P, pc); dpart = np.abs(P[:, 0] - part_x(P[:, 1], pc))

    def cut(i, j):
        c = ~(live[i] & live[j])
        if part == 'centre':
            c |= on_part[i] & on_part[j] & (sideP[i] != sideP[j])
        return c
    L = graph(P, cut)
    # 1. continuity: every root a source of its hair, the tie the sink
    rho = np.where(live, hair, 0.0)
    # 2. the part's line of sources, either side of the barrier
    if part == 'centre':
        edge = on_part & (dpart < 6 * MM) & live
        parted = hair[on_part & (dpart < 40 * MM)].sum()
        rho = rho + edge * (PART_SHARE * parted / max(edge.sum(), 1))
    Q = rho.sum()
    rhs = rho.copy(); rhs[tie_idx] -= Q
    pin = np.r_[tie_idx, np.where(~live)[0]]
    Phi = solve(L, rhs, pin)
    keep = lambda i, j: ~cut(i, j)
    gP = gradient(P, N, Phi, keep=keep)
    v_c = -gP
    if SYMMETRY:
        # left-right symmetry as a condition (John 2026-12-18): the head is mirror-symmetric (skin 1.1 mm median off its
        # mirror, the scalp mask 0.3 %), and so is every term of the continuity problem (rho, the tie on the midline, the
        # part, both ears), so its exact solution is even under x -> -x. The solved field was 7.5 deg off its mirror
        # (median, 16 p90): sampling and gradient error only. The even part, (v(p) + M v(Mp)) / 2, is the projection
        # onto the symmetric solutions (a symmetric linear problem's solution lies in the even subspace), so it keeps
        # the field and drops the error. The whorl, the head's one asymmetry, is added after
        if pc is None:
            v_c = mirror_even(P, v_c, live)
        else:
            # a curved part is the problem's one asymmetry besides the whorl: the condition holds away from it, so
            # the even part is taken with a weight that is 0 within 40 mm of the part (and its mirror) behind the bend
            # and 1 elsewhere, eased over 20 mm
            dm = np.minimum(dpart, np.abs(-P[:, 0] - part_x(P[:, 1], pc))) / MM
            u = np.clip((dm - 40) / 20, 0, 1); wsym = u * u * (3 - 2 * u)
            wsym = np.where(on_part & (P[:, 1] > PART_BEND_Y[0]), wsym, 1.0)
            v_c = v_c + wsym[:, None] * (mirror_even(P, v_c, live) - v_c)
    # 3. the whorl: a vortex there and its counter-vortex at the tie (zero net vorticity on the closed skin), and a small
    # source there with its sink at the tie. Scaled so that at 20 mm from the whorl the swirl and the source stand to
    # the drain's own speed as a / r and tan(swirl) a / r, the Rankine half-body's ratios
    wi = int(np.argmin(np.linalg.norm(P - whorl, axis=1)))
    dlt = np.zeros(n); dlt[wi] = 1.0; dlt[tie_idx] -= 1.0
    G1 = solve(L, dlt, pin)
    gG = gradient(P, N, G1, keep=keep)
    src = -gG                                                   # away from the whorl, toward the tie
    psi = G1
    if part == 'centre' and PART_EVEN:
        # an even part on a whorled head (John 2026-12-18): the whorl's swirl carried hair across the midline (1.5x
        # more hair on the whorl's side behind the part). The swirl is the rotated gradient of a stream function, so
        # it moves no hair across any line where that function is constant (a streamline: no flux through it). With
        # psi = w G1, w = 0 on the part, run from the front hairline back to the whorl (a centre part on a whorled head
        # ends at the whorl), easing to 1 over PART_EVEN_MM either side, the swirl stays divergence-free (hair is
        # conserved) and never crosses the part: the stylist's "blow-dry it against the whorl at the part, then let it
        # follow" (Pure Spa Direct). Behind the whorl the swirl is free and still reaches the band
        y_end = P[int(np.argmin(np.linalg.norm(P - whorl, axis=1))), 1]
        dmid = np.abs(P[:, 0]) / MM
        u = np.clip(dmid / PART_EVEN_MM, 0, 1); w = u * u * (3 - 2 * u)
        w = np.where((P[:, 1] < y_end) & (P[:, 2] > 0.62), w, 1.0)
        psi = w * G1
    gPsi = gradient(P, N, psi, keep=keep) if psi is not G1 else gG
    vort = np.cross(N, gPsi)                                      # round the whorl: N x grad (counterclockwise seen from
                                                                # outside for a peak); the clockwise whorl flips it
    r = np.linalg.norm(P - whorl, axis=1) / MM
    ring = (r > 15) & (r < 25) & live
    U = np.median(np.linalg.norm(v_c[ring], axis=1))
    s_src = 0.0 if WHORL_A_MM <= 0 else U * (WHORL_A_MM / 20.0) / max(np.median(np.linalg.norm(src[ring], axis=1)), 1e-12)
    s_vor = U * np.tan(np.radians(WHORL_SWIRL_DEG)) * (WHORL_A_VORTEX_MM / 20.0) / max(np.median(np.linalg.norm(vort[ring], axis=1)), 1e-12)
    v = v_c + s_src * src - s_vor * vort                       # (minus: clockwise seen from outside, Schmidt 2008)
    v = v - (v * N).sum(1, keepdims=True) * N
    return dict(P=P, N=N, v=v, dir=unit(v), live=live, Phi=Phi, v_c=v_c, whorl_idx=wi, tie_idx=tie_idx,
                on_part=on_part, part_curve=pc, scale=dict(src=float(s_src), vort=float(s_vor), U=float(U)))


def release(F, r):
    """Let hair out of the pull (face-framing locks, John 2026-12-18: "continuity and smoothness with the side"): r in
    [0, 1] per skin sample, 1 in the let-out section, easing to 0 round it. The direction becomes the blend of the pull
    and gravity on the skin, (1 - r) pull + r g, so the locks and the side hair are lines of ONE field: they never
    cross, and the side hair next to the section bends toward the locks and back instead of meeting them at an edge.
    Returns a copy of F with 'dir' blended and 'release' set."""
    P, N = F['P'], F['N']
    g = np.array([0, 0, -1.0]) - N * (-N[:, 2:3])
    g = unit(g)
    vp = F['dir']
    d = unit((1 - r)[:, None] * vp + r[:, None] * g)
    G = dict(F); G['dir'] = d; G['release'] = r
    return G


def trace(F, surf, roots, stop_point, stop_radius, step_mm=2.5, max_mm=600.0, part='none', stop_z=None):
    """Each root's line along the pull, on the skin, until it is within stop_radius of stop_point. The direction at a
    point is the inverse-distance blend of its 6 nearest live samples (on its own side of the part)."""
    P, D = F['P'], F['dir']
    live = F['live']
    tree = cKDTree(P[live]); Pl = P[live]; Dl = D[live]
    step = step_mm * MM
    out = []
    for r in roots:
        pc = F.get('part_curve')
        side = float(part_side(r, pc)) if part == 'centre' else 0.0
        q = r.copy(); line = [q.copy()]
        for _ in range(int(max_mm / step_mm)):
            d, j = tree.query(q, 6)
            if side and part_zone(q, pc):
                ok = part_side(Pl[j], pc) == side
                if ok.any():
                    d, j = d[ok], j[ok]
            w = 1.0 / np.maximum(d, 1e-6) ** 2
            g = (Dl[j] * w[:, None]).sum(0); g = g / max(np.linalg.norm(g), 1e-12)
            q = q + g * step
            q = surf.point(SF.unit((q - SF.CENTRE)[None]))[0]
            line.append(q.copy())
            if np.linalg.norm(q - stop_point) < stop_radius:
                break
            if stop_z is not None and q[2] < stop_z:
                break
        out.append(np.array(line))
    return out
