"""The notch lapel on the new shell: the length each lapel row must have where it lands (EXPERIMENTAL).

The lapel is the front's own cloth past the roll line, turned back to lie on the front. A strip whose rows are shorter
than the rows they land on cannot lie flat: it stretches or twists like a ribbon (the eyelid fold's finding, reported
from the blink thread; the old round 22 lapel stopped 12.8 deg short of flat and stood 13.5 mm off for this reason).
So the lapel's rows, parallel to the roll line at distance d, are given their landing length as rest length, and the
difference from the cut is the ease the roll line has to place.

Placement (STYLE, the habit photo's ratios in blender/collar/LAPEL_RECIPE.md, classical_lapel): the fold's top T is
0.47 of the half shoulder out from the middle, at the neckline; the fold rises 0.21 of neck pit to waist from the break
B to T and is 0.43 of it long; the lapel's top edge is 0.48 of the fold. The lapel's width grows linearly from 0 at B
to that top edge at T (STYLE, a plain notch lapel).

1. The roll line: the geodesic from B to T on the face's surface (a straight line on the cut lands as a geodesic when
   the front lies without shear there; INFERRED).
2. The landing rows: curves on the front's outer surface (offset by the face and the lapel's own half thickness) at
   distance d from the roll line on the side toward the shoulder, walked out square from it.
3. The cut rows: on the cut the roll line is straight and the lapel's rows are parallel to it, so each row is as long
   as the stretch of roll line it runs beside.
4. Read: per row, the landing length over the cut length, and against what the tailor has to put it in: the roll-line
   tape, 1/2 to 3/4 in shorter than the roll (sourced: UKY CT-LMH.176), and wool's set by steam (2-6 %; INFERRED from
   wool's hygral and set movements, Smithsonian MCI). Then the upper lapel (the facing seen from outside) is longer than
   the under lapel by the turn of cloth, pi x thickness across the roll (INFERRED, the half-turn's outer arc).

First result (2026-12-19, /mnt/project-files/habit-repattern/lapel/): NOT a lapel answer yet. With the habit's high
break the roll line (15.4 cm) climbs to the neckline, and 7 to 17 % of every landing row runs off the bodice shell's
top edge onto the neck and shoulder, where the collar and the shoulder seam are. The rows' extra length (+6 % at 0.7 cm,
+17 % at 1.9 cm, more further out) is therefore partly the walk sliding along the shell's edge. The hanging arm's
sleeve (14 cm and more out from the middle) is never reached: the arm acts on the lapel through load, not landing.
The measured coupling (riding_habit.json derived, from the posed body): the across-back grows 5.7 cm with the arms
forward, against 7.1 cm of ease. Next: the collar and the neck as landing surface, and posed bodies (arms-fwd,
arms-up) from the render queue.

Run: python3 tools/solvers/cloth/lapel_net.py REPATTERN_OUT OUT   (a second, no stage worth caching beyond the shell)
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import repattern as RP  # noqa: E402
import fishnet as FN  # noqa: E402
import fishnet_pieces as FP  # noqa: E402

RATIO = dict(top_x=0.47, rise=0.21, length=0.43, top_edge=0.48)     # STYLE: habit photo
T_FACE, T_INTER = 1.0e-3, 0.4e-3
TAPE = (0.5 * 0.0254, 0.75 * 0.0254)                               # sourced
SET = (0.02, 0.06)                                                 # INFERRED


def geodesic(surf, a, b, n=40, iters=200):
    P = np.linspace(a, b, n)
    P = np.array([surf.project(p)[0] for p in P])
    for _ in range(iters):
        Q = P.copy()
        Q[1:-1] = 0.5 * (P[:-2] + P[2:])
        Q = np.array([surf.project(p)[0] for p in Q]); Q[0], Q[-1] = a, b
        if np.abs(Q - P).max() < 1e-7:
            P = Q; break
        P = Q
    return P


# the lapel's width along the roll (STYLE, a notch lapel): widening from the break to the notch at NOTCH_AT of the roll,
# then cut back by the gorge line to GORGE_END of the full width where it meets the roll's top
# The lapel's outline, as the Blender build cuts it (blender/collar/foldfront.py, RECIPES['joined_lapel'], the lapel
# worn with the notch collar): points (t, d), t down the roll from its top T (0) to the break B (1), d the width as a
# share of the roll's length. The top edge leaves the roll at t 0.04, the point sits at t 0.24 and 0.42 out, the outer
# edge runs straight in to the break. (MEASURED from the habit photo, LAPEL_RECIPE.md; the earlier notch guess,
# notch at 0.75 from the break and a 25% gorge left at the top, ran the lapel up into the collar's place.)
OUTLINE = np.array([[0.04, 0.0], [0.24, 0.42], [1.0, 0.0]])


def width(u, Lroll):
    """The lapel's width at u (0 at the break B, 1 at the roll's top T)."""
    t = 1 - np.asarray(u, float)
    return np.where(t < OUTLINE[0, 0], 0.0, np.interp(t, OUTLINE[:, 0], OUTLINE[:, 1])) * Lroll


def geodesic_field(P, Fs, R, side_ref, reach):
    """The heat-method distance from the roll R on the landing (P, Fs), each vertex's foot on the roll, and its side.
    Returns the kept landing (P, Fs), phi, s_ext (foot's arc length), side, the 1 mm roll samples (sq, Rq), info."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    from scipy.spatial import cKDTree
    import codesign_spectral as CS
    # keep only the piece of the landing that is joined to the roll: a posed arm cut by the region's box leaves
    # loose islands, where the Poisson solve has no anchor and its distance is arbitrary (arms-fwd rows came out
    # 4-20 times the cut before this)
    from scipy.sparse.csgraph import connected_components
    # and only the skin within reach: twice the lapel's widest row of the roll (a forward arm otherwise brings the
    # forearm 40 cm in front of the chest into the solve, where the distance has no meaning for the lapel)
    near = cKDTree(R).query(P)[0] < reach
    Fs = Fs[near[Fs].all(1)]
    E = np.concatenate([Fs[:, [0, 1]], Fs[:, [1, 2]], Fs[:, [2, 0]]])
    G = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(P), len(P)))
    _, lab = connected_components(G, directed=False)
    _, v0 = cKDTree(P).query(R[len(R) // 2])
    keep = lab == lab[v0]
    Fs = Fs[keep[Fs].all(1)]
    used = np.unique(Fs); remap = -np.ones(len(P), np.int64); remap[used] = np.arange(len(used))
    P, Fs = P[used], remap[Fs]
    L, m = CS.cotan_laplacian(P, Fs)
    e = np.linalg.norm(P[Fs[:, 0]] - P[Fs[:, 1]], axis=1)
    t = float(np.mean(e)) ** 2
    # the roll, resampled at 1 mm, its sources the nearest landing vertices
    sr = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))])
    sq = np.linspace(0, sr[-1], max(int(sr[-1] / 0.001), 2))
    Rq = np.stack([np.interp(sq, sr, R[:, k]) for k in range(3)], 1)
    _, src = cKDTree(P).query(Rq)
    u0 = np.zeros(len(P)); u0[src] = 1.0
    A = splu((sp.diags(m) + t * L).tocsc())
    u = A.solve(u0)
    # each vertex's foot on the roll: its nearest point of the roll (1 mm samples). (The heat-diffused roll parameter
    # was tried first: its kernel averages neighbouring feet and stretched the rows' spans, 3-10 points of ease error
    # on the sphere test.)
    _, kfoot = cKDTree(Rq).query(P)
    s_ext = sq[kfoot]
    # normalised gradient per face, its divergence, the Poisson solve
    X0, X1, X2 = P[Fs[:, 0]], P[Fs[:, 1]], P[Fs[:, 2]]
    N = np.cross(X1 - X0, X2 - X0); A2 = np.linalg.norm(N, axis=1); N /= A2[:, None]
    g = np.zeros((len(Fs), 3))
    for k in range(3):
        ei = P[Fs[:, (k + 2) % 3]] - P[Fs[:, (k + 1) % 3]]
        g += u[Fs[:, k]][:, None] * np.cross(N, ei)
    g /= A2[:, None]
    Xf = -g / np.maximum(np.linalg.norm(g, axis=1), 1e-300)[:, None]
    div = np.zeros(len(P))
    for k in range(3):
        i, j, l = Fs[:, k], Fs[:, (k + 1) % 3], Fs[:, (k + 2) % 3]
        e1, e2 = P[j] - P[i], P[l] - P[i]
        cot2 = np.einsum('ij,ij->i', P[i] - P[l], P[j] - P[l]) / np.maximum(np.linalg.norm(np.cross(P[i] - P[l], P[j] - P[l]), axis=1), 1e-16)
        cot1 = np.einsum('ij,ij->i', P[i] - P[j], P[l] - P[j]) / np.maximum(np.linalg.norm(np.cross(P[i] - P[j], P[l] - P[j]), axis=1), 1e-16)
        np.add.at(div, i, 0.5 * (cot2 * np.einsum('ij,ij->i', e1, Xf) + cot1 * np.einsum('ij,ij->i', e2, Xf)))
    Lr = (L + 1e-9 * sp.eye(len(P))).tocsc()
    phi = splu(Lr).solve(div)
    phi -= phi[src].mean()
    phi = np.abs(phi) if np.median(phi) > 0 else np.abs(-phi)
    # the landing side: the normal x the roll's tangent, oriented to side_ref at the top and carried continuously
    tg = np.gradient(Rq, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]
    _, vi = cKDTree(P).query(Rq); nq = RP.vertex_normals(P, Fs)[vi]
    sd = np.cross(nq, tg); sd /= np.linalg.norm(sd, axis=1)[:, None]
    sd[-1] *= np.sign(sd[-1] @ (side_ref - Rq[-1])) or 1
    for k in range(len(sd) - 2, -1, -1):
        sd[k] *= np.sign(sd[k] @ sd[k + 1]) or 1
    kq = kfoot
    side = ((P - Rq[kq]) * sd[kq]).sum(1) > 0
    return P, Fs, phi, s_ext, side, sq, Rq, sr, src, t


def heat_rows(P, Fs, R, side_ref, Lroll, W, fracs=(0.1, 0.25, 0.4, 0.55, 0.7, 0.85)):
    """The lapel's landing rows as level sets of the geodesic distance from the roll line on the landing surface (the
    heat method, Crane, Weischedel & Wardetzky 2013, ACM TOG 32(5):152: diffuse for t = h^2, normalise the gradient,
    solve a Poisson equation). A row at distance d is the set the turned lapel's row at d lands on: the cloth turns
    about the roll and lies on the surface, so its row at d lands where the surface is d from the roll. The roll
    parameter is carried off the roll by diffusing it with the same heat kernel (value-weighted heat / heat), so each
    piece of a row knows where along the roll it belongs and the lapel's outline can clip it. This replaces walk(),
    whose stepped projections hopped between sheets of the surface (rows with 3.5 cm jumps and 90-120 degree kinks)."""
    P, Fs, phi, s_ext, side, sq, Rq, sr, src, t = geodesic_field(P, Fs, R, side_ref, 2 * W)
    rows = []
    for frac in fracs:
        dd = frac * W
        on = width(1 - sq / sr[-1], Lroll) >= dd
        if on.sum() < 2:
            continue
        lo, hi = sq[on].min(), sq[on].max()
        segs = []
        for f in np.where(side[Fs].all(1))[0]:
            tri = Fs[f]; ph = phi[tri] - dd
            if (ph > 0).all() or (ph < 0).all():
                continue
            pts, sp_ = [], []
            for k in range(3):
                i, j = tri[k], tri[(k + 1) % 3]
                if (ph[k] > 0) != (ph[(k + 1) % 3] > 0):
                    w = ph[k] / (ph[k] - ph[(k + 1) % 3])
                    pts.append(P[i] + w * (P[j] - P[i])); sp_.append(s_ext[i] + w * (s_ext[j] - s_ext[i]))
            if len(pts) != 2:
                continue
            # clip the segment to the lapel's span at this d (s varies linearly along it)
            s0, s1 = sp_
            if abs(s1 - s0) < 1e-12:
                if lo <= s0 <= hi:
                    segs.append((pts[0], pts[1], s0))
                continue
            w0, w1 = np.clip(((lo - s0) / (s1 - s0), (hi - s0) / (s1 - s0)), 0, 1) if s1 > s0 else \
                np.clip(((hi - s0) / (s1 - s0), (lo - s0) / (s1 - s0)), 0, 1)
            if w1 > w0:
                a_, b_ = pts[0] + w0 * (pts[1] - pts[0]), pts[0] + w1 * (pts[1] - pts[0])
                segs.append((a_, b_, s0 + 0.5 * (w0 + w1) * (s1 - s0)))
        if not segs:
            continue
        Lland = float(sum(np.linalg.norm(a_ - b_) for a_, b_, _ in segs))
        sm = np.array([c for _, _, c in segs])
        Lcut = float(np.linalg.norm(np.diff(Rq[on], axis=0), axis=1).sum())
        C = np.array([0.5 * (a_ + b_) for a_, b_, _ in segs])[np.argsort(sm)]
        rows.append(dict(d_cm=dd * 100, cut_cm=Lcut * 100, landing_cm=Lland * 100, ease_pct=(Lland / max(Lcut, 1e-9) - 1) * 100,
                         roll_span_cm=[float(sm.min() * 100), float(sm.max() * 100)], segments=len(segs), C=C))
    return rows, dict(phi_err_on_roll_mm=float(np.abs(phi[src]).max() * 1000), t=t)


# the sleeve the lapel's outer rows land on (John: "the lapel roll is a function of both sleeves and body"). The arm's
# skin, offset by the fitted sleeve's radial ease and the layers under it (riding_habit.json derived.layers.sleeves,
# bicep: ease over beneath 4.28 cm -> 0.68 cm radial, thickness below 0.26 cm), plus half the sleeve wool (0.56 mm).
SLEEVE_OFF = 0.0068 + 0.0026 + 0.00056
# the neck and the shoulders' tops above the bodice's neckline: where the collar's stand and fall lie, and so where the
# lapel's top rows land past the bodice's edge. The skin offset by the chemise, the collar's stand and its layers
# (INFERRED: 5 mm in all).
NECK_OFF = 0.005
POSES = {'arm hanging': (0, 0), 'arm forward 30': (30, 0), 'arm out 30': (0, 30)}    # flexion, abduction (deg)


def arm_surface(V, F, Xshell, flex, abd):
    """Her right arm's skin above the elbow, outside the bodice shell, offset to the sleeve, turned rigidly about the
    shoulder joint (EXPERIMENTAL: the cap's skin and the chest are not re-solved for the pose)."""
    from scipy.spatial import cKDTree
    N = RP.vertex_normals(V, F)
    arm = (V[:, 0] < -0.165) & (V[:, 2] < -0.09) & (V[:, 2] > -0.36)
    dsh, _ = cKDTree(Xshell).query(V)
    use = arm & (dsh > 0.008)
    faces = F[use[F].all(1)]
    P = V + SLEEVE_OFF * N
    sh = V[(V[:, 0] < -0.17) & (V[:, 2] > -0.16)]
    c = np.array([sh[:, 0].max() - 0.01, np.median(sh[:, 1]), sh[:, 2].max() - 0.035])     # the joint, under the cap
    a, b = math.radians(flex), math.radians(abd)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])   # forward: hand toward -y
    Ry = np.array([[math.cos(b), 0, -math.sin(b)], [0, 1, 0], [math.sin(b), 0, math.cos(b)]])   # out: hand toward -x
    turn = (V[:, 2] < c[2]) & arm
    w = np.clip((c[2] - V[:, 2]) / 0.03, 0, 1)[:, None]          # blended over 3 cm below the joint
    Pt = (P - c) @ (Ry @ Rx).T + c
    P = np.where(turn[:, None], w * Pt + (1 - w) * P, P)
    used = np.unique(faces)
    remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    return P[used], remap[faces]


def neck_surface(V, F, Xshell, cy):
    from scipy.spatial import cKDTree
    N = RP.vertex_normals(V, F)
    top = float(Xshell[:, 2].max())
    sel = (V[:, 2] > top - 0.06) & (V[:, 2] < top + 0.06) & (np.abs(V[:, 0]) < 0.2) & (V[:, 1] < cy + 0.07)
    dsh, _ = cKDTree(Xshell).query(V)
    use = sel & (dsh > 0.006)
    faces = F[use[F].all(1)]
    used = np.unique(faces)
    remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    return (V + NECK_OFF * N)[used], remap[faces]


def landing_surface(V, F, Xshell, Tshell, cy, flex=0.0, abd=0.0, back_neck=False):
    """One connected landing surface: the body's skin over the chest, shoulders, neck and her right upper arm, pushed
    out by an offset field h. Where the bodice covers the skin, h is the measured skin-to-shell gap (front chest median
    8.9 mm, top 9.7 mm) plus the interlining and one and a half face layers (the lapel lies on the bodice's face). On the
    arm h is SLEEVE_OFF, on the neck above the neckline NECK_OFF; between them h is filled harmonically over the skin, so
    the bodice's edge has no step and no gap (the old landing, shell + separate neck and arm patches, had a 6-7 mm step
    and a seam there: 8-17% of the rows ran off it). The arm is turned as in arm_surface."""
    from scipy.spatial import cKDTree
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    N = RP.vertex_normals(V, F)
    top = float(Xshell[:, 2].max())
    region = (V[:, 2] > top - 0.30) & (V[:, 2] < top + 0.07) & (V[:, 1] < cy + 0.06) & (V[:, 0] > -0.30) & (V[:, 0] < 0.20)
    if back_neck:     # the collar's way round the back of the neck and over the shoulders' tops
        region |= (V[:, 2] > top - 0.06) & (V[:, 2] < top + 0.07) & (np.abs(V[:, 0]) < 0.20)
    faces = F[region[F].all(1)]
    used = np.unique(faces)
    remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
    Fs = remap[faces]; P = V[used]; Ns = N[used]; n = len(P)
    # the measured gap, where the skin lies under the shell (the shell's nearest point is not on its outline)
    sh = FN.Surface(Xshell, Tshell)
    h = np.full(n, np.nan)
    dsh, fi = cKDTree(sh.c).query(P)
    for i in np.where(dsh < 0.025)[0]:
        q, f = sh.project(P[i])
        if sh.border[sh.T[f]].any() and sh.off_edge(f, q):
            continue
        g = (q - P[i]) @ Ns[i]
        if 0 < g < 0.025:
            h[i] = g + T_INTER + 1.5 * T_FACE
    arm = (P[:, 0] < -0.165) & (P[:, 2] < -0.09)
    h[arm & np.isnan(h)] = SLEEVE_OFF
    neck = (P[:, 2] > top + 0.02) & np.isnan(h)
    h[neck] = NECK_OFF
    known = ~np.isnan(h)
    # harmonic fill (uniform graph Laplacian over the skin's edges)
    E = np.concatenate([Fs[:, [0, 1]], Fs[:, [1, 2]], Fs[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    u = np.where(~known)[0]; k = np.where(known)[0]
    if len(u):
        h[u] = spsolve(L[u][:, u].tocsc(), -L[u][:, k] @ h[k])
    Pl = P + h[:, None] * Ns
    # the arm's pose: the same rigid turn about the joint as arm_surface, blended over 3 cm below it
    if flex or abd:
        shv = V[(V[:, 0] < -0.17) & (V[:, 2] > -0.16)]
        c = np.array([shv[:, 0].max() - 0.01, np.median(shv[:, 1]), shv[:, 2].max() - 0.035])
        a, b = math.radians(flex), math.radians(abd)
        Rx = np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])
        Ry = np.array([[math.cos(b), 0, -math.sin(b)], [0, 1, 0], [math.sin(b), 0, math.cos(b)]])
        turn = arm & (P[:, 2] < c[2])
        w = np.clip((c[2] - P[:, 2]) / 0.03, 0, 1)[:, None]
        Pt = (Pl - c) @ (Ry @ Rx).T + c
        Pl = np.where(turn[:, None], w * Pt + (1 - w) * Pl, Pl)
    return Pl, Fs, dict(h_mm=np.percentile(h * 1000, [5, 50, 95]).round(2).tolist(), known_share=float(known.mean()),
                        verts=int(n))


def main():
    rp_out, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    d = np.load(RP.MESH)
    V, F = d['body_v'].astype(float), d['body_f'].astype(int)
    kmesh = RP._key(V, F)
    m, _, _ = RP.cached(rp_out, 'measure', RP._key(kmesh, RP._code(RP.measure_trunk)), lambda: RP.measure_trunk(V, F))
    ease, fabrics = RP.spec_ease()
    S, _, _ = RP.cached(rp_out, 'shell', RP._key(kmesh, m['R'], ease, RP.CUT, RP._code(RP.build_shell, RP.landmarks, RP.corset)),
                        lambda: RP.build_shell(V, F, m, ease, fabrics))
    rep = analyse(S, V, F, out)
    print(json.dumps(rep, indent=1))


def analyse(S, V, F, out, arm_poses=None, tag='', pins=None):
    arm_poses = POSES if arm_poses is None else arm_poses
    Xh = S['X'].copy(); Xh[np.abs(Xh[:, 0]) < 1e-3, 0] = 0.0
    Xm, Tm = FN.mirrored(Xh, S['T'])
    face = FN.Surface(FP.offset(Xm, Tm, T_INTER + T_FACE / 2), Tm)
    cy, zw = float(S['cy']), float(S['z_waist'])
    half_sh = abs(float(S['shoulder'][0]))
    front = Xh[(Xh[:, 1] < cy) & (np.abs(Xh[:, 0]) < 1e-3)]
    z_pit = float(front[:, 2].max())
    D = z_pit - zw
    # T: on the neckline edge of the shell, RATIO top_x of the half shoulder out (her right: x < 0)
    xT = -RATIO['top_x'] * half_sh
    near = Xh[(np.abs(Xh[:, 0] - xT) < 0.006) & (Xh[:, 1] < cy)]
    T = near[np.argmax(near[:, 2])]
    zB = T[2] - RATIO['rise'] * D
    L = RATIO['length'] * D
    dx = math.sqrt(max(L * L - (RATIO['rise'] * D) ** 2, 0))
    B0 = np.array([T[0] + dx, cy - 0.2, zB])                              # across toward (and past) centre front
    B, _ = face.project(B0 + np.array([0, 0.15, 0]))
    B, _ = face.project(np.array([T[0] + dx, B[1], zB]))
    # T and B pinned to the skin: at rest they are placed by the photo's ratios on the bodice, then each is tied to its
    # nearest skin vertex. In a pose (the body's vertices carried by pose_local) the same vertices give T and B, so the
    # roll moves with her chest and neck instead of with the rebuilt shell's top edge (which jumped between poses).
    from scipy.spatial import cKDTree
    if pins is None:
        _, iT = cKDTree(V).query(T); _, iB = cKDTree(V).query(B)
        pins = (int(iT), int(iB))
    Tf, _ = face.project(V[pins[0]]); B, _ = face.project(V[pins[1]])
    T = Tf
    R = geodesic(face, B, Tf)
    sroll = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))])
    Lroll = float(sroll[-1])
    W = OUTLINE[:, 1].max() * Lroll
    ref = np.array(S['shoulder'], float); ref[2] -= 0.08                    # the landing side: toward the shoulder, below it
    poses, land_info, heat = {}, {}, {}
    for pose, (fl, ab) in arm_poses.items():
        Pl, Fl, land_info[pose] = landing_surface(V, F, Xm, Tm, cy, fl, ab)
        poses[pose], heat[pose] = heat_rows(Pl, Fl, R, ref, Lroll, W)
    Pl, Fl, land_info['rest'] = landing_surface(V, F, Xm, Tm, cy)
    rows, heat['rest'] = heat_rows(Pl, Fl, R, ref, Lroll, W)
    rep_poses = poses
    tape = [t / Lroll * 100 for t in TAPE]
    turn = math.pi * (T_FACE + T_INTER) * 1000
    rep = dict(units='cm', neck_pit_to_waist_cm=D * 100, half_shoulder_cm=half_sh * 100,
               T=(T * 100).tolist(), B=(B * 100).tolist(), roll_cm=Lroll * 100, lapel_top_edge_cm=W * 100,
               rows_bodice_only=[{k: v for k, v in r.items() if k != 'C'} for r in rows],
               rows_with_sleeve={p: [{k: v for k, v in r.items() if k != 'C'} for r in rr] for p, rr in rep_poses.items()},
               tape_shortening_pct=tape, wool_set_pct=[s * 100 for s in SET],
               turn_of_cloth_upper_lapel_mm=turn, landing=land_info, heat=heat, pins=list(pins),
               rows_method='geodesic level sets, heat method (sphere test: within 1 point of ease to d 4 cm, 4.6 points at 5 cm; the first row, d under the 5 mm source error, is unreliable)',
               flags='placement STYLE (habit photo ratios); tape sourced; set and turn INFERRED')
    rep['_R'] = R
    rep['_rows'] = rows
    rep['_poses'] = rep_poses
    if not tag:
        json.dump({k: v for k, v in rep.items() if not k.startswith('_')}, open(os.path.join(out, 'lapel.json'), 'w'), indent=1)
        draw(S, R, rows, rep_poses, out)
    return {k: v for k, v in rep.items() if not k.startswith('_')} if not tag else rep


def draw(S, R, rows, poses, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.5))
    X = S['X']
    a = ax[0]
    a.scatter(X[:, 0] * 100, X[:, 2] * 100, s=0.3, c='0.85')
    a.plot(R[:, 0] * 100, R[:, 2] * 100, 'k-', lw=2, label='roll line')
    for r in poses['arm hanging']:
        C = r['C']
        a.plot(C[:, 0] * 100, C[:, 2] * 100, '-', lw=1, label='row %.1f cm (with sleeve, arm hanging)' % r['d_cm'])
    for r in rows:
        C = r['C']
        a.plot(C[:, 0] * 100, C[:, 2] * 100, ':', lw=0.8, color='0.4')
    a.set_aspect('equal'); a.legend(fontsize=7)
    a.set_title('lapel landing rows: solid with the sleeve, dotted bodice only (front view)', fontsize=9)
    a.set_xlim(-22, 6); a.set_ylim(-30, -4)
    a = ax[1]
    a.plot([r['d_cm'] for r in rows], [r['ease_pct'] for r in rows], 'k:', marker='o', label='bodice only (runs into the armhole)')
    for p, rr in poses.items():
        a.plot([r['d_cm'] for r in rr], [r['ease_pct'] for r in rr], 'o-', label='with sleeve, %s' % p)
    Lroll = float(np.linalg.norm(np.diff(R, axis=0), axis=1).sum())
    t0, t1 = [t / Lroll * 100 for t in TAPE]
    a.axhspan(t0, t1, color='tab:blue', alpha=0.2, label='roll-line tape 1/2 to 3/4 in (sourced)')
    a.axhspan(t1, t1 + SET[1] * 100, color='tab:orange', alpha=0.15, label='+ wool set, up to 6 % (inferred)')
    a.set_xlabel('row distance from the roll line (cm)'); a.set_ylabel('landing row longer than its cut (%)')
    a.set_ylim(-10, 80); a.legend(fontsize=7)
    a.set_title('lapel row ease needed, by arm pose', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'lapel.png'), dpi=90)
    plt.close(fig)


if __name__ == '__main__':
    main()
