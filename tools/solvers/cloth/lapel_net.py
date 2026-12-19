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


def rows_for(land, R, ref, sroll, Lroll, W):
    rows = []
    for frac in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85):
        dd = frac * W
        on = sroll / Lroll >= dd / W
        if on.sum() < 3:
            continue
        Rs = R[on]
        hit = np.zeros(len(Rs), bool)
        C = walk(land, Rs, ref, dd, hit=hit)
        Lland = float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum())
        Lcut = float(np.linalg.norm(np.diff(Rs, axis=0), axis=1).sum())
        rows.append(dict(d_cm=dd * 100, cut_cm=Lcut * 100, landing_cm=Lland * 100, ease_pct=(Lland / Lcut - 1) * 100,
                         off_edge_share=float(hit.mean()), C=C))
    return rows


def walk(surf, R, side_ref, d, steps=20, hit=None):
    out = []
    for k in range(len(R)):
        q, f = surf.project(R[k]); n = surf.n[f]
        tg = R[min(k + 1, len(R) - 1)] - R[max(k - 1, 0)]; tg -= (tg @ n) * n; tg /= np.linalg.norm(tg)
        sd = np.cross(n, tg); sd *= np.sign(sd @ (side_ref - q)) or 1
        x = q
        for _ in range(steps):
            x, f = surf.project(x + sd * d / steps)
            if hit is not None and surf.border[surf.T[f]].any() and surf.off_edge(f, x):
                hit[k] = True
            n2 = surf.n[f]; t2 = tg - (tg @ n2) * n2; s2 = np.cross(n2, t2); s2 /= np.linalg.norm(s2)
            sd = s2 * np.sign(s2 @ sd)
        out.append(x)
    return np.array(out)


# the sleeve the lapel's outer rows land on (John: "the lapel roll is a function of both sleeves and body"). The arm's
# skin, offset by the fitted sleeve's radial ease and the layers under it (riding_habit.json derived.layers.sleeves,
# bicep: ease over beneath 4.28 cm -> 0.68 cm radial, thickness below 0.26 cm), plus half the sleeve wool (0.56 mm).
SLEEVE_OFF = 0.0068 + 0.0026 + 0.00056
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


def analyse(S, V, F, out, arm_poses=None, tag=''):
    arm_poses = POSES if arm_poses is None else arm_poses
    Xh = S['X'].copy(); Xh[np.abs(Xh[:, 0]) < 1e-3, 0] = 0.0
    Xm, Tm = FN.mirrored(Xh, S['T'])
    face = FN.Surface(FP.offset(Xm, Tm, T_INTER + T_FACE / 2), Tm)
    Xland = FP.offset(Xm, Tm, T_INTER + T_FACE + T_FACE / 2)                   # where the turned lapel lies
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
    Tf, _ = face.project(T)
    R = geodesic(face, B, Tf)
    sroll = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))])
    Lroll = float(sroll[-1])
    W = RATIO['top_edge'] * Lroll
    ref = np.array(S['shoulder'], float); ref[2] -= 0.08                    # the landing side: toward the shoulder, below it
    poses = {}
    for pose, (fl, ab) in arm_poses.items():
        Pa, Ta = arm_surface(V, F, Xh, fl, ab)
        land = FN.Surface(np.vstack([Xland, Pa]), np.vstack([Tm, Ta + len(Xland)]))
        poses[pose] = rows_for(land, R, ref, sroll, Lroll, RATIO['top_edge'] * Lroll)
    land0 = FN.Surface(Xland, Tm)
    rows = rows_for(land0, R, ref, sroll, Lroll, RATIO['top_edge'] * Lroll)
    W = RATIO['top_edge'] * Lroll
    rep_poses = poses
    tape = [t / Lroll * 100 for t in TAPE]
    turn = math.pi * (T_FACE + T_INTER) * 1000
    rep = dict(units='cm', neck_pit_to_waist_cm=D * 100, half_shoulder_cm=half_sh * 100,
               T=(T * 100).tolist(), B=(B * 100).tolist(), roll_cm=Lroll * 100, lapel_top_edge_cm=W * 100,
               rows_bodice_only=[{k: v for k, v in r.items() if k != 'C'} for r in rows],
               rows_with_sleeve={p: [{k: v for k, v in r.items() if k != 'C'} for r in rr] for p, rr in rep_poses.items()},
               tape_shortening_pct=tape, wool_set_pct=[s * 100 for s in SET],
               turn_of_cloth_upper_lapel_mm=turn,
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
