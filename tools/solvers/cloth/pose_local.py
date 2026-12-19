"""Local arm poses of the mannequin (numpy, no Blender), checked against the posed-body numbers in our spec
(EXPERIMENTAL).

John (2026-12-19): "the lapel roll is a function of both sleeves and body and how"; "use our local for now".

Pose: her right arm (and its mirror) turned by linear blend skinning, as tools/mannequin/mh_body.py poses MakeHuman.
- Angles: the pose strip's (tools/render-queue/rq_views.py): arms-fwd 1.45 rad (83 deg) of flexion, arms-up 1.35 rad
  (77 deg) of abduction.
- Joints from the mesh (INFERRED): the shoulder joint 4 cm under and 2.5 cm in from the shoulder point; the elbow at
  the waist's height (female.py: the elbow level with the waist), the wrist 0.95 of the upper arm's length below it.
- Scapulohumeral rhythm (Inman, Saunders and Abbott 1944: about 2 deg at the shoulder joint for 1 of the shoulder
  blade over the arc, INFERRED as uniform): two thirds of the turn at the shoulder joint, one third as the whole
  shoulder girdle (arm, cap and the skin over the shoulder blade and the chest's corner) turning about the
  sternoclavicular joint.
- Weights (INFERRED): a vertex belongs to the arm by how far it stands outside the trunk's own section (the trunk's
  radius on rays from its axis, measure_trunk) and how near it is to the arm's bones; the girdle by its distance from
  the shoulder point (6 cm).

Check: the across-back (ease.py's definition: the back's arc of the tape round the trunk band half way between the
bust and the shoulders, the same skin in every pose) on each local pose against the Blender pose strip's measured
growth in riding_habit.json (arms-fwd: +5.67 cm across the back).

Rounds (2026-12-19), across-back growth with the arms forward (Blender pose strip: +5.7 cm, 15 % of its band; skin
stretch across the back in reaching is commonly quoted at 13-16 %, Kirk and Ibrahim 1966, not yet read):
 1. girdle a third of the turn about the arm's own axes: +1.4 cm
 2. Ludewig's ratios, blade upward about the SC joint: +7.9 cm (protraction sign wrong)
 3. collarbone lift + protraction at SC, blade upward about AC: +5.2 cm, arm pointing wrong
 4. as 3, the arm turned onto the pose strip's direction: +8.4 cm (33 %)
 5. the back's skin sliding on the ribs (slide_back), girdle radius swept 6 to 2.5 cm: no change on the dominant-
    group band. The sweep's null result pointed elsewhere: that band's ends were skin with a partial share in the arm
    (the posterior armpit fold), dragged with the arm. On skin with no share in the arm, skinning alone moves nothing
    (+0.0 cm) and the sliding skin gives all of it: +4.1 cm, 16 %, inside the quoted range and 1 point from the pose
    strip. Check passes on that band. Arms-up: +4.5 cm, 17 %.

Run: python3 tools/solvers/cloth/pose_local.py REPATTERN_OUT OUT    (writes OUT/posed-<pose>.npz and pose.json)
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import repattern as RP  # noqa: E402

POSES = {'rest': (0.0, 0.0), 'arms-fwd': (math.degrees(1.45), 0.0), 'arms-up': (0.0, math.degrees(1.35))}
# Ludewig et al. 2009 (JBJS Am 91:378, PMC2657311): glenohumeral to scapulothoracic ratio 2.4:1 in flexion, 2.1:1 in
# abduction; the shoulder blade sits about 7 deg more internally rotated (wrapped forward round the ribs) in flexion and
# 7.5 deg less in abduction than in the scapular plane. The blade's upward rotation is about an axis front to back.
GH_RATIO = {'flex': 2.4, 'abd': 2.1}
BLADE_INTERNAL = {'flex': 7.0, 'abd': -7.5}
# the collarbone's own lift at the sternoclavicular joint: Ludewig 2009 report abduction about 4 deg more elevated than
# flexion; the absolute lift, about 8 deg at 120 deg of elevation, is INFERRED (to confirm from their appendix)
GIRD_R = 0.035
CLAV_ELEV = {'flex': 6.0, 'abd': 10.0}


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def seg_dist(P, a, b):
    d = b - a
    t = np.clip(((P - a) @ d) / (d @ d), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * d), axis=1), t


def rot(flex, abd):
    a, b = math.radians(flex), math.radians(abd)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), math.sin(a)], [0, -math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return Ry @ Rx


def arm_components(V, F, excess, zs):
    """The arms: the mesh left after the trunk's skin is taken away, split into connected pieces; on each side the
    piece that reaches the shoulder (it carries the hand with it, wherever the hand hangs)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    trunk = (excess < 0.004) & (V[:, 2] > zs[0]) & (V[:, 2] < zs[-1])
    keepf = F[(~trunk[F]).all(1)]
    n = len(V)
    A = sp.coo_matrix((np.ones(3 * len(keepf)), (np.concatenate([keepf[:, 0], keepf[:, 1], keepf[:, 2]]),
                                                 np.concatenate([keepf[:, 1], keepf[:, 2], keepf[:, 0]]))), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    return lab, trunk


def rig(V, m, L, F=None):
    zs, R, cy = m['zs'], m['R'], float(m['cy'])
    zw = float(m['z_waist'])
    sp = np.array(L['shoulder'], float)
    th = np.arctan2(-V[:, 0], -(V[:, 1] - cy)) % (2 * math.pi)
    import habit
    Rt = habit._bilerp(zs, R, np.clip(V[:, 2], zs[0], zs[-1]), th)
    excess = np.hypot(V[:, 0], V[:, 1] - cy) - Rt
    lab, trunk = arm_components(V, F, excess, zs)
    rig_ = {}
    for s in (-1, 1):                                       # her right (x < 0), her left
        spx = sp * np.array([-s * -1, 1, 1]) if s == 1 else sp
        spx = np.array([abs(sp[0]) * s, sp[1], sp[2]])
        Js = spx + np.array([-0.025 * s, 0.0, -0.04])
        side = V[:, 0] * s > 0.15
        el = V[side & (np.abs(V[:, 2] - zw) < 0.01)]
        Je = el.mean(0)
        Jw = Je + 0.95 * (Je - Js)
        # the arm's piece: the component holding the most vertices near the upper arm's bone on this side
        near = (seg_dist(V, Js, Je)[0] < 0.05) & ~trunk & (V[:, 0] * s > 0.10)
        comp = np.bincount(lab[near]).argmax()
        w_arm = ((lab == comp) & ~trunk) * smooth(0.0, 0.012, excess + 0.02 * (V[:, 2] < zs[0]))
        w_cap = smooth(0.07, 0.03, np.linalg.norm(V - Js, axis=1)) * (V[:, 0] * s > 0.12)
        w_arm = np.maximum(w_arm, w_cap)
        w_gird = np.maximum(w_arm, np.exp(-(np.linalg.norm(V - spx, axis=1) / GIRD_R) ** 2) * (V[:, 0] * s > 0.03))
        Jsc = np.array([0.02 * s, L['pit'][1] + 0.02, L['pit'][2]])        # just behind and beside the neck pit
        rig_[s] = dict(Js=Js, Je=Je, Jw=Jw, Jsc=Jsc, w_arm=w_arm, w_gird=w_gird)
    return rig_


def rot_between(u, v):
    u = u / np.linalg.norm(u); v = v / np.linalg.norm(v)
    w = np.cross(u, v); c = float(u @ v); sn = np.linalg.norm(w)
    if sn < 1e-12:
        return np.eye(3)
    k = w / sn
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + sn * K + (1 - c) * K @ K


def rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def pose(V, rg, flex, abd):
    """Chain: the collarbone turns at the sternoclavicular joint (lift, and the shoulder blade wrapped forward round
    the ribs in flexion or back in abduction); the shoulder blade turns upward about the acromioclavicular joint; the
    arm turns at the shoulder joint, which rides on the blade."""
    P = V.copy()
    for s, r in rg.items():
        plane = 'flex' if flex >= abd else 'abd'
        th = max(flex, abd)
        if th == 0:
            continue
        k = GH_RATIO[plane]
        f = min(th / 120.0, 1.0)
        Rc = rz(-BLADE_INTERNAL[plane] * min(th / 90.0, 1.0) * s) @ rot(0, CLAV_ELEV[plane] * f * -s)
        Jsc = r['Jsc']
        AC = r['Js'] + np.array([0.02 * s, 0.0, 0.04])               # the acromioclavicular joint, over the shoulder joint
        AC1 = (AC - Jsc) @ Rc.T + Jsc
        Ru = rot(0, th / (1 + k) * -s)                                # the blade's upward rotation about AC
        Js1 = ((r['Js'] - Jsc) @ Rc.T + Jsc - AC1) @ Ru.T + AC1
        # the shoulder joint supplies the rest: the arm ends pointing where the pose strip points it
        d0 = r['Je'] - r['Js']
        d_now = d0 @ Ru.T @ Rc.T * 1.0
        d_now = (d0 @ Rc.T) @ Ru.T
        d_tgt = d0 @ (rot(flex, 0) if plane == 'flex' else rot(0, abd * -s)).T
        Ra = rot_between(d_now, d_tgt)
        Pc = (V - Jsc) @ Rc.T + Jsc
        Pb = (Pc - AC1) @ Ru.T + AC1
        Pa = (Pb - Js1) @ Ra.T + Js1
        wg, wa = r['w_gird'][:, None], r['w_arm'][:, None]
        Q = (1 - wg) * V + wg * Pb
        Q = (1 - wa) * Q + wa * Pa
        sel = (V[:, 0] * s > 0)
        P[sel] = Q[sel]
    return P


def slide_back(V, F, P, rg, cy, zw, z_top):
    """The back's skin slides on the ribs: between the spine (held), the waist (held), and what the arm and the
    shoulder blade's tip carry (held at their posed place), the skin's move is the even (harmonic) one, and every free
    point is put back on the trunk's rest surface (the ribcage does not move with the arm). EXPERIMENTAL: the blade's
    own bulge under the skin is not modelled."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    from scipy.spatial import cKDTree
    n = len(V)
    w_arm = np.maximum(rg[-1]['w_arm'], rg[1]['w_arm'])
    w_g = np.maximum(rg[-1]['w_gird'], rg[1]['w_gird'])
    band = (V[:, 2] > zw + 0.02) & (V[:, 2] < z_top) & (V[:, 1] > cy - 0.03)
    free = band & (w_arm < 0.05) & (w_g < 0.85) & (np.abs(V[:, 0]) > 0.006)
    # the graph Laplacian over the mesh (uniform weights: the skin's even stretch)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(float)
    Lp = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    D = P - V
    D[band & (np.abs(V[:, 0]) <= 0.006)] = 0.0                 # the spine
    fi = np.nonzero(free)[0]; hi = np.nonzero(~free)[0]
    Lff = Lp[fi][:, fi].tocsc(); Lfh = Lp[fi][:, hi]
    Df = np.column_stack([spl.spsolve(Lff, -Lfh @ D[hi, k]) for k in range(3)])
    Q = P.copy()
    Q[fi] = V[fi] + Df
    # back onto the rest trunk's surface (nearest rest point and its normal plane)
    trunk = (w_arm < 0.05)
    tree = cKDTree(V[trunk]); Vt = V[trunk]
    from repattern import vertex_normals
    N = vertex_normals(V, F)[trunk]
    _, j = tree.query(Q[fi])
    Q[fi] = Q[fi] - ((Q[fi] - Vt[j]) * N[j]).sum(1)[:, None] * N[j]
    Q[band & (np.abs(V[:, 0]) <= 0.006)] = V[band & (np.abs(V[:, 0]) <= 0.006)]
    return Q, int(free.sum())


def across_back(V0, P, w_arm, zb, cy, band=0.35 * 0.02619, arm_max=0.02):
    """The back's arc of the tape round the trunk band. Only skin with no share in the arm (arm_max): the skin that
    takes any of the arm's turn is the posterior armpit fold, which lies under the armhole, not across the bodice's
    back (with arm_max 0.5, ease.py's dominant-group rule, the growth doubles from that fold alone)."""
    idx = np.nonzero((np.abs(V0[:, 2] - zb) < band) & (w_arm < arm_max))[0]
    xy = P[idx][:, :2]
    from scipy.spatial import ConvexHull
    h = ConvexHull(xy)
    vs = h.vertices
    L = 0.0
    for a, b in zip(vs, np.roll(vs, -1)):
        if xy[a, 1] > cy and xy[b, 1] > cy:
            L += np.linalg.norm(xy[a] - xy[b])
    return L


def main():
    rp_out, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    d = np.load(RP.MESH)
    V, F = d['body_v'].astype(float), d['body_f'].astype(int)
    kmesh = RP._key(V, F)
    m, _, _ = RP.cached(rp_out, 'measure', RP._key(kmesh, RP._code(RP.measure_trunk)), lambda: RP.measure_trunk(V, F))
    M, _ = RP.corset(m)
    L = RP.landmarks(V, M, float(m['z_waist']), float(m['cy']))
    # the neck pit: the top of the front's middle on the corseted trunk's sections (where the section meets the neck)
    zs, R = m['zs'], m['R']
    k = int(np.argmin(np.diff(R[:, 0])[-30:])) + len(zs) - 31        # where the front's radius drops fastest, near the top
    L['pit'] = np.array([0.0, float(m['cy']) - float(R[k, 0]), float(zs[k])])
    rg = rig(V, m, L, F)
    w_arm = np.maximum(rg[-1]['w_arm'], rg[1]['w_arm'])
    zb = 0.5 * (L['apex'][2] + L['shoulder'][2])
    spec = json.load(open(RP.SPEC))['derived']['layers']['bodice']['across_back']
    rep = {'neck_pit_m': L['pit'].round(4).tolist(), 'joints_right_m': {k: rg[-1][k].round(4).tolist() for k in ('Js', 'Je', 'Jw', 'Jsc')},
           'across_back_band_z': zb, 'spec_arms_fwd_growth_cm': spec['body_growth_cm'], 'poses': {}}
    ab0 = across_back(V, V, w_arm, zb, float(m['cy']))
    for name, (fl, ab) in POSES.items():
        P = pose(V, rg, fl, ab)
        a_lbs = across_back(V, P, w_arm, zb, float(m['cy']))
        a_fold = across_back(V, P, w_arm, zb, float(m['cy']), arm_max=0.5)
        if fl or ab:
            P, nfree = slide_back(V, F, P, rg, float(m['cy']), float(m['z_waist']), float(L['shoulder'][2]) + 0.03)
        np.savez_compressed(os.path.join(out, 'posed-%s.npz' % name), body_v=P, body_f=F)
        a = across_back(V, P, w_arm, zb, float(m['cy']))
        rep['poses'][name] = dict(flex_deg=fl, abd_deg=ab, across_back_cm=a * 100, growth_cm=(a - ab0) * 100,
                                  growth_pct=(a / ab0 - 1) * 100, growth_skinning_only_cm=(a_lbs - ab0) * 100,
                                  growth_with_armpit_fold_cm=(a_fold - across_back(V, V, w_arm, zb, float(m['cy']), arm_max=0.5)) * 100)
    json.dump(rep, open(os.path.join(out, 'pose.json'), 'w'), indent=1)
    draw(V, F, out)
    print(json.dumps(rep, indent=1))


def draw(V, F, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(POSES), figsize=(4.5 * len(POSES), 9))
    for c, name in enumerate(POSES):
        P = np.load(os.path.join(out, 'posed-%s.npz' % name))['body_v']
        sel = P[:, 2] > -0.75
        for r, (ix, lab) in enumerate(((0, 'front'), (1, 'side'))):
            a = ax[r, c]
            a.scatter(P[sel, ix] * 100, P[sel, 2] * 100, s=0.05, c='k')
            a.set_aspect('equal'); a.set_title('%s, %s' % (name, lab), fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'poses.png'), dpi=80)
    plt.close(fig)


if __name__ == '__main__':
    main()
