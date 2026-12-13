"""The MakeHuman body warped onto the Blender body, joined to the creator head by MakeHuman's own neck (John 2026-12-13:
"Warp the makehuman body for it", "keep most of the same proportions"; after rejection 699, the loft's "Bad join").

Why: the creator head is MakeHuman's head wrapped onto the creator's (blender/face/wrap_head.py), and MakeHuman's head
and body are one mesh. Its neck was modelled for that head, so warped onto our body it carries the head into the
shoulders the way the head expects, where the Blender neck was built for the old Blender head.

    python3 tools/mannequin/mh_body.py OUT_DIR [--mh base.obj] [--quick]

Stages, cached under OUT_DIR/cache, each keyed on its own inputs:
  mh        MakeHuman's base mesh, group 'body' (quads, CC0, makehumancommunity/makehuman data/3dobjs/base.obj), and its
            joint centres (the means of its 'joint-*' helper groups), in millimetres, z up, facing -y
  target    the Blender body's skin (mannequin-v14 'Skin body', frame 1) and its joints (the rig's empties), and the
            creator head (the wrap, as sculpted) placed on it by mannequin.fit, all in millimetres
  pose      MakeHuman posed and proportioned onto the Blender joints: the trunk by the affine that takes its pelvis,
            hips, neck and shoulders onto ours (least squares), each limb bone by the rotation and length that take its
            two joints onto ours, blended by distance to the bones (linear blend skinning). The proportions are the
            Blender body's: John, "keep most of the same proportions".
  nicp      optimal-step non-rigid ICP (Amberg, Romdhani, Vetter 2007), as wrap_head.py runs it: one affine per point, a
            stiffness on neighbours' difference stepping down, closest points with distance and normal rejection. The
            target is the creator head above its neck cut and the Blender skin below its neck cap; between the two the
            neck has no target and follows MakeHuman's own shape under the stiffness.
Writes OUT_DIR/mh-body.npz (V mm, Q quads), OUT_DIR/mh-body.json (the log and the gaps) and clay views.
"""
import argparse
import glob
import json
import os
import pickle
import subprocess
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mannequin as MQ  # noqa: E402
import nape as NP  # noqa: E402
import loft_skin as LS  # noqa: E402
SC = MQ.SC

MH_OBJ = '/tmp/mh_base.obj'
MH_URL = 'https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/3dobjs/base.obj'
MH_MM = 100.0                     # MakeHuman's units are decimetres (base mesh 16.7 tall: a 167 cm woman-man average)
ALPHAS = (50, 20, 8, 3, 1.5)
# The head's cut for this body (y, z HH, front and back): behind, higher than loft_skin's, above the band where the
# creator's back drops straight to its stump (z 0.22 to 0.35, measured on the neck sheet), so MakeHuman's own skull
# base and nape carry the head down into the neck there (round 1 kept the creator's straight back and left a ledge).
MH_HEAD_CUT_FRONT, MH_HEAD_CUT_BACK = (-0.11, -0.05), (0.38, 0.42)
# Under that cut the target is empty down to the body's neck (BODY_CUT): MakeHuman's own skull base, carried by the
# NICP stiffness from the fitted cranium above it, is the nape. Round 3 used the Blender head's skull base there, but it
# is 34 mm narrower than the creator's head at mastoid height (85 vs 119 mm at z 60 mm, section sheet), which pinched
# the neck in under the skull and showed as a ledge from behind.
SKULL_BASE_TARGET = False
# The Blender skin is the target only below the neck's base (the NeckBase joint, 2.74 units = 65 mm = 0.30 HH under the
# chin, at the clavicles), not from just under the chin as loft_skin's BODY_CUT: the Blender neck was built for the
# Blender head, and holding MakeHuman's neck to it left only a 20 to 40 mm free band under the creator head, which
# bunched into flaps and cords. MakeHuman's own neck now runs from the creator head to the shoulders.
MH_BODY_CUT_FRONT, MH_BODY_CUT_BACK = (-0.23, -0.36), (0.17, -0.30)
# The join is on that cut, where the fitted MakeHuman head lies on the creator's (0.2 to 1 mm median within 10 mm
# above it at the back, front and sides): above it the creator head, below it MakeHuman's own head, skull base and
# neck, one surface with no ring at the neck (John: "use MakeHuman's head").
REJECT_MM, REJECT_DOT = 25.0, 0.2
BONES = [  # (name, MakeHuman joint a, b; Blender joint a, b)
    ('upperarm.L', 'l-shoulder', 'l-elbow', 'Shoulder.L', 'Elbow.L'),
    ('forearm.L', 'l-elbow', 'l-hand', 'Elbow.L', 'Wrist.L'),
    ('upperarm.R', 'r-shoulder', 'r-elbow', 'Shoulder.R', 'Elbow.R'),
    ('forearm.R', 'r-elbow', 'r-hand', 'Elbow.R', 'Wrist.R'),
    ('thigh.L', 'l-upper-leg', 'l-knee', 'Hip.L', 'Knee.L'),
    ('shin.L', 'l-knee', 'l-ankle', 'Knee.L', 'Ankle.L'),
    ('thigh.R', 'r-upper-leg', 'r-knee', 'Hip.R', 'Knee.R'),
    ('shin.R', 'r-knee', 'r-ankle', 'Knee.R', 'Ankle.R'),
]
TRUNK_MH = ['pelvis', 'l-upper-leg', 'r-upper-leg', 'neck', 'l-shoulder', 'r-shoulder']
TRUNK_BL = ['Pelvis', 'Hip.L', 'Hip.R', 'NeckBase', 'Shoulder.L', 'Shoulder.R']


def load_mh(path):
    V, faces, groups, cur = [], {}, {}, None
    for line in open(path):
        if line.startswith('v '):
            V.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('g '):
            cur = line.split()[1]
        elif line.startswith('f '):
            faces.setdefault(cur, []).append([int(t.split('/')[0]) - 1 for t in line.split()[1:]])
    V = np.array(V)
    V = np.c_[V[:, 0], -V[:, 2], V[:, 1]] * MH_MM                 # (y up, z forward) -> (z up, facing -y)
    Q = np.array(faces['body'])
    J = {g[6:]: V[np.unique(np.array(f))].mean(0) for g, f in faces.items() if g.startswith('joint-')}
    used = np.unique(Q); remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
    return dict(V=V[used], Q=remap[Q], J=J)


def blender_target(mannequin, nape):
    B = pickle.load(open(sorted(glob.glob(os.path.join(mannequin, 'cache', 'body_export-*.pkl')), key=os.path.getmtime)[-1], 'rb'))
    joints = json.loads(subprocess.run([sys.executable, '-c', JOINTS_PY, MQ.BODY_BLEND], capture_output=True, text=True).stdout.strip().splitlines()[-1])
    d, b = pickle.load(open(sorted(glob.glob(os.path.join(nape, 'cache', 'inputs-*.pkl')), key=os.path.getmtime)[-1], 'rb'))
    F = pickle.load(open(sorted(glob.glob(os.path.join(nape, 'cache', 'fit-*.pkl')), key=os.path.getmtime)[-1], 'rb'))
    mm = F['mm_per_unit']
    H = (NP.wrap_to_hair(d['V'], b) - F['c']) * F['s'] + F['t']               # head frame -> body units
    hf = np.r_[d['Q'][:, [0, 1, 2]], d['Q'][:, [0, 2, 3]], d['Tr']]; hf = hf[d['lab'][hf].max(1) == 0]
    # the head above its neck cut, the skin below its neck cap (loft_skin's planes, in the head frame)
    Hh = NP.wrap_to_hair(d['V'], b)
    hkeep = (Hh[hf][:, :, 2] > LS.plane_z(MH_HEAD_CUT_FRONT, MH_HEAD_CUT_BACK, Hh[hf][:, :, 1])).all(1)
    Bv = B['Skin body/v']; Bh = MQ.to_head(Bv, F); bf = B['Skin body/f']
    bkeep = (Bh[bf][:, :, 2] < LS.plane_z(MH_BODY_CUT_FRONT, MH_BODY_CUT_BACK, Bh[bf][:, :, 1])).all(1)
    Sv = MQ.to_head(B['Head shape/v'], F); sf = B['Head shape/f']; Sc = Sv[sf].mean(1)
    skeep = (Sc[:, 2] <= LS.plane_z(MH_HEAD_CUT_FRONT, MH_HEAD_CUT_BACK, Sc[:, 1])) & \
            (Sc[:, 2] >= LS.plane_z(MH_BODY_CUT_FRONT, MH_BODY_CUT_BACK, Sc[:, 1])) & (Sc[:, 1] > 0.0)
    # (the skull base joins the target's body part: its points are added after the body's)
    BF2 = np.r_[bf[bkeep], sf[skeep] + len(Bv)] if SKULL_BASE_TARGET else bf[bkeep]; Bv2 = np.r_[Bv, B['Head shape/v']]
    J = {k: np.array(v) * mm for k, v in joints.items()}
    J['NeckBase'] = np.array([0.0, 0.0, 50.68]) * mm
    return dict(HV=H * mm, HF=hf[hkeep], BV=Bv2 * mm, BF=BF2, J=J, mm=mm, fit=F)


JOINTS_PY = r'''
import bpy, json, sys, io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    bpy.ops.wm.open_mainfile(filepath=sys.argv[1]); bpy.context.scene.frame_set(1)
print(json.dumps({o.name: list(o.matrix_world.translation) for o in bpy.data.objects if o.type == 'EMPTY'}))
'''


def similarity_fit(A, B):
    """s, R, t minimising |s R A + t - B| (Umeyama 1991)."""
    ma, mb = A.mean(0), B.mean(0); X, Y = A - ma, B - mb
    U, S, Vt = np.linalg.svd(Y.T @ X); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / (X ** 2).sum()
    return s, R, mb - s * ma @ R.T


def seg_dist(P, a, b):
    ab = b - a; t = np.clip(((P - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1), t


def rot_between(u, v):
    u = u / np.linalg.norm(u); v = v / np.linalg.norm(v); c = np.cross(u, v); s = np.linalg.norm(c); d = u @ v
    if s < 1e-9:
        return np.eye(3)
    K = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]]) / s
    return np.eye(3) + s * K + (1 - d) * K @ K


def pose(M, T):
    V, J, TJ = M['V'], M['J'], T['J']
    A = np.array([J[k] for k in TRUNK_MH]); Bt = np.array([TJ[k] for k in TRUNK_BL])
    # the trunk: both figures stand upright facing -y, so no turn: a scale across (x) and one up (z) about the joints'
    # centres, fitted by least squares; front to back the across scale (the joints all lie in one plane)
    ca, cb = A.mean(0), Bt.mean(0); sx = np.sum((A[:, 0] - ca[0]) * (Bt[:, 0] - cb[0])) / np.sum((A[:, 0] - ca[0]) ** 2)
    sz = np.sum((A[:, 2] - ca[2]) * (Bt[:, 2] - cb[2])) / np.sum((A[:, 2] - ca[2]) ** 2)
    Sd = np.array([sx, sx, sz])
    trunk = lambda P: cb + (P - ca) * Sd
    # the head and neck: by similarity onto the creator head (rigid ICP with scale, MakeHuman's head above its neck
    # joint onto the creator head's surface), the start from the trunk's map
    hsel = V[:, 2] > J['neck'][2]
    Ph = trunk(V[hsel]); tree = cKDTree(T['HV'])
    s_, R_, t_ = 1.0, np.eye(3), np.zeros(3)
    for _ in range(40):
        Y = s_ * Ph @ R_.T + t_
        _, j = tree.query(Y)
        s_, R_, t_ = similarity_fit(Ph, T['HV'][j])
    headmap = lambda P: s_ * trunk(P) @ R_.T + t_
    outs, ws = [trunk(V)], [np.ones(len(V)) * 1e-3]
    # each limb bone: the chain's transforms composed from the root, so a forearm follows its upper arm
    Tm = {}
    for name, ma, mb, ba, bb in BONES:
        pa, pb = J[ma], J[mb]; qa, qb = TJ[ba], TJ[bb]
        R = rot_between(pb - pa, qb - qa); s = np.linalg.norm(qb - qa) / np.linalg.norm(pb - pa)
        Tm[name] = (pa, qa, R, s)
    dmin = np.full(len(V), np.inf)
    D = {}
    for name, ma, mb, ba, bb in BONES:
        d, t = seg_dist(V, J[ma], J[mb]); D[name] = d
    trunk_d = np.min([seg_dist(V, J['pelvis'], J['neck'])[0]] + [seg_dist(V, J[a], J[b])[0] for a, b in
                     (('l-shoulder', 'r-shoulder'), ('l-upper-leg', 'r-upper-leg'))], axis=0)
    names = [b[0] for b in BONES]
    allD = np.c_[trunk_d, np.stack([D[n] for n in names], 1)]
    sig = 30.0                                                            # mm: the blend's width round each bone
    W = np.exp(-((allD - allD.min(1, keepdims=True)) / sig) ** 2)
    # (the hands below the wrist and the feet below the ankle go with their last bone)
    W /= W.sum(1, keepdims=True)
    wh = NP.smoothstep(J['neck'][2] - 60.0, J['neck'][2] + 20.0, V[:, 2])[:, None]     # (head: above the neck joint)
    P = W[:, :1] * ((1 - wh) * trunk(V) + wh * headmap(V))
    for k, n in enumerate(names):
        pa, qa, R, s = Tm[n]
        P += W[:, k + 1:k + 2] * (qa + s * (V - pa) @ R.T)
    return dict(V=P, Q=M['Q'])


def vnorm(V, F):
    N = np.zeros_like(V); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def tris(Q):
    return np.r_[Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]


def nicp(S, T, alphas, log=print):
    V0 = S['V']; Q = S['Q']; n = len(V0)
    E = np.unique(np.sort(np.r_[Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]], 1), axis=0); m = len(E)
    M = sp.coo_matrix((np.r_[-np.ones(m), np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[E[:, 0], E[:, 1]])), shape=(m, n)).tocsr()
    MG = sp.kron(M, sp.diags([1.0, 1.0, 1.0, 100.0])).tocsr()          # (gamma: translation in mm against the affine)
    Vh = np.c_[V0, np.ones(n)]
    D = sp.csr_matrix((Vh.ravel(), (np.repeat(np.arange(n), 4), np.arange(4 * n))), shape=(n, 4 * n))
    TV = np.r_[T['HV'], T['BV']]; TF = np.r_[T['HF'], T['BF'] + len(T['HV'])]
    on = np.unique(TF); TN = vnorm(TV, TF); tree = cKDTree(TV[on])
    X = np.tile(np.r_[np.eye(3), np.zeros((1, 3))], (n, 1)); rep = []
    for a in alphas:
        for it in range(5):
            V = D @ X; N = vnorm(V, tris(Q))
            d, j = tree.query(V); j = on[j]; U = TV[j]
            ok = (d < REJECT_MM) & ((N * TN[j]).sum(1) > REJECT_DOT); w = ok.astype(float)
            A = sp.vstack([a * MG, sp.diags(w) @ D]).tocsr(); Bm = np.r_[np.zeros((4 * m, 3)), w[:, None] * U]
            AtA = (A.T @ A).tocsc(); AtB = A.T @ Bm
            lu = spl.splu(AtA)
            Xn = np.column_stack([lu.solve(np.asarray(AtB[:, k]).ravel()) for k in range(3)])
            dx = np.abs(D @ Xn - D @ X).max(); X = Xn
            rep.append(dict(alpha=a, it=it, kept=round(float(ok.mean()), 3), move=round(float(dx), 2),
                            p50=round(float(np.median(d)), 2), p95=round(float(np.percentile(d, 95)), 2)))
            log('nicp %s' % rep[-1])
            if dx < 0.3:
                break
    return dict(V=D @ X, Q=Q, log=rep)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--mh', default=MH_OBJ)
    ap.add_argument('--nape', default=MQ.OUT + '/nape'); ap.add_argument('--mannequin', default=MQ.OUT)
    a = ap.parse_args(); cache = os.path.join(a.out, 'cache'); os.makedirs(cache, exist_ok=True)
    if not os.path.exists(a.mh):
        subprocess.run(['curl', '-sSL', '-o', a.mh, MH_URL], check=True)
    M = SC.cached(cache, 'mh', [MQ.file_hash(a.mh), SC.fn_key(load_mh)], lambda: load_mh(a.mh))
    T = SC.cached(cache, 'target', [MQ.file_hash(MQ.BODY_BLEND), sorted(os.listdir(os.path.join(a.nape, 'cache'))),
                                    SC.fn_key(blender_target), SKULL_BASE_TARGET, [MH_HEAD_CUT_FRONT, MH_HEAD_CUT_BACK, MH_BODY_CUT_FRONT, MH_BODY_CUT_BACK]],
                  lambda: blender_target(a.mannequin, a.nape))
    P = SC.cached(cache, 'pose', [SC.arr_key(M['V']), SC.arr_key(T['BV']), SC.fn_key(pose), BONES], lambda: pose(M, T))
    R = SC.cached(cache, 'nicp', [SC.arr_key(P['V']), SC.arr_key(T['HV'], T['BV'], T['HF'], T['BF']), ALPHAS, REJECT_MM, REJECT_DOT, SC.fn_key(nicp)],
                  lambda: nicp(P, T, ALPHAS))
    np.savez_compressed(os.path.join(a.out, 'mh-body.npz'), V=R['V'], Q=R['Q'], posed=P['V'], mm=T['mm'])
    json.dump(dict(log=R['log'], stages=SC.report()), open(os.path.join(a.out, 'mh-body.json'), 'w'), indent=1)
    print('stages', SC.report())




FIT_ITERS = 4    # Jacobi rounds that move the cage so its subdivided surface passes through the fitted points
SUBDIV = 2      # Catmull-Clark levels on the warped body (its cage is 4x coarser along an edge than the subdivided head)


def subdivide(V, Q, levels):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new('b'); me.from_pydata(V.tolist(), [], Q.tolist())
    o = bpy.data.objects.new('b', me); bpy.context.scene.collection.objects.link(o)
    m = o.modifiers.new('s', 'SUBSURF'); m.levels = m.render_levels = levels
    dg = bpy.context.evaluated_depsgraph_get(); e = o.evaluated_get(dg).to_mesh()
    v = np.zeros(len(e.vertices) * 3); e.vertices.foreach_get('co', v)
    e.calc_loop_triangles(); f = np.zeros(len(e.loop_triangles) * 3, int); e.loop_triangles.foreach_get('vertices', f)
    return v.reshape(-1, 3), f.reshape(-1, 3)


def interpolating_cage(V, Q, levels):
    """A cage whose subdivided surface passes through V (Halstead, Kass and DeRose 1993, "Efficient, fair
    interpolation using Catmull-Clark surfaces": solve for the control points whose limit points are the data points;
    here by Jacobi rounds, cage += data - surface at that cage point). Catmull-Clark pulls a convex surface in from its
    cage: on the NICP body that was up to 13 mm at the back of the skull, which left the dent round the join."""
    C = V.copy()
    for _ in range(FIT_ITERS):
        S, _f = subdivide(C, Q, levels)
        C = C + (V - S[:len(V)])
    S, _f = subdivide(C, Q, levels)
    e = np.linalg.norm(S[:len(V)] - V, axis=1)
    print('interpolating cage: off the fit p50 %.2f p95 %.2f max %.2f mm' % tuple(np.percentile(e, [50, 95, 100])))
    return C


def join(R, T, nape_dir):
    """One skin: the creator head above its MakeHuman cut, the warped MakeHuman body and head (subdivided through its
    fitted points) below it; the two cut rings zipped and the band about the join smoothed. In the head frame (HH)."""
    F = T['fit']; mm = T['mm']
    to_hh = lambda X: MQ.to_head(X / mm, F)
    Bv, Bf = subdivide(interpolating_cage(R['V'], R['Q'], SUBDIV), R['Q'], SUBDIV)
    Bv = to_hh(Bv)
    d, b = pickle.load(open(sorted(glob.glob(os.path.join(nape_dir, 'cache', 'inputs-*.pkl')), key=os.path.getmtime)[-1], 'rb'))
    Hv = NP.wrap_to_hair(d['V'], b)
    hf = np.r_[d['Q'][:, [0, 1, 2]], d['Q'][:, [0, 2, 3]], d['Tr']]; hf = hf[d['lab'][hf].max(1) == 0]
    Hv, Hf, hring = LS.cut(Hv, hf, True, MH_HEAD_CUT_FRONT, MH_HEAD_CUT_BACK)
    lower = lambda p: (p[0], p[1] - 0.004)
    Bv, Bf, bring = LS.cut(Bv, Bf, False, lower(MH_HEAD_CUT_FRONT), lower(MH_HEAD_CUT_BACK))
    oB = len(Hv)
    zz = LS.zipper(Hv[hring], LS.ring_angle(Hv[hring]), Bv[bring], LS.ring_angle(Bv[bring]))
    Z = [[hring[p], hring[p2], oB + bring[q]] if k == 'a' else [hring[p], oB + bring[p2], oB + bring[q]] for k, p, p2, q in zz]
    V = np.r_[Hv, Bv]; Fa = np.r_[Hf, np.array(Z), Bf + oB]
    part = np.r_[np.zeros(len(Hv), int), np.full(len(Bv), 2)]
    Fa = LS.wind(V, Fa, len(Hf), len(Bf))
    X = LS.taubin_band(V, Fa, part, (hring, oB + bring), 8.0 / 219.0)
    gap = np.linalg.norm(Hv[hring][:, None] - Bv[bring][None], axis=2).min(1) * 219
    return dict(V=X, F=Fa, part=part, ring_gap_mm=[round(float(np.median(gap)), 2), round(float(gap.max()), 2)])


def main_join():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--nape', default=MQ.OUT + '/nape')
    a = ap.parse_args(sys.argv[2:]); cache = os.path.join(a.out, 'cache')
    R = pickle.load(open(sorted(glob.glob(os.path.join(cache, 'nicp-*.pkl')), key=os.path.getmtime)[-1], 'rb'))
    T = pickle.load(open(sorted(glob.glob(os.path.join(cache, 'target-*.pkl')), key=os.path.getmtime)[-1], 'rb'))
    J = SC.cached(cache, 'join', [SC.arr_key(R['V']), SUBDIV, FIT_ITERS, SC.fn_key(interpolating_cage), MH_HEAD_CUT_FRONT, MH_HEAD_CUT_BACK, SC.fn_key(join), SC.fn_key(subdivide),
                                  SC.fn_key(LS.cut), SC.fn_key(LS.zipper), SC.fn_key(LS.taubin_band)], lambda: join(R, T, a.nape))
    np.savez_compressed(os.path.join(a.out, 'skin.npz'), V=J['V'], F=J['F'], part=J['part'])
    print('join: %d points, ring gap median %.2f mm, max %.2f mm' % (len(J['V']), *J['ring_gap_mm']))


if __name__ == '__main__':
    main_join() if len(sys.argv) > 1 and sys.argv[1] == 'join' else main()
