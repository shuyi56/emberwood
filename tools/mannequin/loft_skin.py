"""One skin from the creator head and the Blender body: each cut at a ring on its neck and the gap between the two
rings lofted (John 2026-12-13: "Merge and unify skin shader", then "Loft a bridge between the necks").

    python3 tools/mannequin/loft_skin.py NAPE_DIR OUT_DIR [--rows 24]

Why a loft: the creator's neck lies wholly inside the Blender body's neck (the head is 7% narrower than the Blender
head it replaces, and the body's neck was built to end in a cap inside that head), so the two surfaces never cross and
a boolean union has nothing to cut along (merge_skin.py, rounds 1-3, rejection 698).

  head cut   the creator head (as sculpted, before nape.py) kept above a plane tilted front to back: under the throat
             in front (HEAD_CUT_FRONT) and under the skull base behind (HEAD_CUT_BACK), where the creator's back stops
             following the skull and drops straight to its stump (measured: mannequin neck sheet, nape probe)
  body cut   the Blender body's skin kept below a plane BODY_CUT_FRONT / BODY_CUT_BACK, under its neck's flat cap
  loft       for each point of the head's cut ring, the body ring's point in the same direction round the neck axis;
             the two joined by a cubic Hermite curve whose end tangents continue each surface (the head's downward, the
             body's upward), so the skin is tangent-continuous (G1) across both edges; ROWS rows; the body ring's own
             points zipped to the loft's last row with triangles
  smooth     a Taubin smoothing band (no shrink) of BAND_MM about both joins
Writes OUT_DIR/skin.npz (V HH, F triangles, part: 0 head, 1 loft, 2 body), OUT_DIR/loft.json (section cuts), the clay
sheet OUT_DIR/loft-clay.png and close-up OUT_DIR/loft-closeup.png. Stages cached under OUT_DIR/cache.
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mannequin as MQ  # noqa: E402
import nape as NP  # noqa: E402
SC = MQ.SC

# (y, z) in HH of where each cutting plane passes at the front and at the back of the neck
HEAD_CUT_FRONT, HEAD_CUT_BACK = (-0.11, -0.05), (0.31, 0.22)
BODY_CUT_FRONT, BODY_CUT_BACK = (-0.23, -0.17), (0.17, -0.10)
NECK_AXIS = (0.0, 0.0)
BAND_MM = 15.0
RING_SMOOTH = 12      # rounds of smoothing along the head's cut ring
TANGENT = 0.6          # the Hermite tangents' length, as a share of the gap between the rings


def latest(d, name):
    return sorted(glob.glob(os.path.join(d, 'cache', name + '-*.pkl')), key=os.path.getmtime)[-1]


def plane_z(front, back, y):
    return front[1] + (np.asarray(y) - front[0]) * (back[1] - front[1]) / (back[0] - front[0])


def cut(V, F, keep_above, front, back):
    """The faces wholly on one side of the plane, re-indexed; and the boundary loop nearest the plane (ordered)."""
    above = V[:, 2] > plane_z(front, back, V[:, 1])
    side = above if keep_above else ~above
    F = F[side[F].all(1)]
    used = np.unique(F); remap = -np.ones(len(V), int); remap[used] = np.arange(len(used)); V = V[used]; F = remap[F]
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    k = np.sort(E, 1); u, inv, cnt = np.unique(k, axis=0, return_inverse=True, return_counts=True)
    bd = E[cnt[inv.ravel()] == 1]                       # boundary edges, in their faces' winding
    nxt = {a: b for a, b in bd}
    loops, seen = [], set()
    for a0 in nxt:
        if a0 in seen:
            continue
        loop = [a0]; seen.add(a0); a = nxt[a0]
        while a != a0 and a in nxt and a not in seen:
            loop.append(a); seen.add(a); a = nxt[a]
        loops.append(np.array(loop))
    dist = [np.mean(np.abs(V[l, 2] - plane_z(front, back, V[l, 1]))) - 1e-3 * len(l) for l in loops]
    ring = loops[int(np.argmin(dist))]
    return V, F, ring


def ring_angle(P):
    return np.arctan2(P[:, 0] - NECK_AXIS[0], P[:, 1] - NECK_AXIS[1])


def inward(V, F, ring, sign):
    """The surface's direction at each ring point, running away from the ring into the kept mesh (sign: +1 the mesh
    lies above the ring, -1 below), from the ring point to the mean of its neighbours off the ring."""
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; E = np.r_[E, E[:, ::-1]]
    on = np.zeros(len(V), bool); on[ring] = True
    T = np.zeros((len(ring), 3)); pos = {v: i for i, v in enumerate(ring)}
    sel = on[E[:, 0]] & ~on[E[:, 1]]
    acc = np.zeros((len(V), 3)); cnt = np.zeros(len(V))
    np.add.at(acc, E[sel, 0], V[E[sel, 1]]); np.add.at(cnt, E[sel, 0], 1)
    for i, v in enumerate(ring):
        T[i] = (acc[v] / cnt[v] - V[v]) if cnt[v] else np.array([0, 0, sign])
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    return T


def resample_ring(P, T, ang):
    """The ring P (with tangents T) at the angles ang, linearly between its points in angle order."""
    a = ring_angle(P); o = np.argsort(a); a, P, T = a[o], P[o], T[o]
    a = np.r_[a[-1] - 2 * np.pi, a, a[0] + 2 * np.pi]; P = np.r_[P[-1:], P, P[:1]]; T = np.r_[T[-1:], T, T[:1]]
    out = np.stack([np.interp(ang, a, P[:, k]) for k in range(3)], 1)
    t = np.stack([np.interp(ang, a, T[:, k]) for k in range(3)], 1)
    return out, t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)


def loft(Hv, Hf, hring, Bv, Bf, bring, rows):
    A = Hv[hring]; tA = -inward(Hv, Hf, hring, +1)            # (leaving the head: away from its mesh)
    # (the cut ring zigzags up and down the faces it was cut from; smoothed along itself, with its tangents, so the
    # loft's rows do not carry the zigzag down the neck as cords: the ring's points are moved, the head's edge with them)
    for _ in range(RING_SMOOTH):
        A = 0.5 * A + 0.25 * (np.roll(A, 1, 0) + np.roll(A, -1, 0))
        tA = 0.5 * tA + 0.25 * (np.roll(tA, 1, 0) + np.roll(tA, -1, 0))
    tA /= np.maximum(np.linalg.norm(tA, axis=1, keepdims=True), 1e-9)
    Hv[hring] = A
    ang = ring_angle(A)
    B, tB = resample_ring(Bv[bring], inward(Bv, Bf, bring, -1), ang)   # (arriving at the body: into its mesh)
    # (the body's ring is cut from a coarser, irregular mesh: its tangents swung from point to point and folded the
    # loft into cords down the back; smoothed round the ring as the head's are)
    o = np.argsort(ang); inv = np.argsort(o)
    Bs, tBs = B[o], tB[o]
    for _ in range(RING_SMOOTH * 2):
        Bs = 0.5 * Bs + 0.25 * (np.roll(Bs, 1, 0) + np.roll(Bs, -1, 0))
        tBs = 0.5 * tBs + 0.25 * (np.roll(tBs, 1, 0) + np.roll(tBs, -1, 0))
    B, tB = Bs[inv], tBs[inv] / np.maximum(np.linalg.norm(tBs[inv], axis=1, keepdims=True), 1e-9)
    L = TANGENT * np.linalg.norm(B - A, axis=1, keepdims=True)
    s = np.linspace(0, 1, rows + 1)[:, None, None]
    h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    G = h00 * A + h10 * L * tA + h01 * B + h11 * L * tB         # (rows + 1, n, 3); row 0 is the head ring itself
    n = len(A)
    i, j = np.meshgrid(np.arange(rows), np.arange(n), indexing='ij')
    a = i * n + j; b = i * n + (j + 1) % n
    Q = np.stack([a, b, b + n, a + n], -1).reshape(-1, 4)
    return G.reshape(-1, 3), Q, ang


def zipper(P1, a1, P2, a2):
    """Triangles between two closed rings ordered by angle (P1 at angles a1, P2 at a2), the shorter diagonal each step."""
    o1, o2 = np.argsort(a1), np.argsort(a2); n1, n2 = len(o1), len(o2)
    T, i, j = [], 0, 0
    while i < n1 or j < n2:
        p, q = o1[i % n1], o2[j % n2]
        if j >= n2 or (i < n1 and (a1[o1[(i + 1) % n1]] + (2 * np.pi if i + 1 >= n1 else 0)) <= (a2[o2[(j + 1) % n2]] + (2 * np.pi if j + 1 >= n2 else 0))):
            T.append(('a', p, o1[(i + 1) % n1], q)); i += 1
        else:
            T.append(('b', p, o2[(j + 1) % n2], q)); j += 1
    return T


def build(Hv, Hf, Bv, Bf, rows):
    Hv, Hf, hring = cut(Hv, Hf, True, HEAD_CUT_FRONT, HEAD_CUT_BACK)
    Bv, Bf, bring = cut(Bv, Bf, False, BODY_CUT_FRONT, BODY_CUT_BACK)
    G, Q, ang = loft(Hv, Hf, hring, Bv, Bf, bring, rows)
    n = len(hring)
    # assemble: head, loft rows 1..rows (row 0 is the head ring), body
    oL = len(Hv); Lv = G[n:]
    def lid(k):                                   # loft point k (0..(rows+1)*n) -> global index
        return np.where(k < n, hring[k % n], oL + k - n)
    Lf = lid(Q)
    oB = oL + len(Lv)
    last = np.arange(rows * n, (rows + 1) * n)       # the loft's last row (loft indices)
    zz = zipper(G[last], ang, Bv[bring], ring_angle(Bv[bring]))
    Z = []
    for kind, p, p2, q in zz:
        if kind == 'a':
            Z.append([lid(last[p]), lid(last[p2]), oB + bring[q]])
        else:
            Z.append([lid(last[p]), oB + bring[p2], oB + bring[q]])
    V = np.r_[Hv, Lv, Bv]
    tri = lambda Fq: np.r_[Fq[:, [0, 1, 2]], Fq[:, [0, 2, 3]]]
    F = np.r_[Hf, tri(Lf), np.array(Z), Bf + oB]
    part = np.r_[np.zeros(len(Hv), int), np.ones(len(Lv), int), np.full(len(Bv), 2)]
    return V, F, part, (hring, oB + bring, len(Hf), len(Bf))


def taubin_band(V, F, part, rings, band_hh, rounds=40):
    from scipy.spatial import cKDTree
    seam = np.r_[rings[0], rings[1]]
    ds, _ = cKDTree(V[seam]).query(V)
    w = (NP.smoothstep(band_hh, 0.0, ds) * 1.0)
    w = np.maximum(w, (part == 1) * 1.0)[:, None]
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; E = np.unique(np.sort(E, 1), axis=0); E = np.r_[E, E[:, ::-1]]
    deg = np.maximum(np.bincount(E[:, 0], minlength=len(V)), 1).astype(float)
    X = V.copy()
    for _ in range(rounds):
        for lam in (0.5, -0.53):
            m = np.zeros_like(X); np.add.at(m, E[:, 0], X[E[:, 1]]); m /= deg[:, None]
            X = X + lam * w * (m - X)
    return X


def wind(V, F, nhead, nbody):
    """The loft's and the zipper's triangles (between the head's faces, first, and the body's, last) wound to face
    out from the neck's axis, as the head's and the body's own do: they came out mixed and shaded dark along the joins.
    (trimesh's fix_winding flips whole patches of the body, which is not one closed surface.)"""
    F = F.copy(); mid = slice(nhead, len(F) - nbody)
    T = F[mid]; P = V[T]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); c = P.mean(1)
    out = np.c_[c[:, 0] - NECK_AXIS[0], c[:, 1] - NECK_AXIS[1], np.zeros(len(c))]
    flip = (n * out).sum(1) < 0
    T[flip] = T[flip][:, ::-1]; F[mid] = T
    return F


def sections(V, part, zs):
    out = []
    for z in zs:
        s = np.abs(V[:, 2] - z) < 0.004
        if s.sum() < 8:
            continue
        P = V[s]; a = ring_angle(P); r = np.hypot(P[:, 0], P[:, 1] - NECK_AXIS[1])
        k = np.floor((a + np.pi) / (2 * np.pi) * 36).astype(int) % 36
        R = np.array([r[k == i].max() if (k == i).any() else np.nan for i in range(36)])
        step = np.nanmax(np.abs(np.diff(np.r_[R, R[:1]]))) * MQ.M_PER_HH * 1000
        out.append(dict(z_mm=round(z * 219), width_mm=round(float(np.ptp(P[:, 0])) * 219, 1),
                        depth_mm=round(float(np.ptp(P[:, 1])) * 219, 1), max_step_round_mm=round(float(step), 1),
                        parts=sorted(set(part[s].tolist()))))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('nape'); ap.add_argument('out')
    ap.add_argument('--rows', type=int, default=24); ap.add_argument('--mannequin', default=MQ.OUT)
    ap.add_argument('--no-render', action='store_true')
    a = ap.parse_args(); cache = os.path.join(a.out, 'cache'); os.makedirs(cache, exist_ok=True)
    d, b = pickle.load(open(latest(a.nape, 'inputs'), 'rb'))
    Fi = pickle.load(open(latest(a.nape, 'fit'), 'rb'))
    B = pickle.load(open(latest(a.mannequin, 'body_export'), 'rb'))
    H = NP.wrap_to_hair(d['V'], b)
    hf = np.r_[d['Q'][:, [0, 1, 2]], d['Q'][:, [0, 2, 3]], d['Tr']]
    hf = hf[d['lab'][hf].max(1) == 0]
    bv = MQ.to_head(B['Skin body/v'], Fi); bf = B['Skin body/f']
    bf = bf[(bv[bf][:, :, 2] > -1.3).all(1)]
    consts = [HEAD_CUT_FRONT, HEAD_CUT_BACK, BODY_CUT_FRONT, BODY_CUT_BACK, NECK_AXIS, TANGENT]
    V, F, part, rings = SC.cached(cache, 'loft', [SC.arr_key(H, hf), SC.arr_key(bv, bf), a.rows, consts,
                                                  SC.fn_key(build), SC.fn_key(loft), SC.fn_key(cut), SC.fn_key(zipper)],
                                  lambda: build(H, hf, bv, bf, a.rows))
    X = SC.cached(cache, 'smooth', [SC.arr_key(V, F), BAND_MM, SC.fn_key(taubin_band)],
                  lambda: taubin_band(V, F, part, rings, BAND_MM / 219.0))
    NH, NB = rings[2], rings[3]
    F = SC.cached(cache, 'winding', [SC.arr_key(X, F), SC.fn_key(wind)], lambda: wind(X, F, NH, NB))
    np.savez_compressed(os.path.join(a.out, 'skin.npz'), V=X, F=F, part=part)
    rep = dict(points=len(X), triangles=len(F), head_ring=len(rings[0]), body_ring=len(rings[1]),
               sections=sections(X, part, np.arange(-0.24, 0.30, 0.03)))
    json.dump(rep, open(os.path.join(a.out, 'loft.json'), 'w'), indent=1)
    print(json.dumps({k: rep[k] for k in ('points', 'triangles', 'head_ring', 'body_ring')}))
    for s in rep['sections']:
        print(s)
    print('stages', SC.report())


if __name__ == '__main__':
    main()


SKIN_SRGB = 'efcfb9'    # the Warden's skinTone in the Face Creator (render.py --skin)
SKIN_SSS_MM = (3.67, 1.37, 0.68)   # Jensen et al. 2001 skin1 mean free paths (mm), red, green, blue


def skin_material(bpy):
    """One skin for the whole mesh: Principled BSDF, the creator's skin tone as the base colour (sRGB to linear),
    random-walk subsurface with skin's measured mean free paths (Jensen et al. 2001), roughness 0.5."""
    m = bpy.data.materials.new('skin'); m.use_nodes = True
    bs = m.node_tree.nodes['Principled BSDF']
    c = [int(SKIN_SRGB[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    bs.inputs['Base Color'].default_value = (*lin, 1)
    bs.inputs['Subsurface Weight'].default_value = 1.0
    bs.inputs['Subsurface Radius'].default_value = tuple(r / 219.0 for r in SKIN_SSS_MM)   # (the mesh is in HH)
    bs.inputs['Subsurface Scale'].default_value = 1.0
    bs.inputs['Roughness'].default_value = 0.5
    return m


def export_glb(V, F, path):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new('skin'); me.from_pydata(V.tolist(), [], F.tolist())
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(skin_material(bpy))
    o = bpy.data.objects.new('skin', me); bpy.context.scene.collection.objects.link(o)
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB')
