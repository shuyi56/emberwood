"""v11: the curtain groom as a blowout hung under gravity: one styling field, the brush's set as each strand's rest shape,
volume from the hair's own fill of space. John 2026-12-10: "Rebuild as a styling field".

    python3 blender/hair/curtain/volume/blowout_hang.py GUIDES.npz OUT_DIR [--cache DIR] [--quick]

GUIDES.npz is smooth_sketch.py's output (v10: the comb field on the scalp, base-control roots). Its strands are the
styling field traced on the head; here they are hung as rods (tools/solvers/hair/hang_rods.py) with:

  * the SET as rest shape (Takahashi & Batty 2024, rest shape holds a groom; Iben et al. 2019, a soft constraint to the
    groom over the first 45 mm): on the head, the combed path with its base-control lift; from where the hair leaves
    the head (its widest point), the round brush's roll: the mid-lengths and ends wound under, toward the body, at
    curvature RETAIN / R_BRUSH. R_BRUSH 25.4 mm: a 2 in round brush through the mid-lengths (ABP "bouncy blowout",
    Twylla Jane). RETAIN 0.6: a water/heat set keeps about 40-77 % of its former's curvature (Biophys J 2021 perm-hair
    study: recovery 0.225 to 0.6 on a 12 mm roller). Gravity unrolls the loaded length; the ends keep the curl
    (elastogravity length about 5 cm, Goldstein et al. 2012).
  * volume from hair on hair: the fill of space held under FILL (Choe & Ko 2005, a density threshold pushes hair
    outward; Quaffure 2024's density term, as hang_rods does), not lift heights or depth offsets.
  * body contact and friction from the head and body meshes.

Stages, each cached on its own inputs: sdf (head + body), rest (the set), hang (the solve). --quick: every 4th strand.
"""
import argparse, json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'solvers', 'hair')); sys.path.insert(0, os.path.join(ROOT, 'tools', 'hair'))
import hang_rods as HR  # noqa: E402
import stage_cache as SC  # noqa: E402

M_PER_HH = 0.219; MM = 1.0 / 219.0
HC = np.array([0.0, 0.0, 0.62])                       # guides.HC, head centre (HH)
SEG_MM = 4.0
R_BRUSH_MM, RETAIN = 25.4, 0.6                        # cited above
EAR_Y = 12.0 * MM                                    # the ear-to-ear line (smooth_sketch.EAR_Y_MM): front sections ahead of it
SET_MM = 45.0                                         # styled weight over the first 45 mm (Iben et al. 2019; hang_rods)
# hang settings: photo_waves.ON_TOP_HANG's (calibrated there on the wavy photo hair; DRAFT in hang_rods)
# gravity 0.05 -> 0.01 and bend_tip 0.1 -> 0.6: CALIBRATED on one hanging strand set at RETAIN / R_BRUSH (calib in the
# README): the last 50 mm then keep 43 deg of turn, as a rod keeps its set within about one elastogravity length of its
# free end (5 cm, Goldstein et al. 2012) and the photo's ends turn 40-90 deg. At 0.05 / 0.1 they kept 3 deg.
HANG = dict(passes=3000, gravity=0.01, bend=0.6, bend_tip=0.6, clear_mm=2.6, friction=0.6, stick=0.05,
            fill=0.05, fill_voxel_mm=6.5, voxel_mm=4.0)


def resample(g, seg):
    g = g[np.isfinite(g).all(1)]
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
    n = max(int(l[-1] / seg) + 1, 3); t = np.arange(n) * seg; t = t[t <= l[-1] + 1e-9]
    return np.stack([np.interp(t, l, g[:, c]) for c in range(3)], 1)


def make_sdf(hv, bv):
    th, tb = cKDTree(hv), cKDTree(bv)
    zb = np.round(bv[:, 2] / 0.02).astype(int); yc = {}
    for k in np.unique(zb):
        yc[k] = bv[zb == k, 1].mean()

    def inside(X):
        _, ih = th.query(X); Vh = hv[ih]
        a = np.einsum('ij,ij->i', X - Vh, Vh - HC) < 0
        _, ib = tb.query(X); Vb = bv[ib]
        ax = np.c_[np.zeros(len(Vb)), [yc.get(int(round(z / 0.02)), 0.0) for z in Vb[:, 2]], Vb[:, 2]]
        b = (np.einsum('ij,ij->i', X - Vb, Vb - ax) < 0) & (X[:, 2] < bv[:, 2].max())   # (above the body's top the test means nothing)
        return a | b
    lo = np.minimum(hv.min(0), bv.min(0)) - 0.15; hi = np.maximum(hv.max(0), bv.max(0)) + 0.15
    lo[2] = max(lo[2], -1.6)
    return HR.body_field(inside, lo, hi, HANG['voxel_mm'] * MM)


def rest_shape(P, seg, front=False):
    """The set: the combed head path, then from the leave point the brush's roll, wound under toward the body."""
    nz = (P - HC)[:, 2] / np.linalg.norm(P - HC, axis=1)
    k0 = int(np.argmax(nz < 0.0)) if (nz < 0.0).any() else len(P) - 1
    R = P.copy(); kap = RETAIN / (R_BRUSH_MM * MM)
    t = P[k0] - P[k0 - 1] if k0 > 0 else np.array([0, 0, -1.0]); t /= np.linalg.norm(t)
    for i in range(k0 + 1, len(P)):
        inw = -R[i - 1].copy(); inw[2] = 0.0; inw /= np.linalg.norm(inw) + 1e-12   # toward the body's axis: rolled under
        if front:
            # the face frame is rolled back, away from the face (ipsy, curtain bangs with layers: "pulling forward before
            # rolling back away from your face", a 2 in brush on long hair): outward and back. Rolled under like the
            # rest it wrapped over the face (quick v11b).
            inw = -inw + np.array([0.0, 1.0, 0.0]); inw /= np.linalg.norm(inw)
        ax = np.cross(t, inw); na = np.linalg.norm(ax)
        if na > 1e-9:
            ax /= na; a = seg * kap
            t = t * np.cos(a) + np.cross(ax, t) * np.sin(a) + ax * np.dot(ax, t) * (1 - np.cos(a))
        R[i] = R[i - 1] + t * seg
    return R, k0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('guides'); ap.add_argument('out')
    ap.add_argument('--cache', default=None); ap.add_argument('--quick', action='store_true')
    a = ap.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    d = dict(np.load(a.guides, allow_pickle=True))
    G = d['guides'] / M_PER_HH; hv = d['head_v'] / M_PER_HH; bv = d['body_v'] / M_PER_HH
    bv = bv[bv[:, 2] < -0.12]          # the mannequin's own head and neck stop under the creator's neck (build.py)
    sel = np.arange(len(G))[::4] if a.quick else np.arange(len(G))
    seg = SEG_MM * MM
    sdf = SC.cached(a.cache, 'bh_sdf', [SC.arr_key(hv, bv), SC.fn_key(make_sdf), HANG['voxel_mm']], lambda: make_sdf(hv, bv))

    def build_rest():
        Ps = [resample(G[i], seg) for i in sel]
        N = max(len(p) for p in Ps); S = len(Ps)
        X0 = np.zeros((S, N, 3)); Rr = np.zeros((S, N, 3)); n = np.zeros(S, int); k0 = np.zeros(S, int)
        for j, p in enumerate(Ps):
            r, k = rest_shape(p, seg, front=p[0, 1] < EAR_Y); n[j] = len(p); k0[j] = k
            X0[j, :len(p)] = p; X0[j, len(p):] = p[-1]; Rr[j, :len(p)] = r; Rr[j, len(p):] = r[-1]
        return X0, Rr, n, k0
    X0, Rr, n, k0 = SC.cached(a.cache, 'bh_rest', [SC.arr_key(G[sel]), SC.fn_key(rest_shape), SC.fn_key(resample), SEG_MM], build_rest)
    S, N, _ = X0.shape
    # the fill's weight: hairs each strand stands for (the rendered hairs rooted nearest it)
    R0 = G[sel, 0]; cr = np.r_[d['child_roots'], d['layer_roots']] / M_PER_HH
    cnt = np.bincount(cKDTree(R0).query(cr)[1], minlength=S).astype(float); hairs = np.maximum(cnt, 1.0)
    # the set holds the combed path on the head (to the leave point k0, where the blow-dried shape lies on the head) and
    # fades over SET_MM past it. Held only 45 mm from the root, the front hair fell plumb over the face (quick v11a).
    w = np.clip(1.0 - (np.arange(N)[None] - k0[:, None]) * seg / (SET_MM * MM), 0.0, 1.0)
    H = HANG

    def hang():
        return HR.solve(X0, n, sdf, seg, hairs=hairs, rest=Rr, styled=(Rr, w), passes=H['passes'], gravity=H['gravity'],
                        bend=H['bend'], bend_tip=H['bend_tip'], clear=H['clear_mm'] * MM, friction=H['friction'], stick=H['stick'],
                        fill_rest=H['fill'], fill_voxel=H['fill_voxel_mm'] * MM, mm=MM, final_lengths=4,
                        log=lambda m: print(m, file=sys.stderr))
    X, rep = SC.cached(a.cache, 'bh_hang', [SC.arr_key(X0, Rr, n, hairs, w, sdf['d']), sorted(H.items()), SC.module_key(HR)], hang, keep=6)
    # back to the guides' layout (the original point counts, metres)
    out = np.full((len(sel), G.shape[1], 3), np.nan)
    for j, i in enumerate(sel):
        m = int(np.isfinite(G[i]).all(1).sum()); p = X[j, :n[j]]
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; tt = np.linspace(0, l[-1], m)
        out[j, :m] = np.stack([np.interp(tt, l, p[:, c]) for c in range(3)], 1) * M_PER_HH
    d2 = dict(d)
    for k in ('guides', 'part', 'side', 'roots'):
        d2[k] = d[k][sel] if k != 'guides' else out
    np.savez_compressed(os.path.join(a.out, 'guides.npz'), **d2)
    rep2 = dict(rep, strands=int(S), stages=SC.report(), seconds=round(time.time() - t0, 1))
    json.dump(rep2, open(os.path.join(a.out, 'report.json'), 'w'), indent=1, default=str)
    print(json.dumps(rep2, default=str))


if __name__ == '__main__':
    main()
