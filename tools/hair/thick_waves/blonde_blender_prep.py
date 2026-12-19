"""The thick-waves groom, dyed (blonde.py), as hair curves for Cycles: blender/hair/blonde_locks.py path-traces it with the
Principled Hair BSDF in its colour parametrisation (Chiang et al. 2016), every fibre's scattering traced, no shading model.

    python3 tools/hair/thick_waves/blonde_blender_prep.py HEAD.json.gz GROOM_DIR COLOUR.npz OUT.npz [--children 24000] [--points 40]

The children are render.py's (grow_children, the same seed and count), so Cycles and our renderer draw the same hairs.
Each child is resampled to --points points over its own length (40: about 14 mm apart, 7 a wavelength of 103 mm) and takes
its nearest guide's dyed fill colour node by node. Stages cached: children, curves, meshes.
"""
import argparse, os, sys, time, inspect
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '../../mannequin'))
import scalp_field as SF, stage_cache as SC, render as RD   # noqa: E402
import importlib.util as _iu                                 # noqa: E402  (hair/blonde_blender_prep.py's meshes)
_sp = _iu.spec_from_file_location('hair_bb_prep', os.path.join(HERE, '..', 'blonde_blender_prep.py'))
BP = _iu.module_from_spec(_sp); _sp.loader.exec_module(BP)


def curves(paths, near, fill, k):
    nN = fill.shape[1]; P = np.empty((len(paths), k, 3), np.float32); C = np.empty_like(P)
    for i, Q in enumerate(paths):
        ok = ~np.isnan(Q[:, 0]); n = int(ok.sum()); Q = Q[:n]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; u = np.linspace(0, s[-1], k)
        P[i] = np.stack([np.interp(u, s, Q[:, j]) for j in range(3)], 1)
        idx = np.interp(u, s, np.arange(n)); f = fill[near[i]]
        C[i] = np.stack([np.interp(idx, np.arange(nN), f[:, j]) for j in range(3)], 1)
    return P.reshape(-1, 3), C.reshape(-1, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('gdir'); ap.add_argument('colour'); ap.add_argument('out')
    ap.add_argument('--children', type=int, default=24000); ap.add_argument('--points', type=int, default=40)
    ap.add_argument('--cache', default=None)
    a = ap.parse_args(); cache = a.cache or os.path.join(os.path.dirname(os.path.abspath(a.out)), 'stages')
    from scipy.spatial import cKDTree
    t0 = time.time()
    Gm = dict(np.load(os.path.join(a.gdir, 'groom.npz'))); C = np.load(a.colour)
    RD.HEAD_CLOUD = SF.load_head(a.head); F = SF.build(SF.Surface(RD.HEAD_CLOUD))
    gk = SC.arr_key(Gm['roots'], Gm['X'][:, ::8])
    paths, share = SC.cached(cache, 'children', (gk, a.children, SC.src_key(open(RD.__file__).read())),
                             lambda: RD.grow_children(F, Gm, a.children), keep=3)
    near = cKDTree(Gm['roots']).query(paths[:, 0])[1]
    fill = C['fill'].astype(float)
    P, Cc = SC.cached(cache, 'curves', (gk, a.children, a.points, SC.arr_key(fill[:, ::4])), lambda: curves(paths, near, fill, a.points), keep=3)
    hk = SC.arr_key(np.frombuffer(open(a.head, 'rb').read(), np.uint8))
    hv, hf = SC.cached(cache, 'head_mesh', (hk, SC.src_key(inspect.getsource(BP.head_mesh))), lambda: BP.head_mesh(a.head), keep=2)
    bv, bf = SC.cached(cache, 'body_mesh', ('body', SC.src_key(inspect.getsource(BP.body_mesh))), lambda: BP.body_mesh(), keep=2)
    np.savez_compressed(a.out, p=P, col=Cc.astype(np.float32), counts=np.full(len(paths), a.points, np.int32),
                        head_v=hv, head_f=hf, body_v=bv, body_f=bf, light=np.array([-0.12, -0.65, 0.75], np.float32))
    print('%d hairs x %d points, %.0f s; %s' % (len(paths), a.points, time.time() - t0, SC.report()))


if __name__ == '__main__':
    main()
