"""The dyed groom as cheap locks for Blender: strands thinned to a few points each, the dye colour per point (the recipe's
linear colour, which the Principled Hair BSDF's colour parametrisation turns into absorption with the same Chiang et al.
2016 mapping render.py uses), and the mannequin head and body as meshes. blender/hair/blonde_locks.py renders it.

    python3 tools/hair/blonde_blender_prep.py ASSET.json LIFT_DIR OUT.npz [--points 16] [--stages DIR]

Stages cached on disk (stage_cache): pigment, tables, groom info and recipe share blonde_render.py's keys, so
--stages pointed at a blonde_render stages dir reuses its fits; the meshes are cached on the head file.
"""
import argparse, gzip, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_cache as SC
import hair_blonde as HB
import scalp_field as SF


def head_mesh(head, nu=120, nv=60):
    """The head's skin as a lat-long grid round the skull's centre, its radius read off the export (above z 0.2), and
    the neck from the export's lower points closed onto the body."""
    surf = SF.Surface(SF.load_head(head))
    th = np.linspace(0, np.pi * 0.82, nv)                 # from the crown down to below the jaw
    ph = np.linspace(-np.pi, np.pi, nu, endpoint=False)
    T, Pp = np.meshgrid(th, ph, indexing='ij')
    U = np.c_[(np.sin(T) * np.sin(Pp)).ravel(), (-np.sin(T) * np.cos(Pp)).ravel(), np.cos(T).ravel()]
    V = surf.point(U)
    F = [(i * nu + j, i * nu + (j + 1) % nu, (i + 1) * nu + (j + 1) % nu, (i + 1) * nu + j) for i in range(nv - 1) for j in range(nu)]
    return V.astype(np.float32), np.array(F, np.int32)


def body_mesh(body, z_top=0.25):
    """The mannequin from its radius table (render.body_points' convention: angle 0 at the front, -y), rows down from
    the neck, as a quad grid."""
    na = body['na']; r = np.array(body['r'], float).reshape(-1, na) * 0.001; nz = r.shape[0]
    zs = np.r_[z_top, body['z0'] - np.arange(nz) * body['dz']]; rr = np.r_[r[:1], r]
    keep = zs > -1.9; zs, rr = zs[keep], rr[keep]
    th = -np.pi + np.arange(na) * 2 * np.pi / na
    V = np.concatenate([np.c_[SF.AXIS[0] + rr[k] * np.sin(th), SF.AXIS[1] - rr[k] * np.cos(th), np.full(na, zs[k])] for k in range(len(zs))])
    F = [(i * na + j, (i + 1) * na + j, (i + 1) * na + (j + 1) % na, i * na + (j + 1) % na) for i in range(len(zs) - 1) for j in range(na)]
    return V.astype(np.float32), np.array(F, np.int32)


def thin(cnt, pos, col, k):
    """Each strand resampled to k points by its own length share (root and tip kept)."""
    st = np.r_[0, np.cumsum(cnt)[:-1]]; P, C = [], []
    for s, c in zip(st, cnt):
        u = np.linspace(0, 1, c); v = np.linspace(0, 1, k)
        P.append(np.stack([np.interp(v, u, pos[s:s + c, i]) for i in range(3)], 1))
        C.append(np.stack([np.interp(v, u, col[s:s + c, i]) for i in range(3)], 1))
    return np.concatenate(P), np.concatenate(C)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('asset'); ap.add_argument('lift_dir'); ap.add_argument('out')
    ap.add_argument('--points', type=int, default=16); ap.add_argument('--stages')
    a = ap.parse_args()
    cache = a.stages or os.path.join(os.path.dirname(os.path.abspath(a.out)), 'stages')
    t0 = time.time()
    code = SC.file_key(HB.__file__)
    import inspect
    pkey = [SC.src_key(inspect.getsource(f)) for f in (HB.fit_pigment, HB.Pigment, HB.albedo, HB.D, HB.lab, HB.hexlin)]
    par, _ = SC.cached(cache, 'pigment', (pkey, HB.BLEACH_LAB, HB.TONE, HB.L10_STAR, HB.BETA_N, list(HB.EU), list(HB.PH), sorted(HB.UP_HUE.items())), HB.fit_pigment, keep=4)
    P = HB.Pigment(par)
    T = SC.cached(cache, 'tables', (code, list(np.round(par, 6))), lambda: HB.Tables(P), keep=4); T.P = P
    asset = json.load(open(a.asset)); akey = SC.arr_key(np.frombuffer(open(a.asset, 'rb').read(), np.uint8))
    cnt, pos, dye, ao = HB.decode(asset)
    info = SC.cached(cache, 'groom', (akey, code), lambda: HB.strand_info(cnt, pos, dye, ao, HB.tier_of(asset)), keep=4)
    col, por, rep, sig = SC.cached(cache, 'recipe', (akey, code, list(np.round(par, 6))), lambda: HB.recipe(info, T), keep=4)
    sp, sc = SC.cached(cache, 'locks', (akey, SC.arr_key(col[::7]), a.points), lambda: thin(cnt, pos, col, a.points), keep=4)
    head = os.path.join(a.lift_dir, 'warden-head.json.gz'); hk = SC.arr_key(np.frombuffer(open(head, 'rb').read(), np.uint8))
    hv, hf = SC.cached(cache, 'head_mesh', (hk, SC.src_key(inspect.getsource(head_mesh))), lambda: head_mesh(head), keep=2)
    bv, bf = SC.cached(cache, 'body_mesh', (hk, SC.src_key(inspect.getsource(body_mesh))),
                       lambda: body_mesh(json.load(gzip.open(head))['bodies']['mannequin']), keep=2)
    np.savez_compressed(a.out, p=sp.astype(np.float32), col=sc.astype(np.float32), counts=np.full(len(cnt), a.points, np.int32),
                        head_v=hv, head_f=hf, body_v=bv, body_f=bf, light=np.array([-0.12, -0.65, 0.75], np.float32))
    print('%d locks x %d points, %.0f s; stages %s' % (len(cnt), a.points, time.time() - t0, json.dumps(SC.report())))


if __name__ == '__main__':
    main()
