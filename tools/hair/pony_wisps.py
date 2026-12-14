"""Loose wisps behind the ears (John 2026-12-13, "let these wisps fall", the patch behind and below the ear circled on
the side render): the guides rooted on the hairline behind the ear are released from the band and hung free from
their roots with the clamped rod solver (the hair's own 5 cm bending length, gravity, the head and body as a collider,
the rest of the hair as fill underneath). Stylists leave such pieces out on purpose: "pull some hair loose from the
elastic" (Skye Edwards, Woman & Home; docs/hair/low-ponytail.md, tension).

    python3 tools/hair/pony_wisps.py SETTLED OUT [--zmax 0.45] [--xmin 0.20] [--count K] [--cut-z Z]

--count K: only K strands a side, the lowest roots (John: "only a few strands"). --cut-z Z: cut where the hung hair
reaches Z, then hang again. --curl S: a curl rest shape (pony_hang's, S x 3A) before and after the cut, so the cut is
where the CURLED hair ends (John: "cut to shoulder": the shoulder's top beside the neck, z -0.36 HH, measured on body.npz
at |x| 0.3 to 0.4).

Selection (HH): roots with |x| > XMIN (behind the ear's width), 0.10 < y < 0.35 (behind the ear, ahead of the
midline nape), z < ZMAX (below the ear's middle, 0.455). Each released hair keeps its whole length; its first two
nodes (2.5 mm) stay on its drawn line, so it leaves the scalp in the drawn direction. Writes OUT/settled.npz (all
guides, the wisps replaced, padded n kept per guide), OUT/wisps.npy (the guide mask), OUT/wisps.json.
"""
import glob, json, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'solvers', 'hair'))
import clamped_rods as CR  # noqa: E402
sys.path.insert(0, HERE)
MM = 1 / 219; SEG = 2.5 * MM; HP = 90826 / 2014


def resample(p, seg):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.arange(0, s[-1] + 1e-9, seg)
    return np.c_[[np.interp(t, s, p[:, k]) for k in range(3)]].T


def main():
    a = sys.argv[1:]
    zmax = float(a[a.index('--zmax') + 1]) if '--zmax' in a else 0.45
    xmin = float(a[a.index('--xmin') + 1]) if '--xmin' in a else 0.20
    S = np.load(a[0]); X = S['X']; n = S['n']; o = np.r_[0, np.cumsum(n)]; out = a[1]; os.makedirs(out, exist_ok=True)
    R = X[o[:-1]]
    m = (np.abs(R[:, 0]) > xmin) & (R[:, 1] > 0.10) & (R[:, 1] < 0.35) & (R[:, 2] < zmax)
    count = int(a[a.index('--count') + 1]) if '--count' in a else 0
    cut_z = float(a[a.index('--cut-z') + 1]) if '--cut-z' in a else None
    if count:                                               # only a few strands: the lowest roots on each side
        pick = []
        for sd in (1, -1):
            c_ = np.where(m & (np.sign(R[:, 0]) == sd))[0]; pick += list(c_[np.argsort(R[c_, 2])[:count]])
        m = np.zeros_like(m); m[pick] = True
    idx = np.where(m)[0]
    strands = []
    for i in idx:
        p = resample(X[o[i]:o[i + 1]], SEG)
        q = np.zeros_like(p); q[:2] = p[:2]
        for k in range(2, len(p)):                        # start hanging straight down from the second node
            q[k] = q[k - 1] + np.array([0, 0.3 * SEG, -SEG]) / np.linalg.norm([0, 0.3, -1]) * 1.0
        strands.append(q)
    N = max(len(s) for s in strands)
    X0 = np.zeros((len(strands), N, 3)); nn = np.array([len(s) for s in strands])
    for k, s in enumerate(strands):
        X0[k, :len(s)] = s; X0[k, len(s):] = s[-1]
    sdf = pickle.load(open(glob.glob('/tmp/lp/ph-cache/bodysdf*')[0], 'rb'))
    keep = np.setdiff1d(np.arange(len(n)), idx)
    U = np.concatenate([X[o[i]:o[i + 1]][::2] for i in keep])
    under = (U, np.full(len(U), HP / 2))
    t0 = time.time()
    kw = dict(hairs=np.full(len(nn), HP), under=under, passes=3000, gravity=0.05, clear=1.5 * MM, friction=0.6,
              fill_rest=0.052, fill_voxel=4 * MM, mm=MM)
    curl = float(a[a.index('--curl') + 1]) if '--curl' in a else 0.0
    def rest_for(nn_):
        if curl <= 0:
            return None
        import pony_hang as PH                              # the tail's curl: 3A, radius 9 mm, pitch 45 mm (Behind the Chair)
        ph = np.arctan2(X0[:, 0, 1] - 0.3, X0[:, 0, 0])     # one phase per wisp, from its root's bearing
        return PH.curl_rest(X0, nn_, PH.CURL_R_MM * curl, PH.CURL_PITCH_MM, ph)
    Y, rep = CR.solve(X0, nn, sdf, SEG, rest=rest_for(nn), **kw)
    if cut_z is not None:                                   # cut at the shoulder: where the hung hair reaches cut_z,
        for k in range(len(nn)):                            # then hang the cut hair again (a shorter hair hangs on its own)
            below = np.where(Y[k, :nn[k], 2] < cut_z)[0]
            if len(below):
                nn[k] = max(int(below[0]) + 1, 4); X0[k, nn[k]:] = X0[k, nn[k] - 1]
        Y, rep = CR.solve(X0, nn, sdf, SEG, rest=rest_for(nn), **kw)
        full = np.array([len(st) for st in strands])
        for _ in range(3):                                  # a shorter curl hangs higher: lengthen until the end is at cut_z
            tip = np.array([Y[k, nn[k] - 1, 2] for k in range(len(nn))])
            if np.all(np.abs(tip - cut_z) < 0.015):
                break
            ratio = np.array([(Y[k, 0, 2] - cut_z) / max(Y[k, 0, 2] - tip[k], 1e-3) for k in range(len(nn))])
            nn = np.clip(np.round(nn * ratio).astype(int), 4, full)
            Y, rep = CR.solve(X0, nn, sdf, SEG, rest=rest_for(nn), **kw)
    rep['seconds'] = round(time.time() - t0, 1)
    parts = []; nout = n.copy()
    for i in range(len(n)):
        if m[i]:
            k = int(np.where(idx == i)[0][0]); parts.append(Y[k, :nn[k]]); nout[i] = nn[k]
        else:
            parts.append(X[o[i]:o[i + 1]])
    np.savez_compressed(os.path.join(out, 'settled.npz'), X=np.concatenate(parts), X0=np.concatenate(parts), n=nout)
    np.save(os.path.join(out, 'wisps.npy'), m)
    tips = np.array([Y[k, nn[k] - 1] for k in range(len(nn))])
    rep.update(wisps=int(m.sum()), hairs=round(float(m.sum() * HP)), tip_z_hh=np.round(np.percentile(tips[:, 2], [10, 50, 90]), 3).tolist(),
               length_mm=np.round(np.percentile((nn - 1) * 2.5, [10, 50, 90]), 0).tolist())
    rep = {k: (v if isinstance(v, (int, float, str, list, dict)) else float(v)) for k, v in rep.items()}
    json.dump(rep, open(os.path.join(out, 'wisps.json'), 'w'), indent=1, default=float); print(json.dumps(rep, default=float))


if __name__ == '__main__':
    main()
