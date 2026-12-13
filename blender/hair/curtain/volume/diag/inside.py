import numpy as np, sys, pickle, glob
sys.path.insert(0, '/home/user/emberwood/blender/hair/curtain'); import guides as GD
f = sorted(glob.glob('/mnt/project-files/hair-rebuild/curtain-bangs/cache/collider*'))[-1]
col = pickle.load(open(f, 'rb')) if f.endswith('.pkl') else None
for nm in sys.argv[1:]:
    d = np.load(nm, allow_pickle=True); G = d['guides'] / GD.M_PER_HH; n = len(G) // 3; G0 = G[:n]
    P = G0.reshape(-1, 3); ok = ~np.isnan(P[:, 0]); gi = np.repeat(np.arange(n), G0.shape[1])[ok]; P = P[ok]
    sel = P[:, 2] * 219 < 0; Q = col.push(P[sel], 0.0); mv = np.linalg.norm(Q - P[sel], axis=1) * 219
    bad = mv > 3.0; r = d['roots'][:n][np.unique(gi[sel][bad])] * 1000
    print(nm, 'guide points more than 3 mm inside the body:', int(bad.sum()), 'of', int(sel.sum()), '| guides', len(r), '| root y', (r[:, 1].min().round(0), np.median(r[:, 1]).round(0), r[:, 1].max().round(0)) if len(r) else '', '| deepest %.0f mm' % (mv.max()))
