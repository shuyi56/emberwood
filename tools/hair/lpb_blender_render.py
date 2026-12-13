"""The low ponytail with the bangs left down, in Blender: the tail thread's two Blender steps in one job, for the
render queue (John 2026-12-13, "Show blender render").

    python3 rq_run.py -- tools/hair/lpb_blender_render.py DIR --out OUT [--nc 20000] [--views front,sideL,back]

DIR holds guides.npz (X, n: the front locks after the end declump, then the hung tail), lines.npz (hold: the length
each guide is held to the band; 0 for the front locks) and groups.npy (0 tail, 1 front right, 2 front left: each side
of the fringe is its own interpolation group, so no child blends hair from both sides of the part or a front lock with
band hair; docs/hair/curtain-bangs-lessons.md, lock IDs as interpolation groups), and tie.npz (pony_tie.py's cord).
Step 1 is pony_blender_interp.py with the tail thread's settings (docs/hair/low-ponytail.md: Max Neighbors 2, 12 lock
groups, the clumps at 12 mm and 4.5 mm, Hair Curves Noise 0.25 mm at scale 18, no Trim). Step 2 is pony_render.py (the
curtain bangs' scene, lights and orthographic cameras; clay, Cycles). Both cache on their inputs.
"""
import hashlib, json, os, runpy, sys
a = sys.argv[1:]
D = a[0]; OUT = a[len(a) - 1 - a[::-1].index('--out') + 1]          # (the queue appends its own --out: the last one wins)
nc = a[a.index('--nc') + 1] if '--nc' in a else '20000'
views = a[a.index('--views') + 1] if '--views' in a else 'front,sideL,back'
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
os.environ['PONY_NC'] = nc
dens = os.path.join(D, 'density.npz')                  # optional: the local density map (pony_blender_interp PONY_DENSITY)
if os.path.exists(dens):
    os.environ['PONY_DENSITY'] = dens
part = os.path.join(D, 'part.npz')                     # optional: the section's tooth line (pony_blender_interp PONY_PART)
if os.path.exists(part):
    os.environ['PONY_PART'] = part
os.environ['PONY_ROOTS'] = 'uniform'                   # roots even over the scalp (pony_blender_interp, PONY_ROOTS)
V = {'lpb': {'nb': 2, 'groups': 12, 'clump': 1, 'use': [0, 1, 2], 'noise_mm': 0.25, 'noise_scale': 18.0,
             'wisps': os.path.join(D, 'groups.npy')}}
key = hashlib.md5(b''.join(open(os.path.join(D, f), 'rb').read() for f in ('guides.npz', 'lines.npz', 'groups.npy', 'density.npz', 'part.npz') if os.path.exists(os.path.join(D, f)))
                  + open(os.path.join(here, 'pony_blender_interp.py'), 'rb').read() + json.dumps(V).encode() + nc.encode() + b'uniform').hexdigest()[:12]
hair_dir = os.path.join(D, 'interp-' + key)
if not os.path.exists(os.path.join(hair_dir, 'lpb.npz')):
    os.makedirs(hair_dir, exist_ok=True)
    sys.argv = ['pony_blender_interp.py', os.path.join(D, 'guides.npz'), os.path.join(D, 'lines.npz'), hair_dir, json.dumps(V)]
    runpy.run_path(os.path.join(here, 'pony_blender_interp.py'), run_name='__main__')
else:
    print('interp: cached', hair_dir, flush=True)
hair = os.path.join(hair_dir, 'lpb.npz')
sdf_f = os.path.join(D, 'sdf.pkl')                     # optional: the skin field; children kept off the skin
if os.path.exists(sdf_f):
    # Stage 2, the children's keep-out (the guides already keep 1.5 mm, low_pony_bangs.END_CLEAR_MM; the interpolation
    # and clumps pull children between guides into the skin: 3.7% of nodes in r501). A node under the clearance goes
    # out along the field's gradient, read trilinearly; the root and the next node stay. Cached on the interp and field.
    k2 = hashlib.md5((key + hashlib.md5(open(sdf_f, 'rb').read()).hexdigest() + 'keep1.5-deep5-len').encode()).hexdigest()[:12]
    kept = os.path.join(hair_dir, 'keep-' + k2 + '.npz')
    if not os.path.exists(kept):
        import pickle, numpy as np
        from scipy.ndimage import map_coordinates
        S = pickle.load(open(sdf_f, 'rb')); Dd = S['d'].astype(np.float32); MM = 1.0 / 219.0; CL = 1.5 * MM
        DEEP = 5 * MM   # deeper than this is not hair lying on the skin (r502: the field's closed neck read hair behind it
                        # as 10 to 28 mm inside, and the push moved it 137 mm across the face): left as it is, and counted
        gd = np.gradient(Dd, S['voxel'])
        Z = np.load(hair); P = Z['P'].astype(np.float64); n = Z['n']; st = np.r_[0, np.cumsum(n)]
        free = np.ones(len(P), bool); free[st[:-1]] = False; free[np.minimum(st[:-1] + 1, len(P) - 1)] = False
        def probe(Y):
            c = ((Y - S['lo']) / S['voxel']).T
            return map_coordinates(Dd, c, order=1, mode='nearest'), np.stack([map_coordinates(g, c, order=1, mode='nearest') for g in gd], 1)
        d0, _ = probe(P); before = float(((d0 < 0) & free).mean())
        for _ in range(4):
            d, g = probe(P); bad = (d < CL) & (d > -DEEP) & free
            if not bad.any():
                break
            gn = np.linalg.norm(g[bad], axis=1, keepdims=True) + 1e-9
            P[bad] += np.minimum(CL - d[bad], DEEP + CL)[:, None] * g[bad] / gn
        L0n = np.linalg.norm(np.diff(Z['P'].astype(np.float64), axis=0), axis=1)   # segment lengths restored from the root,
        for k in range(1, int(n.max())):                                          # every curve at once, node by node
            i = st[:-1][n > k] + k; e = P[i] - P[i - 1]
            P[i] = P[i - 1] + e * (L0n[i - 1] / np.maximum(np.linalg.norm(e, axis=1), 1e-12))[:, None]
        d1, _ = probe(P)
        L0 = np.linalg.norm(np.diff(Z['P'], axis=0), axis=1); L1 = np.linalg.norm(np.diff(P, axis=0), axis=1)
        seg = np.ones(len(P) - 1, bool); seg[st[1:-1] - 1] = False
        r = L1[seg] / np.maximum(L0[seg], 1e-12)
        mv = np.linalg.norm(P - Z['P'], axis=1) / MM
        print('keep-out: nodes in skin %.2f%% -> %.2f%% (%.2f%% deeper than 5 mm, left), moved p99 %.2f mm max %.2f mm, '
              'segment stretch p99 %.3f max %.3f' % (100 * before, 100 * float(((d1 < 0) & free).mean()),
              100 * float(((d1 < -DEEP) & free).mean()), np.percentile(mv, 99), mv.max(), np.percentile(r, 99), r.max()), flush=True)
        np.savez_compressed(kept, P=P.astype(np.float32), n=n)
    else:
        print('keep-out: cached', kept, flush=True)
    hair = kept
# Stage 3, the seam patch's hairs cut (John 2026-12-13, on #509: "Cut the lock this section forms"). The patch on the
# fringe's side seam (lpb_density_map.py, STREAK_W) is there to cover the seam, but its 7,730 hairs ran on at full
# length (400 mm) into the front of the tail and hung there as a lock. Children rooted where the density map is over
# STREAK_MIN are cut to a length drawn evenly from STREAK_CUT_MM (DRAFT: long enough to lie back across the 10 mm seam
# and down the side; staggered so the ends make no line, as point cutting does). Cached on the hair and the map.
STREAK_MIN = 5.0
STREAK_CUT_MM = (40.0, 80.0)
if os.path.exists(dens):
    import numpy as np
    k3 = hashlib.md5((hair + hashlib.md5(open(dens, 'rb').read()).hexdigest() + repr((STREAK_MIN, STREAK_CUT_MM))).encode()).hexdigest()[:12]
    cut_f = os.path.join(hair_dir, 'cut-' + k3 + '.npz')
    if not os.path.exists(cut_f):
        from scipy.spatial import cKDTree
        MM = 1.0 / 219.0
        Z = np.load(hair); P = Z['P']; n = Z['n']; st = np.r_[0, np.cumsum(n)]
        Dm = np.load(dens); wr = Dm['w'][cKDTree(Dm['P']).query(P[st[:-1]].astype(float))[1]]
        sel = np.where(wr > STREAK_MIN)[0]
        rng = np.random.default_rng(7); Lc = rng.uniform(*STREAK_CUT_MM, len(sel)) * MM
        keep = np.ones(len(P), bool); n2 = n.copy()
        for i, L in zip(sel, Lc):
            q = P[st[i]:st[i + 1]].astype(float); s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            m = max(int(np.searchsorted(s_, L)), 2); keep[st[i] + m:st[i + 1]] = False; n2[i] = m
        np.savez_compressed(cut_f, P=P[keep], n=n2)
        print('seam patch: %d hairs cut to %.0f-%.0f mm' % (len(sel), *STREAK_CUT_MM), flush=True)
    else:
        print('seam patch cut: cached', cut_f, flush=True)
    hair = cut_f
sys.argv = ['pony_render.py', hair, os.path.join(D, 'tie.npz'), OUT, '--views', views]
runpy.run_path(os.path.join(here, 'pony_render.py'), run_name='__main__')
