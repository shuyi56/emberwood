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
# Noise by region (John 2026-12-14: "More noise on the tail"): the tail thread's accepted setting (docs/hair/low-ponytail.md,
# noise by region: "the band and tension look better on 0.25, the tail looks right on 0.5"): a second build at 0.5 mm,
# same roots, clumps and seeds, blended in below the tie (smoothstep 10 to 40 mm along its axis), within the tail's
# radius only (p90 38.9 mm at 40 mm below the band; eased out from 45 to 60 mm) so the fringe keeps 0.25 mm.
TAIL_NOISE_MM = 0.5
V['lpb05'] = dict(V['lpb'], noise_mm=TAIL_NOISE_MM)
# Declump the side locks (John 2026-12-14: "Declump side locks"; #515's side view: the fringe and bridge locks in front
# of the ear hang as separate thin ropes with see-through gaps between them). The ropes are the two Clump Hair Curves
# passes (12 mm F 0.35, 4.5 mm F 0.45) pulling the children of each guide onto it. XGen sets a clump's strength per
# region with a map (Autodesk Maya help, XGen Clumping modifier: Clump mask and Clump Scale); here a third build with no
# clumps (same roots, noise and seeds) is blended in on the children of the fringe and the bridge (labels > 0) by
# SIDE_DECLUMP, so their clumps keep 1 - SIDE_DECLUMP of their pull. The tail and the pulled-back hair keep theirs.
SIDE_DECLUMP = float(a[a.index('--side-declump') + 1]) if '--side-declump' in a else 0.7   # DRAFT
# Round 35 (John 2026-12-14, #524's side: "spread the outer lock over the entire section framed by the inner ones").
# Measured on #524 at cheek height, near side: the clumped build puts the fringe's children 75 to 150 per 3 mm in the
# front band and 10 to 45 behind it; the unclumped build (lpbdc) has the same children at 75 to 126 across the whole
# section. Clump Hair Curves chooses its clump curves by distance, not by the interpolation's groups, so fringe
# children near the band are pulled onto the front locks (and, in the clumped layer alone, 87 of 898 run back with the
# pulled-back hair, 233 end above the jaw). --side-declump 1 drops the clumps on the side hair (EXPERIMENTAL).
V['lpbdc'] = dict(V['lpb'], use=[2])
bl = os.path.join(D, 'blend.json')                     # optional: the seam blend (pony_blender_interp, Blend Hair Curves)
if os.path.exists(bl):
    V['lpb']['blend'] = json.load(open(bl))
key = hashlib.md5(b''.join(open(os.path.join(D, f), 'rb').read() for f in ('guides.npz', 'lines.npz', 'groups.npy', 'density.npz', 'part.npz') if os.path.exists(os.path.join(D, f)))
                  + open(os.path.join(here, 'pony_blender_interp.py'), 'rb').read() + json.dumps(V).encode() + nc.encode() + b'uniform').hexdigest()[:12]
hair_dir = os.path.join(D, 'interp-' + key)
if not os.path.exists(os.path.join(hair_dir, 'lpbdc.npz')):
    os.makedirs(hair_dir, exist_ok=True)
    sys.argv = ['pony_blender_interp.py', os.path.join(D, 'guides.npz'), os.path.join(D, 'lines.npz'), hair_dir, json.dumps(V)]
    runpy.run_path(os.path.join(here, 'pony_blender_interp.py'), run_name='__main__')
else:
    print('interp: cached', hair_dir, flush=True)
_lm = os.path.join(D, 'lock_mirror.json')
LMK = hashlib.md5(open(_lm, 'rb').read()).hexdigest()[:8] if os.path.exists(_lm) else 'none'   # the lock mirror's settings key the stages after it
hair = os.path.join(hair_dir, 'lpb-tailnoise-declump%.2f-mirror1-%s.npz' % (SIDE_DECLUMP, LMK))
if not os.path.exists(hair):
    import numpy as np
    A_ = np.load(os.path.join(hair_dir, 'lpb.npz')); B_ = np.load(os.path.join(hair_dir, 'lpb05.npz'))
    T_ = np.load(os.path.join(D, 'tie.npz')); c_, ax_ = T_['c'], T_['ax']; MM_ = 1.0 / 219.0
    q_ = A_['P'] - c_; h_ = q_ @ ax_; r_ = np.linalg.norm(q_ - np.outer(h_, ax_), axis=1)
    t_ = np.clip((h_ - 10 * MM_) / (30 * MM_), 0, 1); u_ = np.clip((r_ - 45 * MM_) / (15 * MM_), 0, 1)
    w_ = t_ * t_ * (3 - 2 * t_) * (1 - u_ * u_ * (3 - 2 * u_))
    Pm_ = A_['P'] * (1 - w_)[:, None] + B_['P'] * w_[:, None]
    print('tail noise: %.1f mm on %d of %d nodes (weight > 0.5)' % (TAIL_NOISE_MM, int((w_ > 0.5).sum()), len(w_)), flush=True)
    C_ = np.load(os.path.join(hair_dir, 'lpbdc.npz')); side_ = np.repeat(A_['lab'] > 0, A_['n'])
    wd_ = SIDE_DECLUMP * side_
    Pm_ = Pm_ * (1 - wd_)[:, None] + C_['P'] * wd_[:, None]
    print('side declump: %.2f on %d of %d children (fringe and bridge)' % (SIDE_DECLUMP, int((A_['lab'] > 0).sum()), len(A_['n'])), flush=True)
    # Even gather of the long locks (John 2026-12-14 on #537's back view: "even gather between the locks, right side is
    # right, left is too wispy"). Measured on #537/#538: the children of the -x long locks (label 6) spread |x| p5-p95
    # 10.5 mm at z -10 mm and 16.6 at z 10; the +x ones (label 7) 16.1 and 23.5, with 238 children against 194: the
    # uniform roots are drawn per root triangle, and the +x scalp around those roots has sparser neighbours, so larger
    # triangles. Mirroring the +x guides (r63, #538) left it as it was, and scaling the +x children to the -x spread per
    # height (#539) closed only half the gap and still read as two strands. So the +x long lock's children are now the
    # -x ones mirrored (x -> -x), with the guides' own side offset applied to them the same way (r62: points slide down
    # by phase_mm * w(z) over the big S), read from DIR/lock_mirror.json. Without that file nothing changes.
    lm_f = os.path.join(D, 'lock_mirror.json')
    nn_ = A_['n'].copy(); labs_ = A_['lab'].copy()
    if os.path.exists(lm_f):
        LM = json.load(open(lm_f)); st_ = np.r_[0, np.cumsum(nn_)]
        src_ = np.where(labs_ == LM.get('from', 6))[0]; dst_ = np.where(labs_ == LM.get('to', 7))[0]
        kz_ = LM['ring_z_mm']; ph_ = LM['phase_mm'] * MM_
        def ss_(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)
        new_ = []
        for i in src_:
            Q = Pm_[st_[i]:st_[i+1]].copy(); Q[:, 0] *= -1; z = Q[:, 2] / MM_
            Q[:, 2] -= ph_ * ss_((kz_[0] - z) / 20.0) * (1 - ss_((kz_[2] - z) / (kz_[2] - kz_[3])))
            new_.append(Q)
        keep_ = np.ones(len(nn_), bool); keep_[dst_] = False
        parts_ = [Pm_[st_[i]:st_[i+1]] for i in np.where(keep_)[0]] + new_
        nn_ = np.r_[nn_[keep_], nn_[src_]]; labs_ = np.r_[labs_[keep_], np.full(len(src_), LM.get('to', 7))]
        Pm_ = np.concatenate(parts_)
        print('lock mirror: %d +x long-lock children replaced by the %d -x ones mirrored, %.1f mm side offset' % (len(dst_), len(src_), LM['phase_mm']), flush=True)
    np.savez_compressed(hair, P=Pm_.astype(np.float32), n=nn_, lab=labs_)
sdf_f = os.path.join(D, 'sdf.pkl')                     # optional: the skin field; children kept off the skin
if os.path.exists(sdf_f):
    # Stage 2, the children's keep-out (the guides already keep 1.5 mm, low_pony_bangs.END_CLEAR_MM; the interpolation
    # and clumps pull children between guides into the skin: 3.7% of nodes in r501). A node under the clearance goes
    # out along the field's gradient, read trilinearly; the root and the next node stay. Cached on the interp and field.
    k2 = hashlib.md5((key + hashlib.md5(open(sdf_f, 'rb').read()).hexdigest() + 'keep1.5-deep5-len' + '-mirror1-' + LMK + ('' if SIDE_DECLUMP == 0.7 else 'dc%.2f' % SIDE_DECLUMP)).encode()).hexdigest()[:12]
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
# Stage 3, stray children cut (John 2026-12-14: "cut stray strands on the face"). Measured on #513: 78 of 28,220
# children cross the face and the front of the neck where no guide goes (front view, more than 5 mm outside the
# guides' outline); their roots sit on the centre part (x within 9 mm), 64% of them among guides of both sides, so the
# clumps pull them toward the other side's lock. A child is cut when any node in front of the head (y < -33 mm, |x| <
# 66 mm) lies more than STRAY_MM outside the front-view outline of the guides.
STRAY_MM = 5
ENDS_TOL_MM = 2.0         # DRAFT: the trim sits this far below the guides' lowest tip
# --no-cut (John 2026-12-14, the standard tie: "without any of the cuts or trims"): the stray cut and the loose-ends
# trim are skipped; every child keeps its full length.
NO_CUT = '--no-cut' in a
k3 = hashlib.md5((hair + str(os.path.getmtime(hair)) + 'stray%d-ends%.1f-taper' % (STRAY_MM, ENDS_TOL_MM) + ('-nocut' if NO_CUT else '')).encode()).hexdigest()[:12]
cut = os.path.join(hair_dir, 'cut-' + k3 + '.npz')
if not os.path.exists(cut):
    import numpy as np
    from scipy.ndimage import binary_dilation
    Z = np.load(hair); P = Z['P'].astype(np.float64); n = Z['n']; st = np.r_[0, np.cumsum(n)]; cid = np.repeat(np.arange(len(n)), n)
    Xg = np.load(os.path.join(D, 'guides.npz'))['X'].astype(np.float64); MM = 1.0 / 219.0; x0, z0 = -0.6, -1.0
    occ = np.zeros((int(1.2 / MM) + 1, int(2.2 / MM) + 1), bool)
    def ij(Q): return np.clip(((Q[:, 0] - x0) / MM).astype(int), 0, occ.shape[0] - 1), np.clip(((Q[:, 2] - z0) / MM).astype(int), 0, occ.shape[1] - 1)
    i_, k_ = ij(Xg[Xg[:, 1] < 0]); occ[i_, k_] = True; occ = binary_dilation(occ, iterations=STRAY_MM)
    i_, k_ = ij(P); out = (P[:, 1] < -0.15) & (np.abs(P[:, 0]) < 0.3) & ~occ[i_, k_]
    bad = np.zeros(len(n), bool); bad[np.unique(cid[out])] = True
    if NO_CUT: bad[:] = False
    keep = ~bad[cid]
    print('stray cut: %d of %d children outside the guides on the face' % (int(bad.sum()), len(n)), flush=True)
    # Loose ends (John 2026-12-14: "Add a filter for loose ends like these as well", "that end below our guidelines";
    # #515's back view: ends hanging below the tail's and the side locks' edge). Measured on #515: 7,945 children reach
    # below the lowest tip of the four guides nearest their root, median 6 mm and up to 47 mm (the noise and clumps
    # carry them past the guides' ends). Each child is trimmed where it first passes below that tip less ENDS_TOL_MM,
    # so no hair ends below the guides around it; at least two nodes stay.
    from scipy.spatial import cKDTree
    gn_ = np.load(os.path.join(D, 'guides.npz'))['n']; gs_ = np.r_[0, np.cumsum(gn_)]
    ref = Xg[gs_[1:] - 1][cKDTree(Xg[gs_[:-1]]).query(P[st[:-1]], k=4)[1]][..., 2].min(1)
    below = P[:, 2] < ref[cid] - ENDS_TOL_MM * MM
    cb = np.cumsum(below); cb = cb - np.r_[0, cb][st[:-1]][cid]          # below-count so far along each curve
    pos = np.arange(len(P)) - st[:-1][cid]
    if not NO_CUT: keep &= (cb == 0) | (pos < 2)
    n2 = np.bincount(cid[keep], minlength=len(n))
    print('loose ends: %d children trimmed at their guides\' lowest tip, %d nodes cut' % (int(((n2 < n) & ~bad).sum()), int(((~keep) & ~bad[cid]).sum())), flush=True)
    # the bridge's children (labels 4 and 5: low_pony_bangs grp 3 and 4, +1) get tapered tips in pony_render.py
    tap = (Z['lab'] >= 4) if 'lab' in Z.files else np.zeros(len(n), bool)
    np.savez_compressed(cut, P=P[keep].astype(np.float32), n=n2[~bad], taper=tap[~bad])
else:
    print('stray cut: cached', cut, flush=True)
hair = cut
sys.argv = ['pony_render.py', hair, os.path.join(D, 'tie.npz'), OUT, '--views', views]
runpy.run_path(os.path.join(here, 'pony_render.py'), run_name='__main__')
