"""Wave set on the gravity solve, the curl solved as lock rods (wavy_flow.hang_locks / tail_lock_rods): cut, section,
curl by section (hand, skips), sprayed sections as the locks, comb-out as the section blend and sub-locks."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import sys, json, gzip, time
sys.path.insert(0, '/home/user/emberwood/tools/hair'); sys.path.insert(0, '/home/user/emberwood/tools/solvers/hair')
import numpy as np
from scipy.spatial import cKDTree
import part_lift as PL, ponytail_flow as PF, scalp_field as SF, loose_hang as LH, root_solve as RS
import stage_cache as SC, wave_set as WS, wavy_flow as WF
MM = SF.MM
S_ = __import__('os').environ.get('FRINGE_SCRATCH', '/tmp/claude-0/-home-user/f494d1aa-4f09-545a-a714-77e6aafe2d25/scratchpad')
L = S_ + '/lift'; O = S_ + '/wave'; FR = S_ + '/fringe'
head = L + '/warden-head.json.gz'
PF.HEAD = head; PF.CACHE = L + '/field'
import front_locks as FL; FL.install(); PL.install()
B = PF.build(head)
body = MQ.body_table()
V = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
for k_, v_ in V.items():
    if k_ in ('VOL', 'COIL', 'MIN_CURL', 'BASE', 'FRINGE'): continue
    mod = WF if k_ in ('HANDOVER_Z', 'WAVE_FULL_Z', 'END_STRAIGHT_MM', 'SECTION_BLEND', 'REST_GAIN', 'SUB_SPREAD', 'HAIR_SPREAD', 'SPREAD_FROM', 'CLUMP0', 'CLUMP_TIP', 'FLATNESS', 'BLEND_R_MM') else WS
    setattr(mod, k_, tuple(v_) if isinstance(v_, list) else v_)
name = sys.argv[2] if len(sys.argv) > 2 else 'wl'
d3 = dict(np.load(L + '/' + V.get('BASE', 'grav3') + '.npz')); X, n, hairs, roots = d3['X'], d3['n'], d3['hairs'], d3['roots']
fr = np.load(FR + '/' + V.get('FRINGE', 'f19') + '-paths.npy')
keep = np.setdiff1d(np.arange(len(roots)), np.load(FR + '/' + V.get('FRINGE', 'f19') + '-gone.npy'))
X, n, hairs, R = X[keep], n[keep], hairs[keep], roots[keep]
keys = SC.point_keys(R)
P = B['P'][B['hairs'] > 0]; th = SF.theta(P); hl = []
for a, b in zip(np.linspace(-1.6, 1.6, 65)[:-1], np.linspace(-1.6, 1.6, 65)[1:]):
    m = (th >= a) & (th < b) & (P[:, 1] < 0.12)
    if m.any(): hl.append(P[m][np.argsort(P[m, 2])[:3]])
front_d = cKDTree(np.concatenate(hl)).query(R)[0] / MM
sg = PL.NAT_SEG_MM * MM
assert abs(PL.NAT_SEG_MM - WF.SEG_OUT_MM) < 1e-9
n2, crep = WS.cut(X, n, R, sg, keys, WS.is_frame(R, front_d)); print('cut', crep)
sec, info = WS.sections(R, front_d, keys)
hand = np.array([0 if info[s]['skip'] else info[s]['hand'] for s in sec])
paths = [X[k, :n2[k]].copy() for k in range(len(n2))]
coll, depth = WF.colliders(B['surf'], body)
t = time.time()
key = (SC.arr_key(np.concatenate(paths), n2, sec, hand, hairs), WF.HANDOVER_Z, WF.WAVE_FULL_Z, WF.END_STRAIGHT_MM, WF.REST_GAIN,
       WF.SECTION_BLEND, V.get('VOL'), V.get('COIL'), V.get('MIN_CURL'), WF.SUB_SPREAD, WF.HAIR_SPREAD, WF.SPREAD_FROM, WF.CLUMP0, WF.CLUMP_TIP, WF.FLATNESS, WF.BLEND_R_MM, SC.src_key(open(WF.__file__).read()), SC.src_key(open(WF.TR.__file__).read()))
new, lock, lock_out, rr, rods = SC.cached(O + '/stages', 'wavelocks', key, lambda: WF.hang_locks(
    paths, sec, hairs, coll, WF.REST_GAIN, print, hand=hand, volume=V.get('VOL'), blend=WF.SECTION_BLEND, coil=V.get('COIL'), min_curl_mm=V.get('MIN_CURL', 0.0)))
print('locks %.0f s' % (time.time() - t), {k: rr[k] for k in rr if k in ('residual_mm', 'min_gap_ratio', 'hairs_on_locks', 'length_mm_median', 'rest_gain')})
lines = [np.asarray(p) for p in new]
print('wave height (creator measure)', WF.wave_height(lines))
e = np.array([p[-1] for p in lines]); print('ends z p10/50/90', np.round(np.percentile(e[:, 2], [10, 50, 90]), 2))
np.savez(O + '/%s.npz' % name, lines=np.array(lines, dtype=object), sec=sec, hand=hand, allow_pickle=True)
import ponytail_render as PR, render as RD
from PIL import Image
RD.HEAD_CLOUD = SF.load_head(head); RD.SCALP_F = B['F']
allp = np.array([PR.resample(p) for p in lines] + [PR.resample(y) for y in fr])
H = np.full(len(allp), PL.RENDER_HAIRS)
rows = []
for box, azs in (((-1.0, 1.0, -0.9, 1.2), (0, 35, 90, 180)), ((-0.55, 0.55, 0.2, 1.12), (0, -30, 35, 90))):
    row = []
    for az in azs:
        cv = RD.Canvas(750, az, box)
        bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
        row.append((RD.to_srgb(RD.render_hair(cv, allp, 'full', bg, zb, H)) * 255).astype(np.uint8))
    rows.append(np.concatenate(row, 1))
w = min(r.shape[1] for r in rows)
Image.fromarray(np.concatenate([r[:, :w] for r in rows], 0)).save(O + '/%s.png' % name)
print('wrote', name)
