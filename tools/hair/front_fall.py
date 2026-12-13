"""Let the front fall (John 2026-12-02: "You need to let the front fall more then do the bangs", "you are fighting the
roots again"). grav3's front hair took the crown's blow-dry lift (22 mm at 75 deg, never released): it climbed 39 deg off
the part, ran flat 20 mm off the skin and turned down at 40 mm. The photo leaves the part 6 deg below level and curves
down steadily (22, 32, 48, 65 deg at 25 mm steps). Re-solve the same roots of the front section with a low lift that is
given up down the strand, graded by depth back from the hairline so the volume steps nowhere."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import sys, os, json, gzip, time
sys.path.insert(0, '/home/user/emberwood/tools/hair')
import numpy as np
import part_lift as PL, ponytail_flow as PF, scalp_field as SF, loose_hang as LH, root_solve as RS, hair_volume as HV
import stage_cache as SC
from scipy.spatial import cKDTree
# Stylists (Sam Villa, behindthechair, whowhatwear 2025): the root is dried over-directed, about 90 degrees off the scalp
# and against the part, then released, so it stands at the base, arcs over within about a brush's width (1 inch) and
# falls in its own direction. A short, steep lift given up by about 55 mm, not a held one.
V = dict(BANDS=[[60, 10.0, 75.0], [100, 14.0, 75.0], [135, 18.0, 75.0]], TH=1.15, DROP=0.8, DROP_MM=[15.0, 55.0], SET_W=0.5)
V.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
name = sys.argv[2] if len(sys.argv) > 2 else 'grav4'
L = os.environ.get('FRONT_SCRATCH', '/tmp/claude-0/-home-user/f494d1aa-4f09-545a-a714-77e6aafe2d25/scratchpad/lift')
head = L + '/warden-head.json.gz'
PL.NAT_SET_MM = (35.0, 80.0); PL.NAT_SET_W = V['SET_W']
PL.NAT_LEN_MM = (420.0, 520.0); PL.NAT_END_Z = -0.70; PL.NAT_END_STAGGER_MM = 15.0; PL.NAT_AROUND = True
PF.HEAD = head; PF.CACHE = L + '/field'
import front_locks as FL; FL.install(); PL.install()
B = PF.build(head)
d = dict(np.load(L + '/grav3.npz')); X, n, hairs, roots = d['X'], d['n'], d['hairs'], d['roots']
P = B['P'][B['hairs'] > 0]; th = SF.theta(P); hl = []
for a, b in zip(np.linspace(-1.0, 1.0, 41)[:-1], np.linspace(-1.0, 1.0, 41)[1:]):
    m = (th >= a) & (th < b) & (P[:, 1] < 0.1)
    if m.any(): hl.append(P[m][np.argsort(P[m, 2])[:3]])
dep = cKDTree(np.concatenate(hl)).query(roots)[0] / SF.MM; t = np.abs(SF.theta(roots))
band = np.full(len(n), -1)
for k, bd in enumerate(V['BANDS'][::-1]):
    dmax = bd[0]
    band[(dep < dmax) & (t < V['TH']) & (roots[:, 1] < 0.1)] = len(V['BANDS']) - 1 - k
sel = np.where(band >= 0)[0]; ok = np.where(band < 0)[0]
print('re-solving', len(sel), 'front strands by band', np.bincount(band[sel]))
sg = PL.NAT_SEG_MM * SF.MM
parts = []
for k, bd in enumerate(V['BANDS']):
    dmax, lm, el = bd[:3]; PL.NAT_LAT = bd[3] if len(bd) > 3 else 1.5
    # (per band: the share of the lift given up and over what arc, and the set's reach. The fringe's roots sit up to
    # 60 mm behind the hairline, so a lift let go by 55 mm left it on the forehead skin, John 2026-12-02: "it should be
    # hanging not on the skin". Its lift is held past the hairline and given up toward the brow.)
    drop_k = bd[4] if len(bd) > 4 else V['DROP']; dmm_k = tuple(bd[5]) if len(bd) > 5 else tuple(V['DROP_MM'])
    set_k = tuple(bd[6]) if len(bd) > 6 else (35.0, 80.0)
    iall = sel[band[sel] == k]
    if len(iall) == 0: continue
    # (the part's lift: John 2026-12-02, "The inner strands are not being lifted properly". The stylist lifts the
    # fringe most where it is over-directed against the part; grav7's lift was flat, 11 mm from the part to the temple.
    # Band entry 8: [lift at the part mm, reach mm]: the lift eases from that at the part to the band's own by reach)
    pl_ = bd[7] if len(bd) > 7 else None
    ax_ = np.abs(roots[iall, 0]) / SF.MM
    edges_ = [0, 6, 12, 20, 30, 1e9] if pl_ else [0, 1e9]
    for g0, g1 in zip(edges_[:-1], edges_[1:]):
        ii = iall[(ax_ >= g0) & (ax_ < g1)]
        if len(ii) == 0: continue
        lmg = lm if not pl_ else lm + (pl_[0] - lm) * (1 - PF.sm(0.0, pl_[1], 0.5 * (g0 + min(g1, 60.0))))
        PL.NAT_LIFT = dict(lift_mm=float(lmg), elev_deg=el, drop=drop_k, drop_mm=dmm_k)
        X0k, nk, _ = SC.cached(L + '/stages', 'frontstart', (SC.arr_key(roots[ii]), sorted(PL.NAT_LIFT.items()), PL.NAT_LAT, SC.src_key(open(PL.__file__).read())),
                               lambda: PL.natural_starts(B, roots[ii], head, sg))
        parts.append((ii, X0k, nk, set_k))
        print('band', k, 'part distance %.0f-%.0f mm: lift %.1f mm, %d strands' % (g0, min(g1, 99), lmg, len(ii)))
N = max(p[1].shape[1] for p in parts)
order = np.concatenate([p[0] for p in parts])
X0 = np.concatenate([np.pad(p[1], ((0, 0), (0, N - p[1].shape[1]), (0, 0)), mode='edge') for p in parts])
nb = np.concatenate([p[2] for p in parts])
body = MQ.body_table()
hsdf = LH.body_sdf(B['surf'], body, L + '/stages', SC.arr_key(B['surf'].u, B['surf'].r))
Lp = dict(LH.LOOSE, seg_mm=PL.NAT_SEG_MM)
arc = np.arange(X0.shape[1])[None] * sg * np.ones((len(nb), 1))
wset = np.concatenate([1 - PF.sm(p[3][0] * SF.MM, p[3][1] * SF.MM, arc[:len(p[0])]) for p in parts])
d0 = RS.HR._sample(hsdf, X0.reshape(-1, 3))[0].reshape(X0.shape[:2])
live = np.arange(X.shape[1])[None] < n[ok][:, None]
under = (X[ok][live], np.repeat(hairs[ok], live.sum(1)) * RS.HR.HAIR_AREA_MM2 * PL.NAT_SEG_MM)
t0 = time.time()
Xb, rep = SC.cached(L + '/stages', 'fronthang', (SC.arr_key(X0, nb, hairs[order], X[ok], wset), sorted(Lp.items()), V['SET_W'], SC.src_key(open(RS.HR.__file__).read())),
                    lambda: RS.HR.solve(X0, nb, hsdf, sg, hairs=hairs[order], passes=Lp['passes'], gravity=Lp['gravity'], bend=Lp['bend'],
                      bend_tip=Lp['bend_tip'], clear=Lp['clear_mm'] * SF.MM, friction=Lp['friction'], fill_rest=HV.PACKING,
                      fill_voxel=Lp['fill_voxel_mm'] * SF.MM, mm=SF.MM, styled=(X0, wset * PL.NAT_SET_W), floor=(np.maximum(d0, 0) * wset, 1.0),
                      under=under, final_lengths=30))
print('%.0f s' % (time.time() - t0), {k: rep[k] for k in ('moved_mm', 'inside', 'stretch_worst', 'fill_max') if k in rep})
N2 = max(X.shape[1], Xb.shape[1])
Xn = np.zeros((len(n), N2, 3)); Xn[:, :X.shape[1]] = X; Xn[order] = 0; Xn[order, :Xb.shape[1]] = Xb
n2 = n.copy(); n2[order] = nb
d.update(X=Xn, n=n2, front=order); np.savez(L + '/%s.npz' % name, **d)
PL.render_natural(B, Xn, n2, hairs, L, head, size=750, name=name)
