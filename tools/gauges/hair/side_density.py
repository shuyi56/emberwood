"""Side density gauge (John 2026-12-14: "add a rule that the side should be almost the same density").

    python3 tools/gauges/hair/side_density.py CHILDREN.npz [--tol 0.10] [--json OUT.json]

CHILDREN.npz: child hairs (P: (N*64, 3) in HH, side: 0 pulled back, > 0 fringe and bridge), as /tmp/zd/childlines.py or
the Blender build writes them. Over each scalp point the strands within a 1.5 mm spot are counted (laid on the skin
along the skull's radius, as the eye sees them from outside), all strands under 20 mm off the skin and the low ones
under 3 mm. The side is the band 25 mm either side of the fringe/pullback seam at the temples (|theta| > 0.45, above
z 0.62), in 4 mm steps; the reference is the rest of the head above z 0.62 (the top and back away from the seam).
Rule (John 2026-12-14, "all the hairs in that same section should not differ by density by too much"): every band's
median count within TOL (10%) of the section's own median, the median over its bands; the rest of the head is printed
for reference only (--against-head checks the bands against it instead, the first form of the rule). Show-through
follows hair density against the scalp (Dovepress, trichoscopy of hair density), so a side band under the head's
density shows the scalp first, and one well over it reads as a ridge. Exit status 1 if a band fails.
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'hair'))
import scalp_field as SF
from scipy.spatial import cKDTree
a = sys.argv[1:]; TOL = float(a[a.index('--tol') + 1]) if '--tol' in a else 0.10
MM = SF.MM; surf = SF.Surface(SF.load_head('/mnt/project-files/mannequin/head.json.gz')); F = SF.build(surf, n=80000)
z = np.load(a[0]); P = z['P'].astype(float).reshape(-1, 64, 3); side = z['side']
R = P[:, 0]; fr = side > 0
top = F['mask'] & (F['P'][:, 2] > 0.62)
Q = F['P'][top]
sd = (cKDTree(R[~fr]).query(Q)[0] - cKDTree(R[fr]).query(Q)[0]) / MM      # + on the fringe side of the seam, mm
seam_side = (np.abs(SF.theta(Q)) > 0.45) & (Q[:, 1] < 0.0)
h = -surf.depth(P.reshape(-1, 3)) / MM; gid = np.repeat(np.arange(len(P)), 64)
U = SF.unit(P.reshape(-1, 3) - SF.CENTRE); Uq = SF.unit(Q - SF.CENTRE); rad = np.linalg.norm(Q - SF.CENTRE, axis=1)
T = {hm: (cKDTree(U[(h < hm) & (P.reshape(-1, 3)[:, 2] > 0.5)]), gid[(h < hm) & (P.reshape(-1, 3)[:, 2] > 0.5)]) for hm in (3, 20)}
def count(m, hm):
    t, g = T[hm]; nb = t.query_ball_point(Uq[m], 1.5 * MM / rad[m]); return np.array([len(np.unique(g[x])) for x in nb])
rng = np.random.default_rng(0)
ref_m = np.where(~seam_side | (np.abs(sd) > 40))[0]; ref_m = rng.choice(ref_m, min(3000, len(ref_m)), replace=False)
mr = np.zeros(len(Q), bool); mr[ref_m] = True
ref = {hm: float(np.median(count(mr, hm))) for hm in (3, 20)}
out = dict(reference_head=ref[20], tol=TOL, bands=[])
rows = []
for lo in range(-24, 24, 4):
    m = seam_side & (sd >= lo) & (sd < lo + 4)
    if m.sum() < 10: continue
    rows.append((lo, int(m.sum()), float(np.median(count(m, 20))), float(np.median(count(m, 3)))))
sec = ref[20] if '--against-head' in a else float(np.median([r_[2] for r_ in rows]))
out['reference'] = sec; out['reference_is'] = 'head' if '--against-head' in a else 'section'
ok = True
print('rest of the head: %.0f strands per 1.5 mm spot; section median: %.0f; checked against the %s' % (ref[20], float(np.median([r_[2] for r_ in rows])), out['reference_is']))
print('band mm from seam (+ fringe) |   n | all  ratio | low (under 3 mm)')
for lo, nm, c20, c3 in rows:
    r = c20 / sec; good = abs(r - 1) <= TOL; ok &= good
    out['bands'].append(dict(lo=lo, n=nm, all=c20, ratio=round(r, 3), low=c3, ok=bool(good)))
    print('%4d..%-4d | %4d | %4.0f  %.2f%s | %4.0f' % (lo, lo + 4, nm, c20, r, '' if good else ' FAIL', c3))
out['spread_max_over_min'] = round(max(r_[2] for r_ in rows) / max(min(r_[2] for r_ in rows), 1), 3)
out['pass'] = bool(ok); out['worst_ratio'] = min((b['ratio'] for b in out['bands']), key=lambda x: -abs(x - 1)) if out['bands'] else None
print('side density:', 'PASS' if ok else 'FAIL', '(worst ratio %s, max/min %.2f, tolerance %.0f%%)' % (out['worst_ratio'], out['spread_max_over_min'], TOL * 100))
if '--json' in a: json.dump(out, open(a[a.index('--json') + 1], 'w'), indent=1)
sys.exit(0 if ok else 1)
