"""python3 canthus_eo.py CAGE.json OLD_EO.json OUT.json : the base lid line the creator's eye warp carries (SCULPT_EO),
taken from the modelled opening's own margins (the cage's front edges and its two corners), so the line the warp moves
is exactly where the lids are. Same frame and form as eye_opening.py writes: model units from the globe's centre as the
committed line has it (sculpt x 31.0, z 46.215: the 0.985 mm offset of the old spec kept, canthus_lidline.py)."""
import json, sys
import numpy as np
cage, old, out = sys.argv[1:4]
C = json.load(open(cage)); E = json.load(open(old)); MMU = 219 / 8.6; CX, CZ = 31.0, 47.2 - 0.985
(xm, zm), (xl, zl) = C['corners']
def lid(pts):
    P = np.array([[xm, zm]] + pts + [[xl, zl]]); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    t = np.linspace(0, s[-1], 25); return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)
U, L = lid(C['front_upper']), lid(C['front_lower'])
f = lambda P: [[round((x - CX) / MMU, 5), round((z - CZ) / MMU, 5)] for x, z in P]
N = dict(E); N['up'] = f(U); N['lo'] = f(L); N['xm'] = round((xm - CX) / MMU, 5); N['xl'] = round((xl - CX) / MMU, 5); N['zm'] = round((zm - CZ) / MMU, 5); N['zl'] = round((zl - CZ) / MMU, 5)
# top, bot: each lid's height over and under the corner line at 21 places from the inner corner to the outer
xs = np.linspace(xm, xl, 21); zc = zm + (zl - zm) * (xs - xm) / (xl - xm)
ux = np.interp(xs, U[:, 0], U[:, 1]); lx = np.interp(xs, L[:, 0], L[:, 1])
N['top'] = [round(float(v), 5) for v in np.maximum(ux - zc, 0) / MMU]; N['bot'] = [round(float(v), 5) for v in np.maximum(zc - lx, 0) / MMU]
N['top'][0] = N['top'][-1] = N['bot'][0] = N['bot'][-1] = 0.0
N['note'] = E['note'].split(' Modelled opening')[0] + ' Modelled opening (canthus_model.py cage_full, 2026-12-08): the whole line is the cage\'s margin front edges, the re-cut inner corner and the outer corner at x 43.0, z 45.6 (sculpt mm), EXPERIMENTAL.'
json.dump(N, open(out, 'w')); print('corners mm', round(xm, 2), round(zm, 2), round(xl, 2), round(zl, 2), '| fissure', round(xl - xm, 1), 'mm | height', round(float((ux - lx).max()), 2), 'mm')
