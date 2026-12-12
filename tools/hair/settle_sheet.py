"""The contour sheet for a settled profile: the drawn lay and its Blender settle side by side, by the standard
profile's own gauges and drawings, so the two compare on the same numbers.

    python3 tools/hair/settle_sheet.py HEAD.json.gz PROFILE_DIR SETTLED.npz OUT [--level half_off_base]

PROFILE_DIR: a standard_profile.py output (its cache holds the scalp, roots and the stack lay). SETTLED: blender_settle.py's
settled.npz (X, n, X0: the settled points and the lay as resampled for the solve, HH). Writes into OUT/lay and
OUT/settled: profile-LEVEL.json (gauges), guides-LEVEL.png, section-LEVEL.png, and a cache the density heat map reads
(python3 tools/hair/density_heat.py HEAD OUT/settled --level LEVEL --quick).
"""
import argparse
import glob
import gzip
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
import standard_profile as SP  # noqa: E402


def newest(cache, name):
    return max(glob.glob(os.path.join(cache, name + '-*.pkl')), key=os.path.getmtime)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('profile'); ap.add_argument('settled'); ap.add_argument('out')
    ap.add_argument('--level', default='half_off_base')
    a = ap.parse_args()
    hd = json.load(gzip.open(a.head))
    if 'ears' in hd:
        from scipy.spatial import cKDTree
        SP.EAR_MESH = [(np.array(e['p'], float).reshape(-1, 3), np.array(e['n'], float).reshape(-1, 3),
                        cKDTree(np.array(e['p'], float).reshape(-1, 3))) for e in hd['ears']]
    cache = os.path.join(a.profile, 'cache')
    F = pickle.load(open(newest(cache, 'scalp'), 'rb')); R = pickle.load(open(newest(cache, 'roots'), 'rb'))
    G0, M0 = pickle.load(open(newest(cache, 'stack'), 'rb'))
    S = np.load(a.settled); n = S['n']; st = np.r_[0, np.cumsum(n)]
    rep0 = json.load(open(os.path.join(a.profile, 'profile-%s.json' % a.level)))
    hpg = rep0['hairs_per_guide']
    out = {}
    for nm, X in (('lay', S['X0']), ('settled', S['X'])):
        G, M = [], []
        for k, m in enumerate(M0):
            g = X[st[k]:st[k + 1]]
            s_new = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S['X0'][st[k]:st[k + 1]], axis=0), axis=1))] / SF.MM
            mm = dict(m)
            for key, v in m.items():
                if isinstance(v, np.ndarray) and v.ndim == 1 and len(v) == len(m['s']) and key != 's':
                    mm[key] = np.interp(s_new, m['s'], v)
            mm['s'] = s_new; mm.pop('course', None); mm.pop('course_n', None)
            G.append(g); M.append(mm)
        d = os.path.join(a.out, nm); os.makedirs(os.path.join(d, 'cache'), exist_ok=True)
        rep = SP.gauges(F, R, G, M, a.head)
        rep.update(level=a.level, lay='stack', solved=True, hairs_per_guide=hpg)
        for c, v in (('scalp', F), ('roots', R)):
            pickle.dump(v, open(os.path.join(d, 'cache', c + '-x.pkl'), 'wb'))
        pickle.dump((G, M, {}), open(os.path.join(d, 'cache', 'solve-x.pkl'), 'wb'))
        json.dump(rep, open(os.path.join(d, 'profile-%s.json' % a.level), 'w'), indent=1)
        SP.draw(a.head, R, G, M, d, True, a.level)
        SP.draw_section(a.head, G, M, d, a.level)
        out[nm] = rep
    keys = ['nodes_inside_skin', 'nodes_inside_ear', 'tightest_bend_mm_p5_median', 'kinks_under_5mm']
    cmp = {k: {nm: out[nm].get(k) for nm in out} for k in keys}
    for r in ('top', 'side', 'back', 'hairline'):
        cmp['off_skin_%s_mm_at_5_10_20_40' % r] = {nm: out[nm]['region_' + r]['off_skin_mm_at_5_10_20_40'] for nm in out
                                                   if 'region_' + r in out[nm]}
    json.dump(cmp, open(os.path.join(a.out, 'compare.json'), 'w'), indent=1)
    print(json.dumps(cmp, indent=1))


if __name__ == '__main__':
    main()
