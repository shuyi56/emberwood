"""Seams round the eye: every edge of the solved skin where the surface folds sharply, mapped and counted.

    python3 tools/gauges/face/eye_seams.py GEO.json OUT.png [--side -1] [--deg 30] [--json OUT.json]

A seam is an edge whose two triangles meet at more than --deg degrees (default 30) within 26 mm of the eye's centre.
Edges are grouped into seams by connection, and each seam is reported with its length, its sharpest fold, where it lies
(degrees round the eye from the outer corner's side, mm out from the eye's axis, mm forward of the eye's centre) and
which part of the eye build it is on (from the build's tags: lining, lid edge, lid band, skin). The map draws the
front view with every seam coloured by its fold. The lid's back edge on the eyeball and the lining's tucked end are
folds by design and are listed apart (rows 'wet' and the lining's last row). One stage, a few seconds: no cache.
"""
import json, sys
import numpy as np

KP = 219 / 8.6


def _find(o, k):
    if isinstance(o, dict):
        if k in o: return o[k]
        o = list(o.values())
    if isinstance(o, list):
        for v in o:
            r = _find(v, k)
            if r is not None: return r


def seams(geo, side=-1, deg=30.0, rad=26.0):
    S = json.load(open(geo)); V = np.array(S['nt']['v'], float).reshape(-1, 3) * KP; F = np.array(S['nt']['f']).reshape(-1, 3)
    ev = [np.array(e['v'], float).reshape(-1, 3) * KP for e in S['eyes']]; e_ = [e for e in ev if np.sign(e[:, 0].mean()) == side][0]; c = e_.mean(0)
    part = np.zeros(len(V), int); names = ['skin', 'lining', 'lid edge', 'lid band']
    for t in (_find(S, 'conj_tag') or []): part[t['i0']:t['i0'] + t['n']] = 1
    for t in (_find(S, 'lid_tag') or []):
        n = t['nth']; part[t['i0'] + t['wet'] * n:t['i0'] + (t['lash'] + 1) * n] = 2; part[t['i0'] + (t['lash'] + 1) * n:t['i0'] + (t['lash'] + 9) * n] = 3
    near = np.linalg.norm(V - c, axis=1) < rad; F = F[near[F].all(1)]
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); ar = np.linalg.norm(fn, axis=1); ok = ar > 1e-9; F, fn = F[ok], fn[ok] / ar[ok, None]
    E = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1); fi = np.tile(np.arange(len(F)), 3); o = np.lexsort((E[:, 1], E[:, 0])); E, fi = E[o], fi[o]
    same = (E[1:] == E[:-1]).all(1); a, b = fi[:-1][same], fi[1:][same]; ed = E[:-1][same]; ang = np.degrees(np.arccos(np.clip((fn[a] * fn[b]).sum(1), -1, 1)))
    L = np.linalg.norm(V[ed[:, 0]] - V[ed[:, 1]], axis=1); hot = (ang > deg) & (L > 0.05); ed, ang, L = ed[hot], ang[hot], L[hot]
    # group by shared points
    par = {}
    def root(x):
        while par.setdefault(x, x) != x: par[x] = par[par[x]]; x = par[x]
        return x
    for u, v in ed: par[root(int(u))] = root(int(v))
    g = np.array([root(int(u)) for u in ed[:, 0]]); out = []
    for k in np.unique(g):
        m = g == k; mid = 0.5 * (V[ed[m, 0]] + V[ed[m, 1]]); p = mid.mean(0) - c; pt = np.bincount(np.r_[part[ed[m, 0]], part[ed[m, 1]]], minlength=4)
        out.append(dict(length=round(float(L[m].sum()), 1), worst=round(float(ang[m].max()), 0), mean=round(float(ang[m].mean()), 0), edges=int(m.sum()),
                        th=round(float(np.degrees(np.arctan2(p[1], side * p[0])) % 360), 0), rho=round(float(np.hypot(p[0], p[1])), 1), z=round(float(p[2]), 1), part=names[int(np.argmax(pt))], idx=np.flatnonzero(m)))
    out.sort(key=lambda s: -s['length'] * s['worst'])
    return V, c, ed, ang, out


def main(a):
    args = [q for q in a if not q.startswith('--')]; opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    side, deg = opt('--side', -1), opt('--deg', 30.0); V, c, ed, ang, out = seams(args[0], side, deg)
    tot = sum(s['length'] for s in out); print('seams over %.0f deg: %d, total %.1f mm, sharpest %.0f deg' % (deg, len(out), tot, max([s['worst'] for s in out] or [0])))
    for s in out[:14]: print('  %5.1f mm  worst %3.0f deg (mean %3.0f)  at %3.0f deg round, %4.1f mm out, %5.1f mm forward  on the %s' % (s['length'], s['worst'], s['mean'], s['th'], s['rho'], s['z'], s['part']))
    if '--json' in a: json.dump([{k: v for k, v in s.items() if k != 'idx'} for s in out], open(opt('--json', ''), 'w'))
    if len(args) > 1:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        fig, ax = plt.subplots(figsize=(11, 8)); near = np.linalg.norm(V - c, axis=1) < 26; ax.scatter(V[near, 0], V[near, 1], s=0.3, c='0.8')
        lc = LineCollection(np.stack([V[ed[:, 0], :2], V[ed[:, 1], :2]], 1), array=ang, cmap='plasma_r', linewidths=2.0, clim=(deg, 90)); ax.add_collection(lc); plt.colorbar(lc, label='fold, degrees')
        for i, s in enumerate(out[:10]): m = s['idx']; q = 0.5 * (V[ed[m, 0]] + V[ed[m, 1]]).mean(0); ax.annotate(str(i + 1), q[:2], fontsize=11, color='k', weight='bold')
        ax.set_aspect(1); ax.set_xlim(c[0] - 22, c[0] + 22); ax.set_ylim(c[1] - 16, c[1] + 16); ax.set_title('seams round the eye: %d, %.1f mm in all (numbered by size)' % (len(out), tot)); plt.tight_layout(); plt.savefig(args[1], dpi=80)
    return out


if __name__ == '__main__':
    main(sys.argv[1:])
