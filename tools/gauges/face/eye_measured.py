"""Measured against modelled: the solved eye set beside published measurements, one row each, with the gap.

    python3 tools/gauges/face/eye_measured.py GEO.json [--side -1] [--json OUT.json]

Each row is one published number (mean, spread where the source gives one, and the source), the same quantity taken off
the solved head, and the gap in the source's standard deviations (or in percent where no spread is given). Rows marked
'design' come from the Face Creator's face and are reported, not changed here; rows marked 'build' are the eye build's
to close. One stage, a few seconds: no cache. Add a row only with its source.

Sources: Gao et al., QIMS (3D, 59 young Caucasian women, 118 eyes): fissure 29.69 +- 1.63 x 11.63 +- 1.04 mm, upper
and lower margin lengths 39.36 +- 2.66 and 33.16 +- 2.08, medial and lateral canthal angles 40.80 +- 3.39 and
38.16 +- 3.19, intercanthal 30.35 +- 2.39, interpupillary 60.36 +- 2.86, iris 11.83 +- 0.39. Entokey, Anatomy of the
eyelids: margin about 2 mm thick; the upper margin 1.5 to 2.0 mm below the upper limbus in adults, the lower at the
lower limbus; the lids meet at about 60 degrees. eyeplastics.com, lacrimal anatomy: puncta 6 mm (upper) and 6.5 mm
(lower) from the medial canthus, facing the eye and touching the tear lake. Wang et al. 2008: tear meniscus 0.27 to
0.34 mm. Duane's Foundations v1 ch29: the plica's cul-de-sac about 2 mm. Medial palpebral ligament (Wikipedia, after a
morphometric study): superficial band about 2.4 mm wide.
"""
import json, sys
import numpy as np

KP = 219 / 8.6; IRIS_R = 5.85


def _find(o, k):
    if isinstance(o, dict):
        if k in o: return o[k]
        o = list(o.values())
    if isinstance(o, list):
        for v in o:
            r = _find(v, k)
            if r is not None: return r


def table(geo, side=-1):
    import trimesh
    S = json.load(open(geo)); V = np.array(S['nt']['v'], float).reshape(-1, 3) * KP
    E = [(np.array(e['v'], float).reshape(-1, 3) * KP, np.array(e['f']).reshape(-1, 3)) for e in S['eyes']]; ev, ef = [e for e in E if np.sign(e[0][:, 0].mean()) == side][0]; em = trimesh.Trimesh(ev, ef, process=False)
    bk = ev[ev[:, 2] < np.median(ev[:, 2])]; x = np.linalg.lstsq(np.c_[2 * bk, np.ones(len(bk))], (bk ** 2).sum(1), rcond=None)[0]; c = x[:3]; r = float(np.sqrt(x[3] + c @ c))
    d_ = ev - c; rr = np.linalg.norm(d_, axis=1); ax = d_[rr > np.percentile(rr, 99.5)].mean(0); ax /= np.linalg.norm(ax)
    lt = [t for t in _find(S, 'lid_tag') if t['side'] == side][0]; lo = [t for t in _find(S, 'lid_tag') if t['side'] == -side][0]; n = lt['nth']; en, ex = lt['en'], lt['ex']
    row = lambda k: V[lt['i0'] + (lt['wet'] + k) * n:][:n]; P = row(0); Q = row(5); seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1); d = trimesh.proximity.closest_point(em, P)[1]
    a = sum(seg[(en + k) % n] for k in range((ex - en) % n)); b = seg.sum() - a; iu, il = int(np.argmax(P[:, 1])), int(np.argmin(P[:, 1])); up_first = P[(en + 5) % n, 1] > P[en, 1]
    ang = lambda p, q: float(np.degrees(np.arccos(p @ q / np.linalg.norm(p) / np.linalg.norm(q))))
    def leave(sgn):
        u = 0.0
        for k in range(1, 70):
            u += seg[(en + sgn * k - (1 if sgn > 0 else 0)) % n]
            if d[(en + sgn * k) % n] < 0.4: return u
    def at(sgn, L):
        u = 0.0
        for k in range(1, 70):
            u += seg[(en + sgn * k - (1 if sgn > 0 else 0)) % n]
            if u >= L: return P[(en + sgn * k) % n]
    l_up, l_lo = (leave(1), leave(-1)) if up_first else (leave(-1), leave(1)); len_up, len_lo = (a, b) if up_first else (b, a)
    # the lids against the limbus in the primary position (the source's): the eye looking straight ahead, not the page's painted gaze 5.2 degrees down, which moves the iris 1.1 mm
    pc = c + r * np.array([0, 0, 1.0]); col = np.abs(P[:, 0] - pc[0]); ku = int(np.argmin(np.where(P[:, 1] > pc[1], col, 1e9))); kl = int(np.argmin(np.where(P[:, 1] < pc[1], col, 1e9)))
    mid = (np.arange(n) - en) % n; far = (np.minimum(mid, n - mid) > 22)
    Pe = V[lo['i0'] + lo['wet'] * n + lo['en']]; ct = [t for t in (_find(S, 'conj_tag') or []) if np.sign(V[t['i0'], 0]) == side]
    slack = None
    if ct:
        rows = ct[0]['n'] // n; B = V[ct[0]['i0']:ct[0]['i0'] + ct[0]['n']].reshape(rows, n, 3)[:, en]; slack = float(np.linalg.norm(np.diff(B, axis=0), axis=1).sum() - np.linalg.norm(B[-1] - B[0]))
    R = []
    def add(name, ours, mean, sd, src, own, unit='mm'):
        gap = (ours - mean) / sd if sd else 100.0 * (ours - mean) / mean; R.append(dict(name=name, ours=round(float(ours), 2), measured=mean, sd=sd, gap=round(float(gap), 1), gap_unit='sd' if sd else '%', source=src, own=own, unit=unit))
    add('fissure width, 3D', np.linalg.norm(P[en] - P[ex]), 29.69, 1.63, 'Gao QIMS', 'design')
    add('fissure height', P[iu, 1] - P[il, 1], 11.63, 1.04, 'Gao QIMS', 'design')
    add('upper margin length', len_up, 39.36, 2.66, 'Gao QIMS', 'design')
    add('lower margin length', len_lo, 33.16, 2.08, 'Gao QIMS', 'design')
    add('inner corner angle', ang(P[iu] - P[en], P[il] - P[en]), 40.80, 3.39, 'Gao QIMS', 'design', 'deg')
    add('outer corner angle', ang(P[iu] - P[ex], P[il] - P[ex]), 38.16, 3.19, 'Gao QIMS', 'design', 'deg')
    add('lids meet at the inner corner, over 6 mm', ang((at(1, 6) - P[en])[:2], (at(-1, 6) - P[en])[:2]), 60.0, None, 'Entokey', 'build', 'deg')
    add('between inner corners', abs(P[en, 0] - Pe[0]), 30.35, 2.39, 'Gao QIMS', 'design')
    add('between pupils', 2 * abs(c[0]), 60.36, 2.86, 'Gao QIMS', 'design')
    add('iris diameter', 2 * IRIS_R, 11.83, 0.39, 'Gao QIMS', 'design')
    add('lid margin thickness (along its surface)', float(np.median(sum(np.linalg.norm(row(k_ + 1) - row(k_), axis=1) for k_ in range(5))[far])), 2.0, None, 'Entokey', 'build')
    def gap_at(sgn, L):
        u = 0.0
        for k in range(1, 70):
            u += seg[(en + sgn * k - (1 if sgn > 0 else 0)) % n]
            if u >= L: return float(d[(en + sgn * k) % n])
    g_up, g_lo = (gap_at(1, 6.0), gap_at(-1, 6.5)) if up_first else (gap_at(-1, 6.0), gap_at(1, 6.5))
    add('upper lid edge off the eye at its punctum (6 mm)', g_up, 0.305, 0.035, 'eyeplastics: the punctum touches the tear lake; Wang 2008: meniscus 0.27 to 0.34', 'build')
    add('lower lid edge off the eye at its punctum (6.5 mm)', g_lo, 0.305, 0.035, 'eyeplastics; Wang 2008', 'build')
    add('upper lid edge below the upper limbus', (pc[1] + IRIS_R) - P[ku, 1], 1.75, 0.25, 'Entokey (1.5 to 2.0)', 'build')
    add('lower lid edge below the lower limbus', (pc[1] - IRIS_R) - P[kl, 1], 0.0, 0.5, 'Entokey (at the limbus; spread assumed)', 'build')
    if ct:      # (the caruncle as tagged: its breadth along the corner's axis and its height across it)
        cw_ = np.array(ct[0]['car']) > 0.5; Cp = V[ct[0]['i0']:ct[0]['i0'] + ct[0]['n']][cw_]
        if len(Cp) > 3:
            add('caruncle breadth', float(np.ptp(Cp[:, 0])), 3.0, None, 'Valencia 2019; Nature Eye 2009', 'build'); add('caruncle height', float(np.ptp(Cp[:, 1])), 5.0, None, 'Nature Eye 2009 (doi 10.1038/eye.2008.316)', 'build')
    R_note = "the plica's pocket, about 2 mm (Duane's), is measured with the eye turned in and is 'nearly gone' turned out: it has no like-for-like number in the primary position, so the lining's slack (%.2f mm here) is reported and not scored" % (slack if slack is not None else float('nan'))
    R.append(dict(name='note', note=R_note, own='note', gap=0, gap_unit=''))
    return R


def main(a):
    args = [q for q in a if not q.startswith('--')]; side = int(a[a.index('--side') + 1]) if '--side' in a else -1; R = table(args[0], side)
    for own in ('build', 'design'):
        print('%s:' % ('the eye build\'s to close' if own == 'build' else 'from the Face Creator\'s design (reported, not changed)'))
        for r_ in sorted([r_ for r_ in R if r_['own'] == own], key=lambda r_: -abs(r_['gap']) * (1 if r_['gap_unit'] == 'sd' else 0.05)):
            print('  %-44s ours %6.2f  measured %6.2f%s  gap %+5.1f %s   (%s)' % (r_['name'], r_['ours'], r_['measured'], (' +- %.2f' % r_['sd']) if r_['sd'] else '        ', r_['gap'], r_['gap_unit'], r_['source']))
    for r_ in R:
        if r_['own'] == 'note': print('note: ' + r_['note'])
    if '--json' in a: json.dump(R, open(a[a.index('--json') + 1], 'w'), indent=1)
    return R


if __name__ == '__main__':
    main(sys.argv[1:])
