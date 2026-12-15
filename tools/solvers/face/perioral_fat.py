#!/usr/bin/env python3
"""Perioral fat: the cheek's fat pads set against the tied-down lip and chin, bounded where the anatomy puts them.

    python3 tools/solvers/face/perioral_fat.py GEO.json OUT.json [k=v ...]

What the anatomy forces (sources and numbers in tools/gauges/face/perioral_lines.py, which places the lines):
- Medial to the nasolabial fold the skin is "adherent to the sphincter" with sparse fat; medial to the labiomandibular
  line it is tied to the depressor anguli oris. So the lip and chin side of each line follows its smooth form: the
  relief it carries there (a crease aimed at the mouth corner, a second line inside the boundary) is eased out (MEDIAL).
- Lateral to each line a fat compartment lies on the muscle (the nasolabial and medial cheek fat above the modiolus, the
  jowl fat below it: PMC2884915), so the skin there stands forward of the medial side, most at the boundary and less
  across the compartment (PAD, over WIDTH).
- On the line itself the fat stops at a septum, where the elevators (above) and depressors (below) insert into the
  skin: a narrow crease (GROOVE over SEPTUM).
- The two lines meet at the modiolus, a held knot; the knot the head already has there is kept.
The positions are anatomical; the sizes are EXPERIMENTAL (no source found for a young face's step across the fold or
the septum's width): PAD 1.0 mm, WIDTH 14 mm, GROOVE 0.35 mm, SEPTUM 4 mm, MEDIAL 0.8 of the relief eased over 6 mm.

Stages: heightmap (cached on the head) and the lines, then a closed-form move along z on the face's front skin; 2 s.
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..', 'gauges', 'face'))
import face_flows as FF, perioral_lines as PL

CHIN = 0.5      # (EXPERIMENTAL: the chin line's share of the fold's pad and crease)
PAD, WIDTH, GROOVE, SEPTUM, MEDIAL, MEDIAL_W = 1.0, 14.0, 0.35, 4.0, 0.8, 6.0      # (septum 1.5 cut the lines as incisions; 6 lost them: 2026-12-14 renders)


def _s(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def seg_dist(P, A, B):
    """signed distance of points P (n, 2; x >= 0) to segment A->B, + away from the midline; and the position along it (0..1)"""
    A, B = np.array(A), np.array(B); d = B - A; t = np.clip(((P - A) @ d) / (d @ d), 0, 1); Q = A + t[:, None] * d; v = P - Q
    nrm = np.array([d[1], -d[0]]) / np.linalg.norm(d); nrm = nrm if nrm[0] > 0 else -nrm; return np.linalg.norm(v, axis=1) * np.sign(v @ nrm + 1e-9), t


def main(a):
    geo, out = a[0], a[1]; pr = dict(pad=PAD, width=WIDTH, groove=GROOVE, septum=SEPTUM, medial=MEDIAL, chin=CHIN); pr.update({k: float(v) for k, v in (x.split('=') for x in a[2:])})
    d = json.load(open(geo)); V, F, used, cs = FF.load(geo); _, _, L = FF.landmarks(V, F, cs); cache = os.path.join(os.path.dirname(os.path.abspath(out)), 'cache')
    xs, ys, Z = FF.heightmap(V, F, cs, cache=cache); R, Zs = PL.relief(xs, ys, Z); P = PL.lines(xs, ys, Z, R, L)
    poly = [P['ala_top'], P['modiolus'], P['dao_lip'], P['dao_jaw']]
    from scipy.interpolate import RegularGridInterpolator as RGI
    q = np.c_[V[:, 1], V[:, 0]]; zi = RGI((ys, xs), np.nan_to_num(Z, nan=-1e9), bounds_error=False, fill_value=-1e9, method='nearest')(q)
    front = used & (np.abs(V[:, 2] - zi) < 1.5); Rv = RGI((ys, xs), np.nan_to_num(R), bounds_error=False, fill_value=0.0)(np.c_[V[:, 1], np.abs(V[:, 0])])
    Pv = np.c_[np.abs(V[:, 0]), V[:, 1]]; best = np.full(len(V), 1e9); sd = np.zeros(len(V)); tt = np.zeros(len(V)); seg = np.zeros(len(V), int)
    for k in range(3):
        s_, t_ = seg_dist(Pv, poly[k], poly[k + 1]); m = np.abs(s_) < best; best[m] = np.abs(s_[m]); sd[m] = s_[m]; tt[m] = t_[m]; seg[m] = k
    # (fade at the two ends: above the wing's crease top the cheek meets the nose; below the jaw's edge the line ends)
    ends = np.where(seg == 0, _s(0.0, 0.15, tt), 1.0) * np.where(seg == 2, 1 - _s(0.85, 1.0, tt), 1.0)
    reach = (Pv[:, 1] < P['ala_top'][1] + 3) & (Pv[:, 1] > P['dao_jaw'][1] - 3)
    lat = _s(0.0, pr['septum'], sd) * np.exp(-np.maximum(sd, 0) / pr['width']) * pr['pad']      # (the fat pad, forward from the septum outward)
    groove = -pr['groove'] * np.exp(-0.5 * (sd / pr['septum']) ** 2)
    med = -pr['medial'] * np.minimum(Rv, 0.0) * (1 - _s(0.0, MEDIAL_W, -sd)) * (sd < 0)      # (the lip side eased to its smooth form: creases there filled)
    grade = np.where(seg == 0, 1.0, pr['chin'])      # (the chin line softer than the fold: the jowl fat beside it is thin in youth; the jowl is 'formed by the deflation or descent' of its compartments with age, PMC2884915)
    dz = (lat + groove) * grade * ends * reach * front * (np.abs(V[:, 0]) > 6.0) + med * ends * reach * front * (np.abs(V[:, 0]) > 6.0)
    V2 = V.copy(); V2[:, 2] += dz; d['nt']['v'] = (V2 / FF.K).ravel().tolist(); d.setdefault('info', {})['perioral_fat'] = dict(pr, lines={k: v for k, v in P.items()}); json.dump(d, open(out, 'w'))
    print(json.dumps(dict(lines=P, most_out=round(float(dz.max()), 2), most_in=round(float(dz.min()), 2))))


if __name__ == '__main__':
    main(sys.argv[1:])
