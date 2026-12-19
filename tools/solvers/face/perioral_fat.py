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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast  # noqa: E402      (face_rs when installed; fast.dump writes JSON with the C encoder)

# (EXPERIMENTAL: tangent 0.35 of the fold's height runs along the wing's crease before bending; grooveTop 1.0 mm where the fold leaves it; gutter 0.75 of the crease above the wing's top filled)
CHIN = 0.5      # (EXPERIMENTAL: the chin line's share of the fold's pad and crease)
PAD, WIDTH, GROOVE, SEPTUM, MEDIAL, MEDIAL_W = 1.0, 14.0, 0.35, 4.0, 0.8, 6.0      # (septum 1.5 cut the lines as incisions; 6 lost them: 2026-12-14 renders)


def _s(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def seg_dist(P, A, B):
    """signed distance of points P (n, 2; x >= 0) to segment A->B, + away from the midline; and the position along it (0..1)"""
    A, B = np.array(A), np.array(B); d = B - A; t = np.clip(((P - A) @ d) / (d @ d), 0, 1); Q = A + t[:, None] * d; v = P - Q
    nrm = np.array([d[1], -d[0]]) / np.linalg.norm(d); nrm = nrm if nrm[0] > 0 else -nrm; return np.linalg.norm(v, axis=1) * np.sign(v @ nrm + 1e-9), t


def main(a):
    geo, out = a[0], a[1]; pr = dict(pad=PAD, width=WIDTH, groove=GROOVE, septum=SEPTUM, medial=MEDIAL, chin=CHIN, tangent=0.35, grooveTop=1.0, gutter=0.75); pr.update({k: float(v) for k, v in (x.split('=') for x in a[2:])})
    d = json.load(open(geo)); V, F, used, cs = FF.load(geo); _, _, L = FF.landmarks(V, F, cs); cache = os.path.join(os.path.dirname(os.path.abspath(out)), 'cache')
    xs, ys, Z = FF.heightmap(V, F, cs, cache=cache); R, Zs = PL.relief(xs, ys, Z); P = PL.lines(xs, ys, Z, R, L)
    A, Mo = np.array(P['ala_top']), np.array(P['modiolus']); ctl = np.array([A[0], A[1] - pr['tangent'] * (A[1] - Mo[1])])      # (the fold leaves the wing's crease along it, straight down, then bends to the modiolus)
    u = np.linspace(0, 1, 16)[:, None]; fold = (1 - u) ** 2 * A + 2 * u * (1 - u) * ctl + u ** 2 * Mo
    poly = np.vstack([fold, [P['dao_lip'], P['dao_jaw']]]); nf = len(fold) - 1
    from scipy.interpolate import RegularGridInterpolator as RGI
    q = np.c_[V[:, 1], V[:, 0]]; zi = RGI((ys, xs), np.nan_to_num(Z, nan=-1e9), bounds_error=False, fill_value=-1e9, method='nearest')(q)
    import plane_breaks as PB; Nv = PB.vnormals(V, F)
    front = used & (Nv[:, 2] > 0.15) & (V[:, 2] > zi - 10.0) & (np.abs(V[:, 0]) > 6.0)      # (facing forward and on the outer skin: a test by the front view alone skipped the skin tucked under the wing's overhang and left a seam beside it)
    Rv = RGI((ys, xs), np.nan_to_num(R), bounds_error=False, fill_value=0.0)(np.c_[V[:, 1], np.abs(V[:, 0])])
    Pv = np.c_[np.abs(V[:, 0]), V[:, 1]]; best = np.full(len(V), 1e9); sd = np.zeros(len(V)); tt = np.zeros(len(V)); seg = np.zeros(len(V), int)
    for k in range(len(poly) - 1):
        s_, t_ = seg_dist(Pv, poly[k], poly[k + 1]); m = np.abs(s_) < best; best[m] = np.abs(s_[m]); sd[m] = s_[m]; tt[m] = (k + t_[m]) / nf if k < nf else t_[m]; seg[m] = 0 if k < nf else k - nf + 1
    # (the fold starts at the wing's crease at full strength; the chin line ends at the jaw's edge)
    ends = np.where(seg == 0, 1 - _s(A[1] - 4.0, A[1] + 1.0, Pv[:, 1]), 1.0) * np.where(seg == 2, 1 - _s(0.85, 1.0, tt), 1.0)
    reach = (1 - _s(A[1] - 4.0, A[1] + 1.0, Pv[:, 1])) * (Pv[:, 1] > P['dao_jaw'][1] - 3)
    lat = _s(0.0, pr['septum'], sd) * np.exp(-np.maximum(sd, 0) / pr['width']) * pr['pad']
    gdeep = np.where(seg == 0, pr['groove'] + (pr['grooveTop'] - pr['groove']) * (1 - _s(0.0, 0.45, tt)), pr['groove'])      # (deep where it leaves the wing's crease, easing to the fold's own depth)
    groove = -gdeep * np.exp(-0.5 * (sd / pr['septum']) ** 2)
    med = -pr['medial'] * np.minimum(Rv, 0.0) * _s(0.5, 3.0, -sd) * (1 - _s(MEDIAL_W, MEDIAL_W + 4.0, -sd)) * (1 - _s(L['base'][0] - 6.0, L['base'][0] - 1.0, Pv[:, 1]))      # (not the wing's own base groove, which is the nose's; eased from 3 mm inside the line inward; a hard switch at the line left a hairline beside the wing)
    grade = np.where(seg == 0, 1.0, pr['chin'])
    on = ends * reach * front * (np.abs(V[:, 0]) > 6.0); dz = (lat + groove) * grade * on + med * on
    # (above the wing's top the crease must stop: the side of the nose meets the cheek without a gutter)
    ey = cs[:, 1].mean(); up = _s(A[1] - 4.0, A[1] + 3.0, Pv[:, 1]) * (1 - _s(ey - 14.0, ey - 8.0, Pv[:, 1])) * np.exp(-0.5 * ((Pv[:, 0] - A[0]) / 4.0) ** 2)
    dz += -pr['gutter'] * np.minimum(Rv, 0.0) * up * front
    V2 = V.copy(); V2[:, 2] += dz; d['nt']['v'] = (V2 / FF.K).ravel().tolist(); d.setdefault('info', {})['perioral_fat'] = dict(pr, lines={k: v for k, v in P.items()}); fast.dump(d, out)
    print(json.dumps(dict(lines=P, most_out=round(float(dz.max()), 2), most_in=round(float(dz.min()), 2))))


if __name__ == '__main__':
    main(sys.argv[1:])
