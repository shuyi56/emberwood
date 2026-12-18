#!/usr/bin/env python3
"""Perioral lines: the nasolabial fold, the modiolus and the labiomandibular line, placed from anatomy and measured.

    python3 tools/gauges/face/perioral_lines.py OUT.png GEO.json [GEO2.json ...]      (eye_mould's geo.json)

John 2026-12-14: "the connection is the nose now it has to be shaped by the mouth ... why is the flow curving here
rather than a sharp break"; "build on gauges not art"; "use the anatomy and what it forces". The line from the nose to
the chin is two boundaries that meet at the modiolus, each forced by what lies under it:

- MODIOLUS: the knot where nine muscles meet beside the mouth corner. "Most modioli located at 10 ~20 mm lateral to the
  mouth corner and 0 ~10 mm below the intercheilion line" (58.4% below, 26.0% on it, 15.6% above; 83 sides: Hur et al.,
  Location of the Modiolus ... in Koreans, KoreaMed 2283199). It is held, about 1 cm thick (Radiopaedia, Modiolus).
- NASOLABIAL FOLD: "the crease which forms the medial boundary of the malar fat pad", where the lip elevators insert
  into the skin along a line from "the superior point of the alar facial crease to the lateral point of the orbicularis
  oris" (PMC7402499). Medial to it the skin is "adherent to the sphincter" with sparse fat; lateral to it the cheek's fat
  stands forward (Nasolabial Fold, plasticsurgerykey). So: a crease from the nose-wing crease's top to the modiolus,
  with the cheek side forward of the lip side.
- LABIOMANDIBULAR LINE: the jowl fat is "bounded medially by the labiomandibular crease, where the lip depressors such
  as the depressor anguli oris insert" (PMC2884915). The depressor's medial borders are 59.9 +/- 4.6 mm apart below the
  lower lip and 29.7 +/- 4.8 mm apart at the mandible's border (Hur et al. 2008, Surg Radiol Anat, s00276-008-0343-4).
  So: from the modiolus, through 30.0 mm off the midline below the lower lip, to 14.9 mm off it at the jaw's edge.

Measured on the front depth map (relief = the surface against its own 6 mm smoothing; a crease is negative):
the corner (cheilion), the nose-wing crease's top, the modiolus (the strongest knot of relief in Hur's box), and along
each anatomical line its crease depth and the step across it (lateral side forward of medial, mm, over +/- 4 mm), and
the angle the two lines make at the modiolus. Pass: modiolus in Hur's box; a crease along at least 70% of each line;
the lateral side forward along at least 70% of each line. Writes OUT.json.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import face_flows as FF

MOD_OUT, MOD_DOWN = (10.0, 20.0), (0.0, 10.0)      # (Hur: mm lateral to and below the corner)
DAO_HALF_LIP, DAO_HALF_JAW = 59.9 / 2, 29.7 / 2      # (Hur 2008: the depressor's medial border off the midline, mm)
BAND = 4.0; STEP_MIN = 0.05; CREASE_MIN = -0.03; SHARE = 0.7


def relief(xs, ys, Z, fine=1.0, broad=6.0):
    from scipy.ndimage import gaussian_filter
    st = xs[1] - xs[0]; M = ~np.isnan(Z); Zf = np.where(M, Z, 0.0); sm = lambda s: gaussian_filter(Zf, s / st) / np.maximum(gaussian_filter(M * 1.0, s / st), 1e-6)
    R = sm(fine) - sm(broad); R[~M] = np.nan; return R, sm(fine)


def corner(xs, ys, Z, L):
    Zs, _ = FF.turn_field(xs, ys, Z, 1.0); st = ys[1] - ys[0]; zyy = np.gradient(np.gradient(Zs, st, axis=0), st, axis=0); y0 = L['stom'][0]; out = None
    for x in np.arange(0.0, 45.0, xs[1] - xs[0]):
        k = int(np.argmin(np.abs(xs - x))); sel = (ys > y0 - 6) & (ys < y0 + 6); j = int(np.argmax(np.where(sel, np.nan_to_num(zyy[:, k]), -9)))
        if zyy[j, k] > 0.15 and (out is None or x - out[0] <= 1.5): out = (float(x), float(ys[j]))
    return out


def ala_top(xs, ys, R, L):
    """the nose-wing crease's top: the highest point of the crease beside the wing (deeper than 0.3 mm)"""
    best = None
    for y in np.arange(L['base'][0] - 2.0, L['base'][0] + 14.0, 0.5):
        j = int(np.argmin(np.abs(ys - y))); m = (xs > 8) & (xs < 26); k = int(np.argmin(np.where(m, np.nan_to_num(R[j], nan=9), 9)))
        if R[j, k] < -0.3: best = (float(xs[k]), float(y))
    return best


def jaw_y(xs, ys, Z, x, L):
    Zs, _ = FF.turn_field(xs, ys, Z, 1.5); k = int(np.argmin(np.abs(xs - x))); gy = np.gradient(Zs[:, k], ys); ok = (gy > 1.0) & (ys < L['stom'][0] - 4)
    return float(ys[ok].max()) if ok.any() else float(L['menton'][0])


def lines(xs, ys, Z, R, L):
    """the anatomical lines on this head: corner C, ala top A, modiolus Mo (the strongest knot in Hur's box), nasolabial
    A->Mo, labiomandibular Mo->D1 (depressor border below the lower lip)->D2 (at the jaw's edge)"""
    C = corner(xs, ys, Z, L); A = ala_top(xs, ys, R, L); X, Y = np.meshgrid(xs, ys)
    box = (X > C[0] + MOD_OUT[0]) & (X < C[0] + MOD_OUT[1]) & (Y < C[1] - MOD_DOWN[0]) & (Y > C[1] - MOD_DOWN[1]) & ~np.isnan(R)
    j, k = np.unravel_index(np.argmax(np.where(box, R, -9)), R.shape); Mo = (float(xs[k]), float(ys[j])); knot = float(R[j, k])
    Mo_mid = (C[0] + np.mean(MOD_OUT), C[1] - np.mean(MOD_DOWN))
    D1 = (DAO_HALF_LIP, L['llip'][0] - 6.0); D2 = (DAO_HALF_JAW, jaw_y(xs, ys, Z, DAO_HALF_JAW, L) + 2.0)
    return dict(corner=C, ala_top=A, modiolus=Mo, modiolus_knot_mm=round(knot, 2), modiolus_box_mid=Mo_mid, dao_lip=D1, dao_jaw=D2)


def along(xs, ys, R, Zs, P, Q):
    """along the segment P->Q every 1 mm: the relief on the line (crease if < 0) and the step across it (the side away
    from the midline minus the side toward it, mm, at +/- BAND)"""
    P, Q = np.array(P), np.array(Q); n = max(int(np.linalg.norm(Q - P)), 2); d = (Q - P) / np.linalg.norm(Q - P); nrm = np.array([d[1], -d[0]])
    if nrm[0] < 0: nrm = -nrm      # (pointing away from the midline)
    from scipy.interpolate import RegularGridInterpolator as RGI
    fR = RGI((ys, xs), np.nan_to_num(R), bounds_error=False, fill_value=0.0)
    t = np.linspace(0, 1, n + 1)[1:-1]; pts = P[None] + t[:, None] * (Q - P)[None]; on = []
    for p in pts:      # (the crease may sit within 2 mm of the anatomical line: take the deepest point across)
        off = np.linspace(-2, 2, 9); on.append(min(fR([[q[1], q[0]] for q in p[None] + off[:, None] * nrm[None]])))
    on = np.array(on)
    step = fR(np.c_[(pts + BAND * nrm)[:, 1], (pts + BAND * nrm)[:, 0]]) - fR(np.c_[(pts - BAND * nrm)[:, 1], (pts - BAND * nrm)[:, 0]])      # (on the relief, so the face's own turn is not read as a step)
    return pts, on, step


def measure(geo):
    V, F, used, cs = FF.load(geo); _, _, L = FF.landmarks(V, F, cs); xs, ys, Z = FF.heightmap(V, F, cs, cache=os.path.join(os.path.dirname(os.path.abspath(geo)), 'cache'))
    R, Zs = relief(xs, ys, Z); P = lines(xs, ys, Z, R, L); r = dict(points={k: (tuple(round(float(q), 1) for q in v) if isinstance(v, tuple) else v) for k, v in P.items()}); draw = dict(R=R, xs=xs, ys=ys, segs={})
    C, Mo = P['corner'], P['modiolus']; r['modiolus_out_mm'] = round(Mo[0] - C[0], 1); r['modiolus_down_mm'] = round(C[1] - Mo[1], 1)
    r['modiolus_in_box'] = bool(MOD_OUT[0] <= r['modiolus_out_mm'] <= MOD_OUT[1] and MOD_DOWN[0] <= r['modiolus_down_mm'] <= MOD_DOWN[1])
    for name, segs in (('nasolabial', [(P['ala_top'], Mo)]), ('labiomandibular', [(Mo, P['dao_lip']), (P['dao_lip'], P['dao_jaw'])])):
        on = []; st = []; pts = []
        for a, b in segs: p_, o_, s_ = along(xs, ys, R, Zs, a, b); pts.append(p_); on.append(o_); st.append(s_)
        on, st, pts = np.concatenate(on), np.concatenate(st), np.concatenate(pts); draw['segs'][name] = pts
        r[name] = dict(length_mm=int(len(on)), crease_share=round(float((on < CREASE_MIN).mean()), 2), crease_mean_mm=round(float(on.mean()), 2), step_share=round(float((st > STEP_MIN).mean()), 2), step_mean_mm=round(float(st.mean()), 2))
        r[name]['pass'] = bool(r[name]['crease_share'] >= SHARE and r[name]['step_share'] >= SHARE)
    u = np.subtract(P['ala_top'], Mo); v = np.subtract(P['dao_lip'], Mo); r['break_angle_deg'] = round(float(np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))), 1)
    r['pass'] = bool(r['modiolus_in_box'] and r['nasolabial']['pass'] and r['labiomandibular']['pass']); return r, draw, P


def main(a):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    out, geos = a[0], a[1:]; res = {}; fig, ax = plt.subplots(1, len(geos), figsize=(9 * len(geos), 9), squeeze=False)
    for i, g in enumerate(geos):
        r, d, P = measure(g); res[g] = r; A = ax[0, i]; A.imshow(d['R'], origin='lower', extent=[d['xs'][0], d['xs'][-1], d['ys'][0], d['ys'][-1]], cmap='RdBu_r', vmin=-1.0, vmax=1.0)
        for nm, col in (('nasolabial', 'lime'), ('labiomandibular', 'orange')): A.plot(d['segs'][nm][:, 0], d['segs'][nm][:, 1], color=col, lw=2.5, label='%s: crease %d%%, cheek forward %d%%' % (nm, 100 * r[nm]['crease_share'], 100 * r[nm]['step_share']))
        C = P['corner']; A.add_patch(plt.Rectangle((C[0] + MOD_OUT[0], C[1] - MOD_DOWN[1]), MOD_OUT[1] - MOD_OUT[0], MOD_DOWN[1] - MOD_DOWN[0], fill=False, ec='m', lw=2, label="Hur's modiolus box"))
        A.plot(*C, 'yo', ms=10, label='corner'); A.plot(*P['modiolus'], 'ms', ms=10, label='modiolus found'); A.plot(*P['ala_top'], 'c^', ms=10, label='nose-wing crease top')
        A.set_xlim(-2, 55); A.set_ylim(max(d['ys'][0], P['dao_jaw'][1] - 8), P['ala_top'][1] + 12); A.legend(fontsize=9, loc='lower right')
        A.set_title('%s  7 PERIORAL %s: modiolus %.1f out, %.1f down; break %.0f deg' % (os.path.basename(os.path.dirname(g)), 'PASS' if r['pass'] else 'FAIL', r['modiolus_out_mm'], r['modiolus_down_mm'], r['break_angle_deg']), fontsize=10)
    plt.tight_layout(); plt.savefig(out, dpi=65); json.dump(res, open(os.path.splitext(out)[0] + '.json', 'w'), indent=1)
    for g in geos: print(g, json.dumps(res[g]))


if __name__ == '__main__':
    main(sys.argv[1:])
