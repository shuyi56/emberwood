#!/usr/bin/env python3
"""The eye region built in a sculptor's order: armature, masses, moulding, carving. Each stage is cached on disk.

    python3 tools/solvers/face/eye_mould.py GEO.json OUTDIR [key=value ...] [--quick]

GEO.json is tools/face-creator/dump-geo.cjs's dump. Both eyes are built in one run (no chaining), then
tools/gauges/face/mould_gauge.py measures each eye and tools/gauges/face/mesh_clay.cjs draws the clay views.
OUTDIR gets geo.json (the head, both eyes), gauge.json, gauge.png, clay_both.png, clay_eye.png, timings.json, and
cache/ (one file per stage, keyed on that stage's inputs). --quick draws only the both-eyes front, 3/4 and side.
EXPERIMENTAL: clay only, not in the Face Creator page.

Why this order. A sculptor models a head by adding clay, never by digging the socket: the armature carries the
masses, the masses are blocked in (the eyeball as a sphere, the lids as strips of clay of their own thickness wrapped
round it, the brow ridge, the cheekbone and the nose's side wall), the masses are then modelled into one surface
(pushed and smoothed together, "the socket should feel like a continuous cavity rather than a line carved around the
eye"), and only then are the few creases cut, sparingly and only where compression really folds the skin
(Novedge, "Orbital and brow plane construction in ZBrush"; Life Drawing Academy, "How to sculpt eyes": the eye is a
sphere, the lids have thickness and wrap round it, the upper lid thicker; Proko: the inner corner stands forward of
the outer; modelling is building up material, carving cutting it away, Wikipedia "Glossary of sculpting"). The
moulding here is that modelling stage: one skin pulled taut over every mass, as in the thin-skin models of the face
(Li, Sueda, Neog and Pai 2013; Neog et al. 2016, skin sliding over a skull with the sockets sealed and a globe whose
cornea pushes the lid; Warburton et al. 2015, skin fixed only at the retaining ligaments' roots).

eye_region.py's older order (stage one a hollow carved from eye_hollow's curves, then the lids solved into it) carved
first and moulded second; the hollow's pinned rim made the hard ring and the lids met it as a wall.

  ARMATURE (eye_region.build, unchanged): the eyeball and cornea, the bony rim from CT (Kim 2017, Eckstein 2011)
    with the tissue's depth over it (De Greef 2006), the brow line and the nose's wall (eye_hollow).
  MASSES (no solve): the tarsal plates, the eyeball under the lid's thickness, the fat under the brow (a pad on the
    line from the crease to the rim's skin), the tissue over the rim, the face outside the rim, and the retaining
    ligaments at the rim (springs, strongest at the nose and ear sides).
  MOULDING (solved, cached): one sheet from the crease to the face, bending plus tension (lid_shell.relax_soft),
    every mass a one-sided contact. Nothing is pinned between the tarsal plate and the face's edge.
  CARVING (solved, cached on its own): the crease, where the levator's fibres reach the skin: the sheet's first
    rows past the crease held CARVE_DEPTH into the moulded surface, then the sheet re-settled. A change to the carve
    does not redo the moulding.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lid_shell  # noqa: E402
import eye_hollow as EH  # noqa: E402

RIDGE_FLOOR = 0.0      # weight of the head as it came in as a floor above the eye (0: off; tried at 1, it met the moved face in a ring at 17 mm: eye_region's oldRidge keeps the rim instead)
CARVE_DEPTH = 0.6     # mm (E): how far the crease's first row is pulled into the moulded surface. No measured depth was found
CARVE_ROWS = 2        # rows past the crease the levator's hold reaches (about 1 mm at the moulding's spacing) (E)
TENDON_DEG = 10.0      # degrees round the ring either side of the inner corner that the tendon's tie covers (E: the tendon is a band, its width at the skin unmeasured)
IRIS_R = 5.85      # mm, the painted iris's radius (eye_region: 133.5 px = 5.85 mm): the tear trough ligament ends at the medial pupil line
LIG_NOSE = 10.0      # stiffness of the nose side's attachment (E: the same as the other contacts; no stiffness is measured)
LIG_ROWS = 1.5       # rows (about 1.2 mm) over which a ligament's hold spreads either side of the rim (E)
PLATE_K, PLATE_K0, SHEET_K = 8.0, 0.3, 1.0      # (E) how stiffly the lid plate (at mid-lid; times eye_region's tip, 0 at the corners) and the conjunctiva's sheet are drawn to where they were laid, against 10 for a ligament and 30 for a contact. No stiffness is measured
ROW_STEP = 0.8        # mm, the moulding's row spacing between the crease and the rim (the face's rows outside are about 1 mm)


def _key(*parts):
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=lambda a: hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()).encode()).hexdigest()[:16]


def _cached(cache, name, key, fn):
    """run fn() once per key; its arrays are kept in cache/name_key.npz"""
    f = os.path.join(cache, '%s_%s.npz' % (name, key)) if cache else None; t0 = time.time()
    if f and os.path.exists(f):
        d = np.load(f, allow_pickle=True); return d['G'], json.loads(str(d['info'])) | dict(cached=True, seconds=round(time.time() - t0, 2))
    G, info = fn()
    if f: os.makedirs(cache, exist_ok=True); np.savez_compressed(f, G=G, info=json.dumps(info))
    return G, info | dict(cached=False, seconds=round(time.time() - t0, 2))


def stages(a):
    """a: the armature from eye_region.build. Returns the solved grid (rows, columns, 3), the crease's row, and info"""
    c, r, tL, er, ez, G0, Kr, pr, C = a['c'], a['r'], a['tL'], a['er'], a['ez'], a['G0'], a['Kr'], a['pr'], a['C']
    rhoE, Wb, zR, Mrim, Trim, NB, NTH = a['rhoE'], a['Wb'], a['zR'], a['Mrim'], a['Trim'], a['NB'], a['NTH']
    Kc = G0[Kr]; RIM0 = c + rhoE[:, None] * er + zR[:, None] * ez
    # MASSES
    # the face's rows: smoothed round the ring near the rim (read straight off the facets they ribbed the hollow), but
    # the face itself by the last rows, where the sheet is pinned and sewn to the head: smoothed there, the pinned rows
    # stood off the surface wherever it turns quickly round the ring (the nose's flank, the brow), a step along the seam
    def zrow(k):
        q_ = rhoE + Wb * k / NB; ws = 1 - EH._s(0.35, 0.85, k / NB); zr = a['zface_raw'](q_); zs_ = a['zface'](q_); return np.where(zr > -1e8, zr + (zs_ - zr) * ws, zs_)
    outer = [c + (rhoE + Wb * k / NB)[:, None] * er + zrow(k)[:, None] * ez for k in range(1, NB + 1)]
    ZF = np.stack([RIM0] + outer, 0)[:, :, 2]
    pad = EH.fat_pad(C['th'], pr) * (1 - C['nasal']); ch = RIM0 - Kc; Lch = np.linalg.norm(ch, axis=1)
    nn = np.cross(np.cross(ch, ez + 0 * ch), ch); nn /= np.maximum(np.linalg.norm(nn, axis=1), 1e-9)[:, None]
    Rp = (Lch ** 2 / 4 + pad ** 2) / np.maximum(2 * pad, 1e-6); Cp = (Kc + RIM0) / 2 + nn * (pad - Rp)[:, None]
    # the ligaments: strongest at the nose side (the tear trough ligament and the orbicularis rising straight off the
    # bone) and the ear side (the lateral orbital thickening), weaker below (the orbicularis retaining ligament, its
    # central part the weakest, PMC2884834), none above, where the fat under the brow lies between skin and bone and
    # the skin moves with the brow. Held above too, the rim's skin was a valley between the fold and the brow (radius 0.4 to 1.6 mm)
    cth, sth = np.cos(np.radians(C['th'])), np.sin(np.radians(C['th'])); lig = np.maximum(cth ** 2, a['LIG_MID'] * np.where(sth < 0, sth ** 2, 0.0)) * np.where(sth > 0, cth ** 2, 1.0)
    zfloor = a['zfloor']
    # the nose side is tied down where, and only where, the skin is attached: the medial canthal tendon, three arms from
    # the anterior and posterior lacrimal crests that merge and split to the two lids (PMC6486368), and the tear trough
    # ligament, which starts "at the level of the medial canthal tendon insertion, just below the anterior lacrimal crest"
    # and runs out under the eye to the medial pupil line (Wong, Hsieh and Mendelson 2012, PubMed 22634656). Above the
    # corner nothing ties it: there the plane runs "from the bridge of the nose to the eye" and the brow's plane slopes
    # "toward the root of the nose" (The Head, Planes; chestofbooks). Tied round the whole rim on the nose side, the skin
    # made a groove on the rim's circle above the corner and rose 0.8 mm again before the lid (the C-fold John marked,
    # 2026-12-15). nb: 1 on the tendon (the inner corner's columns) and under the eye medial of the pupil's inner edge
    xoff = a['rhoE'] * cth; d_en = np.abs((C['th'] - C['a_en'] + 180) % 360 - 180)
    nb = np.maximum(np.exp(-0.5 * (d_en / TENDON_DEG) ** 2), EH._s(0.15, -0.25, sth) * EH._s(-IRIS_R + 2.0, -IRIS_R - 2.0, xoff))
    # the old ridge (John 2026-12-14: "transform the hollows to a flatter ridge like the previous Warden"): the head
    # as it came in, before the region was cut, is a floor for the sheet between the crease and the rim above the eye.
    # Her upper lid stood 1.7 to 2.6 mm forward of the straight line from the fold (8 mm off the eye's axis) to the
    # brow (19 mm), with no dip; the moulded sheet dipped 0.6 to 3 mm behind that line. Weighted by OLD_RIDGE and by
    # how far up the column points, none below the eye (the lower lid keeps its own build)
    ridge = pr.get('ridgeFloor', RIDGE_FLOOR) * EH._s(0.0, 0.5, np.maximum(np.sin(np.radians(C['th'])), 0.0))
    rgr = np.linspace(0.0, float((rhoE + Wb).max()), 90); zold = np.stack([a['zface_in'](0 * rhoE + q_) for q_ in rgr], 1)      # (columns, radii)
    # the sheet: the tarsal plate (pinned), the crease to the rim in rows ROW_STEP apart, the rim, the face's rows
    NF = int(np.clip(np.round(np.median(Lch) / ROW_STEP), 8, 30)); NI = Kr + 1 + NF     # (NI: the rim's row)
    free0 = [Kc + ch * ((i + 1) / (NF + 1)) for i in range(NF)]
    G = np.concatenate([G0, np.stack(free0, 0), RIM0[None], np.stack(outer, 0)], 0); nR = len(G)
    fixed = np.zeros((nR, NTH), bool); fixed[:Kr + 1] = True; fixed[nR - 2:] = True
    soft = a.get('soft'); nS = nM = 0
    if soft:
        # COUPLED (John 2026-12-18: "the shell you used was not coupled"): the lid plate and the conjunctiva's sheet are the
        # same skin as the rest and are solved with it. Held: the sheet's two innermost rows (under the ball's surface)
        # and the margin's rows (the wet line to the lash line, the tarsal plate's stiff edge). Free: the sheet between
        # them and the plate from the lash line to the crease, each drawn to where it was laid (the plate stiffly at
        # mid-lid, where the tarsus is, and hardly at the corners, where the canthal tendons take over) and resting on
        # the eyeball and the lacus as contacts
        nS, nM = soft['n_sleeve'], soft['n_margin']; fixed[2:nS] = False; fixed[nS + nM:Kr + 1] = False
    pk_ = a.get('pocket')
    if pk_ is not None: fixed[:len(pk_)] |= pk_      # (eye_region pocket=1: the fold's laid skin, from the plate's top through the pocket to the fold's front, held where it was laid)
    tens = (0.6 / pr.get('bendLen', a['BEND_LEN'])) ** 2
    rest = None
    if soft and pr.get('sheetRest', 0) > 0:      # (EXPERIMENTAL: the lining keeps the length it was laid with, lid_shell.relax_soft rest; the plica's slack, about 2 mm (Duane's Foundations v1 ch29), is in that length)
        rest = np.zeros((G.shape[0] - 1, G.shape[1])); rest[:nS] = np.linalg.norm(G[1:nS + 1] - G[:nS], axis=2)

    def one_sided(Pq, K, KT, centre, need, k, mask=None):
        d_ = Pq - centre; n_ = np.maximum(np.linalg.norm(d_, axis=1), 1e-9); lo = n_ < need + 0.02
        if mask is not None: lo &= mask
        K[lo] += k; KT[lo] += k * (centre + d_ * (need / n_)[:, None])[lo]

    def masses(Pq, rw, cl):
        K = np.zeros(len(Pq)); KT = np.zeros((len(Pq), 3)); d_ = Pq - c; n_ = np.linalg.norm(d_, axis=1)
        bm = a['bump_v'](d_) if a.get('bump_v') else a['bump'](np.degrees(np.arccos(np.clip(d_[:, 2] / n_, -1, 1)))); skin = rw > Kr if soft else None      # (the cornea's bulge by direction: eye_region)
        one_sided(Pq, K, KT, c, r + tL + bm, 30.0, skin)      # (the eyeball and cornea under the lid's thickness)
        if soft:
            pl = (rw >= nS + nM) & (rw <= Kr); sv = rw < nS
            one_sided(Pq, K, KT, c, r + bm + soft['film'], 30.0, pl)      # (the plate rests on the eyeball across the tear film)
            one_sided(Pq, K, KT, c, r + bm - soft['tuck'] - 0.02, 30.0, sv)      # (the sheet dips under the ball's surface no further than its tuck)
            cr = soft.get('car') or dict(c=[0, 0, -1e6], e=[1, 0, 0], v=[0, 1, 0], ax=[1e-3, 1e-3, 1e-3]); qc = Pq - np.array(cr['c']); qs = np.stack([qc @ np.array(cr['e']) / cr['ax'][0], qc @ np.array(cr['v']) / cr['ax'][1], qc[:, 2] / cr['ax'][2]], 1); sn = np.maximum(np.linalg.norm(qs, axis=1), 1e-9)
            lo = sv & (sn < 1.0) & (rw >= 2); K[lo] += 30.0; KT[lo] += 30.0 * (np.array(cr['c']) + qc / sn[:, None])[lo]      # (the caruncle: a mass in the lacus the sheet lies over)
            ks = np.where(pl, PLATE_K * a['tip'][cl] + PLATE_K0, 0.0) + np.where(sv, SHEET_K, 0.0); K += ks; KT += ks[:, None] * G[np.clip(rw, 0, nR - 1), cl]      # (drawn to where each was laid)
        one_sided(Pq, K, KT, Mrim[cl], Trim[cl], 10.0)      # (the tissue over the bony rim)
        tq = ((Pq - Kc[cl]) * ch[cl]).sum(1) / Lch[cl] ** 2
        one_sided(Pq, K, KT, Cp[cl], Rp[cl], 10.0, (pad[cl] > 0.05) & (tq > 0) & (tq < 1))      # (the fat under the brow, from the crease to the rim)
        out = rw >= NI; kq = np.clip((np.hypot(d_[:, 0], d_[:, 1]) - rhoE[cl]) / Wb[cl] * NB, 0, NB - 1e-6); k0 = kq.astype(int)
        zf = ZF[k0, cl] * (1 - (kq - k0)) + ZF[np.minimum(k0 + 1, NB), cl] * (kq - k0)
        lo = out & (Pq[:, 2] < zf + 0.02); T_ = Pq.copy(); T_[:, 2] = zf; kf = np.where(lo, 10.0, 10.0 * nb[cl] * out)      # (the face outside the rim: brow ridge, nose wall, cheek, temple; on the nose's wall it holds both ways, graded by nb: a switch at one column left an edge at each end of the tied side)
        K += kf; KT += kf[:, None] * T_
        zfl = np.where(rw < nS, soft['zlacus'][cl], zfloor[cl]) if soft else zfloor[cl]
        lo = Pq[:, 2] < zfl + 0.02; T_ = Pq.copy(); T_[:, 2] = zfl; K[lo] += 30.0; KT[lo] += 30.0 * T_[lo]      # (the inner corner's seat)
        sh = (rw > Kr) & (rw < NI) & (ridge[cl] > 0)
        if sh.any():
            rq = np.hypot(d_[:, 0], d_[:, 1]); qi = np.clip(rq / rgr[-1] * (len(rgr) - 1), 0, len(rgr) - 1 - 1e-6); q0 = qi.astype(int)
            zo = c[2] + zold[cl, q0] * (1 - (qi - q0)) + zold[cl, q0 + 1] * (qi - q0)
            lo = sh & (Pq[:, 2] < zo + 0.02) & (zo > c[2] - 100); T_ = Pq.copy(); T_[:, 2] = zo; kr_ = 10.0 * ridge[cl]
            K[lo] += kr_[lo]; KT[lo] += kr_[lo, None] * T_[lo]      # (the old ridge: the sheet lies no further back than her old surface)
        wl = np.exp(-0.5 * ((rw - NI) / LIG_ROWS) ** 2) * (np.abs(rw - NI) <= 3 * LIG_ROWS)      # (a ligament is a band with fat round it, not a line: held along one row, the sheet tented into a kink of radius 0.4 mm)
        T_ = Pq.copy()
        kl = pr.get('ligK', a['LIG_K']) * lig[cl] * wl; T_[:, 2] = G[np.clip(rw, 0, nR - 1), cl, 2]
        K += kl; KT += kl[:, None] * T_      # (the retaining ligaments: each row near the rim held at its first laid depth)
        kn = pr.get('ligNose', LIG_NOSE) * nb[cl] * wl;
        T_ = Pq.copy(); T_[:, 2] = RIM0[cl, 2]
        K += kn; KT += kn[:, None] * T_      # (the nose side's attachment: the skin over the anterior lacrimal crest held at bone plus tissue, see nb)
        return K, KT
    base = [a['key'], bool(soft), nS, nM, (soft or {}).get('car'), pr.get('bendLen', a['BEND_LEN']), NF, sorted((k_, float(v_)) for k_, v_ in pr.items() if isinstance(v_, (int, float))), [hashlib.sha1(open(f, 'rb').read()).hexdigest() for f in (__file__, lid_shell.__file__)]]
    # MOULDING
    kM = _key('mould', base, G0, pad, ridge, zold, pk_ if pk_ is not None else 0)
    GM, iM = _cached(a['cache'], 'mould', kM, lambda: lid_shell.relax_soft(G, fixed, masses, hinge=None if soft else Kr, tension=tens, rest=rest, iters=300, damp=0.35))
    # CARVING: the crease's rows pulled into the moulded surface (toward the eyeball's centre) and the sheet re-settled
    depth, rows = pr.get('carveDepth', 0.0 if pk_ is not None else CARVE_DEPTH), int(pr.get('carveRows', CARVE_ROWS)); tgt = {}      # (with the pocket the crease is the pocket's own turn, hidden under the fold: no groove is cut above it)
    for j in range(1, rows + 1):
        q = GM[Kr + j]; d_ = q - c; tgt[Kr + j] = q - d_ / np.linalg.norm(d_, axis=1)[:, None] * (depth * (1 - (j - 1) / rows))

    def carved(Pq, rw, cl):
        K, KT = masses(Pq, rw, cl)
        for j_, T in tgt.items():
            m = rw == j_; k = 10.0 * a['tip'][cl] * m; K += k; KT += k[:, None] * T[cl]
        return K, KT
    kC = _key('carve', kM, depth, rows)
    GC, iC = _cached(a['cache'], 'carve', kC, lambda: lid_shell.relax_soft(GM, fixed, carved, hinge=None if soft else Kr, tension=tens, rest=rest, iters=120, damp=0.35))
    if soft:
        je_ = int(np.argmin(np.where(a['C']['th'] == a['C']['th'], np.abs(((a['C']['th'] - a['C']['a_en'] + 180) % 360) - 180), 0))); ln_ = lambda Q_: float(np.linalg.norm(np.diff(Q_[:nS + 1, je_], axis=0), axis=1).sum())
        print('lining at the inner corner: laid %.2f mm, after moulding %.2f, after carving %.2f, straight %.2f; tension %.3f' % (ln_(G), ln_(GM), ln_(GC), float(np.linalg.norm(GC[nS, je_] - GC[0, je_])), tens))
    info = dict(masses=dict(fat_pad_max=float(pad.max()), rows_crease_to_rim=NF, rim_row=NI), mould=iM, carve=iC)
    return (GM if pr.get('stage', 4) < 4 else GC), nR, info


def main(a):
    import subprocess
    import eye_region as ER
    quick = '--quick' in a; a = [x for x in a if x != '--quick']; geo, out = a[0], a[1]; os.makedirs(out, exist_ok=True)
    kv = [x for x in a[2:] if '=' in x] + ['mould=1']; T = {}; t0 = time.time()
    tmp = os.path.join(out, 'one_eye.json')
    for side, src, dst in ((1, geo, tmp), (-1, tmp, os.path.join(out, 'geo.json'))):
        t = time.time(); ER.main([src, dst, '--side', str(side)] + kv); T['eye %+d' % side] = round(time.time() - t, 2)
    os.remove(tmp); here = os.path.dirname(os.path.abspath(__file__)); root = os.path.normpath(os.path.join(here, '..', '..', '..'))
    t = time.time(); subprocess.run([sys.executable, os.path.join(root, 'tools/gauges/face/mould_gauge.py'), os.path.join(out, 'geo.json'), out], check=True); T['gauge'] = round(time.time() - t, 2)
    clay = os.path.join(root, 'tools/gauges/face/mesh_clay.cjs'); t = time.time()
    subprocess.run(['node', clay, os.path.join(out, 'geo.json'), os.path.join(out, 'clay_both.png'), '1', '58', 'mid'], check=True, capture_output=True)
    if not quick: subprocess.run(['node', clay, os.path.join(out, 'geo.json'), os.path.join(out, 'clay_eye.png'), '1', '34'], check=True, capture_output=True)
    T['clay'] = round(time.time() - t, 2); T['total'] = round(time.time() - t0, 2)
    json.dump(T, open(os.path.join(out, 'timings.json'), 'w'), indent=1); print(json.dumps(T))


if __name__ == '__main__':
    main(sys.argv[1:])
