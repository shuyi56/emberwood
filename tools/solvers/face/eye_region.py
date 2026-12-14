#!/usr/bin/env python3
"""The eye region generated from its parameters: new geometry on the eyeball, not a warp of the old lids.

    python3 tools/solvers/face/eye_region.py GEO.json OUT.json [--side 1|-1] [key=value ...]

GEO.json is tools/face-creator/dump-geo.cjs's dump. OUT.json holds one mesh {v, f} in mm (the head with the old eye
region cut out, the generated ring stitched in, the lacus at the inner corner) and the eyeballs, for
tools/gauges/face/mesh_clay.cjs and lid_standoff.py. EXPERIMENTAL: one eye, clay only, not in the page yet.

Why: lid_seat.py slid the old lids to the sourced outline and they tore (moves of 4 mm round the ball, 15 mm at
worst; the inner corner has no lid at all on this head). Here every vertex is where a parameter puts it.

The frame is the eyeball: centre c, z forward, e_r(theta) out from the pupil centre in the face's front plane
(theta 0 toward the ear, 90 up). Round the ring (2 degrees a column), each column is one path in the plane (rho, z):
  1. wet point on the opening's outline (lid_seat.outline: width, corners, MRD1, MRD2), on the eyeball, or past the
     ball's edge at the inner corner on the lacus plane (the caruncle's seat);
  2. margin MARGIN thick square to that surface, with a rounded lip;
  3. the lid on the surface's shell for the platform, MARGIN easing to lidThick;
  4. the fold: its underside rises from the crease at the platform's end for foldThick, then its edge, a roll of
     skin 1 mm in radius, turns toward the brow (foldThick is how far the fold stands off the lid: E);
  5. one curve from the roll's top through the hollow to the face's own surface at the region's edge, arriving along
     the face's own slope; the eyeball plus the lid is its floor.
The parameters, bounds and sources are lid_seat.FREE. Fixed here (E = experimental):
  REACH_UP 12.5, REACH_LO 12, REACH_SIDE 8 mm  E  how far past the outline the region runs in the front plane: up, just short
           of the brow's lower edge (lashes to brow 11.8 +/- 3.9 along the skin, van den Bosch 1999)
  LACUS_Z 4.0 mm  E  the inner corner's seat, ahead of the eyeball's centre: no depth for the medial canthus was found
"""
import json
import os
import sys

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lid_seat as LS  # noqa: E402

REACH_UP, REACH_LO, REACH_SIDE = 12.5, 12.0, 8.0
LACUS_Z = 4.0
BROW_AHEAD = 10.0      # mm, the brow's soft tissue ahead of the cornea (Yaremchuk): 0.41 of the globe. The rim's first parameter
CORNER_ROUND = 2.5      # degrees round the ring over which the outline's corners are rounded (E): a canthus is not a knife point, and a sharp one creases every row outside it
NTH = 180
sm = LS.sm


def angdist(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def columns(pr, r):
    """per ring column: outline distance, corner angles, and the profile's local settings"""
    th = np.arange(NTH) * (360.0 / NTH); oa, orh = LS.outline(pr); rho0 = np.interp((th - oa[0]) % 360 + oa[0], oa, orh)
    kk = np.arange(-4, 5); kw = np.exp(-0.5 * (kk * (360.0 / NTH) / CORNER_ROUND) ** 2); rho0 = sum(w_ * np.roll(rho0, k_) for k_, w_ in zip(kk, kw)) / kw.sum()
    a_ex, a_en = oa[0] % 360, oa[64] % 360      # (the table starts at the outer corner; its 65th point is the inner)
    up = np.sin(np.radians(th)); wu = sm(-0.35, 0.35, up); d_en, d_ex = angdist(th, a_en), angdist(th, a_ex)
    tip = sm(0, 20, np.minimum(d_en, d_ex)); nasal = sm(60, 25, d_en)      # (1 at the inner corner)
    show = (pr['lidShowLo'] + (pr['lidShowUp'] - pr['lidShowLo']) * wu) * (0.4 + 0.6 * tip)
    rf = np.maximum(pr['foldThick'] * wu * sm(0, 15, d_ex) * sm(10, 45, d_en), 1e-3)      # (how far the fold stands off the lid at its edge)
    hol = (pr['hollowLo'] + (pr['hollowUp'] - pr['hollowLo']) * wu) * (0.4 + 0.6 * tip)
    reach = REACH_SIDE + (REACH_LO + (REACH_UP - REACH_LO) * wu - REACH_SIDE) * np.abs(up)
    zc = -r + (LACUS_Z + r) * nasal      # (the plane the surface turns onto: far behind the ball except at the inner corner)
    return dict(th=th, rho0=rho0, wu=wu, tip=tip, nasal=nasal, show=show, rf=rf, hol=hol, reach=reach, zc=zc, a_en=a_en, a_ex=a_ex)


def surf(a, rho0, zc, r):
    """the surface the lid lies on, a mm along it from the wet point: the eyeball, then the lacus plane. (rho, z, n_rho, n_z)"""
    ps = np.arccos(np.clip(zc / r, -1, 1)); p0 = np.arcsin(np.minimum(rho0 / r, 1)); onb = (p0 < ps) & (rho0 < r)
    astar = np.where(onb, r * (ps - p0), 0.0); rs = np.where(onb, r * np.sin(ps), rho0)
    ph = np.minimum(p0 + a / r, ps); b = np.maximum(a - astar, 0); w = sm(0, 1.5, b) if np.ndim(b) else float(sm(0, 1.5, b))
    w = np.where(onb, w, 1.0); ball = a < astar
    rho = np.where(ball, r * np.sin(ph), rs + b); z = np.where(ball, r * np.cos(ph), np.where(onb, r * np.cos(ps), zc))
    nr, nz = np.sin(ph) * (1 - w), np.cos(ph) * (1 - w) + w; nn = np.hypot(nr, nz)
    return rho, z, nr / nn, nz / nn


def build(geo, side, pr, mesh='nt'):
    d = json.load(open(geo)); V = np.array(d[mesh]['v'], float).reshape(-1, 3) * LS.K; F = np.array(d[mesh]['f']).reshape(-1, 3)
    balls = [(np.array(e['v'], float).reshape(-1, 3) * LS.K, np.array(e['f']).reshape(-1, 3)) for e in d['eyes']]
    E, EF = [b for b in balls if np.sign(b[0][:, 0].mean()) == side][0]; c, r = LS.fit_ball(E)
    # the rim: the brow brought to its sourced depth ahead of the cornea. A small, smooth move of the face above the
    # region (it is under 2 mm on this head), in the eyeball's front-plane coordinates, fading out up the forehead
    apex = E[:, 2].max(); h0 = trimesh.Trimesh(V, F, process=False); yy = np.arange(8.0, 24.0, 0.5); o = np.c_[np.full(len(yy), c[0]), c[1] + yy, np.full(len(yy), c[2] + 200.0)]
    loc, ri, _ = h0.ray.intersects_location(o, np.repeat([[0, 0, -1.0]], len(o), 0), multiple_hits=True); zb = np.full(len(o), -1e9); np.maximum.at(zb, ri, loc[:, 2])
    kb = int(np.argmax(zb)); brow_now = float(zb[kb] - apex); rb = float(yy[kb]); back = brow_now - pr.get('browAhead', BROW_AHEAD)
    dv0 = V - c; rv0 = np.hypot(dv0[:, 0], dv0[:, 1]); sn0 = dv0[:, 1] / np.maximum(rv0, 1e-9)
    wb = sm(-0.2, 0.5, sn0) * sm(6.0, rb, rv0) * (1 - sm(rb, rb + 22.0, rv0)) * sm(0.0, 8.0, side * V[:, 0]) * (dv0[:, 2] > -20)
    V = V.copy(); V[:, 2] -= back * wb
    C = columns(pr, r); th = np.radians(C['th']); er = np.cos(th)[:, None] * np.array([side, 0, 0.]) + np.sin(th)[:, None] * np.array([0, 1., 0]); ez = np.array([0, 0, 1.])
    M, FILM, LIP, tL = LS.MARGIN, LS.FILM, pr['lidLip'], pr['lidThick']; rho0, zc, show, rf = C['rho0'], C['zc'], C['show'], C['rf']
    A1 = np.maximum(show, LIP + 0.2); re = np.minimum(1.0, 0.5 * rf)      # (the fold's edge is a roll of skin about 1 mm in radius; behind it the fold's underside drops straight to the crease)
    rows = [(0 * rho0, 0 * rho0 + FILM), (0 * rho0, 0 * rho0 + 0.5 * M), (0 * rho0, 0 * rho0 + M - LIP)]
    rows += [(LIP * (1 - np.cos(q)) + 0 * rho0, M - LIP + LIP * np.sin(q) + 0 * rho0) for q in np.radians([30, 60, 90])]
    for k in np.linspace(0, 1, 9)[1:]:
        a = LIP + (A1 - LIP) * k; rows.append((a, M + (tL - M) * np.clip(a / show, 0, 1)))
    # the region's edge on the face: straight in from the front
    head = trimesh.Trimesh(V, F, process=False); rhoE = rho0 + C['reach']

    def zface(rho):
        o = c + rho[:, None] * er + ez * 200.0; loc, ri, _ = head.ray.intersects_location(o, np.repeat(-ez[None], len(o), 0), multiple_hits=True)
        z = np.full(len(o), -1e9); np.maximum.at(z, ri, loc[:, 2] - c[2]); return z
    zE, zE2 = zface(rhoE), zface(rhoE + 1.5); tEp, tEz = 1.5 / np.hypot(1.5, zE2 - zE), (zE2 - zE) / np.hypot(1.5, zE2 - zE)
    # the fold's roll: from under itself on the platform, round its edge, until it heads for the brow. A full half
    # turn would send the fold's front back along the eyeball and leave a cave under the brow
    P = []
    for a, h in rows:
        ro2, z2, nr2, nz2 = surf(a, rho0, zc, r); P.append((ro2 + h * nr2, z2 + h * nz2))
    # the fold, in the plane (rho, z): from the crease at the platform's end its underside runs toward the viewer (10
    # degrees up from the eye's axis: a radial underside sends the fold's edge up and leaves an awning), then the
    # edge rolls until it heads for the brow
    Kp, Kz = P[-1]; up_, uz_ = np.sin(np.radians(10.0)), np.cos(np.radians(10.0)); wp_, wz_ = uz_, -up_
    for k in np.linspace(0, 1, 5)[1:]: P.append((Kp + up_ * (rf - re) * k, Kz + uz_ * (rf - re) * k))
    Wp, Wz = P[-1]; cp_, cz_ = Wp + re * wp_, Wz + re * wz_; ae = np.clip(np.arctan2((rhoE - cp_) * wp_ + (zE - cz_) * wz_, (rhoE - cp_) * up_ + (zE - cz_) * uz_), 0.0, 0.75 * np.pi)
    for k in np.linspace(0, 1, 7)[1:]: al = ae * k; P.append((cp_ - re * wp_ * np.cos(al) + re * up_ * np.sin(al), cz_ - re * wz_ * np.cos(al) + re * uz_ * np.sin(al)))
    ro, z, nr, nz = surf(A1, rho0, zc, r); tp_, tz_ = nz, -nr
    Tp, Tz = P[-1]; wr = sm(0.05, 0.4, rf); tTp, tTz = tp_ + (up_ * np.cos(ae) + wp_ * np.sin(ae) - tp_) * wr, tz_ + (uz_ * np.cos(ae) + wz_ * np.sin(ae) - tz_) * wr
    tn = np.hypot(tTp, tTz); tTp, tTz = tTp / tn, tTz / tn
    chp, chz = rhoE - Tp, zE - Tz; Lc = np.hypot(chp, chz); dt = chz / Lc; hp, hz = dt * chp / Lc, -(1 - dt * chz / Lc)      # (into the orbit: -z less its part along the line)
    D = C['hol'] / 0.75; B1 = (Tp + 0.2 * Lc * tTp + hp * D, Tz + 0.2 * Lc * tTz + hz * D); B2 = (rhoE - 0.35 * Lc * tEp + hp * D, zE - 0.35 * Lc * tEz + hz * D)
    for u in np.linspace(0, 1, 23)[1:]:
        v = 1 - u; p = v ** 3 * Tp + 3 * v * v * u * B1[0] + 3 * v * u * u * B2[0] + u ** 3 * rhoE; q = v ** 3 * Tz + 3 * v * v * u * B1[1] + 3 * v * u * u * B2[1] + u ** 3 * zE
        cr = np.hypot(p, q); rm = r + tL; k = (0.5 * (cr + rm + np.sqrt((cr - rm) ** 2 + 0.25)) - 0.25 * np.exp(-np.maximum(cr - rm, 0))) / cr
        k = np.where(u < 1, 1 + (k - 1) * (1 - C['nasal']), 1.0); P.append((p * k, q * k))      # (the ball's floor, not at the inner corner where the lid is off the ball)
    nR = len(P); G = np.stack([c + p[:, None] * er + q[:, None] * ez for p, q in P], 0)      # (row, column, 3)
    pv = G.reshape(-1, 3); idx = lambda i, j: i * NTH + (j % NTH); pf = []
    for i in range(nR - 1):
        for j in range(NTH): pf += [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)), (idx(i, j), idx(i + 1, j + 1), idx(i, j + 1))]
    # the lacus: the inner corner's floor between the lids, behind the ball's edge
    nas = np.nonzero(-np.cos(th) * rho0 > 9.5)[0]
    if len(nas) > 2:
        order = nas[np.argsort((C['th'][nas] - C['a_en'] + 180) % 360)]; ctr = pv[order].mean(0) - ez * 0.3; ci = len(pv); pv = np.r_[pv, ctr[None]]
        for a, b in zip(order[:-1], order[1:]): pf.append((ci, b, a))
    # the head with the old region cut out, and the two edges stitched
    dv = V - c; rv = np.hypot(dv[:, 0], dv[:, 1]); tv = np.degrees(np.arctan2(dv[:, 1], side * dv[:, 0])) % 360
    rEv = np.interp(tv, np.r_[C['th'], 360.0], np.r_[rhoE, rhoE[0]]); inside = (rv < rEv + 0.8) & (dv[:, 2] > -10)
    cut = inside[F].any(1); keep = F[~cut]; cutv = np.zeros(len(V), bool); cutv[F[cut].ravel()] = True; keptv = np.zeros(len(V), bool); keptv[keep.ravel()] = True
    # the hole's edge, walked along its own edges (a jagged edge is not in angle order)
    ke = np.sort(np.r_[keep[:, [0, 1]], keep[:, [1, 2]], keep[:, [2, 0]]], 1); ue, cnt = np.unique(ke, axis=0, return_counts=True); be = ue[cnt == 1]
    be = be[cutv[be].all(1) & (dv[be, 2] > -10).all(1) & (rv[be] < rEv[be] + 6).all(1)]; nb = {}
    for u_, v_ in be: nb.setdefault(int(u_), []).append(int(v_)); nb.setdefault(int(v_), []).append(int(u_))
    start = int(be[np.argmax(dv[be[:, 0], 2]), 0]); loop = [start]; prev = -1
    while True:
        nx = [w for w in nb[loop[-1]] if w != prev]
        if not nx or nx[0] == start or len(loop) > len(be) + 5: break
        prev = loop[-1]; loop.append(nx[0])
    loop = np.array(loop); tl = np.degrees(np.unwrap(np.radians(tv[loop])))
    if tl[-1] < tl[0]: loop = loop[::-1]
    loop = np.roll(loop, -int(np.argmin(tv[loop]))); tl = np.degrees(np.unwrap(np.radians(tv[loop]))); tl = np.maximum.accumulate(tl)
    off = len(V); outer = (nR - 1) * NTH + np.arange(NTH) + off; st = []; i = j = 0; nl = len(loop); ta = C['th']; tb = tl
    while i < NTH or j < nl:      # (zip the two rings by angle)
        a_next = ta[i + 1] if i + 1 < NTH else 360.0 + ta[0]; b_next = tb[j + 1] if j + 1 < nl else 360.0 + tb[0]
        if j >= nl or (i < NTH and a_next <= b_next): st.append((outer[i % NTH], loop[j % nl], outer[(i + 1) % NTH])); i += 1
        else: st.append((outer[i % NTH], loop[j % nl], loop[(j + 1) % nl])); j += 1
    allv = np.r_[V, pv]; allf = np.r_[keep, np.array(pf) + off, np.array(st)]
    # windings: the generated faces must face out of the head like the skin's
    m = trimesh.Trimesh(allv, allf, process=False); gen = np.arange(len(keep), len(allf)); fn = m.face_normals[gen]; fc = m.triangles_center[gen] - c
    if (fn * fc).sum(1).mean() < 0: allf[gen] = allf[gen][:, ::-1]
    info = dict(brow_before=brow_now, brow_moved_back=float(back), side=int(side), c=c.tolist(), r=float(r), rows=nR, cols=NTH, cut_faces=int(cut.sum()), loop=int(nl), new_points=int(len(pv)),
                en=[float(-pr['enIn']), float(-pr['enDown'])], ex=[float(pr['openW'] - pr['enIn']), float(pr['exUp'] - pr['enDown'])])
    return allv, allf, info, d


def main(a):
    side = int(a[a.index('--side') + 1]) if '--side' in a else 1; pr = {k: v[0] for k, v in LS.FREE.items()}
    pr.update(hollowUp=0.0, foldThick=4.0, browAhead=BROW_AHEAD)      # (E: a full fold, no hollow, until the fold's fullness has a source)
    for kv in a[2:]:
        if '=' in kv: k, v = kv.split('='); pr[k] = float(v)
    v, f, info, d = build(a[0], side, pr); info['params'] = pr
    json.dump(dict(nt=dict(v=(v / LS.K).ravel().tolist(), f=f.ravel().tolist()), eyes=d['eyes'], info=info), open(a[1], 'w'))
    print(json.dumps({k: info[k] for k in ('side', 'rows', 'cols', 'cut_faces', 'loop', 'new_points', 'brow_before', 'brow_moved_back')}))


if __name__ == '__main__':
    main(sys.argv[1:])
