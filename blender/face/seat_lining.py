#!/usr/bin/env python3
"""The lids' lining laid on the eyeball (John 2026-12-12: "make the eye wider and occupy more of the volume, too much
empty space").

Measured on Blender's front render (skull_build request 480, 12.8 px per mm at the 61.1 mm pupil distance): the lid
opening is 28 mm wide, which is right (Packiriswamy et al. 2012: palpebral fissure 29.6 mm at a 63.6 mm pupil distance,
28.4 mm at ours). The inner corner sits 14.2 mm in from the pupil (norm 14.8 mm). Inside that opening the white of the
eye shows over only 18.6 mm. Pink lining fills the last 7 mm on the inner side and 2.5 mm on the outer side. That
lining is the creator's old wet surface and inner-corner web, made for its lid-hugging globe; it stands up to 4 mm in
front of the 24.2 mm sphere.

In the living eye the conjunctiva lines the globe and the back edge of each lid margin rests on it. The only tissue
inside the opening that stands proud of the globe is the caruncle, about 3 mm broad (Nature Eye 2009, eye2008316:
"about 5 mm high and 3 mm broad"). So every skin point that faces the eyeball's centre (the segment from the point to
the centre crosses no other skin) and stands outside the globe is moved along its ray onto the globe, 0.05 mm proud.
Points in the last 3 mm before the inner corner (the caruncle) are left as they are, with a 1.5 mm blend.

    python3 blender/face/seat_lining.py GUIDE_FACE.npz OUT.npz
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
R_GLOBE = 12.1        # Bekerman, Gottlieb and Vaiman 2014 (as face_pegs.GLOBE_R)
PROUD = 0.05          # the tear film between lining and globe, mm (PROVISIONAL)
CARUNCLE = 3.0        # its breadth, mm (Nature Eye 2009)
BLEND = 1.5           # mm over which the caruncle keeps its own shape (EXPERIMENTAL)
EXCESS = 5.0         # the most a lining point stands in front of the globe (the inner-corner web, 4.4 mm measured); more is a lid margin, mm
SMOOTH = 6           # passes of neighbour averaging on the displacement, so the moved lining joins its rim without a step
REACH = 8.0           # only points within this of the globe's surface are lining candidates, mm


def _crosses(T, a, b):
    """True where the segment a -> b (b the same point for all) crosses a triangle of T, for each row of a"""
    A, e1, e2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; out = np.zeros(len(a), bool)
    for k, o in enumerate(a):
        d = b - o; L = np.linalg.norm(d); d = d / L; h = np.cross(d, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-12
        f = 1 / np.where(ok, det, 1); s = o - A; u = f * (s * h).sum(1); q = np.cross(s, e1); v = f * (q @ d); t = f * (e2 * q).sum(1)
        out[k] = (ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4) & (t < L - 1e-4)).any()
    return out


def _ray_any(T, a):
    """True where the ray from a toward the viewer (+z) hits a triangle of T"""
    A, e1, e2 = T[:, 0], T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; d = np.array([0, 0, 1.0]); h = np.cross(d, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-12
    f = 1 / np.where(ok, det, 1); out = np.zeros(len(a), bool)
    for k, o in enumerate(a):
        s = o - A; u = f * (s * h).sum(1); q = np.cross(s, e1); v = f * (q @ d); t = f * (e2 * q).sum(1)
        out[k] = (ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4)).any()
    return out


def _smooth(disp, F, idx, n):
    """average the displacement over mesh neighbours n times, only inside a 2-ring of the moved points"""
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]; E = np.r_[E, E[:, ::-1]]
    zone = np.zeros(len(disp), bool); zone[idx] = True
    for _ in range(2): zone[E[zone[E[:, 0]], 1]] = True
    keep = disp.copy()
    for _ in range(n):
        acc = np.zeros_like(disp); cnt = np.zeros(len(disp)); np.add.at(acc, E[:, 0], disp[E[:, 1]]); np.add.at(cnt, E[:, 0], 1)
        avg = acc / np.maximum(cnt, 1)[:, None]; disp = np.where(zone[:, None], 0.5 * disp + 0.5 * avg, disp)
    return disp


def seat(V, F, ec, report=None):
    V = V.copy(); rep = {}
    for side in (1, -1):
        c = ec * [side, 1, 1]; D = V - c; d = np.linalg.norm(D, axis=1)
        cand = np.nonzero((d > R_GLOBE + PROUD) & (d < R_GLOBE + REACH) & (D[:, 2] > 0))[0]
        near = np.isin(F, np.nonzero(d < R_GLOBE + REACH + 6)[0]).any(1); T = V[F[near]]
        # a point faces the centre when its own triangles are not counted: nudge the start 0.02 mm toward the centre
        a = V[cand] + (c - V[cand]) / d[cand, None] * 0.02
        sees = ~_crosses(T, a, c)
        # and is seen from the front (the opening, not the lining hidden under the lids or the lids' own backs)
        fr = ~_crosses(T, V[cand] + [0, 0, 0.02], V[cand] + [0, 0, 300.0]) if False else ~_ray_any(T, V[cand] + [0, 0, 0.02])
        idx = cand[sees & fr]
        x_med = side * D[idx, 0]; canth = x_med.min()
        w = np.clip((x_med - (canth + CARUNCLE)) / BLEND, 0, 1); w = w * w * (3 - 2 * w)
        # straight back along the view onto the globe (a radial move slides the web toward the pupil and keeps it in
        # front of the white); past the globe's outline, radially
        rho2 = D[idx, 0] ** 2 + D[idx, 1] ** 2; inside = rho2 < (R_GLOBE - 0.3) ** 2; u = D[idx] / d[idx, None]
        tgt = c + u * (R_GLOBE + PROUD); zb = np.sqrt(np.maximum((R_GLOBE + PROUD) ** 2 - rho2, 0))
        tgt[inside] = np.c_[V[idx][inside, :2], c[2] + zb[inside]]
        ex = np.linalg.norm(V[idx] - tgt, axis=1); w = w * np.clip((EXCESS - ex) / 1.0, 0, 1)      # (the lid margins and anything deeper are not lining)
        disp = np.zeros_like(V); disp[idx] = (tgt - V[idx]) * w[:, None]
        disp = _smooth(disp, F, idx, SMOOTH)
        V = V + disp; mv = np.linalg.norm(disp, axis=1)
        rep['side %+d' % side] = dict(candidates=int(len(cand)), facing_centre=int(sees.sum()), seen_from_front=int(len(idx)), moved=int((mv > 0.01).sum()),
                                     moved_mm_p50=round(float(np.median(mv[mv > 0.01])), 2), moved_mm_max=round(float(mv.max()), 2),
                                     canthus_mm_from_axis=round(float(-canth), 2))
    if report is not None: report.update(rep)
    return V


def main(src, out):
    import skull_landmarks as SL, tissue_sdf as TS
    b = dict(np.load(src)); L, _ = SL.landmarks(); _, ec = TS.eyeballs(L); rep = {}
    b['V'] = seat(b['V'], b['F'], ec, rep); print(rep)
    np.savez_compressed(out, **b)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])


# ---- v2 (John 2026-12-12: "seamless fit with only a tiny triangle like this", photo; "the sclera is so uneven
# because there is much space left on the inside") ----
# Measured on John's photo (iris diameter D as the unit): white on the inner side 0.55 D, pink triangle 0.26 D,
# white on the outer side 0.33 D (an oblique photo: the two whites average 0.44 D). Ours, Blender front: inner white
# 0.14 D, pink 0.60 D, outer white 0.49 D. A horizontal section through the pupil shows why: the lid lining (the
# creator's painted wet surface, dark in the paint) spans 12 mm either side of the pupil, as it should, but on the
# inner side it ramps up out of the ball from 7.5 mm in to the inner corner, standing up to 8 mm in front of the
# white. The lining is moved back under the eyeball's surface wherever it lies inside the ball's outline; past the
# outline (the last 2 to 3 mm before the inner corner) it stays, and that is the tiny triangle.
LINING_G = (0.55, 0.64)   # paint green channel: below the first the lining, above the second skin (bimodal, measured)
UNDER = 0.15              # how far under the ball's surface the lining is laid, mm (PROVISIONAL)
EDGE = 0.4                # the band inside the ball's outline over which the push fades out, mm (EXPERIMENTAL)


def seat_paint(V, F, ec, col, report=None):
    V = V.copy(); rep = {}; g = col[:, 1]; wl = 1 - np.clip((g - LINING_G[0]) / (LINING_G[1] - LINING_G[0]), 0, 1); wl = wl * wl * (3 - 2 * wl)
    for side in (1, -1):
        c = ec * [side, 1, 1]; D = V - c; rho = np.hypot(D[:, 0], D[:, 1])
        m = (wl > 0) & (rho < R_GLOBE) & (D[:, 2] > 0) & (np.linalg.norm(D, axis=1) < R_GLOBE + 10)
        zb = np.sqrt(np.maximum((R_GLOBE - UNDER) ** 2 - rho[m] ** 2, 0)); over = D[m, 2] - zb
        w = wl[m] * np.clip((R_GLOBE - rho[m]) / EDGE, 0, 1); dz = -np.maximum(over, 0) * w
        disp = np.zeros_like(V); disp[np.nonzero(m)[0], 2] = dz; disp = _smooth(disp, F, np.nonzero(m)[0][dz < -0.01], 3)
        V = V + disp; mv = -disp[:, 2]
        rep['side %+d' % side] = dict(lining_points=int(m.sum()), moved=int((mv > 0.01).sum()), back_mm_max=round(float(mv.max()), 2), back_mm_p50=round(float(np.median(mv[mv > 0.01])), 2) if (mv > 0.01).any() else 0)
    if report is not None: report.update(rep)
    return V


def main_paint(src, out):
    import skull_landmarks as SL, tissue_sdf as TS, guide_face as GF
    b = dict(np.load(src)); L, _ = SL.landmarks(); _, ec = TS.eyeballs(L); col = np.load(GF.PAINT)['col'].astype(float) / 255.0; rep = {}
    b['V'] = seat_paint(b['V'], b['F'], ec, col, rep); print(rep); np.savez_compressed(out, **b)


# ---- v3 (John 2026-12-12: "do it properly, read more") ----
# Read: the posterior lid margin "is sharp and applied to the globe"; the margin is 2 mm wide; the lateral canthus is
# acute and lies on the globe; the medial canthus is "rounded and separated from the eye by a small bay, the tear
# lake", which holds the caruncle and the plica (Ento Key, Anatomy, ch. 1). The puncta stand 6.0 and 6.5 mm from the
# medial canthus (Medscape, eyelid anatomy): that far the margins leave the globe. The caruncle is about 3 mm broad
# and 5 mm high (Nature Eye 2009). CG practice: the lid margin wraps the eyeball's curve with a small controlled gap
# for the wet line (Bevelfish, Realistic character eye modelling), and the tear line is found where the socket's
# radial edges meet the eyeball (US patent application 20140210815).
# Measured here: the lining's edge (the paint's boundary between lid skin and wet lining) lies on a flat sheet
# (best-fit sphere radius over 1 m, 0.3 mm rms), tilted about 14 degrees, nose side forward. It cuts 3.1 mm inside
# the 24.2 mm globe at the middle and stands 5.6 mm in front of it at the inner corner. The lids were built on the
# creator's old flat-backed socket, not on a sphere, so the globe passes out through the sheet on the nose side and
# the sheet shows as pink.
# So the lining is made a shell on the globe: every lining point that stands outside the globe's surface goes
# radially onto it (just under it, so the white hides it), from the outer corner round to the plica. Only the
# caruncle's 3 mm at the inner corner stay, blended in over 1.5 mm. Lid skin within 2 mm of the lining's edge (the
# margin) follows, fading out, so the margin's back edge comes onto the globe without a step.
MARGIN_W = 2.0        # the lid margin's width, mm (Ento Key)
BLEND_C = 0.6         # mm over which the caruncle rises from the globe: the plica is a fold, not a slope (EXPERIMENTAL)


def seat_shell(V, F, ec, col, report=None):
    from scipy.spatial import cKDTree
    V = V.copy(); rep = {}; g = col[:, 1]; wl = 1 - np.clip((g - LINING_G[0]) / (LINING_G[1] - LINING_G[0]), 0, 1); wl = wl * wl * (3 - 2 * wl)
    Rt = R_GLOBE - UNDER
    for side in (1, -1):
        c = ec * [side, 1, 1]; D = V - c; d = np.linalg.norm(D, axis=1); xm = D[:, 0] * side      # (xm: toward the temple)
        reg = (d < R_GLOBE + 10) & (D[:, 2] > -2)
        lin = reg & (wl > 0.5); canth = xm[lin].min()                                          # the lining's inner end: the corner
        # the lining: radially onto the globe where it stands outside; the caruncle's 3 mm kept
        wc = np.clip((xm - (canth + CARUNCLE - BLEND_C / 2)) / BLEND_C, 0, 1); wc = wc * wc * (3 - 2 * wc)      # (the blend centred on the caruncle's edge, the plica)
        # lid skin near the lining's edge follows, fading over the margin's width
        kd = cKDTree(V[lin]); dist, _ = kd.query(V[reg]); wn = np.zeros(len(V)); wn[reg] = 1 - np.clip(dist / MARGIN_W, 0, 1); wn = wn * wn * (3 - 2 * wn)
        w = np.maximum(wl, wn) * wc * reg
        over = np.maximum(d - Rt, 0); disp = -(D / np.maximum(d, 1e-9)[:, None]) * (over * w)[:, None]
        # skin (not lining) is only pulled as far as the lining next to it went: scale by the nearest lining point's move
        idx = np.nonzero(disp.any(1))[0]; disp = _smooth(disp, F, idx, 4)
        V = V + disp
        # the smoothing gives some of the move back: the lining proper is set under the globe again, exactly
        D2 = V - c; d2 = np.linalg.norm(D2, axis=1); hard = (wl * wc > 0.9) & reg & (d2 > Rt)
        fix = -(D2[hard] / d2[hard, None]) * (d2[hard] - Rt)[:, None]; V[hard] += fix; disp[hard] += fix
        mv = np.linalg.norm(disp, axis=1)
        rep['side %+d' % side] = dict(lining=int(lin.sum()), moved=int((mv > 0.01).sum()), move_mm_p50=round(float(np.median(mv[mv > 0.01])), 2), move_mm_max=round(float(mv.max()), 2), corner_mm_in=round(float(-canth), 2))
    if report is not None: report.update(rep)
    return V


def main_shell(src, out):
    import skull_landmarks as SL, tissue_sdf as TS, guide_face as GF
    b = dict(np.load(src)); L, _ = SL.landmarks(); _, ec = TS.eyeballs(L); col = np.load(GF.PAINT)['col'].astype(float) / 255.0; rep = {}; V0 = b['V']
    b['V'] = seat_shell(V0, b['F'], ec, col, rep); print(rep)
    F = b['F']; n0 = np.cross(V0[F[:, 1]] - V0[F[:, 0]], V0[F[:, 2]] - V0[F[:, 0]]); n1 = np.cross(b['V'][F[:, 1]] - b['V'][F[:, 0]], b['V'][F[:, 2]] - b['V'][F[:, 0]])
    a0 = np.linalg.norm(n0, axis=1); a1 = np.linalg.norm(n1, axis=1); ok = a0 > 1e-12; cs = (n0 * n1).sum(1)[ok] / (a0[ok] * a1[ok] + 1e-18)
    print('triangles turned over 90 deg: %d, over 45 deg: %d' % ((cs < 0).sum(), (cs < 0.707).sum())); np.savez_compressed(out, **b)
