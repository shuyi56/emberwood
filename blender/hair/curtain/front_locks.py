"""h25: front flicks as separate locks that run past the sheet along John's strokes.

    python3 blender/hair/curtain/front_locks.py GUIDES.npz OUT.npz

John marked two front flicks on the h24 close-up ("more flicks at the front of the ends") and chose "longer front
locks on strokes". The h24 diagnosis (h24/flick-diagnosis.png) found his strokes entirely below the sheet: they start
at the curtain's front edge (x 49 to 56 mm, z 69 to 76 mm) and sweep out and down 17 to 36 deg below horizontal to
x 82 to 98 mm, z 53 to 56 mm. Every earlier lock was cut out of the sheet's own hair and so could only be shorter.

Each front lock is its own bundle of hairs: it grows from the front of the part with the curtain's innermost guide,
follows it down to where that guide meets the stroke's start, then follows the stroke (both of John's strokes,
mirrored and averaged, since John asked for the picture's right side mirrored onto the left), and ends in a sharp tip
with a small downward hook (his left stroke's end turns down). Depth: from the guide where they meet, easing 19 mm
back toward the jaw over the stroke (the guide itself goes back 33 mm over its last 15 mm in x as it wraps the jaw),
then kept CLEAR_MM off the skin.

LOCKS per side: the stroke lock, and a second one STEP_MM higher and SHORTER_MM shorter, so the front reads as a few
pieces rather than one (John: "more flicks"). Each lock: HAIRS hairs in a disk R_MM across at its widest, narrowing
to a point over the last TAPER of its length; seeded.
"""
import json, sys
import numpy as np

# John's strokes, phone pixels on the h24 close-up, mapped to head mm (render 4.67 px/mm, centre x 700, top z 150 mm;
# phone image starts x 36, y 1085, scale 0.843)
STROKE_L = [(435, 1405), (380, 1410), (320, 1428), (270, 1448), (240, 1465)]
STROKE_R = [(845, 1378), (870, 1405), (900, 1432), (930, 1450), (950, 1455)]
HOOK_MM, HOOK_DEG = 10.0, 30.0
# h26, John: "don't follow my lines, just flick those lines properly like the back". The strokes stay as the path's
# place, and the end flicks up exactly as the outer locks do (build.py HAIR locks: 70 deg over the last 30 mm, toward
# out 0.5, forward 0.2, up 1), instead of the stroke's small downward hook.
FLICK = dict(mm=30.0, deg=70.0, out=0.5, forward=0.2, up=1.0)
# h27, John: "more natural curves like the back". h26 was a straight stroke with a constant-radius hook stuck on the end.
# The front lock's whole free part is now one curve whose direction follows the outer ("back") locks' own measured turn
# (h26 render, her left, the four outer locks averaged): angle from straight down at 60, 40, 30, 20, 10, 0 mm before the
# tip = 27, 51, 80, 105, 125, 135 deg, so it bends slowly and curls most at the end. It starts from the guide's own
# direction where the lock leaves the curtain and turns to 135 deg over FREE_MM, the outer locks' turning length.
BACK_L = [60, 40, 30, 20, 10, 0]; BACK_DEG = [27, 51, 80, 105, 125, 135]
FREE_MM = 60.0
# h28, John: "they need to end on wispy ends like the reference". The reference's flick tips (curtain.jpg, right side
# around x 600-700, y 540-640 px, about 0.5 mm a px) do not come to one point: each lock thins and breaks into a few
# separate wisps over its last 15 to 25 mm, the wisps fanning a few mm apart, curling a little differently and ending
# at different lengths. So each lock splits into WISPS sub-wisps over its last WISP_MM: each wisp's centre leaves the
# lock's centre by up to SPLAY_MM (random direction, growing as the square of the distance into the split), its hairs
# draw to the wisp's centre (not the lock's), and the wisps end STAGGER_MM apart, each hair up to HAIR_MM more.
WISPS, WISP_MM, SPLAY_MM, STAGGER_MM, HAIR_MM = (3, 6), 22.0, (2.5, 6.0), 12.0, 5.0
# h29, John: "the gather is too strong for the lock, should be less like rods". A lock is a flat piece of the sheet,
# not a round rod: cross-section WIDTH_MM across (in the sheet's plane) by THICK_MM deep, hairs spread evenly over it
# (not packed to the centre), narrowing only to GATHER of its width at the tip, and each hair wanders off parallel by
# up to WANDER_MM along its length (two long sine waves, random phase), so the hairs do not run as one bundle.
WIDTH_MM, THICK_MM, GATHER, WANDER_MM = 8.0, 2.0, 0.45, 0.7
# h30, after the sharp-ends research (John: "try it"). A sharp end is a lock that thins out, not one that is squeezed:
#  * staggered lengths: each hair is cut back CUT_FRAC * r^CUT_POW of the lock's free length (XGen Cut modifier, a
#    fraction of the length; Houdini length random between min and max). No source gives the fraction within a lock:
#    0.35 is EXPERIMENTAL; the power 2 keeps most hairs long so the count falls fastest at the tip.
#  * clumping grows along the hair (XGen Clump Scale ramp, Blender Clump Shape): full width where it leaves the curtain,
#    drawn to TIGHT of nothing at the sub-point's tip, as progress^TIGHT_POW.
#  * clumps in clumps (Houdini fractal clumping): SUBS sub-points per lock, SUB_SPLAY_MM apart at the tip, each up to
#    SUB_CUT of the free length shorter.
#  * strays (Houdini stray rate; "not all hair strands should clump"): STRAY of the hairs keep their place.
#  * tapered strands (Blender Set Hair Curve Profile): in build.py, radius down to 25% over the last 40% of each hair.
CUT_FRAC, CUT_POW, TIGHT, TIGHT_POW, SUBS, SUB_SPLAY_MM, SUB_CUT, STRAY = 0.35, 2.0, 0.95, 1.6, (2, 3), (1.0, 3.0), 0.2, 0.08
BACK_MM, CLEAR_MM = 19.0, 3.0
LOCKS = [dict(rise_mm=0.0, shorter_mm=0.0), dict(rise_mm=7.0, shorter_mm=14.0)]
HAIRS, R_MM, TAPER, SEED = 120, 3.5, 0.45, 20261225
# h25b: the first build drew each lock as a dark string down the curtain's front edge from the eye (its upper part lay
# in front of the sheet, apart from it) with a knot where its width eased in. A lock is part of the sheet until it
# separates near the ends, so its hairs are drawn from EMERGE_Z_MM (the cheekbone) down, starting TUCK_MM behind the
# guide (inside the sheet) and coming level with it over EASE_MM; the hair above is the sheet's own.
EMERGE_Z_MM, TUCK_MM, EASE_MM = 110.0, 2.5, 25.0


def ph(pts):
    p = np.array(pts, float)
    return np.c_[((p[:, 0] - 36) / 0.843 - 700) / 4.67, 150 - ((p[:, 1] - 1085) / 0.843) / 4.67]


def arc(P, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    q = np.linspace(0, s[-1], n)
    return np.c_[[np.interp(q, s, P[:, c]) for c in range(P.shape[1])]].T


def stroke():
    """Both strokes on the +x side, from the curtain's edge outward, resampled and averaged (mm, front view)."""
    L = ph(STROKE_L); L[:, 0] *= -1
    R = ph(STROKE_R)
    return 0.5 * (arc(L, 40) + arc(R, 40))


def main():
    import trimesh
    gpath, out = sys.argv[1], sys.argv[2]
    d = dict(np.load(gpath))
    head = trimesh.Trimesh(d['head_v'] * 1000, d['head_f'], process=False)
    G, S, R = d['guides'] * 1000, d['side'], d['roots'] * 1000
    ST = stroke()
    rng = np.random.default_rng(SEED)
    strands, side, info = [], [], []
    for sd in (-1, 1):
        gi = np.where(S == sd)[0]
        fr = gi[np.argmin(np.abs(R[gi, 0]) * 10 + R[gi, 2])]
        g = G[fr][np.isfinite(G[fr][:, 0])]
        for L in LOCKS:
            st = ST.copy(); st[:, 0] *= sd; st[:, 1] += L['rise_mm']
            k = int(np.argmin(np.linalg.norm(g[:, [0, 2]] - st[0], axis=1)))     # where it leaves the curtain (the stroke's start)
            y0 = g[k, 1]
            tg = g[k, [0, 2]] - g[k - 3, [0, 2]]; th0 = np.degrees(np.arctan2(sd * tg[0], -tg[1]))
            free = FREE_MM - L['shorter_mm']
            ss = np.linspace(0, free, 120)
            Lb = (free - ss) * FREE_MM / free                                   # the outer locks' profile, by distance to the tip
            prof = (np.interp(Lb, BACK_L[::-1], BACK_DEG[::-1]) - BACK_DEG[0]) / (BACK_DEG[-1] - BACK_DEG[0])
            th = np.radians(th0 + (BACK_DEG[-1] - th0) * prof)
            dxz = np.c_[sd * np.sin(th), -np.cos(th)] * np.gradient(ss)[:, None]
            xz = g[k, [0, 2]] + np.cumsum(dxz, 0) - dxz[0]
            t = ss / free
            tail = np.c_[xz[:, 0], y0 + BACK_MM * t ** 1.5, xz[:, 1]]
            C = arc(np.r_[g[:k], tail], 400)
            # keep clear of the skin below the guide's own part (the scalp part is the guide's, already clear)
            low = C[:, 2] < g[k, 2] + 1
            if low.any():
                q, dist, tri = trimesh.proximity.closest_point(head, C[low])
                inside = head.contains(C[low]) if head.is_watertight else np.zeros(low.sum(), bool)
                nrm = head.face_normals[tri]
                need = inside | (dist < CLEAR_MM)
                Cl = C[low]; Cl[need] = q[need] + nrm[need] * CLEAR_MM; C[low] = Cl
            # start where the guide reaches the cheekbone, tucked behind it (toward the skin, +y) and easing out
            e = int(np.argmax(C[:, 2] < EMERGE_Z_MM)); C = C[e:]
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
            C = C + np.array([0, TUCK_MM, 0])[None] * np.clip(1 - s / EASE_MM, 0, 1)[:, None] ** 2
            # bundle: a disk of offsets square to the path, easing in from the root and to a point at the tip
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; u = s / s[-1]
            T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
            A = np.cross(T, [0, 0, 1.0]); A /= np.linalg.norm(A, axis=1)[:, None] + 1e-9; B = np.cross(T, A)
            rad = R_MM * np.minimum(1, 0.4 + s / 20.0) * np.clip((1 - u) / TAPER, 0, 1) ** 0.8
            nrmh = C - np.array([0, 0, 0.62 * 219]); nrmh /= np.linalg.norm(nrmh, axis=1)[:, None]
            Wd = np.cross(T, nrmh); Wd /= np.linalg.norm(Wd, axis=1)[:, None] + 1e-9; Th = np.cross(Wd, T)
            ease = np.minimum(1, 0.4 + s / 20.0)
            s_free = s[-1] - free                                   # where the lock leaves the curtain
            nw = int(rng.integers(SUBS[0], SUBS[1] + 1))
            wdir = rng.random(nw) * 2 * np.pi; wamp = rng.uniform(*SUB_SPLAY_MM, nw); wcut = rng.uniform(0, SUB_CUT, nw) * free; wcut[0] = 0
            for _ in range(HAIRS):
                wi = int(rng.integers(nw)); stray = rng.random() < STRAY
                end = s[-1] - wcut[wi]                              # this sub-point's tip
                pr = np.clip((s - s_free) / max(end - s_free, 1e-6), 0, 1)
                shrink = np.ones(len(s)) if stray else 1 - TIGHT * pr ** TIGHT_POW
                a, b = rng.uniform(-0.5, 0.5) * WIDTH_MM, rng.uniform(-0.5, 0.5) * THICK_MM
                f1, f2 = rng.uniform(1.0, 2.5), rng.uniform(2.5, 4.5); p1, p2 = rng.random(2) * 2 * np.pi
                wan = WANDER_MM * (2.0 if stray else 1.0) * (0.6 * np.sin(2 * np.pi * f1 * u + p1) + 0.4 * np.sin(2 * np.pi * f2 * u + p2))
                wo = (Wd * np.cos(wdir[wi]) + Th * 0.4 * np.sin(wdir[wi])) * (wamp[wi] * pr ** 2)[:, None]
                off = Wd * ((a * shrink + wan * (shrink if not stray else 1)) * ease)[:, None] + Th * (b * shrink * ease)[:, None] + wo
                cut = wcut[wi] + CUT_FRAC * free * rng.random() ** CUT_POW
                H = C + off; H = H[s <= s[-1] - cut]
                strands.append(H / 1000); side.append(sd)
            info.append(dict(side=sd, rise_mm=L['rise_mm'], length_mm=round(float(s[-1]), 1), tip_mm=np.round(C[-1], 1).tolist(),
                             joins_guide_at_mm=np.round(g[k], 1).tolist()))
    m = max(len(h) for h in strands); A_ = np.full((len(strands), m, 3), np.nan)
    for i, h in enumerate(strands): A_[i, :len(h)] = h
    d['front_lock_strands'] = A_; d['front_lock_side'] = np.array(side)
    np.savez_compressed(out, **d)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
