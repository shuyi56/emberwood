"""The low ponytail as the Face Creator's hair fidelity mode loads it (tools/face-creator/apply-hair-fidelity.py), so
the Blender pony can be seen on the creator's own face, lit by the creator.

    python3 tools/hair/pony_creator_asset.py HAIR.npz TIE.npz GUIDES.npz CAP_ASSET.json OUT.json [--cache DIR]
        [--hairs-per-strand 5] [--lock-tone 0.12] [--clump-tone 0.06] [--bare]

HAIR.npz:   the pony's final curves (pony_wisps_fan.py output: P in head heights, n points per curve, the creator's
            hair frame: x across, y back, z up from the chin, the frame rq_hair_export.cjs writes). The last
            WISP_CURVES curves are the fanned wisps, 25 hairs per wisp, each hair followed by its mirror.
TIE.npz:    pony_tie.py's output (helix C, cord radius, centre c, axis ax).
GUIDES.npz: the guides the Blender children were interpolated and clumped from (X, n): each child's lock.
CAP_ASSET.json: an asset whose scalp cap is reused (the pony has no cards.py scalp-cap.obj of its own yet).
--bare:     round 1's asset (no light, depth, layers or locks), for before and after shots.

John 2026-12-13, on the creator against the Blender render: "improve the groom renderer based off the blender
render, main things are the inner layer and locks". Round 1 gave the page bare strands, so it drew them with none of
the inputs its shader has for depth and grouping. Measured on the back view's tail (tools/hair/pony_tail_contrast.py):
the creator's gaps between strands were 2.8x the Blender render's (strand-scale contrast 0.29 against 0.11 of the
median) and its lock-scale bands 4.5x (0.22 against 0.05). What is given now, each as the other grooms give it:
  - the inner layer (strands.tier): the strands deepest in the hair (hair_depth's count of hair over each point) are
    the mid tier, which the page draws wider and darker under the top layer, so the gaps between top strands show
    hair, as in Blender where 20,000 children fill the mass. MID_SHARE is hair_layers.py's (0.4).
  - depth (strands.ao with look.depth_dark): hair_depth.shade, light lost to the hair over each point (Lokovic &
    Veach 2000 deep shadow model, as hair_depth.py).
  - light (strands.light): hair_light.light, per creator light and ambient, from the hair's own density.
  - out (strands.out): on the head out from the skull, along the tail out from the tail's own centre line (as
    bangs_creator_asset.py), so the tail is lit as a round bundle, not as one sheet.
  - locks (strands.ids): each child's lock is the guide Blender clumped it to (Clump 12 mm, nearest guide root), its
    clump the 4.5 mm sub-clump cell; each wisp is one lock. The tone per lock is set so the lock-scale contrast
    meets the Blender render's (--lock-tone, measured, see docs/hair/low-ponytail.md).
  - sleek (strands.sleek): 1 on the head, where the hair is combed flat to the tie, fading to 0 over 25 mm past it.
  - iso (strands.iso): strand_iso.iso, how alone each hair is (the wisps, loose ends).
Stages cached on disk (stage_cache), keyed on their own inputs.
"""
import base64
import inspect
import json
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import creator_asset as CA
import stage_cache as SC

HH_MM = 219.0
MM = 1 / HH_MM
STEP_MM = 3.0            # DRAFT: point spacing along a strand (the creator's locks: 2 to 5 mm)
CORD_MM = 4.0            # the tie: 4 mm elastic (MODANU listing, docs/hair/low-ponytail.md)
WISP_CURVES = 150        # pony_wisps_fan.py: 3 wisps x 25 hairs x 2 sides
WISP_HAIRS = 25
MID_SHARE = 0.4          # hair_layers.MID_SHARE (DRAFT there): the inner layer's share of the strands
SUB_CLUMP_MM = 4.5       # the Blender sub-clump (Clump 4.5 mm at 0.45, docs/hair/low-ponytail.md)
RIBBON = os.environ.get('RIBBON', '0') == '1'   # off: John 2026-12-13 "it has to be strand by strand" (ribbons were the wrong reading)
RIBBON_BINS = 24         # DRAFT: lock sections along the hair (about 15 to 20 mm each on the tail)
RIBBON_TWIST = 0.2       # DRAFT: rad, the per-strand twist inside a ribbon (the page's STRAND_TWIST 0.7 gave streaks)
LIGHT_FLOOR = float(os.environ.get('LIGHT_FLOOR', '0.4'))   # the wavy groom's floor, with the old shader (accepted 2-13)
LOCK_EDGE = float(os.environ.get('LOCK_EDGE', '0.7'))   # EXPERIMENTAL: how loose a lock's outermost hair is drawn (iso 0..1)
LOCK_BINS = 24           # DRAFT: lock sections along the hair
BODY_SDF = os.environ.get('BODY_SDF', '')   # the hang's body SDF (HH; head, neck, shoulders): lamps shadowed by it
SHADOW_K = 8.0           # DRAFT: penumbra sharpness (Quilez 2010 uses 8 to 32)
THIN_TOL_MM = float(os.environ.get('THIN_TOL_MM', '0.1'))   # DRAFT: shape kept within this (0: no thinning)
THIN_MAX_MM = 12.0       # DRAFT: no two kept points further apart
SPLIT = os.environ.get('SPLIT', '0') == '1'   # off in the accepted look (real hairs only)
DERIVE = os.environ.get('DERIVE', '1') == '1'
BLENDER_LIKE = os.environ.get('BLENDER_LIKE', '1') == '1'   # the inner layer as Blender draws it: real hairs only
CAP_OWN = os.environ.get('CAP_OWN', '1') == '1'
# guides and children (John 2026-12-13: "use less strands as well, interpolate nearby strands; only reserve the full
# guide for designated things like frame locks"): the page stores GUIDE_FRAC of each lock's hairs in full and rebuilds
# the rest as a blend of up to GUIDE_K guides of the same lock (the lock is the interpolation group, as in
# docs/hair/curtain-bangs-lessons.md), with the child's own root (no hairline moves) fading into the blend over
# GUIDE_FADE of its length. The wisps (the frame locks) are always stored in full. 0: every hair stored.
GUIDE_FRAC = float(os.environ.get('GUIDE_FRAC', '0'))
GUIDE_K = int(os.environ.get('GUIDE_K', '3'))
GUIDE_FADE = float(os.environ.get('GUIDE_FADE', '0.3'))   # EXPERIMENTAL
GUIDE_SAMPLES = 32
GUIDE_WIG_STEP_MM = 4.0   # EXPERIMENTAL: knot spacing of the wiggle put back on children (the residual off a 5 mm smoothing)
CAP_REACH_MM = 4.0       # DRAFT: a cap triangle is kept within this of a root (roots 1.2 mm apart; the hairline fades over cap_fade_mm 3)
TAIL_BLEND_MM = 25.0     # "out" turns from the head's to the tail's over this far past the tie (bangs_creator_asset)


def b64(a, dt):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dt).tobytes()).decode('ascii')


def resample(p, step):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    k = max(int(np.ceil(s[-1] / step)) + 1, 4)
    ss = np.linspace(0, s[-1], k)
    return np.c_[[np.interp(ss, s, p[:, j]) for j in range(3)]].T


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def tail_out(P, c, ax):
    """per point: how far past the tie along the tail (mm, 0 above it), and out from the tail's own centre line"""
    below = (P - c) @ ax                               # the tie axis points down the tail
    s = np.maximum(below, 0) / MM
    m = below > 0
    bins = np.arange(0, s.max() + 10, 10.0)
    k = np.clip(np.digitize(s, bins) - 1, 0, len(bins) - 1)
    cl = np.full((len(bins), 3), np.nan)
    for i in range(len(bins)):
        sel = m & (k == i)
        if sel.sum() > 20:
            cl[i] = P[sel].mean(0)
    good = ~np.isnan(cl[:, 0])
    for j in range(3):
        cl[:, j] = np.interp(np.arange(len(bins)), np.where(good)[0], cl[good, j])
    cl = gaussian_filter1d(cl, 1.5, axis=0, mode='nearest')
    cl[0] = c
    tg = np.gradient(cl, axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
    v = P - cl[k]; v -= (v * tg[k]).sum(1, keepdims=True) * tg[k]
    return s, v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9), cl


def thin_mask(P, counts, tol, smax):
    """per point: kept by Ramer-Douglas-Peucker within tol, ends always kept, gaps no longer than smax"""
    keep = np.zeros(len(P), bool); s0 = 0
    for c in counts:
        Q = P[s0:s0 + c]; k = np.zeros(c, bool); k[0] = k[-1] = True
        stack = [(0, c - 1)]
        while stack:
            a, b = stack.pop()
            if b - a < 2:
                continue
            ab = Q[b] - Q[a]; L = np.linalg.norm(ab)
            v = Q[a + 1:b] - Q[a]
            if L > 0:
                d = np.linalg.norm(v - np.outer(v @ ab / L ** 2, ab), axis=1)
            else:
                d = np.linalg.norm(v, axis=1)
            i = int(np.argmax(d))
            if d[i] > tol or L > smax:
                m = a + 1 + i if d[i] > tol else (a + b) // 2
                k[m] = True; stack += [(a, m), (m, b)]
        keep[s0:s0 + c] = k; s0 += c
    return keep


def body_shadow(P, S, Ls, start=3.0, far=0.6, iters=40):
    """per point and light: 0 (the body lies between the point and the lamp) .. 1, soft at the edge"""
    from scipy.ndimage import map_coordinates
    lo, vx, D = np.asarray(S['lo'], float), float(S['voxel']), S['d']
    out = np.ones((len(P), len(Ls)))
    for k, L in enumerate(Ls):
        t = np.full(len(P), start * MM); res = np.ones(len(P)); alive = np.ones(len(P), bool)
        for _ in range(iters):
            q = (P[alive] + t[alive, None] * L - lo) / vx
            d = map_coordinates(D, q.T, order=1, mode='nearest')
            res[alive] = np.minimum(res[alive], np.clip(SHADOW_K * d / t[alive], 0, 1))
            t[alive] += np.maximum(d, 1.0 * MM)
            alive[alive] = (t[alive] < far) & (d > 0.2 * MM)
            if not alive.any():
                break
        out[:, k] = res * res * (3 - 2 * res)
    return out


def arc_resample(p, k):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; t = np.linspace(0, s[-1], k)
    return np.stack([np.interp(t, s, p[:, j]) for j in range(3)], 1)


def wig_rms(keep, idx, sigma_mm=5.0, n=400):
    """Per-axis rms of each hair's fine wiggle: the hair at 1 mm steps less its gaussian smoothing (sigma_mm)."""
    from scipy.ndimage import gaussian_filter1d
    r = []
    for i in np.random.default_rng(0).choice(idx, min(n, len(idx)), replace=False):
        p = keep[i]; L = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        q_ = arc_resample(p, max(int(L / MM), 8)); r.append(q_ - gaussian_filter1d(q_, sigma_mm, axis=0, mode='nearest'))
    return float(np.sqrt((np.concatenate(r) ** 2).mean()))


def guides_and_children(keep, lock, full, frac=GUIDE_FRAC, kg=GUIDE_K, fade=GUIDE_FADE, K=GUIDE_SAMPLES, seed=1):
    """Pick each lock's guides (farthest point sampling on root, quarter, mid, three-quarter and tip: the hairs that
    span the lock's spread) and fit each other hair as a blend of up to kg of its lock's guides: weights >= 0 summing
    to 1, least squares on K points even in arc length, the child's root offset added back fading over `fade` of the
    length (the page does the same). `full`: hairs always stored (the frame locks). Returns the guide mask, the
    children's guide ids (n_child, kg; padded with weight 0), weights and root offsets, and the fit error in mm."""
    from scipy.optimize import nnls
    ns = len(keep); R = np.array([arc_resample(p, K) for p in keep])
    feat = R[:, [0, K // 4, K // 2, 3 * K // 4, K - 1]].reshape(ns, -1)
    isg = full.copy(); rng = np.random.default_rng(seed)
    for L in np.unique(lock[~full]):
        m = np.where((lock == L) & ~full)[0]; k = max(1, int(np.ceil(frac * len(m))))
        ch = [m[rng.integers(len(m))]]; d = np.linalg.norm(feat[m] - feat[ch[0]], axis=1)
        while len(ch) < k:
            j = m[int(np.argmax(d))]; ch.append(j); d = np.minimum(d, np.linalg.norm(feat[m] - feat[j], axis=1))
        isg[ch] = True
    child = np.where(~isg)[0]
    gi = np.zeros((len(child), kg), np.int64); gw = np.zeros((len(child), kg)); dl = np.zeros((len(child), 3)); err = []
    t = np.linspace(0, 1, K); f = 1 - np.clip(t / fade, 0, 1); f = f * f * (3 - 2 * f)
    for L in np.unique(lock[child]):
        m = np.where(lock == L)[0]; g = m[isg[m] & ~full[m]]
        tr = cKDTree(feat[g])
        for c in m[~isg[m]]:
            r = np.searchsorted(child, c)
            nb = np.atleast_1d(g[tr.query(feat[c], k=min(kg, len(g)))[1]])
            A = R[nb].reshape(len(nb), -1).T
            w, _ = nnls(np.vstack([A, 1e3 * np.ones(len(nb))]), np.r_[R[c].ravel(), 1e3]); w /= max(w.sum(), 1e-9)
            rec = (A @ w).reshape(K, 3); d0 = R[c, 0] - rec[0]
            gi[r, :len(nb)] = nb; gi[r, len(nb):] = nb[0]; gw[r, :len(nb)] = w; dl[r] = d0
            err.append(np.linalg.norm(rec + d0 * f[:, None] - R[c], axis=1) / MM)
    return isg, child, gi, gw, dl, np.array(err)


def main():
    a = sys.argv[1:]
    hair, tie, guides, capsrc, out = a[:5]
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    # the drawn width: one hair per curve, as Blender draws them (pony_render.py: 0.04 mm radius, 0.08 mm). The page
    # draws a top strand hairs_per_strand x HAIR_MM 0.07 x FUZZ_W 2.0 wide, so 0.08 / (0.07 x 2.0) = 0.57. At 5 the
    # top strands were 0.70 mm (9x Blender's) and the inner layer 1.05 mm (13x): every curve read as a ribbon
    # (John 2026-12-13, "it has to be strand by strand")
    hps = opt('--hairs-per-strand', 0.08 / (0.07 * 2.0))
    # the hair the occlusion and depth are baked from: what the Blender render draws, one hair per curve at 0.08 mm
    # (pony_render.py: 0.04 mm radius) against the page's HAIR_MM 0.07, so 1.14 hairs. Baked with the drawn ribbons'
    # 5 hairs, the tail (20,109 curves in a 32 mm bundle) blocked 4.4x the light it does in Blender: key light reached
    # 8% of points (wavy groom: 23%) and the ambient median was 0, so the page drew most of the tail at its floor
    bake = opt('--bake-hairs', 0.08 / 0.07)
    lock_tone, clump_tone = opt('--lock-tone', 0.12), opt('--clump-tone', 0.06)
    cache = opt('--cache', '/tmp/lp/fc/cache')
    H = np.load(hair); P0, n = H['P'], H['n']; o = np.r_[0, np.cumsum(n)]
    keep = SC.cached(cache, 'resample', (SC.arr_key(P0, n), STEP_MM),
                     lambda: [resample(P0[o[i]:o[i + 1]], STEP_MM / HH_MM) for i in range(len(n))])
    counts = np.array([len(p) for p in keep]); P = np.concatenate(keep); ns = len(keep)
    q = 2.5 / 32767
    rep = {'lods': [], 'guides': 0}
    st = dict(n=int(ns), counts=b64(counts, '<u2'), pos=b64(np.round(P / q), '<i2'), q=q, hairs_per_strand=hps)
    src = json.load(open(capsrc))
    V = np.frombuffer(base64.b64decode(src['cap']['pos']), '<f4').reshape(-1, 3)
    T = np.load(tie); ax = T['ax'] / np.linalg.norm(T['ax']); tc = T['c']
    d = T['C'] - tc; d -= (d @ ax)[:, None] * ax
    r_hair = float(np.linalg.norm(d, axis=1).mean()) - 0.5 * CORD_MM / HH_MM      # the helix runs on the cord's centre
    centre = V.mean(0) - np.array([0, 0, 0.15])
    if '--bare' in a:
        tree = cKDTree(P[::2])
        outS = P - np.where(P[:, 2:3] < centre[2], np.array([centre[0], centre[1], 0]) + np.array([0, 0, 1]) * P[:, 2:3], centre)
        outS /= np.maximum(np.linalg.norm(outS, axis=1, keepdims=True), 1e-6)
        cs = sum(tree.query_ball_point(P + outS * dd, CA.AO_R, return_length=True, workers=2) for dd in CA.AO_STEPS)
        sao = np.clip(np.exp(-cs / (np.median(cs) / -np.log(CA.SAO_MID))), CA.SAO_MIN, 1.0)
        st['ao'] = b64(np.round(sao * 255), 'u1')
        look = {k: v for k, v in (src.get('look') or {}).items() if k != 'dye'}
    else:
        # out: the head's (from the skull's centre, level from the neck's axis below it), turning to the tail's own
        s_mm, o_tail, tail_cl = tail_out(P, tc, ax)
        oh = P - np.c_[np.full(len(P), centre[0]), np.minimum(P[:, 1], centre[1]), np.full(len(P), centre[2])]
        oh /= np.maximum(np.linalg.norm(oh, axis=1, keepdims=True), 1e-9)
        wt = sm(0.0, TAIL_BLEND_MM, s_mm)[:, None]
        outv = oh * (1 - wt) + o_tail * wt; outv /= np.maximum(np.linalg.norm(outv, axis=1, keepdims=True), 1e-9)
        # depth: the hair over each point, along "out"
        import hair_depth as HDp
        dsh, drep = SC.cached(cache, 'depth', (SC.arr_key(P, counts, outv), bake, SC.module_key(HDp)),
                              lambda: HDp.shade(P, counts, outv, bake))
        print('depth', drep)
        # light through the hair
        import hair_light as HL
        lt = SC.cached(cache, 'light', (SC.arr_key(P, counts), bake, SC.module_key(HL)), lambda: HL.light(keep, bake))
        occ = np.stack([lt['key'], lt['rim'], lt['fill'], lt['ambient']], 1)
        # the head's and neck's own shadow on the hair (John 2026-12-13, "fix the shading"): hair_light.py counts only
        # hair, leaving the skull to the page's shadow map, but the (since removed) Marschner lobes took no shadow
        # map, so the key light, in front of the face, shone through the skull onto the back of the head: measured from
        # behind, its TT lobe alone was 0.57 of white on the head, 2.4x the R lobe and 3.5x the scattered diffuse.
        # Each point's light is now also blocked by the body SDF (the hang's collider) along a ray toward each lamp,
        # with a soft edge (sphere-traced penumbra, Quilez 2010: min over the march of k d / t)
        if BODY_SDF:
            import pickle
            import hair_light as HL
            S = pickle.load(open(BODY_SDF, 'rb'))
            Ls = [HL.unit(HL.page_to_hair(v)) for v in HL.LIGHTS_PAGE.values()]
            sh = SC.cached(cache, 'bodyshadow', (SC.arr_key(P, S['d']), SHADOW_K), lambda: body_shadow(P, S, Ls))
            occ[:, :3] *= sh
            print('body shadow: share of points shadowed (< 0.5) key %.2f rim %.2f fill %.2f' % tuple((sh < 0.5).mean(0)))
        print('light: key T median %.2f, 10th pct %.2f; ambient median %.2f' % (np.median(lt['key']), np.percentile(lt['key'], 10), np.median(lt['ambient'])))
        # the inner layer: the strands deepest in the hair (median depth shade along the strand), MID_SHARE of them
        sid = np.repeat(np.arange(ns), counts)
        depth_s = np.array([np.median(x) for x in np.split(dsh, np.cumsum(counts)[:-1])])
        tier = np.zeros(ns, 'u1'); body = np.arange(ns) < ns - WISP_CURVES
        tier[np.where(body)[0][np.argsort(depth_s[body])[:int(MID_SHARE * body.sum())]]] = 1
        # locks: each child's Blender clump guide (nearest guide root), its clump the 4.5 mm cell; each wisp one lock
        G = np.load(guides); go = np.r_[0, np.cumsum(G['n'])]
        roots = np.array([p[0] for p in keep])
        lock = cKDTree(G['X'][go[:-1]]).query(roots)[1].astype(np.int64)
        cell = np.floor(roots / (SUB_CLUMP_MM * MM)).astype(np.int64)
        clump = lock * 1000003 + cell[:, 0] * 7919 + cell[:, 1] * 104729 + cell[:, 2]
        w = np.arange(ns) - (ns - WISP_CURVES)
        wl = np.where(w >= 0, 10 ** 7 + (w // (2 * WISP_HAIRS)) * 2 + (w % 2), -1)
        lock = np.where(w >= 0, wl, lock); clump = np.where(w >= 0, wl, clump)
        hsh = lambda v: ((v.astype(np.int64) * 2654435761 + 12345) >> 7) % 251
        print('locks %d, clumps %d, inner layer %d strands' % (len(np.unique(lock)), len(np.unique(clump)), tier.sum()))
        # ribbons (John 2026-12-13, "locks don't read as ribbons"): a clump's hairs lie side by side and shine together,
        # so its hairs share one shading normal: "out" averaged over the lock (the Blender clump guide) in RIBBON_BINS
        # steps along the hair, and the per-strand twist calmed (look.twist), so a lock catches the light as one band
        if RIBBON:
            frac = np.concatenate([np.linspace(0, 1, c) for c in counts])
            key = np.repeat(lock, counts) * RIBBON_BINS + np.minimum((frac * RIBBON_BINS).astype(np.int64), RIBBON_BINS - 1)
            uk, inv = np.unique(key, return_inverse=True)
            acc = np.zeros((len(uk), 3)); np.add.at(acc, inv, outv)
            shared = acc[inv] / np.maximum(np.linalg.norm(acc[inv], axis=1, keepdims=True), 1e-9)
            print('ribbons: %d lock sections, mean turn of out %.0f deg' % (len(uk), np.degrees(np.arccos(np.clip((shared * outv).sum(1), -1, 1))).mean()))
            outv = shared
        import strand_iso as SI
        iso = SC.cached(cache, 'iso', (SC.arr_key(P, counts), SC.module_key(SI)), lambda: SI.iso(P / MM, counts)[0])
        # shaped locks shaded as the loose strands (John 2026-12-13: "you got the shading correct for loose strands, how
        # do you apply it for shaped locks"). A loose hair (strands.iso) is drawn at its true share of the pixel, lifted
        # (LOOSE_LIFT) and with no coverage layer under it, so it reads as one hair against what lies behind. A lock's
        # edge hairs are in the same place optically: nothing lies over them toward the eye or the lamp (the deep
        # opacity model again, Lokovic & Veach 2000), while its core is under its own hair. So each hair's place in
        # its lock section (Blender clump guide x LOCK_BINS steps along the hair: distance from the section's centroid
        # over its 90th percentile) gives it the loose shading at the edge, and the core keeps the coverage and depth.
        if LOCK_EDGE > 0:
            frac = np.concatenate([np.linspace(0, 1, c) for c in counts])
            key = np.repeat(lock, counts) * LOCK_BINS + np.minimum((frac * LOCK_BINS).astype(np.int64), LOCK_BINS - 1)
            uk, inv = np.unique(key, return_inverse=True)
            cnt = np.bincount(inv); cen = np.stack([np.bincount(inv, P[:, j]) for j in range(3)], 1) / cnt[:, None]
            dd = np.linalg.norm(P - cen[inv], axis=1)
            order = np.lexsort((dd, inv)); first = np.r_[0, np.cumsum(cnt)[:-1]]
            r90 = dd[order][first + np.floor(0.9 * (cnt - 1)).astype(int)]
            edge = sm(0.5, 1.0, dd / np.maximum(r90[inv], 0.5 * MM)) * (cnt[inv] >= 4)
            iso = np.maximum(iso, LOCK_EDGE * edge)
            print('lock edges: %d sections, %.0f%% of points at the edge (> 0.5)' % (len(uk), 100 * (edge > 0.5).mean()))
        sleek = (1 - sm(0.0, TAIL_BLEND_MM, s_mm)) * (sid < ns - WISP_CURVES)
        # split at the tie (John 2026-12-13, "fix shading of inner layer as well"): the page marks each drawn strand
        # inner or top as a whole, and a pony hair runs over the head and then down the tail, where it may lie at a
        # different depth. Picked on the whole hair, the tail decided: hairs mostly in the tail were 69% inner, hairs
        # mostly on the head 14%, so the head was one thin top layer. Each hair is drawn as two strands, the head part
        # and the tail part (sharing the point at the tie, under the cord), each part ranked by its own depth.
        if SPLIT:
            o_ = np.r_[0, np.cumsum(counts)]; idx = []; part = []; owner = []
            for i in range(ns):
                a_, b_ = o_[i], o_[i + 1]
                k = np.where(s_mm[a_:b_] > 0)[0]
                k = int(k[0]) if (i < ns - WISP_CURVES and len(k) and 2 <= k[0] <= b_ - a_ - 2) else 0
                if k:
                    idx += [np.arange(a_, a_ + k + 1), np.arange(a_ + k, b_)]; part += [0, 1]; owner += [i, i]
                else:
                    idx.append(np.arange(a_, b_)); part.append(0 if s_mm[b_ - 1] <= 0 else 1); owner.append(i)
            J = np.concatenate(idx); owner = np.array(owner); part = np.array(part)
            counts = np.array([len(x) for x in idx])
            P, dsh, occ, outv, iso, sleek = P[J], dsh[J], occ[J], outv[J], iso[J], sleek[J]
            lock, clump = lock[owner], clump[owner]
            wisp = owner >= ns - WISP_CURVES
            dep = np.array([np.median(x) for x in np.split(dsh, np.cumsum(counts)[:-1])])
            tier = np.zeros(len(counts), 'u1')
            for pt in (0, 1):
                m_ = np.where((part == pt) & ~wisp)[0]
                tier[m_[np.argsort(dep[m_])[:int(MID_SHARE * len(m_))]]] = 1
            ns2 = len(counts)
            print('split at the tie: %d hairs -> %d strands; inner layer: head parts %.2f, tail parts %.2f' % (
                ns, ns2, tier[(part == 0) & ~wisp].mean(), tier[(part == 1) & ~wisp].mean()))
            st.update(n=int(ns2), counts=b64(counts, '<u2'), pos=b64(np.round(P / q), '<i2'))
        # thinning (John 2026-12-13, "reduce the size of face creator, what ballooned it"): the page was 60.6 MB, 54.7 MB
        # of it this asset, 2.55M points every 3 mm with 10 bytes each. The page draws a hair as straight segments
        # between its points, so a point is needed only where the hair bends: each hair keeps the points that hold its
        # shape to THIN_TOL_MM (Ramer-Douglas-Peucker; a quarter of a pixel at the head shots, a pixel there is about
        # 0.4 mm) and none further apart than THIN_MAX_MM (the baked light and depth vary over ~10 mm and are
        # interpolated along the segment). The bakes are taken at the kept points, computed before on the even ones.
        if THIN_TOL_MM > 0:
            km = thin_mask(P, counts, THIN_TOL_MM * MM, THIN_MAX_MM * MM)
            c2 = np.add.reduceat(km.astype(int), np.r_[0, np.cumsum(counts)[:-1]])
            print('thinned: %d -> %d points (%.0f%%)' % (len(P), km.sum(), 100 * km.mean()))
            P, counts, dsh, occ, outv, iso, sleek = P[km], c2, dsh[km], occ[km], outv[km], iso[km], sleek[km]
            st.update(counts=b64(counts, '<u2'), pos=b64(np.round(P / q), '<i2'))
        if GUIDE_FRAC > 0 and not SPLIT:
            full = np.arange(ns) >= ns - WISP_CURVES                   # the frame locks: stored in full
            isg, child, gi, gw, dl, gerr = SC.cached(cache, 'guides', (SC.arr_key(P0, n), GUIDE_FRAC, GUIDE_K, GUIDE_FADE, GUIDE_SAMPLES,
                                                                       SC.src_key(inspect.getsource(guides_and_children))),
                                                     lambda: guides_and_children(keep, lock, full))
            print('guides: %d of %d hairs stored (%d frame-lock hairs), %d children; child fit mm p50 %.2f p90 %.2f p99 %.2f, root 0' % (
                isg.sum(), ns, full.sum(), len(child), np.median(gerr), np.percentile(gerr, 90), np.percentile(gerr, 99)))
            rep['guides_fit_mm'] = dict(p50=round(float(np.median(gerr)), 2), p90=round(float(np.percentile(gerr, 90)), 2),
                                        p99=round(float(np.percentile(gerr, 99)), 2))
            gbody = np.where(isg & ~full)[0]; stored = np.r_[gbody, np.where(full)[0]]
            order = np.r_[gbody, child, np.where(full)[0]]                # the page's order: guides, children, frame locks
            slot = -np.ones(ns, np.int64); slot[stored] = np.arange(len(stored))
            oc = np.r_[0, np.cumsum(counts)]
            J = np.concatenate([np.arange(oc[i], oc[i + 1]) for i in stored])
            P, dsh, occ, iso = P[J], dsh[J], occ[J], iso[J]
            counts = counts[stored]; lock, clump, tier = lock[order], clump[order], tier[order]
            st.update(counts=b64(counts, '<u2'), pos=b64(np.round(P / q), '<i2'),
                      interp=dict(at=int(len(gbody)), n=int(len(child)), k=GUIDE_K, fade=GUIDE_FADE,
                                  g=b64(slot[gi], '<u2'), w=b64(np.round(gw * 255), 'u1'), d=b64(np.round(dl / q), '<i2'),
                                  wig=float(wig_rms(keep, np.where(isg & ~full)[0]) / q), wig_step=GUIDE_WIG_STEP_MM * MM / q))
        st.update(ao=b64(np.round(dsh * 255), 'u1'), ids=b64(np.stack([hsh(lock), hsh(clump)], 1), 'u1'),
                  light=b64(np.round(np.clip(occ, 0, 1) * 255), 'u1'), light_order='key,rim,fill,ambient',
                  tier=b64(tier, 'u1'), iso=b64(np.round(iso * 255), 'u1'))
        # out and sleek follow from the tie: the page works them out from asset.tail (hair-fidelity.js tailDerived),
        # which saves 7 MB of the page (John 2026-12-13, "why is the size so large"). DERIVE=0 writes them as before.
        if DERIVE and not SPLIT and not RIBBON:
            rep['tail'] = dict(c=[float(x) for x in tc], t=[float(x) for x in ax], cl=[round(float(x), 5) for x in tail_cl.ravel()],
                               step=10.0 * MM, blend=TAIL_BLEND_MM * MM, centre=[float(x) for x in centre],
                               loose_from=int(len(counts) - WISP_CURVES))
        else:
            st.update(out=b64(np.round(outv * 127), 'i1'), sleek=b64(np.round(sleek * 255), 'u1'))
        # the look: the pulled-back look bangs_creator_asset.py gives its ponytail (--front-locks), with the depth
        # shade on and this groom's lock and clump tones
        import bangs_creator_asset as BCA
        look = dict(cast_shadow=True, view_side=True, depth_dark=True, cap_fade_mm=BCA.LOOK_CAP_FADE_MM,
                    root_taper_mm=BCA.LOOK_ROOT_TAPER_MM,   # (mid_w left at the page's MID_W 1.5: the inner layer is the fill between top strands; bangs' 0.5 thinned it)
                    sleek_tone=BCA.LOOK_SLEEK_TONE,
                    sleek_twist=BCA.LOOK_SLEEK_TWIST, sleek_lane=BCA.LOOK_SLEEK_LANE, sleek_flat=1.0, sleek_solid=1.0,
                    sleek_glint=1.0, sleek_rough=1.0, sleek_iso=1.0, cap_shade=BCA.LOOK_CAP_SHADE,
                    lock_tone=lock_tone, clump_tone=clump_tone, strand_tone=0.05 if RIBBON else 0.1,
                    twist=RIBBON_TWIST if RIBBON else 0.7, light_floor=LIGHT_FLOOR,
                    subpixel=os.environ.get('SUBPX', '1') == '1')   # true-width hairs (hair-fidelity.js)
    # the inner layer as Blender renders it (John 2026-12-13, "solve the inner layer properly, render what blender
    # does"). Section cuts of this groom over the creator scalp: the head hair is a volume, not a sheet, 1.5 mm (p10)
    # to 9-13 mm (p90-p99) above the skin at the occiput and behind the ear, median 4-5 mm; at the crown 1 to 4 mm.
    # So the inner hairs are already there, at their own depths. Blender draws each one where it lies, hidden by the
    # hairs in front (depth test) and darkened by the hair between it and each lamp (its path tracer; here the deep
    # opacity bake, hair_light.py, and the depth shade, hair_depth.py) and nothing else. The page's own stand-ins for
    # an inner layer are turned off: the mid tier (strands drawn 1.5x wider and pushed 1 mm in), the coverage layer
    # (every strand drawn again 2.8 mm in, 1.8x wider, solid) and the scalp cap (Blender has no cap: under the hair
    # is the skin).
    if BLENDER_LIKE and '--bare' not in a:
        nst = st['n']   # every strand the page draws (with guides: the children too)
        st['tier'] = b64(np.zeros(nst, 'u1'), 'u1')
        st['nocover'] = b64(np.ones(nst, 'u1'), 'u1')
        for k in ('shell_hair', 'cap_streak', 'cap_band'):
            look.pop(k, None)
        print('blender-like: no mid tier, no coverage layer, no cap')
    rep['strands'] = st
    rep['cap'] = src['cap']
    # the pony's own cap (John 2026-12-13, "normal maps are wrong for roots"): the borrowed cap is the wavy groom's,
    # whose hairline is not the pony's, so it showed as a bare brown patch at the temple and left skin between the
    # pony's roots elsewhere (76 roots per cm2 drawn against about 160 on a real scalp, Lin & Sinclair 2020: at
    # 0.08 mm a hair combed flat covers about 60% of the scalp around its root). The cap is the scalp under the
    # hair in the hair's own base tone, as the creator's other grooms have it (cards.py scalp-cap, the hair shell of
    # bangs_creator_asset.py): here the borrowed cap's triangles that lie within CAP_REACH_MM of a pony root, so its
    # edge is the pony's own hairline, with each vertex's place round the tie (cap.flow) so the page paints its
    # streaks running to the tie, and the shell drawn as hair (look.shell_hair).
    if CAP_OWN and not BLENDER_LIKE and '--bare' not in a:
        Fc = np.frombuffer(base64.b64decode(src['cap']['idx']), '<u4').reshape(-1, 3)
        roots0 = np.array([p[0] for p in keep])
        dmin = cKDTree(roots0).query(V[Fc].mean(1))[0]
        F2 = Fc[dmin < CAP_REACH_MM * MM]
        used = np.unique(F2); remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used))
        V2 = V[used].astype('<f4'); F2 = remap[F2].astype('<u4')
        e1 = np.cross(ax, [0.0, 1.0, 0.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
        vt = V2.astype(float) - tc; flow = np.c_[vt @ e1, vt @ e2]; flow /= np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 1e-9)
        rep['cap'] = dict(pos=b64(V2, '<f4'), idx=b64(F2, '<u4'), flow=b64(flow, '<f4'))
        print('own cap: %d of %d triangles within %.0f mm of a root' % (len(F2), len(Fc), CAP_REACH_MM))
        import bangs_creator_asset as BCA
        look.update(shell_hair=1.0, shell_shade=1.1, shell_ao=0.15, shell_pale=0.25, shell_spec2=0.2, shell_spec_root_mm=30.0,
                    cap_streak=BCA.LOOK_CAP_STREAK, cap_streak_n=BCA.LOOK_CAP_STREAK_N, cap_band=BCA.LOOK_CAP_BAND, cap_band_n=40)
    if BLENDER_LIKE and '--bare' not in a:
        rep['cap'] = dict(pos=b64(np.zeros((0, 3), '<f4'), '<f4'), idx=b64(np.zeros((0,), '<u4'), '<u4'))
    rep['look'] = look
    rep['tie'] = dict(c=[float(x) for x in tc], t=[float(x) for x in ax], r=r_hair, fit='hair')
    rep['source'] = dict(hair=os.path.abspath(hair), tie=os.path.abspath(tie), cap=os.path.abspath(capsrc))
    json.dump(rep, open(out, 'w'))
    print('stage times', SC.report())
    print(out, os.path.getsize(out) // 1024, 'KB', ns, 'strands', '%d points' % len(P), 'tie r %.1f mm' % (r_hair * HH_MM))


if __name__ == '__main__':
    main()
