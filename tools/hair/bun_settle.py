"""Step 8 of the stylist's bun: pin it and let the hair settle into one mass (research.md section 7.8; John chose "Step
back, show the plan", then "Start", 2026-12-04).

w13 was wound in the right order but each part stayed a swept tube of fixed section: 21 to 24% of the bun's envelope was
holes, the hair inside the tubes packed at 0.26 to 0.72 against the photo's 0.17, and nothing held the parts to each
other or to the head. A real bun is one hank of loose hair, pinned: pins go in at the coil's edge, prongs toward its
centre, and are pushed into the centre (Bloch, "How to make a perfect bun": "Place 3-4 hairpins around the bun ...
push into the centre of the coil", then "as many pins as you need to all around the edges"), 15 to 25 for an updo
(Glamsquad), and the pin's ridge squeezes the hair it holds (Refinery29). Loose hair then fills the space it is held
in at its own packing.

The solve (positions only, every strand at once):
  - contact and volume: the fibre volume of every strand (hairs x 0.00385 mm2 x its step) is splatted to a grid, and
    hair moves down the gradient of the packing above TARGET_PACKING (hair-hair contact through a grid, as in McAdams
    et al. 2009, "Detail preserving continuum simulation of straight hair", and the Augmented Mass-Spring model, arXiv
    2412.17144, which rasterises strands to a 128^3 grid). The head's own pressed hair is in the grid as fixed volume,
    so the bun rests on it from any side, not only along the bun's axis;
  - the container: the photo's bun measured as a dome (bun_block k3: 127 x 118 mm, 75 mm deep, 587 cm3, the 100 cm3
    of hair at the photo's packing 0.17). Hair off the skin is held inside it; hair lying on the head (within
    ON_HEAD_MM of the skin) may run outside its foot;
  - the pins: N_PINS bobby pins (51 mm, the standard 2 inch pin) round the dome's rim, each from the rim toward the
    centre and down into the base at 45 deg (Glamsquad); hair within PIN_GRIP_MM of a pin's blade is drawn onto it;
  - a light pull toward the base (the pins' and the hand's hold), so the hair packs from the outside in instead of
    floating;
  - every hair keeps its length (follow-the-leader from its tie, Mueller et al. 2012, "Fast simulation of inextensible
    hair and fur"), its tie point is fixed, and nothing goes into the skin. Moves are smoothed along each strand, so
    hair moves as locks, not grain by grain.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

HAIR_AREA_MM2 = 0.00385
TARGET_PACKING = 0.17           # the photo's bun (research.md section 0; bun_block PHOTO['packing'])
CELL_MM = 3.0
ITERS = 60
PUSH = 0.6                      # cells moved per unit of (packing over target) / target gradient, per iteration
MAX_STEP_MM = 1.0
PULL_MM = 0.0                   # per iteration, toward the base (0.15 in s1 pulled the bun 8 mm shallow at the rear:
#                                 rear 0.749 against the photo's 0.785; replaced by COHESION_MM)
COHESION_MM = 0.3               # EXPERIMENTAL: hair in a thin place (packing under the target) moves toward the mass, up
#                                 the gradient of the packing blurred over COHESION_CELLS: friction and the pins hold loose
#                                 hair to the bun, so no part hangs off it alone
COHESION_CELLS = 3.0
N_PINS = 16                     # round the rim, ~25 mm apart on a 127 x 118 mm rim (perimeter ~385 mm); Glamsquad 15-25
PIN_LEN_MM = 51.0               # a standard bobby pin, 2 inches
PIN_DEG = 45.0                  # into the base (Glamsquad: pins at 45 deg)
PIN_RHO = 0.9                   # where a pin goes in: on the dome near its rim
PIN_GRIP_MM = 4.0
PIN_PULL = 0.3
ON_HEAD_MM = 4.0
RIM_FROM = 0.45                 # the bun's outer band, as the dome's own radius (0 axis, 1 its foot on the skin)
RIM_PRESS_MM = 0.0   # (1.0 and 0.5 crushed the bun: s4, s5, rejection 373; off on the taut gather)              # per iteration, toward the skin, full at the foot: the edge pins (Bloch: catch the bun's
#                                 edge and hair outside it, push into the centre) hold the rim on the head's hair. Without
#                                 it the rim stood 10 to 35 mm off the skull, which falls 15 to 22 mm below the bun's base
#                                 plane 55 to 65 mm out: the groove (John, 2026-12-04, chose "Pin the rim onto the head")
SKIN_MM = 0.5
SMOOTH_SAMPLES = 2.0


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def splat(P, V, lo, shape, h):
    """Trilinear splat of volumes V at points P (mm) onto a grid: packing (volume / cell volume)."""
    f = (P - lo) / h
    i0 = np.floor(f).astype(int); t = f - i0
    out = np.zeros(int(np.prod(shape)))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ii = i0 + np.array([dx, dy, dz])
                ok = np.all((ii >= 0) & (ii < np.array(shape)), axis=1)
                w = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2])
                lin = np.ravel_multi_index(ii[ok].T, shape)
                out += np.bincount(lin, weights=(V * w)[ok], minlength=out.size)
    return out.reshape(shape) / h ** 3


def sample(F, P, lo, h):
    """Trilinear sample of grid F (scalar or [..., 3]) at points P (mm)."""
    c = ((P - lo) / h).T
    if F.ndim == 3:
        return ndimage.map_coordinates(F, c, order=1, mode='nearest')
    return np.stack([ndimage.map_coordinates(F[..., k], c, order=1, mode='nearest') for k in range(F.shape[-1])], -1)


def pins(dome):
    """The pins as blades (a, b) in mm: in at the dome's surface near its rim, toward the centre and down at PIN_DEG."""
    P, N = dome['P'], dome['N']                     # [rho, theta, 3] mm
    nr, nt = P.shape[:2]
    rho = np.linspace(0, 1, nr) ** 0.7
    ir = int(np.argmin(np.abs(rho - PIN_RHO)))
    out = []
    O = dome['O']; n = dome['n']
    for k in range(N_PINS):
        it = int(k * nt / N_PINS) % nt
        a = P[ir, it]
        inward = _unit((O - a) - ((O - a) @ n) * n)               # toward the axis, along the head
        d = _unit(np.cos(np.radians(PIN_DEG)) * inward - np.sin(np.radians(PIN_DEG)) * n)
        out.append((a, a + d * PIN_LEN_MM))
    return np.array(out)


def seg_closest(X, A, B):
    """Closest point on segment AB to each X, and the distance."""
    ab = B - A; t = np.clip(((X - A) @ ab) / (ab @ ab), 0, 1)
    Q = A + t[:, None] * ab
    return Q, np.linalg.norm(X - Q, axis=1)


def settle(W, w_h, static, static_v, dome, skin, iters=ITERS, log=None):
    """W: [n, K, 3] mm, each tied hair's bun part from its tie (W[:, 0], fixed), NaN past its end. w_h: hairs per strand.
    static: [m, 3] mm points of the head's hair (fixed), static_v their fibre volumes (mm3). dome: dict P, N, O, n (mm).
    skin(X) -> (distance mm, unit gradient). Returns the settled W and a report."""
    W = W.astype(float).copy()
    n, K, _ = W.shape
    live = ~np.isnan(W[..., 0])
    seg = np.linalg.norm(np.diff(W, axis=1), axis=2)                   # rest lengths, kept
    seg = np.where(np.isnan(seg), 0.0, seg)
    vol = np.zeros((n, K)); vol[:, 1:] = seg * w_h[:, None] * HAIR_AREA_MM2
    vol[:, 0] = 0.0
    dP = dome['P'].reshape(-1, 3); dN = dome['N'].reshape(-1, 3); kd_d = cKDTree(dP)
    PN = pins(dome)
    allp = np.concatenate([W[live], static, dP])
    lo = allp.min(0) - 4 * CELL_MM; hi = allp.max(0) + 4 * CELL_MM
    shape = tuple(np.ceil((hi - lo) / CELL_MM).astype(int) + 1)
    F_static = splat(static, static_v, lo, shape, CELL_MM)
    # fixed fields on the grid, built once: the skin's distance and its gradient, the dome's signed distance and normal
    gc = lo + np.stack(np.meshgrid(*[np.arange(k) for k in shape], indexing='ij'), -1).reshape(-1, 3) * CELL_MM
    sk_d, sk_g = skin(gc)
    SK = sk_d.reshape(shape); SKG = sk_g.reshape(shape + (3,))
    _, ii = kd_d.query(gc)
    DO = ((gc - dP[ii]) * dN[ii]).sum(1).reshape(shape); DN = dN[ii].reshape(shape + (3,))
    # pins: the grid cells within the grip of each blade and the point on the blade they are drawn to
    PQ = np.zeros(shape + (3,)); PM = np.zeros(shape)
    for a, b in PN:
        Q, dist = seg_closest(gc, a, b)
        m = dist < PIN_GRIP_MM
        PQ.reshape(-1, 3)[m] = Q[m]; PM.reshape(-1)[m] = 1.0
    O, nO = dome['O'], dome['n']
    hist = []
    def rho_of(X):
        D_ = X - O
        return np.sqrt(((D_ @ dome['ex']) / dome['half_w']) ** 2 + ((D_ @ dome['up']) / dome['half_h']) ** 2)
    for it in range(iters):
        X = W[live]; V = vol[live]
        F = F_static + splat(X, V, lo, shape, CELL_MM)
        F = ndimage.gaussian_filter(F, 0.8)
        Pr = np.maximum(F - TARGET_PACKING, 0.0) / TARGET_PACKING
        g = np.stack(np.gradient(Pr, CELL_MM), -1)
        D = np.zeros_like(W)
        d = -PUSH * CELL_MM * CELL_MM * sample(g, X, lo, CELL_MM)          # down the over-packing
        if PULL_MM:
            d += PULL_MM * _unit(O - X)                                 # toward the base (the hold)
        Fl = ndimage.gaussian_filter(F, COHESION_CELLS)
        gl = sample(np.stack(np.gradient(Fl, CELL_MM), -1), X, lo, CELL_MM)
        thin = sample(Fl, X, lo, CELL_MM) < TARGET_PACKING          # (thin at the lock's scale: a packed rope standing off
        #                                                                the bun alone is thin there; s2 tested the point's own cell and the
        #                                                                over piece stood 25 mm off the bun)
        d[thin] += COHESION_MM * _unit(gl[thin])
        pm = sample(PM, X, lo, CELL_MM) > 0.5                           # the pins: hair in a blade's grip drawn onto it
        if pm.any():
            d[pm] += PIN_PULL * (sample(PQ, X[pm], lo, CELL_MM) - X[pm])
        if RIM_PRESS_MM:
            rb = np.clip((rho_of(X) - RIM_FROM) / (1 - RIM_FROM), 0, 1)
            rb = rb * rb * (3 - 2 * rb)
            q = rb > 0
            d[q] -= (RIM_PRESS_MM * rb[q])[:, None] * _unit(sample(SKG, X[q], lo, CELL_MM))
        nd = np.linalg.norm(d, axis=1, keepdims=True)
        d = d * np.minimum(1.0, MAX_STEP_MM / np.maximum(nd, 1e-9))
        D[live] = d
        D = ndimage.gaussian_filter1d(D, SMOOTH_SAMPLES, axis=1, mode='nearest')
        D[:, 0] = 0.0
        Wn = W + D
        Y = Wn[live]
        # inside the dome, unless lying on the head
        out = sample(DO, Y, lo, CELL_MM); ds_ = sample(SK, Y, lo, CELL_MM)
        bad = (out > 0) & (ds_ > ON_HEAD_MM)
        if bad.any():
            Y[bad] -= out[bad, None] * _unit(sample(DN, Y[bad], lo, CELL_MM))
        # out of the skin
        ds_ = sample(SK, Y, lo, CELL_MM)
        m = ds_ < SKIN_MM
        if m.any():
            Y[m] += (SKIN_MM - ds_[m])[:, None] * _unit(sample(SKG, Y[m], lo, CELL_MM))
        Wn[live] = Y
        # follow the leader from the tie: every step keeps its length
        for k in range(1, K):
            ok = live[:, k]
            v = Wn[ok, k] - Wn[ok, k - 1]
            Wn[ok, k] = Wn[ok, k - 1] + _unit(v) * seg[ok, k - 1, None]
        W = Wn
        if log is not None and (it % 10 == 0 or it == iters - 1):
            Fi = F[F > 0.03]
            r = dict(it=it, packing_p10_p50_p90=[round(float(v), 3) for v in np.percentile(Fi, [10, 50, 90])],
                     over_0p35_share=round(float((Fi > 0.35).mean()), 3), outside_dome=int(bad.sum()))
            hist.append(r); log(r)
    return W, dict(history=hist, pins_mm=PN.tolist(), target_packing=TARGET_PACKING, iters=iters)


def gauges(W, w_h, group, static, static_v, dome, cell=4.0):
    """Holes inside the bun's envelope, the packing in the hair, the gap between parts at their inner faces."""
    live = ~np.isnan(W[..., 0])
    seg = np.linalg.norm(np.diff(W, axis=1), axis=2); seg = np.where(np.isnan(seg), 0.0, seg)
    vol = np.zeros(W.shape[:2]); vol[:, 1:] = seg * w_h[:, None] * HAIR_AREA_MM2
    X = W[live]; V = vol[live]; gp = np.broadcast_to(group[:, None], W.shape[:2])[live]
    O, nO = dome['O'], dome['n']
    zz = (X - O) @ nO
    sel = zz > 4.0                                                  # the bun, off the base
    lo = X[sel].min(0) - 3 * cell; hi = X[sel].max(0) + 3 * cell
    shape = tuple(np.ceil((hi - lo) / cell).astype(int) + 1)
    F = splat(X[sel], V[sel], lo, shape, cell)
    occ = F > 0.03
    env = ndimage.binary_fill_holes(ndimage.binary_closing(occ, iterations=2))
    holes = env & ~occ
    res = dict(holes_share=round(float(holes.sum() / max(env.sum(), 1)), 3),
               envelope_cm3=round(float(env.sum() * cell ** 3 / 1000), 0),
               packing_p10_p50_p90=[round(float(v), 3) for v in np.percentile(F[occ], [10, 50, 90])],
               fibre_cm3=round(float(V[sel].sum() / 1000), 1))
    # parts: each group's own cells; a gap is a cell of a part's face inside the envelope that touches no other part
    labs = {}
    for gname in np.unique(gp[sel]):
        m = gp[sel] == gname
        labs[gname] = splat(X[sel][m], V[sel][m], lo, shape, cell) > 0.03
    gaps = []
    for gname, o in labs.items():
        face = o & ~ndimage.binary_erosion(o)
        other = np.zeros_like(o)
        for g2, o2 in labs.items():
            if g2 != gname:
                other |= o2
        dt = ndimage.distance_transform_edt(~other) * cell
        inner = face & ndimage.binary_erosion(env, iterations=1)
        if inner.any():
            gaps.append((gname, float(np.percentile(dt[inner], 90))))
    res['part_gap_mm_p90'] = {k: round(v, 1) for k, v in gaps}
    return res


def groove(static, bun, dome, phis=range(0, 360, 30)):
    """Where the bun meets the head: in cuts through the bun's axis, the outer profile (highest hair over each distance from
    the axis, head hair and bun together) against its convex hull from above; the deepest dip between 25 and 110 mm
    out is the groove. The photo shows none: the bun's rim lies on the head's hair."""
    from scipy.spatial import ConvexHull
    O, n = dome['O'], dome['n']
    X = np.concatenate([static, bun]); D = X - O
    out = {}
    for phd in phis:
        ph = np.radians(phd); e = np.cos(ph) * dome['ex'] + np.sin(ph) * dome['up']; side = np.cross(n, e)
        m = (np.abs(D @ side) < 2.5) & (D @ e > -10)
        r, z = D[m] @ e, D[m] @ n
        bins = np.arange(-10, 110, 2.0); prof = np.array([z[(r >= a) & (r < a + 2)].max() if ((r >= a) & (r < a + 2)).any() else np.nan for a in bins])
        rc = bins + 1; ok = ~np.isnan(prof)
        if ok.sum() < 5:
            continue
        pts = np.c_[rc[ok], prof[ok]]
        h = ConvexHull(np.r_[pts, [[pts[0, 0], -200], [pts[-1, 0], -200]]])
        hv = sorted({tuple(pts[v]) for v in h.vertices if v < len(pts)})
        top = np.interp(rc[ok], [p[0] for p in hv], [p[1] for p in hv])
        dfc = top - prof[ok]; k = rc[ok] > 25
        out[phd] = round(float(dfc[k].max()), 1) if k.any() else 0.0
    return out
