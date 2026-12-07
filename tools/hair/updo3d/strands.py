"""Strands grown into the approved-shape blockout: every hair from its root along its cap line to the tie, then twisted
into the tail and wound with it round the coil, ending where its own length runs out; the fringe, the left lock and
the wisps from their hung paths. Rendered with render.py's fibre shading (clay and full) from the reference's cameras.

    python3 tools/hair/updo3d/strands.py HEAD RATIOS REF_VIEWS OUT [--quick] [--cache DIR] [--size 600]

The tail is a twisted rope wound flat: a hair's place across the rope (its bearing round the tie, its depth in the
bundle) turns round the rope's middle line as the twist runs, so the hairs lie on helices round the ribbon.
  - Helix geometry: at radius r a fibre of a rope twisted T turns per length leans tan(theta) = 2 pi r T from the axis
    (yarn mechanics, e.g. arXiv 2110.04206 "twist-controlled force amplification", the reduced pitch p = 1/(2 pi T)).
  - TWIST_DEG, the surface helix angle of a hand-twisted tail: EXPERIMENTAL 30 deg, inside the 20 to 35 deg usually
    quoted for twisted yarns; not measured on hair.
  - Each hair's tail length: the derived tail length L (bun_form) times a spread, so the ends are staggered through the
    last part of the coil and the tuck, as uneven ends are (EXPERIMENTAL spread 0.75 to 1.0).
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import updo3d as U  # noqa: E402
import stage_cache as SC  # noqa: E402
import scalp_field as SF  # noqa: E402

TWIST_DEG = 21.0              # MEASURED (reference back view, structure tensor over the bun): the hairs run 21 deg off
                              # the ring direction (median; quartiles 10 and 35), so the rope's surface helix angle
LOCKS_RING, LOCK_LAYERS = 18, 2  # DERIVED: locks about 8 mm wide (the cap's ribbons measure 7 to 11 mm on the reference)
                              # round the rope's 113 mm girth (radius 18 mm), in an outer and an inner layer
LOCK_CLUMP = 0.30             # the creator's clump profile (hairs drawn 55% of the way to their lock's middle);
                              # production grooms clump at several levels (80.lv XGen article: three levels)
LOCK_SUB = 1                  # second clump level: each lock split in three strands
SUB_CLUMP = 0.35
LOCK_HELIX = (10.0, 35.0)     # MEASURED (same structure tensor): the hairs' angle to the ring, quartiles: each lock its own
                              # helix angle in that range, so neighbouring locks cross instead of running as even grooves
LOCK_WANDER_MM = 2.0          # EXPERIMENTAL: each lock's slide across the rope (sd), smooth along it
LOCK_FLAT = 0.0               # OFF (round b04: 0.75 spread the hairs past the rope and opened rings; worse). The clump's flatness (XGen Clump modifier 'Flatness': compresses the space between hairs
                              # to flatten clumps): a wrapped lock lies as a ribbon on the coil, its depth cut by 75%
                              # and its width spread by half that
LOCK_LIFT_MM = 1.0            # EXPERIMENTAL: each lock's lift off its neighbours (sd), smooth along the lock (the
                              # XGen Noise modifier's low frequency and correlation)
END_SPREAD = (0.75, 1.0)
STEP_MM = 2.5
COLUMN = 0.25                 # EXPERIMENTAL: how far the tied column stands out, as a share of the coil's depth
CHILDREN_FREE = 4             # drawn children per hung free strand (fringe, lock, wisps)


def coil_frame(bun):
    X = bun['X']
    T = U.unit(np.gradient(X, axis=0))
    n = U.unit(X - bun['Cb']); n = U.unit(n - T * (n * T).sum(1, keepdims=True))
    rdir = n
    mdir = np.cross(T, n)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))] * U.HH_MM
    return X, T, rdir, mdir, s


RIBBONS = 26                  # DERIVED: hair brushed back with the fingers gathers into ribbons a finger wide. Finger
                              # breadth about 16 mm (index finger, distal joint, adult women: anthropometric surveys
                              # give 15-17 mm; EXPERIMENTAL as the ribbon width); the cap's girth 90 mm from the tie
                              # is about 420 mm, so 420 / 16 = 26 ribbons, each an equal share of the hair
RIB_CLUMP = 0.45              # how far a hair is drawn to its ribbon's middle (the creator's clump profile is 0.55 at
                              # a free tip; held hair less: EXPERIMENTAL)
RIB_LIFT_MM = 1.0             # EXPERIMENTAL: a ribbon's height over its neighbours (sd), correlated along the ribbon
                              # (the grooming tools' noise "correlation": XGen Noise modifier, Autodesk docs)
STRAY_PCT = 0.02              # MEASURED on the reference: strays are 0.4 to 1.4% of the outline's area at the crown
                              # (side and back views), reaching 7 mm (p95), 8 mm (max). 2% of strands lifted
STRAY_MM = (2.0, 8.0)         # MEASURED: the strays' reach above the cap
                              # (the tools' "flyaway percent / strength": 3ds Max Hair and Fur, Autodesk docs)


def comb_cap(lines, psi, key):
    """The cap combed into finger-width ribbons, with a few strays lifted. lines [n, m, 3] root to tie; psi each
    hair's bearing round the tie (evenly spaced); key a fixed integer per hair for its random draws."""
    n, m, _ = lines.shape
    seg = np.linalg.norm(np.diff(lines, axis=1), axis=2) * U.HH_MM
    from_root = np.c_[np.zeros(n), np.cumsum(seg, 1)]
    to_tie = from_root[:, -1:] - from_root
    rib = np.minimum((np.argsort(np.argsort(psi)) * RIBBONS // n), RIBBONS - 1)
    ramp = np.clip(from_root / 25.0, 0, 1); ramp = ramp * ramp * (3 - 2 * ramp)       # nothing at the root
    fade = np.clip(to_tie / 20.0, 0, 1)                                              # gathered anyway at the tie
    out = lines.copy()
    bins = np.arange(0, to_tie.max() + 6.0, 6.0)
    rng = np.random.default_rng(31)
    for r_ in range(RIBBONS):
        g = np.flatnonzero(rib == r_)
        if len(g) < 3:
            continue
        P = lines[g].reshape(-1, 3); D = to_tie[g].ravel()
        b = np.clip(np.digitize(D, bins) - 1, 0, len(bins) - 2)
        cnt = np.bincount(b, minlength=len(bins) - 1).astype(float)
        cen = np.stack([np.bincount(b, weights=P[:, c], minlength=len(bins) - 1) for c in range(3)], 1) / np.maximum(cnt, 1)[:, None]
        ok = cnt >= 3
        if ok.sum() < 2:
            continue
        mid = 0.5 * (bins[:-1] + bins[1:])
        tgt = np.stack([np.interp(D, mid[ok], cen[ok, c]) for c in range(3)], 1)
        mv = (tgt - P) * RIB_CLUMP
        ln = np.linalg.norm(mv, axis=1, keepdims=True) * U.HH_MM
        mv = mv * np.minimum(1.0, 5.0 / np.maximum(ln, 1e-9))                         # never more than 5 mm (two routes
        w = (ramp[g] * fade[g]).reshape(-1, 1)                                        #  sharing a bearing stay apart)
        lift = rng.normal() * RIB_LIFT_MM * U.MM
        up = U.unit(P - SF.CENTRE)
        out[g] = (P + mv * w + up * (lift * w)).reshape(len(g), m, 3)
    # strays: a share of the hairs arches up off the cap over a stretch of its length
    u = SC.unit_hash(key, 7)
    stray = u < STRAY_PCT
    for i in np.flatnonzero(stray):
        h1, h2, h3 = SC.unit_hash(np.array([key[i]]), 8)[0], SC.unit_hash(np.array([key[i]]), 9)[0], SC.unit_hash(np.array([key[i]]), 10)[0]
        amp = (STRAY_MM[0] + (STRAY_MM[1] - STRAY_MM[0]) * h1) * U.MM
        L = from_root[i, -1]
        a0 = h2 * 0.5 * L; a1 = a0 + (0.3 + 0.4 * h3) * L
        x = np.clip((from_root[i] - a0) / max(a1 - a0, 1e-6), 0, 1)
        out[i] = out[i] + U.unit(out[i] - SF.CENTRE) * (amp * np.sin(np.pi * x) ** 2)[:, None]
    return out, stray


WRAP_TRACE = True             # the bun's hairs traced round the ball (see wrap_path) instead of placed in a rope section
WRAP_POLE_RAD = 0.30          # EXPERIMENTAL: the winding stops this far from the pole and the end dives in (the knob)
WRAP_SHELL = (0.55, 1.0)      # the layer each hair winds on, as a share of the ball's radius, by its depth in the tie


def wrap_path(bun, R_mm, phi0, alpha, L_mm, step=STEP_MM):
    """One hair wound round the bun's ball: traced along a direction field that circles the bun's axis and drifts
    toward the back pole at the hair's own angle to the ring (the 'arc current' primitive of vector-field hair
    modelling, which winds hair round like a roller: Yu 2001, "Modeling realistic virtual hairstyles", Pacific
    Graphics). On a sphere of radius R a step ds turns the hair by ds cos(alpha) / (R sin(theta)) round the axis and
    ds sin(alpha) / R toward the pole. Every hair keeps its own layer, so the wrap is a continuous shell of hair,
    not hairs placed in a rope's section with gaps between (rounds b01-b04)."""
    axis, e1, e2, Cb = bun['axis'], bun['e1'], bun['e2'], bun['Cb']
    th = math.radians(bun['info']['th0_deg']); ph = phi0; R = R_mm
    pts = []
    s_ = 0.0
    while s_ < L_mm:
        if th > WRAP_POLE_RAD:
            ph += step * math.cos(alpha) / (R * max(math.sin(th), 0.15))
            th -= step * math.sin(alpha) / R
        else:                                   # the end: one more small turn, diving under the last winding
            ph += step / (max(R, 4.0) * max(math.sin(th), 0.15))
            R = max(R - 0.5 * step, 3.0)
        d = math.cos(th) * axis + math.sin(th) * (math.cos(ph) * e1 + math.sin(ph) * e2)
        pts.append(Cb + d * R * U.MM)
        s_ += step
    return np.array(pts)


KNOB_MM = 43.0                # MEASURED (back view, contrast raised): the knob, about half the bun's 84 mm width
KNOB_TURNS = 1.0              # MEASURED (back 3/4 view): the knob's spiral closes in one turn
BAND_THICK_MM = 12.7          # DERIVED: the tail's section (1054 mm^2 at the bun's packing) spread over the band
KNOB_ROPE_MM = 11.0           # DERIVED: the knob's rope; one turn of it spiralling in fills the 43 mm opening (2 x 11 mm
                              # ropes side by side across the radius)
KNOB_LEN_MM = 140.0           # DERIVED: one turn of the knob's spiral at about 15 mm, plus the tuck
RING_DRIFT = 0.25             # EXPERIMENTAL: the band's drift across the ring in its one turn
RING_START = 2.2              # MEASURED (back view, as the old BUN_PHASE): where the band starts round the axis
CREASE_MM = 3.0               # EXPERIMENTAL: the dip between the outer ring and the knob


def two_ring_path(bun, lane, depth, phi0, L_mm, step=STEP_MM):
    """John 2026-12-07: "It's not one ring it's two". The tail wrapped once round the base as a wide band (the outer
    ring, from the head to the rim of the bun's back), and its end coiled into the ring's opening as the knob.
    lane 0..1 the hair's place across the band (0 at the head), depth 0..1 its place through the band (1 outside).
    Ring: one turn round the bun's axis; the band moves half its width across in that turn (the measured 21 deg helix
    of the reference's hairs: half the band, 40 mm, over one turn at 40 mm radius, 250 mm, is 9 to 18 deg by lane).
    Knob: from the rim the hair spirals in to the pole over KNOB_TURNS, on the ball's surface, a crease between."""
    axis, e1, e2, Cb = bun['axis'], bun['e1'], bun['e2'], bun['Cb']
    Rs = bun['info']['Rs']
    th0 = math.radians(bun['info']['th0_deg'])
    th_rim = math.asin(min(1.0, KNOB_MM / 2 / Rs))
    R = Rs - BAND_THICK_MM * (1 - depth) - 0.5
    pts = []
    ph = phi0
    # the ring
    # the band spans the whole ring at every angle (a band as wide as the ring, wound once, its end lapping its
    # start), drifting RING_DRIFT of its width toward the back over the turn. (Round b09 wound a band half the ring's
    # width with a full half-width drift: at each angle half the ring was bare, the dark gap and the flat edge.)
    span = th0 - th_rim
    # the back edge (lane 1) stays on the knob's rim the whole turn, so the crease between the rings is tight; the
    # drift is taken up at the front edge, against the head (round b10 drifted both edges: a dark gap at the rim)
    th_a = th0 - span * lane
    th_b = th_a - span * RING_DRIFT * (1 - lane)
    s_ = 0.0
    t = 0.0
    while t < 1.0:                              # the ring is always completed: every hair goes round once
        th = th_a + (th_b - th_a) * t
        d = math.cos(th) * axis + math.sin(th) * (math.cos(ph) * e1 + math.sin(ph) * e2)
        pts.append(Cb + d * R * U.MM)
        dph = step / (R * max(math.sin(th), 0.2))
        ph += dph; t += dph / (2 * math.pi); s_ += step
    # over the rim into the knob: a spiral on the ball from the rim to the pole
    # the knob: the band's end gathered into a round rope (radius KNOB_ROPE_MM, from the hair that reaches it) coiled
    # once from the rim in to the pole, so the coil fills the ring's opening as a dome. The hair keeps its place in
    # the rope's section: lane across it (along the ball's meridian), depth through it (toward the ball's centre).
    # (Round b08 drew the knob as one layer of hair: a paper-thin scroll.)
    s_ring = s_
    L_k = KNOB_LEN_MM * L_mm
    rk = KNOB_ROPE_MM
    thc0 = th_rim - 0.5 * rk / Rs
    u = 0.0
    a_sec = math.atan2(2 * depth - 1, 2 * lane - 1)
    r_sec = min(1.0, math.hypot(2 * depth - 1, 2 * lane - 1)) * 0.9
    while s_ < s_ring + L_k:
        thc = thc0 * (1 - u)
        Rc = Rs - rk - CREASE_MM * 0.3
        tip = max(0.0, (s_ - (s_ring + L_k - 25.0)) / 25.0)       # the last 25 mm dives under the coil
        rr = r_sec * rk * (1 - 0.7 * tip)
        Rh = Rc + rr * math.sin(a_sec) - tip * 8.0
        th = max(thc - rr * math.cos(a_sec) / max(Rc, 1.0), 0.02)
        d = math.cos(th) * axis + math.sin(th) * (math.cos(ph) * e1 + math.sin(ph) * e2)
        pts.append(Cb + d * Rh * U.MM)
        dph = step / (Rc * max(math.sin(max(thc, 0.15)), 0.15))
        ph += dph; u = min(u + dph / (2 * math.pi * KNOB_TURNS), 1.0); s_ += step
    return np.array(pts)


def grow(cap, bun, pl, seed=11):
    lines = cap['lines']
    G, axis, e1, e2 = pl['G'], bun['axis'], bun['e1'], bun['e2']
    X, T, rdir, mdir, s = coil_frame(bun)
    a_r, b_r = bun['a'], bun['b']
    r_rope = math.sqrt(bun['info']['a'] * bun['info']['b'])          # the rope's radius before it flattens
    twist = math.tan(math.radians(TWIST_DEG)) / (2 * math.pi * r_rope)   # turns per mm
    n = len(lines)
    key = SC.point_keys(cap['roots'])
    rho = np.sqrt(SC.unit_hash(key, 1)) * 0.92                       # depth in the bundle (even over the section)
    endf = END_SPREAD[0] + (END_SPREAD[1] - END_SPREAD[0]) * SC.unit_hash(key, 2)
    # bearing: where the hair comes into the tie, round the tie's axis (keeps the order round the bundle)
    d = lines[:, -1] - lines[:, -6]
    psi = np.arctan2(d @ e2, d @ e1)
    # the hairs fill the tied bundle evenly: keep each hair's ORDER round the tie (its bearing) but space the bearings
    # evenly (ponytail recipe step 7: a line keeps its bearing order, the density across the tie stays continuous).
    # Raw bearings bunch where most hair arrives (from above), and a twisted rope with its hairs bunched on one side
    # turned the coil's section into a rotating slab: the bun read as a pinched bow from the side (section cuts, s03)
    psi = psi.min() + 2 * math.pi * np.argsort(np.argsort(psi)) / len(psi)
    lines, stray = comb_cap(lines, psi, key)
    # each hair's lock: by its place in the tied bundle (bearing and depth), so neighbours stay together
    ring_rank = np.floor((psi - psi.min()) / (2 * math.pi) * LOCKS_RING).astype(int) % LOCKS_RING
    layer = (rho < 0.62).astype(int)
    subk = (np.floor(SC.unit_hash(key, 7) * LOCK_SUB)).astype(int)
    lock_of = list(zip(ring_rank, layer, subk))
    rng_l = np.random.default_rng(seed + 1)
    def smooth_noise(sd, corr_mm=40.0):
        f = rng_l.normal(size=4) * sd; ph0 = rng_l.uniform(0, 2 * np.pi, 4)
        return lambda q: sum(f[j] * np.sin(2 * np.pi * q / (corr_mm * (j + 1)) + ph0[j]) for j in range(4)) / 2.0
    lock_lift = [smooth_noise(LOCK_LIFT_MM) for _ in range(LOCKS_RING * LOCK_LAYERS)]
    lock_helix = rng_l.uniform(*LOCK_HELIX, LOCKS_RING * LOCK_LAYERS)
    lock_wander = [smooth_noise(LOCK_WANDER_MM, 60.0) for _ in range(LOCKS_RING * LOCK_LAYERS)]
    c0 = X[0]
    out = []
    for i in range(n):
        L = lines[i]
        # coil part, sampled every STEP_MM, to this hair's own end
        s_end = s[-1] * endf[i]
        q = np.arange(0, s_end, STEP_MM)
        k = np.clip(np.searchsorted(s, q), 1, len(s) - 1)
        w = ((q - s[k - 1]) / np.maximum(s[k] - s[k - 1], 1e-9))[:, None]
        Xc = X[k - 1] * (1 - w) + X[k] * w
        Rd = U.unit(rdir[k - 1] * (1 - w) + rdir[k] * w)
        Md = U.unit(mdir[k - 1] * (1 - w) + mdir[k] * w)
        aa = a_r[k - 1] * (1 - w[:, 0]) + a_r[k] * w[:, 0]
        bb = b_r[k - 1] * (1 - w[:, 0]) + b_r[k] * w[:, 0]
        # the hair in its lock: production grooms interpolate hairs between guides and pull them into clumps (Disney
        # Frozen pipeline: ~1,000 guides, ~400k hairs; ZENN; XGen). Here each lock is a guide twisting round the rope
        # at the measured helix angle; the hair is drawn toward its lock (and toward its strand inside the lock), so
        # the wrap shows as separate locks with gaps between them, not as a solid ring of parallel copies
        lk, lr, ls = lock_of[i]
        rho_l = 0.85 if lr == 0 else 0.45
        psi_l = 2 * math.pi * (lk + 0.5 * lr) / LOCKS_RING
        psi_s = psi_l + (ls - 1) * (2 * math.pi / LOCKS_RING) / LOCK_SUB
        tw = math.tan(math.radians(lock_helix[lk + LOCKS_RING * lr])) / (2 * math.pi * r_rope)
        ph = 2 * math.pi * tw * q + lock_wander[lk + LOCKS_RING * lr](q) / r_rope
        oh = np.array([rho[i] * np.cos(psi[i]), rho[i] * np.sin(psi[i])])
        ol = np.array([rho_l * np.cos(psi_l), rho_l * np.sin(psi_l)])
        os_ = np.array([rho_l * np.cos(psi_s), rho_l * np.sin(psi_s)])
        sub = oh + SUB_CLUMP * (os_ - oh)
        o2 = sub + LOCK_CLUMP * (ol - sub)
        cph, sph = np.cos(ph), np.sin(ph)
        u = o2[0] * cph - o2[1] * sph; v = o2[0] * sph + o2[1] * cph
        # flatten the lock against the coil: the hair's offset from its lock's middle, split into depth (toward the
        # rope's centre line) and width (across the coil's surface)
        ul = ol[0] * cph - ol[1] * sph; vl = ol[0] * sph + ol[1] * cph
        nl = np.hypot(ul, vl) + 1e-9; nu, nv = ul / nl, vl / nl
        du, dv = u - ul, v - vl
        dep = du * nu + dv * nv
        tu, tv = du - dep * nu, dv - dep * nv
        u = ul + dep * nu * (1 - LOCK_FLAT) + tu * (1 + 0.5 * LOCK_FLAT)
        v = vl + dep * nv * (1 - LOCK_FLAT) + tv * (1 + 0.5 * LOCK_FLAT)
        off = (Rd * (u * aa)[:, None] + Md * (v * bb)[:, None]) * U.MM
        off = off + Rd * (lock_lift[lk + LOCKS_RING * lr](q) * (rho_l > 0.6))[:, None] * U.MM
        coil = Xc + off
        if WRAP_TRACE:
            # the lock's shared layer, start and angle, each hair a little off its lock (the clump)
            Rs = bun['info']['Rs']
            lr_ = lock_of[i][1]
            band = (rho_l if lr_ == 0 else 0.45)
            R_l = Rs * (WRAP_SHELL[0] + (WRAP_SHELL[1] - WRAP_SHELL[0]) * band) - 2.0
            R_h = R_l + (rho[i] - band) * 6.0 * (1 - LOCK_CLUMP)
            phi_h = psi_l + (psi[i] - psi_l) * (1 - LOCK_CLUMP)
            al = math.radians(lock_helix[lk + LOCKS_RING * lr])
            # lane across the band and depth through it from the hair's place in the tie (bearing, depth), drawn
            # toward its lock (the clump)
            lane_h = ((psi[i] - psi.min()) / (2 * math.pi)) % 1.0
            lane_l = (lk + 0.5) / LOCKS_RING
            lane = lane_h + (lane_l - lane_h) * LOCK_CLUMP
            # a wound band starts at one place round the axis (where the tail leaves the tie); its hairs differ by
            # lane across it, not by start (round b06 started each hair at its bearing: a thin diagonal ribbon)
            coil = two_ring_path(bun, lane, rho[i], RING_START + lock_wander[lk + LOCKS_RING * lr](0.0) / 40.0,
                                 0.35 + 0.65 * (endf[i] - END_SPREAD[0]) / (END_SPREAD[1] - END_SPREAD[0]))
        # the tail leaves the tie as a round twisted bundle (radius r_tie) standing out along the axis to the coil's
        # back face, which fills the coil's middle, then folds over into the first turn
        r_tie = bun['info']['r_tie']
        Dc = COLUMN * 2 * bun['info']['b']
        zc = np.arange(0, Dc, STEP_MM)
        phc = psi[i] - 2 * math.pi * twist * (Dc - zc)            # the same twist, run back to the tie
        col = G[None] + axis[None] * zc[:, None] * U.MM + (np.outer(np.cos(phc), e1) + np.outer(np.sin(phc), e2)) * (rho[i] * r_tie * U.MM)
        t = np.linspace(0, 1, 8)[1:, None]
        p0, p2 = L[-1], col[0]
        br0 = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * (0.5 * (p0 + p2)) + t ** 2 * p2
        p0, p2 = col[-1], coil[0]
        p1 = p0 + (p2 - p0) * 0.5 + axis * 0.004
        br1 = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
        br = np.r_[br0, col, br1]
        out.append(np.r_[L, br, coil])
    return out, stray


def children(paths, k=CHILDREN_FREE, spread_mm=1.6, seed=5):
    """Each hung strand drawn as k hairs: offsets across it growing from nothing at the root to spread_mm at the tip
    (the strands of a lock part a little toward their ends)."""
    rng = np.random.default_rng(seed)
    out = []
    for p in paths:
        p = np.asarray(p); L = len(p)
        T = U.unit(np.gradient(p, axis=0))
        a = U.unit(np.cross(T, [0.3, 0.1, 1.0])); b = np.cross(T, a)
        u = (np.arange(L) / max(L - 1, 1))[:, None]
        for _ in range(k):
            o = rng.normal(size=2) * spread_mm * U.MM
            out.append(p + u * (a * o[0] + b * o[1]))
    return out


PAD_MM = 1.0                  # resample step: hair meshes draw each strand as a C1 Catmull-Rom curve (Yuksel et al.
                              # 2009); a polyline 2.5 mm a step shades flat per segment and read as beads (round b01)


def pad(paths, m=None):
    """Every path resampled to the same number of points by arc length, along a C1 cubic through its points
    (render.py wants one array; padding a short path with its last point gave zero-length segments, NaN tangents
    and black splotches)."""
    from scipy.interpolate import CubicSpline
    if m is None:
        Lmax = max(np.linalg.norm(np.diff(np.asarray(p, float), axis=0), axis=1).sum() for p in paths) * U.HH_MM
        m = int(Lmax / PAD_MM) + 2
    A = np.zeros((len(paths), m, 3))
    for i, p in enumerate(paths):
        p = np.asarray(p, float)
        keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-7]
        p = p[keep]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = np.linspace(0, s[-1], m)
        A[i] = CubicSpline(s, p, bc_type='natural')(t) if len(p) > 3 else np.c_[[np.interp(t, s, p[:, c]) for c in range(3)]].T
    return A


def main():
    import argparse
    import gzip
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('ratios'); ap.add_argument('refviews'); ap.add_argument('out')
    ap.add_argument('--quick', action='store_true'); ap.add_argument('--cache', default=None)
    ap.add_argument('--size', type=int, default=600)
    a = ap.parse_args()
    os.environ['UPDO_STAGES_ONLY'] = '1'
    sys.argv = [sys.argv[0], a.head, a.ratios, a.refviews, a.out, '--cache', a.cache or os.path.join(a.out, 'cache')]
    U.main()
    S = U.LAST
    cache = S['cache']
    body_paths, stray = SC.cached(cache, 'strands_body', [SC.fn_key(grow), SC.fn_key(wrap_path), SC.fn_key(two_ring_path), SC.arr_key(np.array([RING_DRIFT, KNOB_ROPE_MM, KNOB_LEN_MM, RING_START, KNOB_MM, KNOB_TURNS, BAND_THICK_MM, CREASE_MM])), SC.arr_key(np.array([WRAP_TRACE, WRAP_POLE_RAD, *WRAP_SHELL, TWIST_DEG, *LOCK_HELIX, LOCK_WANDER_MM, LOCK_FLAT, LOCKS_RING, LOCK_LAYERS, LOCK_CLUMP, LOCK_SUB, SUB_CLUMP, LOCK_LIFT_MM])), SC.fn_key(comb_cap), SC.fn_key(coil_frame),
                                                         SC.arr_key(S['cap']['lines'], S['bun']['X'], S['bun']['a'], S['bun']['b'])],
                                  lambda: grow(S['cap'], S['bun'], S['pl']))
    free = SC.cached(cache, 'strands_free', [SC.fn_key(children), SC.arr_key(*S['fringe'], *S['locks'], *S['wisps'])],
                     lambda: children(list(S['fringe']) + list(S['locks']) + list(S['wisps'])))
    import render as RD
    RD.HEAD_CLOUD = S['cloud']; RD.SCALP_F = S['F']
    RD.FILL_SRGB = (0x36, 0x25, 0x1c)        # the Warden's hairTone in the creator
    RD.SKIN_SRGB = (0xef, 0xcf, 0xb9)        # the Warden's skinTone in the creator
    RD.SKIN_SRGB = (0xef, 0xcf, 0xb9)        # the Warden's skinTone in the creator, so the face reads against the backdrop
    hpc_body = U.N_HAIRS * (1 - U.LEFT_OUT) / len(body_paths)
    n_free = len(free)
    hpc_free = U.N_HAIRS * U.LEFT_OUT / max(n_free, 1)
    paths = pad(body_paths + [np.asarray(p) for p in free])
    hpc = np.r_[np.where(stray, 1.0, hpc_body), np.full(n_free, hpc_free)]      # a stray is one hair
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'strands.npz'), paths=paths.astype(np.float32), hpc=hpc)
    from PIL import Image
    views = U.QUICK if a.quick else tuple(U.VIEWS)
    import time
    t0 = time.time()
    for mode in [m_ for m_ in os.environ.get('STRAND_MODES', 'clay,full').split(',') if m_]:
        for v in views:
            cv = RD.Canvas(a.size, U.VIEWS[v], box=(-0.75, 0.75, -0.55, 1.2))
            bg, zb = RD.clay_backdrop(cv, S['surf'], S['body'], mode)
            img = RD.render_hair(cv, paths, mode, bg, zb, hpc)
            Image.fromarray((RD.to_srgb(img) * 255).astype(np.uint8)).save(os.path.join(a.out, 'strands-%s-%s.png' % (mode, v)))
    rep = dict(strands=len(paths), body=len(body_paths), free=n_free, hairs_per_strand=round(hpc_body, 1),
               twist_turns_per_100mm=None, render_s=round(time.time() - t0, 1), stages=SC.report())
    json.dump(rep, open(os.path.join(a.out, 'strands.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
