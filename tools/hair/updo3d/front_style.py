"""The updo's front restyled as the messy bun with bangs (John 2026-12-07, the "20 popular hairstyles" sheet, panel 10):
curtain bangs from a fringe section at the part, and thin face-framing locks from the temples.

Every number below is measured on panel 10 (/mnt/project-files/hair-rebuild/updo-3dref/bangs/measure.json, a pixel grid
and row scans over the panel) in units of W, the hair's outer width at the temples (55 px there; 176 mm on our b19 groom
at the same height, from the guides), and placed from our own landmarks (trichion, part). The sheet's fringe splits a
little off centre to her right; ours splits at the groom's own part, 17 mm to her left, so the style is mirrored.

  bang edge at the split      trichion - 0.40 W   (116 mm over the chin, the pupil's height)
  bang edge at the sides      trichion - 0.44 W   (curtain bangs: shortest in the middle, longer to the sides)
  opening at the edge         0.25 W across, centred on the split; closes to nothing at the hairline
  fringe section base         0.62 W across at the hairline (the bang sheets' outer edges, where they meet the side hair)
  framing locks               2 to 3 a side from the temple, an S: out over the cheek, in at the jaw, out again at the end
  lock ends                   trichion - 1.27 W (about 37 mm under the chin), 0.36 to 0.53 W out from the middle (0.45 used);
                              in to 0.25 to 0.35 W at the chin's height

Sourced, not measured (the sheet hides it): the fringe section is a triangle from the recession points to an apex on the
part (Sam Villa, "Twist Cut Fringe Technique"), 60 mm deep (the creator's bang section, CLAUDE.md hair rule 4); the ends
are point cut 4 to 9 mm deep (bang_comb.POINT_MM, Sam Villa / Kenra "Fringe 101"). DRAFT values are marked.
"""
import numpy as np
from scipy.spatial import cKDTree
import scalp_field as SF

MM = SF.MM
W_MM = 176.0                 # the hair's outer width at the temples on our groom (guides, z 150 to 160 mm)
PART_X_MM = 17.0             # the groom's part (updo_fibre_render: the part's root pairs straddle x 13 to 21 mm)
EDGE_C = 0.40                # W under the trichion: the bang edge at the split
EDGE_S = 0.44                # W under the trichion: at the outer bang hairs
OPEN = 0.25                  # W: the curtain's opening at the edge
BASE = 0.62                  # W: the fringe section's width at the hairline
DEPTH_MM = 60.0              # the fringe section's depth back from the hairline, on the part
POINT_MM = (4.0, 9.0)        # point-cut depth, middle and sides
LIFT_MM = (3.0, 8.0)         # DRAFT: a bang hair's stand-off off the forehead just past the hairline, front and back of the section
END_OFF_MM = (1.5, 3.5)      # DRAFT: and at its end
LOCK_ROOTS = ((0.330, 0.97), (0.355, 0.90), (0.375, 0.83))   # (|x| in W, z in trichion heights): temple to sideburn
# the lock's line (|x| in W, z in W under the trichion) read off the panel's row scans: out over the cheek, in at the jaw,
# out to the end
LOCK_LINE = ((0.40, 0.55), (0.40, 0.75), (0.31, 1.00), (0.32, 1.12), (0.45, 1.27))
LOCK_Y_MM = (-45.0, -35.0, -25.0, -18.0, -12.0)              # DRAFT: depth of those points (in front of the ear, y back)
LOCK_HAIRS = 80              # hairs a lock (a 3 to 4 mm tendril); drawn one guide each: Blender's Duplicate Hair Curves swung copies of a 250 mm lock up to 48 mm off it (b24)
LOCK_W_MM = 3.5              # a lock's width at the root, narrowing to a third at the tip
LOCK_OFF_MM = 6.0            # DRAFT: a lock stays this far off the skin (bang_comb.LOCK_OFF_MM is 7)
LOCK_STAGGER = 0.10          # W: the three locks of a side end up to this much apart (they are not one cut)
STEP_MM = 1.0


class Skin:
    """The skin's radius by direction from the head centre: to lay hair on it or hold hair off it."""
    def __init__(self, pts):
        self.c = np.asarray(SF.CENTRE, float)
        d = pts - self.c; r = np.linalg.norm(d, axis=1)
        self.r = r; self.t = cKDTree(d / r[:, None]); self.pts = pts; self.near = cKDTree(pts)

    def radius(self, P):
        d = P - self.c; u = d / np.linalg.norm(d, axis=1)[:, None]
        _, i = self.t.query(u, k=6)
        return self.r[i].max(1)

    def front_y(self, x, z, r=3 * MM):
        """The skin's front-most y at (x, z) as seen from the front, or None outside the silhouette."""
        if not hasattr(self, 'xz'):
            self.xz = cKDTree(self.pts[:, [0, 2]])
        i = self.xz.query_ball_point([x, z], r)
        return None if not i else float(self.pts[i, 1].min())

    def clear(self, P, off):
        """Hold points at least off from the nearest skin (a radial push sent hair under the jaw out to the shoulders)."""
        P = P.copy()
        for _ in range(3):
            dist, i = self.near.query(P); v = P - self.pts[i]; v /= np.linalg.norm(v, axis=1)[:, None] + 1e-12
            m = dist < off
            P[m] = self.pts[i[m]] + v[m] * np.broadcast_to(off, len(P))[m][:, None]
        return P

    def onto(self, P, off, push_only=False):
        d = P - self.c; r = np.linalg.norm(d, axis=1); u = d / r[:, None]
        R = self.radius(P) + off
        return self.c + u * (np.maximum(r, R) if push_only else R)[:, None]


def _resample(P, step):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.arange(0, s[-1] + 1e-9, step)
    return np.c_[[np.interp(t, s, P[:, j]) for j in range(3)]].T


def _bezier(p0, c1, c2, p1, n):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * p1


def _hairline_roots(roots):
    """The front-most roots along x: for each 3 mm of x on the face side, the lowest root."""
    front = roots[roots[:, 1] < -40 * MM]           # the face's hairline only (at the sides the lowest root is the sideburn)
    b = np.round(front[:, 0] / (3 * MM)).astype(int); out = []
    for k in np.unique(b):
        m = front[b == k]; out.append(m[np.argmin(m[:, 2])])
    return np.array(out)


def fringe_section(roots, hl):
    """Roots in the fringe triangle: base BASE across at the hairline round the part, apex DEPTH_MM back on the part."""
    W = W_MM * MM; xs = PART_X_MM * MM
    depth = cKDTree(hl).query(roots)[0]
    half = 0.5 * BASE * W * (1 - depth / (DEPTH_MM * MM))
    return (roots[:, 1] < 0.05) & (depth <= DEPTH_MM * MM) & (np.abs(roots[:, 0] - xs) <= half), depth


def bangs(roots, depth, hl, skin, seed=21):
    rng = np.random.default_rng(seed)
    W = W_MM * MM; xs = PART_X_MM * MM
    out = []
    hz = cKDTree(hl[:, :1])
    for r0, dp in zip(roots, depth):
        s = np.sign(r0[0] - xs) or (1.0 if rng.random() < 0.5 else -1.0)
        u = min(1.0, abs(r0[0] - xs) / (0.5 * BASE * W)); k = dp / (DEPTH_MM * MM)
        H = hl[hz.query([[r0[0]]])[1][0]]
        H = np.array([r0[0], H[1], H[2]])
        xe = xs + s * (0.5 * OPEN * W + u * (0.5 * BASE * W + 8 * MM - 0.5 * OPEN * W)) + rng.normal(0, 1.5) * MM
        ze = TRICHION_Z - (EDGE_C + (EDGE_S - EDGE_C) * u) * W
        ze += rng.random() * (POINT_MM[0] + (POINT_MM[1] - POINT_MM[0]) * u) * MM
        # over the scalp, root to hairline, lying on it; then down the forehead, a curtain: falls from the split, then
        # sweeps out toward the end (front view x, z; the depth comes from the skin)
        a = _resample(np.array([r0, H]), STEP_MM * MM) if np.linalg.norm(H - r0) > STEP_MM * MM else r0[None]
        n = 120
        p0 = np.array([H[0], 0, H[2]]); p1 = np.array([xe, 0, ze])
        c1 = p0 + np.array([0.20 * (xe - H[0]), 0, -0.45 * (H[2] - ze)])
        c2 = p1 + np.array([-0.30 * (xe - H[0]), 0, 0.30 * (H[2] - ze)])
        b = _bezier(p0, c1, c2, p1, n); b[:, 1] = H[1]
        P = np.r_[a, b[1:]]
        P = _resample(P, STEP_MM * MM)
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; la = np.linalg.norm(H - r0)
        lift = (LIFT_MM[0] + (LIFT_MM[1] - LIFT_MM[0]) * k) * MM; endo = (END_OFF_MM[0] + (END_OFF_MM[1] - END_OFF_MM[0]) * k) * MM
        f = np.clip(t / max(la, 1e-6), 0, 1); g = np.clip((t - la) / max(t[-1] - la, 1e-6), 0, 1)
        off = np.where(t <= la, 0.3 * MM + (lift - 0.3 * MM) * f ** 2, lift + (endo - lift) * np.sqrt(g))
        out.append(skin.onto(P, off))
    return out


def locks(cap_roots, skin, seed=22):
    """LOCK_ROOTS a side: each the LOCK_HAIRS cap roots nearest its place, hung along LOCK_LINE. Returns (strands,
    indices of the cap roots they take)."""
    rng = np.random.default_rng(seed)
    W = W_MM * MM; tz = TRICHION_Z; out, used = [], []
    tree = cKDTree(cap_roots)
    for side in (-1, 1):
        for j, (ax, zf) in enumerate(LOCK_ROOTS):
            target = np.array([side * ax * W, -60 * MM, zf * tz])
            # the nearest cap root on the skin to that place (the hairline at the temple)
            c = cap_roots[tree.query(target)[1]]
            idx = tree.query(c, k=LOCK_HAIRS)[1]; used += idx.tolist()
            ctrl = [c] + [np.array([side * (lx * W + rng.normal(0, 3) * MM), ly * MM, tz - lz * W]) for (lx, lz), ly in zip(LOCK_LINE, LOCK_Y_MM)]
            ctrl[-1][2] += j * LOCK_STAGGER * W / 2 + rng.random() * 0.03 * W
            # each point in front of the skin as seen from the front (the measured x, z are a front view), LOCK_OFF_MM
            # off it; outside the face's silhouette the drafted depth holds. Laid at the drafted depth the line ran
            # inside the cheekbone and the push out of the skin stepped it sideways (b23, turns of 130 deg per mm)
            for q in ctrl[1:]:
                fy = skin.front_y(q[0], q[2])
                if fy is not None:
                    q[1] = min(q[1], fy - LOCK_OFF_MM * MM)
            C = np.array(ctrl)
            from scipy.interpolate import splprep, splev
            tck, _ = splprep(C.T, s=0, k=3)
            L = _resample(np.array(splev(np.linspace(0, 1, 600), tck)).T, STEP_MM * MM)
            # the lock's centre line held off the skin, then smoothed (pushing each hair on its own kinked the locks at
            # the temple, and Blender's copies of a kinked guide fanned out 30 mm, b23), and pushed again
            ramp = np.minimum(1, np.linspace(0, 1, len(L)) * 6) * LOCK_OFF_MM * MM
            for _ in range(6):
                L = skin.clear(L, np.maximum(ramp, 0.5 * MM))
                for _ in range(15):
                    L[1:-1] = 0.25 * L[:-2] + 0.5 * L[1:-1] + 0.25 * L[2:]
            T = np.gradient(L, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
            nrm = np.cross(T, np.array([0, 0, 1.0])); nrm /= np.linalg.norm(nrm, axis=1)[:, None] + 1e-12
            bi = np.cross(T, nrm)
            s_ = np.linspace(0, 1, len(L))[:, None]; t_mm = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))] / MM
            w = np.clip(1 - t_mm / 12.0, 0, 1)[:, None] ** 2          # the hair leaves its own root and joins the lock in 12 mm
            for h in idx:
                o = rng.normal(0, 0.5, 2) * LOCK_W_MM * MM
                P = L + (nrm * o[0] + bi * o[1] * 0.4) * (1 - 0.67 * s_)
                P = P + (cap_roots[h] - P[0]) * w
                out.append(P)
    return out, np.unique(used)


TRICHION_Z = None


def restyle(H, cap_roots, surf, skin_pts):
    """H: the parts' strands (cap, under, free; NaN padded, HH). Returns the parts with the fringe section's and the
    locks' hairs taken out of cap and under, the front wisps taken out of free, the bangs added to cap and the locks to
    free, and a report."""
    global TRICHION_Z
    L = SF.landmarks(surf); TRICHION_Z = float(L['trichion'][2])
    skin = Skin(skin_pts)
    hl = _hairline_roots(cap_roots)
    H = dict(H); rep = {}
    r_cap = H['cap'][:, 0]; r_under = H['under'][:, 0]
    sec_cap, d_cap = fringe_section(r_cap, hl); sec_under, _ = fringe_section(r_under, hl)
    B = bangs(r_cap[sec_cap], d_cap[sec_cap], hl, skin)
    Lk, used = locks(r_cap, skin)
    take = sec_cap.copy(); take[used] = True
    # under hairs rooted where the locks come from go too
    tu = cKDTree(r_cap[used]).query(r_under)[0] < 2.5 * MM
    keep_u = ~(sec_under | tu)
    f = H['free']
    with np.errstate(invalid='ignore'):
        front = ((f[..., 2] < TRICHION_Z - 10 * MM) & (f[..., 1] < -20 * MM) & (np.abs(f[..., 0]) < 95 * MM)).any(1)
    def pad(lst):
        n = max(len(p) for p in lst); A = np.full((len(lst), n, 3), np.nan)
        for i, p in enumerate(lst):
            A[i, :len(p)] = p
        return A
    # the bangs and the locks are parts of their own: Blender clumps each hair to a guide picked by root distance
    # within its part, and in the cap and free parts the bangs were dragged toward the back-combed cap and the locks
    # fanned out over the free wisps round them (and dragged those down to the shoulders, b21 and b22)
    H['cap'] = H['cap'][~take]; H['under'] = H['under'][keep_u]; H['free'] = H['free'][~front]
    H['bangs'] = pad(B); H['locks'] = pad(Lk)
    rep = dict(bang_hairs=len(B), cap_taken=int(take.sum()), under_taken=int((~keep_u).sum()), free_front_removed=int(front.sum()),
               lock_hairs=len(Lk), bang_len_mm=float(np.median([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in B]) * SF.HH_MM))
    return H, rep
