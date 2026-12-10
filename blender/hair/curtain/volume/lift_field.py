"""v01: the lifted hair on the head drawn from ONE field, not guide by guide.

    python3 blender/hair/curtain/volume/lift_field.py GUIDES.npz HEADMESH BODY.npz OUT_DIR --cache DIR

GUIDES.npz is layers.py's output (h83). Every long-hair guide (part 1) keeps its root, its path over the scalp (the
flow h35 to h83 settled with John) and everything below the head (the hang, the layered cut). Only its HEIGHT over the
scalp while it lies on the head is redrawn, by one rule for all guides:

1. Stack order (Lee & Ko 2001, head-hull layers; Yuksel, Schaefer & Keyser 2009, Hair Meshes: strands are traced
   through layers of one volume and never cross between them). Hair combed away from a part lies over every hair
   rooted further from the part. At a point a distance d from the part (geodesic, over the scalp) the hair there is
   the hairs rooted between the part and d, stacked by root: the one rooted at d0 lies at the fraction (d - d0) / d of
   the mass's thickness T. With roots at even density along the flow (DRAFT: the flow lines' spread over the dome is
   left out) its target height is   h_t(d) = T(z) * (1 - d0 / d).
   The part's own hair is the top of the mass; a hair rooted 60 mm out rises over its first centimetres at T/d0.
2. Thickness T(z): the medium lift John chose at h39 (layers.shell_mm, half way between the flat 9 mm and the
   photo's shell, REF), unchanged.
3. Root exit (ranger-foundations.md 2, Park 2023 citing Unger 2004; Wu 2025): the follicle sets the first direction,
   EXIT_DEG off the skin by region. SOURCED. Where the stack asks for a steeper rise (by the part), the hair is lifted
   as a blow-dry lifts it: base control (cosmetology base placement: off-base 45 deg below perpendicular, least
   volume; half-base 90 deg; on-base 135 deg, most volume) caps the rise at 90 deg off the skin (half-base, the medium
   volume John chose). SOURCED rule.
4. The turn from the rise onto the layer is never tighter than the round brush that dried it: BRUSH_R_MM, a 1.5 in
   brush (curtain-bang practice, [CC] curlcentric "How to cut curtain bangs", as ranger-foundations.md's curtain
   bangs). SOURCED. The height is steered: at each 0.5 mm the line turns toward the layer (its slope and its height),
   by at most step / BRUSH_R. So every guide is one smooth curve (G1, curvature bounded) whatever its root.
5. Where the guide leaves the head (its old height over the scalp passes T + LEAVE_MM, or the scalp turns under,
   normal z < LEAVE_NZ), the redrawn line hands back to the old one over BLEND_MM. EXPERIMENTAL lengths.
Each guide is then trimmed back to its old length, so the layered cut is unchanged.

Stages, cached on their own inputs (tools/hair/stage_cache.py): head (load), dist (the geodesic distance from the
part over the skin: built once), field (the redrawn guides).
"""
import json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d

HERE = os.path.dirname(os.path.abspath(__file__)); CUR = os.path.dirname(HERE)
sys.path.insert(0, CUR)
import guides as GD          # noqa: E402
import layers as LY          # noqa: E402
SC = GD.SC
MM = GD.MM

EXIT_DEG = dict(front=15.0, side=12.5, mid=35.0)     # SOURCED (ranger-foundations.md 2)
MAX_RISE_DEG = 90.0                                    # half-base: hair held straight up from its base. SOURCED rule
# v02 (v01's renders: the hair rooted on the part stood straight up from it, a crest along the part and a tuft at the
# crown, where curtain.jpg shows a V-shaped groove). Hair at a part is directed away from it, so its roots are off-base:
# 45 deg below perpendicular (base control, SOURCED). Roots PART_ZONE_MM or more from the part may stand to half-base.
# The ramp between is EXPERIMENTAL.
PART_RISE_DEG, PART_ZONE_MM = 45.0, 12.0
# v06 (John's ridge, diagnosed and confirmed: ridge-confirm.png). The v01/v02 stack set a hair's depth as a share of the
# lift's thickness, T * d0 / d, which put hair rooted 20 mm from the part 8 mm under the part's hair, so only the strip
# of part hair stayed on top: a crest either side of the part. Hair lying flat is thin: the hairs rooted between the
# part and d0 stack to BUDGET_MM_PER_MM * d0 (153.9 hairs/cm2, Leerunyakul 2020; 80 um shaft, radius 0.04 mm; packing
# 0.165, ranger-foundations.md 5, CALIBRATED there to the 8 to 10 mm measured over the back). The volume is the lift
# under every root (base control), not the stack. So the target is T(z) - BUDGET * d0, the order kept, the spacing real.
BUDGET_MM_PER_MM = 1.539 * np.pi * 0.04 ** 2 / 0.165
STACK = 'budget'           # 'share' is v01/v02's rule
BRUSH_R_MM = 19.05                                     # 1.5 in round brush. SOURCED
STEP_MM = 0.5
GAIN_PER_MM = 0.08          # how fast the steering closes a height gap (per mm of gap, in slope). EXPERIMENTAL
LEAVE_MM, LEAVE_NZ, BLEND_MM = 10.0, -0.25, 25.0       # EXPERIMENTAL
FRONT_BAND_MM, SIDE_AZ = 20.0, 60.0                    # the hairline band that takes the front/side exit. EXPERIMENTAL


def mesh_geodesic(V, F, src):
    """Geodesic-ish distance over the mesh (Dijkstra on edges) from the vertices `src`."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    w = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    n = len(V); A = coo_matrix((np.r_[w, w], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    return dijkstra(A, directed=False, indices=src, min_only=True)


def part_vertices(V, tr, crown):
    """The part: skin vertices on the midline from the trichion over the top to the crown (layers.crown_s)."""
    m = (np.abs(V[:, 0]) < 1.2 * MM) & (V[:, 2] >= tr - 1 * MM) & (V[:, 1] <= crown[1] + 1 * MM)
    return np.where(m)[0]


def vertex_normals(V, F):
    n = np.zeros_like(V); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    ln = np.linalg.norm(n, axis=1); bad = ln < 1e-12
    n[bad] = (V[bad] - GD.HC); ln[bad] = np.linalg.norm(n[bad], axis=1)     # unreferenced vertices: radial
    n /= ln[:, None]
    out = np.einsum('ij,ij->i', n, V - GD.HC) < 0
    n[out] *= -1
    return n


def steer(s, ht, exit_deg, max_rise=MAX_RISE_DEG):
    """The height profile along the scalp distance s (HH, from the root): starts on the skin leaving at the steeper of
    the follicle's exit and the stack's own slope (capped at MAX_RISE_DEG), then turns toward ht with curvature at most
    1 / BRUSH_R. Returns h(s)."""
    st = STEP_MM * MM; R = BRUSH_R_MM * MM
    sg = np.arange(0, s[-1] + st, st); htg = np.interp(sg, s, ht)
    slope_t = np.gradient(htg, st)
    a = np.radians(np.clip(max(exit_deg, np.degrees(np.arctan(slope_t[1]))), 0, max_rise))
    h = np.zeros_like(sg); x = 0.0; hh = 0.0; k = 0
    # integrate along the hair's own arc (dl), recording h at each scalp distance x
    xs, hs = [0.0], [0.0]
    while x < sg[-1] and len(xs) < 20000:
        htx = np.interp(x, sg, htg); slx = np.interp(x, sg, slope_t)
        want = np.arctan(slx + GAIN_PER_MM * (htx - hh) / MM)
        da = np.clip(want - a, -st / R, st / R); a = a + da
        a = min(a, np.radians(max_rise))
        x += st * np.cos(a); hh += st * np.sin(a)
        xs.append(x); hs.append(hh)
    return np.interp(s, np.array(xs), np.array(hs))


TRACK_TURN_DEG, TRACK_SIGMA_MM = 30.0, 4.0           # EXPERIMENTAL


def clean_track(P, tree, V, NV):
    P = P[np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-9]]
    for _ in range(200):
        if len(P) < 4:
            break
        t = np.diff(P, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
        ang = np.degrees(np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1)))
        k = int(np.argmax(ang))
        if ang[k] < TRACK_TURN_DEG:
            break
        P = np.delete(P, k + 1, axis=0)
    P = GD.resample(P, 1 * MM)
    sg = TRACK_SIGMA_MM
    Q = np.c_[[gaussian_filter1d(P[:, c], sg, mode='nearest') for c in range(3)]].T
    Q[0] = P[0]
    for _ in range(2):                       # onto the skin along its normal (no snapping to vertices: no stairs)
        k = tree.query(Q)[1]; Q = Q - NV[k] * np.einsum('ij,ij->i', Q - V[k], NV[k])[:, None]
    return Q


def redraw(G, R, part, V, F, NV, dist, tr, ear_z):
    tree = cKDTree(V)
    out = G.copy(); info = dict(redrawn=0, kept=0)
    for i in range(len(G)):
        if part[i] != 1:
            info['kept'] += 1; continue
        g0 = G[i]; ok = ~np.isnan(g0[:, 0]); g = g0[ok]
        if len(g) < 6 or R[i, 2] < ear_z:              # roots below the ear: hair lies flat, falls; untouched
            info['kept'] += 1; continue
        L0 = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
        # every guide starts on the skin at its own follicle (h83: 10% of the long guides began 10 mm or more off the
        # skin, away from their recorded root): the line is joined to the root first
        if np.linalg.norm(g[0] - R[i]) > 0.5 * MM:
            g = np.r_[R[i][None], g]
        g = GD.resample(g, 1 * MM)
        dd, ii = tree.query(g)
        hgt = np.einsum('ij,ij->i', g - V[ii], NV[ii])
        T = LY.shell_mm(g[:, 2]) * MM
        nz = NV[ii, 2]
        bad = (hgt > T + LEAVE_MM * MM) | (nz < LEAVE_NZ)
        bad[:3] = False
        j_leave = int(np.argmax(bad)) if bad.any() else len(g) - 1
        if j_leave < 8:
            info['kept'] += 1; continue
        # the track on the skin: the old line's foot points, with every back-and-forth taken out (h83's lines jump
        # where their first point sat off the root, or where a lock was added) and smoothed over TRACK_SIGMA_MM
        trk = clean_track(V[ii][:j_leave + 1], tree, V, NV)
        if STACK != 'share':
            trk[0] = R[i]                 # v06: the root exactly where it grows (v02 snapped it to the coarse cranium's vertex)
        ii2 = tree.query(trk)[1]; nrm = NV[ii2]
        nrm = np.c_[[gaussian_filter1d(nrm[:, c], 3, mode='nearest') for c in range(3)]].T
        nrm /= np.linalg.norm(nrm, axis=1)[:, None] + 1e-12
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(trk, axis=0), axis=1))]
        d0 = dist[ii2[0]]; d = np.maximum(dist[ii2], d0)
        Tt = LY.shell_mm(trk[:, 2]) * MM
        if STACK == 'share':
            ht = Tt * np.where(d > 1e-6, 1 - d0 / np.maximum(d, 1e-6), 0.0)
            ht = np.maximum.accumulate(ht) if d0 < 3 * MM else ht       # the part's own hair never sinks back
        else:
            ht = np.maximum(Tt - BUDGET_MM_PER_MM * d0, 1.0 * MM)
        az = np.degrees(np.arctan2(abs(R[i, 0]), -R[i, 1]))
        hl = GD.hairline_z(np.array([az]), tr)[0] if az < 179 else 0.0
        reg = 'front' if (az < SIDE_AZ and R[i, 2] - hl < FRONT_BAND_MM * MM) else ('side' if az >= SIDE_AZ and R[i, 2] < tr - 0.1 else 'mid')
        u = np.clip(d0 / (PART_ZONE_MM * MM), 0, 1); u = u * u * (3 - 2 * u)
        h = steer(s, ht, EXIT_DEG[reg], PART_RISE_DEG + (MAX_RISE_DEG - PART_RISE_DEG) * u)
        new = trk + nrm * h[:, None]
        # hand back to the old line over its last BLEND_MM on the head: the old head part sampled at the same arc
        # fraction, so the redrawn line ends exactly where the old one leaves the head, and the hang follows as it was
        go = g[:j_leave + 1]; so = np.r_[0, np.cumsum(np.linalg.norm(np.diff(go, axis=0), axis=1))]
        f = s / max(s[-1], 1e-9)
        gs = np.c_[[np.interp(f * so[-1], so, go[:, c]) for c in range(3)]].T
        w = np.clip((s - (s[-1] - BLEND_MM * MM)) / (BLEND_MM * MM), 0, 1); w = w * w * (3 - 2 * w)
        new = (1 - w[:, None]) * new + w[:, None] * gs
        new = np.r_[new, g[j_leave + 1:]]
        # trim back to the old length (the cut is unchanged)
        sn = np.r_[0, np.cumsum(np.linalg.norm(np.diff(new, axis=0), axis=1))]
        keep = sn <= L0 + 1e-9
        new = new[keep]
        n_old = ok.sum()
        new = GD.resample(new, L0 / max(n_old - 1, 1)) if len(new) > 3 else new
        out[i] = np.nan; out[i, :min(len(new), out.shape[1])] = new[:out.shape[1]]
        info['redrawn'] += 1
    return out, info


def main():
    import argparse
    ap = argparse.ArgumentParser(); [ap.add_argument(n) for n in ('guides', 'headmesh', 'body', 'out')]
    ap.add_argument('--cache', required=True)
    a = ap.parse_args(); t0 = time.time()
    parts = SC.cached(a.cache, 'head', ['v1', os.path.getsize(a.headmesh), os.path.getmtime(a.headmesh)], lambda: GD.load_head(a.headmesh))
    V, F = parts[0][0], parts[0][1]
    head = GD.measure_head(parts[0]); tr = head['trichion']
    B = np.load(a.body); bv = B['body_v'] / GD.M_PER_HH
    col = SC.cached(a.cache, 'collider', [SC.fn_key(GD.head_map), SC.fn_key(GD.body_map), SC.arr_key(parts[0][0], bv)],
                    lambda: GD.Collider(GD.head_map(parts), GD.body_map(bv)))
    Sp, sp_mm = LY.part_row(col, tr, 1)
    crown = np.array([np.interp(LY.crown_s(Sp, sp_mm), sp_mm, Sp[:, c]) for c in range(3)])
    src = part_vertices(V, tr, crown)
    dist = SC.cached(a.cache, 'part_dist', [SC.fn_key(mesh_geodesic), SC.fn_key(part_vertices), SC.arr_key(V, src)],
                     lambda: mesh_geodesic(V, F, src))
    NV = vertex_normals(V, F)
    d = dict(np.load(a.guides))
    G = d['guides'] / GD.M_PER_HH; R = d['roots'] / GD.M_PER_HH
    ear_z = float(np.r_[parts[3][0][:, 2], parts[4][0][:, 2]].mean())
    import inspect
    key = [SC.src_key(inspect.getsource(sys.modules[__name__])), SC.fn_key(LY.shell_mm), SC.arr_key(np.nan_to_num(G), dist)]
    Gn, info = SC.cached(a.cache, 'field', key, lambda: redraw(G, R, d['part'], V, F, NV, dist, tr, ear_z))
    d['guides'] = Gn * GD.M_PER_HH
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'guides.npz'), **d)
    info['crown_mm'] = (crown * 219).round(1).tolist(); info['part_vertices'] = int(len(src)); info['seconds'] = round(time.time() - t0, 1)
    json.dump(info, open(os.path.join(a.out, 'field.json'), 'w'), indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
