"""Hairline fuzz: the short, fine baby hairs of the hairline's transition zone, grown from the skin, not combed.

    python3 blender/hair/curtain/volume/hairline_fuzz.py GUIDES.npz OUT.npz [--cache DIR] [--seed 7]

Writes GUIDES.npz again with fuzz_strands (N, k, 3, metres, NaN padded) and fuzz_side, which build.py draws as their
own thin curves (in HAIR_PLAIN too: the fuzz is growth, not styling).

Research (John: "properly adding fuzz at the hairline ... read how it's done"):
- Where: the transition zone, the first 5-10 mm of the hairline, single hairs only, density rising inward; a few
  "sentinel" single hairs stand just in front of it (hairline design for restoration, plasticsurgerykey.com, Hairline
  Design and Frontal Hairline Restoration). ZONE_MM 10, SENTINEL_MM 2: SOURCED (zone), EXPERIMENTAL (sentinel depth).
  The foundations' 20 mm zone (Wu 2025) is the depth over which density reaches full; the fuzz sits in its front half.
- Which hairs: baby hairs, i.e. new terminal hairs at the hairline and temples with a short growth phase that "never
  grow past an inch" (Belgravia Centre); vellus hair is under 2 mm (Cleveland Clinic) and too small to draw here.
  LEN_MM 6-25: SOURCED upper bound, EXPERIMENTAL spread.
- Exit angle off the skin: frontal hairline 15-20 deg, frontotemporal 10-15, temporal 5-10 (same source). SOURCED.
- Shape: a hair stands straight while it is shorter than its elastogravity length (EI / weight per length)^(1/3).
  For a 40 um fine hair, E 2.9 GPa, density 1.312 g/cm3 (ranger-foundations.md 3) that is 28 mm, so every baby hair
  (<= 25 mm) stands at its exit angle: tip sag L^4 / (8 Lg^3) is under 1 mm. That is why the fuzz stands off the
  head instead of lying in the mass. A gentle sideways wave is added (CURL_R_MM 25-60, EXPERIMENTAL).
- Direction: the hair's growth direction, outward across the hairline (forward on the forehead, down and forward at
  the temples), not the comb (CG practice: a separate description with its own hairline density map; Autodesk XGen
  "Create hairlines and bald spots using Ptex maps").
- How many: FRACTION of the zone's 153.9 hairs/cm2 (Leerunyakul 2020) are baby hairs, weighted to the front edge.
  FRACTION EXPERIMENTAL.
"""
import argparse, json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import lift_field as LF  # noqa: E402
SC = LF.GD.SC

ZONE_MM, SENTINEL_MM = 10.0, 2.0
LEN_MM = (6.0, 25.0)
EXIT_DEG = dict(front=17.5, frontotemporal=12.5, temporal=7.5)
CURL_R_MM = (25.0, 60.0)
DENSITY_CM2, FRACTION, SENTINEL_PER_CM = 153.9, 0.30, 1.5
SCALP_GAP_MM = 3.0          # a skin vertex with no hair root this near is bare skin (forehead, temple skin)
FRONT_Y_MM = 10.0           # the front hairline, ear to ear: roots ahead of this y
STEP_MM = 1.0


def zone(V, NV, roots):
    """Per skin vertex: inside distance (mm, + on the scalp, - on bare skin) to the hairline, and the outward
    direction across it (toward the nearest bare skin)."""
    near = cKDTree(roots).query(V)[0] * 1000 < SCALP_GAP_MM
    bare = np.where(~near)[0]; scalp = np.where(near)[0]
    d_b, i_b = cKDTree(V[bare]).query(V); d_s, i_s = cKDTree(V[scalp]).query(V)
    inside = np.where(near, d_b, -d_s) * 1000
    out = np.where(near[:, None], V[bare][i_b] - V, V - V[scalp][i_s])
    out -= (out * NV).sum(1)[:, None] * NV
    out /= np.linalg.norm(out, axis=1)[:, None] + 1e-12
    return inside, out


def strand(r, n, t, L, a, curl_r, rng):
    """One baby hair: leaves at angle a off the skin along t, then a slow wave in a random plane."""
    d = np.cos(a) * t + np.sin(a) * n
    k = int(L / STEP_MM) + 1; P = [r]
    # the wave bends the hair sideways along the skin (about the skin normal), with a little lift out of it, never in
    ax = n + 0.3 * abs(rng.normal()) * np.cross(d, n); ax /= np.linalg.norm(ax)
    sgn = rng.choice([-1.0, 1.0]); dth = STEP_MM / curl_r * sgn
    for _ in range(k - 1):
        P.append(P[-1] + d * STEP_MM / 1000)
        # rotate d about ax by dth (Rodrigues)
        d = d * np.cos(dth) + np.cross(ax, d) * np.sin(dth) + ax * np.dot(ax, d) * (1 - np.cos(dth))
    return np.array(P)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('guides'); ap.add_argument('out')
    ap.add_argument('--cache', default='/tmp/w/cache'); ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args(); t0 = time.time(); times = {}
    d = dict(np.load(a.guides)); V = d['head_v']; F = d['head_f'].astype(int)
    roots = np.r_[d['layer_roots'], d['child_roots']]
    NV = SC.cached(a.cache, 'fuzz_normals', [SC.arr_key(V, F), SC.fn_key(LF.vertex_normals)], lambda: LF.vertex_normals(V, F))
    HCm = np.array(LF.GD.HC) * LF.GD.M_PER_HH
    NV = NV * np.sign(((V - HCm) * NV).sum(1) + 1e-12)[:, None]   # the creator mesh's faces are not all wound alike (21% inward): face out from the head centre
    inside, out = SC.cached(a.cache, 'fuzz_zone', [SC.arr_key(V, roots), SC.fn_key(zone), SCALP_GAP_MM], lambda: zone(V, NV, roots))
    times['zone'] = round(time.time() - t0, 1)
    Vm = V * 1000
    cand = (inside > -SENTINEL_MM) & (inside < ZONE_MM) & (Vm[:, 1] < FRONT_Y_MM) & (Vm[:, 2] > Vm[:, 2].max() - 120)
    idx = np.where(cand)[0]
    # area per vertex (mm2) from the mesh: a third of each face's area
    fa = 0.5 * np.linalg.norm(np.cross(Vm[F[:, 1]] - Vm[F[:, 0]], Vm[F[:, 2]] - Vm[F[:, 0]]), axis=1)
    va = np.zeros(len(V)); [np.add.at(va, F[:, k], fa / 3) for k in range(3)]
    u = np.clip(inside[idx] / ZONE_MM, 0, 1)
    per = np.where(inside[idx] >= 0, DENSITY_CM2 / 100 * FRACTION * (1 - u) * 2,        # weighted to the front edge
                   SENTINEL_PER_CM / 10 / SENTINEL_MM)                                 # sentinels: per mm of hairline
    lam = per * va[idx]
    rng = np.random.default_rng(a.seed)
    cnt = rng.poisson(lam)
    S, side = [], []
    for v, c in zip(idx, cnt):
        for _ in range(c):
            n = NV[v]; t = out[v]; j = rng.normal(0, 0.3e-3, 3); r = V[v] + j - np.dot(j, n) * n + 0.05e-3 * n   # jitter along the skin only
            ax_ = abs(Vm[v, 0]); reg = 'front' if ax_ < 30 else ('frontotemporal' if ax_ < 50 else 'temporal')
            ang = np.radians(EXIT_DEG[reg] + rng.uniform(-2.5, 2.5))
            L = rng.uniform(*LEN_MM) * (0.5 if inside[v] < 0 else 1.0)
            S.append(strand(r, n, t, L, ang, rng.uniform(*CURL_R_MM), rng)); side.append(1 if V[v, 0] >= 0 else -1)
    m = max(len(s) for s in S); A = np.full((len(S), m, 3), np.nan)
    for i, s in enumerate(S): A[i, :len(s)] = s
    # check: points under the skin
    dd, ii = cKDTree(V).query(A[~np.isnan(A[..., 0])])
    sub = int((((A[~np.isnan(A[..., 0])] - V[ii]) * NV[ii]).sum(1) < -0.2e-3).sum())
    d['fuzz_strands'] = A; d['fuzz_side'] = np.array(side)
    np.savez_compressed(a.out, **d)
    times['total'] = round(time.time() - t0, 1)
    print(json.dumps(dict(fuzz=len(S), sentinels=int(cnt[inside[idx] < 0].sum()), points_under_skin=sub,
                          zone_vertices=len(idx), seconds=times)))


if __name__ == '__main__':
    main()
