"""The smooth guide set: every long guide drawn from the rules alone, with none of the inherited bends (John: "Show me
the smooth version without any of the noise and twists and bends"). A sketch of the foundation, not a groom.

    python3 blender/hair/curtain/volume/smooth_sketch.py GUIDES.npz HEADMESH BODY.npz OUT_DIR --cache DIR

Each long guide (part 1) keeps only its root and its length (the cut). Its path is rebuilt from three rules:
1. Flow over the scalp (natural distribution: combed away from the part, then gravity decides where it settles):
   the direction is the sideways pull away from the part, fading over SIDE_FADE_MM (layers.SIDE_FADE_MM), plus
   gravity, projected onto the scalp. Behind the crown the pull is away from the crown point (layers.py h44).
2. Height over the scalp: lift_field's rule (v06): the follicle exit, base-control cap, a 19 mm brush turn, onto
   T(z) - BUDGET * d0 (the lift shell less the hair rooted between the part and this root).
3. Off the head: where the scalp turns under (its normal points below LEAVE_NZ) the hair falls straight with gravity,
   pushed clear of the body.
No noise, locks, flicks, inward ends or layered-cut shapes: those come back later as the styled layer (compose.py).
"""
import json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import lift_field as LF  # noqa: E402
GD = LF.GD; LY = LF.LY; SC = GD.SC; MM = GD.MM

STEP_MM = 1.0
BLEND_MM = 20.0        # leave-point blend, same span as compose.join's blend
MIN_RADIUS_MM = 19.05  # lift_field's brush radius: no turn tighter than the round brush


def draw(r0, L, col, crown, sd, dist_at, tr, body_y=0.0):
    """One guide from root r0 (HH), length L (HH)."""
    st = STEP_MM * MM
    q = col.surface((r0 - GD.HC)[None])[0]              # the root on the scalp
    if not np.isfinite(q).all() or np.linalg.norm(q - r0) > 5 * MM:
        q = r0.copy()
    path = [q]; s = 0.0; on = True
    behind = r0[1] > crown[1]
    while s < L - 1e-9 and len(path) < 4000:
        q = path[-1]
        n = (q - GD.HC); n /= np.linalg.norm(n)
        if on:
            away = (q - crown) if behind else np.array([sd, 0.0, 0.0])
            away = away - np.dot(away, n) * n; away /= np.linalg.norm(away) + 1e-12
            down = np.array([0, 0, -1.0]) - n * (-n[2]); down /= np.linalg.norm(down) + 1e-12
            w = np.exp(-s / (LY.SIDE_FADE_MM * MM))
            t = w * away + (1 - w) * down; t /= np.linalg.norm(t) + 1e-12
            nq = col.surface((q + t * st - GD.HC)[None])[0]
            if n[2] < LF.LEAVE_NZ:
                on = False
        else:
            # fall with gravity; where the body stops it (shoulders, back), slide down the contact slope instead of
            # being shoved sideways a step at a time (that made flat shelves on the shoulders)
            g = np.array([0, 0, -1.0]); p = q + g * st
            pp = col.push(p[None], 2 * MM)[0]
            dn = pp - p
            if np.isfinite(dn).all() and np.linalg.norm(dn) > 1e-3 * st:
                cn = dn / np.linalg.norm(dn); tg = g - np.dot(g, cn) * cn
                tg = tg / np.linalg.norm(tg) if np.linalg.norm(tg) > 1e-6 else -cn * 0 + np.array([cn[0], cn[1], 0.0])
                tg /= np.linalg.norm(tg) + 1e-12
                nq = col.push((q + tg * st)[None], 2 * MM)[0]
            else:
                nq = pp
            if np.linalg.norm(nq - q) < 0.5 * st:
                # resting on the shoulder top: the hair goes over the front or the back of the shoulder (whichever
                # side of the body's mid-plane it is on), or out over its edge, never stays put
                fb = np.array([0, np.sign(q[1] - body_y) or 1.0, 0]); ox = q - GD.HC; ox[1:] = 0; ox /= np.linalg.norm(ox) + 1e-12
                for dv in (fb, ox, -fb):
                    c2 = col.push((q + (dv + 0.3 * g) / np.linalg.norm(dv + 0.3 * g) * st)[None], 2 * MM)[0]
                    if np.isfinite(c2).all() and np.linalg.norm(c2 - q) >= 0.5 * st:
                        nq = c2; break
        if not np.isfinite(nq).all() or np.linalg.norm(nq - q) > 4 * st:      # the radius map's dropouts at the pole
            nq = q + (t if on else np.array([0, 0, -1.0])) * st
        s += np.linalg.norm(nq - q); path.append(nq)
    S = np.array(path)
    # height over the scalp while on the head (lift_field's v06 target), then held as the hair falls
    s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))]
    d0 = dist_at(S[:1])[0]
    T = LY.shell_mm(S[:, 2]) * MM
    ht = np.maximum(T - LF.BUDGET_MM_PER_MM * d0, 1.0 * MM)
    nz = (S - GD.HC)[:, 2] / np.linalg.norm(S - GD.HC, axis=1)
    k_off = int(np.argmax(nz < LF.LEAVE_NZ)) if (nz < LF.LEAVE_NZ).any() else len(S) - 1
    ht[k_off:] = ht[k_off]
    exit_deg = LF.EXIT_DEG['mid'] if r0[2] > tr - 0.1 else LF.EXIT_DEG['side']
    u = np.clip(d0 / (LF.PART_ZONE_MM * MM), 0, 1); u = u * u * (3 - 2 * u)
    h = LF.steer(s_, ht, exit_deg, LF.PART_RISE_DEG + (LF.MAX_RISE_DEG - LF.PART_RISE_DEG) * u)
    N = (S - GD.HC) / np.linalg.norm(S - GD.HC, axis=1)[:, None]
    # below the leave point the offset is horizontal (out from the body's axis), so the fall stays vertical
    Nh = N.copy(); Nh[:, 2] = 0; Nh /= np.linalg.norm(Nh, axis=1)[:, None] + 1e-12
    # blended over BLEND_MM either side of the leave point: a hard switch from the scalp normal to the horizontal
    # moved the curve by h*|N - Nh| in one step (a 150-170 degree reversal on every guide)
    u = np.clip((s_ - s_[k_off]) / (BLEND_MM * MM) + 0.5, 0, 1); wv = (u * u * (3 - 2 * u))[:, None]
    off = (1 - wv) * N + wv * Nh; off /= np.linalg.norm(off, axis=1)[:, None] + 1e-12
    return round_turns(S + off * h[:, None])


def round_turns(P):
    """Resample to even 1 mm steps and round every corner to at least the brush radius (lift_field: 19.05 mm),
    by Gaussian passes with the root pinned, until no step turns more than the radius allows."""
    st = STEP_MM * MM
    for _ in range(400):
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        n = max(int(l[-1] / st) + 1, 3); t = np.linspace(0, l[-1], n)
        P = np.stack([np.interp(t, l, P[:, c]) for c in range(3)], 1)
        e = np.diff(P, axis=0); e /= np.linalg.norm(e, axis=1)[:, None] + 1e-12
        turn = np.arccos(np.clip((e[1:] * e[:-1]).sum(1), -1, 1))
        if turn.max() <= st / (MIN_RADIUS_MM * MM):
            break
        Q = P.copy(); Q[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]; Q[-1] = P[-1]
        bad = np.zeros(len(P), bool); bad[1:-1] = turn > st / (MIN_RADIUS_MM * MM)
        bad = np.convolve(bad, np.ones(9), 'same') > 0; bad[0] = False
        P = np.where(bad[:, None], Q, P)
    return P


def main():
    import argparse
    ap = argparse.ArgumentParser(); [ap.add_argument(n) for n in ('guides', 'headmesh', 'body', 'out')]; ap.add_argument('--cache', required=True)
    a = ap.parse_args(); t0 = time.time()
    parts = SC.cached(a.cache, 'head', ['v1', os.path.getsize(a.headmesh), os.path.getmtime(a.headmesh)], lambda: GD.load_head(a.headmesh))
    V, F = parts[0][0], parts[0][1]; tr = GD.measure_head(parts[0])['trichion']
    B = np.load(a.body); bv = B['body_v'] / GD.M_PER_HH
    col = SC.cached(a.cache, 'collider', [SC.fn_key(GD.head_map), SC.fn_key(GD.body_map), SC.arr_key(parts[0][0], bv)],
                    lambda: GD.Collider(GD.head_map(parts), GD.body_map(bv)))
    Sp, sp_mm = LY.part_row(col, tr, 1)
    crown = np.array([np.interp(LY.crown_s(Sp, sp_mm), sp_mm, Sp[:, c]) for c in range(3)])
    src = LF.part_vertices(V, tr, crown)
    dist = SC.cached(a.cache, 'part_dist', [SC.fn_key(LF.mesh_geodesic), SC.fn_key(LF.part_vertices), SC.arr_key(V, src)],
                     lambda: LF.mesh_geodesic(V, F, src))
    body_y = float(np.median(bv[:, 1]))   # the body's mid-plane (front/back split over the shoulder)
    tree = cKDTree(V); dist_at = lambda P: dist[tree.query(P)[1]]
    d = dict(np.load(a.guides)); G = d['guides'] / GD.M_PER_HH; R = d['roots'] / GD.M_PER_HH
    import inspect
    key = [SC.src_key(inspect.getsource(sys.modules[__name__])), SC.src_key(inspect.getsource(LF)), SC.src_key(inspect.getsource(LY)),
           SC.arr_key(np.nan_to_num(G))]   # lift_field's and layers' constants are inputs too

    def build():
        out = {}
        for i in range(len(G)):
            if d['part'][i] != 1:
                continue
            g = G[i][~np.isnan(G[i][:, 0])]
            L = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
            out[i] = draw(R[i], L, col, crown, d['side'][i], dist_at, tr, body_y)
        return out
    S = SC.cached(a.cache, 'smooth', key, build)
    m = max(len(c) for c in S.values()); A = np.full((len(G), m, 3), np.nan)
    for i in range(len(G)):
        c = S[i] if i in S else G[i][~np.isnan(G[i][:, 0])]
        A[i, :len(c)] = c
    d['guides'] = A * GD.M_PER_HH
    os.makedirs(a.out, exist_ok=True); np.savez_compressed(os.path.join(a.out, 'guides.npz'), **d)
    print(json.dumps(dict(guides=len(S), seconds=round(time.time() - t0, 1))))


if __name__ == '__main__':
    main()
