"""v05: the mass from the flow field, the styled pieces as their own layer on top (John chose this after v03/v04).

    python3 blender/hair/curtain/volume/compose.py STYLED.npz FIELD.npz HEADMESH BODY.npz OUT_DIR --cache DIR

STYLED.npz: the guides with the approved shapes (v02: h83's flicks, inward ends and tiers, the v02 lift).
FIELD.npz: the same guides traced through the flow field (v03, flow_field.py).

1. Which guides are styled pieces. A guide is a styled piece where its approved shape runs against the field's
   direction by more than STYLED_DEG over at least STYLED_RUN_MM of its length. The angle is Luo, Li and
   Rusinkiewicz 2013's compatibility test (directions agree when |t . o| > 0.9, 26 deg). SOURCED; the run length is
   two of the field's smoothing lengths (a difference the field could not keep, so a shape). EXPERIMENTAL.
   (Compared by position instead, 917 of 1460 guides were 'styled': a streamline drifts from its guide by the sum of
   small differences, 26 mm median at the tip, without any one place being a styled shape.)
   Every other guide takes its streamline (the mass).
2. The styled pieces keep their approved shapes and form their own layer (Yuksel 2009: separate strand groups from
   one volume; Blender's Interpolate Curves group IDs; the SideFX groom workflow's separate guide groups). Written
   as `layer` (0 mass, 1 styled) for build.py, which grows each child only from guides of its own layer.
3. A styled piece follows its streamline (the mass's flow) until the place where its approved shape leaves the flow,
   then hands over to that shape over BLEND_MM, the offset fading so the approved end (flick, inward turn, tier) is
   where John approved it. On the head every guide is the field's, so the head has no ridges; the pieces differ only
   where they really do. (A first try lifted whole styled pieces over the mass on the head: 32 mm median, which
   would blow the hair up. Dropped.)
"""
import json, os, sys, time, inspect
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import lift_field as LF  # noqa: E402
import flow_field as FF  # noqa: E402
GD = LF.GD; SC = GD.SC; MM = GD.MM

SKIP_ROOT_MM, BLEND_MM = 35.0, 20.0           # EXPERIMENTAL: the root lift (15 mm kept + a 19 mm brush turn); the hand-over
STYLED_DEG, STYLED_RUN_MM = float(np.degrees(np.arccos(0.9))), 2 * FF.SMOOTH_MM


def deviation(a, b):
    """Max distance between two polylines compared at the same arc length (mm)."""
    sa = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    sb = np.r_[0, np.cumsum(np.linalg.norm(np.diff(b, axis=0), axis=1))]
    s = np.linspace(0, min(sa[-1], sb[-1]), 200)
    A = np.c_[[np.interp(s, sa, a[:, c]) for c in range(3)]].T; B = np.c_[[np.interp(s, sb, b[:, c]) for c in range(3)]].T
    return float(np.linalg.norm(A - B, axis=1).max() * 219)


def against_field(g, F, grid):
    """The longest run (mm) of g whose tangent differs from the field's direction by more than STYLED_DEG."""
    g = GD.resample(g, 1 * MM)
    t = np.gradient(g, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
    lo, h, n = grid
    idx, w = FF.trilinear(lo, h, n, g)
    v = (F[idx] * w[..., None]).sum(1); m = np.linalg.norm(v, axis=1)
    c = np.einsum('ij,ij->i', t, v) / np.maximum(m, 1e-9)
    bad = (m > 0.05) & (c < np.cos(np.radians(STYLED_DEG)))
    bad[:int(SKIP_ROOT_MM)] = False            # the root's lift: a 5 mm grid cannot hold a 19 mm brush turn
    run = 0
    for k, b in enumerate(bad):
        run = run + 1 if b else 0
        if run >= STYLED_RUN_MM:
            return float(k - run + 1)             # where the styled shape leaves the flow (mm from the root)
    return -1.0


def compose(GS, GF, part, side, V, NV, fields, grid):
    tree = cKDTree(V)
    n = len(GS); layer = np.zeros(n, int); dev = np.zeros(n)
    long_ = np.where(part == 1)[0]
    for i in long_:
        a = GS[i][~np.isnan(GS[i][:, 0])]
        dev[i] = against_field(a, fields[side[i]], grid)
        layer[i] = int(dev[i] >= 0)
    out = GF.copy()
    for i in long_:
        if layer[i]:
            g = join(GF[i][~np.isnan(GF[i][:, 0])], GS[i][~np.isnan(GS[i][:, 0])], dev[i] * MM)
            out[i] = np.nan; out[i, :min(len(g), out.shape[1])] = g[:out.shape[1]]
    return out, layer, dict(styled=int(layer.sum()), mass=int(((part == 1) & (layer == 0)).sum()),
                            leaves_mm_p10_50_90=[round(float(np.percentile(dev[long_][layer[long_] == 1], q)), 0) for q in (10, 50, 90)])


def join(f, g, s_dep):
    """The field's streamline f until the styled shape g leaves the flow at s_dep, then g, offset onto f there with the
    offset fading over BLEND_MM (so g's end, the approved flick or inward turn, is where it was)."""
    f = GD.resample(f, 1 * MM); g = GD.resample(g, 1 * MM)
    k0 = max(int(s_dep / MM - BLEND_MM), 2); k0 = min(k0, len(f) - 1, len(g) - 1)
    off = f[k0] - g[k0]
    u = np.clip(np.arange(len(g) - k0) / BLEND_MM, 0, 1); u = u * u * (3 - 2 * u)
    tail = g[k0:] + off[None] * (1 - u)[:, None]
    out = np.r_[f[:k0], tail]
    n_old = len(g)
    L = np.linalg.norm(np.diff(out, axis=0), axis=1).sum()
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(); [ap.add_argument(n) for n in ('styled', 'field', 'headmesh', 'body', 'out')]; ap.add_argument('--cache', required=True)
    a = ap.parse_args(); t0 = time.time()
    parts = SC.cached(a.cache, 'head', ['v1', os.path.getsize(a.headmesh), os.path.getmtime(a.headmesh)], lambda: GD.load_head(a.headmesh))
    V, F = parts[0][0], parts[0][1]; NV = LF.vertex_normals(V, F)
    ds = dict(np.load(a.styled)); df = dict(np.load(a.field))
    GS = ds['guides'] / GD.M_PER_HH; GF = df['guides'] / GD.M_PER_HH
    m = max(GS.shape[1], GF.shape[1])
    pad = lambda G: np.concatenate([G, np.full((len(G), m - G.shape[1], 3), np.nan)], 1) if G.shape[1] < m else G
    GS, GF = pad(GS), pad(GF)
    # the field each guide is judged against: flow_field's, solved per side from the styled guides (cached)
    col = SC.cached(a.cache, 'collider', [SC.fn_key(GD.head_map), SC.fn_key(GD.body_map), SC.arr_key(parts[0][0], np.load(a.body)['body_v'] / GD.M_PER_HH)],
                    lambda: GD.Collider(GD.head_map(parts), GD.body_map(np.load(a.body)['body_v'] / GD.M_PER_HH)))
    curves = {i: GS[i][~np.isnan(GS[i][:, 0])] for i in range(len(GS)) if ds['part'][i] == 1}
    grid = FF.grid_for(np.concatenate(list(curves.values())))
    fields = {}
    for sd in (-1, 1):
        cs = [c for i, c in curves.items() if ds['side'][i] == sd]
        fields[sd] = SC.cached(a.cache, 'cfield%+d' % sd, [SC.fn_key(FF.solve_field), SC.arr_key(*cs), SC.arr_key(*grid[:2], grid[2])],
                               lambda: FF.solve_field(cs, grid, col))[0]
    key = [SC.src_key(inspect.getsource(sys.modules[__name__])), SC.arr_key(np.nan_to_num(GS), np.nan_to_num(GF), fields[-1], fields[1])]
    out, layer, info = SC.cached(a.cache, 'compose', key, lambda: compose(GS, GF, ds['part'], ds['side'], V, NV, fields, grid))
    ds['guides'] = out * GD.M_PER_HH; ds['layer'] = layer
    os.makedirs(a.out, exist_ok=True)
    np.savez_compressed(os.path.join(a.out, 'guides.npz'), **ds)
    info['seconds'] = round(time.time() - t0, 1)
    json.dump(info, open(os.path.join(a.out, 'compose.json'), 'w'), indent=1); print(json.dumps(info))


if __name__ == '__main__':
    main()
