"""The creator's sliders as blend shapes on the new head topology, and each slider's safe limits (John 2026-12-12:
"retopology, clean up all the garbage, set the proper limits of the warps so you never break the mesh").

Each slider becomes a morph target on one base mesh, the way MakeHuman builds its modifiers (makehumancommunity,
apps/humanmodifier.py: a slider value blends between a "decr" and an "incr" target added to the base mesh). Here the
targets are sampled from the creator itself: the head's points at the slider's minimum, lower middle, reference,
upper middle and maximum, with every other slider at the Warden's default (/tmp/mo and /tmp/sw sample sets, written by
the sweep driver). The reference is the Warden's own value nudged off default, so that every sample comes from the
same procedural deformation; the delta at value v is state(v) - state(ref), carried onto the Warden's sculpt and so
onto the new mesh by barycentric binding (each new point lies on a triangle of the Blender skin, whose points are the
creator's head points one for one). Between samples the delta is linear, so a slider is a piecewise-linear morph
with in-between shapes, as in Maya's and Blender's in-between shape keys.

A slider's safe limit on each side is the furthest value, walking out from the reference in fine steps, at which the
morphed mesh has no triangle turned over against its rest normal, no new fold (neighbours over 120 degrees apart that
were not at rest), no triangle crushed below 20% of its rest area and no new sliver (smallest angle under 1 degree).
These are the same gauges as the slider sweep of the old head (flips, folds, crushed). Then sliders are tested
together: random sets of sliders, each at one of its safe limits.

Stages, cached on disk keyed on their inputs: bind, deltas (one per slider), limits, combos.

    python3 blender/face/blend_shapes.py --mesh subdivided.npz --skin SKIN.npz --out DIR [--quick]
"""
import argparse, base64, glob, hashlib, inspect, json, os, sys, time
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wrap_head as W      # (its closest-point code, the frame constants and the point labels)

ap = argparse.ArgumentParser()
ap.add_argument('--mesh', required=True, help='wrap_head.py subdivided.npz (V, Q, lab)')
ap.add_argument('--skin', required=True, help='skull_build skin cache')
ap.add_argument('--n-head', type=int, default=84619)
ap.add_argument('--samples', default='/tmp/mo', help='folder of the middle and reference samples (meta.json, <k>_ref.json ...)')
ap.add_argument('--ends', default='/tmp/sw', help='folder of the end samples (<k>_min.json, <k>_max.json)')
ap.add_argument('--b2page', default='/tmp/mo/b2page.npz', help='Blender to page similarity (R, s, mb, mw): page = s (V - mb) R + mw')
ap.add_argument('--out', required=True)
ap.add_argument('--cache', default=None)
ap.add_argument('--steps', type=int, default=24, help='steps per segment between samples in the limit walk')
ap.add_argument('--combos', type=int, default=300)
ap.add_argument('--quick', action='store_true', help='five sliders only')
args = ap.parse_args() if __name__ == '__main__' else None
if args:
    os.makedirs(args.out, exist_ok=True); CACHE = args.cache or os.path.join(args.out, 'cache'); os.makedirs(CACHE, exist_ok=True)
REPORT = dict(stages={})
FLIP_DOT = 0.0      # a triangle is turned over when its normal and its rest normal point apart
FOLD_DOT = -0.5     # neighbours over 120 degrees apart
CRUSH = 0.2         # area under 20% of rest
SLIVER = 1.0        # smallest angle in degrees (and under half its rest angle)
FOLD_GROW = 0.3     # a new fold must also have bent by this much (in the normals' dot) since rest, so a crease that
#                     sits at 120 degrees at rest does not count by crossing the line


def skey(*p): return hashlib.sha1(repr(p).encode()).hexdigest()[:12]
def code_key(*n): return hashlib.sha1(''.join(inspect.getsource(globals()[k]) for k in n).encode()).hexdigest()[:12]
def file_key(f): st = os.stat(f); return skey(os.path.basename(f), st.st_size, int(st.st_mtime))


def staged(name, key, fn):
    t = time.time(); f = os.path.join(CACHE, '%s_%s.npz' % (name, key)); hit = os.path.exists(f)
    if hit: r = dict(np.load(f, allow_pickle=True))
    else: r = fn(); np.savez_compressed(f, **r)
    REPORT['stages'][name] = dict(cached=hit, seconds=round(time.time() - t, 2), key=key); print('shapes: %s %s %.1f s' % (name, 'cached' if hit else 'built', time.time() - t), flush=True)
    return r


def bind(mesh, skin, n_head):
    """each new point's skin triangle (in the creator's head point numbers) and barycentric weights; a tuck point
    takes the binding of the nearest margin or seam point, so the tucks ride with the lids and lips"""
    z = np.load(mesh); V = z['V']; lab = z['lab']
    s = np.load(skin); SV = np.asarray(s['V'], float); SF = np.asarray(s['F'], np.int64); SF = SF[(SF < n_head).all(1)]
    _, _, t = W.closest_on_tris(V, SV, SF, with_tri=True); A, B, C = SV[SF[t, 0]], SV[SF[t, 1]], SV[SF[t, 2]]
    v0 = B - A; v1 = C - A; v2 = V - A; d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1); d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-18); b1 = (d11 * d20 - d01 * d21) / den; b2 = (d00 * d21 - d01 * d20) / den
    bw = np.clip(np.c_[1 - b1 - b2, b1, b2], 0, 1); bw /= bw.sum(1)[:, None]; tri = SF[t]
    tk = lab >= W.TUCK0; cr = (lab >= 1) & (lab < W.TUCK0)
    if tk.any():
        _, j = cKDTree(V[cr]).query(V[tk]); ci = np.where(cr)[0][j]; tri[tk] = tri[ci]; bw[tk] = bw[ci]
    return dict(tri=tri, bw=bw)


def load_state(path):
    o = json.load(open(path)); return np.frombuffer(base64.b64decode(o['head']), np.float32).reshape(-1, 3).astype(float)


def deltas(k, meta, B, b2p):
    """one slider's in-between targets on the new mesh: values (sorted) and deltas in Blender mm"""
    R, s = b2p['R'], float(b2p['s'])
    pts = [('min', meta['lo'], os.path.join(args.ends, k + '_min.json')), ('lo_mid', meta['lo_mid'], os.path.join(args.samples, k + '_lo_mid.json')),
           ('ref', meta['ref'], os.path.join(args.samples, k + '_ref.json')), ('hi_mid', meta['hi_mid'], os.path.join(args.samples, k + '_hi_mid.json')),
           ('max', meta['hi'], os.path.join(args.ends, k + '_max.json'))]
    pts = [p for p in pts if os.path.exists(p[2])]
    ref = load_state(os.path.join(args.samples, k + '_ref.json'))
    vals = []; D = []; warden = load_state(os.path.join(args.ends, 'warden.json'))
    for tag, v, f in sorted(pts, key=lambda p: p[1]):
        st = load_state(f)
        if np.abs(st - warden).max() < 1e-6: continue      # (a sample at the default value is the Warden's sculpt itself,
        #  not the procedural deformation the other samples come from: the creator's jump at default, left out)
        dp = st - ref; db = dp @ R.T / s      # (page units to Blender mm: page = s (V - mb) R + mw)
        D.append((db[B['tri']] * B['bw'][:, :, None]).sum(1).astype(np.float32)); vals.append(v)
    return dict(vals=np.array(vals), D=np.array(D), ref=np.float64(meta['ref']))


def shape_at(S, v):
    """the delta at slider value v, linear between the samples"""
    x = S['vals']; v = np.clip(v, x[0], x[-1]); i = int(np.clip(np.searchsorted(x, v) - 1, 0, len(x) - 2)); t = (v - x[i]) / max(x[i + 1] - x[i], 1e-12)
    return (1 - t) * S['D'][i] + t * S['D'][i + 1]


def beauty(V, Q):
    """each quad split along the diagonal that gives the larger smallest angle, as Blender's Beauty triangulation"""
    def mn(T):
        e = [V[T[:, (i + 1) % 3]] - V[T[:, i]] for i in range(3)]; L = [np.linalg.norm(x, axis=1) for x in e]; out = None
        for i in range(3):
            c = (-e[(i + 2) % 3] * e[i]).sum(1) / np.maximum(L[(i + 2) % 3] * L[i], 1e-12); a = np.degrees(np.arccos(np.clip(c, -1, 1))); out = a if out is None else np.minimum(out, a)
        return out
    a1, a2 = Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]; b1, b2 = Q[:, [0, 1, 3]], Q[:, [1, 2, 3]]
    useb = np.minimum(mn(b1), mn(b2)) > np.minimum(mn(a1), mn(a2))
    return np.r_[np.where(useb[:, None], b1, a1), np.where(useb[:, None], b2, a2)]


class Gauge:
    """the mesh gauges against rest, on the skin triangles (the tucks are hidden and ride along)"""
    def __init__(self, V0, Q, lab, Tr=np.zeros((0, 3), np.int64)):
        F = np.r_[beauty(V0, Q), Tr]; self.F = F[(lab[F] < W.TUCK0).all(1)]; self.n0, self.a0 = self.tri(V0); self.m0 = self.minang(V0)
        ok = (self.a0 >= 1e-3) & (self.m0 >= SLIVER); self.n_skipped = int((~ok).sum())      # (triangles with no area at rest
        self.F = self.F[ok]; self.n0, self.a0, self.m0 = self.n0[ok], self.a0[ok], self.m0[ok]  #  have no normal to turn over)
        E = {}; P = []
        for t, f in enumerate(self.F):
            for k in range(3):
                e = (min(f[k], f[(k + 1) % 3]), max(f[k], f[(k + 1) % 3]))
                if e in E: P.append((E[e], t))
                else: E[e] = t
        self.P = np.array(P); self.d0 = (self.n0[self.P[:, 0]] * self.n0[self.P[:, 1]]).sum(1); self.fold0 = self.d0 < FOLD_DOT
    def tri(self, V):
        n = np.cross(V[self.F[:, 1]] - V[self.F[:, 0]], V[self.F[:, 2]] - V[self.F[:, 0]]); a = np.linalg.norm(n, axis=1); return n / np.maximum(a, 1e-12)[:, None], 0.5 * a
    def minang(self, V):
        e = [V[self.F[:, (i + 1) % 3]] - V[self.F[:, i]] for i in range(3)]; L = [np.linalg.norm(x, axis=1) for x in e]; out = None
        for i in range(3):
            c = (-e[(i + 2) % 3] * e[i]).sum(1) / np.maximum(L[(i + 2) % 3] * L[i], 1e-12); a = np.degrees(np.arccos(np.clip(c, -1, 1))); out = a if out is None else np.minimum(out, a)
        return out
    def __call__(self, V):
        n, a = self.tri(V); m = self.minang(V)
        d = (n[self.P[:, 0]] * n[self.P[:, 1]]).sum(1)
        flips = int(((n * self.n0).sum(1) < FLIP_DOT).sum()); folds = int(((d < FOLD_DOT) & ~self.fold0 & (self.d0 - d > FOLD_GROW)).sum())
        crush = int(((a / np.maximum(self.a0, 1e-12) < CRUSH) & (self.a0 > 1e-6)).sum()); sliv = int(((m < SLIVER) & (m < 0.5 * self.m0)).sum())
        return dict(flips=flips, folds=folds, crushed=crush, slivers=sliv)


def bad(g): return g['flips'] + g['folds'] + g['crushed'] + g['slivers'] > 0


def limits(shapes, V0, G, steps):
    """each slider's safe range: walk out from the reference both ways; stop at the first value that breaks"""
    out = {}
    for k, S in shapes.items():
        x = S['vals']; ref = float(S['ref'])
        if len(x) < 2:      # (a slider that moves no head point, such as the gaze: no shape, its whole range is safe)
            out[k] = dict(ref=ref, lo=None, hi=None, safe_lo=None, safe_hi=None, safe_lo_breaks=None, safe_hi_breaks=None, no_shape=True); continue
        row = dict(ref=ref, lo=float(x[0]), hi=float(x[-1]))
        for side, end in (('safe_lo', x[0]), ('safe_hi', x[-1])):
            grid = np.unique(np.r_[[ref], [v for v in x if (v - ref) * (end - ref) > 0], end])
            fine = []
            for a, b in zip(grid[:-1], grid[1:]) if end > ref else zip(grid[::-1][:-1], grid[::-1][1:]):
                fine += list(np.linspace(a, b, steps + 1)[1:])
            safe = ref; first = None
            for v in fine:
                g = G(V0 + shape_at(S, v))
                if bad(g): first = dict(value=float(v), **g); break
                safe = float(v)
            row[side] = safe; row[side + '_breaks'] = first
        out[k] = row; print('shapes: limit %-11s creator %7.3f..%-7.3f safe %7.3f..%-7.3f %s' % (k, row['lo'], row['hi'], row['safe_lo'], row['safe_hi'],
              '' if not (row['safe_lo_breaks'] or row['safe_hi_breaks']) else 'breaks ' + json.dumps({s: row[s + '_breaks'] for s in ('safe_lo', 'safe_hi') if row[s + '_breaks']})), flush=True)
    return dict(table=np.array(json.dumps(out)))


def combos(shapes, lim, V0, G, n, seed=0):
    """sliders together: n random sets of 3 to 12 sliders, each at one of its safe limits"""
    rng = np.random.default_rng(seed); keys = list(shapes); fails = []
    for i in range(n):
        keys = [k for k in keys if not lim[k].get('no_shape')]
        ks = rng.choice(keys, size=rng.integers(3, min(12, len(keys)) + 1), replace=False); pick = {}; D = np.zeros_like(V0)
        for k in ks:
            v = lim[k]['safe_lo'] if rng.random() < 0.5 else lim[k]['safe_hi']; pick[k] = float(v); D += shape_at(shapes[k], v)
        g = G(V0 + D)
        if bad(g): fails.append(dict(sliders=pick, **g))
    print('shapes: combos %d tried, %d break' % (n, len(fails)), flush=True)
    return dict(fails=np.array(json.dumps(fails)), n=np.int64(n))


def main():
    meta = {m['k']: m for m in json.load(open(os.path.join(args.samples, 'meta.json')))}
    keys = list(meta)[:5] if args.quick else list(meta)
    z = np.load(args.mesh); V0 = z['V']; Q = z['Q']; lab = z['lab']; Tr = z['Tr'] if 'Tr' in z else np.zeros((0, 3), np.int64)
    kB = skey(file_key(args.mesh), file_key(args.skin), args.n_head, code_key('bind'))
    B = staged('bind', kB, lambda: bind(args.mesh, args.skin, args.n_head))
    b2p = dict(np.load(args.b2page)); shapes = {}
    for k in keys:
        fs = sorted(glob.glob(os.path.join(args.samples, k + '_*.json')) + glob.glob(os.path.join(args.ends, k + '_m[ai][xn].json')))
        shapes[k] = staged('deltas_' + k, skey(kB, [file_key(f) for f in fs], meta[k], file_key(args.b2page), code_key('deltas', 'load_state')), lambda: deltas(k, meta[k], B, b2p))
    G = Gauge(V0, Q, lab, Tr); REPORT['rest'] = G(V0); REPORT['rest_triangles_without_area'] = G.n_skipped
    kL = skey(kB, sorted(REPORT['stages'][s]['key'] for s in REPORT['stages'] if s.startswith('deltas_')), args.steps, FLIP_DOT, FOLD_DOT, CRUSH, SLIVER, code_key('limits', 'shape_at', 'bad', 'Gauge', 'beauty'), FOLD_GROW)
    Lm = staged('limits', kL, lambda: limits(shapes, V0, G, args.steps)); lim = json.loads(str(Lm['table']))
    Cb = staged('combos', skey(kL, args.combos, code_key('combos')), lambda: combos(shapes, lim, V0, G, args.combos))
    REPORT['limits'] = lim; REPORT['combo_fails'] = json.loads(str(Cb['fails'])); REPORT['combos'] = int(Cb['n'])
    json.dump(REPORT, open(os.path.join(args.out, 'report.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(args.out, 'shapes.npz'), V0=V0, Q=Q, Tr=Tr, lab=lab, keys=np.array(keys),
                        **{'vals_' + k: shapes[k]['vals'] for k in keys}, **{'D_' + k: shapes[k]['D'] for k in keys})
    print('shapes: rest gauges', REPORT['rest'], 'combo fails', len(REPORT['combo_fails']), flush=True)


if __name__ == '__main__': main()
