"""Hand declump of the cohesion solve in Blender (John 2026-12-18: "Too much cohesion declump by hand and see what
happens", then "Use blender").

    python3 tools/hair/curly_roots/blender_declump.py HEAD FIBRES.npz DIR --out OUT [--declump 0,0.5,1] [--ref CHILDREN.npz --ref-label TEXT] [--finish soft_blunt] [--mirror +1|-1]
    python3 tools/hair/curly_roots/blender_declump.py HEAD FIBRES.npz DIR --prep      # stage 1 only (no Blender needed)

The drawn hair is grown from the solved rods (FIBRES: curtain.py's fibres.npz, the cohesion solve after the cut) with
Blender's own hair node assets, in the settings the tail thread measured (docs/hair/blender-hair-tools.md,
docs/hair/low-ponytail.md "Blender interpolation"): Interpolate Curves at Max Neighbors 2, the two Clump Hair Curves
passes (12 mm at factor 0.35, 4.5 mm at 0.45, Preserve Length off), Hair Curves Noise 0.25 mm at scale 18. A second
build with the same roots, seeds and noise but no clumps is blended in by hand, per point, by the declump factor D:
P = (1 - D) clumped + D unclumped. That is the clump strength map of XGen (Autodesk Maya help, XGen Clumping modifier:
Clump mask and Clump Scale) set to one value over the head, and the same blend lpb_blender_render.py uses for its
SIDE_DECLUMP. D = 0 is Blender's full clumping, D = 1 none.

Stages, each cached on its own inputs:
  1. prep   (numpy, here or on the queue): guides (the rods without their nan tails), each rod's part side (0 behind the
            part, 1 and 2 either side: no child blends hair from both sides, docs/hair/curtain-bangs-lessons.md), and the
            children's roots drawn by the scalp's density times area (blender_render.scalp_children's sampling, which
            closed the bare crown).                                            key: head, fibres, N, seed
  2. build  (Blender): the clumped and the unclumped hair.                     key: stage 1, node settings, this file
  3. blend  (numpy): one children file per D, with the curtain's bang taper and the eye cut applied as in
            scalp_children, resampled to blender_render.NODES.                 key: stage 2, D
  4. render (blender_render.py: clay, Cycles; it caches each view).
"""
import hashlib, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..')); sys.path.insert(0, os.path.join(HERE, '..', 'root_patterns'))
M = 0.219                   # metres per HH
MM = 1 / 219.0
N_CHILDREN = 60000          # as the Python children (blender_render --prep), so the coverage compares one to one
NB = 2                      # Interpolate Curves Max Neighbors: keeps the field at 2 to 8 (docs/hair/low-ponytail.md)
CLUMPS = [(0.35, 0.5, 12.0), (0.45, 0.6, 4.5)]   # (Factor, Shape, Guide Distance mm): the tail thread's measured pair
NOISE_MM, NOISE_SCALE = 0.25, 18.0               # Hair Curves Noise: the band's accepted 0.25 mm at scale 18
# The soft-blunt finish (--finish soft_blunt; John 2026-12-19 on #570's collarbone close-up, "what finish do these sharp
# ends demand", then "yes"). The ends read as over-thinned: each lock narrows to a needle. A soft blunt perimeter is cut
# blunt, then point-cut shallowly into the line with the shears held vertical, so the edge stays full but soft (Behind
# the Chair, "Point cutting ... for perimeters of all lengths"; Sam Villa in Estetica, point cutting), and a bevel is
# styled by bending the last of the length under (Brit + Co, stopping a lob from flipping out). Here:
SB_FADE_MM = 30.0        # EXPERIMENTAL: the clumps fade out over the last 30 mm, so a lock keeps its width to the end
SB_JITTER_MM = 4.0       # SOURCED (a shallow point cut 3 to 5 mm deep): the ends of one lock spread over 4 mm, not 10%
SB_TIP = '4,0.5'         # SOURCED (the same 3 to 5 mm): the render's tip thins over 4 mm to half, not 15 mm to a quarter
SB_BEND_MM = 12.0        # STYLE (a bevel bends the last 10 to 15 mm under): the bend's length ...
SB_IN_MM = 5.0           # EXPERIMENTAL: ... and how far in toward the neck it brings the tip
# Teased ends (--finish tease; John 2026-12-19 on #572's collarbone close-up: "tease these ends together more"). The
# ends there part into single hairs that fan out. A stylist groups ends into pieces by working a paste or pomade
# through the last few centimetres only (piecey or "defined" ends), not by clumping the whole length (John found the
# whole-length cohesion too much, #563). Here the declump factor falls from D to TEASE_D over the last TEASE_MM, so the
# children run back into Blender's own clumps (12 mm and 4.5 mm) only at the ends.
TEASE_MM = 40.0          # EXPERIMENTAL: the last 40 mm (about the 'last few centimetres' a product is worked through)
TEASE_D = 0.1            # EXPERIMENTAL: the clumps at 90% at the very tip
# ... and John's next word, "they want to be a needle": each lock closes to a point. Over the last TEASE_MM every child
# of a lock (its nearest rod of its own side) moves toward the lock's mean tip, TEASE_GATHER of the way at the tip,
# eased in, so the lock narrows like a twisted or waxed point (Plante 2001 / Choe & Ko 2005: a wisp's strands follow
# its master strand; here only at the end).
TEASE_GATHER = 0.85      # EXPERIMENTAL
MIRROR_X_MM = 25.0       # TOOL: the mirror leaves the hair within 25 mm of the midline (the part, the crown) as it is
SB_BELOW_MM = -40.0      # TOOL: only ends below the jaw get the bevel bend (not the bangs, nor hair still on the head)


def _h(*parts):
    m = hashlib.md5()
    for p in parts:
        m.update(p if isinstance(p, bytes) else repr(p).encode())
    return m.hexdigest()[:12]


def prep(head, fibres, D):
    key = _h(open(head, 'rb').read(), open(fibres, 'rb').read(), N_CHILDREN, 5, 'prep2')
    out = os.path.join(D, 'prep-%s.npz' % key)
    if os.path.exists(out):
        return out, 'cached'
    t = time.time()
    import scalp_field as SF, study as RP
    F = np.load(fibres); X = F['paths'].astype(float)
    ok = ~np.isnan(X[..., 0]); n = ok.sum(1)
    G = np.concatenate([X[g, :n[g]] for g in range(len(X))])
    side = lambda Q: (lambda x, y: np.where(y < RP.PART_END_Y, np.where(x >= 0, 1, 2), 0))(*RP.chart(Q))
    S = SF.build(SF.Surface(SF.load_head(head)))
    rng = np.random.default_rng(5)
    p = S['density'] * SF.point_area(S); p = p / p.sum()
    root = S['P'][rng.choice(len(p), size=N_CHILDREN, p=p)] + (rng.random((N_CHILDREN, 3)) - 0.5) * 0.004
    import curtain as CT
    ez = CT.eye_zone(S['landmarks'])
    np.savez_compressed(out, X=G, n=n, glab=side(X[:, 0]), root=root, clab=side(root), bang=F['bang'],
                        hairs=F['hairs'], eye=np.array([ez['x'], ez['z_hi'], ez['z_lo'], ez['y']]))
    return out, round(time.time() - t, 1)


def build(pfile, D):
    key = _h(open(pfile, 'rb').read(), NB, CLUMPS, NOISE_MM, NOISE_SCALE, open(__file__, 'rb').read().split(b'# -- build --')[1].split(b'# -- end build --')[0])
    out = os.path.join(D, 'build-%s.npz' % key)
    if os.path.exists(out):
        return out, 'cached'
    t = time.time()
    # -- build --
    import bpy
    Z = np.load(pfile); res = {}
    for name, clumped in (('clump', True), ('free', False)):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        cu = bpy.data.hair_curves.new('guides'); cu.add_curves(list(map(int, Z['n'])))
        cu.attributes['position'].data.foreach_set('vector', (Z['X'] * M).astype(np.float32).ravel())
        cu.attributes.new('grp', 'INT', 'CURVE').data.foreach_set('value', Z['glab'].astype(np.int32))
        ob = bpy.data.objects.new('guides', cu); bpy.context.scene.collection.objects.link(ob)
        me = bpy.data.meshes.new('pts'); me.vertices.add(len(Z['root']))
        me.vertices.foreach_set('co', (Z['root'] * M).astype(np.float32).ravel())
        me.attributes.new('grp', 'INT', 'POINT').data.foreach_set('value', Z['clab'].astype(np.int32))
        po = bpy.data.objects.new('pts', me); bpy.context.scene.collection.objects.link(po)
        t_ = bpy.data.node_groups.new('ip', 'GeometryNodeTree')
        t_.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
        t_.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
        N = t_.nodes; L = t_.links; gin = N.new('NodeGroupInput'); gout = N.new('NodeGroupOutput')
        oi = N.new('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = po; oi.transform_space = 'RELATIVE'
        m2p = N.new('GeometryNodeMeshToPoints'); L.new(oi.outputs['Geometry'], m2p.inputs['Mesh'])
        ga = N.new('GeometryNodeInputNamedAttribute'); ga.data_type = 'INT'; ga.inputs['Name'].default_value = 'grp'
        ic = N.new('GeometryNodeInterpolateCurves')
        L.new(gin.outputs[0], ic.inputs['Guide Curves']); L.new(m2p.outputs['Points'], ic.inputs['Points'])
        L.new(ga.outputs['Attribute'], ic.inputs['Guide Group ID']); L.new(ga.outputs['Attribute'], ic.inputs['Point Group ID'])
        ic.inputs['Max Neighbors'].default_value = NB
        prev = ic.outputs['Curves']
        lib = os.path.join(bpy.utils.system_resource('DATAFILES'), 'assets', 'nodes', 'procedural_hair_node_assets.blend')
        want = ['Clump Hair Curves', 'Hair Curves Noise']
        with bpy.data.libraries.load(lib) as (src, dst):
            dst.node_groups = [x for x in src.node_groups if x in want]
        steps = [('Clump Hair Curves', {'Factor': f, 'Shape': s, 'Guide Distance': d * 0.001, 'Existing Guide Map': False,
                                        'Preserve Length': False}) for f, s, d in CLUMPS] if clumped else []
        steps.append(('Hair Curves Noise', {'Distance': NOISE_MM * 0.001, 'Scale': NOISE_SCALE, 'Seed': 2, 'Preserve Length': False}))
        for gname, vals in steps:
            nd = N.new('GeometryNodeGroup'); nd.node_tree = bpy.data.node_groups[gname]
            for k, v in vals.items():
                if k in nd.inputs:
                    nd.inputs[k].default_value = v
            L.new(prev, nd.inputs[0]); prev = nd.outputs[0]
        L.new(prev, gout.inputs[0])
        ob.modifiers.new('ip', 'NODES').node_group = t_
        ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        P = np.zeros(len(ev.points) * 3, np.float32); ev.attributes['position'].data.foreach_get('vector', P)
        res[name] = P.reshape(-1, 3) / M
        res['n_' + name] = np.array([c.points_length for c in ev.curves])
        print(name, len(res['n_' + name]), 'curves', len(P) // 3, 'points', flush=True)
    assert np.array_equal(res['n_clump'], res['n_free']), 'the two builds must share their topology to blend'
    np.savez_compressed(out, clump=res['clump'].astype(np.float32), free=res['free'].astype(np.float32), n=res['n_clump'])
    # -- end build --
    return out, round(time.time() - t, 1)


def blend(head, pfile, bfile, d, D, finish=None):
    sb = finish == 'soft_blunt'; te = finish == 'tease'
    out = os.path.join(D, 'children-%s-dc%.2f%s.npz' % (_h(open(bfile, 'rb').read(), 'blend1',
                       (SB_FADE_MM, SB_JITTER_MM, SB_BEND_MM, SB_IN_MM, SB_BELOW_MM) if sb else (),
                       (TEASE_MM, TEASE_D, TEASE_GATHER) if te else ())[:8], d, '-sb' if sb else ('-tease' if te else '')))
    if os.path.exists(out):
        return out, 'cached'
    t = time.time()
    import blender_render as BR
    Z = np.load(pfile); B = np.load(bfile); n = B['n']; st = np.r_[0, np.cumsum(n)]
    Bc, Bf = B['clump'].astype(float), B['free'].astype(float)
    Pall = (1 - d) * Bc + d * Bf
    root = Z['root']; nc = len(n)
    # each child's nearest rod of its own side carries the bang weight (the taper, as scalp_children does)
    from scipy.spatial import cKDTree
    R0 = Z['X'][np.r_[0, np.cumsum(Z['n'])[:-1]]]; near = np.zeros(nc, int)
    for g in np.unique(Z['clab']):
        gi = np.where(Z['glab'] == g)[0]; ci = np.where(Z['clab'] == g)[0]
        if len(gi) and len(ci):
            near[ci] = gi[cKDTree(R0[gi]).query(root[ci])[1]]
    rng = np.random.default_rng(5)
    bw = Z['bang'][near].astype(float)
    frac = (0.9 + 0.1 * rng.random(nc)) * (1 - bw * BR.BANG_TAPER * rng.random(nc) ** 1.5)
    jit = rng.random(nc)
    ex, zhi, zlo, ey = Z['eye']
    P = np.zeros((nc, BR.NODES, 3), np.float32)
    for i in range(nc):
        q = Pall[st[i]:st[i + 1]]
        if sb:
            Ls0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))] / MM
            u = np.clip((Ls0 - (Ls0[-1] - SB_FADE_MM)) / SB_FADE_MM, 0, 1); u = u * u * (3 - 2 * u)
            wf = d + (1 - d) * u                                   # the declump rises to 1 over the last SB_FADE_MM
            q = (1 - wf)[:, None] * Bc[st[i]:st[i + 1]] + wf[:, None] * Bf[st[i]:st[i + 1]]
        if te:
            Ls0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))] / MM
            u = np.clip((Ls0 - (Ls0[-1] - TEASE_MM)) / TEASE_MM, 0, 1); u = u * u * (3 - 2 * u)
            wf = d + (TEASE_D - d) * u                            # the declump falls to TEASE_D over the last TEASE_MM
            q = (1 - wf)[:, None] * Bc[st[i]:st[i + 1]] + wf[:, None] * Bf[st[i]:st[i + 1]]
        ins = (np.abs(q[:, 0]) < ex) & (q[:, 2] < zhi) & (q[:, 2] > zlo) & (q[:, 1] < ey)
        ins[:3] = False
        Ls = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        end = Ls[-1] * frac[i]
        if sb and bw[i] == 0:
            end = Ls[-1] - SB_JITTER_MM * MM * jit[i]
        if ins.any():
            end = min(end, Ls[max(1, int(np.argmax(ins)) - 1)])
        tt = np.linspace(0, max(end, 1e-6), BR.NODES)
        P[i] = np.stack([np.interp(tt, Ls, q[:, k]) for k in range(3)], 1)
        if sb and bw[i] == 0 and P[i, -1, 2] / MM < SB_BELOW_MM:
            # the bevel: the last SB_BEND_MM bend in toward the neck's axis (x 0, y of the neck), the bend growing as
            # the square of the distance into it, so the tip turns under and the length above is untouched
            s_ = (end - tt) / MM; b = np.clip(1 - s_ / SB_BEND_MM, 0, 1) ** 2
            h = -P[i, -1, :2].astype(float); h[1] += float(np.median(root[:, 1]))   # toward (0, neck y)
            h /= max(np.linalg.norm(h), 1e-9)
            P[i, :, :2] += (SB_IN_MM * MM * b)[:, None] * h[None]
    if te:
        hang = (bw == 0) & (P[:, -1, 2] / MM < SB_BELOW_MM)
        cnt = np.bincount(near[hang], minlength=len(R0)).astype(float)
        ctip = np.stack([np.bincount(near[hang], P[hang, -1, k], minlength=len(R0)) for k in range(3)], 1) / np.maximum(cnt, 1)[:, None]
        seg = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1) / MM          # each child's length, mm
        back = (BR.NODES - 1 - np.arange(BR.NODES))[None] * (seg / (BR.NODES - 1))[:, None]
        u = np.clip(1 - back / TEASE_MM, 0, 1); u = u * u * (3 - 2 * u)
        ok = hang & (cnt[near] >= 3)
        P[ok] += (TEASE_GATHER * u[ok])[:, :, None] * (ctip[near[ok]] - P[ok, -1])[:, None, :]
        print('tease: %d hanging children drawn to their lock\'s tip' % ok.sum(), flush=True)
    Rr = np.full(nc, BR.HAIR_R_M * float(Z['hairs'].sum()) / nc, np.float32)
    np.savez_compressed(out, P=P, R=Rr)
    # the spread of a rod's children at the tips (the number the cohesion round used: 14.9 mm without, 12.9 with)
    tip = P[:, -1]; sp = [np.linalg.norm(tip[near == g] - tip[near == g].mean(0), axis=1).mean() / MM
                          for g in np.unique(near) if (near == g).sum() >= 8]
    print('declump %.2f: children per rod at the tips spread %.1f mm (mean distance to their centre)' % (d, float(np.mean(sp))), flush=True)
    return out, round(time.time() - t, 1)


def mirror(cfile, pfile, src, D):
    """The side John chose, mirrored (John 2026-12-19 on #570's front view: "try to mirror this finish", "grown bevel",
    "right picture side", i.e. +x). The hanging hair of side `src` (children rooted more than MIRROR_X_MM off the midline,
    ending below the jaw, outside the bangs) is copied to the other side with x -> -x, and the other side's hanging hair
    is dropped, as the low ponytail mirrored its long locks (lpb_blender_render.py, lock_mirror). The head and body are
    near symmetric, so a mirrored root stays on the scalp; the bangs and the part keep their own sides."""
    out = cfile.replace('.npz', '-mirror%+d.npz' % src)
    if os.path.exists(out):
        return out, 'cached'
    t0 = time.time()
    C = np.load(cfile); P, R = C['P'].copy(), C['R']
    Z = np.load(pfile); from scipy.spatial import cKDTree
    R0 = Z['X'][np.r_[0, np.cumsum(Z['n'])[:-1]]]
    bang = Z['bang'][cKDTree(R0).query(P[:, 0])[1]] > 0
    hang = (np.abs(P[:, 0, 0]) / MM > MIRROR_X_MM) & (P[:, -1, 2] / MM < SB_BELOW_MM) & ~bang
    take = hang & (np.sign(P[:, 0, 0]) == src); drop = hang & (np.sign(P[:, 0, 0]) == -src)
    Q = P[take].copy(); Q[..., 0] *= -1
    P2 = np.concatenate([P[~drop], Q]); R2 = np.r_[R[~drop], R[take]]
    np.savez_compressed(out, P=P2, R=R2)
    print('mirror: %d children of side %+d copied over, %d dropped on the other side' % (take.sum(), src, drop.sum()), flush=True)
    return out, round(time.time() - t0, 1)


def main():
    a = sys.argv[1:]
    head, fibres, D = a[0], a[1], a[2]
    os.makedirs(D, exist_ok=True); times = {}
    pfile, times['prep'] = prep(head, fibres, D)
    if '--prep' in a:
        print(json.dumps(times)); return
    OUT = a[len(a) - 1 - a[::-1].index('--out') + 1]       # the queue appends its own --out: the last one wins
    ds = [float(x) for x in (a[a.index('--declump') + 1] if '--declump' in a else '0,0.5,1').split(',')]
    bfile, times['build'] = build(pfile, D)
    files, labels = [], []
    if '--ref' in a:
        files.append(a[a.index('--ref') + 1]); labels.append(a[a.index('--ref-label') + 1] if '--ref-label' in a else 'reference, python')
    fin = a[a.index('--finish') + 1] if '--finish' in a else None
    if fin == 'soft_blunt':
        os.environ['CURLY_TIP'] = SB_TIP
    for d in ds:
        f, times['blend%.2f' % d] = blend(head, pfile, bfile, d, D, fin)
        lab = 'blender declump %.2f%s' % (d, ', ' + fin.replace('_', ' ') if fin else '')
        if '--mirror' in a:
            src = int(a[a.index('--mirror') + 1])
            f, times['mirror%.2f' % d] = mirror(f, pfile, src, D); lab += ', side %+d mirrored' % src
        files.append(f); labels.append(lab)
    print(json.dumps(times), flush=True)
    import runpy
    sys.argv = ['blender_render.py'] + files + ['--labels', ';'.join(labels), '--out', OUT,
                                               '--views', a[a.index('--views') + 1] if '--views' in a else 'front,front34L,sideL,back']
    runpy.run_path(os.path.join(HERE, 'blender_render.py'), run_name='__main__')


if __name__ == '__main__':
    main()
