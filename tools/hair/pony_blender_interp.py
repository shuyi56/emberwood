"""Blender Interpolate Curves on the pony guides: which settings keep our field (John 2026-12-13: "don't over interpolate
our field, it turns into a flat sheet").

    python3 tools/hair/pony_blender_interp.py SETTLED LINES OUT_DIR '{"name": {"nb": 2, "groups": 12, "clump": 1, "use": [0, 1]}}'

nb = Max Neighbors; groups = lock sectors by bearing at the band (Guide/Point Group ID); use = steps 0 clump 12 mm,
1 clump 4.5 mm, 2 noise, 3 trim, 4 profile. Writes OUT_DIR/name.npz (P, n) of the evaluated hair, in HH.
Measured (docs/hair/low-ponytail.md, "Blender interpolation"): Interpolate keeps the field at nb 2 to 8; noise breaks it.
"""
import os, sys, json, numpy as np, bpy
S = np.load(sys.argv[1]); L = np.load(sys.argv[2]); OUT = sys.argv[3]
variants = json.loads(sys.argv[4])
X = S['X']; n = S['n']; o = np.r_[0, np.cumsum(n)]; hold = L['hold']
M = 0.219  # metres per HH
G = len(n)
roots = X[o[:-1]]
band = np.array([X[o[i] + min(int(np.searchsorted(np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[o[i]:o[i+1]], axis=0), axis=1))], hold[i])), n[i]-1)] for i in range(G)])
c = band.mean(0); bear = np.arctan2(band[:, 0] - c[0], band[:, 1] - c[1])
from scipy.spatial import cKDTree
rng = np.random.default_rng(1)
NC = int(os.environ.get('PONY_NC', 20000))   # 90826 = the standard groom's hair count
gi = rng.integers(0, G, NC); kd = cKDTree(roots)
_, nb = kd.query(roots[gi], k=4)
_LAB = [json.loads(sys.argv[4])[k_].get('wisps') for k_ in json.loads(sys.argv[4])]
if _LAB and _LAB[0] and np.load(_LAB[0]).dtype.kind in 'iu':
    # labelled groups (the two sides of a fringe): a child's root is blended only from roots of its guide's own label,
    # so no child is rooted across the part with the other side's guides (r502: 13 children rooted on the part blended a
    # left and a right lock and hung across the face; docs/hair/curtain-bangs-lessons.md, lock IDs as groups)
    lab_ = np.load(_LAB[0]).astype(int)
    for v_ in np.unique(lab_):
        ids = np.where(lab_ == v_)[0]; sel = lab_[gi] == v_
        if sel.any():
            _, jj = cKDTree(roots[ids]).query(roots[gi[sel]], k=min(4, len(ids)))
            nb[sel] = ids[jj.reshape(sel.sum(), -1)] if jj.ndim > 1 else ids[jj][:, None]
PART = os.environ.get('PONY_PART')           # the tooth line of a section (low_pony_bangs.py --stage zig: zig-line.npz)
if PART and _LAB and _LAB[0]:
    # The part is made here, in hair generation, not in the guides (Houdini Guide Partition into Hair Generate; John
    # 2026-12-13 "Fix the zigzag", "Read also how modelers solve the problem of pull backs and the bald spot in strand
    # models"). Near the line a child's root is blended from the pulled-back guides and its own side's front guides
    # together, so roots fill the strip between the two sets (4.5 mm with no root in #504: the bare line), and the child
    # then belongs to the side of the drawn tooth line its root lies on (part_side, below). Left and right front
    # guides are never blended into one root (#502: hairs across the face).
    Zp = np.load(PART)
    def part_sw(Q):
        q = Q - Zp['c']; ph = np.arctan2(q @ Zp['e1'], q @ Zp['e2']); rho = np.hypot(q @ Zp['e1'], q @ Zp['e2'])
        s_ = np.interp(ph, Zp['pc'], Zp['rb']) - rho; tt = np.interp(ph, Zp['pc'], Zp['t']); T = Zp['t'][-1]
        u = (tt - 0.5 * T) / (2 * float(Zp['half'])); tri = 2 * np.abs(2 * (u - np.floor(u + 0.5))) - 1
        e = np.clip(np.minimum(tt, T - tt) / float(Zp['taper']), 0, 1); e = e * e * (3 - 2 * e)
        ok = (ph >= Zp['pc'][0]) & (ph <= Zp['pc'][-1]) & (np.abs(s_) < float(Zp['reach']))
        return s_, 0.5 * float(Zp['depth']) * tri * e, ok
    fid = np.where(lab_ > 0)[0]
    side_g = lab_[fid[cKDTree(roots[fid]).query(roots)[1]]]         # each guide's side of the fringe (its nearest front guide's label)
    s0, _, ok0 = part_sw(roots[gi])
    for v_ in np.unique(lab_[fid]):
        ids = np.where((lab_ == 0) | (lab_ == v_))[0]; sel = ok0 & (side_g[gi] == v_)
        if sel.any():
            _, jj = cKDTree(roots[ids]).query(roots[gi[sel]], k=4); nb[sel] = ids[jj]
w = rng.dirichlet(np.ones(4), NC)
own = gi.copy()                              # each child's own guide (its group follows it)
croots = (roots[nb] * w[..., None]).sum(1)
DENS = os.environ.get('PONY_DENSITY')        # a local density map (P: scalp points, HH; w: x the base density there)
if DENS:                                     # more children only where w > 1: each child there gets w - 1 more, rooted
    Dz = np.load(DENS)                       # in the same cell of guide roots with fresh blend weights (no copies)
    dd, jj = cKDTree(Dz['P']).query(croots); wc = np.where(dd < 0.03, Dz['w'][jj], 1.0)
    ex = wc - 1; cnt = np.floor(ex).astype(int) + (rng.random(NC) < ex - np.floor(ex))
    src = np.repeat(np.arange(NC), cnt)
    w2 = rng.dirichlet(np.ones(4), len(src)); croots = np.r_[croots, (roots[nb[src]] * w2[..., None]).sum(1)]
    own = np.r_[gi, gi[src]]
    print('local density: %d children added over %d' % (len(src), NC), flush=True)
    NC = len(croots)
if os.environ.get('PONY_ROOTS') == 'uniform':
    # Roots scattered evenly over the scalp (what Distribute Points on Faces, Houdini's scatter and XGen's density do).
    # The blend of four guide roots above is not even: the roots bunch along the lines between guides and leave cells of
    # 5 to 10 mm with none (root map of #504: 26% of the scalp points on the fringe's section line had no root within
    # 2 mm). Hair combed over hides that everywhere but at a part, where nothing lies over. Here: the guide roots are
    # triangulated on the skull (the hull of their directions from the skull's centre, triangles with an edge over
    # 15 mm dropped: the face and neck), and children are drawn by area x the local density map, even inside a triangle.
    from scipy.spatial import ConvexHull
    Uc = roots - np.array([0.0, 0.06, 0.56]); Uc /= np.linalg.norm(Uc, axis=1, keepdims=True)   # scalp_field.CENTRE
    T = ConvexHull(Uc).simplices; A_, B_, C_ = roots[T[:, 0]], roots[T[:, 1]], roots[T[:, 2]]
    edge = np.max([np.linalg.norm(A_ - B_, axis=1), np.linalg.norm(B_ - C_, axis=1), np.linalg.norm(C_ - A_, axis=1)], 0)
    keep_t = edge < 15.0 / 219.0; T = T[keep_t]; A_, B_, C_ = A_[keep_t], B_[keep_t], C_[keep_t]
    area = 0.5 * np.linalg.norm(np.cross(B_ - A_, C_ - A_), axis=1); cen = (A_ + B_ + C_) / 3
    wt = np.ones(len(T))
    if DENS:
        Dz = np.load(DENS); dd, jj = cKDTree(Dz['P']).query(cen); wt = np.where(dd < 0.03, Dz['w'][jj], 1.0)
    NC0 = int(os.environ.get('PONY_NC', 20000)); NC = int(round(NC0 * (area * wt).sum() / area.sum()))
    ti = rng.choice(len(T), NC, p=area * wt / (area * wt).sum())
    r1 = np.sqrt(rng.random(NC)); r2 = rng.random(NC); bw = np.c_[1 - r1, r1 * (1 - r2), r1 * r2]
    croots = (roots[T[ti]] * bw[..., None]).sum(1); own = T[ti][np.arange(NC), bw.argmax(1)]
    print('uniform roots: %d children over %.0f cm2 (%d at the base density)' % (NC, area.sum() * 219 * 219 / 100, NC0), flush=True)
clab = None
if PART and _LAB and _LAB[0]:
    def part_side(Q, own_):                  # a child's label: the side of the tooth line its root lies on
        s_, w_, ok = part_sw(Q)
        return np.where(ok, np.where(s_ > w_, side_g[own_], 0), lab_[own_])
    clab = part_side(croots, own)
    # A label reaches only as far as its own guides (round 36, John 2026-12-14 "release this hair"): measured on #525,
    # 297 children labelled with the bridge locks (4 and 5) were rooted 15 to 159 mm from any bridge guide, among the
    # pulled-back guides (part_side gives a root past the tooth line its own guide's nearest front label, and a
    # pulled-back guide's nearest front guide is often a bridge lock). A child more than LABEL_REACH_MM from every guide
    # of its label goes back to the pulled-back hair (label 0), so no child far back on the head follows a front lock.
    LABEL_REACH_MM = 15.0                    # TOOL: about three guide spacings (the fringe's root spacing 4.7 mm)
    for v_ in np.unique(clab[clab > 0]):
        sel = np.where(clab == v_)[0]; dv = cKDTree(roots[lab_ == v_]).query(croots[sel])[0] * 219.0
        clab[sel[dv > LABEL_REACH_MM]] = 0
    print('part: %d children sorted by the tooth line, %d of them changed side' % (int(part_sw(croots)[2].sum()), int((clab != lab_[own]).sum())), flush=True)
def grouping(k):
    if k <= 0: return np.zeros(G, int), np.zeros(NC, int)
    g = ((bear + np.pi) / (2 * np.pi) * k).astype(int) % k
    _, j = kd.query(croots); return g, g[j]
res = {}
for name, V in variants.items():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    gg, cg = grouping(V['groups'])
    if V.get('wisps'):                    # released wisps (pony_wisps.py) are their own group: no child blends a wisp with band hair
        # (a bool mask: one group; ints: each label > 0 its own group, e.g. the two sides of a fringe left down)
        lab = np.load(V['wisps']).astype(int); k = int(gg.max()) + 1; gg = gg.copy(); gg[lab > 0] = k - 1 + lab[lab > 0]
        if clab is None:
            j = own; cg = np.where(lab[j] > 0, k - 1 + lab[j], cg)
        else:                             # a child sorted to the pulled-back side takes its nearest pulled-back guide's sector
            bid = np.where(lab == 0)[0]; jb = bid[cKDTree(roots[bid]).query(croots)[1]]
            cg = np.where(clab > 0, k - 1 + clab, grouping(V['groups'])[0][jb])
    cu = bpy.data.hair_curves.new('guides'); cu.add_curves(list(map(int, n)))
    cu.attributes['position'].data.foreach_set('vector', (X * M).astype(np.float32).ravel())
    a = cu.attributes.new('grp', 'INT', 'CURVE'); a.data.foreach_set('value', gg.astype(np.int32))
    ob = bpy.data.objects.new('guides', cu); bpy.context.scene.collection.objects.link(ob)
    me = bpy.data.meshes.new('pts'); me.vertices.add(NC); me.vertices.foreach_set('co', (croots * M).astype(np.float32).ravel())
    b = me.attributes.new('grp', 'INT', 'POINT'); b.data.foreach_set('value', cg.astype(np.int32))
    BL = V.get('blend')
    if BL and clab is not None:
        # Seam blend (EXPERIMENTAL, r24; John 2026-12-14 "use blender tools to fix", "density wont work"). The groups
        # above make the fringe/pullback seam a hard part: no child takes a direction from both sides, so nothing lies
        # across it and the scalp shows (#512, the pale temple streak). Stylists close a part by overlapping the
        # sections across it (Milady ch. 17: "to avoid splits, the curls must overlap"; stagger the sectioning), and
        # strand tools do it by letting hair near the line take shape from both sides (XGen without a region map,
        # Houdini's dense children smoothing a partition). Blender's asset for that is Blend Hair Curves (manual 4.2,
        # hair/deformation: blends each curve's shape with its neighbours' within Blend Radius). Here each child gets
        # 'seam' = peak x smoothstep(1 - |dF - dB| / band), dF and dB its root's distance to the nearest fringe and
        # pulled-back guide root, so only children on the seam strip change, most at the line itself.
        fr = np.where(lab_ > 0)[0]; bk = np.where(lab_ == 0)[0]
        dF = cKDTree(roots[fr]).query(croots)[0] * 219.0; dB = cKDTree(roots[bk]).query(croots)[0] * 219.0
        x_ = np.clip(1 - np.abs(dF - dB) / BL['band_mm'], 0, 1); seam = BL['peak'] * x_ * x_ * (3 - 2 * x_)
        sa = me.attributes.new('seam', 'FLOAT', 'POINT'); sa.data.foreach_set('value', seam.astype(np.float32))
        print('seam blend: %d children on the strip (band %.1f mm), %d at factor > 0.3' % (int((seam > 0).sum()), BL['band_mm'], int((seam > 0.3).sum())), flush=True)
    po = bpy.data.objects.new('pts', me); bpy.context.scene.collection.objects.link(po)
    t = bpy.data.node_groups.new('ip', 'GeometryNodeTree')
    t.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    t.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = t.nodes; Lk = t.links; gin = N.new('NodeGroupInput'); gout = N.new('NodeGroupOutput')
    oi = N.new('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = po; oi.transform_space = 'RELATIVE'
    m2p = N.new('GeometryNodeMeshToPoints'); Lk.new(oi.outputs['Geometry'], m2p.inputs['Mesh'])
    ga = N.new('GeometryNodeInputNamedAttribute'); ga.data_type = 'INT'; ga.inputs['Name'].default_value = 'grp'
    ic = N.new('GeometryNodeInterpolateCurves')
    Lk.new(gin.outputs[0], ic.inputs['Guide Curves']); Lk.new(m2p.outputs['Points'], ic.inputs['Points'])
    Lk.new(ga.outputs['Attribute'], ic.inputs['Guide Group ID']); Lk.new(ga.outputs['Attribute'], ic.inputs['Point Group ID'])
    ic.inputs['Max Neighbors'].default_value = V['nb']
    prev = ic.outputs['Curves']
    if BL and clab is not None:
        # Blend at factor 1 on a copy, then move each point toward its blended place by the child's 'seam' weight
        # (Sample Index on the same topology, Mix, Set Position): the weight acts per child whether or not the asset's
        # Factor takes a field.
        lib = os.path.join(bpy.utils.system_resource('DATAFILES'), 'assets', 'nodes', 'procedural_hair_node_assets.blend')
        with bpy.data.libraries.load(lib) as (src, dst):
            dst.node_groups = [x for x in src.node_groups if x == 'Blend Hair Curves']
        bh = N.new('GeometryNodeGroup'); bh.node_tree = bpy.data.node_groups['Blend Hair Curves']
        for k_, v_ in (('Factor', 1.0), ('Blend Radius', BL['radius_mm'] * 0.001), ('Blend Neighbors', BL['neighbors']), ('Preserve Length', True)):
            if k_ in bh.inputs: bh.inputs[k_].default_value = v_
        Lk.new(prev, bh.inputs[0])
        pos = N.new('GeometryNodeInputPosition'); idx = N.new('GeometryNodeInputIndex')
        si = N.new('GeometryNodeSampleIndex'); si.data_type = 'FLOAT_VECTOR'; si.domain = 'POINT'
        Lk.new(bh.outputs[0], si.inputs['Geometry']); Lk.new(pos.outputs[0], si.inputs['Value']); Lk.new(idx.outputs[0], si.inputs['Index'])
        sw = N.new('GeometryNodeInputNamedAttribute'); sw.data_type = 'FLOAT'; sw.inputs['Name'].default_value = 'seam'
        mx = N.new('ShaderNodeMix'); mx.data_type = 'VECTOR'
        Lk.new(sw.outputs['Attribute'], mx.inputs['Factor']); Lk.new(pos.outputs[0], mx.inputs[4]); Lk.new(si.outputs[0], mx.inputs[5])
        sp = N.new('GeometryNodeSetPosition'); Lk.new(prev, sp.inputs['Geometry']); Lk.new(mx.outputs[1], sp.inputs['Position'])
        prev = sp.outputs['Geometry']
    if V.get('clump'):
        import glob, os
        lib = os.path.join(bpy.utils.system_resource('DATAFILES'), 'assets', 'nodes', 'procedural_hair_node_assets.blend')
        want = ['Clump Hair Curves', 'Hair Curves Noise', 'Trim Hair Curves', 'Set Hair Curve Profile']
        with bpy.data.libraries.load(lib) as (src, dst):
            dst.node_groups = [x for x in src.node_groups if x in want]
        grp = {g.name: g for g in bpy.data.node_groups if g.name in want}
        mm = 0.001
        steps = [('Clump Hair Curves', {'Factor': 0.35, 'Shape': 0.5, 'Guide Distance': 12 * mm, 'Existing Guide Map': V.get('emap', False), 'Preserve Length': False}),
                 ('Clump Hair Curves', {'Factor': 0.45, 'Shape': 0.6, 'Guide Distance': 4.5 * mm, 'Existing Guide Map': V.get('emap', False), 'Preserve Length': False}),
                 ('Hair Curves Noise', {'Distance': V.get('noise_mm', 1.5) * mm, 'Scale': V.get('noise_scale', 18.0), 'Seed': 2, 'Preserve Length': False}),
                 ('Trim Hair Curves', {'Replace Length': False, 'Length Factor': 1.0, 'Random Offset': 25 * mm, 'Seed': 3}),
                 ('Set Hair Curve Profile', {'Radius': 0.04 * mm, 'Shape': 0.3})]
        steps = [st for k_, st in enumerate(steps) if k_ in V.get('use', range(5))]
        for gname, vals in steps:
            nd = N.new('GeometryNodeGroup'); nd.node_tree = grp[gname]
            for k_, v_ in vals.items():
                if k_ in nd.inputs: nd.inputs[k_].default_value = v_
            Lk.new(prev, nd.inputs[0]); prev = nd.outputs[0]
    Lk.new(prev, gout.inputs[0])
    md = ob.modifiers.new('ip', 'NODES'); md.node_group = t
    dg = bpy.context.evaluated_depsgraph_get(); ev = ob.evaluated_get(dg).data
    P = np.zeros(len(ev.points) * 3, np.float32); ev.attributes['position'].data.foreach_get('vector', P)
    off = np.zeros(len(ev.curves) + 1, np.int32); ev.curve_offset_data.foreach_get('value', off) if hasattr(ev, 'curve_offset_data') else None
    sz = np.array([cv.points_length for cv in ev.curves])
    clab_out = clab if clab is not None else (lab_[own] if (_LAB and _LAB[0]) else np.zeros(NC, int))
    np.savez_compressed(f'{OUT}/{name}.npz', P=P.reshape(-1, 3) / M, n=sz, lab=np.asarray(clab_out, np.int32))
    if V.get('render'):
        import mathutils
        sc = bpy.context.scene; sc.render.engine = 'BLENDER_WORKBENCH'; sc.display.shading.light = 'MATCAP'
        sc.render.resolution_x = 420; sc.render.resolution_y = 560
        cam = bpy.data.cameras.new('c'); cam.type = 'ORTHO'; cam.ortho_scale = 0.42
        co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co
        for vn, loc in (('back', (0, 1.5, 0.02)), ('side', (1.5, 0.0, 0.02))):
            co.location = loc; co.rotation_euler = (mathutils.Vector((0, 0, 0.02)) - mathutils.Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
            sc.render.filepath = f'{OUT}/{name}_{vn}.png'; bpy.ops.render.render(write_still=True)
    print(name, len(sz), 'curves', len(P) // 3, 'points', flush=True)
