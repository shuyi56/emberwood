"""The updo built with Blender's own hair tools (hair Curves objects and the bundled hair node groups), rendered in
Cycles, one part at a time.

    python3 blender/hair/updo/build.py GUIDES.npz OUT_DIR [--parts bun,cap,free,all] [--views sideL,back34L,back]
                                       [--mode clay|hair] [--size 640] [--samples 48] [--ref REF_VIEWS --anchor RUN]

Needs the `bpy` module (pip install bpy; Blender 5.3 here). The guides come from guides.py. What Blender does:

  cap    every combed cap line is a hair curve; Duplicate Hair Curves multiplies it, Clump Hair Curves gathers the
         hairs into locks about a finger wide (Blender picks the lock guides itself, CAP['clump_mm'] apart), Frizz
         Hair Curves and Hair Curves Noise break the copies up, Set Hair Curve Profile tapers the tips.
  bun    91 guides spread through the rope's whole section; Duplicate Hair Curves fills round each one (so the rope is
         full of hair, not a skin of locks), then Clump, Noise, Frizz, Profile.
  free   fringe, face locks and nape wisps: Duplicate with a tip spread, Frizz, Profile.

Stages, each cached on disk under OUT/cache and re-run only when its inputs change: the scene (.blend, keyed on the
guides and the settings below), the evaluated hair (points per part, for section cuts), and every render (keyed on the
scene, part, view, mode, size and samples). Timings are written to OUT/build.json.
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
HAIR_LIB = 'datafiles/assets/nodes/procedural_hair_node_assets.blend'
VIEWS = {'front': 0, 'front34L': 315, 'sideL': 270, 'back34L': 225, 'back': 180, 'back34R': 135, 'sideR': 90, 'front34R': 45}
M_PER_HH = 0.219
PART_X_M = 0.0215             # the groom's part (front_style.PART_X_MM, measured from its flow, b37)

# b13: the inner layer is drawn at a real hair's width: shaft 80 um [LS20] (scalp_field SHAFT_UM), radius 0.04 mm. At
# 0.09 its 80k hairs covered the side of the head 2.25 times over what real hair does (John on b12, "inner hair too thick").
# b09: the card parts (cap, bun, free) come as every hair already (guides.py card_hairs: count from the card's ink,
# ends staggered); dup 0 skips Duplicate and Trim. 90 copies of a guide inside 2 mm drew rods (John on b08).
# Settings per part, lengths in mm. Sources: lock width 7-11 mm measured on the reference's cap ribbons; clump levels
# and noise after production grooms (Disney Frozen pipeline; 80.lv XGen article: clump, then noise, then frizz);
# values marked EXPERIMENTAL are first settings to be judged on the part renders.
CAP = dict(dup=4, dup_mm=1.2, clump_mm=8.0, clump=0.55, clump_shape=0.5, noise_mm=0.5, frizz_mm=0.35, radius_mm=0.11)
BUN = dict(dup=350, dup_mm=3.6, clump_mm=7.0, clump=0.45, clump_shape=0.5, noise_mm=0.7, frizz_mm=0.35, radius_mm=0.11)
FREE = dict(dup=10, dup_mm=1.8, clump_mm=0.0, clump=0.0, clump_shape=0.5, noise_mm=0.4, frizz_mm=0.5, radius_mm=0.11)


# The same three parts when the guides are the reference model's card strands (guides.py --ref): guides lie 2.5 mm
# apart across each card, so duplicates within 2 mm fill the sheet and give it a hair-layer's thickness.
# John on b01, "the strands are wrong": measured, every hair kinked 0.3 mm (up to 0.7) at each 2 mm point. That was
# Frizz Hair Curves, which offsets every point at random; a real hair is smooth at that scale (bending stiffness:
# a lone hair holds a shape over 45 mm, ponytail recipe). Frizz is off for the body of the hair (frizz_mm 0); the
# only disorder left is Hair Curves Noise at a long wavelength (scale 18 /m, about 55 mm).
REF = dict(cap=dict(dup=0, dup_mm=2.0, trim_mm=0.0, clump_mm=8.0, clump=0.35, clump_shape=0.5, noise_mm=0.5, noise_scale=18.0, frizz_mm=0.0, radius_mm=0.04),
           capfront=dict(dup=0, dup_mm=2.0, trim_mm=0.0, clump_mm=8.0, clump=0.2, clump_shape=0.5, noise_mm=0.5, noise_scale=18.0, frizz_mm=0.0, radius_mm=0.04),   # DRAFT: the lifted front hair, combed smooth (John on b44, "smooth the front most layer"): the cap's clump 0.35 split it into 8 mm strings with dark gaps
           bun=dict(dup=0, dup_mm=2.2, trim_mm=0.0, clump_mm=7.0, clump=0.35, clump_shape=0.5, noise_mm=0.6, noise_scale=18.0, frizz_mm=0.0, radius_mm=0.09),
           under=dict(dup=5, dup_mm=1.2, clump_mm=8.0, clump=0.4, clump_shape=0.5, noise_mm=0.5, noise_scale=18.0, frizz_mm=0.0, radius_mm=0.04),
           bangs=dict(dup=0, dup_mm=0.6, trim_mm=0.0, clump_mm=2.0, clump=0.25, clump_shape=0.5, noise_mm=0.0, noise_scale=18.0, frizz_mm=0.0, radius_mm=0.04),
           front=dict(guides=3, dup=0, dup_mm=0.6, trim_mm=0.0, clump_mm=3.0, clump=0.2, existing_map=True, clump_shape=0.5, noise_mm=0.0, noise_scale=18.0, frizz_mm=0.0, radius_mm=0.04),   # no noise: it drifts long hairs (b25). existing_map: clump to the interpolation's own guides, which respect the part; a fresh guide map clumped hairs at the part to guides across it and closed the curtain (b30)
           locks=dict(dup=2, dup_mm=0.4, trim_mm=0.0, clump_mm=0.0, clump=0.0, clump_shape=0.5, noise_mm=0.0, noise_scale=18.0, frizz_mm=0.0, radius_mm=0.04),   # the cap's strand radius (b43-b46 had 0.11, nearly three times it, and read as paper, John); the sub-locks are drawn in the strands (front_guides.sublock_offset), so no clump   # no noise: Preserve Length swung 250 mm locks 33 mm off at the tip (b25)
           free=dict(dup=4, dup_mm=0.8, trim_mm=0.0, clump_mm=5.0, clump=0.6, clump_shape=0.5, noise_mm=0.8, noise_scale=18.0, frizz_mm=0.0, radius_mm=0.09))
# free clump (John on m03, "the front strands are a tad too wispy"): measured on the reference front (refA/views/front.png,
# scaled by the eye spacing, 167 px for 63 mm [Dodgson 2004, mean adult interpupillary distance 63 mm]) the wisps over the
# forehead are locks 1.1 to 1.9 mm wide, 4 to 5.6 mm apart, and opaque. Unclumped, each loose hair hung on its own and the
# fringe read as a veil. Clump at 5 mm (the lock spacing), factor 0.6: a lock's hairs gather to 40% of that, about 2 mm.
# Clumped alone (m04) a lock held 3 to 5 hairs and still read as a veil; a 1.5 mm lock lying flat is about 19 hairs of
# 80 um across, so each loose hair is duplicated 4 times within 0.8 mm (5 in all; b08's rods came from 90 copies in 2 mm).


def key_of(*parts):
    h = hashlib.sha1()
    for p in parts:
        h.update(p if isinstance(p, bytes) else json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def load_hair_nodes(bpy):
    lib = os.path.join(os.path.dirname(bpy.__file__), '..', '..', '..', HAIR_LIB)
    lib = os.path.normpath(lib)
    if not os.path.exists(lib):
        import glob
        lib = glob.glob(os.path.join(os.path.dirname(bpy.__file__), '**', 'procedural_hair_node_assets.blend'), recursive=True)[0]
    want = ['Interpolate Hair Curves', 'Duplicate Hair Curves', 'Clump Hair Curves', 'Frizz Hair Curves', 'Hair Curves Noise', 'Set Hair Curve Profile', 'Trim Hair Curves']
    with bpy.data.libraries.load(lib) as (src, dst):
        dst.node_groups = [n for n in src.node_groups if n in want]
    return {g.name: g for g in bpy.data.node_groups if g.name in want}


def curves_object(bpy, name, lines):
    """Padded (n, m, 3) lines (NaN after each line's end) as one hair Curves object."""
    ok = np.isfinite(lines[:, :, 0]); sizes = ok.sum(1)
    keep = sizes >= 3
    lines, ok, sizes = lines[keep], ok[keep], sizes[keep]
    cu = bpy.data.hair_curves.new(name)
    cu.add_curves([int(s) for s in sizes])
    cu.attributes['position'].data.foreach_set('vector', lines[ok].astype(np.float32).ravel())
    ob = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def hair_tree(bpy, name, groups, steps):
    """One geometry node tree: Group Input -> the hair node groups in order -> Group Output."""
    t = bpy.data.node_groups.new(name, 'GeometryNodeTree')
    t.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    t.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    gin = t.nodes.new('NodeGroupInput'); gout = t.nodes.new('NodeGroupOutput')
    prev = gin.outputs[0]
    for k, (gname, vals) in enumerate(steps):
        n = t.nodes.new('GeometryNodeGroup'); n.node_tree = groups[gname]; n.location = (220 * (k + 1), 0)
        for sock, v in vals.items():
            n.inputs[sock].default_value = v
        t.links.new(prev, n.inputs[0]); prev = n.outputs[0]
    gout.location = (220 * (len(steps) + 1), 0)
    t.links.new(prev, gout.inputs[0])
    return t


def steps_for(P, seed):
    mm = 0.001
    s = [('Duplicate Hair Curves', {'Amount': P['dup'], 'Radius': P['dup_mm'] * mm, 'Seed': seed})] if P['dup'] > 0 else []
    if P['clump'] > 0:
        s.append(('Clump Hair Curves', {'Factor': P['clump'], 'Shape': P['clump_shape'], 'Guide Distance': P['clump_mm'] * mm,
                                        'Existing Guide Map': bool(P.get('existing_map', False)), 'Preserve Length': False}))      # True buckles a hair pulled sideways into a zigzag (the braids at the temple, b04-b06)
    s.append(('Hair Curves Noise', {'Distance': P['noise_mm'] * mm, 'Scale': P.get('noise_scale', 60.0), 'Seed': seed + 1, 'Preserve Length': True}))
    if P['frizz_mm'] > 0:
        s.append(('Frizz Hair Curves', {'Distance': P['frizz_mm'] * mm, 'Seed': seed + 2, 'Preserve Length': True}))
    if P.get('trim_mm', 0) > 0 and P['dup'] > 0:
        # a lock's hairs end at different lengths (Trim takes up to trim_mm off each tip at random); without it every
        # copy of a guide ends where the guide ends and the lock is cut square (the stepped blocks in b04)
        s.insert(1, ('Trim Hair Curves', {'Replace Length': False, 'Length Factor': 1.0, 'Random Offset': P['trim_mm'] * mm, 'Seed': seed + 3}))
    s.append(('Set Hair Curve Profile', {'Radius': P['radius_mm'] * mm, 'Shape': 0.3}))
    return s


# The framing locks from guide curves (guides.py's lock_guides, b51), built with Blender's own hair workflow [Blender
# manual, Hair nodes; Blender Studio "Procedural hair nodes"]: Interpolate Curves shapes every lock hair from the guides
# nearest its own root (the hairs keep their roots: no new hair), two Clump Hair Curves levels gather them (big clumps,
# then the reference's 4 to 5.6 mm wisps), Hair Curves Noise at a long wavelength loosens them, about 5% are strays
# with more noise and no clump (XGen percent-stray 5), and Trim feathers the ends.
LOCKS = dict(neighbors=2,          # 4 averaged every hair to the lock's mean line (b51 try 2: a 5 mm strand)
             clump1=dict(mm=12.0, factor=0.35, shape=0.5, tip_mm=3.0, offset_mm=0.0),     # DRAFT: the two levels together pull in about 0.65 at the tip (sources suggest about 0.8 for one level; 0.6 then 0.5 made one 5 mm strand); shape 0.5 or more keeps roots loose
             clump2=dict(mm=4.5, factor=0.45, shape=0.6, tip_mm=1.0, offset_mm=1.0),      # MEASURED spacing: refA's wisps are 4 to 5.6 mm apart
             noise_mm=1.5, noise_scale=18.0,                              # the cap's long wavelength (about 55 mm); Preserve Length off: on, it swung 250 mm locks 33 mm at the tip (b25)
             fly_noise_mm=6.0, trim_mm=25.0, radius_mm=0.04,              # DRAFT: strays wander 4 mm; ends staggered over 25 mm
             # b52 (John on b51, "get the added locks to agree with the rest of the hair", "take the lifted hair,
             # interpolate forward, then build the locks from it", "using blender tools"): d14 measured the lock guides
             # leaving their roots 30 to 100 deg off the lifted hair beside them and standing 10 to 20 mm away from
             # it. Now Interpolate Curves runs twice from the same lock roots: once with the LIFTED FRONT HAIR
             # (capfront, as evaluated) as its guides, so every lock hair starts as a lifted hair carried forward to
             # its own root [Blender manual, Interpolate Curves: a child is its nearest guides' shape moved to its
             # point], and once with the lock guides. Each hair is the lifted shape at the root and passes to the
             # lock's line along its length.
             lift_neighbors=4,                       # the lifted sheet is smooth: averaging 4 neighbours keeps it so
             lift_keep_mm=27.5,                      # DERIVED: the root's quarter circle on the 35 mm brush, pi/2 x 17.5 mm, stays wholly lifted hair
             lift_blend_mm=75.0,                     # DRAFT: by this length a hair has left the sheet and is on the lock's line
             lift_min_guide_mm=110.0, pts=96)        # guides shorter than this (ends cut by the cards) cannot carry a lock hair through the blend


def locks_tree(bpy, groups, roots_ob, lifted_ob=None, P=LOCKS):
    mm = 0.001
    t = bpy.data.node_groups.new('hair_locks', 'GeometryNodeTree')
    t.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    t.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = t.nodes; Lk = t.links
    gin = N.new('NodeGroupInput'); gout = N.new('NodeGroupOutput')
    oi = N.new('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = roots_ob; oi.transform_space = 'RELATIVE'
    m2p = N.new('GeometryNodeMeshToPoints'); Lk.new(oi.outputs['Geometry'], m2p.inputs['Mesh'])
    side = N.new('GeometryNodeInputNamedAttribute'); side.data_type = 'INT'; side.inputs['Name'].default_value = 'side'
    ic = N.new('GeometryNodeInterpolateCurves')
    Lk.new(gin.outputs[0], ic.inputs['Guide Curves']); Lk.new(m2p.outputs['Points'], ic.inputs['Points'])
    Lk.new(side.outputs['Attribute'], ic.inputs['Guide Group ID']); Lk.new(side.outputs['Attribute'], ic.inputs['Point Group ID'])
    ic.inputs['Guide Up'].default_value = (0, 0, 1); ic.inputs['Point Up'].default_value = (0, 0, 1)
    ic.inputs['Max Neighbors'].default_value = P['neighbors']
    locks = ic.outputs['Curves']
    if lifted_ob is not None:
        mm_ = 0.001
        li = N.new('GeometryNodeObjectInfo'); li.inputs['Object'].default_value = lifted_ob; li.transform_space = 'RELATIVE'
        cl = N.new('GeometryNodeSplineLength'); cmp_ = N.new('FunctionNodeCompare'); cmp_.data_type = 'FLOAT'; cmp_.operation = 'GREATER_THAN'
        Lk.new(cl.outputs['Length'], cmp_.inputs[0]); cmp_.inputs[1].default_value = P['lift_min_guide_mm'] * mm_
        lsep = N.new('GeometryNodeSeparateGeometry'); lsep.domain = 'CURVE'
        Lk.new(li.outputs['Geometry'], lsep.inputs['Geometry']); Lk.new(cmp_.outputs['Result'], lsep.inputs['Selection'])
        ia = N.new('GeometryNodeInterpolateCurves')
        Lk.new(lsep.outputs['Selection'], ia.inputs['Guide Curves']); Lk.new(m2p.outputs['Points'], ia.inputs['Points'])
        Lk.new(side.outputs['Attribute'], ia.inputs['Guide Group ID']); Lk.new(side.outputs['Attribute'], ia.inputs['Point Group ID'])
        ia.inputs['Guide Up'].default_value = (0, 0, 1); ia.inputs['Point Up'].default_value = (0, 0, 1)
        ia.inputs['Max Neighbors'].default_value = P['lift_neighbors']
        rs = N.new('GeometryNodeResampleCurve'); rs.inputs['Count'].default_value = P['pts']
        Lk.new(ic.outputs['Curves'], rs.inputs['Curve'])
        sp = N.new('GeometryNodeSplineParameter')
        idx = N.new('GeometryNodeInputIndex'); cidx = N.new('GeometryNodeFieldOnDomain'); cidx.data_type = 'INT'; cidx.domain = 'CURVE'
        Lk.new(idx.outputs['Index'], cidx.inputs[0])
        sc_ = N.new('GeometryNodeSampleCurve'); sc_.mode = 'LENGTH'; sc_.use_all_curves = False
        Lk.new(ia.outputs['Curves'], sc_.inputs['Curves']); Lk.new(sp.outputs['Length'], sc_.inputs['Length']); Lk.new(cidx.outputs[0], sc_.inputs['Curve Index'])
        mr = N.new('ShaderNodeMapRange'); mr.interpolation_type = 'SMOOTHSTEP'
        Lk.new(sp.outputs['Length'], mr.inputs['Value']); mr.inputs['From Min'].default_value = P['lift_keep_mm'] * mm_; mr.inputs['From Max'].default_value = P['lift_blend_mm'] * mm_
        pos = N.new('GeometryNodeInputPosition'); mix = N.new('ShaderNodeMix'); mix.data_type = 'VECTOR'
        Lk.new(mr.outputs['Result'], mix.inputs['Factor']); Lk.new(sc_.outputs['Position'], mix.inputs['A']); Lk.new(pos.outputs['Position'], mix.inputs['B'])
        st = N.new('GeometryNodeSetPosition'); Lk.new(rs.outputs['Curve'], st.inputs['Geometry']); Lk.new(mix.outputs['Result'], st.inputs['Position'])
        locks = st.outputs['Geometry']
    fly = N.new('GeometryNodeInputNamedAttribute'); fly.data_type = 'BOOLEAN'; fly.inputs['Name'].default_value = 'fly'
    sep = N.new('GeometryNodeSeparateGeometry'); sep.domain = 'CURVE'
    Lk.new(locks, sep.inputs['Geometry']); Lk.new(fly.outputs['Attribute'], sep.inputs['Selection'])
    def grp(name, src, vals):
        n = N.new('GeometryNodeGroup'); n.node_tree = groups[name]
        for k, v in vals.items():
            n.inputs[k].default_value = v
        Lk.new(src, n.inputs[0]); return n.outputs[0]
    body = sep.outputs['Inverted']
    for k, c in enumerate((P['clump1'], P['clump2'])):
        body = grp('Clump Hair Curves', body, {'Factor': c['factor'], 'Shape': c['shape'], 'Tip Spread': c['tip_mm'] * mm, 'Clump Offset': c['offset_mm'] * mm, 'Guide Distance': c['mm'] * mm,
                                               'Existing Guide Map': False, 'Preserve Length': False, 'Seed': 510 + k})
    body = grp('Hair Curves Noise', body, {'Distance': P['noise_mm'] * mm, 'Scale': P['noise_scale'], 'Seed': 520, 'Preserve Length': False, 'Cumulative Offset': False})
    stray = grp('Hair Curves Noise', sep.outputs['Selection'], {'Distance': P['fly_noise_mm'] * mm, 'Scale': P['noise_scale'], 'Seed': 521, 'Preserve Length': False, 'Cumulative Offset': False})   # b51 try 1: cumulative noise swung the strays 80 mm off at the tips
    jn = N.new('GeometryNodeJoinGeometry'); Lk.new(body, jn.inputs[0]); Lk.new(stray, jn.inputs[0])
    o = grp('Trim Hair Curves', jn.outputs[0], {'Replace Length': False, 'Length Factor': 1.0, 'Random Offset': P['trim_mm'] * mm, 'Seed': 530})
    o = grp('Set Hair Curve Profile', o, {'Radius': P['radius_mm'] * mm, 'Shape': 0.3})
    Lk.new(o, gout.inputs[0])
    return t


def mesh_object(bpy, name, V, F):
    me = bpy.data.meshes.new(name)
    me.from_pydata(V.tolist(), [], F.tolist()); me.update()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    return ob


def material(bpy, name, rgb, rough=0.6):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    b.inputs['Base Color'].default_value = (*rgb, 1.0); b.inputs['Roughness'].default_value = rough
    return m


def hair_material(bpy):
    m = bpy.data.materials.new('hair'); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial'); h = nt.nodes.new('ShaderNodeBsdfHairPrincipled')
    h.parametrization = 'MELANIN'
    h.inputs['Melanin'].default_value = 0.85; h.inputs['Melanin Redness'].default_value = 0.35
    h.inputs['Roughness'].default_value = 0.35; h.inputs['Radial Roughness'].default_value = 0.4
    nt.links.new(h.outputs[0], out.inputs['Surface'])
    return m


def build_scene(bpy, G):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    groups = load_hair_nodes(bpy)
    clay_hair = material(bpy, 'clay_hair', (0.74, 0.73, 0.70), 0.55); hair = hair_material(bpy)
    skin = material(bpy, 'clay_skin', (0.36, 0.36, 0.38), 0.7)      # darker than the hair clay, so a lone wisp over the face or neck reads
    bf = G['body_f']
    if 'low_pts' not in G:
        # with the creator's own head mesh the neck is the head's, down to its lower edge; the body below is the
        # drape collider, wider than the neck, and drawn above that edge it stood round the neck like a collar
        bf = bf[(G['body_v'][bf][:, :, 2] < G['head_v'][:, 2].min() + 0.004).all(1)]
    head = mesh_object(bpy, 'head', G['head_v'], G['head_f']); body = mesh_object(bpy, 'body', G['body_v'], bf)
    for ob in (head, body):
        ob.data.materials.append(skin)
    if 'low_pts' in G:
        # the jaw, chin and neck straight from the head export's points (the radius-by-direction mesh stops at the
        # jaw line), drawn as small spheres
        me = bpy.data.meshes.new('low'); me.from_pydata(G['low_pts'].tolist(), [], []); low = bpy.data.objects.new('low', me)
        sc.collection.objects.link(low)
        t = bpy.data.node_groups.new('low_points', 'GeometryNodeTree')
        t.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
        t.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
        gi = t.nodes.new('NodeGroupInput'); go = t.nodes.new('NodeGroupOutput')
        mp = t.nodes.new('GeometryNodeMeshToPoints'); mp.inputs['Radius'].default_value = 0.0022
        sm = t.nodes.new('GeometryNodeSetMaterial'); sm.inputs['Material'].default_value = skin
        t.links.new(gi.outputs[0], mp.inputs[0]); t.links.new(mp.outputs[0], sm.inputs[0]); t.links.new(sm.outputs[0], go.inputs[0])
        low.modifiers.new('pts', 'NODES').node_group = t
    ref = str(G.get('preset', '')) == 'ref'
    parts = [('cap', G['cap'], REF['cap'] if ref else CAP), ('bun', G['bun'], REF['bun'] if ref else BUN), ('free', G['free'], REF['free'] if ref else FREE)]
    if 'under' in G:
        parts.append(('under', G['under'], REF['under']))
    for nm in ('capfront', 'bangs', 'locks'):  # the messy bun with bangs (guides.py --front bangs): parts of their own
        if nm in G and not (nm == 'locks' and 'lock_guides' in G):
            parts.append((nm, G[nm], REF[nm]))
    if 'lock_guides' in G:
        me = bpy.data.meshes.new('lock_roots'); me.from_pydata(G['lock_roots'].tolist(), [], []); me.update()
        at = me.attributes.new('side', 'INT', 'POINT'); at.data.foreach_set('value', G['lock_root_side'].astype(np.int32))
        at = me.attributes.new('fly', 'BOOLEAN', 'POINT'); at.data.foreach_set('value', G['lock_fly'].astype(bool))
        rob = bpy.data.objects.new('lock_roots', me); sc.collection.objects.link(rob); rob.hide_render = True
        ob = curves_object(bpy, 'locks', G['lock_guides'])
        at = ob.data.attributes.new('side', 'INT', 'CURVE'); at.data.foreach_set('value', G['lock_guide_side'].astype(np.int32))
        ob.data.materials.append(clay_hair); ob.data.materials.append(hair)
        lock_ob = ob
    for k, (name, lines, P) in enumerate(parts):
        ob = curves_object(bpy, name, lines)
        if name == 'capfront':                       # which side of the part a lifted hair grows on: no lock hair takes a guide from across it
            at = ob.data.attributes.new('side', 'INT', 'CURVE'); at.data.foreach_set('value', np.where(lines[:, 0, 0] >= PART_X_M, 1, -1).astype(np.int32))
        ob.data.materials.append(clay_hair); ob.data.materials.append(hair)
        md = ob.modifiers.new('hair', 'NODES'); md.node_group = hair_tree(bpy, 'hair_' + name, groups, steps_for(P, 10 * k))
    if 'lock_guides' in G:
        lifted = bpy.data.objects.get('capfront') if LOCKS.get('lift_blend_mm') else None
        lock_ob.modifiers.new('hair', 'NODES').node_group = locks_tree(bpy, groups, rob, lifted)
    if 'front_guides' in G:
        # the front from guide curves (guides.py --front guides): the scalp patch, four islands split at the part and
        # round the fringe, is the curves' surface; Interpolate Hair Curves spreads the front's hair count over it and
        # shapes each hair from the guides of its own island [Blender manual: "Part by Mesh Islands"]
        # One curves object an island, each with its own piece of scalp and only its own guides: the node's mesh-island
        # parting let hairs by the part take a guide from across it (b31 to b33: 584 hairs hung straight down inside
        # the curtain's opening, their islands read back from surface_uv_coordinate), and nothing can cross between objects
        V, F, VI = G['front_v'], G['front_f'], G['front_vi']
        lo = V[:, :2].min(0); sp = V[:, :2].max(0) - lo
        P = REF['front']
        for k in range(4):
            vk = np.where(VI == k)[0]; remap = -np.ones(len(V), int); remap[vk] = np.arange(len(vk))
            fk = F[(VI[F] == k).all(1)]
            me = bpy.data.meshes.new('front_scalp%d' % k); me.from_pydata(V[vk].tolist(), [], remap[fk].tolist()); me.update()
            uv = me.uv_layers.new(name='UVMap')
            uvv = (V[vk][:, :2] - lo) / sp * 0.96 + 0.02
            uv.data.foreach_set('uv', uvv[np.array([l.vertex_index for l in me.loops])].ravel())
            scalp = bpy.data.objects.new('front_scalp%d' % k, me); sc.collection.objects.link(scalp); scalp.hide_render = True
            gk = G['front_guides'][G['front_island'] == k]
            ob = curves_object(bpy, 'front%d' % k, gk)
            ob.data.surface = scalp; ob.data.surface_uv_map = 'UVMap'
            at = ob.data.attributes.new('surface_uv_coordinate', 'FLOAT2', 'CURVE')
            at.data.foreach_set('vector', ((gk[:, 0, :2] - lo) / sp * 0.96 + 0.02).astype(np.float32).ravel())
            ob.data.materials.append(clay_hair); ob.data.materials.append(hair)
            steps = [('Interpolate Hair Curves', {'Follow Surface Normal': False, 'Part by Mesh Islands': False, 'Interpolation Guides': P['guides'],
                                                  'Density': float(G['front_density']), 'Viewport Amount': 1.0, 'Seed': 3 + k})] + steps_for(P, 70 + k)
            md = ob.modifiers.new('hair', 'NODES'); md.node_group = hair_tree(bpy, 'hair_front%d' % k, groups, steps)
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.9, 0.9, 0.92, 1); bg.inputs[1].default_value = 0.3
    sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); sc.collection.objects.link(sun)
    sun.data.energy = 4.5; sun.data.angle = math.radians(6)
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam
    cam.data.type = 'ORTHO'
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.use_denoising = False      # the denoiser fuses sub-pixel hairs into ribbons (b02)
    sc.cycles.max_bounces = 3; sc.render.threads_mode = 'AUTO'
    try:
        sc.cycles_curves.shape = 'RIBBONS'
    except Exception:
        pass
    sc.view_settings.view_transform = 'Standard'


def set_view(bpy, az, centre, width_m, size, aspect=1.0):
    from mathutils import Vector
    a = math.radians(az)
    fwd = Vector((-math.sin(a), math.cos(a), 0.0)); right = Vector((math.cos(a), math.sin(a), 0.0)); up = Vector((0, 0, 1.0))
    cam = bpy.data.objects['cam']
    cam.location = Vector(centre) - fwd * 2.0
    cam.rotation_euler = (-fwd).to_track_quat('Z', 'Y').to_euler()
    cam.data.ortho_scale = width_m * max(1.0, 1.0 / aspect) if aspect >= 1 else width_m
    cam.data.clip_start = 0.01; cam.data.clip_end = 10
    sc = bpy.context.scene
    sc.render.resolution_x = size; sc.render.resolution_y = int(size * aspect); sc.render.resolution_percentage = 100
    sun = bpy.data.objects['sun']
    sun.rotation_euler = (-(fwd * 0.75 - up * 0.55 + right * 0.35)).to_track_quat('Z', 'Y').to_euler()


def evaluated_points(bpy, name):
    dg = bpy.context.evaluated_depsgraph_get()
    ob = bpy.data.objects[name].evaluated_get(dg)
    best = None
    for inst in dg.object_instances:
        if inst.object.original.name == name and inst.object.type == 'CURVES':
            best = inst.object.data
    cu = best if best is not None else ob.data
    n = len(cu.points); P = np.zeros(n * 3, np.float32); cu.attributes['position'].data.foreach_get('vector', P)
    off = np.zeros(len(cu.curves) + 1, np.int32); cu.curve_offset_data.foreach_get('value', off)
    return P.reshape(-1, 3), off


def ref_crop(ref_dir, anchor_run, view, centre_hh, width_hh, size):
    """The reference's crop for the same window, registered as tools/hair/updo3d/partrender.py does it (the scale
    from the cameras' mm per pixel, the shift from the hair's top row and middle on our own full render)."""
    from PIL import Image
    OUR_MM = 1.5 * 219.0 / 600; REF_MM = 0.3986
    def anchor(path, mmpx):
        a = np.asarray(Image.open(path).convert('L')).astype(float)
        hair = a < 70; hair[:60] = False
        rows = np.flatnonzero(hair.sum(1) > 12); top = rows.min()
        band = hair[top:top + int(40 / mmpx)]; cs = band.sum(0); cols = np.flatnonzero(cs > 0.3 * cs.max())
        return top, 0.5 * (cols.min() + cols.max())
    a = math.radians(VIEWS[view]); right = np.array([math.cos(a), math.sin(a), 0.0])
    px = 1.5 / 600
    cx = (centre_hh @ right + 0.75) / px; cy = (1.2 - centre_hh[2]) / px; half = 0.5 * width_hh / px
    ty_o, tx_o = anchor(os.path.join(anchor_run, 'strands-full-%s.png' % view), OUR_MM)
    ty_r, tx_r = anchor(os.path.join(ref_dir, view + '.png'), REF_MM)
    s = OUR_MM / REF_MM
    box = (tx_r + (cx - half - tx_o) * s, ty_r + (cy - half - ty_o) * s, tx_r + (cx + half - tx_o) * s, ty_r + (cy + half - ty_o) * s)
    return Image.open(os.path.join(ref_dir, view + '.png')).convert('RGB').crop(tuple(int(v) for v in box)).resize((size, size), Image.LANCZOS)


LAYER_RGB = dict(capfront=(0.95, 0.55, 0.15), front0=(0.95, 0.30, 0.85), front1=(0.75, 0.25, 0.95), front2=(0.10, 0.85, 0.85), front3=(0.10, 0.60, 0.95), bangs=(0.95, 0.30, 0.85), locks=(0.10, 0.85, 0.85), cap=(0.85, 0.10, 0.10), under=(0.10, 0.25, 0.90), free=(0.95, 0.80, 0.05), bun=(0.10, 0.65, 0.20))     # the colour-coded layer pass


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('guides'); ap.add_argument('out')
    ap.add_argument('--parts', default='bun'); ap.add_argument('--views', default='sideL,back34L,back')
    ap.add_argument('--mode', default='clay'); ap.add_argument('--size', type=int, default=640); ap.add_argument('--samples', type=int, default=48)
    ap.add_argument('--ref', default=None); ap.add_argument('--anchor', default=None)
    a = ap.parse_args()
    import bpy
    from PIL import Image, ImageDraw
    os.makedirs(os.path.join(a.out, 'cache'), exist_ok=True)
    G = dict(np.load(a.guides))
    stages = {}
    skey = key_of(open(a.guides, 'rb').read(), CAP, BUN, FREE, REF, LOCKS, open(__file__, 'rb').read().split(b'def set_view')[0])
    blend = os.path.join(a.out, 'cache', 'scene-%s.blend' % skey)
    t0 = time.time()
    if os.path.exists(blend):
        bpy.ops.wm.open_mainfile(filepath=blend); stages['scene'] = 'cached'
    else:
        build_scene(bpy, G); bpy.ops.wm.save_as_mainfile(filepath=blend); stages['scene'] = 'built %.1f s' % (time.time() - t0)
    counts = {}
    names = [n for n in ('cap', 'capfront', 'bun', 'free', 'under', 'bangs', 'locks', 'front0', 'front1', 'front2', 'front3') if n in bpy.data.objects]
    for part in names:
        f = os.path.join(a.out, 'cache', 'eval-%s-%s.npz' % (part, skey))
        if not os.path.exists(f):
            t1 = time.time(); P, off = evaluated_points(bpy, part); np.savez_compressed(f, P=P, off=off)
            stages['eval_' + part] = 'built %.1f s' % (time.time() - t1)
        else:
            off = np.load(f)['off']; stages['eval_' + part] = 'cached'
        counts[part] = int(len(off) - 1)
    sc = bpy.context.scene; sc.cycles.samples = a.samples
    centre = G['bun_centre']; R = float(G['bun_radius'])
    sheets = []
    for part in a.parts.split(','):
        for name in names:
            ob = bpy.data.objects[name]; ob.hide_render = not (part == 'all' or part == name)
            ob.data.materials[0], ob.data.materials[1] = (ob.data.materials[0], ob.data.materials[1])
            mats = [m.name for m in ob.data.materials]
            wantm = 'clay_hair' if a.mode == 'clay' else 'hair'
            if a.mode == 'layers':
                # colour-coded pass: each layer its own flat colour, so which layer is in front reads directly
                lm = bpy.data.materials.get('layer_' + name)
                if lm is None:
                    lm = bpy.data.materials.new('layer_' + name); lm.use_nodes = True; nt = lm.node_tree; nt.nodes.clear()
                    e = nt.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value = (*LAYER_RGB[name], 1.0)
                    o_ = nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(e.outputs[0], o_.inputs[0])
                    ob.data.materials.append(lm)
                k_ = [m.name for m in ob.data.materials].index(lm.name)
                if k_ != 0:
                    m0 = ob.data.materials[0]; ob.data.materials[0] = lm; ob.data.materials[k_] = m0
                continue
            if mats[0] != wantm:
                m0, m1 = ob.data.materials[0], ob.data.materials[1]; ob.data.materials[0] = m1; ob.data.materials[1] = m0
        if part == 'bun':
            c, width = centre, 2 * R + 0.036
        else:
            c, width = np.array([0.0, 0.02, 0.105]), 0.34
        row = []
        for v in a.views.split(','):
            rkey = key_of(skey, part, v, a.mode, a.size, a.samples, list(np.round(c, 5)), width)
            png = os.path.join(a.out, 'cache', '%s-%s-%s-%s.png' % (part, v, a.mode, rkey))
            if not os.path.exists(png):
                t1 = time.time(); set_view(bpy, VIEWS[v], c, width, a.size)
                sc.render.filepath = png; bpy.ops.render.render(write_still=True)
                stages['render_%s_%s' % (part, v)] = 'built %.1f s' % (time.time() - t1)
            else:
                stages['render_%s_%s' % (part, v)] = 'cached'
            ours = Image.open(png).convert('RGB')
            ref = ref_crop(a.ref, a.anchor, v, c / M_PER_HH, width / M_PER_HH, a.size) if a.ref and a.anchor else None
            row.append((v, ref, ours))
        W = sum(a.size + 8 for _ in row) + 8; rows = 2 if row[0][1] is not None else 1
        S = Image.new('RGB', (W, rows * (a.size + 18) + 8), 'white'); dr = ImageDraw.Draw(S)
        for k, (v, ref, ours) in enumerate(row):
            x = 8 + k * (a.size + 8); y = 4
            if ref is not None:
                dr.text((x, y), 'reference ' + v, fill=(140, 30, 30)); S.paste(ref, (x, y + 14)); y += a.size + 18
            dr.text((x, y), 'Blender hair curves, %s only, %s' % (part, v), fill=(140, 30, 30)); S.paste(ours, (x, y + 14))
        f = os.path.join(a.out, '%s-%s.png' % (part, a.mode)); S.save(f); sheets.append(f)
    rep = dict(blender=bpy.app.version_string, hairs=counts, sheets=sheets, stages=stages, total_s=round(time.time() - t0, 1),
               settings=dict(cap=CAP, bun=BUN, free=FREE))
    json.dump(rep, open(os.path.join(a.out, 'build.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
