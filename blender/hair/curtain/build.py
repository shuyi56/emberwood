"""Curtain bangs in Blender: guide curves (and later the grown hair) on the clay head and mannequin, rendered in Cycles.

    python3 blender/hair/curtain/build.py GUIDES.npz OUT_DIR [--mode guides|hair] [--views front,side,back,front34L]
                                          [--size 640] [--samples 16]

Needs bpy (pip install bpy; Blender 5.3). Guides come from guides.py. In guides mode each design part is its own
Curves object in a flat colour (the draft colour pass: bangs, face frame, front long, back long), drawn 0.5 mm thick
so the lines read; roots as small spheres. Stages are cached under OUT/cache: the scene .blend (keyed on the guides
file and this code) and each render (keyed on the scene, view, size and samples).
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
VIEWS = {'front': 0, 'front34L': 325, 'sideL': 270, 'back34L': 215, 'back': 180, 'sideR': 90, 'front34R': 35}
PART_COL = [(0.85, 0.15, 0.15), (0.95, 0.62, 0.08), (0.12, 0.50, 0.90), (0.25, 0.68, 0.30)]   # bang, frame, front, back
CLAY = (0.78, 0.74, 0.70)


def h(*parts):
    m = hashlib.md5()
    for p in parts:
        m.update(p if isinstance(p, bytes) else repr(p).encode())
    return m.hexdigest()[:16]


def mesh(bpy, name, V, F, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in V], [], [tuple(int(i) for i in f) for f in F])
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
    ob.data.materials.append(mat)
    return ob


def material(bpy, name, col, rough=0.6):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough
    return m


def curves(bpy, name, G, radius, mat, taper=None):
    """A Curves object from a (g, n, 3) NaN-padded array. taper (tip factor, over fraction): each curve's radius falls
    to radius * tip factor over that last fraction of its points."""
    lens = [int((~np.isnan(g[:, 0])).sum()) for g in G]
    cv = bpy.data.hair_curves.new(name) if hasattr(bpy.data, 'hair_curves') else bpy.data.curves_new(name)
    cv.add_curves(lens)
    P = np.concatenate([g[:n] for g, n in zip(G, lens)])
    cv.position_data.foreach_set('vector', P.ravel())
    if 'radius' not in cv.attributes:
        cv.attributes.new('radius', 'FLOAT', 'POINT')
    rad = np.full(len(P), radius)
    if taper:
        u = np.concatenate([np.linspace(0, 1, n) for n in lens])
        rad = rad * (1 - (1 - taper[0]) * np.clip((u - (1 - taper[1])) / taper[1], 0, 1))
    cv.attributes['radius'].data.foreach_set('value', rad)
    ob = bpy.data.objects.new(name, cv); bpy.context.collection.objects.link(ob)
    cv.materials.append(mat)
    return ob


# Hair from the guides, Blender's own workflow (docs/hair/blender-hair-tools.md): Interpolate Curves grows every hair
# from its nearest guides moved to its root, with the side of the part as the group id so no hair takes a guide from
# across the part (updo b31 to b33); two Clump levels on the interpolation's own guide map (b30), 0.2 and 0.3 on a
# smooth lifted layer (b44: 0.35 split it into strings); noise at a long wavelength only and small (b25: noise drifts
# styled hair); Trim feathers the ends; an 80 um shaft (radius 0.04 mm).
HAIR = dict(neighbors=4, clump1=dict(mm=8.0, factor=0.2, shape=0.5, tip_mm=1.5), clump2=dict(mm=3.0, factor=0.3, shape=0.6, tip_mm=0.6),
            noise_mm=0.3, noise_scale=18.0, trim_mm=10.0, radius_mm=0.04,
            # h21, John: "you get the sharp finish by a few sharp locks that flick" (after the h18 gather and h19/h20 cut
            # rounds, reverted to h17). A few locks per side, picked among the outer, longest hair that makes the flick
            # (nearest guide in the top 40% by length), spaced apart (farthest-point, seeded); each takes the hairs within
            # r mm of its centre root, drawn into one tapered point toward the tip (clump factor ramped from 'start' of
            # the length to 'factor' at the tip, tip spread 0). Count from the photo: about four pointed flick tips a side.
            # h21b: the locks hid in the sheet. A sharp lock is made by deep point cuts between pieces (Free Salon Education:
            # "a deep point cut into the ends of skinny sections"): the hair outside the locks is cut back up to 'deep'
            # mm (random, so the edge stays soft) and the lock hairs keep their full length, so they stand out as points;
            # then each lock's last 'curl_mm' flicks up by 'curl_deg' (the photo's locks turn up at the tip).
            locks=dict(n=0, r=3.5, factor=0.95, shape=0.85, start=0.55, seed=20261221, deep=18.0, curl_deg=70.0, curl_mm=30.0, front_r=0.0, front_cut=45.0))
# h28 (John: wispy ends like the reference): the side locks' tips no longer meet in one point: tip spread 3 mm and
# each lock hair cut back up to 10 mm (random), so the point breaks into staggered wisps.
LOCK_WISP = dict(tip_mm=3.0, cut_mm=10.0)
# h30 (sharp-ends research, front_locks.py's notes): the outer locks thin out instead of being squeezed evenly. Clump
# factor back to 0.95 but shape 0.85, so it bites only near the tip; tip spread 1 mm; each lock hair cut back
# 0.35 * 60 mm * r^2 (the same experimental fraction, on the 60 mm the locks turn over); 8% of lock hairs stray
# (stay in the sheet).
LOCK_WISP = dict(tip_mm=1.0, cut_frac=0.35, free_mm=60.0, cut_pow=2.0, stray=0.08)
# h29, John: "the gather is too strong, less like rods": the side locks' clump factor 1.0 -> 0.6 and shape 0.9 -> 0.6
# (the group's own default is 0.5), so a lock draws its hairs together only partly and mostly near the end.
# h31, John: "get rid of the spiky ends". The outer locks' thin upward horns are off (n 8 -> 0); the sheet goes back
# to its h17 10 mm random trim; the front locks (front_locks.py) stay.
# h32, John: "go back to the old baseline without any flicks then do the sharp ends properly". The baseline is h17: the
# sheet alone (outer locks n 0, no front locks: build from g17's guides.npz). Its ends are made sharp on the sheet's own
# hair, by the research's recipe (front_locks.py h30 notes), with no added locks and no curl:
#  * clumping that bites only near the tip (XGen Clump Scale ramp; Blender Clump Shape 0.85), so the fall stays a
#    smooth sheet and the ends break into pieces: pieces every 9 mm, and smaller ones every 3 mm inside them (Houdini
#    fractal clumping);
#  * staggered lengths (XGen Cut): each hair cut back cut_frac * free_mm * r^2, 0.35 EXPERIMENTAL as before, so each
#    piece thins to a few hairs at its tip;
#  * strays (Houdini stray rate): 8% of hairs join no clump;
#  * strands taper to the tip (Set Hair Curve Profile, already on).
# Measured (h32 tests, median distance from a hair to its piece's centre hair, at 120 / 60 / 20 / 0 mm before its own
# tip; unclumped 2.7 mm): shape 0.85 -> 2.7 / 2.5 / 2.0 / 1.4 (too late, most of it is cut off by the stagger);
# shape 0.6 -> 2.6 / 1.9 / 1.2 / 0.8 (loose in the fall, tight at the end): used. Preserve Length must stay off: on, the
# hairs are pushed back out (2.1 to 3.5 mm at the tip). The clump goes before the cut, so hairs end along the piece.
SHARP = dict(clump1=dict(mm=9.0, factor=1.0, shape=0.6, tip_mm=0.5), clump2=dict(mm=3.0, factor=0.5, shape=0.6, tip_mm=0.3),
             cut_frac=0.35, free_mm=60.0, cut_pow=2.0, stray=0.08)
# h74 round 2 (tried, reverted): the bang's tip pieces gathered half way (clump1 factor 0.5) and a shorter stagger
# (cut_frac 0.15). The tips fanned out past the cheek's outline and read paler: the gather was holding them together.
# h25: the h24 front lock (front_r 5) curled back up inside the curtain; off. The front flicks are front_locks.py.
# h22, John on h21: "more upwards flick". The locks' end turn doubled, 35 -> 70 deg over the same 30 mm (a quarter turn
# of a 2 in round brush is 39 mm of arc at 90 deg, so this stays inside one brush wrap).
# h23, John: "add more locks that flick": 4 -> 8 a side (still spread by their guides' tips, farthest-point).
HAIR_LIB = 'procedural_hair_node_assets.blend'
CROWN_LOCKS = False      # h83: the h70 locks are replaced by flyaways made from the groom's own hair (fly_lift)
HC_Z = 0.62 * 0.219      # guides.HC (head centre) in metres


def curl_ends(N, Lk, geo, sd, c, weight=None):
    """Bend the last c['mm'] of every hair by c['deg'] at constant curvature, outward (sd x, a little forward), keeping
    its length: offset = perp (1 - cos kt)/k + tangent (sin kt / k - t), t the arc past the curl's start."""
    F = c['mm'] / 1000.0; k0 = math.radians(c['deg']) / F
    def math_(op, a, b=None):
        n = N.new('ShaderNodeMath'); n.operation = op
        for i, v in enumerate((a, b)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: Lk.new(v, n.inputs[i])
        return n.outputs[0]
    def vmath(op, a, b=None, sc=None):
        n = N.new('ShaderNodeVectorMath'); n.operation = op
        Lk.new(a, n.inputs[0])
        if b is not None:
            if isinstance(b, tuple): n.inputs[1].default_value = b
            else: Lk.new(b, n.inputs[1])
        if sc is not None:
            if isinstance(sc, (int, float)): n.inputs['Scale'].default_value = sc
            else: Lk.new(sc, n.inputs['Scale'])
        return n.outputs['Value'] if op in ('DOT_PRODUCT', 'LENGTH') else n.outputs['Vector']
    sp = N.new('GeometryNodeSplineParameter'); sl = N.new('GeometryNodeSplineLength')
    t = math_('MAXIMUM', math_('SUBTRACT', sp.outputs['Length'], math_('SUBTRACT', sl.outputs['Length'], F)), 0.0)
    # h20 fix: one frame per hair, the tangent where its curl starts (each point's own tangent made kinks, turns of 50
    # to 117 deg instead of 71)
    ix = N.new('GeometryNodeInputIndex'); od = N.new('GeometryNodeFieldOnDomain'); od.data_type = 'INT'; od.domain = 'CURVE'
    Lk.new(ix.outputs[0], od.inputs[0])
    sc_ = N.new('GeometryNodeSampleCurve'); sc_.mode = 'LENGTH'; sc_.use_all_curves = False
    Lk.new(geo, sc_.inputs['Curves']); Lk.new(math_('MAXIMUM', math_('SUBTRACT', sl.outputs['Length'], F), 0.0), sc_.inputs['Length'])
    Lk.new(od.outputs[0], sc_.inputs['Curve Index'])
    T = vmath('NORMALIZE', sc_.outputs['Tangent'])
    k = k0 if weight is None else math_('MAXIMUM', math_('MULTIPLY', weight, k0), 1e-4)     # h21: per-hair bend (locks only)
    out = N.new('FunctionNodeInputVector'); out.vector = (float(sd) * c.get('out', 1.0), -c['forward'], c.get('up', 0.0))
    perp = vmath('NORMALIZE', vmath('SUBTRACT', out.outputs[0], vmath('SCALE', T, sc=vmath('DOT_PRODUCT', out.outputs[0], T))))
    kt = math_('MULTIPLY', t, k)
    a = math_('DIVIDE', math_('SUBTRACT', 1.0, math_('COSINE', kt)), k)
    b = math_('SUBTRACT', math_('DIVIDE', math_('SINE', kt), k), t)
    off = vmath('ADD', vmath('SCALE', perp, sc=a), vmath('SCALE', T, sc=b))
    spn = N.new('GeometryNodeSetPosition'); Lk.new(geo, spn.inputs['Geometry']); Lk.new(off, spn.inputs['Offset'])
    return spn.outputs[0]


# h82 (John: "How do you give the roots well defined lines like the reference", then "Yes"). On curtain.jpg the hair
# leaves the part in parallel comb bands with a light/dark step between them; ours scattered every root evenly and
# clumped only toward the tips (Shape 0.5 to 0.6), so the top read as an even haze. Measured on curtain.jpg (rows y 250
# to 300 just below the part, both sides, 1.74 px per mm): band spacing 4.9 to 6.9 mm along the row (about 5 mm across
# the flow), luminance contrast between bands 7 to 12 levels of about 150 (std, 5 to 8%). So every root joins a comb
# band COMB_MM across that gathers it COMB_FACTOR of the way along its whole length (Clump Hair Curves, Shape 0:
# constant influence), and each band carries one tone, the hair colour scaled by 1 +- COMB_TONE / 2 (a uniform draw
# of width 0.24 has a std of 7%). Spacing and contrast MEASURED; the factor EXPERIMENTAL. Real hair varies in melanin
# from lock to lock (Principled Hair's Random Color input is per hair; here it is per band, so a band reads as one).
COMB_MM, COMB_FACTOR, COMB_SHAPE, COMB_TONE = 5.0, 0.35, 0.0, 0.24
# round 2: Shape 0 moved the roots too (constant influence from the root), so the part's edge broke into teeth with
# scalp between the bands. A hair leaves its own follicle and the comb gathers it a few mm out: Shape 0.1 (influence
# t^0.11, two thirds of the gather 2% along the hair, none at the root).
COMB_SHAPE = 0.1


def comb_attrs(me, cr, seed):
    ci = clump_index(cr, COMB_MM, seed)
    u = np.random.default_rng(seed + 1).random(len(cr))
    at = me.attributes.new('comb_idx', 'INT', 'POINT'); at.data.foreach_set('value', ci.astype(np.int32))
    at = me.attributes.new('band', 'FLOAT', 'POINT'); at.data.foreach_set('value', u[ci].astype(np.float32))


def height_w(N, Lk):
    """v46h: 1 above HYBRID_Z_M[1], 0 below HYBRID_Z_M[0], linear between: the old look's share at a point."""
    pos = N.new('GeometryNodeInputPosition'); sp = N.new('ShaderNodeSeparateXYZ'); Lk.new(pos.outputs[0], sp.inputs[0])
    mr = N.new('ShaderNodeMapRange'); mr.clamp = True
    mr.inputs['From Min'].default_value = HYBRID_Z_M[0]; mr.inputs['From Max'].default_value = HYBRID_Z_M[1]
    mr.inputs['To Min'].default_value = 0.0; mr.inputs['To Max'].default_value = 1.0
    Lk.new(sp.outputs['Z'], mr.inputs['Value'])
    return mr.outputs['Result']


def comb_lines(N, Lk, groups, o, mm):
    """After Interpolate Curves: keep each hair's band tone on the curve, and gather it onto its comb band."""
    def nattr(name, typ='FLOAT'):
        na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = typ; na.inputs['Name'].default_value = name; return na.outputs['Attribute']
    st = N.new('GeometryNodeStoreNamedAttribute'); st.data_type = 'FLOAT'; st.domain = 'CURVE'; st.inputs['Name'].default_value = 'band'
    Lk.new(o, st.inputs['Geometry']); Lk.new(nattr('band'), st.inputs['Value']); o = st.outputs[0]
    cn = N.new('GeometryNodeGroup'); cn.node_tree = groups['Clump Hair Curves']
    for kk, v in {'Shape': COMB_SHAPE, 'Tip Spread': 0.0, 'Guide Distance': COMB_MM * mm, 'Existing Guide Map': False,
                  'Preserve Length': False, 'Seed': 960}.items():
        cn.inputs[kk].default_value = v
    Lk.new(o, cn.inputs[0])
    fm = N.new('ShaderNodeMath'); fm.operation = 'MULTIPLY'; fm.inputs[0].default_value = COMB_FACTOR; Lk.new(nattr('keep'), fm.inputs[1])
    if HYBRID:
        fh = N.new('ShaderNodeMath'); fh.operation = 'MULTIPLY'; Lk.new(fm.outputs[0], fh.inputs[0]); Lk.new(height_w(N, Lk), fh.inputs[1]); fm = fh
    Lk.new(fm.outputs[0], cn.inputs['Factor']); Lk.new(nattr('comb_idx', 'INT'), cn.inputs['Guide Index'])
    return cn.outputs[0]


# h83 (John: "do the flyaways properly in blender they don't look correct too random research how to get that
# effect"). Groomers make flyaways from the groom's own hair: a small percentage of the hairs is pushed off the mass
# (3ds Max Hair and Fur's Flyaway rollout: Percent, Strength, Mess; XGen's flyaway and stray settings), so they keep
# the comb's direction. The h70 locks were separate paths with random tilt and twist (+-25 deg), which is what reads
# as random. Measured on curtain.jpg's crown (250..500 x 160..260 at 4x, 1.74 px per mm): about 10 single hairs a
# side, leaving the part and arching out the way the hair is combed, peaking about 6 mm (4 to 9) over the mass and
# lying back on it 30 to 40 mm from the root. So FLY_N long hairs a side rooted within FLY_PART_MM of the part on the
# top of the head are lifted along the scalp's normal by a sine bump over their first FLY_SPAN_MM (Set Position on
# the spline length: zero at the root, the peak at mid-span, back on the mass), each with its own rise and span drawn
# from the measured ranges. Counts, rise and span MEASURED; the sine profile EXPERIMENTAL.
FLY_N, FLY_PART_MM, FLY_RISE_MM, FLY_SPAN_MM = 10, 15.0, (4.0, 9.0), (30.0, 45.0)
# Dark roots at the part: curtain.jpg's hair within about 10 mm of the part is 0.67 of the mass's brightness (rows y
# 240 to 300: 74 to 90 against 110 to 130), easing back over the next 5 mm. MEASURED.
ROOT_DARK, ROOT_DARK_MM = 0.67, (8.0, 15.0)
# round 2: (1) the first picks lay 65 to 73 mm behind the head's centre, over the back, out of the front view's
# outline; the photo's flyaways stand on the top's outline seen from the front, so the roots are now taken within
# 25 mm of y 5 mm (the top of the head). (2) Scaling the colour by 0.67 darkened the rendered roots only 5 to 8% (the
# white R lobe is not tinted); the colour is now scaled by 0.35 so the render reaches the photo's 0.67. EXPERIMENTAL
# factor, checked by measuring the render.
FLY_Y_MM = (5.0, 25.0)
ROOT_DARK = 0.35


def fly_attrs(me, cr, seed, hc_z):
    """Pick FLY_N roots a side near the part on the top of the head, spaced apart; each gets a rise, span and normal."""
    rng = np.random.default_rng(seed)
    cand = np.where((np.abs(cr[:, 0]) < FLY_PART_MM / 1000) & (cr[:, 2] > hc_z + 0.04) & (np.abs(cr[:, 1] - FLY_Y_MM[0] / 1000) < FLY_Y_MM[1] / 1000))[0]
    pick = []
    for i in rng.permutation(cand):
        if all(np.linalg.norm(cr[i] - cr[j]) > 0.008 for j in pick):
            pick.append(i)
        if len(pick) >= FLY_N: break
    fly = np.zeros(len(cr)); fly[pick] = 1.0
    rise = rng.uniform(*FLY_RISE_MM, len(cr)) / 1000; span = rng.uniform(*FLY_SPAN_MM, len(cr)) / 1000
    for an, v in (('fly', fly), ('fly_rise', rise), ('fly_span', span)):
        at = me.attributes.new(an, 'FLOAT', 'POINT'); at.data.foreach_set('value', v.astype(np.float32))
    return len(pick)


def fly_lift(N, Lk, o, hc):
    """Lift the fly hairs off the mass: offset = n * fly * rise * sin(pi * min(s / span, 1)), n from the head centre."""
    def nattr(name):
        na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = 'FLOAT'; na.inputs['Name'].default_value = name; return na.outputs['Attribute']
    def m(op, a, b=None):
        n = N.new('ShaderNodeMath'); n.operation = op
        for i, v in enumerate((a, b)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: Lk.new(v, n.inputs[i])
        return n.outputs[0]
    sp = N.new('GeometryNodeSplineParameter')
    t = m('MINIMUM', m('DIVIDE', sp.outputs['Length'], nattr('fly_span')), 1.0)
    amp = m('MULTIPLY', m('MULTIPLY', m('SINE', m('MULTIPLY', t, math.pi)), nattr('fly_rise')), nattr('fly'))
    pos = N.new('GeometryNodeInputPosition')
    sub = N.new('ShaderNodeVectorMath'); sub.operation = 'SUBTRACT'; Lk.new(pos.outputs[0], sub.inputs[0]); sub.inputs[1].default_value = hc
    nn = N.new('ShaderNodeVectorMath'); nn.operation = 'NORMALIZE'; Lk.new(sub.outputs['Vector'], nn.inputs[0])
    sc = N.new('ShaderNodeVectorMath'); sc.operation = 'SCALE'; Lk.new(nn.outputs['Vector'], sc.inputs[0]); Lk.new(amp, sc.inputs['Scale'])
    spn = N.new('GeometryNodeSetPosition'); Lk.new(o, spn.inputs['Geometry']); Lk.new(sc.outputs['Vector'], spn.inputs['Offset'])
    return spn.outputs[0]


def store_len(N, Lk, o):
    """Each hair's length on the curve (for the root shade in the shader)."""
    sl = N.new('GeometryNodeSplineLength')
    st = N.new('GeometryNodeStoreNamedAttribute'); st.data_type = 'FLOAT'; st.domain = 'CURVE'; st.inputs['Name'].default_value = 'hlen'
    Lk.new(o, st.inputs['Geometry']); Lk.new(sl.outputs['Length'], st.inputs['Value'])
    return st.outputs[0]


def clump_index(cr, spacing_mm, seed):
    """Each root's clump centre (an index into cr): centres picked greedily at least spacing_mm apart (seeded order),
    every root joined to its nearest. Explicit, because the hair group's own guide map (from Guide Distance) clumped
    weakly here: at factor 1 the hairs' spacing near the tip only halved (h32 test), while an explicit Guide Index
    brought a lock's tips within 0.7 mm (h21d)."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed); order = rng.permutation(len(cr)); pick = []
    for i in order:
        if not pick or np.min(np.linalg.norm(cr[pick] - cr[i], axis=1)) >= spacing_mm / 1000:
            pick.append(int(i))
    _, j = cKDTree(cr[pick]).query(cr)
    return np.array(pick)[j]


def lock_weights(d, sd, cr, L):
    """Per child root: its weight in a lock (1 at the centre, falling to 0 at r mm) and 1 on each lock's centre."""
    G, S, R = d['guides'], d['side'], d['roots']
    gi = np.where(S == sd)[0]
    if L['n'] == 0:                                   # h31: no outer locks
        z = np.zeros(len(cr))
        return z, z, np.arange(len(cr)), z.astype(bool)
    # h21c: spread the locks by where they END, not where they grow (spread by root, all four ended on the bell's tip):
    # farthest-point over the guides' tips in the front view, from the outermost; each lock's centre is the child
    # root nearest its guide's root
    tips = np.array([G[i][np.isfinite(G[i][:, 0])][-1] for i in gi])[:, [0, 2]]
    sel = [int(np.argmax(sd * tips[:, 0]))]
    for _ in range(L['n'] - 1):
        dd = np.min(np.linalg.norm(tips[:, None] - tips[sel][None], axis=2), axis=1)
        sel.append(int(np.argmax(dd)))
    pick = [int(np.argmin(np.linalg.norm(cr - R[gi[j]], axis=1))) for j in sel]
    # h24, John: "one on the front". A lock at the curtain's front edge (the front of the part), cut shorter so it ends
    # and flicks over the cheek in front of the face instead of inside the flick with the rest
    fr = gi[np.argmin(np.abs(R[gi, 0]) * 10 + R[gi, 2])]
    front = int(np.argmin(np.linalg.norm(cr - R[fr] - np.array([sd * 0.004, 0, 0]), axis=1)))
    if L.get('front_r'):
        pick = [front] + [p for p in pick if np.linalg.norm(cr[p] - cr[front]) > 0.006]
    else:
        front = -1                                    # h25: replaced by front_locks.py
    dist = np.min(np.linalg.norm(cr[:, None, :] - cr[pick][None], axis=2), axis=1) * 1000
    near_front = (np.argmin(np.linalg.norm(cr[:, None, :] - cr[pick][None], axis=2), axis=1) == 0) & (front >= 0)
    w = (dist < np.where(near_front, L.get('front_r', L['r']), L['r'])).astype(float)      # h21d: whole lock at full weight (a falloff left its edge hairs unclumped and curled less: tips 9 to 15 mm apart)
    g = np.zeros(len(cr)); g[pick] = 1
    # h21d: each lock hair's centre as an explicit guide index (the group's own guide map, from the mask, sent the
    # inner front lock's hairs to an outer centre: tips at x 101 mm beside neighbours ending at 67 mm)
    gidx = np.array(pick)[np.argmin(np.linalg.norm(cr[:, None, :] - cr[pick][None], axis=2), axis=1)]
    gidx = np.where(w > 0, gidx, np.arange(len(cr)))
    fw = (gidx == front) & (w > 0)
    return w, g, gidx, fw


def load_hair_groups(bpy):
    """Blender's essentials hair node groups, appended once."""
    want = ['Clump Hair Curves', 'Hair Curves Noise', 'Set Hair Curve Profile', 'Trim Hair Curves', 'Roll Hair Curves']
    if all(w in bpy.data.node_groups for w in want):
        return
    lib = os.path.normpath(os.path.join(os.path.dirname(bpy.__file__), '..', '..', '..', 'datafiles', 'assets', 'nodes', HAIR_LIB))
    if not os.path.exists(lib):
        import glob
        lib = (glob.glob('/usr/local/lib/python3*/*-packages/bpy/*/datafiles/assets/nodes/' + HAIR_LIB) + [lib])[0]
    with bpy.data.libraries.load(lib) as (src, dst):
        dst.node_groups = [n for n in src.node_groups if n in want]


def hair_bangs(bpy, d, P=HAIR):
    lib = os.path.normpath(os.path.join(os.path.dirname(bpy.__file__), '..', '..', '..', 'datafiles', 'assets', 'nodes', HAIR_LIB))
    if not os.path.exists(lib):                                        # bpy installs differ (site- vs dist-packages)
        import glob
        lib = (glob.glob('/usr/local/lib/python3*/*-packages/bpy/*/datafiles/assets/nodes/' + HAIR_LIB) + [lib])[0]
    want = ['Clump Hair Curves', 'Hair Curves Noise', 'Set Hair Curve Profile', 'Trim Hair Curves']
    with bpy.data.libraries.load(lib) as (src, dst):
        dst.node_groups = [n for n in src.node_groups if n in want]
    groups = {g.name: g for g in bpy.data.node_groups if g.name in want}
    mm = 0.001
    hm = material(bpy, 'hairclay', CLAY, 0.5)
    for sd, nm in ((-1, 'bangs_her_right'), (1, 'bangs_her_left')):        # one hair object per side of the part
        sel = (d['side'] == sd) & (d['part'] == 0)              # h37: the bangs' own guides (the long layers are part 1)
        gob = curves(bpy, nm, d['guides'][sel], 0.00004, hm)
        cr = d['child_roots'][d['child_side'] == sd]
        me = bpy.data.meshes.new(nm + '_roots'); me.from_pydata([tuple(p) for p in cr], [], []); me.update()
        lw, lg, lgi, lfw = lock_weights(d, sd, cr, P['locks'])
        at = me.attributes.new('lock_gidx', 'INT', 'POINT'); at.data.foreach_set('value', lgi.astype(np.int32))
        rr = np.random.default_rng(P['locks']['seed'] + 7 + (sd > 0))
        deep = P['locks']['deep'] if P['locks']['n'] else P['trim_mm']     # h31: no locks, the sheet's h17 10 mm random trim
        cut = (1 - lw) * (rr.uniform(0.0, 1.0, len(cr)) * deep + rr.uniform(0, P['trim_mm'], len(cr)) * 0) / 1000
        cut = np.where(lfw, P['locks']['front_cut'] / 1000, cut)
        lw = lw * (rr.random(len(cr)) >= LOCK_WISP['stray']) + (lg > 0)      # strays leave the lock (its centre never does)
        lw = np.clip(lw, 0, 1)
        cut = cut + lw * (1 - lg) * LOCK_WISP['cut_frac'] * LOCK_WISP['free_mm'] * rr.random(len(cr)) ** LOCK_WISP['cut_pow'] / 1000
        keep = np.ones(len(cr))
        if SHARP:
            for k, key in enumerate(('clump1', 'clump2')):
                at = me.attributes.new('cidx%d' % k, 'INT', 'POINT')
                at.data.foreach_set('value', clump_index(cr, SHARP[key]['mm'], 700 + k + (sd > 0)).astype(np.int32))
        if SHARP and not P['locks']['n']:
            keep = (rr.random(len(cr)) >= SHARP['stray']).astype(float)
            cut = SHARP['cut_frac'] * SHARP['free_mm'] * rr.random(len(cr)) ** SHARP['cut_pow'] / 1000
            c0 = clump_index(cr, SHARP['clump1']['mm'], 700 + (sd > 0)); cut[np.unique(c0)] = 0.0      # centre hairs keep their length
        for an, vals in (('lock_w', lw), ('lock_guide', lg), ('lock_cut', cut), ('keep', keep)):
            at = me.attributes.new(an, 'FLOAT', 'POINT'); at.data.foreach_set('value', vals.astype(np.float32))
        comb_attrs(me, cr, 950 + (sd > 0))                                   # h82
        rob = bpy.data.objects.new(nm + '_roots', me); bpy.context.collection.objects.link(rob); rob.hide_render = True
        t = bpy.data.node_groups.new('hair_' + nm, 'GeometryNodeTree')
        t.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
        t.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
        N = t.nodes; Lk = t.links
        gin = N.new('NodeGroupInput'); gout = N.new('NodeGroupOutput')
        oi = N.new('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = rob; oi.transform_space = 'RELATIVE'
        m2p = N.new('GeometryNodeMeshToPoints'); Lk.new(oi.outputs['Geometry'], m2p.inputs['Mesh'])
        ic = N.new('GeometryNodeInterpolateCurves')
        Lk.new(gin.outputs[0], ic.inputs['Guide Curves']); Lk.new(m2p.outputs['Points'], ic.inputs['Points'])
        ic.inputs['Guide Up'].default_value = (0, 0, 1); ic.inputs['Point Up'].default_value = (0, 0, 1)
        ic.inputs['Max Neighbors'].default_value = P['neighbors']
        def grp(name, src, vals):
            n = N.new('GeometryNodeGroup'); n.node_tree = groups[name]
            for k, v in vals.items():
                n.inputs[k].default_value = v
            Lk.new(src, n.inputs[0]); return n.outputs[0]
        o = comb_lines(N, Lk, groups, ic.outputs['Curves'], mm)            # h82
        SH = SHARP
        def nattr0(name):
            na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = 'FLOAT'; na.inputs['Name'].default_value = name; return na.outputs['Attribute']
        for k, c in enumerate((SH['clump1'], SH['clump2']) if SH else (P['clump1'], P['clump2'])):
            cn = N.new('GeometryNodeGroup'); cn.node_tree = groups['Clump Hair Curves']
            for kk, v in {'Shape': c['shape'], 'Tip Spread': c['tip_mm'] * mm, 'Guide Distance': c['mm'] * mm,
                          'Existing Guide Map': (k == 0 and not SH), 'Preserve Length': False, 'Seed': 610 + k}.items():
                cn.inputs[kk].default_value = v
            Lk.new(o, cn.inputs[0])
            if SH:                                         # strays take no part in the clumps
                na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = 'FLOAT'; na.inputs['Name'].default_value = 'keep'
                fm = N.new('ShaderNodeMath'); fm.operation = 'MULTIPLY'; fm.inputs[0].default_value = c['factor']; Lk.new(na.outputs['Attribute'], fm.inputs[1])
                Lk.new(fm.outputs[0], cn.inputs['Factor'])
                gx = N.new('GeometryNodeInputNamedAttribute'); gx.data_type = 'INT'; gx.inputs['Name'].default_value = 'cidx%d' % k
                Lk.new(gx.outputs['Attribute'], cn.inputs['Guide Index'])
            else:
                cn.inputs['Factor'].default_value = c['factor']
            o = cn.outputs[0]
        # the locks: one more clump, only the lock hairs, onto their centre hair, tightening toward the tip
        L = P['locks']
        def nattr(name):
            na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = 'FLOAT'; na.inputs['Name'].default_value = name; return na.outputs['Attribute']
        spn = N.new('GeometryNodeSplineParameter'); mr = N.new('ShaderNodeMapRange'); mr.interpolation_type = 'SMOOTHSTEP'
        mr.inputs['From Min'].default_value = L['start']; mr.inputs['From Max'].default_value = 1.0
        mr.inputs['To Min'].default_value = 0.0; mr.inputs['To Max'].default_value = L['factor']
        Lk.new(spn.outputs['Factor'], mr.inputs['Value'])
        fm = N.new('ShaderNodeMath'); fm.operation = 'MULTIPLY'; fm.inputs[0].default_value = L['factor']; Lk.new(nattr('lock_w'), fm.inputs[1])     # Factor is read per curve: the along-length ramp is the group's Shape
        ln = N.new('GeometryNodeGroup'); ln.node_tree = groups['Clump Hair Curves']
        for k, v in {'Shape': L['shape'], 'Tip Spread': LOCK_WISP['tip_mm'] * mm, 'Guide Distance': 2 * L['r'] * mm, 'Existing Guide Map': False, 'Preserve Length': False, 'Seed': 650}.items():
            ln.inputs[k].default_value = v
        Lk.new(o, ln.inputs[0]); Lk.new(fm.outputs[0], ln.inputs['Factor']); Lk.new(nattr('lock_guide'), ln.inputs['Guide Mask'])
        gx = N.new('GeometryNodeInputNamedAttribute'); gx.data_type = 'INT'; gx.inputs['Name'].default_value = 'lock_gidx'
        Lk.new(gx.outputs['Attribute'], ln.inputs['Guide Index']); o = ln.outputs[0]
        o = grp('Hair Curves Noise', o, {'Distance': P['noise_mm'] * mm, 'Scale': P['noise_scale'], 'Seed': 620, 'Preserve Length': False, 'Cumulative Offset': False})
        sl = N.new('GeometryNodeSplineLength')
        tl = N.new('ShaderNodeMath'); tl.operation = 'SUBTRACT'; Lk.new(sl.outputs['Length'], tl.inputs[0]); Lk.new(nattr('lock_cut'), tl.inputs[1])
        tn = N.new('GeometryNodeGroup'); tn.node_tree = groups['Trim Hair Curves']
        tn.inputs['Replace Length'].default_value = True; tn.inputs['Random Offset'].default_value = 0.0
        Lk.new(o, tn.inputs[0]); Lk.new(tl.outputs[0], tn.inputs['Length']); o = tn.outputs[0]
        o = curl_ends(N, Lk, o, sd, dict(deg=L['curl_deg'], mm=L['curl_mm'], forward=0.2, out=0.5, up=1.0), weight=nattr('lock_w'))
        o = store_len(N, Lk, o)                                              # h83
        o = grp('Set Hair Curve Profile', o, {'Radius': P['radius_mm'] * mm, 'Shape': 0.3})
        sm = N.new('GeometryNodeSetMaterial'); sm.inputs['Material'].default_value = hm
        Lk.new(o, sm.inputs['Geometry']); Lk.new(sm.outputs[0], gout.inputs[0])
        mod = gob.modifiers.new('hair', 'NODES'); mod.node_group = t


    if 'front_lock_strands' in d:                     # h25: the front flicks, separate locks along John's strokes
        for sd, nm in ((-1, 'front_locks_her_right'), (1, 'front_locks_her_left')):
            fl = curves(bpy, nm, d['front_lock_strands'][d['front_lock_side'] == sd], P['radius_mm'] * mm, hm, taper=(0.25, 0.4))

# h37 (John: "Build the hair now"): the long layers from layers.py's lines (part 1), one hair object per side, the same
# node chain as the bangs' sharp ends (h32: two clump sizes on an explicit guide index, strays, the thinned cut), so
# the long hair's ends finish the way John accepted on the bangs. Clumps larger on long hair: EXPERIMENTAL.
# h52 (John: "Add the inward curving locks now"): the reference's layer ends are separate locks 20 to 30 mm wide where
# they start, each tapering to a point. clump1 is that lock: roots within 24 mm gathered fully onto their centre hair
# toward the tip (was 14 mm at 0.8, which read as a soft feathered edge). Width REF (layered2.png); shape EXPERIMENTAL.
LAYERS = dict(neighbors=4, clump1=dict(mm=24.0, factor=1.0, shape=0.6, tip_mm=0.8), clump2=dict(mm=4.0, factor=0.5, shape=0.6, tip_mm=0.4),
              cut_frac=0.35, free_mm=90.0, cut_pow=2.0, stray=0.06, noise_mm=0.6, noise_scale=10.0, radius_mm=0.04)


BACK_LOCK = 0.3
PLAIN_LOCK_MM = 8.0      # v25: the updo cap's lock (clump_mm 8, from the reference's 7-11 mm cap ribbons). v20's 13 mm
                         # (curtain.jpg's crease spacing) at 60% left 22-27% of the outer skin empty once the outline held
                         # a third of the hair (v24 cuts)
FRONT_LOCK = 0.35        # v25: the updo cap's clump 0.35 (REF['cap'])
UNDER_DUP_MM = 1.2       # v25: the updo under layer's duplicate spread (REF['under'] dup_mm)


SHARE_MM = 8.0
FRAME_END_Z, FRAME_PIECE_MM = 0.020, 4.75      # h76: the jaw's height (m); a face-frame piece (mm), MEASURED
FRAME_PIECES = False   # h76 tried: the tuft fanned out wider with 4.75 mm pieces; off
# h74 (John on h73's front view, her left cheek circled: "Fill is too thin and get rid of the clumps here"). Front-of-ear
# hair at the cheek (x 45 to 85, z 60 to 110 mm, y < 0): long hairs per 2 mm cell 49 in h71, 25 in h73 (her right 120 to
# 62). Interpolate Curves averages its guides' lengths too, so every long hair that took a shared bang guide was cut to
# the bang's length and given its flick at the cheek: half the fill there ended at the bang's tip, in flicked tufts
# (the clumps). The long hair needs the bang's path and depth, not its end: a shared guide is now the bang's curve less
# its flick (guides.FLICK_MM, 18 mm), then the nearest long guide from that length on, moved onto the bang's end with
# the offset easing off over BANG_CARRY_MM (layers.py), as the face frame carries the fringe's sweep (Sam Villa).
FLICK_M, CARRY_M = 0.018, 0.080


def share_guides(d, sd, bidx, G):
    """Bang guides bidx extended down as long hair (see FLICK_M). Returns a list of one (n, m, 3) NaN-padded array."""
    from scipy.spatial import cKDTree
    lg = [g[~np.isnan(g[:, 0])] for g in G]
    lt = cKDTree(np.array([g[0] for g in lg]))
    out = []
    for b in bidx:
        B = d['guides'][b]; B = B[~np.isnan(B[:, 0])]
        sb = np.r_[0, np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))]
        keep = sb <= max(sb[-1] - FLICK_M, 0.5 * sb[-1]); B = B[keep]; Lb = sb[keep][-1]
        Lg = lg[lt.query(B[0])[1]]
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Lg, axis=0), axis=1))]
        k = int(np.searchsorted(sl, Lb))
        tail = Lg[k:]
        if len(tail) > 1:
            st = sl[k:] - sl[k]
            tail = tail + (B[-1] - tail[0])[None] * np.exp(-st / CARRY_M)[:, None]
            B = np.r_[B, tail[1:]]
        out.append(B)
    m = max(G.shape[1], max(len(c) for c in out))
    A = np.full((len(out), m, 3), np.nan)
    for i, c in enumerate(out): A[i, :len(c)] = c
    if G.shape[1] < m:
        return [A]          # caller pads below
    return [A]


# v08 (John: "Render the groom without any styling now"): HAIR_PLAIN=1 draws the long hair as the interpolated guides
# alone: no comb bands, lock clumps, noise, random trim, flyaway lift, flyaways or bang guides shared in.
PLAIN = os.environ.get('HAIR_PLAIN') == '1'
HAIR_FRAC = float(os.environ.get('HAIR_FRAC', '1'))
# v46h (John: "make it partial, I like the old defined lines for the crown up to the shoulder but the fronts this new
# one"; then "keep all of this", the old render circled from the crown to the shoulder line). HAIR_HYBRID=1 (without
# HAIR_PLAIN) is the old render's own path (h82 comb bands, h52's 24 mm lock, noise, flyaways, the bang system, the
# full hair count) with the lock and the comb bands faded out below the shoulder line, where the v25 soft lock (8 mm
# gathered FRONT_LOCK) takes over. Round 3: round 2 built the old look on the PLAIN path at half count; John: "the
# previous render is far sharper", and the shadow by her cheek read as hair.
HYBRID = os.environ.get('HAIR_HYBRID') == '1'
# v46i's layered hybrid (depth layers apart, grey laid on the outer above the shoulder): John, "46 r3 is better", so off
# by default (HAIR_HYBRID_LAYERS=1 turns it on)
HYB_LAYERS = HYBRID and os.environ.get('HAIR_HYBRID_LAYERS') == '1'
# v46j (John: "read more about how to shape ends to crescent shapes for hair", "in hair nodes"). Traced on curtain.jpg
# along the hair's grain (structure tensor, 25 strands from z -110 down): the chest hair turns a median 94 deg inward
# over its last 112 mm, mean radius 72 mm, ending pointed in and slightly up; the outer long pieces 180 deg over 200 mm
# (radius ~65); the last 30 mm tighter (radius ~35). A roll of the lower section, as a large round brush sets it
# (Estetica's butterfly layers: rolled on a round brush; hairfinder "Basic Concave Layer"). Blender's Roll Hair Curves
# rolls each hair from the tip: length and radius MEASURED, taper (the tightening at the tip) and random EXPERIMENTAL.
CRESCENT_ROLL = os.environ.get('HAIR_CRESCENT', '1') == '1'
CRESCENT_ROLL_MM, CRESCENT_RADIUS_MM, CRESCENT_TAPER, CRESCENT_RANDOM = 112.0, 72.0, 0.5, 0.1
# round 4 (John: "ends need a big sweep", the round-1 crop: small tight arcs at the collarbone): the photo's long outer
# pieces, 180 deg over about 200 mm at radius 58-68 (traced, 6 strands): each hair rolls over its whole length below the
# shoulder top, up to 200 mm, at radius 65 (MEASURED); no taper (the tight tip read as small curls)
CRESCENT_ROLL_MM, CRESCENT_RADIUS_MM, CRESCENT_TAPER = 200.0, 65.0, 0.0
# round 2 (John: "do the same for the shoulder hair as well, carve"; "too thin"): the shoulder hair rolls too (its guide
# at z -50 in front of y +20 mm, so all but the back), its roots doubled CRESCENT_DUP times (EXPERIMENTAL), and the
# rolled hair gathered first into pieces CRESCENT_PIECE_MM wide (curtain.jpg's chest creases every 10-16 mm, median 13,
# MEASURED v20), so each piece rolls as one crescent
CRESCENT_FRONT_Y_M = 0.020
CRESCENT_DUP = 0   # round 3 (John: "can you change thickness without growing more hair"): no doubling, CRESCENT_THICK instead
# the rolled strands' radius x1.5: 120 um across, inside the range of real scalp hair (about 50-120 um; Robbins,
# Chemical and Physical Behavior of Human Hair), so each strand covers half as much again (EXPERIMENTAL)
CRESCENT_THICK = 1.5
CRESCENT_PIECE_MM, CRESCENT_PIECE_FACTOR = 13.0, 0.8
# v46j locks (John: "show the render now, probably with boosting the density of these locks"): the crescents, locks and
# the grey gathered under the lime are now in the guides (diag/john_locks, crescent_lock, gather_locks, mirror_locks,
# merge_pair), so HAIR_BAKED=1 keeps the chest selection but leaves out the render-time roll and the 13 mm re-clump
# (either would reshape what the guides already hold); the chest hair's roots are doubled once (v25's under-layer
# doubling, CRESCENT_DUP) and its strands kept 1.5x thick, so the locks read as mass. The selection reaches the neck
# locks, which end at z -94..-107 mm (CRESCENT_SEL_Z).
BAKED = os.environ.get('HAIR_BAKED') == '1'
CRESCENT_SEL_Z = -0.085
# BAKED_TIP_MM: tips within it are one lock (the guides' tip invariant is 1.1 mm; 3 mm chains a lock's members).
# BAKED_PICK_MM: a hair picks its lock among the guides rooted within this of its nearest guide root (the three depth
# layers share a root; 1.2 mm = UNDER_DUP_MM). BAKED_LOCK: the chest gather, 0.9 (EXPERIMENTAL; the soft lock's 0.35
# left the locks as one sheet in the section cuts).
BAKED_TIP_MM, BAKED_PICK_MM, BAKED_LOCK = 3.0, 1.2, 0.9
BAKED_LOCK = float(os.environ.get('BAKED_LOCK', BAKED_LOCK))
# the old 24 mm lock's cap on the front chest hair above the shoulder (0.3 = BACK_LOCK; John 09:25 "declump")
CHEST_OLD_LOCK = float(os.environ.get('CHEST_OLD_LOCK', '0.3'))
BAKED_SINGLE = os.environ.get('BAKED_SINGLE') == '1'
# Lock-end shaping with Blender's own hair tools (John: "figure out how to use blender tools to shape lock ends").
# Clump Hair Curves (Blender manual, Geometry Nodes > Hair > Guides): Shape = the influence along the hair (0 constant,
# 0.5 linear; higher holds the root and gathers the end), Tip Spread = random spread at the tips, Distance Falloff and
# Threshold = hairs farther than Threshold from the lock's centre hair clump less, fading over Falloff (soft lock edges,
# a gathered core). Trim Hair Curves with a per-hair length = point cutting: the lock's hairs cut back in a staggered
# way so the end narrows to a point (XGen Cut; h32's cut_frac recipe). Each knob from the environment for the variant sheet.
LOCK_SHAPE = float(os.environ.get('LOCK_SHAPE', '0.6'))
LOCK_FALLOFF_MM = float(os.environ.get('LOCK_FALLOFF_MM', '0'))
LOCK_THRESH_MM = float(os.environ.get('LOCK_THRESH_MM', '0'))
LOCK_CUT_FRAC = float(os.environ.get('LOCK_CUT_FRAC', '-1'))      # <0: the hybrid's own cut
if BAKED:
    CRESCENT_DUP = int(os.environ.get('HAIR_BAKED_DUP', '1')); CRESCENT_PIECE_FACTOR = 0.0


def _roll_sel(g):
    """v46j: a guide whose hair rolls: it falls in front of the back (y < CRESCENT_FRONT_Y_M at z -50 mm) and ends
    below the shoulder band."""
    j = np.where(g[:, 2] < -0.05)[0]
    return len(j) > 0 and g[j[0], 1] < CRESCENT_FRONT_Y_M and g[-1, 2] < (CRESCENT_SEL_Z if BAKED else HYBRID_Z_M[0])

HYBRID_Z_M = (-0.110, -0.050)   # round 2: John's circle ends at the shoulder line: the old look above -50 mm, the new below -110 (the shoulder top -63..-101, MEASURED)
DEPTH = os.environ.get('HAIR_DEPTH') == '1'      # v10: fill each lock's depth (depth_fill)
LOCKS = os.environ.get('HAIR_LOCKS') == '1'      # v08e: the two clump levels (locks, strands) on the plain groom
# v08h (John: "fix the sharp locks"). Every 24 mm lock met in one 0.8 mm point with all its hairs the same length (PLAIN
# skipped the cut), so each lock ended in a needle. On curtain.jpg a piece ends as a ribbon that thins over its last
# few cm: its hairs end at staggered lengths along it (point cutting; XGen Cut; h32's recipe, cut_frac 0.35 of the
# free 90 mm, r^2) and its tip stays about one 4.75 mm grid tick wide (h76, curtain.jpg 0.475 mm/px). So with LOCKS the
# stagger is on and the lock's tip spread is LOCK_TIP_MM.
LOCK_TIP_MM = 4.75
LOCK_TIP_ENV = float(os.environ.get('LOCK_TIP_MM', '4.75'))


# v10 (John chose "Fill depth per lock"). The guides trace the photo's outline (v08h); a guide is a lock's outer
# layer, not the whole lock. Each hair interpolated from it is given a depth w, uniform in [0, 1], and moved toward the
# head by (1 - w) times its height over the scalp (capped at DEPTH_CAP_MM, the photo's 28-34 mm lift), so the lock fills
# from the scalp to the outline. Hair meshes (Yuksel, Schaefer & Keyser 2009): a bundle grows from the scalp (layer 0)
# to its tip layer and its strands fill the whole cross-section, inner layers set between the scalp and the outer
# surface. On the head the hair moves toward the head centre; as it falls (below HC_Z) the move turns horizontal, toward
# the body's axis, as smooth_sketch's offset does, and it never goes closer than DEPTH_CLEAR_MM to the body.
DEPTH_CAP_MM, DEPTH_CLEAR_MM = 30.0, 2.0


def depth_fill(N, Lk, o, mm):
    import bpy
    pos = N.new('GeometryNodeInputPosition').outputs[0]
    def prox(obj):
        oi = N.new('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = bpy.data.objects[obj]; oi.transform_space = 'RELATIVE'
        gp = N.new('GeometryNodeProximity'); gp.target_element = 'FACES'; Lk.new(oi.outputs['Geometry'], gp.inputs['Target'])
        return gp.outputs['Distance']
    def m(op, a, b):
        n = N.new('ShaderNodeMath'); n.operation = op
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: Lk.new(v, n.inputs[i])
        return n.outputs[0]
    na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = 'FLOAT'; na.inputs['Name'].default_value = 'depth_w'
    dh = prox('head'); db = prox('body')
    mag = m('MINIMUM', dh, DEPTH_CAP_MM * mm)
    mag = m('MINIMUM', mag, m('MAXIMUM', m('SUBTRACT', db, DEPTH_CLEAR_MM * mm), 0.0))
    mag = m('MULTIPLY', mag, m('SUBTRACT', 1.0, na.outputs['Attribute']))
    sx = N.new('ShaderNodeSeparateXYZ'); Lk.new(pos, sx.inputs[0])
    kz = m('MINIMUM', m('MAXIMUM', m('DIVIDE', m('SUBTRACT', sx.outputs['Z'], HC_Z - 0.02), 0.02), 0.0), 1.0)
    cx = N.new('ShaderNodeCombineXYZ')
    Lk.new(m('MULTIPLY', sx.outputs['X'], -1.0), cx.inputs['X']); Lk.new(m('MULTIPLY', sx.outputs['Y'], -1.0), cx.inputs['Y'])
    Lk.new(m('MULTIPLY', m('SUBTRACT', HC_Z, sx.outputs['Z']), kz), cx.inputs['Z'])
    nv = N.new('ShaderNodeVectorMath'); nv.operation = 'NORMALIZE'; Lk.new(cx.outputs[0], nv.inputs[0])
    sv = N.new('ShaderNodeVectorMath'); sv.operation = 'SCALE'; Lk.new(nv.outputs[0], sv.inputs[0]); Lk.new(mag, sv.inputs['Scale'])
    sp = N.new('GeometryNodeSetPosition'); Lk.new(o, sp.inputs['Geometry']); Lk.new(sv.outputs[0], sp.inputs['Offset'])
    return sp.outputs[0]


def push_out(N, Lk, o, mm):
    """v23: hairs inside the body are moved out along its surface normal to PUSH_CLEAR_MM (a groom's collision
    pass, as XGen's collide or a sim's body collider: guides were outside, min 1.1 mm, but 18% of the rendered points in
    front of the shoulders were inside after interpolation and clumping, and read as cut). Nearest point and normal
    from the body mesh (Geometry Proximity, Sample Nearest Surface); signed distance = (p - q) . n."""
    import bpy
    pos = N.new('GeometryNodeInputPosition').outputs[0]
    oi = N.new('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = bpy.data.objects['body']; oi.transform_space = 'RELATIVE'
    gp = N.new('GeometryNodeProximity'); gp.target_element = 'FACES'; Lk.new(oi.outputs['Geometry'], gp.inputs['Target'])
    nrm = N.new('GeometryNodeInputNormal')
    sn = N.new('GeometryNodeSampleNearestSurface'); sn.data_type = 'FLOAT_VECTOR'
    Lk.new(oi.outputs['Geometry'], sn.inputs['Mesh']); Lk.new(nrm.outputs['Normal'], sn.inputs['Value'])
    rel = N.new('ShaderNodeVectorMath'); rel.operation = 'SUBTRACT'; Lk.new(pos, rel.inputs[0]); Lk.new(gp.outputs['Position'], rel.inputs[1])
    dot = N.new('ShaderNodeVectorMath'); dot.operation = 'DOT_PRODUCT'; Lk.new(rel.outputs[0], dot.inputs[0]); Lk.new(sn.outputs['Value'], dot.inputs[1])
    gap = N.new('ShaderNodeMath'); gap.operation = 'SUBTRACT'; gap.inputs[0].default_value = PUSH_CLEAR_MM * mm; Lk.new(dot.outputs['Value'], gap.inputs[1])
    mx = N.new('ShaderNodeMath'); mx.operation = 'MAXIMUM'; Lk.new(gap.outputs[0], mx.inputs[0]); mx.inputs[1].default_value = 0.0
    near = N.new('ShaderNodeMath'); near.operation = 'LESS_THAN'; Lk.new(gp.outputs['Distance'], near.inputs[0]); near.inputs[1].default_value = PUSH_RANGE_MM * mm
    amt = N.new('ShaderNodeMath'); amt.operation = 'MULTIPLY'; Lk.new(mx.outputs[0], amt.inputs[0]); Lk.new(near.outputs[0], amt.inputs[1])
    sv = N.new('ShaderNodeVectorMath'); sv.operation = 'SCALE'; Lk.new(sn.outputs['Value'], sv.inputs[0]); Lk.new(amt.outputs[0], sv.inputs['Scale'])
    sp = N.new('GeometryNodeSetPosition'); Lk.new(o, sp.inputs['Geometry']); Lk.new(sv.outputs[0], sp.inputs['Offset'])
    return sp.outputs[0]


PUSH_CLEAR_MM = 1.5     # v23: the guides' own clearance on the shoulder (min 1.1 mm), MEASURED
PUSH_RANGE_MM = 40.0    # v23: only near the body (deep points far from the surface are not hair on it)


def hair_layers(bpy, d, P=LAYERS):
    if PLAIN and LOCKS:
        # v20 (John: "Locks clump too much still", "mainly the ones in the front"): the 24 mm lock is h52's, measured on
        # layered2.png, another reference. curtain.jpg's front hair below the chin (|x| 70..160 mm, z 40..-120) has
        # dark creases every 10-16 mm (median 13, ten rows) and no background between locks below z -80: an unbroken
        # mass. So the lock is PLAIN_LOCK_MM (MEASURED) and gathers FRONT_LOCK of the way (EXPERIMENTAL), as the back.
        P = dict(P, clump1=dict(P['clump1'], mm=PLAIN_LOCK_MM))
    want = ['Clump Hair Curves', 'Hair Curves Noise', 'Set Hair Curve Profile', 'Trim Hair Curves', 'Roll Hair Curves']
    groups = {g.name: g for g in bpy.data.node_groups if g.name in want}
    mm = 0.001
    hm = bpy.data.materials['hairclay'] if 'hairclay' in bpy.data.materials else material(bpy, 'hairclay', CLAY, 0.5)
    for sd, nm in ((-1, 'layers_her_right'), (1, 'layers_her_left')):
        sel = (d['side'] == sd) & ((d['part'] == 1) | (PLAIN & (d['part'] == 0)))
        if not sel.any():
            continue
        cr = d['layer_roots'][d['layer_side'] == sd]
        if PLAIN:                  # v08c: no bang system, so the bang's own roots grow plain hair in this one
            cr = np.r_[cr, d['child_roots'][d['child_side'] == sd]]
        if HAIR_FRAC < 1.0:        # v46g: a draft with a share of the hair (fits the 15 GB session; hair look per strand unchanged)
            cr = cr[np.random.default_rng(962 + int(sd > 0)).random(len(cr)) < HAIR_FRAC]
        # h73 (John chose "Share guides at the bang's edge" after h72's diagnosis). The bangs and the long hair were two
        # hair systems, each grown only from its own guides, so the long hair next to the bang took the mean of long
        # guides lying 10 to 20 mm further back and the temple showed through the seam in 3/4. A scalp has one root
        # field: the bang's outermost guides (rooted within SHARE_MM, two guide spacings, of a long-hair root) now
        # guide the long hair too, so a hair rooted at the bang's edge takes the bang's sweep and depth blended with
        # the long hair's, by the same nearest-root weights Interpolate Curves uses everywhere. SHARE_MM EXPERIMENTAL.
        from scipy.spatial import cKDTree
        bsel = np.where((d['side'] == sd) & (d['part'] == 0))[0]
        G = d['guides'][sel]
        if len(bsel) and len(cr) and not PLAIN:
            dist, _ = cKDTree(cr).query(d['roots'][bsel])
            A = share_guides(d, sd, bsel[dist < SHARE_MM / 1000], G)[0]
            m = max(G.shape[1], A.shape[1]); Gp = np.full((len(G) + len(A), m, 3), np.nan)
            Gp[:len(G), :G.shape[1]] = G; Gp[len(G):, :A.shape[1]] = A; G = Gp
        if HYB_LAYERS and 'src' in d and 'depth_layer' in d:
            # v46i: above the shoulder line each under-layer guide is laid onto its outer guide (same root, same arc
            # length), eased by the old look's height share, so the layers split apart only below the shoulder, where
            # the chest's trapezoid is the grey's (above it the grey stood up to 15 mm outside the outer at the crown,
            # a halo once the layers were kept apart)
            sidx = np.where(sel)[0]; outer = {int(d['src'][q]): q for q in sidx if d['depth_layer'][q] == 0}
            for r_, q in enumerate(sidx):
                if d['depth_layer'][q] == 0 or int(d['src'][q]) not in outer:
                    continue
                g = G[r_]; ok = ~np.isnan(g[:, 0]); go = d['guides'][outer[int(d['src'][q])]]; go = go[~np.isnan(go[:, 0])]
                if ok.sum() < 3 or len(go) < 3:
                    continue
                gg = g[ok]
                sg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(gg, axis=0), axis=1))]
                so = np.r_[0, np.cumsum(np.linalg.norm(np.diff(go, axis=0), axis=1))]
                po = np.c_[[np.interp(np.minimum(sg, so[-1]), so, go[:, c]) for c in range(3)]].T
                w = np.clip((gg[:, 2] - HYBRID_Z_M[0]) / (HYBRID_Z_M[1] - HYBRID_Z_M[0]), 0, 1)
                # once a strand has gone below the band it stays its own (w never rises again along it)
                w = np.minimum.accumulate(w)
                G[r_, np.where(ok)[0]] = w[:, None] * po + (1 - w[:, None]) * gg
        gob = curves(bpy, nm, G, 0.00004, hm)
        lay = None
        if (PLAIN or HYB_LAYERS) and 'depth_layer' in d and 'layer' not in d:
            # v46i: the hybrid too (on the old path the three depth layers share roots, so every hair was the mean of the
            # outer layer and the grey under it, and the grey's longer chest ends were averaged away)
            # v25 (John: "Fix these clumping problems"; chose "Updo locks plus soft seams"): each child root takes a depth
            # layer at random, and an under-layer root is doubled within UNDER_DUP_MM (the updo's under layer: dup 5 within
            # 1.2 mm, blender/hair/updo/build.py REF['under']), so the layers under the outline are filled, not striped.
            nl = int(d['depth_layer'].max()) + 1
            rl = np.random.default_rng(961); lay = rl.integers(0, nl, len(cr))
            ex = cr[lay > 0] + rl.normal(0, UNDER_DUP_MM / 1000 / 2, (int((lay > 0).sum()), 3))
            if PLAIN:       # v46i: the hybrid at the full count leaves out the doubling (the 15 GB session ran out with it)
                cr = np.r_[cr, ex]; lay = np.r_[lay, lay[lay > 0]]
        if HYBRID and CRESCENT_ROLL and CRESCENT_DUP > 0 and lay is None:
            # v46j round 2 (John: "interpolate so those hairs read as dark", "right now they are too thin"): the rolled
            # hair's roots are doubled within UNDER_DUP_MM (v25's under-layer doubling) so the crescents read as mass
            from scipy.spatial import cKDTree as _KD2
            _gl = [g[~np.isnan(g[:, 0])] for g in G]
            _cg = np.array([_roll_sel(g) for g in _gl])
            _ch = _cg[_KD2(np.array([g[0] for g in _gl])).query(cr)[1]]
            _rd = np.random.default_rng(963 + int(sd > 0))
            if _ch.any():
                cr = np.r_[cr, np.concatenate([cr[_ch] + _rd.normal(0, UNDER_DUP_MM / 1000 / 2, (int(_ch.sum()), 3)) for _ in range(CRESCENT_DUP)])]
        me = bpy.data.meshes.new(nm + '_roots'); me.from_pydata([tuple(p) for p in cr], [], []); me.update()
        # v05 (volume/compose.py, John chose "Field mass plus styled layers"): the styled pieces are their own layer.
        # Each guide carries its layer (shared bang guides take their nearest long guide's) and each root the layer of
        # its nearest guide root, wired to Interpolate Curves' group IDs, so no hair is a blend of a styled piece and
        # the mass (Blender's group IDs; Hair Meshes' separate strand groups).
        # v23 (John chose "Build by these sections"): each section (smooth_sketch's d['section']: bang, top, crown, face
        # frame, back, nape) is its own guide group, as a stylist dries one clipped section at a time, so no hair is the
        # mean of two sections' guides (Interpolate Curves' group IDs).
        use_layer = 'layer' in d or ((PLAIN or HYB_LAYERS) and 'section' in d)   # v46i: HYBRID
        if use_layer:
            from scipy.spatial import cKDTree as _KD
            lsel = d['layer'][sel] if 'layer' in d else d['section'][sel]
            g0 = np.array([g[0] for g in G])
            glay = np.r_[lsel, lsel[_KD(g0[:len(lsel)]).query(g0[len(lsel):])[1]]] if len(G) > len(lsel) else lsel
            ga = gob.data.attributes.new('layer', 'INT', 'CURVE'); ga.data.foreach_set('value', glay.astype(np.int32))
            pl = glay[_KD(g0).query(cr)[1]]
            if lay is not None:
                # v24: the updo's under layer, a guide group per depth layer (0 outer, 1-2 under), so no hair averages the
                # outline and the under layer. v25: groups by depth layer only, not by section: v23's hard section groups
                # left a tuft where the bang met the face frame and a flat sheet where the side and back sections met over
                # the shoulder; a section is clipped only while it dries, the dry hair is continuous across the line. The
                # part stays hard (each side is its own hair object).
                glay = d['depth_layer'][sel].astype(int)
                if len(G) > len(lsel):
                    glay = np.r_[glay, glay[_KD(g0[:len(lsel)]).query(g0[len(lsel):])[1]]]
                ga.data.foreach_set('value', glay.astype(np.int32))
                pl = lay
            pa = me.attributes.new('layer', 'INT', 'POINT'); pa.data.foreach_set('value', pl.astype(np.int32))
        lock_of_root = None
        if BAKED:
            # v46j locks, ends diagnosis (diag/ends, John: "figure out why ends don't hold"): the guides end in 41 tight
            # locks, but every hair was the blend of its 4 nearest guides by root, and those ended a median 80 mm apart
            # (the three depth layers share roots; only 28% of a lock member's root neighbours are in its lock), so the
            # rendered tips smeared between the locks. Fix: each guide carries its lock (front chest guides whose tips lie
            # within BAKED_TIP_MM of each other, chained, at least 5 of them; every other guide is lock 0, the mass), each
            # hair takes the lock of one guide rooted at its spot (picked at random among the guides within
            # BAKED_PICK_MM of its nearest root, as v25 picks a depth layer), and Interpolate Curves blends only within a
            # lock (its group IDs). Then the lock gathers by lock, not by root cell, only below the shoulder (John: "soften
            # the main bottom lock along the sides, only clump at the chest").
            from scipy.spatial import cKDTree as _KD3
            from scipy.sparse import coo_matrix as _coo
            from scipy.sparse.csgraph import connected_components as _cc
            g0b = np.array([g[~np.isnan(g[:, 0])][0] for g in G])
            gtip = np.array([g[~np.isnan(g[:, 0])][-1] for g in G])
            fcg = np.array([_roll_sel(g[~np.isnan(g[:, 0])]) for g in G]); fcg[sel.sum():] = False
            lid = np.zeros(len(G), int); fi = np.where(fcg)[0]
            if len(fi):
                pr_ = np.array(list(_KD3(gtip[fi]).query_pairs(BAKED_TIP_MM / 1000)) or [(0, 0)])
                _, lab_ = _cc(_coo((np.ones(len(pr_)), (pr_[:, 0], pr_[:, 1])), shape=(len(fi), len(fi))), directed=False)
                # round 2 made every lone chest guide its own lock (C); John: "B is better" (its softer sides), so locks of 5
                # or more only (BAKED_SINGLE=1 brings C back)
                sz = np.bincount(lab_); keep_ = (sz[lab_] >= 5) | BAKED_SINGLE
                lid[fi[keep_]] = lab_[keep_] + 1
            trb = _KD3(g0b); _, n0 = trb.query(cr)
            near = trb.query_ball_point(g0b[n0], BAKED_PICK_MM / 1000)
            rp = np.random.default_rng(964)          # h67: one seed, mirrored sides
            pick = np.array([nb[rp.integers(len(nb))] for nb in near])
            pl = lid[pick]
            ga = gob.data.attributes.new('layer', 'INT', 'CURVE'); ga.data.foreach_set('value', lid.astype(np.int32))
            pa = me.attributes.new('layer', 'INT', 'POINT'); pa.data.foreach_set('value', pl.astype(np.int32))
            use_layer = True; lock_of_root = pl
            print('baked locks side %d: %d locks, %d of %d hairs in a lock' % (sd, len(np.unique(lid)) - 1, int((pl > 0).sum()), len(pl)))
        # h67: one seed for both sides. layers.py builds her right as her left's mirror (h65), roots in the same order,
        # so the same draws give each hair the same trim, stray and lock centre as its mirror. Per-side seeds left her
        # right 41% thinner at x 40 to 70 mm in front of the shoulder (z -60 to -180) with mirrored guides.
        rr = np.random.default_rng(901)          # her left's draws (John's good side)
        keep = (rr.random(len(cr)) >= P['stray']).astype(float)
        cut = P['cut_frac'] * P['free_mm'] * rr.random(len(cr)) ** P['cut_pow'] / 1000
        c0 = clump_index(cr, P['clump1']['mm'], 911)
        # h76 (John: "Fix it properly so you can get the old bang shape"; the pale tuft at her cheek). The tuft was the
        # face-frame layer's end, its hairs gathered into 24 mm locks (h52's lock size, measured on the long locks at
        # the hem of layered2.png) and drawn to one point at the cheek: a few big tufts with gaps between them, so the
        # fill read thin. On curtain.jpg the face frame's ends at the cheek break into pieces of one 4.75 mm grid tick
        # or less (curtain.jpg 80..300 x 470..640 at 0.475 mm/px) over an unbroken mass. Hairs whose nearest guide
        # ends above FRAME_END_Z (the jaw) are the face frame: their pieces are FRAME_PIECE_MM. MEASURED piece size.
        from scipy.spatial import cKDTree
        gl = [g[~np.isnan(g[:, 0])] for g in G]
        _, gi = cKDTree(np.array([g[0] for g in gl])).query(cr)
        frame = np.array([gl[k][-1, 2] for k in gi]) > FRAME_END_Z
        chestw = np.zeros(len(cr)); roll_len = np.zeros(len(cr))
        if HYBRID and CRESCENT_ROLL:
            # v46j: the hair rolled into crescents: its guide falls in front (y < -20 mm at z -50) and ends below the
            # shoulder band (HYBRID_Z_M[0])
            cg = np.array([_roll_sel(g) for g in gl])
            chestw = cg[gi].astype(float)
            # round 4 (John: "ends need a big sweep"): each hair rolls over its whole length below the shoulder top
            # (z -50 mm), up to CRESCENT_ROLL_MM: the guide's arc below it
            def _below(g):
                sl_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
                j = np.where(g[:, 2] < HYBRID_Z_M[1])[0]
                return sl_[-1] - sl_[j[0]] if len(j) else 0.0
            roll_len = np.minimum(np.array([_below(g) for g in gl])[gi], CRESCENT_ROLL_MM / 1000)
        if frame.any() and FRAME_PIECES:
            fidx = np.where(frame)[0]
            c0[fidx] = fidx[clump_index(cr[frame], FRAME_PIECE_MM, 912)]     # indices back into cr
        c1 = clump_index(cr, P['clump2']['mm'], 921)
        if use_layer and 'depth_layer' in d and 'layer' not in d and not HYBRID:
            # v46i: not in the hybrid: its old locks act above the shoulder only, where the layers lie together, and
            # locks drawn per layer there were three offset sets (the crown read fuzzy); the soft lock below has its own
            # per-layer index (cidx_soft)
            # v24: a lock gathers only hairs of its own group (section and depth layer); a centre hair in another layer
            # pulled hairs across the stack and closed the under layer back into the outline
            for gv in np.unique(pl):
                ix = np.where(pl == gv)[0]
                c0[ix] = ix[clump_index(cr[ix], P['clump1']['mm'], 911)]
                c1[ix] = ix[clump_index(cr[ix], P['clump2']['mm'], 921)]
        defw = np.zeros(len(cr))
        if HYBRID and not PLAIN:
            # round 3: the old path as it was; below the shoulder line the v25 soft lock (its own 8 mm index within each
            # guide group) with v20's front/back gather, eased in over HYBRID_Z_M (a field on the points)
            cs = np.arange(len(cr))
            grp = pl if use_layer and 'depth_layer' in d and 'layer' not in d else np.zeros(len(cr), int)
            for gv in np.unique(grp):
                jx = np.where(grp == gv)[0]
                cs[jx] = jx[clump_index(cr[jx], PLAIN_LOCK_MM, 913)]
            if lock_of_root is not None:
                for gv in np.unique(lock_of_root[lock_of_root > 0]):
                    jx = np.where(lock_of_root == gv)[0]
                    cs[jx] = jx[np.linalg.norm(cr[jx] - np.median(cr[jx], 0), axis=1).argmin()]   # one centre per lock
                    cut[cs[jx][0]] = 0.0     # the lock's centre hair keeps its length (the point of a point cut)
            at = me.attributes.new('cidx_soft', 'INT', 'POINT'); at.data.foreach_set('value', cs.astype(np.int32))
            defw = BACK_LOCK + (FRONT_LOCK - BACK_LOCK) * np.clip((0.070 - cr[:, 1]) / 0.030, 0, 1)   # v20's gather
            if lock_of_root is not None:
                defw = np.where(lock_of_root > 0, BAKED_LOCK, defw)
        cut[np.unique(c0)] = 0.0
        for k, key in enumerate(('clump1', 'clump2')):
            at = me.attributes.new('cidx%d' % k, 'INT', 'POINT')
            at.data.foreach_set('value', (c0 if k == 0 else c1).astype(np.int32))
        # h67 (John: "fix the spiky back"). On the back the lock clump (24 mm gathered fully to a point, h52's front locks
        # from layered2.png) turned every layer's end into a spike. The back of a long layered cut is point-cut to soft
        # ends and keeps its weight at the perimeter (Sam Villa's long layering; hairfinder "How to layer long hair"),
        # so behind the shoulder section the lock gathers only BACK_LOCK of the way (fading in from y 40 to 70 mm,
        # just behind h59's band). The front's locks are unchanged. BACK_LOCK EXPERIMENTAL.
        lockw = BACK_LOCK + (1 - BACK_LOCK) * np.clip((0.070 - cr[:, 1]) / 0.030, 0, 1)
        if PLAIN and LOCKS:
            lockw = BACK_LOCK + (FRONT_LOCK - BACK_LOCK) * np.clip((0.070 - cr[:, 1]) / 0.030, 0, 1)   # v20
        if lock_of_root is not None and LOCK_CUT_FRAC >= 0:
            # point cut on the lock's hair: staggered by r^2 over the free end (centre hairs keep their length below)
            cut = np.where(lock_of_root > 0, LOCK_CUT_FRAC * P['free_mm'] * rr.random(len(cr)) ** P['cut_pow'] / 1000, cut)
            cut[np.unique(cs[lock_of_root > 0])] = 0.0
        if lock_of_root is not None:
            # John: "soften the main bottom lock along the sides": the old 24 mm lock above the shoulder is held to the
            # back's soft BACK_LOCK on the hair that ends in a chest lock
            lockw = np.where(lock_of_root > 0, np.minimum(lockw, BACK_LOCK), lockw)
            # John (09:12, side view): "the early clumping here": the front hair beside the neck that is not in a chest
            # lock still took the old 24 mm lock from the jaw down; all front chest hair (chestw) is held soft the same way
            lockw = np.where(chestw > 0.5, np.minimum(lockw, CHEST_OLD_LOCK), lockw)

        dw = np.random.default_rng(907).random(len(cr))                        # v10: each hair's depth in its lock
        if HYBRID and CRESCENT_ROLL:
            cri = np.arange(len(cr)); ix_ = np.where(chestw > 0.5)[0]
            if len(ix_):
                # an index into the rolled hair alone (the node sees it after Separate Geometry, order kept)
                cri[ix_] = clump_index(cr[ix_], CRESCENT_PIECE_MM, 914)
            at = me.attributes.new('cidx_roll', 'INT', 'POINT'); at.data.foreach_set('value', cri.astype(np.int32))
        for an, vals in (('cut', cut), ('keep', keep), ('lockw', lockw), ('depth_w', dw), ('defw', defw), ('chestw', chestw), ('roll_len', roll_len)):
            at = me.attributes.new(an, 'FLOAT', 'POINT'); at.data.foreach_set('value', vals.astype(np.float32))
        comb_attrs(me, cr, 955)                                              # h82 (one seed: mirrored sides)
        nfly = fly_attrs(me, cr, 830 + (sd > 0), HC_Z)                       # h83
        rob = bpy.data.objects.new(nm + '_roots', me); bpy.context.collection.objects.link(rob); rob.hide_render = True
        t = bpy.data.node_groups.new('hair_' + nm, 'GeometryNodeTree')
        t.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
        t.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
        N = t.nodes; Lk = t.links
        gin = N.new('NodeGroupInput'); gout = N.new('NodeGroupOutput')
        oi = N.new('GeometryNodeObjectInfo'); oi.inputs['Object'].default_value = rob; oi.transform_space = 'RELATIVE'
        m2p = N.new('GeometryNodeMeshToPoints'); Lk.new(oi.outputs['Geometry'], m2p.inputs['Mesh'])
        ic = N.new('GeometryNodeInterpolateCurves')
        Lk.new(gin.outputs[0], ic.inputs['Guide Curves']); Lk.new(m2p.outputs['Points'], ic.inputs['Points'])
        ic.inputs['Guide Up'].default_value = (0, 0, 1); ic.inputs['Point Up'].default_value = (0, 0, 1)
        ic.inputs['Max Neighbors'].default_value = P['neighbors']
        def nattr(name, typ='FLOAT'):
            na = N.new('GeometryNodeInputNamedAttribute'); na.data_type = typ; na.inputs['Name'].default_value = name; return na.outputs['Attribute']
        if use_layer:
            Lk.new(nattr('layer', 'INT'), ic.inputs['Guide Group ID']); Lk.new(nattr('layer', 'INT'), ic.inputs['Point Group ID'])
        o = comb_lines(N, Lk, groups, ic.outputs['Curves'], mm) if not PLAIN else ic.outputs['Curves']   # h82 (faded below the shoulder with HYBRID)
        if PLAIN and DEPTH:
            o = depth_fill(N, Lk, o, mm)                                     # v10
        if HYBRID and not PLAIN:
            # v46h round 3: the v25 soft lock (8 mm, Shape 0.6, tip LOCK_TIP_MM), gathered by v20's front/back weight
            # (defw) times the share below the shoulder line
            cn = N.new('GeometryNodeGroup'); cn.node_tree = groups['Clump Hair Curves']
            for kk, v in {'Shape': LOCK_SHAPE if BAKED else 0.6, 'Tip Spread': (LOCK_TIP_ENV if BAKED else LOCK_TIP_MM) * mm, 'Guide Distance': PLAIN_LOCK_MM * mm,
                          'Distance Falloff': (LOCK_FALLOFF_MM if BAKED else 0.0) * mm, 'Distance Threshold': (LOCK_THRESH_MM if BAKED else 0.0) * mm,
                          'Existing Guide Map': False, 'Preserve Length': False, 'Seed': 929}.items():
                cn.inputs[kk].default_value = v
            Lk.new(o, cn.inputs[0])
            inv0 = N.new('ShaderNodeMath'); inv0.operation = 'SUBTRACT'; inv0.inputs[0].default_value = 1.0; Lk.new(height_w(N, Lk), inv0.inputs[1])
            f1 = N.new('ShaderNodeMath'); f1.operation = 'MULTIPLY'; Lk.new(nattr('keep'), f1.inputs[0]); Lk.new(nattr('defw'), f1.inputs[1])
            f2 = N.new('ShaderNodeMath'); f2.operation = 'MULTIPLY'; Lk.new(f1.outputs[0], f2.inputs[0]); Lk.new(inv0.outputs[0], f2.inputs[1])
            Lk.new(f2.outputs[0], cn.inputs['Factor']); Lk.new(nattr('cidx_soft', 'INT'), cn.inputs['Guide Index'])
            o = cn.outputs[0]
        for k, key in enumerate(() if PLAIN and not LOCKS else ('clump1', 'clump2')):
            c = P[key]
            cn = N.new('GeometryNodeGroup'); cn.node_tree = groups['Clump Hair Curves']
            tip = LOCK_TIP_MM if (PLAIN and LOCKS and k == 0) else c['tip_mm']      # v08h
            for kk, v in {'Shape': c['shape'], 'Tip Spread': tip * mm, 'Guide Distance': c['mm'] * mm,
                          'Existing Guide Map': False, 'Preserve Length': False, 'Seed': 930 + k}.items():
                cn.inputs[kk].default_value = v
            Lk.new(o, cn.inputs[0])
            fm = N.new('ShaderNodeMath'); fm.operation = 'MULTIPLY'; fm.inputs[0].default_value = c['factor']; Lk.new(nattr('keep'), fm.inputs[1])
            if k == 0:
                fw = N.new('ShaderNodeMath'); fw.operation = 'MULTIPLY'; Lk.new(fm.outputs[0], fw.inputs[0]); Lk.new(nattr('lockw'), fw.inputs[1]); fm = fw
                if HYBRID and not PLAIN:        # v46h round 3: the old lock only above the shoulder line
                    fx = N.new('ShaderNodeMath'); fx.operation = 'MULTIPLY'; Lk.new(fm.outputs[0], fx.inputs[0]); Lk.new(height_w(N, Lk), fx.inputs[1]); fm = fx
            Lk.new(fm.outputs[0], cn.inputs['Factor']); Lk.new(nattr('cidx%d' % k, 'INT'), cn.inputs['Guide Index'])
            o = cn.outputs[0]
        if HYBRID and CRESCENT_ROLL:
            # v46j: the chest's crescents, rolled from the tip toward the middle (Blender's Roll Hair Curves)
            rn = N.new('GeometryNodeGroup'); rn.node_tree = groups['Roll Hair Curves']
            for kk, v in {'Roll Length': CRESCENT_ROLL_MM * mm, 'Roll Radius': CRESCENT_RADIUS_MM * mm,
                          'Subdivision': 0, 'Roll Taper': CRESCENT_TAPER, 'Random Orientation': CRESCENT_RANDOM, 'Retain Overall Shape': 0.0,   # Subdivision 0: 1 doubled every hair's points (out of memory)
                          'Roll Direction': (-float(sd), 0.0, 0.0), 'Preserve Length': True, 'Seed': 970}.items():
                rn.inputs[kk].default_value = v
            # only the chest hair goes through the roll (the whole head through it ran out of memory)
            sp_ = N.new('GeometryNodeSeparateGeometry'); sp_.domain = 'CURVE'
            cmp_ = N.new('FunctionNodeCompare'); cmp_.data_type = 'FLOAT'; cmp_.operation = 'GREATER_THAN'
            Lk.new(nattr('chestw'), cmp_.inputs['A']); cmp_.inputs['B'].default_value = 0.5
            Lk.new(o, sp_.inputs['Geometry']); Lk.new(cmp_.outputs['Result'], sp_.inputs['Selection'])
            # the pieces first (each rolls as one crescent): its own index over the rolled hair, Shape 0.6, tip 1 mm
            pc_ = N.new('GeometryNodeGroup'); pc_.node_tree = groups['Clump Hair Curves']
            for kk, v in {'Shape': 0.6, 'Tip Spread': 1.0 * mm, 'Guide Distance': CRESCENT_PIECE_MM * mm, 'Factor': CRESCENT_PIECE_FACTOR,
                          'Existing Guide Map': False, 'Preserve Length': False, 'Seed': 971}.items():
                pc_.inputs[kk].default_value = v
            Lk.new(sp_.outputs['Selection'], pc_.inputs[0]); Lk.new(nattr('cidx_roll', 'INT'), pc_.inputs['Guide Index'])
            Lk.new(pc_.outputs[0], rn.inputs[0]); Lk.new(nattr('roll_len'), rn.inputs['Roll Length'])   # round 4: per hair
            jn_ = N.new('GeometryNodeJoinGeometry')
            if BAKED:       # the guides hold the crescents: no roll, no re-clump
                Lk.new(push_out(N, Lk, sp_.outputs['Selection'], mm), jn_.inputs[0])
            else:
                Lk.new(push_out(N, Lk, rn.outputs[0], mm), jn_.inputs[0])   # the roll sits on the chest
            Lk.new(sp_.outputs['Inverted'], jn_.inputs[0])
            o = jn_.outputs[0]
        if PLAIN and 'section' in d:
            o = push_out(N, Lk, o, mm)                                       # v23
        nz = N.new('GeometryNodeGroup'); nz.node_tree = groups['Hair Curves Noise']
        for kk, v in {'Distance': 0.0 if PLAIN else P['noise_mm'] * mm, 'Scale': P['noise_scale'], 'Seed': 940, 'Preserve Length': False, 'Cumulative Offset': False}.items():
            nz.inputs[kk].default_value = v
        Lk.new(o, nz.inputs[0]); o = nz.outputs[0]
        sl = N.new('GeometryNodeSplineLength')
        tl = N.new('ShaderNodeMath'); tl.operation = 'SUBTRACT'; Lk.new(sl.outputs['Length'], tl.inputs[0])
        tl.inputs[1].default_value = 0.0          # a Math node's free input defaults to 0.5 (m): would trim everything
        if not PLAIN or LOCKS:                      # v08h: locks end staggered, not in one length
            Lk.new(nattr('cut'), tl.inputs[1])
        tn = N.new('GeometryNodeGroup'); tn.node_tree = groups['Trim Hair Curves']
        tn.inputs['Replace Length'].default_value = True; tn.inputs['Random Offset'].default_value = 0.0
        Lk.new(o, tn.inputs[0]); Lk.new(tl.outputs[0], tn.inputs['Length']); o = tn.outputs[0]
        o = store_len(N, Lk, o if PLAIN else fly_lift(N, Lk, o, (0.0, 0.0, HC_Z)))            # h83
        pr = N.new('GeometryNodeGroup'); pr.node_tree = groups['Set Hair Curve Profile']
        pr.inputs['Radius'].default_value = P['radius_mm'] * mm; pr.inputs['Shape'].default_value = 0.3
        if HYBRID and CRESCENT_ROLL and CRESCENT_THICK != 1.0:
            # v46j round 3: the rolled hair thicker, not more of it: radius x (1 + (CRESCENT_THICK - 1) chestw)
            ta = N.new('ShaderNodeMath'); ta.operation = 'MULTIPLY_ADD'; Lk.new(nattr('chestw'), ta.inputs[0])
            ta.inputs[1].default_value = CRESCENT_THICK - 1.0; ta.inputs[2].default_value = 1.0
            tr_ = N.new('ShaderNodeMath'); tr_.operation = 'MULTIPLY'; Lk.new(ta.outputs[0], tr_.inputs[0]); tr_.inputs[1].default_value = P['radius_mm'] * mm
            Lk.new(tr_.outputs[0], pr.inputs['Radius'])
        Lk.new(o, pr.inputs[0]); o = pr.outputs[0]
        sm = N.new('GeometryNodeSetMaterial'); sm.inputs['Material'].default_value = hm
        Lk.new(o, sm.inputs['Geometry']); Lk.new(sm.outputs[0], gout.inputs[0])
        mod = gob.modifiers.new('hair', 'NODES'); mod.node_group = t
    if 'fuzz_strands' in d:                            # v08e: hairline baby hairs (volume/hairline_fuzz.py), growth not styling
        for sd, nm in ((-1, 'fuzz_her_right'), (1, 'fuzz_her_left')):
            sel = d['fuzz_side'] == sd
            if sel.any():
                curves(bpy, nm, d['fuzz_strands'][sel], 0.5 * P['radius_mm'] * mm, hm, taper=(0.2, 0.6))   # 40 um fine hair
    if 'flyaway_strands' in d and not PLAIN:                         # h68: loose short hairs off the crown and the part (layers.py)
        for sd, nm in ((-1, 'flyaways_her_right'), (1, 'flyaways_her_left')):
            kind = d['flyaway_kind'] if 'flyaway_kind' in d else np.zeros(len(d['flyaway_side']), int)
            sel = (d['flyaway_side'] == sd) & (kind == 0)
            if sel.any():
                curves(bpy, nm, d['flyaway_strands'][sel], P['radius_mm'] * mm * 0.8, hm, taper=(0.2, 0.5))
            sel = (d['flyaway_side'] == sd) & (kind == 1) & CROWN_LOCKS       # h70: the crown's lifted locks (h83: off)
            if sel.any():
                curves(bpy, nm.replace('flyaways', 'crown_locks'), d['flyaway_strands'][sel], P['radius_mm'] * mm, hm, taper=(0.4, 0.3))


def scene(bpy, d, mode, parts=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    clay = material(bpy, 'clay', CLAY)
    mesh(bpy, 'head', d['head_v'], d['head_f'], clay)
    mesh(bpy, 'ears', d['ear_v'], d['ear_f'], clay)
    mesh(bpy, 'eyes', d['eye_v'], d['eye_f'], material(bpy, 'eye', (0.9, 0.9, 0.88), 0.2))
    bf = d['body_f']; bv = d['body_v']
    bf = bf[(bv[bf][:, :, 2] < -0.12 * 0.219).any(1)]     # the mannequin's own neck stops under the creator's neck
    mesh(bpy, 'body', bv, bf, clay)
    if mode == 'guides':
        for pi, col in enumerate(PART_COL):
            sel = d['part'] == pi
            if parts is not None and pi not in parts:
                continue
            if sel.any():
                curves(bpy, 'guides_%d' % pi, d['guides'][sel], 0.0008, material(bpy, 'part%d' % pi, col, 0.5))
        # roots: tiny dark spheres as one mesh
        R = d['roots'] if parts is None else d['roots'][np.isin(d['part'], parts)]; ico = icosphere(0.0011)
        V = np.concatenate([ico[0] + r for r in R]); F = np.concatenate([ico[1] + k * len(ico[0]) for k in range(len(R))])
        mesh(bpy, 'roots', V, F, material(bpy, 'root', (0.03, 0.03, 0.03)))
    if mode == 'hair':
        if not PLAIN:
            hair_bangs(bpy, d)
        load_hair_groups(bpy)
        if 'layer_roots' in d:
            hair_layers(bpy, d)
    # light: the mannequin rig (blender/base/views.py look_3d): key, rim, fill, grey world
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
    w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.62, 0.62, 0.62, 1); w.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.3
    for nm, en, rot in (('key', 2.2, (50, 0, -35)), ('rim', 1.4, (60, 0, 160)), ('fill', 0.6, (70, 0, 60))):
        L = bpy.data.lights.new(nm, 'SUN'); L.energy = en; L.angle = math.radians(8)
        o = bpy.data.objects.new(nm, L); o.rotation_euler = [math.radians(a) for a in rot]; bpy.context.collection.objects.link(o)
    cam = bpy.data.cameras.new('cam'); cam.type = 'ORTHO'
    co = bpy.data.objects.new('cam', cam); bpy.context.collection.objects.link(co); sc.camera = co
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'
    sc.cycles.use_denoising = False                  # the denoiser fuses sub-pixel hairs into ribbons (updo b02)
    sc.view_settings.view_transform = 'Standard'
    sc.render.film_transparent = False
    return sc


def icosphere(r):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    V = V / np.linalg.norm(V, axis=1)[:, None] * r
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    return V, F


def place_camera(sc, yaw, frame):
    """Orthographic, looking at the head from `yaw` degrees round (0 = the face's front, -y), framing z top..bottom."""
    top, bottom = frame
    co = sc.camera; a = math.radians(yaw)
    zc = (top + bottom) / 2; dist = 2.0
    co.location = (dist * math.sin(a) * -1 * -1 * math.sin(0) + -dist * math.sin(a) * -1, -dist * math.cos(a), zc)
    co.location = (dist * math.sin(a), -dist * math.cos(a), zc)
    co.rotation_euler = (math.radians(90), 0, a)
    co.data.ortho_scale = (top - bottom)


# h69 (John: "Show the hair in color"). The colour is read off curtain.jpg, the reference the cut is built from: the
# median of 84,000 hair pixels on both sides is sRGB #6e5849 (an ash / mushroom brown; 25th percentile #5b4638, 85th
# #998574 in the highlights). The shader is Blender's Principled Hair BSDF (Chiang, Bitterli, Tappan and Burley 2016,
# "A practical and controllable hair and fur model"), in its direct-colouring mode, which inverts a wanted colour to
# the fibre's absorption for the given roughness; cuticle IOR 1.55 (Marschner et al. 2003), roughness 0.3, radial 0.3,
# coat 0 (human hair). Only the hair's material changes, so the cached scene is reused (no rebuild).
def apply_hair_color(bpy, hexcol):
    c = [int(hexcol.lstrip('#')[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
    m = bpy.data.materials['hairclay']; nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != 'OUTPUT_MATERIAL':
            nt.nodes.remove(n)
    out = [n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'][0]
    hb = nt.nodes.new('ShaderNodeBsdfHairPrincipled')
    hb.parametrization = 'COLOR'
    at = nt.nodes.new('ShaderNodeAttribute'); at.attribute_type = 'GEOMETRY'; at.attribute_name = 'band'      # h82
    mr = nt.nodes.new('ShaderNodeMapRange'); mr.inputs['To Min'].default_value = 1 - COMB_TONE / 2; mr.inputs['To Max'].default_value = 1 + COMB_TONE / 2
    nt.links.new(at.outputs['Fac'], mr.inputs['Value'])
    mx = nt.nodes.new('ShaderNodeVectorMath'); mx.operation = 'SCALE'; mx.inputs[0].default_value = lin
    nt.links.new(mr.outputs['Result'], mx.inputs['Scale'])
    hi = nt.nodes.new('ShaderNodeHairInfo')                              # h83: the root shade
    hl = nt.nodes.new('ShaderNodeAttribute'); hl.attribute_type = 'GEOMETRY'; hl.attribute_name = 'hlen'
    dm = nt.nodes.new('ShaderNodeMath'); dm.operation = 'MULTIPLY'; nt.links.new(hi.outputs['Intercept'], dm.inputs[0]); nt.links.new(hl.outputs['Fac'], dm.inputs[1])
    rm = nt.nodes.new('ShaderNodeMapRange'); rm.interpolation_type = 'SMOOTHSTEP'
    rm.inputs['From Min'].default_value = ROOT_DARK_MM[0] / 1000; rm.inputs['From Max'].default_value = ROOT_DARK_MM[1] / 1000
    rm.inputs['To Min'].default_value = ROOT_DARK; rm.inputs['To Max'].default_value = 1.0
    nt.links.new(dm.outputs[0], rm.inputs['Value'])
    m2 = nt.nodes.new('ShaderNodeVectorMath'); m2.operation = 'SCALE'; nt.links.new(mx.outputs['Vector'], m2.inputs[0]); nt.links.new(rm.outputs['Result'], m2.inputs['Scale'])
    nt.links.new(m2.outputs['Vector'], hb.inputs['Color'])
    hb.inputs['Roughness'].default_value = 0.3; hb.inputs['Radial Roughness'].default_value = 0.3
    hb.inputs['Coat'].default_value = 0.0; hb.inputs['IOR'].default_value = 1.55
    nt.links.new(hb.outputs[0], out.inputs['Surface'])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('guides'); ap.add_argument('out'); ap.add_argument('--mode', default='guides')
    ap.add_argument('--views', default='front,front34L,sideL,back'); ap.add_argument('--size', type=int, default=640)
    ap.add_argument('--parts', default=None, help='design parts to draw, e.g. 0,1 (bangs and face frame)')
    ap.add_argument('--hair-color', default=None, help='hex, e.g. 6e5849: Principled Hair, direct colouring (h69)')
    ap.add_argument('--samples', type=int, default=16); ap.add_argument('--frame', default='0.26,-0.33'); ap.add_argument('--aspect', type=float, default=0.62)
    a = ap.parse_args()
    import bpy
    os.makedirs(a.out, exist_ok=True); cache = os.path.join(a.out, 'cache'); os.makedirs(cache, exist_ok=True)
    d = dict(np.load(a.guides))
    parts = None if a.parts is None else [int(v) for v in a.parts.split(',')]
    skey = h(open(a.guides, 'rb').read(), open(__file__, 'rb').read(), a.mode, parts, HAIR, LAYERS, PLAIN, LOCKS, DEPTH, HAIR_FRAC, HYBRID, HYB_LAYERS, CRESCENT_ROLL, CRESCENT_DUP, CRESCENT_FRONT_Y_M, CRESCENT_PIECE_MM, CRESCENT_PIECE_FACTOR, CRESCENT_THICK, CRESCENT_ROLL_MM, CRESCENT_RADIUS_MM, CRESCENT_TAPER, BAKED, CRESCENT_SEL_Z, BAKED_TIP_MM, BAKED_PICK_MM, BAKED_LOCK, 'locks5', CHEST_OLD_LOCK, BAKED_SINGLE, LOCK_SHAPE, LOCK_TIP_ENV, LOCK_FALLOFF_MM, LOCK_THRESH_MM, LOCK_CUT_FRAC)     # SHARP is in this file's bytes
    blend = os.path.join(cache, 'scene-%s.blend' % skey)
    t0 = time.time(); times = {}
    if os.path.exists(blend):
        bpy.ops.wm.open_mainfile(filepath=blend); sc = bpy.context.scene; times['scene'] = 'cached'
    else:
        sc = scene(bpy, d, a.mode, parts); bpy.ops.wm.save_as_mainfile(filepath=blend); times['scene'] = 'built %.1f s' % (time.time() - t0)
    frame = tuple(float(v) for v in a.frame.split(','))
    if a.hair_color:
        apply_hair_color(bpy, a.hair_color)
    sc.cycles.samples = a.samples
    outs = []
    for v in a.views.split(','):
        png = os.path.join(cache, 'r-%s.png' % (h(skey, v, a.size, a.samples, frame) if not a.hair_color else h(skey, v, a.size, a.samples, frame, a.hair_color)))
        if not os.path.exists(png):
            t = time.time()
            place_camera(sc, VIEWS[v], frame)
            asp = a.aspect
            sc.render.resolution_x = int(a.size * asp); sc.render.resolution_y = a.size
            sc.camera.data.sensor_fit = 'VERTICAL'
            sc.render.filepath = png
            bpy.ops.render.render(write_still=True)
            times[v] = 'built %.1f s' % (time.time() - t)
        else:
            times[v] = 'cached'
        outs.append(png)
    # sheet
    from PIL import Image, ImageDraw
    ims = [Image.open(p).convert('RGB') for p in outs]
    W = sum(i.width for i in ims); sheet = Image.new('RGB', (W, ims[0].height + 28), (255, 255, 255))
    x = 0
    for v, im in zip(a.views.split(','), ims):
        sheet.paste(im, (x, 28)); ImageDraw.Draw(sheet).text((x + 8, 8), v, fill=(0, 0, 0)); x += im.width
    sp = os.path.join(a.out, '%s%s-sheet.png' % (a.mode, '-color' if a.hair_color else '')); sheet.save(sp)
    json.dump(times, open(os.path.join(a.out, 'build-%s.json' % a.mode), 'w'), indent=1)
    print(json.dumps(times), sp)


if __name__ == '__main__':
    main()
