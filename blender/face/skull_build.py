"""The face's bony frame with the eyeball seated in it, built in Blender (John 2026-12-11: "unify everything, blender is
the single source of truth, build it first then derive and map").

Step 1 of the face's one source: the skull and the eyeball in its orbit, and nothing else. The skin, the lids and the
soft forms are laid over this in later steps; the Face Creator's baseline is then derived from the finished head, not
the other way round.

    blender -b -P blender/face/skull_build.py -- --out DIR [--quick] [--size 900] [--samples 24] [--cache DIR]
    (through the queue: rq.py add ... --view "blender/face/skull_build.py --quick")

The skull's measurements and the landmarks worked out from them are in blender/face/skull_landmarks.py (Howells'
craniometric set, 153 European women); this file turns them into bone. Frame: mm, x across from the midline, y up,
z forward, the Frankfurt plane level; the ear axis sits at SHIFT so the corneal apex stays at the old head's height
and depth (a rigid move, PROVISIONAL, settled when the head is mapped to the creator in a later step). Blender: (x, -z, y).

Stages, each cached on disk by its own inputs:
  1 bone     vault, orbit rims, nasal bones, upper jaw, cheekbone and arch, lower jaw, fused by a voxel remesh, the
             orbits then cut out                                                            (landmarks + spec + code)
  2 eye      the eyeball and its cornea                                                           (spec + code)
  3 gauge    the built bone read back against the measurements, and the eye's seat           (stage 1 and 2 keys)
  4 views    clay, orthographic front, three-quarter, profile, and the orbit close up            (per view)

PROVISIONAL marks a number with no measured source yet; EXPERIMENTAL marks a modelling choice.
"""
import argparse
import hashlib
import inspect
import json
import math
import os
import shutil
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skull_landmarks as SL

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
ap = argparse.ArgumentParser()
ap.add_argument('--out', default='/tmp/skull-build')
ap.add_argument('--quick', action='store_true')
ap.add_argument('--size', type=int, default=900)
ap.add_argument('--samples', type=int, default=24)
ap.add_argument('--cache', default=None)
ap.add_argument('--voxel', type=float, default=0.7, help='voxel size of the bone remesh, mm')
args, _ = ap.parse_known_args(argv)
os.makedirs(args.out, exist_ok=True)
CACHE = args.cache or ('/mnt/project-files/face-sculpt-study/cache/skull-build' if os.path.isdir('/mnt/project-files') else os.path.join(args.out, 'cache'))
os.makedirs(CACHE, exist_ok=True)
REPORT = dict(stages={})

LM, LM_RESID = SL.landmarks()
OLD_EYE = (115.0, 79.3)      # PROVISIONAL: the old head's corneal apex (height, depth); only sets where the skull sits in the head's frame
SHIFT = np.array([0.0, OLD_EYE[0] - LM['cornea'][1], OLD_EYE[1] - LM['cornea'][2]])
OLD_SHIFT = np.array([LM['cornea'][0] - 29.7, 0.0, 0.0])      # the old lower jaw lines were drawn about a pupil at x 29.7
SPEC = dict(
    pupil=(float(LM['cornea'][0]), OLD_EYE[0]), cornea_z=OLD_EYE[1],      # from the bone: Hertel's 15.4 mm in front of the lateral rim, 1.5 mm up and out of the opening's centre
    globe_d=24.2,                 # eyeball across, mm (Bekerman, Gottlieb, Vaiman 2014, "Variations in eyeball diameters of the healthy adults": transverse 24.2)
    cornea_r=7.8, limbus_r=5.85,  # corneal radius of curvature 7.8 mm, corneal diameter 11.7 mm (standard values; Gullstrand's eye)
    rim_r=3.0,                    # the rim's own roundness (bar radius), EXPERIMENTAL
    sup_front=4.6,                # PROVISIONAL: the upper rim's front against the cornea: the brow's skin 10 mm in front (Yaremchuk, "Infraorbital rim") less 5.4 mm of tissue (De Greef et al. 2006)
    # the lower jaw: PROVISIONAL, the node lines of skull_complex.py (fitted under the creator's skin by tissue depth); Howells measured no lower jaws
    bones=dict(
        mandible_border=([(3, 10, 85), (7.8, 12, 75), (11.2, 27.1, 56.2), (17.3, 32.8, 35.5), (26.0, 32.1, 10.6), (29.2, 35.1, 0.6), (39.4, 55, -2), (42, 75, 0), (45, 95, 5)], [5, 5, 5, 5, 5, 5, 5, 5, 4]),
        mandible_alveolar=([(3, 36, 85), (16, 37, 79), (24, 40, 60), (29, 44, 40), (33, 50, 24)], [6, 6, 6, 6, 5]),
        coronoid=([(36, 52, 22), (40, 75, 22), (43, 90, 24)], [4, 4, 3]),
    ),
)
MISSING = ('the lower jaw from measurements (still the old provisional lines)', 'teeth', 'the skull base, the mastoid and the temporal bone in detail', 'the brow ridge as its own form (the upper rim is a bar)')


def skey(*parts):
    return hashlib.sha1(repr(parts).encode()).hexdigest()[:12]


def code_key(*names):
    return hashlib.sha1(''.join(inspect.getsource(globals()[n]) for n in names).encode()).hexdigest()[:12]


def to_b(V):
    V = np.asarray(V, float); return np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)


def spline(pts, rad, step=1.5, closed=False):
    """a Catmull-Rom line through the nodes, sampled about every `step` mm, the radii eased along it (a polyline of round
    cones kinks at every node)"""
    p = np.array(pts, float); r = np.array(rad, float)
    if closed:
        P_ = np.r_[p[-1:], p, p[:2]]; R_ = np.r_[r[-1:], r, r[:2]]; n_seg = len(p)
    else:
        P_ = np.r_[2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]]; R_ = np.r_[r[:1], r, r[-1:]]; n_seg = len(p) - 1
    out = []; rr = []
    for i in range(1, n_seg + 1):
        a, b, c, d = P_[i - 1], P_[i], P_[i + 1], P_[i + 2]; n = max(2, int(math.ceil(np.linalg.norm(c - b) / step)))
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t ** 3))
            tt = t * t * (3 - 2 * t); rr.append(R_[i] * (1 - tt) + R_[i + 1] * tt)
    if not closed:
        out.append(p[-1]); rr.append(r[-1])
    return np.array(out), np.array(rr)


def tube(bm, pts, rad, closed=False):
    """round cones along a line: a sphere at every sample and a frustum between neighbours (overlapping closed shells;
    the voxel remesh fuses them)"""
    n = len(pts); B = to_b(pts)
    for i in range(n):
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=float(rad[i]), matrix=Matrix.Translation(Vector(B[i])))
    for i in range(n if closed else n - 1):
        a, b = Vector(B[i]), Vector(B[(i + 1) % n]); d = b - a; L = d.length
        if L < 1e-6: continue
        rot = d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=float(rad[i]), radius2=float(rad[(i + 1) % n]), depth=L, matrix=Matrix.Translation((a + b) / 2) @ rot)


def balls(bm, P, R):
    for p, r in zip(to_b(P), R):
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=float(r) * 1.07, matrix=Matrix.Translation(Vector(p)))      # (1.07: a coarse ball's faces lie inside its radius)


def add_mesh(bm, V, F, flip=False):
    vs = [bm.verts.new(tuple(v)) for v in to_b(V)]
    for f in F:
        try: bm.faces.new([vs[i] for i in (f[::-1] if flip else f)])
        except ValueError: pass


def evaluated(ob):
    dg = bpy.context.evaluated_depsgraph_get(); ev = ob.evaluated_get(dg); m = ev.to_mesh(); m.calc_loop_triangles()
    V = np.array([v.co[:] for v in m.vertices]); F = np.array([t.vertices[:] for t in m.loop_triangles]); ev.to_mesh_clear(); return V, F


def build_bone(S):
    """one fused bone mesh for both sides, the orbits cut out of it; returns (V, F) in the Blender frame"""
    bm = bmesh.new(); Ob = SL.orbit(LM, rim_r=S['rim_r'], sup_front=S['sup_front'])
    V, F, vf = SL.vault(LM); add_mesh(bm, V + SHIFT, F)
    plates = SL.face_plates(LM, Ob, vf['onto']); t0 = time.time()
    for sx in (1, -1):
        m = np.array([sx, 1, 1.0])
        p, r = spline(Ob['rim'], np.full(len(Ob['rim']), Ob['rim_r']), closed=True); tube(bm, (p + SHIFT) * m, r, closed=True)
        for name, (P, R) in plates.items(): balls(bm, (P + SHIFT) * m, R)
        for name, (pts, rad) in S['bones'].items():
            p, r = spline(pts, rad); tube(bm, (p + OLD_SHIFT) * m, r)
    print('skull_build: bone parts laid', round(time.time() - t0, 1), 's', flush=True); t0 = time.time()
    me = bpy.data.meshes.new('bone raw'); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new('bone raw', me); bpy.context.scene.collection.objects.link(ob)
    md = ob.modifiers.new('fuse', 'REMESH'); md.mode = 'VOXEL'; md.voxel_size = args.voxel; md.adaptivity = 0.0; md.use_smooth_shade = True
    V, F = evaluated(ob); bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    print('skull_build: remesh', round(time.time() - t0, 1), 's', flush=True); t0 = time.time()
    # the orbits: cut the cavity out of the fused bone
    fused = mesh_object('bone fused', V, F); cuts = []
    for sx in (1, -1):
        cb = bmesh.new(); cv, cf = Ob['cut']; add_mesh(cb, (cv + SHIFT) * [sx, 1, 1], cf, flip=sx < 0); bmesh.ops.recalc_face_normals(cb, faces=cb.faces[:])
        cm = bpy.data.meshes.new('orbit cut'); cb.to_mesh(cm); cb.free(); co = bpy.data.objects.new('orbit cut', cm); bpy.context.scene.collection.objects.link(co); cuts.append(co)
        bo = fused.modifiers.new('orbit', 'BOOLEAN'); bo.operation = 'DIFFERENCE'; bo.object = co
    V, F = evaluated(fused); print('skull_build: orbits cut', round(time.time() - t0, 1), 's', flush=True)
    for o in cuts + [fused]:
        m_ = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(m_)
    return V, F


def build_eye(S):
    """the eyeball (a sphere of the measured diameter) and its cornea (a cap of the corneal radius through the limbus),
    the corneal apex at the spec's place; returns the ball's centre and radius and the two meshes' (V, F), Blender frame"""
    r = S['globe_d'] / 2; Rc = S['cornea_r']; lim = S['limbus_r']
    zl = math.sqrt(r * r - lim * lim); cc = zl - math.sqrt(Rc * Rc - lim * lim); bulge = cc + Rc - r      # (how far the cornea stands out of the ball)
    out = {}
    for name, rad, dz in (('ball', r, 0.0), ('cornea', Rc, cc)):
        bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=rad)
        me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); me.calc_loop_triangles()
        V = np.array([v.co[:] for v in me.vertices]); F = np.array([t.vertices[:] for t in me.loop_triangles]); bpy.data.meshes.remove(me)
        V = V + np.array([0, -dz, 0])      # (forward is -y in Blender)
        if name == 'cornea':      # keep the cap in front of the limbus plane
            keep = V[:, 1] <= -zl + 1e-6; idx = -np.ones(len(V), int); idx[keep] = np.arange(keep.sum()); F = F[keep[F].all(1)]; F = idx[F]; V = V[keep]
        out[name] = (V, F)
    centre = np.array([S['pupil'][0], S['pupil'][1], S['cornea_z'] - r - bulge])
    return dict(centre=centre, r=r, bulge=bulge, meshes=out)


def gauge(S, boneV, eye):
    """the built bone read back against the measurements it was built from and against ones it was not, and the eye's seat"""
    H = SL.HOWELLS; P = np.stack([boneV[:, 0], boneV[:, 2], -boneV[:, 1]], 1) - SHIFT; c = eye['centre'] - SHIFT; apex = float(LM['cornea'][2]); out = {}
    Ob = SL.orbit(LM, rim_r=S['rim_r'], sup_front=S['sup_front']); cx, cy = Ob['centre']; a, b = Ob['half']
    mid = np.abs(P[:, 0]) < 3.0; up = P[:, 1] > LM['n'][1] + 3.0      # (above the nose: the brain case alone)
    out['skull'] = {
        'length GOL': dict(built=round(float(P[mid & up, 2].max() - P[mid & up, 2].min()), 1), measured=H['GOL']),
        'breadth XCB': dict(built=round(float(2 * P[(P[:, 1] > 20) & (P[:, 2] < 40), 0].max()), 1), measured=H['XCB']),
        'vertex above the ear axis VRR': dict(built=round(float(np.hypot(P[mid & up, 1], P[mid & up, 2]).max()), 1), measured=H['VRR']),
        'cheekbones across ZYB': dict(built=round(float(2 * P[(P[:, 1] < 15) & (P[:, 1] > -15) & (P[:, 2] > 10) & (P[:, 2] < 50), 0].max()), 1), measured=H['ZYB']),
        'forehead across at the temples WFB': dict(built=round(float(2 * P[(np.abs(P[:, 1] - 45) < 2) & (np.abs(P[:, 2] - 62) < 2), 0].max()), 1), measured=SL.OTHER['wfb']),
    }
    rim = {}
    for name, (dx, dy), src in (('lateral rim (ectoconchion)', (a, 0), LM['ek'][2] - apex), ('upper rim', (0, b), S['sup_front']), ('medial rim (dacryon)', (-a, 0), LM['d'][2] - apex), ('lower rim (zygoorbitale)', (0, -b), LM['zo'][2] - apex)):
        m = (np.abs(P[:, 0] - (cx + dx + np.sign(dx) * 1.0)) < 1.0) & (np.abs(P[:, 1] - (cy + dy + np.sign(dy) * 1.0)) < 1.0) & (P[:, 2] > apex - 30)      # (the bone just outside the opening's edge)
        rim[name] = dict(built=round(float(P[m, 2].max() - apex), 2) if m.any() else None, landmark=round(float(src), 2))
    out['rim front against the cornea (+ in front)'] = rim
    row = P[(np.abs(P[:, 1] - cy) < 1.0) & (P[:, 0] > 0) & (P[:, 2] > apex - 22)]; col = P[(np.abs(P[:, 0] - cx) < 1.0) & (P[:, 2] > apex - 16)]
    inl = row[(row[:, 0] < cx)][:, 0]; outl = row[(row[:, 0] > cx)][:, 0]; top = col[col[:, 1] > cy][:, 1]; bot = col[col[:, 1] < cy][:, 1]
    out['opening'] = dict(width=round(float(outl.min() - inl.max()), 1) if len(inl) and len(outl) else None, width_measured=round(float(2 * a), 1),
                          height=round(float(top.min() - bot[bot > cy - 30].max()), 1) if len(top) and len(bot) else None, height_measured=H['OBH'])
    d = np.linalg.norm(P - c, axis=1)
    out['globe'] = dict(diameter=2 * eye['r'], cornea_bulge=round(eye['bulge'], 2), pupils_apart=round(float(2 * c[0]), 1), pupils_apart_measured='61.7 (women, Dodgson 2004)',
                        nearest_bone_to_the_ball=round(float(d.min() - eye['r']), 2))
    out['globe to roof'] = round(float(cy + b - c[1]), 2); out['globe to floor'] = round(float(c[1] - (cy - b)), 2)
    out['globe to lateral wall'] = round(float(cx + a - c[0]), 2); out['globe to medial wall'] = round(float(c[0] - (cx - a)), 2)
    out['solve residuals mm'] = {k: float(v) for k, v in LM_RESID.items()}; out['landmark checks (built, measured)'] = {k: list(v) for k, v in SL.checks(LM).items()}
    return out


def mesh_object(name, V, F):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in V], [], [tuple(int(i) for i in f) for f in F]); me.update()
    for p in me.polygons: p.use_smooth = True
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); return ob


def material(name, rgb, rough=0.7):
    m = bpy.data.materials.new(name); m.use_nodes = True; bs = m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (*rgb, 1.0); bs.inputs['Roughness'].default_value = rough; return m


EYE_AT = (SPEC['pupil'][0], SPEC['pupil'][1] - 2.0, SPEC['cornea_z'] - 9.0)
VIEWS = {      # azimuth (+ toward the +x side), elevation, the point looked at (mm), width in mm
    'front': dict(az=0, el=0, at=(0.0, 112.0, 0.0), w=240),
    'three_quarter': dict(az=35, el=0, at=(0.0, 112.0, 0.0), w=240),
    'profile': dict(az=90, el=0, at=(0.0, 112.0, 0.0), w=240),
    'back_quarter': dict(az=145, el=10, at=(0.0, 112.0, 0.0), w=240),
    'orbit_front': dict(az=0, el=0, at=EYE_AT, w=80),
    'orbit_profile': dict(az=90, el=0, at=EYE_AT, w=80),
    'orbit_three_quarter': dict(az=40, el=5, at=EYE_AT, w=80),
    'orbit_above': dict(az=0, el=89, at=EYE_AT, w=80),
}
QUICK = ('front', 'three_quarter', 'profile', 'orbit_front', 'orbit_profile', 'orbit_three_quarter')


def scene(bone, eye):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = args.samples; sc.cycles.use_denoising = False      # (a draft: low samples, no denoise)
    w = bpy.data.worlds.new('grey'); w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (0.5, 0.5, 0.5, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.5; sc.world = w
    ob = mesh_object('bone', *bone); ob.data.materials.append(material('bone clay', (0.72, 0.70, 0.64)))
    mb = material('ball clay', (0.55, 0.60, 0.68)); mc = material('cornea clay', (0.35, 0.42, 0.55))
    for sx in (1, -1):
        c = to_b([eye['centre'] * [sx, 1, 1]])[0]
        for name, mat in (('ball', mb), ('cornea', mc)):
            V, F = eye['meshes'][name]; o = mesh_object('%s %+d' % (name, sx), V + c, F); o.data.materials.append(mat)
    for name, rot, e in (('key', (math.radians(55), 0, math.radians(-30)), 3.0), ('fill', (math.radians(80), 0, math.radians(25)), 1.0)):
        sun = bpy.data.lights.new(name, 'SUN'); sun.energy = e; sun.angle = math.radians(15); so = bpy.data.objects.new(name, sun); sc.collection.objects.link(so); so.rotation_euler = rot
    cam = bpy.data.cameras.new('view'); cam.type = 'ORTHO'; co = bpy.data.objects.new('view', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_end = 3000
    return dict(sc=sc, cam=co)


def render_view(S, name, path):
    v = VIEWS[name]; sc = S['sc']; co = S['cam']; az, el = math.radians(v['az']), math.radians(v['el'])
    at = to_b([v['at']])[0]; d = 600.0
    dirv = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    co.location = tuple(at + d * dirv); co.rotation_euler = (math.radians(90) - el, 0, az); co.data.ortho_scale = v['w']
    sc.render.resolution_x = args.size; sc.render.resolution_y = args.size; sc.render.resolution_percentage = 100
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # stage 1: bone
    t = time.time(); k1 = skey(SPEC['rim_r'], SPEC['sup_front'], SPEC['bones'], OLD_EYE, args.voxel, hashlib.sha1(open(SL.__file__, 'rb').read()).hexdigest(), code_key('build_bone', 'tube', 'spline', 'balls', 'add_mesh', 'evaluated', 'to_b'))
    f1 = os.path.join(CACHE, 'bone_%s.npz' % k1); hit = os.path.exists(f1)
    if hit:
        d = np.load(f1); bone = (d['V'], d['F'])
    else:
        bone = build_bone(SPEC); np.savez_compressed(f1, V=bone[0], F=bone[1])
    REPORT['stages']['bone'] = dict(cached=hit, seconds=round(time.time() - t, 2), key=k1, vertices=int(len(bone[0])))
    # stage 2: eye
    t = time.time(); eye = build_eye(SPEC); k2 = skey(SPEC['pupil'], SPEC['cornea_z'], SPEC['globe_d'], SPEC['cornea_r'], SPEC['limbus_r'], code_key('build_eye'))
    REPORT['stages']['eye'] = dict(cached=False, seconds=round(time.time() - t, 2), key=k2)
    # stage 3: gauge
    t = time.time(); REPORT['gauge'] = gauge(SPEC, bone[0], eye); REPORT['missing'] = list(MISSING)
    REPORT['stages']['gauge'] = dict(seconds=round(time.time() - t, 2))
    np.savez_compressed(os.path.join(args.out, 'skull_frame.npz'), boneV=bone[0], boneF=bone[1], eye_centre=eye['centre'], eye_r=eye['r'], cornea_z=SPEC['cornea_z'],
                        ballV=eye['meshes']['ball'][0], ballF=eye['meshes']['ball'][1], corneaV=eye['meshes']['cornea'][0], corneaF=eye['meshes']['cornea'][1])
    # stage 4: views
    S = None; kcode = code_key('scene', 'render_view', 'material', 'mesh_object')
    for name in (QUICK if args.quick else tuple(VIEWS)):
        t = time.time(); k4 = skey(k1, k2, name, VIEWS[name], args.size, args.samples, kcode); f4 = os.path.join(CACHE, 'skull_%s_%s.png' % (name, k4)); hit = os.path.exists(f4)
        if not hit:
            if S is None: S = scene(bone, eye)
            render_view(S, name, f4)
        shutil.copy(f4, os.path.join(args.out, '%s_clay.png' % name))
        REPORT['stages']['view ' + name] = dict(cached=hit, seconds=round(time.time() - t, 2))
        print('skull_build: view', name, 'cached' if hit else 'rendered', round(time.time() - t, 2), 's', flush=True)
    if S is not None:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(args.out, 'skull_frame.blend'))
    json.dump(REPORT, open(os.path.join(args.out, 'report.json'), 'w'), indent=1)
    print('skull_build: gauge', json.dumps(REPORT['gauge']), flush=True)


main()
