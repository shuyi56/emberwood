"""The face's bony frame with the eyeball seated in it, built in Blender (John 2026-12-11: "unify everything, blender is
the single source of truth, build it first then derive and map").

Step 1 of the face's one source: the bones the face hangs on and the eyeball in its orbit, and nothing else. The skin,
the lids and the soft forms are laid over this in later steps; the Face Creator's baseline is then derived from the
finished head, not the other way round.

    blender -b -P blender/face/skull_build.py -- --out DIR [--quick] [--size 900] [--samples 24] [--cache DIR]
    (through the queue: rq.py add ... --view "blender/face/skull_build.py --quick")

Frame: mm, x across from the midline, y up, z forward (the creator head's own frame at 219 mm head height).
Blender: (x, -z, y).

Stages, each cached on disk by its own inputs:
  1 bone     the bony parts as round tubes along their skeleton lines, fused by a voxel remesh  (spec + code)
  2 eye      the eyeball and its cornea                                                           (spec + code)
  3 gauge    the eye's seat read off the built meshes against the published numbers              (stage 1 and 2 keys)
  4 views    clay, orthographic front, three-quarter, profile, and the orbit close up            (per view)

SPEC holds every number with its source. PROVISIONAL marks a number carried over from the old fit to the creator's
skin (tools/face-creator/face-structure/scripts/skull_complex.py); those are to be replaced from craniometric tables.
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

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
ap = argparse.ArgumentParser()
ap.add_argument('--out', default='/tmp/skull-build')
ap.add_argument('--quick', action='store_true')
ap.add_argument('--size', type=int, default=900)
ap.add_argument('--samples', type=int, default=24)
ap.add_argument('--cache', default=None)
ap.add_argument('--voxel', type=float, default=0.6, help='voxel size of the bone remesh, mm')
args, _ = ap.parse_known_args(argv)
os.makedirs(args.out, exist_ok=True)
CACHE = args.cache or ('/mnt/project-files/face-sculpt-study/cache/skull-build' if os.path.isdir('/mnt/project-files') else os.path.join(args.out, 'cache'))
os.makedirs(CACHE, exist_ok=True)
REPORT = dict(stages={})

SPEC = dict(
    # the eye
    pupil=(29.7, 115.0),          # PROVISIONAL: the old reference face's pupil (x from the midline, height)
    cornea_z=79.3,                # PROVISIONAL: the corneal apex's forward place on that face
    globe_d=24.2,                 # eyeball across, mm (Bekerman, Gottlieb, Vaiman 2014, "Variations in eyeball diameters of the healthy adults": transverse 24.2)
    cornea_r=7.8, limbus_r=5.85,  # corneal radius of curvature 7.8 mm, corneal diameter 11.7 mm (standard values; Gullstrand's eye)
    # the orbit's opening
    orbit_w=38.1, orbit_h=32.9,   # women's orbital breadth and height (Siriraj Med J 2017, Thai women, n 35); EyeWiki "Bony anatomy of the orbit": about 40 x 35
    globe_off=(1.5, 1.5),         # the globe sits 1 to 2 mm closer to the roof and the lateral wall than the opening's centre (Stephan and Davidson 2008, "The placement of the human eyeball and canthi")
    rim_r=4.0,                    # the rim's own roundness (tube radius), EXPERIMENTAL
    # the rim's front surface relative to the corneal apex, mm (+ in front), by clock angle (0 lateral, 90 up, 180 medial, 270 down)
    rim_front={
        0: -15.4,      # lateral rim: Hertel exophthalmometry, white women mean 15.4 mm, normal 12 to 21 (EyeWiki, "Exophthalmometry")
        90: 4.6,       # supraorbital: the brow's skin 10 mm in front of the cornea (Yaremchuk, "Infraorbital rim", Plastic Surgery Key) less 5.4 mm of tissue (De Greef et al. 2006, women 18 to 29, supraorbital)
        180: -6.0,     # medial (anterior lacrimal crest): PROVISIONAL, carried from skull_complex.py, no source yet
        270: -8.9,     # infraorbital: the skin 3 mm behind the cornea (Yaremchuk, ibid.) less 5.9 mm of tissue (CT, women, infraorbital)
        45: -3.0, 135: -1.0, 225: -7.5, 315: -13.0,      # EXPERIMENTAL: eased between the four measured points
    },
    # the rest of the facial skeleton: PROVISIONAL, the node lines of skull_complex.py (fitted under the creator's skin
    # by tissue depth, De Greef et al. 2006). (x, y, z) nodes and radii, mm.
    bones=dict(
        zygoma=([(45, 104, 62.3), (46.6, 94, 54.0), (52, 96, 44), (58.2, 99, 32), (60.2, 100, 18), (59.6, 101, 6)], [5, 4, 4.5, 3.5, 3.5, 3]),
        maxilla=([(20, 100, 72.3), (18.2, 84.4, 63.4), (17, 66, 76.3)], [5, 6, 6]),
        tooth_arch=([(3, 60, 82), (16, 60, 77), (20.6, 60, 63.5), (26, 61, 54), (30, 62, 46), (30, 64, 38)], [7, 7, 7.5, 8, 8, 7]),
        mandible_border=([(3, 10, 85), (7.8, 12, 75), (11.2, 27.1, 56.2), (17.3, 32.8, 35.5), (26.0, 32.1, 10.6), (29.2, 35.1, 0.6), (39.4, 55, -2), (42, 75, 0), (45, 95, 5)], [5, 5, 5, 5, 5, 5, 5, 5, 4]),
        mandible_alveolar=([(3, 36, 85), (16, 37, 79), (24, 40, 60), (29, 44, 40), (33, 50, 24)], [6, 6, 6, 6, 5]),
        coronoid=([(36, 52, 22), (40, 75, 22), (43, 90, 24)], [4, 4, 3]),
    ),
)
# Not built yet (no bone under the forehead, the nose or the skull's vault): the frontal bone with the glabella and the
# brow ridges, the nasal bones and the nose's opening, the cranial vault. They need their own sourced measurements.
MISSING = ('frontal bone, glabella and brow ridges', 'nasal bones and the nose opening', 'cranial vault')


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


def orbit_rim(S, n=16):
    """the rim's centre line and radius: a superellipse (the orbit's opening is a rounded rectangle) of the measured
    breadth and height, its centre set so the globe lies closer to the roof and the lateral wall, the depth by angle so
    the rim's FRONT surface sits where the sources put it relative to the cornea"""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False); a, b, e = S['orbit_w'] / 2, S['orbit_h'] / 2, 2.6
    cx = S['pupil'][0] - S['globe_off'][0]; cy = S['pupil'][1] - S['globe_off'][1]      # (the opening's centre is medial of and below the globe's)
    x = cx + a * np.sign(np.cos(th)) * np.abs(np.cos(th)) ** (2 / e); y = cy + b * np.sign(np.sin(th)) * np.abs(np.sin(th)) ** (2 / e)
    ks = sorted(S['rim_front']); ang = np.radians(ks + [360]); zf = np.array([S['rim_front'][k] for k in ks] + [S['rim_front'][ks[0]]])
    z = S['cornea_z'] + np.interp(th, ang, zf) - S['rim_r']
    return np.c_[x, y, z], np.full(n, S['rim_r'])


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


def build_bone(S):
    """one fused bone mesh for both sides; returns (V, F) in the Blender frame"""
    bm = bmesh.new()
    for sx in (1, -1):
        m = np.array([sx, 1, 1.0])
        p, r = orbit_rim(S); p, r = spline(p, r, closed=True); tube(bm, p * m, r, closed=True)
        for name, (pts, rad) in S['bones'].items():
            p, r = spline(pts, rad); tube(bm, p * m, r)
    me = bpy.data.meshes.new('bone raw'); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new('bone raw', me); bpy.context.scene.collection.objects.link(ob)
    md = ob.modifiers.new('fuse', 'REMESH'); md.mode = 'VOXEL'; md.voxel_size = args.voxel; md.adaptivity = 0.0; md.use_smooth_shade = True
    dg = bpy.context.evaluated_depsgraph_get(); ev = ob.evaluated_get(dg); m2 = ev.to_mesh(); m2.calc_loop_triangles()
    V = np.array([v.co[:] for v in m2.vertices]); F = np.array([t.vertices[:] for t in m2.loop_triangles]); ev.to_mesh_clear()
    bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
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
    """the eye's seat, read off the built bone: the rim's front-most bone at the four clock points against the cornea"""
    P = np.stack([boneV[:, 0], boneV[:, 2], -boneV[:, 1]], 1); c = eye['centre']; apex = S['cornea_z']
    cx = S['pupil'][0] - S['globe_off'][0]; cy = S['pupil'][1] - S['globe_off'][1]; a, b = S['orbit_w'] / 2, S['orbit_h'] / 2
    out = {}
    for name, (dx, dy), src in (('lateral rim', (a, 0), -15.4), ('supraorbital rim', (0, b), 4.6), ('medial rim', (-a, 0), -6.0), ('infraorbital rim', (0, -b), -8.9)):
        m = (np.abs(P[:, 0] - (cx + dx)) < 2.0) & (np.abs(P[:, 1] - (cy + dy)) < 2.0)
        out[name] = dict(built=round(float(P[m, 2].max() - apex), 2) if m.any() else None, source=src)
    # the opening, measured between the rim's inner faces at the centre's height and at its middle
    row = P[(np.abs(P[:, 1] - cy) < 1.0) & (P[:, 0] > 0) & (P[:, 2] > apex - 30)]; col = P[(np.abs(P[:, 0] - cx) < 1.0) & (P[:, 2] > apex - 30) & (np.abs(P[:, 1] - cy) < 30)]
    out['opening'] = dict(width_centre_line=S['orbit_w'], height_centre_line=S['orbit_h'], source='38.1 x 32.9 (women), about 40 x 35 (EyeWiki)')
    out['globe'] = dict(diameter=2 * eye['r'], cornea_bulge=round(eye['bulge'], 2), centre=[round(float(v), 2) for v in c], source='24.2 mm across')
    out['globe to roof'] = round(float(cy + b - c[1]), 2); out['globe to floor'] = round(float(c[1] - (cy - b)), 2)
    out['globe to lateral wall'] = round(float(cx + a - c[0]), 2); out['globe to medial wall'] = round(float(c[0] - (cx - a)), 2)
    return out


def mesh_object(name, V, F):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in V], [], [tuple(int(i) for i in f) for f in F]); me.update()
    for p in me.polygons: p.use_smooth = True
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); return ob


def material(name, rgb, rough=0.7):
    m = bpy.data.materials.new(name); m.use_nodes = True; bs = m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (*rgb, 1.0); bs.inputs['Roughness'].default_value = rough; return m


VIEWS = {      # azimuth (+ toward the +x side), elevation, the point looked at (mm), width in mm
    'front': dict(az=0, el=0, at=(0.0, 75.0, 40.0), w=190),
    'three_quarter': dict(az=35, el=0, at=(0.0, 75.0, 40.0), w=190),
    'profile': dict(az=90, el=0, at=(0.0, 75.0, 40.0), w=190),
    'orbit_front': dict(az=0, el=0, at=(29.7, 113.0, 70.0), w=70),
    'orbit_profile': dict(az=90, el=0, at=(29.7, 113.0, 70.0), w=70),
    'orbit_above': dict(az=0, el=89, at=(29.7, 113.0, 70.0), w=70),
}
QUICK = ('front', 'three_quarter', 'profile', 'orbit_front', 'orbit_profile')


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
    t = time.time(); k1 = skey(SPEC['pupil'], SPEC['cornea_z'], SPEC['orbit_w'], SPEC['orbit_h'], SPEC['globe_off'], SPEC['rim_r'], SPEC['rim_front'], SPEC['bones'], args.voxel, code_key('build_bone', 'tube', 'spline', 'orbit_rim', 'to_b'))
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
