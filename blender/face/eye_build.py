"""One eye of a Face Creator face built in Blender (John 2026-12-09: "Show a full eye build in blender now", "Try to
build the reference eye in blender"). The geometry is the creator's own, cut out by
tools/face-creator/face-structure/scripts/eye_export.py: the skin and lids round the eye, the eyeball, the caruncle.
Blender lays the materials and renders the eye from five sides, in clay and in colour.

    blender -b -P blender/face/eye_build.py -- --eye EYE.npz --out DIR [--quick] [--size 900] [--samples 32] [--cache DIR]
    (through the queue: rq.py add ... --view "blender/face/eye_build.py --eye /mnt/project-files/face-sculpt-study/eye-build/reference_eye.npz")

Stages, each cached under CACHE keyed on its own inputs: 1 the scene's meshes (the eye file and the build code); 2 each
view and look (the scene's key, the camera, the render settings, the material code). --quick draws front, three-quarter
and profile only. Frames: mm, origin the corneal apex, x out from the midline (temple +), up, forward. Blender: (x, -forward, up).
Faces and hair stay the creator's: this only lays and lights what the creator built."""
import argparse
import hashlib
import inspect
import json
import math
import os
import shutil
import sys
import time

import bpy
import numpy as np

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
ap = argparse.ArgumentParser()
ap.add_argument('--eye', default='/mnt/project-files/face-sculpt-study/eye-build/reference_eye.npz')
ap.add_argument('--out', default='/tmp/eye-build')
ap.add_argument('--quick', action='store_true')
ap.add_argument('--size', type=int, default=900)
ap.add_argument('--samples', type=int, default=32)
ap.add_argument('--cache', default=None)
ap.add_argument('--tag', default=None)
ap.add_argument('--mirror-light', action='store_true', help='key and fill mirrored left to right, to judge each eye in the same light (John 2026-12-10, "one eye is fixed but the other is not")')
ap.add_argument('--light', choices=('studio', 'sun'), default='studio', help='studio: three softboxes, key, fill and rim (John 2026-12-10 "Rebuild the renderer ... for studio lighting"); sun: the old two suns, kept to compare')
ap.add_argument('--face', action='store_true', help='the file is a whole head (both eyes, same frame: origin the +x eye\'s corneal apex): draw the whole face, front, three-quarter and profile (John 2026-12-10 "Show the full face")')
args = ap.parse_args(argv)
os.makedirs(args.out, exist_ok=True)
CACHE = args.cache or ('/mnt/project-files/face-sculpt-study/cache/eye-build' if os.path.isdir('/mnt/project-files') else os.path.join(args.out, 'cache'))
os.makedirs(CACHE, exist_ok=True)
REPORT = dict(stages={}, eye=args.eye)


def fkey(path):
    return hashlib.sha1(open(path, 'rb').read()).hexdigest()[:12]


def code_key(*names):
    return hashlib.sha1(''.join(inspect.getsource(globals()[n]) for n in names).encode()).hexdigest()[:12]


def to_b(V):
    V = np.asarray(V, float); return np.stack([V[:, 0], -V[:, 2], V[:, 1]], 1)


def mesh_object(name, V, F, smooth=True):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in V], [], [tuple(int(i) for i in f) for f in F]); me.update()
    if smooth:
        for p in me.polygons: p.use_smooth = True
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); return ob


def eye_colours(ang, limbus, pupil):
    """per-point colour of the ball from its angle off the gaze axis: sclera, a dark limbal ring, an olive iris with a
    darker collarette, the pupil. The Reference face's iris (the creator's paintEye): olive green-brown"""
    sclera = np.array([0.80, 0.77, 0.72]); iris_o = np.array([0.34, 0.30, 0.10]); iris_i = np.array([0.46, 0.40, 0.12])
    ring = np.array([0.10, 0.08, 0.04]); pup = np.array([0.01, 0.01, 0.01])
    t = np.clip((ang - pupil) / max(limbus - pupil, 1e-6), 0, 1)
    iris = iris_i[None] * (1 - t[:, None]) + iris_o[None] * t[:, None]
    iris = iris * (1 - 0.35 * np.exp(-((t - 0.3) / 0.06) ** 2))[:, None]      # (the collarette)
    c = np.where((ang < limbus)[:, None], iris, sclera[None])
    lr = np.exp(-((ang - limbus) / 0.9) ** 2)[:, None]; c = c * (1 - lr) + ring[None] * lr      # (the limbal ring, soft)
    return np.where((ang < pupil)[:, None], pup[None], c)


def material(name, rgb=None, rough=0.5, vcol=None, sss=0.0, coat=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; bs = nt.nodes.get('Principled BSDF')
    if rgb is not None: bs.inputs['Base Color'].default_value = (*rgb, 1.0)
    bs.inputs['Roughness'].default_value = rough
    if vcol:
        at = nt.nodes.new('ShaderNodeVertexColor'); at.layer_name = vcol; nt.links.new(at.outputs['Color'], bs.inputs['Base Color'])
    for k in ('Subsurface Weight', 'Subsurface'):
        if k in bs.inputs and sss: bs.inputs[k].default_value = sss; break
    if 'Subsurface Radius' in bs.inputs and sss: bs.inputs['Subsurface Radius'].default_value = (1.0, 0.35, 0.2)
    for k in ('Coat Weight', 'Clearcoat'):
        if k in bs.inputs and coat: bs.inputs[k].default_value = coat; break
    return m


def build(E):
    """the scene's meshes: skin and lids, the ball with its painted iris (vertex colours), the caruncle, a cornea shell"""
    skin = mesh_object('skin and lids', to_b(E['skinV']), E['skinF'])
    if 'skinCol' in E:      # (the creator's painted skin per vertex, ref_paint_transfer.py: sRGB to linear for the render)
        sc_ = np.asarray(E['skinCol'], float); sc_ = np.where(sc_ <= 0.04045, sc_ / 12.92, ((sc_ + 0.055) / 1.055) ** 2.4)
        pa = skin.data.color_attributes.new('paint', 'FLOAT_COLOR', 'POINT'); pa.data.foreach_set('color', np.c_[sc_, np.ones(len(sc_))].astype(np.float32).ravel())
    ball = mesh_object('eyeball', to_b(E['ballV']), E['ballF'])
    col = eye_colours(E['ballAng'], float(E['limbus']), float(E['pupil']))
    ca = ball.data.color_attributes.new('eye', 'FLOAT_COLOR', 'POINT'); ca.data.foreach_set('color', np.c_[col, np.ones(len(col))].astype(np.float32).ravel())
    car = mesh_object('caruncle', to_b(E['carV']), E['carF'])
    # (the caruncle pink, the plica paler: a translucent fold of the conjunctiva over the white, so in a photo only the
    # caruncle reads pink. Blend by the cage's tint U, 0.5 to 0.9. Plica colour EXPERIMENTAL, between the caruncle and the sclera)
    u = np.asarray(E['carU'], float) if 'carU' in E else np.zeros(len(E['carV']))
    t = np.clip((u - 0.5) / 0.4, 0, 1); t = t * t * (3 - 2 * t)
    cc = np.array([0.78, 0.40, 0.38])[None] * (1 - t[:, None]) + np.array([0.80, 0.64, 0.60])[None] * t[:, None]
    cca = car.data.color_attributes.new('car', 'FLOAT_COLOR', 'POINT'); cca.data.foreach_set('color', np.c_[cc, np.ones(len(cc))].astype(np.float32).ravel())
    return dict(skin=skin, ball=ball, car=car)


VIEWS = {      # azimuth (degrees, + toward the temple), elevation, the point looked at (mm from the apex), width in mm
    'front': dict(az=0, el=0, at=(0.0, 1.0, -4.0), w=34),
    'wide': dict(az=20, el=5, at=(2.0, 2.0, -8.0), w=50),
    'three_quarter_temple': dict(az=40, el=0, at=(1.0, 1.0, -5.0), w=34),
    'three_quarter_nose': dict(az=-30, el=0, at=(-1.0, 1.0, -5.0), w=34),
    'profile': dict(az=88, el=0, at=(4.0, 2.0, -9.0), w=44),
    'from_above': dict(az=10, el=40, at=(0.0, 0.0, -5.0), w=34),
}
QUICK = ('front', 'three_quarter_temple', 'profile', 'wide')
if args.face:      # the whole face: looked at from the head's centre line (29.7 mm toward the nose from the +x apex)
    VIEWS = {
        'face_front': dict(az=0, el=0, at=(-29.7, -45.0, -40.0), w=230),
        'face_three_quarter': dict(az=35, el=0, at=(-29.7, -45.0, -40.0), w=230),
        'face_profile': dict(az=88, el=0, at=(-29.7, -45.0, -60.0), w=240),
        'face_eyes': dict(az=0, el=0, at=(-29.7, 0.0, -10.0), w=110),
    }
    QUICK = tuple(VIEWS)
LOOKS = ('clay', 'colour')


# Studio portrait lighting (John 2026-12-10, "Rebuild the renderer for face creator for studio lighting"). Three softboxes
# aimed at the head, in place of two suns. Each light's irradiance at the head is set directly: an area light of power P
# seen on its axis from d (much larger than its size) gives E = P / (pi d^2), since Cycles gives it radiance P / (pi A).
# - key, loop lighting: 25 to 50 deg to the side of the face, 'roughly one foot above the subject's eye level', angled
#   down (SLR Lounge, '5 common key light patterns'). Here 40 deg to the viewer's left and 25 deg up (EXPERIMENTAL within
#   that range), a 90 cm octabox at 1.2 m, so it spans about 40 deg and its shadows have soft edges.
# - fill: near the camera's line of sight so its own shadows fall behind the forms (Cambridge in Colour, 'Portrait fill
#   lighting'), a large 150 cm source 10 deg to the right, 5 deg up. The ratio (key + fill) : fill = 3 : 1, the
#   portrait ratio Sekonic's studio-ratio class calls the usual portrait light (2 : 1 softer, 6 : 1 dramatic); ratio
#   defined as the ASC does (Wikipedia, 'Lighting ratio'). The world's dim grey counts in the fill.
# - rim: behind the head on the side away from the key, above it (B&H, 'Three-point portraiture lighting'), a 30 x 90 cm
#   strip box, 135 deg round and 35 deg up, to lift the jaw, cheek and hair edge off the background. Level EXPERIMENTAL.
STUDIO = dict(dist=1200.0, key=dict(az=-40, el=25, size=900, E=3.2), fill=dict(az=10, el=5, size=1500, dist=1500.0),
              ratio=3.0, rim=dict(az=135, el=35, size=(300, 900), E=2.4), world=0.15, view='AgX')
# (view: AgX rolls the highlights off the way film and a camera's tone curve do; 'Standard' clipped the key-lit clay to
# near white and flattened the form, first studio render #442.)


def studio_lights(sc, at):
    from mathutils import Vector
    m = -1 if args.mirror_light else 1
    amb = 0.5 * STUDIO['world'] * math.pi * 0.5      # the world's share of the fill, about half its sky unoccluded
    fillE = max(STUDIO['key']['E'] / (STUDIO['ratio'] - 1) - amb, 0.0)
    for name, L, E in (('key', STUDIO['key'], STUDIO['key']['E']), ('fill', STUDIO['fill'], fillE), ('rim', STUDIO['rim'], STUDIO['rim']['E'])):
        az, el = math.radians(m * L['az']), math.radians(L['el']); d = L.get('dist', STUDIO['dist'])
        lt = bpy.data.lights.new(name, 'AREA')
        if isinstance(L['size'], tuple):
            lt.shape = 'RECTANGLE'; lt.size, lt.size_y = L['size']
        else:
            lt.shape = 'DISK'; lt.size = L['size']
        lt.energy = E * math.pi * d * d
        ob = bpy.data.objects.new(name, lt); sc.collection.objects.link(ob)
        dirv = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
        ob.location = Vector(tuple(at)) + d * dirv
        ob.rotation_euler = (-dirv).to_track_quat('-Z', 'Y').to_euler()
        if hasattr(ob, 'visible_camera'):
            ob.visible_camera = False
    w = sc.world; w.node_tree.nodes['Background'].inputs[1].default_value = STUDIO['world']
    try:
        sc.view_settings.view_transform = STUDIO['view']
    except TypeError:
        sc.view_settings.view_transform = 'Filmic'


def scene(E):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = args.samples; sc.cycles.use_denoising = True
    sc.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new('grey'); w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (0.5, 0.5, 0.5, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.6; sc.world = w
    O = build(E)
    M = dict(clay=dict(skin=material('clay skin', (0.62, 0.62, 0.60), 0.75), ball=material('clay ball', (0.70, 0.70, 0.68), 0.75), car=material('clay caruncle', (0.62, 0.62, 0.60), 0.75)),
             colour=dict(skin=material('skin', None if 'skinCol' in E else (0.72, 0.52, 0.42), 0.55, sss=0.15, vcol='paint' if 'skinCol' in E else None), ball=material('eye', None, 0.08, vcol='eye', coat=1.0),
                         car=material('caruncle', None, 0.25, vcol='car', sss=0.2)))
    if args.light == 'studio':
        studio_lights(sc, to_b([VIEWS[QUICK[0]]['at']])[0])
    else:
        sun = bpy.data.lights.new('key', 'SUN'); sun.energy = 3.2; sun.angle = math.radians(10); so = bpy.data.objects.new('key', sun); sc.collection.objects.link(so)
        so.rotation_euler = (math.radians(50), 0, math.radians(25 if args.mirror_light else -25))      # (from above, the viewer's left: the brow shades the lid)
        # fill: near the camera's axis (5 deg above, 10 deg to the right) and soft, so its shadows fall behind the forms and
        # do not show (Cambridge in Colour, 'Portrait fill lighting': "the simplest location for a fill light is near the
        # camera's line of sight ... any shadows cast by the fill light won't be visible"). It was 15 deg above the horizon
        # and 40 deg to the right, a raking light that laid the nose's long shadow across the left cheek (John 2026-12-10,
        # "why is the right side correct but the left side shadow is so much bigger": the shadow stayed on the left when the
        # face was mirrored, so it was the light, not the shape).
        fl = bpy.data.lights.new('fill', 'SUN'); fl.energy = 0.8; fl.angle = math.radians(30); fo = bpy.data.objects.new('fill', fl); sc.collection.objects.link(fo); fo.rotation_euler = (math.radians(85), 0, math.radians(-10 if args.mirror_light else 10))
    cam = bpy.data.cameras.new('view'); cam.type = 'ORTHO'; co = bpy.data.objects.new('view', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_end = 2000
    return dict(sc=sc, cam=co, O=O, M=M)


def render_view(S, name, look, path):
    v = VIEWS[name]; sc = S['sc']; co = S['cam']; az, el = math.radians(v['az']), math.radians(v['el'])
    for k, ob in S['O'].items():
        ob.data.materials.clear(); ob.data.materials.append(S['M'][look][k])
    at = to_b([v['at']])[0]; d = 300.0
    dirv = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    co.location = tuple(at + d * dirv); co.rotation_euler = (math.radians(90) - el, 0, az); co.data.ortho_scale = v['w']
    sc.render.resolution_x = args.size; sc.render.resolution_y = int(args.size * 0.8); sc.render.resolution_percentage = 100
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    t = time.time(); E = dict(np.load(args.eye)); ke = fkey(args.eye)
    k1 = hashlib.sha1(repr((ke, code_key('build', 'eye_colours', 'mesh_object', 'to_b'))).encode()).hexdigest()[:12]
    REPORT['stages']['load'] = dict(seconds=round(time.time() - t, 2), key=k1, skin=len(E['skinV']), ball=len(E['ballV']), caruncle=len(E['carV']))
    S = None; names = QUICK if args.quick else tuple(VIEWS); kcode = code_key('scene', 'render_view', 'material', 'studio_lights') + repr((STUDIO, args.light, args.mirror_light))
    for name in names:
        for look in LOOKS:
            t = time.time(); k2 = hashlib.sha1(repr((k1, name, VIEWS[name], look, args.size, args.samples, kcode)).encode()).hexdigest()[:12]
            f2 = os.path.join(CACHE, 'eye_%s_%s_%s.png' % (name, look, k2)); hit = os.path.exists(f2)
            if not hit:
                if S is None: S = scene(E)
                render_view(S, name, look, f2)
            shutil.copy(f2, os.path.join(args.out, '%s_%s.png' % (name, look)))
            REPORT['stages']['view %s %s' % (name, look)] = dict(cached=hit, seconds=round(time.time() - t, 2))
            print('eye_build: view', name, look, 'cached' if hit else 'rendered', round(time.time() - t, 2), 's', flush=True)
    json.dump(REPORT, open(os.path.join(args.out, 'report.json'), 'w'), indent=1)


main()
