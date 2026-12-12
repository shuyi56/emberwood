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
  3b skin    (--skin) step 2: the creator-derived reference head warped onto the bone (tissue_warp.py)  (stage 1 + its code)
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
import skull_sdf as SS
import face_pegs as FP
import guide_face as GF

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
ap = argparse.ArgumentParser()
ap.add_argument('--out', default='/tmp/skull-build')
ap.add_argument('--quick', action='store_true')
ap.add_argument('--size', type=int, default=900)
ap.add_argument('--samples', type=int, default=24)
ap.add_argument('--cache', default=None)
ap.add_argument('--colour', action='store_true', help='with --skin: the colour pass (creator skin paint, lip red on our outline, the Warden violet iris)')
ap.add_argument('--only', default=None, help='comma-separated view names: draw only these (a cheap crop instead of the whole quick set)')
ap.add_argument('--skin', action='store_true', help='step 2: the reference head warped onto the skull (tissue_warp.py), skin views')
ap.add_argument('--h', type=float, default=0.6, help='grid step of the bone field, mm (0.8 for a draft)')
args, _ = ap.parse_known_args(argv)
os.makedirs(args.out, exist_ok=True)
CACHE = args.cache or ('/mnt/project-files/face-sculpt-study/cache/skull-build' if os.path.isdir('/mnt/project-files') else os.path.join(args.out, 'cache'))
os.makedirs(CACHE, exist_ok=True)
REPORT = dict(stages={})

LM, LM_RESID = SL.landmarks()
OLD_EYE = (115.0, 79.3)      # PROVISIONAL: the old head's corneal apex (height, depth); only sets where the skull sits in the head's frame
SHIFT = np.array([0.0, OLD_EYE[0] - LM['cornea'][1], OLD_EYE[1] - LM['cornea'][2]])
SPEC = dict(
    pupil=(float(LM['cornea'][0]), OLD_EYE[0]), cornea_z=OLD_EYE[1],      # from the bone: Hertel's 15.4 mm in front of the lateral rim, 1.5 mm up and out of the opening's centre
    globe_d=24.2,                 # eyeball across, mm (Bekerman, Gottlieb, Vaiman 2014, "Variations in eyeball diameters of the healthy adults": transverse 24.2)
    cornea_r=7.8, limbus_r=5.85,  # corneal radius of curvature 7.8 mm, corneal diameter 11.7 mm (standard values; Gullstrand's eye)
)
MISSING = ('tooth roots and shapes beyond ellipsoid crowns', 'the skull base, the mastoid and the ear opening', 'the nasal septum and conchae', 'sutures and foramina')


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
    """the cranium and the jaw as one carved solid each (skull_sdf.py), in the landmark frame; returns their quads"""
    G, F, tc = SS.cranium(LM, args.h); V, Q = SS.surface_nets(F, G.lo, G.h); del F
    print('skull_build: cranium field and mesh', tc, 's', len(V), 'vertices', flush=True)
    Gm, Fm, _, tm = SS.mandible(LM, args.h); Vm, Qm = SS.surface_nets(Fm, Gm.lo, Gm.h)
    Gt, Ft, tt = SS.teeth(LM, min(args.h, 0.5)); Vt, Qt = SS.surface_nets(Ft, Gt.lo, Gt.h)
    return dict(V=V, Q=Q, Vm=Vm, Qm=Qm, Vt=Vt, Qt=Qt)


def _cap(rad, th0, th1, nr, ns, ahead, pole0=False, pole1=False):
    """a band of a sphere between polar angles th0 and th1 (0 is straight ahead, -y in Blender), its centre `ahead` mm
    in front of the ball's; nr rings by ns segments. pole0 (th0 = 0) or pole1 (th1 = pi) closes that end with one point.
    Built here, not as a UV sphere, so the edge lies exactly on the limbus and no ring crosses the pupil."""
    th = np.linspace(th0, th1, nr)
    if pole0: th = th[1:]
    if pole1: th = th[:-1]
    ph = np.linspace(0, 2 * np.pi, ns, endpoint=False); n = len(th)
    V = [[rad * math.sin(t) * math.cos(f), -(ahead + rad * math.cos(t)), rad * math.sin(t) * math.sin(f)] for t in th for f in ph]
    F = [[i * ns + j, i * ns + (j + 1) % ns, (i + 1) * ns + (j + 1) % ns] for i in range(n - 1) for j in range(ns)] + \
        [[i * ns + j, (i + 1) * ns + (j + 1) % ns, (i + 1) * ns + j] for i in range(n - 1) for j in range(ns)]
    if pole0: k = len(V); V.append([0.0, -(ahead + rad), 0.0]); F += [[k, (j + 1) % ns, j] for j in range(ns)]
    if pole1: k = len(V); V.append([0.0, -(ahead - rad), 0.0]); F += [[k, (n - 1) * ns + j, (n - 1) * ns + (j + 1) % ns] for j in range(ns)]
    return np.array(V, float), np.array(F, np.int64)[:, ::-1].copy()      # (wound so the normals face outward)


IRIS_GEO = dict(
    root_back=0.6,     # PROVISIONAL: the iris root sits this far behind the limbus plane (it springs from the ciliary body, behind the
                       # corneoscleral junction). Chosen so the anterior chamber is 2.95 mm deep at the pupil: the Tehran Eye Study (Hashemi
                       # 2009, PMID 19470087) and later population studies put the mean central ACD near 2.9 to 3.1 mm, women below men
    margin_fwd=0.3,    # the pupil margin rests on the lens, a little forward of the root: the iris is a shallow cone, not a flat disc
    collarette=1.5,    # the collarette, the iris's thickest ridge, about 1.5 mm out from the pupil margin (Wikipedia, Iris (anatomy))
    collar_h=0.15,     # PROVISIONAL: how far the collarette stands forward of the cone, mm
    tuck=0.25,         # the iris runs this far under the sclera's cut edge, so no gap shows at the limbus
)


def build_eye(S):
    """the eye as its parts (John 2026-12-11, "rebuild the iris properly"): the sclera (a sphere of the measured diameter,
    open at the limbus, where the white really ends), the cornea (a cap of the corneal radius through the limbus), the
    iris (a shallow cone in the anterior chamber, behind the cornea, its pupil an exact circle) and the dark pupil behind
    it. The old ball was a 64 x 32 UV sphere with the iris painted on as vertex colours: the 2 mm pupil fell between its
    first two rings, so the pupil edge followed the triangles and read square. Corneal apex at the spec's place; returns
    the ball's centre and radius and the meshes' (V, F), Blender frame"""
    r = S['globe_d'] / 2; Rc = S['cornea_r']; lim = S['limbus_r']; G = IRIS_GEO
    zl = math.sqrt(r * r - lim * lim); cc = zl - math.sqrt(Rc * Rc - lim * lim); bulge = cc + Rc - r      # (how far the cornea stands out of the ball)
    out = {'ball': _cap(r, math.asin(lim / r), np.pi, 72, 192, 0.0, pole1=True),
           'cornea': _cap(Rc, 0.0, math.asin(lim / Rc), 40, 192, cc, pole0=True)}
    # the iris: rings from the pupil margin to just under the sclera's edge, forward distance from the ball's centre
    p = PUPIL_R; rho = np.r_[np.linspace(p, lim + G['tuck'], 48)]; ns = 256; ph = np.linspace(0, 2 * np.pi, ns, endpoint=False)
    u = np.clip((rho - p) / (lim - p), 0, 1); fwd = zl - G['root_back'] + G['margin_fwd'] * (1 - u) + G['collar_h'] * np.exp(-((rho - p - G['collarette']) / 0.5) ** 2)
    V = np.array([[q * math.cos(f), -z, q * math.sin(f)] for q, z in zip(rho, fwd) for f in ph])
    F = [[i * ns + j, (i + 1) * ns + (j + 1) % ns, i * ns + (j + 1) % ns] for i in range(len(rho) - 1) for j in range(ns)] + \
        [[i * ns + j, (i + 1) * ns + j, (i + 1) * ns + (j + 1) % ns] for i in range(len(rho) - 1) for j in range(ns)]
    out['iris'] = (V, np.array(F, np.int64))
    # the pupil: a dark disc a little behind the margin (the lens and the eye's dark inside), wider than the pupil
    ph = np.linspace(0, 2 * np.pi, 128, endpoint=False); zb = zl - G['root_back'] - 0.4
    Vp = np.r_[[[0.0, -zb, 0.0]], np.c_[(p + 0.6) * np.cos(ph), np.full(128, -zb), (p + 0.6) * np.sin(ph)]]
    out['pupil'] = (Vp, np.array([[0, 1 + j, 1 + (j + 1) % 128] for j in range(128)], np.int64))
    centre = np.array([S['pupil'][0], S['pupil'][1], S['cornea_z'] - r - bulge])
    acd = r + bulge - (zl - G['root_back'] + G['margin_fwd'])
    return dict(centre=centre, r=r, bulge=bulge, meshes=out, acd=acd)


def mesh_object(name, V, F):
    me = bpy.data.meshes.new(name); me.from_pydata(V.tolist() if hasattr(V, 'tolist') else V, [], F.tolist() if hasattr(F, 'tolist') else F); me.update()
    for p in me.polygons: p.use_smooth = True
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); return ob


def material(name, rgb, rough=0.7):
    m = bpy.data.materials.new(name); m.use_nodes = True; bs = m.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (*rgb, 1.0); bs.inputs['Roughness'].default_value = rough; return m


EYE_AT = (SPEC['pupil'][0], SPEC['pupil'][1] - 2.0, SPEC['cornea_z'] - 9.0)
VIEWS = {      # azimuth (+ toward the +x side), elevation, the point looked at (mm), width in mm
    'front': dict(az=0, el=0, at=(0.0, 100.0, 5.0), w=250),
    'three_quarter': dict(az=35, el=0, at=(0.0, 100.0, 5.0), w=250),
    'profile': dict(az=90, el=0, at=(0.0, 100.0, 5.0), w=250),
    'back_quarter': dict(az=145, el=10, at=(0.0, 100.0, 5.0), w=250),
    'orbit_front': dict(az=0, el=0, at=EYE_AT, w=80),
    'orbit_profile': dict(az=90, el=0, at=EYE_AT, w=80),
    'orbit_three_quarter': dict(az=40, el=5, at=EYE_AT, w=80),
    'orbit_above': dict(az=0, el=89, at=EYE_AT, w=80),
}
QUICK = ('front', 'three_quarter', 'profile', 'orbit_front', 'orbit_profile', 'orbit_three_quarter')
for _n in ('front', 'three_quarter', 'profile'):
    VIEWS['skin_' + _n] = dict(VIEWS[_n], at=(0.0, 95.0, 0.0), w=280)
VIEWS['skin_back'] = dict(az=180, el=0, at=(0.0, 95.0, 0.0), w=280)
VIEWS['skin_eye_three_quarter'] = dict(az=35, el=0, at=(SPEC['pupil'][0] - 12, SPEC['pupil'][1] - 15, SPEC['cornea_z'] + 5), w=110)
VIEWS['skin_mouth_front'] = dict(az=0, el=0, at=(0.0, SPEC['pupil'][1] - 58, SPEC['cornea_z'] + 10), w=110)
VIEWS['skin_mouth_three_quarter'] = dict(az=35, el=0, at=(0.0, SPEC['pupil'][1] - 58, SPEC['cornea_z'] + 10), w=110)
VIEWS['skin_jaw_three_quarter'] = dict(az=35, el=-12, at=(0.0, SPEC['pupil'][1] - 80, SPEC['cornea_z'] + 5), w=110)      # (chin and jaw from below the side)
VIEWS['skin_jaw_profile'] = dict(az=90, el=-12, at=(0.0, SPEC['pupil'][1] - 80, SPEC['cornea_z'] - 15), w=110)
VIEWS['skin_iris_front'] = dict(az=0, el=0, at=(SPEC['pupil'][0], SPEC['pupil'][1], SPEC['cornea_z']), w=26)      # one eye, for the iris
VIEWS['skin_iris_three_quarter'] = dict(az=30, el=0, at=(SPEC['pupil'][0], SPEC['pupil'][1], SPEC['cornea_z'] - 4), w=26)
VIEWS['skin_eyes_front'] = dict(az=0, el=0, at=(0.0, SPEC['pupil'][1], SPEC['cornea_z']), w=84)      # both eyes, for the inner corners
VIEWS['skin_corner_front'] = dict(az=0, el=0, at=(SPEC['pupil'][0] - 11, SPEC['pupil'][1] - 2, SPEC['cornea_z'] - 6), w=34)
VIEWS['skin_corner_three_quarter'] = dict(az=30, el=0, at=(SPEC['pupil'][0] - 11, SPEC['pupil'][1] - 2, SPEC['cornea_z'] - 6), w=34)
QUICK_SKIN = ('skin_front', 'skin_three_quarter', 'skin_profile', 'skin_eye_three_quarter', 'skin_mouth_front', 'skin_mouth_three_quarter')


def build_skin(bone):
    """step 2: the Face Creator's own head set on the bone by one gentle warp through the depth pegs (guide_face.py;
    John 2026-12-11, "rebuild the face properly using that as a guide"), in the landmark frame, with its ears"""
    b = GF.build(bone, CACHE); V = np.r_[b['V'], b['earV']]; F = np.r_[b['F'], b['earF'] + len(b['V'])]
    col = np.r_[b['col'], np.tile(np.median(b['col'][b['V'][:, 2] > 40], axis=0)[None], (len(b['earV']), 1))]      # (the ears take the face's median skin)
    return dict(V=V, F=F, col=col, gauge=np.array(json.dumps(FP.gauge(b['V'], b['F'], b['cp']))), feats=np.array(json.dumps([])), report=np.array(json.dumps(b['report'])))


IRIS = [[30, 20, 48], [58, 40, 96], [92, 66, 146], [132, 102, 188], [176, 150, 214]]      # the Warden's violet iris, rim to pupil (blender/warden/warden.py M_EYE)
PUPIL_R = 2.0      # PROVISIONAL: pupil radius at rest in indoor light, mm (2 to 4 mm)


def lin(c):
    c = np.asarray(c, float); return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def vcol_material(name, rough=0.5, sss=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; bs = nt.nodes.get('Principled BSDF')
    at = nt.nodes.new('ShaderNodeVertexColor'); at.layer_name = 'col'; nt.links.new(at.outputs['Color'], bs.inputs['Base Color'])
    for k in ('Subsurface Weight', 'Subsurface'):
        if k in bs.inputs and sss: bs.inputs[k].default_value = sss; break
    if 'Subsurface Radius' in bs.inputs and sss: bs.inputs['Subsurface Radius'].default_value = (1.0, 0.35, 0.2)
    bs.inputs['Roughness'].default_value = rough; return m


def set_vcol(ob, rgb_lin):
    a = ob.data.color_attributes.new('col', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', np.c_[rgb_lin, np.ones(len(rgb_lin))].astype(np.float32).ravel())


def ball_colours(V):
    """the sclera, darkening into a soft limbal ring at its cut edge (the limbus): by the angle off the gaze axis"""
    r = SPEC['globe_d'] / 2; d = V / np.linalg.norm(V, axis=1)[:, None]; ang = np.degrees(np.arccos(np.clip(-d[:, 1], -1, 1)))
    limbus = math.degrees(math.asin(SPEC['limbus_r'] / r)); c = np.tile(lin(np.array([0.80, 0.77, 0.72]))[None], (len(V), 1))
    ring = np.exp(-((ang - limbus) / 1.2) ** 2)[:, None]; return c * (1 - 0.6 * ring) + lin(np.array([0.30, 0.26, 0.30]))[None] * 0.6 * ring


IRIS_PAT = dict(      # the iris's surface patterns, mm (John 2026-12-11, "proper noise algorithms for the patterns")
    R0=4.0,            # the radius of the unwrapped cylinder the noises are read on: arc lengths near the collarette come out in mm
    fibre_wave=0.25,   # PROVISIONAL: the radial trabeculae's spacing (they read 0.1 to 0.2 mm wide in slit-lamp photos; no published norm found)
    ruff_w=0.2,        # PROVISIONAL: the pupillary ruff's width at the margin (a thin scalloped dark rim)
    collar_wobble=0.3, # PROVISIONAL: how far the collarette's zigzag swings in and out of its 1.5 mm radius
    crypt=(0.6, 1.2),  # PROVISIONAL: a crypt's size across and along the radius (lens-shaped pits; Wikipedia gives no size)
    crypt_band=1.1,    # crypts lie either side of the collarette, within this distance of it, and at the iris base
    furrow_wave=0.45,  # PROVISIONAL: the spacing of the circular contraction folds in the outer ciliary zone
)


def _in(node, *names):
    """a node input by the first name that exists (Blender renames sockets between versions)"""
    for n in names:
        for i in node.inputs:
            if i.identifier == n and i.enabled: return i
        for i in node.inputs:
            if i.name == n and i.enabled: return i
    raise KeyError('%s has none of %s; it has %s' % (node.bl_idname, names, [i.name for i in node.inputs]))


def _out(node, *names):
    for n in names:
        if n in node.outputs: return node.outputs[n]
    raise KeyError('%s has none of %s; it has %s' % (node.bl_idname, names, [o.name for o in node.outputs]))


def iris_material():
    """the iris painted in layers, the way an ocularist paints a prosthetic iris (Lefohn et al. 2003, "An ocularist's
    approach to human iris synthesis": many semi-transparent layers over a base), each anatomical feature made with the
    noise that fits its shape (Wikipedia, Iris (anatomy); John 2026-12-11, "proper noise algorithms for the patterns"):
      stroma base    the Warden's violet ramp by distance from the pupil's centre, dark at the root
      trabeculae     anisotropic Gabor noise (Lagae et al. 2009, "Procedural noise using sparse Gabor convolution"), its
                     sinusoid running round the iris so the stripes run along the radius: fine radial fibres
      Schwalbe folds the same Gabor, finer, inside the collarette (the radial folds from the margin to the collarette)
      collarette     a ring 1.5 mm out whose radius swings in and out by Perlin fBm read on the direction: the zigzag ridge
      crypts         Worley cellular noise (Worley 1996, "A cellular texture basis function"; Blender's Voronoi F1) on a
                     space stretched along the radius, half the cells kept: lens-shaped dark pits either side of the
                     collarette and at the iris base
      furrows        Gabor with its sinusoid along the radius: circular contraction folds in the outer ciliary zone
      ruff           a thin dark rim at the pupil margin, scalloped by high-frequency Perlin noise
    Every noise is read on seamless coordinates (the unit direction from the centre, not an angle, so there is no seam),
    and the same layers give a bump (fibres and collarette up, crypts and furrows down) that the cornea refracts."""
    G = IRIS_PAT; p = PUPIL_R; lim = SPEC['limbus_r']
    m = bpy.data.materials.new('iris'); m.use_nodes = True; nt = m.node_tree; N = nt.nodes; Lk = nt.links.new; bs = N.get('Principled BSDF')

    def node(kind, **kw):
        n = N.new(kind)
        for k, v in kw.items(): setattr(n, k, v)
        return n

    def math_(op, a, b=None, c=None, clamp=False):
        n = node('ShaderNodeMath', operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            if v is None: continue
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: Lk(v, n.inputs[i])
        return n.outputs[0]

    def vmath(op, a, b=None, scale=None):
        n = node('ShaderNodeVectorMath', operation=op)
        for i, v in enumerate((a, b)):
            if v is None: continue
            if isinstance(v, tuple): n.inputs[i].default_value = v
            else: Lk(v, n.inputs[i])
        if scale is not None:
            if isinstance(scale, (int, float)): _in(n, 'Scale').default_value = scale
            else: Lk(scale, _in(n, 'Scale'))
        return _out(n, 'Value') if op in ('LENGTH', 'DOT_PRODUCT', 'DISTANCE') else _out(n, 'Vector')

    def band(x, lo, hi):      # smoothstep from lo to hi
        n = node('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); Lk(x, _in(n, 'Value')); _in(n, 'From Min').default_value = lo; _in(n, 'From Max').default_value = hi
        return _out(n, 'Result')

    def mix(fac, a, b, blend='MIX'):
        n = node('ShaderNodeMix', data_type='RGBA', blend_type=blend)
        Lk(fac, n.inputs[0]) if not isinstance(fac, (int, float)) else setattr(n.inputs[0], 'default_value', fac)
        for sock, v in ((n.inputs[6], a), (n.inputs[7], b)):
            if isinstance(v, (tuple, list, np.ndarray)): sock.default_value = (*[float(x) for x in v][:3], 1.0)
            else: Lk(v, sock)
        return n.outputs[2]

    # coordinates: the iris's own plane is x, z (forward is -y)
    P = _out(node('ShaderNodeTexCoord'), 'Object'); XZ = vmath('MULTIPLY', P, (1.0, 0.0, 1.0))
    r = vmath('LENGTH', XZ); n_ = vmath('NORMALIZE', XZ)
    sep = node('ShaderNodeSeparateXYZ'); Lk(n_, sep.inputs[0]); tg = node('ShaderNodeCombineXYZ')      # the tangent, round the iris
    Lk(math_('MULTIPLY', sep.outputs['Z'], -1.0), tg.inputs['X']); Lk(sep.outputs['X'], tg.inputs['Z']); T = tg.outputs[0]
    ry = node('ShaderNodeCombineXYZ'); Lk(r, ry.inputs['Y'])
    Q = vmath('ADD', vmath('SCALE', n_, scale=G['R0']), ry.outputs[0])      # the unwrapped cylinder: round the iris at R0, along it the radius
    u = math_('DIVIDE', math_('SUBTRACT', r, p), lim - p)      # 0 at the pupil margin, 1 at the root

    def gabor(vec, freq, orient, scale=1.0):
        g = node('ShaderNodeTexGabor'); g.gabor_type = '3D'; Lk(vec, _in(g, 'Vector'))
        _in(g, 'Scale').default_value = scale; _in(g, 'Frequency').default_value = freq; _in(g, 'Anisotropy').default_value = 1.0
        o = _in(g, 'Orientation 3D', 'Orientation')
        if isinstance(orient, tuple): o.default_value = orient
        else: Lk(orient, o)
        return _out(g, 'Value')

    # trabeculae: Gabor whose sinusoid runs round the iris (orientation = tangent), wavelength fibre_wave
    fib = gabor(Q, 1.0 / G['fibre_wave'], T)
    fold = gabor(Q, 2.0 / G['fibre_wave'], T)      # Schwalbe's radial folds, finer, inside the collarette
    furrow = gabor(Q, 1.0 / G['furrow_wave'], (0.0, 1.0, 0.0))      # circular folds: sinusoid along the radius
    # collarette: radius 1.5 mm out, swung in and out by fBm on the direction
    nz = node('ShaderNodeTexNoise'); Lk(vmath('SCALE', n_, scale=3.0), _in(nz, 'Vector')); _in(nz, 'Scale').default_value = 1.0; _in(nz, 'Detail').default_value = 4.0
    rc = math_('ADD', p + IRIS_GEO['collarette'], math_('MULTIPLY', math_('SUBTRACT', _out(nz, 'Fac'), 0.5), 2 * G['collar_wobble']))
    dcol = math_('ABSOLUTE', math_('SUBTRACT', r, rc))
    collar = math_('SUBTRACT', 1.0, band(dcol, 0.05, 0.3))
    inner = math_('SUBTRACT', 1.0, band(math_('SUBTRACT', r, rc), -0.2, 0.2))      # 1 inside the collarette (the pupillary zone)
    # crypts: Worley F1 on space stretched along the radius; half the cells kept (by the cell's random colour)
    cs = node('ShaderNodeCombineXYZ'); Lk(math_('DIVIDE', r, G['crypt'][1]), cs.inputs['Y'])
    Qc = vmath('ADD', vmath('SCALE', n_, scale=G['R0'] / G['crypt'][0]), cs.outputs[0])
    vo = node('ShaderNodeTexVoronoi', voronoi_dimensions='3D', feature='F1', distance='EUCLIDEAN'); Lk(Qc, _in(vo, 'Vector')); _in(vo, 'Scale').default_value = 1.0
    sc = node('ShaderNodeSeparateColor'); Lk(_out(vo, 'Color'), sc.inputs[0]); keep = math_('GREATER_THAN', sc.outputs[0], 0.5)
    pit = math_('SUBTRACT', 1.0, band(_out(vo, 'Distance'), 0.12, 0.38))
    zone = math_('MAXIMUM', math_('SUBTRACT', 1.0, band(dcol, G['crypt_band'] * 0.6, G['crypt_band'])), band(u, 0.82, 0.92))
    crypt = math_('MULTIPLY', math_('MULTIPLY', pit, keep), zone)
    # ruff: a thin dark rim at the margin, scalloped
    nr = node('ShaderNodeTexNoise'); Lk(vmath('SCALE', n_, scale=14.0), _in(nr, 'Vector')); _in(nr, 'Scale').default_value = 1.0; _in(nr, 'Detail').default_value = 2.0
    rw = math_('ADD', G['ruff_w'] * 0.6, math_('MULTIPLY', _out(nr, 'Fac'), G['ruff_w'] * 0.8))
    ruff = math_('SUBTRACT', 1.0, math_('DIVIDE', math_('SUBTRACT', r, p), rw, clamp=True))
    # the layers
    pal = [lin(np.array(c) / 255.0) for c in IRIS]      # rim (darkest) to pupil (palest)
    ramp = node('ShaderNodeValToRGB'); Lk(u, ramp.inputs['Fac']); cr = ramp.color_ramp
    stops = [(0.0, pal[3]), (0.3, pal[4]), (0.5, pal[3]), (0.78, pal[2]), (0.93, pal[1]), (1.0, pal[0] * 0.5)]
    cr.elements[0].position, cr.elements[0].color = stops[0][0], (*stops[0][1], 1); cr.elements[1].position, cr.elements[1].color = stops[-1][0], (*stops[-1][1], 1)
    for pos, col in stops[1:-1]: e = cr.elements.new(pos); e.color = (*np.clip(col, 0, 1), 1)
    c = ramp.outputs['Color']
    fibm = node('ShaderNodeMapRange'); Lk(math_('ADD', math_('MULTIPLY', fib, math_('SUBTRACT', 1.0, inner)), math_('MULTIPLY', fold, inner)), _in(fibm, 'Value'))
    _in(fibm, 'From Min').default_value = -1.0; _in(fibm, 'From Max').default_value = 1.0; _in(fibm, 'To Min').default_value = 0.75; _in(fibm, 'To Max').default_value = 1.25
    c = mix(1.0, c, _out(fibm, 'Result'), 'MULTIPLY')
    c = mix(math_('MULTIPLY', collar, 0.55), c, pal[4] * 1.15)
    fur = math_('MULTIPLY', math_('MULTIPLY', math_('ADD', furrow, 1.0), 0.5), math_('MULTIPLY', band(u, 0.6, 0.7), math_('SUBTRACT', 1.0, band(u, 0.88, 0.95))))
    c = mix(math_('MULTIPLY', fur, 0.25), c, pal[0])
    c = mix(math_('MULTIPLY', crypt, 0.85), c, pal[0] * 0.35)
    c = mix(ruff, c, (0.05, 0.03, 0.025))
    Lk(c, bs.inputs['Base Color'])
    # relief: fibres and the collarette up, crypts and furrows down
    h = math_('ADD', math_('MULTIPLY', fib, 0.15), math_('MULTIPLY', collar, 0.5))
    h = math_('SUBTRACT', h, math_('ADD', math_('MULTIPLY', crypt, 0.6), math_('MULTIPLY', fur, 0.2)))
    bp = node('ShaderNodeBump'); Lk(h, _in(bp, 'Height')); _in(bp, 'Strength').default_value = 0.35; _in(bp, 'Distance').default_value = 0.05
    Lk(_out(bp, 'Normal'), bs.inputs['Normal'])
    bs.inputs['Roughness'].default_value = 0.55; return m


def scene(bone, eye, skin=None, colour=False):
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = args.samples; sc.cycles.use_denoising = False      # (a draft: low samples, no denoise)
    w = bpy.data.worlds.new('grey'); w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (0.5, 0.5, 0.5, 1); w.node_tree.nodes['Background'].inputs[1].default_value = 0.5; sc.world = w
    mbone = material('bone clay', (0.72, 0.70, 0.64))
    mtooth = material('tooth clay', (0.80, 0.79, 0.74), 0.5)
    for name, V, Q, m in (('cranium', bone['V'], bone['Q'], mbone), ('mandible', bone['Vm'], bone['Qm'], mbone), ('teeth', bone['Vt'], bone['Qt'], mtooth)):
        ob = mesh_object(name, to_b(V + SHIFT), Q); ob.data.materials.append(m)
    if skin is not None:
        ms = material('skin clay', (0.74, 0.66, 0.60), 0.6)
        ob = mesh_object('skin', to_b(skin['V'] + SHIFT), skin['F'])
        if colour: set_vcol(ob, lin(skin['col'])); ob.data.materials.append(vcol_material('skin paint', 0.55, sss=0.15))      # (the creator's bare skin paint, subsurface 0.15)
        else: ob.data.materials.append(ms)
    mb = material('ball clay', (0.55, 0.60, 0.68)); mc = material('cornea clay', (0.35, 0.42, 0.55))
    if colour:
        mb = vcol_material('eyeball paint', 0.35); mc = material('cornea', (1.0, 1.0, 1.0), 0.02); bsdf = mc.node_tree.nodes.get('Principled BSDF')
        for k in ('Transmission Weight', 'Transmission'):
            if k in bsdf.inputs: bsdf.inputs[k].default_value = 1.0; break
        bsdf.inputs['IOR'].default_value = 1.376      # (the cornea's refractive index)
    mi = iris_material() if colour else material('iris clay', (0.45, 0.47, 0.55)); mp = material('pupil', (0.004, 0.004, 0.005), 0.3)
    for sx in (1, -1):
        c = to_b([eye['centre'] * [sx, 1, 1]])[0]
        for name, mat in (('ball', mb), ('cornea', mc), ('iris', mi), ('pupil', mp)):
            V, F = eye['meshes'][name]; o = mesh_object('%s %+d' % (name, sx), V, F); o.location = tuple(c); o.data.materials.append(mat)      # (origin at the ball's centre: the iris shader reads object space, so the radius is from the pupil's centre)
            if colour and name == 'ball': set_vcol(o, ball_colours(V))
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
    t = time.time(); src = b''.join(open(m.__file__, 'rb').read() for m in (SL, SS))
    k1 = skey(args.h, hashlib.sha1(src).hexdigest(), code_key('build_bone'))
    f1 = os.path.join(CACHE, 'bone_%s.npz' % k1); hit = os.path.exists(f1)
    if hit:
        d = np.load(f1); bone = {k: d[k] for k in ('V', 'Q', 'Vm', 'Qm', 'Vt', 'Qt')}
    else:
        bone = build_bone(SPEC); np.savez_compressed(f1, **bone)
    REPORT['stages']['bone'] = dict(cached=hit, seconds=round(time.time() - t, 2), key=k1, vertices=int(len(bone['V']) + len(bone['Vm'])))
    # stage 2: eye
    t = time.time(); eye = build_eye(SPEC); k2 = skey(SPEC['pupil'], SPEC['cornea_z'], SPEC['globe_d'], SPEC['cornea_r'], SPEC['limbus_r'], repr(sorted(IRIS_GEO.items())), PUPIL_R, code_key('build_eye', '_cap'))
    REPORT['stages']['eye'] = dict(cached=False, seconds=round(time.time() - t, 2), key=k2)
    # stage 3: gauge (the landmark frame)
    t = time.time(); REPORT['gauge'] = SS.gauge(bone['V'], bone['Vm'], LM); REPORT['missing'] = list(MISSING)
    REPORT['stages']['gauge'] = dict(seconds=round(time.time() - t, 2))
    np.savez_compressed(os.path.join(args.out, 'skull_frame.npz'), shift=SHIFT, eye_centre=eye['centre'], eye_r=eye['r'], cornea_z=SPEC['cornea_z'], **bone)
    # stage 3b: skin (step 2)
    skin = None; k5 = None
    if args.skin:
        t = time.time(); tw_src = b''.join(open(m.__file__, 'rb').read() for m in (FP, GF, sys.modules['tissue_sdf'])) + repr((GF.WARP_SMOOTH, FP._file_key(GF.GUIDE), FP._file_key(GF.PAINT))).encode()
        k5 = skey(k1, hashlib.sha1(tw_src).hexdigest(), code_key('build_skin'))
        f5 = os.path.join(CACHE, 'skin_%s.npz' % k5); hit = os.path.exists(f5)
        if hit: skin = dict(np.load(f5))
        else: skin = build_skin(bone); np.savez_compressed(f5, **skin)
        REPORT['stages']['skin'] = dict(cached=hit, seconds=round(time.time() - t, 2), key=k5, vertices=int(len(skin['V'])))
        REPORT['skin_gauge'] = json.loads(str(skin['gauge'])); REPORT['skin_features'] = json.loads(str(skin['feats']))
        print('skull_build: skin', 'cached' if hit else 'built', REPORT['stages']['skin']['seconds'], 's', flush=True)
    # stage 4: views
    S = None; kcode = code_key('scene', 'render_view', 'material', 'mesh_object', 'ball_colours', 'vcol_material', 'set_vcol', 'lin', 'iris_material', '_cap', '_in', '_out') + repr(sorted(IRIS_PAT.items()))
    names = (QUICK_SKIN if args.quick else tuple(n for n in VIEWS if n.startswith('skin_'))) if args.skin else (QUICK if args.quick else tuple(n for n in VIEWS if not n.startswith('skin_')))
    if args.only: names = tuple(n for n in args.only.split(',') if n in VIEWS)
    for name in names:
        t = time.time(); k4 = skey(k1, k2, k5, args.colour, name, VIEWS[name], args.size, args.samples, kcode); f4 = os.path.join(CACHE, 'skull_%s_%s.png' % (name, k4)); hit = os.path.exists(f4)
        if not hit:
            if S is None: S = scene(bone, eye, skin, colour=args.colour)
            render_view(S, name, f4)
        shutil.copy(f4, os.path.join(args.out, '%s_%s.png' % (name, 'colour' if args.colour else 'clay')))
        REPORT['stages']['view ' + name] = dict(cached=hit, seconds=round(time.time() - t, 2))
        print('skull_build: view', name, 'cached' if hit else 'rendered', round(time.time() - t, 2), 's', flush=True)
    if S is not None:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(args.out, 'skull_frame.blend'))
    json.dump(REPORT, open(os.path.join(args.out, 'report.json'), 'w'), indent=1)
    print('skull_build: gauge', json.dumps(REPORT['gauge']), flush=True)


main()
