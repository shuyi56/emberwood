"""The dyed blonde groom as cheap locks in Cycles, to judge its colour only (John 2026-12-03: "show the render for the
hair in blender, cheap locks, only want to see color").

    python3 rq_run.py --quality check -- blender/hair/blonde_locks.py --npz FILE [--views front,side,back] [--size 600]
            [--samples 32] [--lock-mm 1.6] [--copies 3] [--spread-mm 2.5] [--sky 1.2] [--sun 1.5] --out DIR

FILE from tools/hair/blonde_blender_prep.py: the strands at 16 points each with the dye's linear colour per point, the
mannequin head and body. The hair is the Principled Hair BSDF in its colour parametrisation (Chiang et al. 2016: the
same colour-to-absorption mapping as render.py's), so the colour is the recipe's, light and shade are traced. One sun
in the mannequin light's direction (render.LIGHT0) and a grey sky for the fill. The head and body are grey clay.
Each strand is drawn as COPIES fibres LOCK_MM wide spread about it (see hair()).
"""
import math
import os
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
opt = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d  # noqa: E731
NPZ, OUT = opt('--npz'), opt('--out', 'out')
VIEWS = opt('--views', 'front,side,back').split(',')
SIZE, SAMPLES, LOCK_MM = int(opt('--size', 600)), int(opt('--samples', 32)), float(opt('--lock-mm', 1.6))
COPIES, SPREAD_MM = int(opt('--copies', 3)), float(opt('--spread-mm', 2.5))
SKY = float(opt('--sky', 1.2))   # the fill; with SUN, set so the share of hair above L* 78 is the photo's (1.7%; 3h: 2.3/3.6/0.8%)
SUN = float(opt('--sun', 1.5))   # John 2026-12-03 "fix these white moments": at 3.0, 15% of the front's curls went above L* 78 (dye tops at 76)
CAM_Z, ORTHO = float(opt('--cam-z', 0.15)), float(opt('--ortho', 2.1))   # the frame's centre height and width (HH): long hair needs a taller one
TURN = '--turn-light' in argv   # the sun turns with the camera, as render.py's LIGHT does (a turntable): with a fixed sun the back and side views
                                # were lit only by the sky from behind and the waves read flat (John 2026-12-19 "it flattened it")
DENOISE = '--no-denoise' not in argv   # the denoiser smooths single strands away at low samples
AZ = dict(front=0, three=45, side=90, back3q=135, back=180)
MM = 1 / 219.0                 # the groom's unit is the head height, 219 mm


def mesh(name, V, F, col):
    me = bpy.data.meshes.new(name); me.from_pydata(V.tolist(), [], F.tolist())
    for p in me.polygons:
        p.use_smooth = True
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = 0.7
    me.materials.append(m)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    return o


def hair(d):
    cnt = d['counts'].astype(np.int64); P = d['p'].astype(np.float32); C = d['col'].astype(np.float32)
    # each strand as COPIES fibres spread SPREAD_MM about it, zero at the root: the colour parametrisation is the colour
    # of a hair mass after many bounces (Chiang et al. 2016), so a lone layer of wide locks reads paler and greyer
    # than its colour (first check: chroma 7-8 against the recipe's 17-20); a mass of thinner fibres lets light bounce
    k = len(cnt); n = int(cnt[0]); t1 = np.linspace(0, 1, n)
    g = np.random.default_rng(5); Ps = [P]; Cs = [C]
    for _ in range(COPIES - 1):
        off = g.normal(0, SPREAD_MM * MM, (k, 1, 3)) * np.minimum(t1 / 0.15, 1)[None, :, None]
        Ps.append((P.reshape(k, n, 3) + off).reshape(-1, 3)); Cs.append(C)
    P = np.concatenate(Ps).astype(np.float32); C = np.concatenate(Cs); cnt = np.tile(cnt, COPIES)
    hc = bpy.data.hair_curves.new('Blonde locks'); hc.add_curves(cnt.tolist())
    hc.attributes['position'].data.foreach_set('vector', P.ravel())
    t = np.concatenate([np.linspace(0, 1, c) for c in cnt])
    r = 0.5 * LOCK_MM * MM * (1 - 0.7 * np.clip((t - 0.8) / 0.2, 0, 1))      # (the lock thins to its tip)
    ra = hc.attributes.get('radius') or hc.attributes.new('radius', 'FLOAT', 'POINT')
    ra.data.foreach_set('value', r.astype(np.float32))
    ca = hc.attributes.new('hair_col', 'FLOAT_COLOR', 'POINT')
    ca.data.foreach_set('color', np.c_[C, np.ones(len(C), np.float32)].ravel())
    m = bpy.data.materials.new('blonde'); m.use_nodes = True; nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new('ShaderNodeOutputMaterial'); bs = nt.nodes.new('ShaderNodeBsdfHairPrincipled')
    try:
        bs.parametrization = 'COLOR'
    except (AttributeError, TypeError):
        pass
    at = nt.nodes.new('ShaderNodeAttribute'); at.attribute_name = 'hair_col'
    nt.links.new(at.outputs['Color'], bs.inputs['Color'])
    for k, v in (('Roughness', 0.28), ('Radial Roughness', 0.35)):
        if k in bs.inputs:
            bs.inputs[k].default_value = v
    nt.links.new(bs.outputs[0], out.inputs['Surface'])
    hc.materials.append(m)
    o = bpy.data.objects.new('Blonde locks', hc); bpy.context.scene.collection.objects.link(o)
    return o


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    d = np.load(NPZ)
    mesh('Head', d['head_v'], d['head_f'], (0.62, 0.62, 0.64))
    mesh('Body', d['body_v'], d['body_f'], (0.62, 0.62, 0.64))
    hair(d)
    # the mannequin light: a sun from render.LIGHT0's direction, a grey sky for the fill
    L = d['light'] / np.linalg.norm(d['light'])
    sun = bpy.data.lights.new('Key', 'SUN'); sun.energy = SUN; sun.angle = math.radians(8)
    so = bpy.data.objects.new('Key', sun); sc.collection.objects.link(so)
    so.rotation_euler = _aim(-L)
    w = bpy.data.worlds.new('World'); sc.world = w; w.use_nodes = True
    w.node_tree.nodes['Background'].inputs['Color'].default_value = (0.5, 0.5, 0.52, 1); w.node_tree.nodes['Background'].inputs['Strength'].default_value = SKY
    sc.render.engine = 'CYCLES'; sc.cycles.samples = SAMPLES; sc.cycles.use_denoising = DENOISE
    sc.cycles.max_bounces = 32; sc.cycles.transmission_bounces = 32; sc.cycles.glossy_bounces = 32   # (light through the mass)
    sc.render.resolution_x = SIZE; sc.render.resolution_y = int(SIZE * 1.05)
    sc.view_settings.view_transform = 'Standard'; sc.render.film_transparent = False
    cam = bpy.data.cameras.new('Cam'); cam.type = 'ORTHO'; cam.ortho_scale = ORTHO
    co = bpy.data.objects.new('Cam', cam); sc.collection.objects.link(co); sc.camera = co
    os.makedirs(OUT, exist_ok=True)
    for v in VIEWS:
        a = math.radians(AZ[v]); fwd = np.array([-math.sin(a), math.cos(a), 0.0])
        co.location = (np.array([0, 0, CAM_Z]) - 6 * fwd).tolist(); co.rotation_euler = _aim(fwd)
        if TURN:
            c, s_ = math.cos(a), math.sin(a)
            Lr = np.array([c * L[0] - s_ * L[1], s_ * L[0] + c * L[1], L[2]])
            so.rotation_euler = _aim(-Lr)
        sc.render.filepath = os.path.join(OUT, '%s.png' % v)
        bpy.ops.render.render(write_still=True)
        print('view', v, flush=True)


def _aim(direction):
    """Euler angles that point a camera or light (looking down its -Z) along direction."""
    from mathutils import Vector
    return Vector(direction.tolist()).to_track_quat('-Z', 'Y').to_euler()


main()
