"""Small drivers for tools that have no main of their own for a stage (run inside bind.py, so the style is bound)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import gzip
import json
import os

import numpy as np


def loose_field(head, out, n=8000, seed=11, body='mannequin'):
    """photo_waves.field2 as the photo-waves thread runs it (hair-rebuild/wavy-photo/field/field2_driver.py, field
    v14): the scalp, the colliders of the bare mannequin (or the character's body), the field, its gauges and the
    drawings. Writes out/field.npz (lines nan-padded, basin, release, hairs, sec, kind), gauges.json, flow-field.png
    and flow-field-face.png."""
    import scalp_field as SF
    import photo_waves as PW
    import wavy_flow as WF
    import groom as GR
    os.makedirs(out, exist_ok=True)
    pts = SF.load_head(head)
    surf = SF.Surface(pts)
    F = SF.build(surf)
    bodies = MQ.bodies(head)
    B = bodies['mannequin'] if body == 'mannequin' else GR.character_body(bodies['warden'], bodies['mannequin'])
    coll, depth = WF.colliders(surf, B)
    Fd = PW.field2(F, surf, depth, int(n), seed=int(seed))
    json.dump(Fd['gauges'], open(os.path.join(out, 'gauges.json'), 'w'), indent=1)
    m = max(len(l) for l in Fd['line'])
    L = np.full((len(Fd['line']), m, 3), np.nan)
    for i, l in enumerate(Fd['line']):
        L[i, :len(l)] = l
    np.savez_compressed(os.path.join(out, 'field.npz'), lines=L, basin=Fd['basin'], release=Fd['release'],
                        hairs=Fd['hairs'], sec=Fd['sec'], kind=Fd['kind'], root=Fd['root'])
    # the course before the wave: the same field with the wave's amplitude at 0 (nothing else reads it, and the roots
    # and the course take no random draw from the wave), node for node, for the wave gauge's base
    w0 = dict(PW.WAVE)
    PW.WAVE = dict(w0, amp_hh=0.0)
    Fb = PW.field2(F, surf, depth, int(n), seed=int(seed), log=lambda t: None)
    PW.WAVE = w0
    Lb = np.full(L.shape, np.nan)
    for i, l in enumerate(Fb['line']):
        Lb[i, :len(l)] = l
    np.savez_compressed(os.path.join(out, 'field-course.npz'), lines=Lb)
    bt, bz, bR = PW.body_radius(depth, nth=160, zs=np.arange(0.18, -1.0, -0.012))
    T, Z = np.meshgrid(bt, bz, indexing='ij')
    bp = np.stack([SF.AXIS[0] + bR * np.sin(T), SF.AXIS[1] - bR * np.cos(T), Z], -1).reshape(-1, 3)
    PW.draw2(Fd, np.r_[pts[pts[:, 2] > 0.15], bp], depth, os.path.join(out, 'flow-field.png'))
    PW.draw2(Fd, np.r_[pts[pts[:, 2] > 0.15], bp[bp[:, 2] > -0.6]], depth, os.path.join(out, 'flow-field-face.png'),
             views=((0, 4, 'front'), (35, 6, 'three quarter'), (70, 4, 'side on')), every=3, px=700)


# ---- family ref3d (hair from a 3D reference model's cards: tools/hair/updo3d, blender/hair/updo) ----
def _argv_main(mod, argv):
    import importlib
    import sys
    m = importlib.import_module(mod)
    sys.argv = [mod] + [str(x) for x in argv]
    return m.main()


def ref3d_field(model, head, skin, out, spacing_mm, chin_y, cache):
    """refguides.py (the cards as strands, fitted to our head and skin), then the gate's field: field.npz (the fitted
    guides, for the digest John approves) and field.png (the guides by part from the side and the back)."""
    import shutil
    _argv_main('refguides', [model, head, out, '--spacing-mm', spacing_mm, '--chin-y', chin_y, '--cache', cache, '--skin', skin])
    shutil.copyfile(os.path.join(out, 'refguides.npz'), os.path.join(out, 'field.npz'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    R = np.load(os.path.join(out, 'refguides.npz'))
    g, part = R['guides'], R['part']
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.5))
    for a, (i, j, t, s) in zip(ax, ((1, 2, 'side (her left)', -1), (0, 2, 'back', 1))):
        for p, col in ((0, '#c0392b'), (2, '#d4ac0d'), (1, '#1e8449')):
            for q in g[part == p]:
                q = q[np.isfinite(q[:, 0])]
                a.plot(s * q[:, i] if i == 1 else q[:, i], q[:, j], color=col, lw=0.4)
        a.set_aspect('equal'); a.set_title(t + ': outer red, loose yellow, bun green'); a.axis('off')
    fig.savefig(os.path.join(out, 'field.png'), dpi=110, bbox_inches='tight')


def ref3d_hair(head, ratios, refviews, out, ref, skin, roots, cache):
    """blender/hair/updo/guides.py --ref: the inner layer from our scalp roots (UPDO_ROOTS of them), every hair the
    cards stand for, the bun settled, wisps brushed onto the neck, kinks relaxed, no strand over the eyes."""
    os.environ['UPDO_ROOTS'] = str(int(roots))
    _argv_main('guides', [head, ratios, refviews, out, '--cache', cache, '--ref', ref, '--head-mesh', skin])


def ref3d_look(guides, out, refviews, anchor, views, size, samples):
    """build.py twice on one scene: the clay render and the colour-coded layer render, both with the reference above."""
    import importlib
    import sys
    b = importlib.import_module('build')
    for mode, s in (('clay', samples), ('layers', 16)):
        sys.argv = ['build', guides, out, '--parts', 'all', '--mode', mode, '--views', views, '--size', size, '--samples', s,
                    '--ref', refviews, '--anchor', anchor]
        b.main()
