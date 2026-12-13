"""Stage 1 of tools/mannequin: the Blender body's meshes, as they stand in the figure's idle pose, written to an npz.

    python3 tools/mannequin/blend_export.py BODY.blend OUT.npz

Runs inside Blender's Python (the bpy module: `pip install bpy`). Reads frame 1 (the idle) of the saved figure,
evaluates each mesh with its modifiers (the rig's pose and any subdivision), and writes for each of MESHES its
vertices (design units: one unit is one design pixel, z up from the floor, the figure facing -y) and its faces as
triangles, under keys '<name>/v' and '<name>/f'. mannequin.py calls this once per .blend (keyed on the file's bytes).
"""
import sys

import numpy as np

MESHES = ('Skin body', 'Neck', 'Hand.L', 'Hand.R', 'Head shape')


def main(blend, out):
    import bpy
    bpy.ops.wm.open_mainfile(filepath=blend)
    bpy.context.scene.frame_set(1)
    dg = bpy.context.evaluated_depsgraph_get()
    res = {}
    for name in MESHES:
        o = bpy.data.objects.get(name)
        if o is None:
            print('blend_export: no mesh', name, file=sys.stderr)
            continue
        e = o.evaluated_get(dg)
        me = e.to_mesh()
        me.calc_loop_triangles()
        M = np.array(o.matrix_world)
        v = np.zeros(len(me.vertices) * 3)
        me.vertices.foreach_get('co', v)
        v = v.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        f = np.zeros(len(me.loop_triangles) * 3, dtype=np.int64)
        me.loop_triangles.foreach_get('vertices', f)
        res[name + '/v'] = v.astype(np.float64)
        res[name + '/f'] = f.reshape(-1, 3).astype(np.int32)
        e.to_mesh_clear()
    np.savez_compressed(out, **res)
    print('blend_export: wrote', out, {k: v.shape for k, v in res.items()})


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    main(*argv[:2])
