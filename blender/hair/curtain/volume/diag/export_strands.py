"""Export every Nth rendered hair as a whole strand (points + offsets), to compare a hair's curve with its guides'.
python3 -c "import sys; sys.argv=['x', BLEND, OUT.npz, '25']; exec(open(this).read())" """
import bpy, sys, numpy as np
blend, out, step = sys.argv[-3], sys.argv[-2], int(sys.argv[-1])
bpy.ops.wm.open_mainfile(filepath=blend)
dg = bpy.context.evaluated_depsgraph_get(); S = []; side = []
for ob in bpy.data.objects:
    if ob.type == 'CURVES' and ob.name.startswith('layers'):
        c = ob.evaluated_get(dg).data; n = len(c.points); a = np.zeros(n * 3, np.float32)
        c.attributes['position'].data.foreach_get('vector', a); a = a.reshape(-1, 3)
        a = a @ np.array(ob.matrix_world)[:3, :3].T + np.array(ob.matrix_world)[:3, 3]
        off = np.zeros(len(c.curves) + 1, np.int32); c.curve_offset_data.foreach_get('value', off)
        for k in range(0, len(c.curves), step):
            S.append(a[off[k]:off[k + 1]]); side.append(1 if 'left' in ob.name else -1)
m = max(len(s) for s in S); A = np.full((len(S), m, 3), np.nan, np.float32)
for i, s in enumerate(S): A[i, :len(s)] = s
np.savez_compressed(out, strands=A, side=np.array(side)); print('strands', len(S), 'max points', m)
