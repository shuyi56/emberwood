import bpy, sys, numpy as np
blend, out = sys.argv[-2], sys.argv[-1]
bpy.ops.wm.open_mainfile(filepath=blend)
dg = bpy.context.evaluated_depsgraph_get(); pts = []
for ob in bpy.data.objects:
    if ob.type == 'CURVES' and ob.name.startswith('layers'):
        e = ob.evaluated_get(dg); P = np.array([p.position[:] for p in e.data.points]) if False else None
        c = e.data; n = len(c.points); a = np.zeros(n * 3, np.float32); c.attributes['position'].data.foreach_get('vector', a)
        a = a.reshape(-1, 3); a = a @ np.array(ob.matrix_world)[:3, :3].T + np.array(ob.matrix_world)[:3, 3]
        pts.append(a[::3])
P = np.concatenate(pts); np.save(out, P.astype(np.float32)); print('points', len(P))
