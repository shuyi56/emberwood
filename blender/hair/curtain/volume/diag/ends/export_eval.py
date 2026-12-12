# Build the render scene exactly as build.py does (env flags as given) and export the evaluated hair curves.
import sys, os, numpy as np
sys.path.insert(0, '/home/user/emberwood/blender/hair/curtain')
import build, bpy
d = dict(np.load(sys.argv[1])); out = sys.argv[2]
build.scene(bpy, d, 'hair', None)
dg = bpy.context.evaluated_depsgraph_get()
res = {}
for ob in bpy.data.objects:
    if ob.type != 'CURVES' or ob.hide_render: continue
    ev = ob.evaluated_get(dg); cv = ev.data
    P = np.zeros(len(cv.points) * 3, np.float32); cv.attributes['position'].data.foreach_get('vector', P); P = P.reshape(-1, 3)
    M = np.array(ob.matrix_world); P = P @ M[:3, :3].T + M[:3, 3]
    off = np.zeros(len(cv.curves) + 1, np.int32); cv.curve_offset_data.foreach_get('value', off)
    res[ob.name + '__P'] = P; res[ob.name + '__off'] = off
    print(ob.name, len(cv.curves), len(P))
np.savez_compressed(out, **res)
