"""A light_bake_mesh.npz (blender/face/bake_mesh_light.py) smoothed as apply-light-bake.py smooths its bake, written as JSON for
fc_head_preview.cjs:  python3 bake_to_preview.py light_bake_mesh.npz GEO.json OUT.json [smoothing passes]"""
import json, sys, numpy as np
import os; HERE = os.path.dirname(os.path.abspath(__file__))
import importlib.util; sp = importlib.util.spec_from_file_location('alb', os.path.join(HERE, '..', '..', 'face-creator', 'apply-light-bake.py')); alb = importlib.util.module_from_spec(sp); sp.loader.exec_module(alb)
b = np.load(sys.argv[1]); g = json.load(open(sys.argv[2])); F = np.array(g['nt']['f']).reshape(-1, 3)
A = alb.smooth(np.asarray(b['amb'], float), F, int(sys.argv[4]) if len(sys.argv) > 4 else alb.SMOOTH)
lum = A @ [0.2126, 0.7152, 0.0722]; used = np.zeros(len(A), bool); used[F.ravel()] = True
print('amb median %.3f p5 %.3f p95 %.3f' % (np.median(lum[used]), np.percentile(lum[used], 5), np.percentile(lum[used], 95)))
json.dump(dict(amb=np.round(A.ravel(), 4).tolist()), open(sys.argv[3], 'w'))
