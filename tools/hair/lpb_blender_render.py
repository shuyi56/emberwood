"""The low ponytail with the bangs left down, in Blender: the tail thread's two Blender steps in one job, for the
render queue (John 2026-12-13, "Show blender render").

    python3 rq_run.py -- tools/hair/lpb_blender_render.py DIR --out OUT [--nc 20000] [--views front,sideL,back]

DIR holds guides.npz (X, n: the front locks after the end declump, then the hung tail), lines.npz (hold: the length
each guide is held to the band; 0 for the front locks) and groups.npy (0 tail, 1 front right, 2 front left: each side
of the fringe is its own interpolation group, so no child blends hair from both sides of the part or a front lock with
band hair; docs/hair/curtain-bangs-lessons.md, lock IDs as interpolation groups), and tie.npz (pony_tie.py's cord).
Step 1 is pony_blender_interp.py with the tail thread's settings (docs/hair/low-ponytail.md: Max Neighbors 2, 12 lock
groups, the clumps at 12 mm and 4.5 mm, Hair Curves Noise 0.25 mm at scale 18, no Trim). Step 2 is pony_render.py (the
curtain bangs' scene, lights and orthographic cameras; clay, Cycles). Both cache on their inputs.
"""
import hashlib, json, os, runpy, sys
a = sys.argv[1:]
D = a[0]; OUT = a[len(a) - 1 - a[::-1].index('--out') + 1]          # (the queue appends its own --out: the last one wins)
nc = a[a.index('--nc') + 1] if '--nc' in a else '20000'
views = a[a.index('--views') + 1] if '--views' in a else 'front,sideL,back'
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
os.environ['PONY_NC'] = nc
dens = os.path.join(D, 'density.npz')                  # optional: the local density map (pony_blender_interp PONY_DENSITY)
if os.path.exists(dens):
    os.environ['PONY_DENSITY'] = dens
V = {'lpb': {'nb': 2, 'groups': 12, 'clump': 1, 'use': [0, 1, 2], 'noise_mm': 0.25, 'noise_scale': 18.0,
             'wisps': os.path.join(D, 'groups.npy')}}
key = hashlib.md5(b''.join(open(os.path.join(D, f), 'rb').read() for f in ('guides.npz', 'lines.npz', 'groups.npy', 'density.npz') if os.path.exists(os.path.join(D, f)))
                  + open(os.path.join(here, 'pony_blender_interp.py'), 'rb').read() + json.dumps(V).encode() + nc.encode()).hexdigest()[:12]
hair_dir = os.path.join(D, 'interp-' + key)
if not os.path.exists(os.path.join(hair_dir, 'lpb.npz')):
    os.makedirs(hair_dir, exist_ok=True)
    sys.argv = ['pony_blender_interp.py', os.path.join(D, 'guides.npz'), os.path.join(D, 'lines.npz'), hair_dir, json.dumps(V)]
    runpy.run_path(os.path.join(here, 'pony_blender_interp.py'), run_name='__main__')
else:
    print('interp: cached', hair_dir, flush=True)
sys.argv = ['pony_render.py', os.path.join(hair_dir, 'lpb.npz'), os.path.join(D, 'tie.npz'), OUT, '--views', views]
runpy.run_path(os.path.join(here, 'pony_render.py'), run_name='__main__')
