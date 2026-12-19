#!/usr/bin/env python3
"""The Rust eye build and face solve against Python on a real head, with the error numbers and timings:

    python3 tools/solvers/face/face_rs/check_eye.py GEO.json WORKDIR [key=value ...]

GEO.json is dump-geo.cjs's dump; key=value are eye_region's parameters (the face thread's current settings, e.g.
sleeve=1 crestFixed=1 eyeAhead=0 nasalIn=12 nasalOut=45 lacrimal=1 enRound=6). Writes WORKDIR/check_eye.json:

  iterations  one eye's moulding (stage=3) after N iterations, Rust against Python, with the fat pad as set and with
              padFull=0. The pad's contact is tested as tq < 1 with tq exactly 1 on the rim's row (the pad's line runs
              from the crease to the rim's skin), so its sign there is the last bit of the arithmetic: Python's own
              solve moves as much under a 1e-14 mm change (knife_edge below). With the pad off the two agree to rounding.
  knife_edge  the columns whose rim-row pad contact flips when the rim's depth moves 1e-14 mm, in Python alone
  eyes        both eyes end to end (eye_mould's run without the gauge and clay), Python and Rust: seconds, and the
              head's points against each other, with the pad as set and with padFull=0
  cache       the Rust run again (every stage loaded), and with carveDepth changed (only the carve re-runs)
  face_solve  face_outline, face_planes and perioral_fat run once on the Python eyes for the goals; then face_solve
              in Python and in Rust on the same inputs
Each Python run is FACE_BACKEND=python (scipy and trimesh), the reference.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); FACE = os.path.dirname(HERE)
sys.path.insert(0, FACE)
K_MM = 219 / 8.6

EYES = r'''
import sys, os, time, json
geo, out = sys.argv[1:3]; kv = sys.argv[3:] + ['mould=1']
sys.path.insert(0, %r)
import eye_region as ER
os.makedirs(out, exist_ok=True); T = {}; t0 = time.time(); tmp = os.path.join(out, 'one_eye.json')
for side, src, dst in ((1, geo, tmp), (-1, tmp, os.path.join(out, 'geo.json'))):
    t = time.time(); ER.main([src, dst, '--side', str(side)] + kv); T['eye %%+d' %% side] = round(time.time() - t, 2)
os.remove(tmp); T['total'] = round(time.time() - t0, 2); print('TIMES ' + json.dumps(T))
''' % FACE


def run_eyes(backend, geo, out, kv):
    r = subprocess.run([sys.executable, '-c', EYES, geo, out] + kv, env=dict(os.environ, FACE_BACKEND=backend), capture_output=True, text=True, check=True)
    return json.loads([q for q in r.stdout.splitlines() if q.startswith('TIMES ')][-1][6:])


def heads(a, b):
    A, B = (np.array(json.load(open(p))['nt']['v']).reshape(-1, 3) * K_MM for p in (a, b))
    if A.shape != B.shape: return dict(points=[len(A), len(B)])
    e = np.linalg.norm(A - B, axis=1); return dict(max_mm=float(e.max()), p99_mm=float(np.percentile(e, 99)), mean_mm=float(e.mean()))


def one_eye_inputs(geo, pr, side=1):
    import eye_region as ER, lid_seat as LS
    dd = json.load(open(geo)); V = np.array(dd['nt']['v'], float).reshape(-1, 3) * LS.K; F = np.array(dd['nt']['f']).reshape(-1, 3).astype(np.int64)
    E = [b for b in (np.array(e['v'], float).reshape(-1, 3) * LS.K for e in dd['eyes']) if np.sign(b[:, 0].mean()) == side][0]; E[:, 2] += pr.get('eyeAhead', ER.EYE_AHEAD); c, r = LS.fit_ball(E)
    yaw = np.arctan2(abs(c[0]), pr.get('gazeDist', ER.GAZE_DIST)); pit = -np.radians(pr.get('gazePaintUp', ER.GAZE_PAINT_UP))
    Ry = np.array([[np.cos(yaw), 0, -side * np.sin(yaw)], [0, 1, 0], [side * np.sin(yaw), 0, np.cos(yaw)]]); Rx = np.array([[1, 0, 0], [0, np.cos(pit), np.sin(pit)], [0, -np.sin(pit), np.cos(pit)]])
    return V, F, (E - c) @ (Ry @ Rx).T + c, c, r


def iterations(geo, kv, Ns=(1, 20, 300)):
    import fast, face_rs, eye_region as ER, eye_mould as EM, lid_seat as LS, eye_hollow as EH, lid_shell
    out = {}
    for label, extra in (('pad as set', []), ('padFull=0', ['padFull=0'])):
        pr = {k: v[0] for k, v in LS.FREE.items()}; pr.update(EH.defaults()); pr.update(hollowUp=0.0, foldThick=4.0)
        for x in kv + extra + ['mould=1', 'stage=3']: k, v = x.split('='); pr[k] = float(v)
        V, F, E, c, r = one_eye_inputs(geo, pr); cap = {}; FR, rs0, st0 = fast._FR, lid_shell.relax_soft, EM.stages
        EM.stages = lambda a: cap.__setitem__('o', st0(a)) or cap['o']; fast._FR = None
        try:
            for N in Ns:
                lid_shell.relax_soft = lambda *a, **k: rs0(*a, **dict(k, iters=N)); t = time.time(); ER.build(geo, 1, pr, cache=None); tp = time.time() - t
                t = time.time(); R = face_rs.eye_build(V, F, E, c, float(r), 1.0, {k: float(v) for k, v in dict(pr, mouldIters=N).items()}, None); tr = time.time() - t
                e = np.linalg.norm(cap['o'][0] - R['G'], axis=2)
                out['%s, %d iterations' % (label, N)] = dict(max_mm=float(e.max()), p99_mm=float(np.percentile(e, 99)), python_s=round(tp, 2), rust_s=round(tr, 2))
                print(label, N, out['%s, %d iterations' % (label, N)], flush=True)
        finally:
            fast._FR, lid_shell.relax_soft, EM.stages = FR, rs0, st0
    return out


def knife_edge(geo, kv):
    import fast, eye_region as ER, eye_mould as EM, lid_seat as LS, eye_hollow as EH
    pr = {k: v[0] for k, v in LS.FREE.items()}; pr.update(EH.defaults()); pr.update(hollowUp=0.0, foldThick=4.0)
    for x in kv + ['mould=1']: k, v = x.split('='); pr[k] = float(v)
    cap = {}; st0, FR = EM.stages, fast._FR; fast._FR = None

    class Stop(Exception): pass

    def grab(a): cap['a'] = a; raise Stop
    EM.stages = grab
    try: ER.build(geo, 1, pr, cache=None)
    except Stop: pass
    finally: EM.stages, fast._FR = st0, FR
    a = cap['a']; Kc = a['G0'][a['Kr']]; pad = EH.fat_pad(a['C']['th'], pr) * (1 - a['C']['nasal'])

    def inside(zR):
        R0 = a['c'] + a['rhoE'][:, None] * a['er'] + zR[:, None] * a['ez']; ch = R0 - Kc; return (((R0 - Kc) * ch).sum(1) / np.linalg.norm(ch, axis=1) ** 2 < 1) & (pad > 0.05)
    base = inside(a['zR'])
    return dict(columns_with_pad=int((pad > 0.05).sum()), inside_on_rim_row=int(base.sum()), **{'flip_at_%g_mm' % s: int((inside(a['zR'] + s) != base).sum()) for s in (1e-14, -1e-14)})


def main(a):
    geo, work = a[0], a[1]; kv = a[2:]; os.makedirs(work, exist_ok=True); R = {}
    R['knife_edge'] = knife_edge(geo, kv); print('knife edge', R['knife_edge'], flush=True)
    R['iterations'] = iterations(geo, kv)
    R['eyes'] = {}
    for label, extra in (('pad as set', []), ('padFull=0', ['padFull=0'])):
        d = os.path.join(work, label.replace(' ', '_').replace('=', ''))
        tp = run_eyes('python', geo, d + '_py', kv + extra); tr = run_eyes('rust', geo, d + '_rs', kv + extra)
        R['eyes'][label] = dict(python=tp, rust=tr, heads=heads(d + '_py/geo.json', d + '_rs/geo.json')); print('eyes', label, R['eyes'][label], flush=True)
    d = os.path.join(work, 'pad_as_set_rs')
    R['cache'] = dict(all_loaded=run_eyes('rust', geo, d, kv), carve_changed=run_eyes('rust', geo, d, kv + ['carveDepth=0.7']))
    py_eyes = os.path.join(work, 'pad_as_set_py', 'geo.json'); ch = os.path.join(work, 'chain'); os.makedirs(ch, exist_ok=True); env = dict(os.environ, FACE_BACKEND='python')
    for scr, src, dst in (('face_outline.py', py_eyes, 'o.json'), ('face_planes.py', os.path.join(ch, 'o.json'), 'p.json'), ('perioral_fat.py', os.path.join(ch, 'p.json'), 't3.json')):
        subprocess.run([sys.executable, os.path.join(FACE, scr), src, os.path.join(ch, dst)], env=env, check=True, capture_output=True)
    fs = {}
    for be in ('python', 'rust'):
        o = os.path.join(work, 'fs_' + be); os.makedirs(o, exist_ok=True); t = time.time()
        subprocess.run([sys.executable, os.path.join(FACE, 'face_solve.py'), geo, py_eyes, os.path.join(ch, 't3.json'), os.path.join(o, 'out.json')], env=dict(os.environ, FACE_BACKEND=be), check=True, capture_output=True)
        i = json.load(open(os.path.join(o, 'out.json')))['info']['face_solve']; fs[be] = dict(wall_s=round(time.time() - t, 2), seconds=i['seconds'], ties=i['ties'], pad_pressure=i['pad_pressure'])
    fs['heads'] = heads(os.path.join(work, 'fs_python', 'out.json'), os.path.join(work, 'fs_rust', 'out.json')); R['face_solve'] = fs; print('face_solve', fs, flush=True)
    json.dump(R, open(os.path.join(work, 'check_eye.json'), 'w'), indent=1); print('written', os.path.join(work, 'check_eye.json'))


if __name__ == '__main__':
    main(sys.argv[1:])
