"""Check the Rust rod hang against the Python one on the same inputs, and time both.

    python3 tools/solvers/hair/rods_rs/check.py capture OUT -- <pony_hang.py arguments>
        runs pony_hang.py with the Python solver and saves every clamped_rods.solve call's inputs and result
        (OUT/call-<k>.pkl). The run's own cache is not used (the solve must run to be captured).
    python3 tools/solvers/hair/rods_rs/check.py compare OUT [--every K]
        runs each captured call with the Rust backend, and with the Python backend on a start moved by 1e-12 HH
        (0.2 nm: rounding). The second is the yardstick: a damped relaxation with contact that has not fully settled
        (moved_mm over the tolerance) carries rounding differences into visible ones, and the Rust result cannot be
        held to less than the reference's own spread. Writes OUT/compare.json:
          per call: node distance Rust vs Python (mean, p95, max, mm), the same for Python vs perturbed Python, the
          tail's width and depth cuts for all three, the report numbers (inside, stretch, bend radius, passes, moved),
          and the run times.
    python3 tools/solvers/hair/rods_rs/check.py wasm OUT [--every K] [--passes P]
        the WASM build (js/hair_rods.mjs under node) on the first captured call, against the native Rust build on the
        same inputs (the arguments the Python wrapper hands the native module, recorded and written out).
    --every K: only every K-th strand of each call (a quick mode, about K times faster in Python).

Tolerance (stated in docs/hair/rust-solvers.md): Rust within the perturbed Python's own spread (node p95 and max no
more than 1.5 times it) and the cuts within 1 mm.
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'hair'))
import clamped_rods as CR  # noqa: E402

MM = 1.0 / 219.0


def cmd_capture(a, rest):
    calls = []
    orig = CR.solve

    def spy(X0, n, sdf, seg, **kw):
        kw2 = dict(kw); kw2.pop('log', None); kw2['backend'] = 'python'
        t = time.time(); X, rep = orig(X0, n, sdf, seg, **kw2); dt = time.time() - t
        k = len(calls)
        pickle.dump(dict(args=(X0, n, sdf, seg), kw={k_: v for k_, v in kw2.items() if k_ != 'backend'}, X=X, rep=rep,
                         seconds=dt), open(os.path.join(a.out, 'call-%d.pkl' % k), 'wb'), protocol=4)
        calls.append(dt)
        print('captured call %d: %.1f s' % (k, dt), flush=True)
        return X, rep
    os.makedirs(a.out, exist_ok=True)
    import pony_hang as PH
    PH.CR.solve = spy
    sys.argv = ['pony_hang.py'] + rest + ['--cache', os.path.join(a.out, 'nocache-%d' % os.getpid())]
    PH.main()


def cuts(X, n, at_mm=(25, 55, 100, 150)):
    """Width (x) and depth (y) of the hung rods at depths below their mean start, mm (p2 to p98)."""
    pts = np.concatenate([X[k, 1:n[k]] for k in range(len(n))])
    top = X[:, 0, 2].mean(); out = {}
    for d in at_mm:
        m = np.abs(pts[:, 2] - (top - d * MM)) < 1.5 * MM
        if m.sum() < 8:
            continue
        q = pts[m]
        out[d] = [round(float(np.percentile(q[:, c], 98) - np.percentile(q[:, c], 2)) / MM, 2) for c in (0, 1)]
    return out


def dist(A, B, n):
    live = np.arange(A.shape[1])[None] < n[:, None]
    d = np.linalg.norm(A - B, axis=2)[live] / MM
    return dict(mean=round(float(d.mean()), 4), p95=round(float(np.percentile(d, 95)), 4), max=round(float(d.max()), 4))


def cmd_compare(a):
    out = {}
    files = sorted(f for f in os.listdir(a.out) if f.startswith('call-') and f.endswith('.pkl'))
    for f in files:
        c = pickle.load(open(os.path.join(a.out, f), 'rb'))
        X0, n, sdf, seg = c['args']; kw = c['kw']
        Xp, rep_p, tp = c['X'], c['rep'], c['seconds']
        sel = np.arange(len(n))
        if a.every > 1:
            sel = sel[::a.every]
            kw = dict(kw)
            for k_ in ('hairs',):
                if kw.get(k_) is not None:
                    kw[k_] = np.asarray(kw[k_])[sel] * a.every
            if kw.get('rest') is not None:
                kw['rest'] = np.asarray(kw['rest'])[sel]
            if kw.get('styled') is not None:
                kw['styled'] = (np.asarray(kw['styled'][0])[sel], np.asarray(kw['styled'][1])[sel])
            X0 = X0[sel]; n = n[sel]
            t = time.time(); Xp, rep_p = CR.solve(X0, n, sdf, seg, backend='python', **kw); tp = time.time() - t
        t = time.time(); Xr, rep_r = CR.solve(X0, n, sdf, seg, backend='rust', **kw); tr = time.time() - t
        # two rounding-level starts (+-1e-12 HH on every free node): the reference's own spread
        Q = []
        for eps in (1e-12, -1e-12):
            Xe = np.array(X0, float); Xe[:, 2:] += eps
            Q.append(CR.solve(Xe, n, sdf, seg, backend='python', **kw))
        Xq, rep_q = Q[0]
        keys = ('passes', 'moved_mm', 'inside', 'on_body', 'stretch_worst', 'bend_radius_mm_min', 'bend_radius_mm_p1', 'fill_max')
        out[f] = dict(strands=int(len(n)), nodes=int(n.sum()),
                      seconds=dict(python=round(tp, 2), rust=round(tr, 2), speedup=round(tp / max(tr, 1e-9), 1),
                                   rust_fill=rep_r.get('seconds_fill'), rust_strands=rep_r.get('seconds_strands')),
                      rust_vs_python_mm=dist(Xr, Xp, n),
                      perturbed_python_vs_python_mm=[dist(q[0], Xp, n) for q in Q],
                      cuts_wd_mm=dict(python=cuts(Xp, n), rust=cuts(Xr, n), python_perturbed=cuts(Xq, n)),
                      report=dict(python={k: rep_p.get(k) for k in keys}, rust={k: rep_r.get(k) for k in keys},
                                  python_perturbed={k: rep_q.get(k) for k in keys}))
        print(f, json.dumps(out[f]), flush=True)
    json.dump(out, open(os.path.join(a.out, 'compare%s.json' % ('' if a.every == 1 else '-every%d' % a.every)), 'w'),
              indent=1, default=float)


def sub_call(c, every):
    X0, n, sdf, seg = c['args']; kw = dict(c['kw'])
    sel = np.arange(len(n))[::every]
    if every > 1:
        if kw.get('hairs') is not None:
            kw['hairs'] = np.asarray(kw['hairs'])[sel] * every
        if kw.get('rest') is not None:
            kw['rest'] = np.asarray(kw['rest'])[sel]
        if kw.get('styled') is not None:
            kw['styled'] = (np.asarray(kw['styled'][0])[sel], np.asarray(kw['styled'][1])[sel])
    return X0[sel], n[sel], sdf, seg, kw


def cmd_wasm(a):
    import subprocess
    import hair_rods
    c = pickle.load(open(os.path.join(a.out, sorted(f for f in os.listdir(a.out) if f.startswith('call-'))[0]), 'rb'))
    X0, n, sdf, seg, kw = sub_call(c, a.every)
    kw['passes'] = a.passes
    rec = {}
    real = hair_rods.solve

    def spy(*args):
        rec['args'] = args
        t = time.time(); r = real(*args); rec['seconds'] = time.time() - t
        return r
    hair_rods.solve = spy
    try:
        Xr, rep_r = CR.solve(X0, n, sdf, seg, backend='rust', **kw)
    finally:
        hair_rods.solve = real
    (x0, nn, d, lo, vox, hairs, up, uw, kr, st, sw, seg_, passes, gravity, kappa, clear, friction, damp, fill_rest,
     fill_voxel, fill_push, fill_every, mm, tol_mm, stick) = rec['args']
    case = os.path.join(a.out, 'wasm-case'); os.makedirs(case, exist_ok=True)
    files = {}
    for k, v in dict(x0=x0, n=nn, sdf=d, hairs=hairs, under_p=up, under_w=uw, kr=kr, styled_t=st, styled_w=sw).items():
        if v is None or np.size(v) == 0:
            continue
        files[k] = k + '.f64'; np.ascontiguousarray(v, np.float64).tofile(os.path.join(case, files[k]))
    json.dump(dict(s=int(x0.shape[0]), nmax=int(x0.shape[1]), shape=list(d.shape), lo=list(lo), voxel=vox, files=files,
                   params=dict(seg=seg_, passes=passes, gravity=gravity, kappa=kappa, clear=clear, friction=friction,
                               damp=damp, fillRest=fill_rest, fillVoxel=fill_voxel, fillPush=fill_push,
                               fillEvery=fill_every, mm=mm, tolMm=tol_mm, stick=stick)),
              open(os.path.join(case, 'case.json'), 'w'))
    wasm = os.path.join(HERE, 'target', 'wasm32-unknown-unknown', 'release', 'hair_rods.wasm')
    subprocess.run(['node', os.path.join(HERE, 'js', 'check_wasm.mjs'), case, wasm], check=True)
    Xw = np.fromfile(os.path.join(case, 'wasm-out.f64')).reshape(Xr.shape)
    rw = json.load(open(os.path.join(case, 'wasm-rep.json')))
    t = time.time(); Xp, _ = CR.solve(X0, n, sdf, seg, backend='python', **kw); tp = time.time() - t
    res = dict(strands=int(len(n)), passes=a.passes, wasm_vs_native_mm=dist(Xw, Xr, n), wasm_vs_python_mm=dist(Xw, Xp, n),
               native_vs_python_mm=dist(Xr, Xp, n), seconds=dict(python=round(tp, 2), native=round(rec['seconds'], 2),
                                                                 wasm=round(rw['seconds'], 2)),
               passes_run=dict(native=rep_r['passes'], wasm=rw['passes']))
    print(json.dumps(res))
    json.dump(res, open(os.path.join(a.out, 'wasm.json'), 'w'), indent=1)


def main():
    argv = sys.argv[1:]
    rest = []
    if '--' in argv:
        i = argv.index('--'); rest = argv[i + 1:]; argv = argv[:i]
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=('capture', 'compare', 'wasm')); ap.add_argument('out')
    ap.add_argument('--every', type=int, default=1); ap.add_argument('--passes', type=int, default=400)
    a = ap.parse_args(argv)
    {'capture': lambda: cmd_capture(a, rest), 'compare': lambda: cmd_compare(a), 'wasm': lambda: cmd_wasm(a)}[a.cmd]()


if __name__ == '__main__':
    main()
