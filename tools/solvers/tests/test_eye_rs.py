"""The Rust port of the eye build (face_rs/src/eye.rs) and of face_solve's solve (face_rs/src/solve.rs) against the
Python they port. Numpy, scipy, trimesh; skipped (exit 0, with a note) when face_rs is not installed:
    python3 tools/solvers/tests/test_eye_rs.py

- constants: every constant the port uses equals the Python module's (eye_region, eye_mould, lid_seat, eye_hollow),
  and eye_hollow.PARAMS's defaults and bounds; a change on one side only fails here.
- the parameterization's curves: lid_seat.outline, eye_region.columns (enRound and the nasal zone on and off) and
  eye_region.surf on random settings inside lid_seat.FREE's and eye_hollow.PARAMS's bounds: within 1e-11 mm.
- face_solve.cotan against face_rs.cotan on a bumpy sphere: within 1e-11.
The whole build and the face solve on a real head (the Warden's dump) are checked by face_rs/check_eye.py, which
writes the error numbers and timings (docs/face/eye-rust-port.md).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'face'))


def main():
    try:
        import face_rs
        assert hasattr(face_rs, 'eye_build')
    except (ImportError, AssertionError):
        print('face_rs (with eye_build) is not installed (tools/solvers/face/face_rs/README.md): skipped'); return 0
    import eye_region as ER, eye_mould as EM, lid_seat as LS, eye_hollow as EH, face_solve as FS
    bad = []
    K = face_rs.eye_constants()
    for n, v in K.items():
        if n == 'EH_PARAMS': continue
        mods = [m for m in (ER, EM, LS) if hasattr(m, n)]
        if not mods: bad.append('%s: no Python constant of that name' % n); continue
        for m in mods:
            if float(getattr(m, n)) != v: bad.append('%s: Rust %r, %s %r' % (n, v, m.__name__, getattr(m, n)))
    for n, (a, lo, hi) in K['EH_PARAMS'].items():
        if tuple(EH.PARAMS[n][:3]) != (a, lo, hi): bad.append('eye_hollow.PARAMS[%s]: Rust %r, Python %r' % (n, (a, lo, hi), EH.PARAMS[n][:3]))
    for n in EH.PARAMS:
        if n not in K['EH_PARAMS']: bad.append('eye_hollow.PARAMS[%s] missing in Rust' % n)
    print('constants: %d compared' % (len(K) - 1 + len(K['EH_PARAMS'])))

    rng = np.random.default_rng(7); worst = dict(outline=0.0, columns=0.0, surf=0.0)
    for trial in range(40):
        pr = {k: float(rng.uniform(v[1], v[2])) for k, v in LS.FREE.items()}; pr.update({k: float(rng.uniform(v[1], v[2])) for k, v in EH.PARAMS.items()})
        if trial % 2: pr.update(enRound=float(rng.uniform(2, 9)), nasalIn=12.0, nasalOut=45.0)
        a0, r0 = LS.outline(pr); a1, r1 = face_rs.eye_outline(pr); worst['outline'] = max(worst['outline'], np.abs(a0 - a1).max(), np.abs(r0 - r1).max())
        r, cornea = float(rng.uniform(11.5, 12.5)), float(rng.uniform(12.8, 13.6))
        C0 = ER.columns(pr, r, cornea); C1 = face_rs.eye_columns(pr, r, cornea)
        for k in ('th', 'rho0', 'wu', 'tip', 'nasal', 'show', 'rf', 'hol', 'rim', 'zc'):
            worst['columns'] = max(worst['columns'], float(np.abs(np.asarray(C0[k]) - C1[k]).max()))
        worst['columns'] = max(worst['columns'], abs(C0['a_en'] - C1['a_en']), abs(C0['a_ex'] - C1['a_ex']))
        aa = rng.uniform(-6, 9, ER.NTH); s0 = np.stack(ER.surf(aa, C0['rho0'], C0['zc'], r), 1); s1 = face_rs.eye_surf(aa, np.asarray(C0['rho0'], float), np.asarray(C0['zc'], float), r)
        worst['surf'] = max(worst['surf'], float(np.abs(s0 - s1).max()))
    for k, v in worst.items():
        print('%-8s max error %.2e' % (k, v))
        if not v < 1e-11: bad.append('%s differs by %.3g' % (k, v))

    import trimesh
    m = trimesh.creation.icosphere(subdivisions=4, radius=60.0); V = m.vertices * (1 + 0.05 * np.sin(m.vertices[:, 0] / 7.0))[:, None]; F = np.asarray(m.faces)
    L0, M0 = FS.cotan(V, F); L1, M1 = FS.cotan_rs(V, F)
    e = max(abs(L0 - L1).max(), np.abs(M0 - M1).max()); print('cotan    max error %.2e' % e)
    if not e < 1e-11: bad.append('cotan differs by %.3g' % e)
    for b in bad: print('FAIL', b)
    print('ok' if not bad else '%d failures' % len(bad)); return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
