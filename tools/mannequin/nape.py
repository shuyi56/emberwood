"""The creator head's nape and skull base, laid onto the Blender body's neck (John 2026-12-13: "Give the creator head a
nape", the decision after mannequin.py's neck sheet showed the creator head's back dropping straight from the occiput
to an open stump, about 40 mm behind the body's neck).

    python3 tools/mannequin/nape.py OUT_DIR [--head WRAP.npz] [--b2page B2PAGE.npz] [--shapes SHAPES.npz]

The head is the retopology thread's wrap (blender/face/wrap_head.py; V, Q, Tr, lab in Blender mm, y up, z forward),
taken to the creator page frame by b2page (s (V - mb) R + mw) and to the hair frame (x, -z, y) / 8.6. Points move;
none is added or removed, so the slider blend shapes (shapes.npz, deltas by point) stay bound.

What moves, and where to (all in the hair frame, HH, about the neck's axis x 0, y NECK_CY):
  * Only skin (lab 0) behind the neck's axis: the back sector, weighted by how far behind (BACK_SPAN), so the sides
    under the ears blend out and the jaw, face and throat do not move.
  * Up the head by height: in full at and below Z_FULL, nothing at and above Z_TOP. Z_TOP is where the creator's back
    and the Blender head's back first part (at the level of the ear's lower half): above it the creator's cranium
    stays exactly as sculpted.
  * Onto the target: the outer envelope of the Blender body's own head ('Head shape', whose skull base the figure's
    neck was built under: female.HEAD_NECK_Z, neck_joints) and the body's skin and neck, in the same direction and
    height, smoothed (SMOOTH_DZ, SMOOTH_DA) so the binned envelope's steps do not print on the skin.
The fit is mannequin.fit (chin to crown scaled to the body's head, chin on chin, mid-depth at mid-height).

Stages, cached (tools/hair/stage_cache.py) under OUT_DIR/cache: inputs (the files' bytes), fit, envelope, moved.
Writes OUT_DIR/head-nape.npz (V moved, Q, Tr, lab: the wrap's layout), OUT_DIR/nape.json (the numbers, the section
cuts before and after, the slider checks) and OUT_DIR/nape-sheet.png.
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mannequin as MQ  # noqa: E402
SC = MQ.SC

PF = '/mnt/project-files'
WRAP = PF + '/face-sculpt-study/wrap/subdivided_o29_clean.npz'
B2PAGE = PF + '/face-sculpt-study/blend-shapes/b2page.npz'
SHAPES = PF + '/face-sculpt-study/blend-shapes/shapes.npz'
PAGE_HH = 8.6            # the creator page's head-height unit (rq_hair_export.cjs, head_mesh_export.cjs)
NECK_CY = 0.0            # the neck's axis front to back (HH): the body's neck centre at z -0.1 (mannequin sections)
Z_TOP, Z_FULL = 0.30, 0.12     # MEASURED (nape_probe): the creator's back and the Blender head's part at z 0.3
BACK_SPAN = (-0.15, 0.55)     # the back weight: smoothstep of (y - NECK_CY) / r over this span (0 at the sides)
SMOOTH_DZ, SMOOTH_DA = 0.02, 0.15   # the envelope's smoothing: HH in height, radians round
ENV_DZ, ENV_NA = 0.005, 180


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def wrap_to_hair(V, b):
    P = float(b['s']) * (V - b['mb']) @ b['R'] + b['mw']
    return np.c_[P[:, 0], -P[:, 2], P[:, 1]] / PAGE_HH


def hair_to_wrap(H, b):
    P = np.c_[H[:, 0], H[:, 2], -H[:, 1]] * PAGE_HH
    return (P - b['mw']) @ np.asarray(b['R']).T / float(b['s']) + b['mb']


def envelope(T, zs):
    """The target's furthest surface round the neck axis in each (height, direction) cell, smoothed: R[z, a] in HH."""
    th = np.arctan2(T[:, 0], T[:, 1] - NECK_CY); r = np.hypot(T[:, 0], T[:, 1] - NECK_CY)
    ia = np.floor((th + np.pi) / (2 * np.pi) * ENV_NA).astype(int) % ENV_NA
    iz = np.round((T[:, 2] - zs[0]) / ENV_DZ).astype(int); ok = (iz >= 0) & (iz < len(zs))
    R = np.full((len(zs), ENV_NA), np.nan)
    Rz = np.zeros_like(R); np.maximum.at(Rz, (iz[ok], ia[ok]), r[ok]); R[Rz > 0] = Rz[Rz > 0]
    for i in range(len(zs)):                       # fill the gaps round each row
        k = np.where(~np.isnan(R[i]))[0]
        if len(k) >= 3:
            R[i] = np.interp(np.arange(ENV_NA), np.r_[k - ENV_NA, k, k + ENV_NA], np.r_[R[i, k], R[i, k], R[i, k]])
    # (gaussian smoothing, wrapping round, clamped in height)
    def g(n, s):
        x = np.arange(-3 * s, 3 * s + 1); w = np.exp(-0.5 * (x / max(s, 1e-6)) ** 2); return w / w.sum(), x.astype(int)
    wa, xa = g(None, SMOOTH_DA / (2 * np.pi / ENV_NA)); wz, xz = g(None, SMOOTH_DZ / ENV_DZ)
    R = np.where(np.isnan(R), np.nanmean(R), R)
    R = sum(w * np.roll(R, x, axis=1) for w, x in zip(wa, xa))
    Rp = np.pad(R, ((len(xz), len(xz)), (0, 0)), mode='edge')
    R = sum(w * Rp[len(xz) + x: len(xz) + x + len(zs)] for w, x in zip(wz, xz))
    return R


def env_at(R, zs, X):
    th = np.arctan2(X[:, 0], X[:, 1] - NECK_CY)
    fa = (th + np.pi) / (2 * np.pi) * ENV_NA - 0.5
    a0 = np.floor(fa).astype(int) % ENV_NA; u = fa - np.floor(fa); a1 = (a0 + 1) % ENV_NA
    fz = np.clip((X[:, 2] - zs[0]) / ENV_DZ, 0, len(zs) - 1.001); z0 = fz.astype(int); v = fz - z0
    return ((1 - u) * R[z0, a0] + u * R[z0, a1]) * (1 - v) + ((1 - u) * R[z0 + 1, a0] + u * R[z0 + 1, a1]) * v


def move(H, lab, R, zs):
    r = np.hypot(H[:, 0], H[:, 1] - NECK_CY)
    back = smoothstep(BACK_SPAN[0], BACK_SPAN[1], (H[:, 1] - NECK_CY) / np.maximum(r, 1e-9))
    w = back * smoothstep(Z_TOP, Z_FULL, H[:, 2]) * (lab == 0)
    rt = env_at(R, zs, H)
    k = np.where(w > 0, 1.0 + w * (rt / np.maximum(r, 1e-9) - 1.0), 1.0)
    out = H.copy(); out[:, 0] *= k; out[:, 1] = NECK_CY + (H[:, 1] - NECK_CY) * k
    return out, w


RELAX_DISP, RELAX_POS, RELAX_LAMBDA = 60, 12, 0.5     # rounds of smoothing: the displacement, then the spacing


def neighbours(Q, Tr, n):
    """Each point's neighbours along the mesh's edges, as (rows, cols) of a sparse average."""
    E = np.r_[np.c_[Q[:, 0], Q[:, 1]], np.c_[Q[:, 1], Q[:, 2]], np.c_[Q[:, 2], Q[:, 3]], np.c_[Q[:, 3], Q[:, 0]],
              np.c_[Tr[:, 0], Tr[:, 1]], np.c_[Tr[:, 1], Tr[:, 2]], np.c_[Tr[:, 2], Tr[:, 0]]]
    E = np.unique(np.sort(E, 1), axis=0); E = np.r_[E, E[:, ::-1]]
    deg = np.bincount(E[:, 0], minlength=n).astype(float)
    return E, np.maximum(deg, 1)


def nb_mean(X, E, deg):
    out = np.zeros_like(X)
    np.add.at(out, E[:, 0], X[E[:, 1]])
    return out / deg[:, None]


def relax(H, H1, w, E, deg, R, zs):
    """Spread the move along the skin so the rows the projection squeezed into the skull base's notch even out:
    smooth the displacement over the mesh (points that do not move hold it at zero), then even the spacing in the
    moved area with a few Laplacian rounds, and keep every moved point no further out than the target."""
    D = H1 - H; free = w > 0.01
    for _ in range(RELAX_DISP):
        D[free] = 0.5 * D[free] + 0.5 * nb_mean(D, E, deg)[free]
    X = H + D
    def clamp(X):
        r = np.hypot(X[:, 0], X[:, 1] - NECK_CY); rt = env_at(R, zs, X)
        k = np.where(free & (r > rt), 1.0 + w * (rt / np.maximum(r, 1e-9) - 1.0), 1.0)
        X = X.copy(); X[:, 0] *= k; X[:, 1] = NECK_CY + (X[:, 1] - NECK_CY) * k; return X
    X = clamp(X)
    lam = RELAX_LAMBDA * smoothstep(0.0, 0.3, w)
    for _ in range(RELAX_POS):
        X = X + lam[:, None] * (nb_mean(X, E, deg) - X)
        X = clamp(X)
    return X


def midline(P, zs, half=0.015):
    m = P[np.abs(P[:, 0]) < half]; res = []
    for z in zs:
        s = m[np.abs(m[:, 2] - z) < 0.006]
        res.append([round(float(z), 3)] + ([round(float(s[:, 1].min()), 4), round(float(s[:, 1].max()), 4)] if len(s) else [None, None]))
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out')
    ap.add_argument('--head', default=WRAP); ap.add_argument('--b2page', default=B2PAGE); ap.add_argument('--shapes', default=SHAPES)
    ap.add_argument('--mannequin', default=MQ.OUT)
    a = ap.parse_args(); cache = os.path.join(a.out, 'cache'); os.makedirs(cache, exist_ok=True)
    keys = [MQ.file_hash(a.head), MQ.file_hash(a.b2page)]
    W = SC.cached(cache, 'inputs', keys, lambda: (dict(np.load(a.head)), dict(np.load(a.b2page))))
    d, b = W
    H = wrap_to_hair(d['V'], b); lab = d['lab']
    B = pickle.load(open(sorted(glob.glob(os.path.join(a.mannequin, 'cache', 'body_export-*.pkl')), key=os.path.getmtime)[-1], 'rb'))
    F = SC.cached(cache, 'fit', keys + [SC.fn_key(MQ.fit), SC.fn_key(MQ.landmarks)], lambda: MQ.fit([(H[lab == 0], None)], B))
    zs = np.arange(-0.3, Z_TOP + 0.1, ENV_DZ)
    R = SC.cached(cache, 'envelope', keys + [F['s'], SC.fn_key(envelope), NECK_CY],
                  lambda: envelope(np.r_[MQ.to_head(B['Head shape/v'], F), MQ.to_head(B['Skin body/v'], F), MQ.to_head(B['Neck/v'], F)], zs))
    H1, w = SC.cached(cache, 'moved', [SC.arr_key(R), SC.fn_key(move), keys], lambda: move(H, lab, R, zs))
    E, deg = neighbours(d['Q'], d['Tr'], len(H))
    H2 = SC.cached(cache, 'relaxed', [SC.arr_key(H1), SC.fn_key(relax), keys],
                   lambda: relax(H, H1, w, E, deg, R, zs))
    mv = np.linalg.norm(H2 - H, axis=1) * MQ.M_PER_HH * 1000
    V2 = hair_to_wrap(H2, b)
    np.savez_compressed(os.path.join(a.out, 'head-nape.npz'), V=V2, Q=d['Q'], Tr=d['Tr'], lab=lab)
    # ---- the checks: the back profile before and after against the target, and the sliders at their limits
    T = np.r_[MQ.to_head(B['Head shape/v'], F), MQ.to_head(B['Skin body/v'], F), MQ.to_head(B['Neck/v'], F)]
    prof_z = np.arange(-0.08, 0.42, 0.04)
    rep = dict(fit=dict(s=F['s'], mm_per_unit=F['mm_per_unit'], width_ratio=F['width_ratio'], depth_ratio=F['depth_ratio']),
               moved=dict(points=int((mv > 0.05).sum()), max_mm=round(float(mv.max()), 1), mean_mm=round(float(mv[mv > 0.05].mean()), 1)),
               roundtrip_mm=round(float(np.abs(hair_to_wrap(H, b) - d['V']).max()), 6),
               midline_before=midline(H, prof_z), midline_after=midline(H2, prof_z), midline_target=midline(T, prof_z))
    # the back gap to the target round the neck at three heights, after (mm; + the head stands outside)
    gaps = {}
    for z in (-0.06, 0.0, 0.08, 0.16):
        s = (np.abs(H2[:, 2] - z) < 0.004) & (lab == 0) & (H2[:, 1] > NECK_CY)
        if s.any():
            g = (np.hypot(H2[s, 0], H2[s, 1] - NECK_CY) - env_at(R, zs, H2[s])) * MQ.M_PER_HH * 1000
            gaps[str(z)] = dict(min=round(float(g.min()), 1), max=round(float(g.max()), 1))
    rep['back_gap_after_mm'] = gaps
    if os.path.exists(a.shapes):
        S = np.load(a.shapes, allow_pickle=True); sl = {}
        for k in ('jawWidth', 'jawAngle', 'jawUnder'):
            D = S['D_' + k]
            for i in (0, len(D) - 1):
                Hs = wrap_to_hair(V2 + D[i], b)
                reach = np.linalg.norm(D[i], axis=1) > 0.05
                inmoved = reach & (w > 0.01)
                # (does the slider at this limit pull the moved nape inside the body's neck?)
                s = inmoved & (Hs[:, 2] < Z_FULL)
                pen = (np.hypot(Hs[s, 0], Hs[s, 1] - NECK_CY) - env_at(R, zs, Hs[s])) * MQ.M_PER_HH * 1000 if s.any() else np.zeros(1)
                sl['%s=%s' % (k, S['vals_' + k][i])] = dict(points_reaching_moved_area=int(inmoved.sum()),
                                                           max_delta_there_mm=round(float(np.linalg.norm(D[i][inmoved], axis=1).max()) / float(1), 2) if inmoved.any() else 0.0,
                                                           worst_gap_mm=round(float(pen.min()), 2))
        rep['sliders'] = sl
    json.dump(rep, open(os.path.join(a.out, 'nape.json'), 'w'), indent=1)
    sheet(a.out, H, H2, T, lab, F)
    print(json.dumps({k: rep[k] for k in ('fit', 'moved', 'roundtrip_mm', 'back_gap_after_mm')}, indent=1))
    print(json.dumps(rep.get('sliders', {}), indent=1))
    print('stages', SC.report())


def sheet(out, H, H2, T, lab, F):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    MM = 219.0
    fig, ax = plt.subplots(1, 4, figsize=(21, 6.5))
    for k, (title, P) in enumerate((('before', H), ('after', H2))):
        a = ax[k]
        for nm, Q, c in (('Blender head + body', T, 'tab:blue'), ('creator head ' + title, P, 'tab:red')):
            m = Q[np.abs(Q[:, 0]) < 0.012]
            a.scatter(m[:, 1] * MM, m[:, 2] * MM, s=0.5, c=c, label=nm)
        a.set_xlim(-130, 130); a.set_ylim(-110, 150); a.set_aspect('equal'); a.axhline(0, c='k', lw=0.3)
        a.set_title('midline profile %s (face left, mm)' % title); a.legend(markerscale=8, loc='lower left')
    for k, z in enumerate((0.06, -0.04)):
        a = ax[2 + k]
        for nm, Q, c, s_ in (('target', T, 'tab:blue', 0.6), ('before', H, 'tab:gray', 0.4), ('after', H2, 'tab:red', 0.6)):
            m = Q[(np.abs(Q[:, 2] - z) < 0.003) & (np.abs(Q[:, 0]) < 0.45)]
            a.scatter(m[:, 0] * MM, m[:, 1] * MM, s=s_, c=c, label=nm)
        a.set_xlim(-100, 100); a.set_ylim(110, -110); a.set_aspect('equal'); a.legend(markerscale=8)
        a.set_title('section at z %+d mm (face up)' % round(z * MM))
    fig.suptitle('Creator head nape onto the Blender neck (scale %.3f units/HH)' % F['s'])
    fig.tight_layout(); fig.savefig(os.path.join(out, 'nape-sheet.png'), dpi=85)


if __name__ == '__main__':
    main()
