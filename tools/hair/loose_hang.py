"""Step 1 of a gathered style, done in order (John, 2026-12-01: "Do it properly step by step: you need roots that are
not pulled back first, then only pull back some section"): every root's hair hung loose under gravity from its own
root, nothing tied. A stylist starts from hair hanging as it grows; the sections that go to the tie are taken from
that, and what is left out keeps the fall it already had.

Each root's hair is its tied length (the same hair the ponytail builds, unbound). Its start shape lies on the skin
down the root's meridian and hangs plumb from the widest point below (bang_comb._on_skin), a little off the skin;
then the hang (hang_rods, as root_solve.hang_free) settles it with gravity, bending, the head and the other hair's
fill. One guide per root; the drawn copies sit beside it.

    python3 tools/hair/loose_hang.py HEAD.json.gz OUT_DIR [--field-cache DIR] [--cache DIR] [--size 750]

Writes OUT_DIR/loose.npz (guides: paths [roots, k, 3], n, hairs, roots, basin) and the renders turn-clay.png,
turn-full.png, closeup-front.png, closeup-side.png, closeup-back.png, loose.json (the gauges).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
import ponytail_flow as PF  # noqa: E402
import ponytail_render as PR  # noqa: E402
import stage_cache as SC  # noqa: E402
import root_solve as RS  # noqa: E402

MM = SF.MM
# The loose hang. Coarser than the free hair's (root_solve.FREE: 2.5 mm, 2000 passes) because it hangs every root at
# once: 5 mm segments and 800 passes. DRAFT, set by the gauges (moved_mm at the end of the run).
LOOSE = dict(voxel_mm=3.0, seg_mm=5.0, passes=800, gravity=0.05, bend=0.6, bend_tip=0.1, clear_mm=1.5, friction=0.6, fill_voxel_mm=5.0)
GUIDE_SHARE = 1 / 3       # a guide for this share of the roots (by each root's own hash), carrying its neighbours' hair:
                          # every root at once was 21,597 hangs (start shapes alone about 30 min)
LIFT_MM = (2.0, 8.0)     # DRAFT: the start's height off the skin, each root's own share of this range (the fill sorts it)


def body_radius(body, th, z):
    """The mannequin's radius (hh) at angle th round the axis and height z: its radius table, rows from z0 down by dz,
    the first row carried up under the head (as render.body_points)."""
    na = body['na']
    r = np.array(body['r'], float).reshape(-1, na) * 0.001
    fa = (np.asarray(th) + np.pi) / (2 * np.pi) * na
    a0 = np.floor(fa).astype(int) % na; w = fa - np.floor(fa); a1 = (a0 + 1) % na
    fz = np.clip((body['z0'] - np.asarray(z)) / body['dz'], 0, r.shape[0] - 1.001); r0 = fz.astype(int); v = fz - r0
    return (r[r0, a0] * (1 - w) + r[r0, a1] * w) * (1 - v) + (r[r0 + 1, a0] * (1 - w) + r[r0 + 1, a1] * w) * v


def body_inside(body, X):
    th = np.arctan2(X[:, 0] - SF.AXIS[0], -(X[:, 1] - SF.AXIS[1]))
    rho = np.hypot(X[:, 0] - SF.AXIS[0], X[:, 1] - SF.AXIS[1])
    return (X[:, 2] < 0.2) & (rho < body_radius(body, th, X[:, 2]))


def body_sdf(surf, body, cache, head_key):
    """The head and the body (neck, shoulders, chest, back) as one field: loose hair falls on the shoulders. (The
    root solve's field is the head alone and ends at z 0.15: the first loose hang stacked every hair on that edge in a
    flat shelf at the jaw, round 1.)"""
    return SC.cached(cache, 'bodysdf', (head_key, SC.arr_key(np.asarray(body['r'], float)), LOOSE['voxel_mm'], 'v1'),
                     lambda: RS.HR.body_field(lambda X: (surf.depth(X) > 0) | body_inside(body, X), (-0.75, -0.75, -1.3),
                                              (0.75, 0.8, 1.2), LOOSE['voxel_mm'] * MM), keep=2)


def start_shapes(roots, L, surf, sg, u, body):
    """Each root's start: from the root down its meridian on the skin, plumb from the widest point below, over the
    shoulders and down the back or the chest."""
    import bang_comb as BC
    n = np.maximum((L / sg).astype(int) + 1, 4)
    N = int(n.max())
    th = SF.theta(roots)
    X0 = np.zeros((len(roots), N, 3))
    t = np.arange(N) * sg
    for k in range(len(roots)):
        z = roots[k, 2] - np.linspace(0, 1.6 * L[k] + 0.05, 400)
        S, d = BC._on_skin(surf, np.full_like(z, th[k]), z)
        rho = np.hypot(S[:, 0] - SF.AXIS[0], S[:, 1] - SF.AXIS[1])
        rho = np.maximum.accumulate(np.maximum(rho, np.where(z < 0.2, body_radius(body, np.full_like(z, th[k]), z), 0)))
        S = np.c_[SF.AXIS[0] + rho * d[:, 0], SF.AXIS[1] + rho * d[:, 1], z]
        lift = (LIFT_MM[0] + (LIFT_MM[1] - LIFT_MM[0]) * u[k]) * MM * SF.sm(0, 8 * MM, roots[k, 2] - z)
        q = np.r_[roots[k][None], (S + d * lift[:, None])[1:]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        X0[k] = np.c_[[np.interp(t, s, q[:, c]) for c in range(3)]].T
    return X0, n


def hang(head, cache=None, log=None):
    log = log or (lambda m: print(m, file=sys.stderr))
    paths, hairs, basin, B = PR.fibres(head, 1)
    ok = ~np.isnan(paths[..., 0])
    seg = np.linalg.norm(np.nan_to_num(np.diff(paths, axis=1)), axis=2) * ok[:, 1:]
    L = seg.sum(1)                                      # each hair's own length (hh): its tied line's
    g = SC.unit_hash(SC.point_keys(paths[:, 0]), 37) < GUIDE_SHARE
    g |= basin != 0                                     # (every hair of a left-out section is its own guide)
    t0 = basin == 0
    hairs = np.where(t0, hairs * hairs[t0].sum() / hairs[t0 & g].sum(), hairs)[g]   # (the tied hair's total kept)
    paths, L, basin = paths[g], L[g], basin[g]
    roots = paths[:, 0]
    sg = LOOSE['seg_mm'] * MM
    u = SC.unit_hash(SC.point_keys(roots), 31)
    import gzip
    body = MQ.body_table()
    import inspect
    X0, n = SC.cached(cache, 'loosestart', (SC.arr_key(roots, L, u), sg, LIFT_MM, SC.arr_key(np.asarray(body['r'], float)),
                                            SC.src_key(inspect.getsource(start_shapes) + inspect.getsource(body_radius))),
                      lambda: start_shapes(roots, L, B['surf'], sg, u, body), keep=2)
    head_key = SC.arr_key(B['surf'].u, B['surf'].r)
    hsdf = body_sdf(B['surf'], body, cache, head_key)
    import hair_volume as HV
    key = (head_key, SC.arr_key(X0, n, hairs), sorted(LOOSE.items()), HV.PACKING, SC.src_key(open(RS.HR.__file__).read()))
    Xr, rep = SC.cached(cache, 'loosehang', key, lambda: RS.HR.solve(
        X0, n, hsdf, sg, hairs=hairs, passes=LOOSE['passes'], gravity=LOOSE['gravity'], bend=LOOSE['bend'],
        bend_tip=LOOSE['bend_tip'], clear=LOOSE['clear_mm'] * MM, friction=LOOSE['friction'], fill_rest=HV.PACKING,
        fill_voxel=LOOSE['fill_voxel_mm'] * MM, mm=MM, log=log), keep=4, log=log)
    live = np.arange(Xr.shape[1])[None] < n[:, None]
    d = RS.HR._sample(hsdf, Xr.reshape(-1, 3))[0].reshape(Xr.shape[:2])
    tips = Xr[np.arange(len(n)), n - 1]
    rep = dict(rep, roots=int(len(n)), length_mm_p10_50_90=[round(float(v)) for v in np.percentile(L / MM, [10, 50, 90])],
               tip_z_hh_p10_50_90=[round(float(v), 3) for v in np.percentile(tips[:, 2], [10, 50, 90])],
               off_skin_mm_p50_p90=[round(float(v), 1) for v in np.percentile(d[live & (Xr[..., 2] > 0.2)] / MM, [50, 90])],
               under_skin_nodes=int((d[live] < 0).sum()))
    return Xr, n, hairs, roots, basin, B, rep


def drawn(Xr, n, hairs, per=3, spread_mm=1.2, seed=7):
    """per drawn strands per guide, each a little beside it (as ponytail_render's front copies)."""
    pk = SC.point_keys(Xr[:, 0])
    P, H = [], []
    for k in range(len(n)):
        g = Xr[k, :n[k]]
        for c in range(per):
            off = (np.array([SC.unit_hash(pk[k:k + 1] * 31 + c * 7 + j, seed)[0] for j in range(3)]) - 0.5) * 2 * spread_mm * MM * (c > 0)
            w = SF.sm(0, 10 * MM, np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))])[:, None]
            P.append(PR.resample(g + off * w, keep=1 - PR.CUT_JIT * SC.unit_hash(pk[k:k + 1] * 31 + c * 7 + 4, seed)[0]))
            H.append(hairs[k] / per)
    return np.array(P), np.array(H)


def main():
    import gzip
    from PIL import Image
    import render as RD
    a = sys.argv[1:]
    head, out = a[0], a[1]
    size = int(a[a.index('--size') + 1]) if '--size' in a else 750
    os.makedirs(out, exist_ok=True)
    PF.HEAD = head
    PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'cache')
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    if '--front-locks' in a:
        import front_locks as FL
        FL.install()
    Xr, n, hairs, roots, basin, B, rep = hang(head, cache)
    print('loose hang', rep, file=sys.stderr)
    np.savez_compressed(os.path.join(out, 'loose.npz'), paths=Xr.astype(np.float32), n=n, hairs=hairs, roots=roots, basin=basin)
    paths, H = drawn(Xr, n, hairs)
    RD.HEAD_CLOUD = SF.load_head(head)
    RD.SCALP_F = B['F']
    surf = B['surf']
    body = MQ.body_table()
    for mode in ('clay', 'full'):
        row = []
        for az in (0, 45, 90, 135, 180):
            cv = RD.Canvas(size, az)
            bg, zb = RD.clay_backdrop(cv, surf, body, mode)
            row.append((RD.to_srgb(RD.render_hair(cv, paths, mode, bg, zb, H)) * 255).astype(np.uint8))
        Image.fromarray(np.concatenate(row, 1)).save(os.path.join(out, 'turn-%s.png' % mode))
    for name, az, box in (('closeup-side', 90, (-0.55, 0.75, 0.1, 1.12)), ('closeup-front', 0, (-0.5, 0.5, 0.25, 1.1)),
                          ('closeup-back', 180, (-0.55, 0.55, -0.2, 1.12))):
        imgs = []
        for mode in ('clay', 'full'):
            cv = RD.Canvas(size, az, box)
            bg, zb = RD.clay_backdrop(cv, surf, body, mode)
            imgs.append((RD.to_srgb(RD.render_hair(cv, paths, mode, bg, zb, H)) * 255).astype(np.uint8))
        Image.fromarray(np.concatenate(imgs, 1)).save(os.path.join(out, name + '.png'))
    json.dump(rep, open(os.path.join(out, 'loose.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))


if __name__ == '__main__':
    main()
