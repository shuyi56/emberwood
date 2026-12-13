"""Declump by hand: spread a band where a settle piled hair into a rope (John 2026-12-12, "add a declump by hand there").

    python3 tools/hair/declump.py HEAD.json.gz SETTLED.npz DENSITY_DIR OUT.npz [--hot 8] [--k-max 2.5]

Blender's Hair Dynamics has no hair-on-hair contact, so the 370 guides that slid off the front of each shoulder stacked
in one 15 mm strip, 10 mm deep against the 5.3 mm median (v4-blender-settle). Real hair there lies as a sheet: contact
and friction spread it sideways (the stack model's own rule, stack_field: the thickness is the hair per mm of width
x A_hair / PACKING, so a band twice the median thickness needs twice the width).

The hand move, a stylist's fingers through the lock: in cylindrical coordinates round the body axis, on each side,
the band's centre angle c(z) (density-weighted) and its spread k(z) = clip(T_band / T_median, 1, K_MAX); every hanging
node's angle moves by theta' = theta + (k - 1) w(theta - c) (theta - c), w a Gaussian of the band's width. This scales
the distances from the band's centre, so the order across the band is kept (no strand crosses another: the map's
slope 1 + (k - 1)(w + w'(theta - c)) stays positive for k < 3.2). Its weight grows in over 45 mm (a hair's bending
length, groom.py) from where the band starts, so the roots and the head do not move. After the move each strand is
kept out of the body (the mannequin radius + 1.5 mm) and its segment lengths restored from the root down.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import argparse
import glob
import gzip
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
import stage_cache as SC  # noqa: E402

MM = SF.MM
HOT_MM = 8.0          # a node is in the band above this stacked thickness (the heat map's yellow)
K_MAX = 2.5           # the spread is capped (k < 3.2 keeps the map monotone)
BEND_MM = 45.0        # groom.py: a lone hair holds a shape over about 4.5 cm
Z_BIN = 0.05          # HH, the band's centre and spread per height (11 mm)
CLEAR_MM = 1.5        # loose_hang LOOSE clear


def declump(X, n, D, body, surf):
    import loose_hang as LH
    from scipy.ndimage import gaussian_filter1d
    st = np.r_[0, np.cumsum(n)]
    gid = np.repeat(np.arange(len(n)), n)
    th = np.arctan2(X[:, 0] - SF.AXIS[0], -(X[:, 1] - SF.AXIS[1]))
    rho = np.hypot(X[:, 0] - SF.AXIS[0], X[:, 1] - SF.AXIS[1])
    hang = X[:, 2] < 0.6
    Tmed = float(np.median(D[hang]))
    hot = (D > HOT_MM) & hang
    zb = np.arange(-0.6, 0.65, Z_BIN)
    th2 = th.copy(); rep = dict(T_median=round(Tmed, 2), hot_nodes=int(hot.sum()), sides={})
    for side in (-1, 1):
        s_hot = hot & (np.sign(th) == side)
        if s_hot.sum() < 20:
            continue
        c = np.full(len(zb), np.nan); k = np.ones(len(zb)); wid = np.full(len(zb), np.nan)
        for i, z in enumerate(zb):
            j = s_hot & (np.abs(X[:, 2] - z) < Z_BIN / 2)
            if j.sum() < 5:
                continue
            c[i] = np.average(th[j], weights=D[j])
            wid[i] = max(np.std(th[j]), 0.03)
            k[i] = np.clip(np.percentile(D[j], 75) / Tmed, 1, K_MAX)
        ok = np.isfinite(c)
        c = np.interp(zb, zb[ok], c[ok]); wid = np.interp(zb, zb[ok], wid[ok])
        k = gaussian_filter1d(k, 1.5); wid = gaussian_filter1d(wid, 1.5)
        zlo, zhi = zb[ok].min() - Z_BIN, zb[ok].max() + Z_BIN
        sel = hang & (np.sign(th) == side)
        cz = np.interp(X[sel, 2], zb, c); kz = np.interp(X[sel, 2], zb, k); wz = np.interp(X[sel, 2], zb, wid)
        # (fades out above and below the band, over one bin)
        fz = np.clip((X[sel, 2] - (zlo - Z_BIN)) / Z_BIN, 0, 1) * np.clip(((zhi + Z_BIN) - X[sel, 2]) / Z_BIN, 0, 1)
        d = th[sel] - cz
        w = np.exp(-0.5 * (d / (2.5 * wz)) ** 2)
        th2[sel] = th[sel] + (kz - 1) * fz * w * d
        rep['sides'][int(side)] = dict(k_max=round(float(k.max()), 2), band_z=[round(zlo, 2), round(zhi, 2)],
                                       width_deg_median=round(float(np.degrees(np.median(wid[ok]))), 1))
    # grown in along each strand from where it starts to move: never a corner
    Y = X.copy()
    moved = np.abs(th2 - th) > 1e-6
    for g in range(len(n)):
        a, b = st[g], st[g + 1]
        if not moved[a:b].any():
            continue
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[a:b], axis=0), axis=1))] / MM
        j0 = np.argmax(moved[a:b])
        ramp = np.clip((arc - arc[j0]) / BEND_MM, 0, 1); ramp = ramp * ramp * (3 - 2 * ramp)
        t = th[a:b] + ramp * (th2[a:b] - th[a:b])
        r = rho[a:b]
        rb = LH.body_radius(body, t, X[a:b, 2]) + CLEAR_MM * MM
        r = np.where((X[a:b, 2] < 0.2), np.maximum(r, rb), r)
        Y[a:b, 0] = SF.AXIS[0] + r * np.sin(t); Y[a:b, 1] = SF.AXIS[1] - r * np.cos(t)
        # segment lengths restored from the root (inextensible)
        L = np.linalg.norm(np.diff(X[a:b], axis=0), axis=1)
        for i in range(1, b - a):
            v = Y[a + i] - Y[a + i - 1]
            Y[a + i] = Y[a + i - 1] + v * (L[i - 1] / max(np.linalg.norm(v), 1e-12))
    # and out of the head (the band reaches up the cheek to z 0.65): a node the move put under the skin's clearance
    # goes back out along the head's radius, as the profile's stack lay clears it
    hd = (Y[:, 2] > 0.2) & moved
    dep = np.zeros(len(Y)); dep[hd] = surf.depth(Y[hd])
    bad = hd & (dep > -CLEAR_MM * MM)
    if bad.any():
        Y[bad] += SF.unit(Y[bad] - SF.CENTRE) * (dep[bad] + CLEAR_MM * MM)[:, None]
    rep['pushed_out_of_head'] = int(bad.sum())
    rep['strands_moved'] = int(len(np.unique(gid[moved])))
    rep['largest_move_mm'] = round(float(np.linalg.norm(Y - X, axis=1).max() / MM), 1)
    return Y, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('settled'); ap.add_argument('density_dir'); ap.add_argument('out')
    a = ap.parse_args()
    S = np.load(a.settled)
    D, _ = pickle.load(open(max(glob.glob(os.path.join(a.density_dir, 'cache', 'density-*.pkl')), key=os.path.getmtime), 'rb'))
    body = MQ.body_table()
    Y, rep = SC.cached(os.path.join(os.path.dirname(os.path.abspath(a.out)), 'cache'), 'declump',
                       (SC.arr_key(S['X'], D), HOT_MM, K_MAX, BEND_MM, Z_BIN, CLEAR_MM, SC.src_key(open(__file__).read())),
                       lambda: declump(S['X'], S['n'], D, body, SF.Surface(SF.load_head(a.head))))
    np.savez_compressed(a.out, X=Y, n=S['n'], X0=S['X0'])
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
