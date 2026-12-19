"""The part line, reconstructed from the groom's flow and drawn as a stylist draws it (John 2026-12-19: "we know what a
zigzag scalp means from stylists and how they fix it so use it combined with flow reconstruction tools to get the
proper part line").

    python3 tools/hair/part_stroke.py GROOM_DIR [--end-mm auto]     # writes GROOM_DIR/part.json and part.png

Why a part zigzags: the children (render.grow_children) took their side from their nearest guide, so the part was
the boundary between the left guides' and the right guides' Voronoi cells, a sawtooth with the guides' spacing.
Nobody's part looks like that: a stylist draws it in one stroke of the tail comb from the nose line at the hairline
straight back toward the crown and dries the roots away from it (makeup.com, "How to transition to a middle part",
stylist Stenson), and the part ends at the crown where the whorl takes over.

The flow side: a part is a separation line of the root flow, a line of sources (Tobak and Peake 1982;
docs/hair/root-patterns-and-guide-compression.md section 1). Across it, the hair's lateral direction u_x flips sign,
and the source density div u peaks. So:
1. each guide's early direction (its first EARLY_MM) gives u_x at its root;
2. in bins along the head (BIN_MM), the zero crossing of u_x against x, where it rises from left-going to
   right-going, is the separation point (the divergence ridge), weighted by the jump;
3. the stroke: one smooth curve x = a + b y + c y^2 fitted to those points, c held small (a tail comb draws a line;
   the chart's curvature is the skull's), from the front hairline to the part's end;
4. the end: the last bin where the two sides still separate cleanly (the whorl's radiating flow takes over).
Each guide's side is checked against the stroke; any on the wrong side are reported (a groom fault, not a part).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scalp_field as SF  # noqa: E402

EARLY_MM = 30.0         # DRAFT: the first 30 mm, where the comb sets the side (the brush radius is 19 mm)
BIN_MM = 8.0            # about two guide spacings along the part
BAND_MM = 25.0          # guides within this of the midline take part in the fit
TOP_MM = 60.0           # roots within this of the crown's height
CURV_PENALTY = 1e4      # holds c near 0: the stroke is near straight
SIDE_MIN = 0.5          # DRAFT: mean |lateral share| of the early direction below which the part has ended


def sides(G):
    X = G['X'] * SF.HH_MM
    seg = np.linalg.norm(np.diff(X, axis=1), axis=2)
    cum = np.concatenate([np.zeros((len(X), 1)), np.nancumsum(seg, 1)], 1)
    k = np.argmin(np.abs(cum - EARLY_MM), 1)
    early = X[np.arange(len(X)), k] - X[:, 0]
    return X[:, 0], early[:, 0] / np.maximum(np.linalg.norm(early, axis=1), 1e-9)


def fit(G, end_mm=None):
    R, ux = sides(G)
    top = (R[:, 2] > R[:, 2].max() - TOP_MM) & (np.abs(R[:, 0]) < BAND_MM)
    y0 = R[top, 1].min()
    pts, ok_bins = [], []
    for yb in np.arange(y0, R[top, 1].max(), BIN_MM):
        m = top & (R[:, 1] >= yb) & (R[:, 1] < yb + BIN_MM)
        if m.sum() < 4:
            continue
        x, u = R[m, 0], ux[m]
        L, Rr = x[u < 0], x[u > 0]
        # separable: every left-goer left of every right-goer, both present
        # the part holds where the sides separate cleanly and the hair still goes sideways: past it the lateral
        # flow fades (the whorl's fall straight back takes over) and the split means nothing
        sep = len(L) and len(Rr) and L.max() < Rr.min() and np.abs(u).mean() > SIDE_MIN
        o = np.argsort(x); xs, us = x[o], u[o]
        # the zero crossing where u rises through 0 with the biggest jump (the divergence ridge)
        best = None
        for i in range(len(xs) - 1):
            if us[i] < 0 <= us[i + 1]:
                jump = us[i + 1] - us[i]
                xc = xs[i] + (xs[i + 1] - xs[i]) * (-us[i]) / max(jump, 1e-9)
                if best is None or jump > best[1]:
                    best = (xc, jump)
        ok_bins.append((yb + BIN_MM / 2, bool(sep), best))
        if best is not None:
            pts.append((yb + BIN_MM / 2, best[0], best[1]))
    # the end: the first bin after the front where the sides no longer separate, two bins in a row
    yend = ok_bins[-1][0]
    if end_mm is None:
        bad = 0
        for yc, sep, _ in ok_bins:
            bad = 0 if sep else bad + 1
            if bad == 1:
                yend = yc - BIN_MM
                break
    else:
        yend = end_mm
    P = np.array([p for p in pts if p[0] <= yend])
    y, x, wj = P[:, 0], P[:, 1], P[:, 2]
    A = np.c_[np.ones_like(y), y / 100.0, (y / 100.0) ** 2]
    W = np.diag(wj)
    reg = np.diag([0.0, 0.0, CURV_PENALTY])
    coef = np.linalg.solve(A.T @ W @ A + reg, A.T @ W @ x)
    res = x - A @ coef
    inband = top & (R[:, 1] <= yend)
    cx = coef[0] + coef[1] * R[:, 1] / 100 + coef[2] * (R[:, 1] / 100) ** 2
    wrong = inband & (np.sign(R[:, 0] - cx) != np.sign(ux)) & (np.abs(ux) > 0.2)
    return dict(coef_mm=[float(c) for c in coef], y_front_mm=float(y0), y_end_mm=float(yend), band_mm=BAND_MM,
                top_z_mm=float(R[:, 2].max() - TOP_MM), ridge=[[float(a), float(b), float(c)] for a, b, c in P],
                ridge_resid_mm=dict(mean=float(np.abs(res).mean()), max=float(np.abs(res).max())),
                guides_in_band=int(inband.sum()), guides_wrong_side=[int(i) for i in np.where(wrong)[0]],
                face_midline_x_mm=float(SF.AXIS[0] * SF.HH_MM) if abs(SF.AXIS[0]) < 1 else float(SF.AXIS[0])), R, ux


def part_x(part, y_mm):
    c = part['coef_mm']
    return c[0] + c[1] * y_mm / 100 + c[2] * (y_mm / 100) ** 2


def side(part, P_mm):
    """+1 right of the part, -1 left, 0 outside its band (beyond its ends, off the top, or far to the side)"""
    x, y, z = P_mm[:, 0], P_mm[:, 1], P_mm[:, 2]
    d = x - part_x(part, y)
    inb = (y >= part['y_front_mm'] - 10) & (y <= part['y_end_mm']) & (z > part['top_z_mm']) & (np.abs(d) < part['band_mm'])
    return np.where(inb, np.sign(d), 0).astype(int)


def guide_sides(part, G):
    """each guide's side of the part (+1/-1) where it lies in the part's band, the side it falls to; 0 elsewhere"""
    R, ux = sides(G)
    return np.where(side(part, R) != 0, np.sign(ux), 0).astype(int)


def nearest_sided(part, R_mm, gside, Q_mm):
    """for each query root, the nearest guide on its own side of the part (the one structure the children, the
    render's denoise groups and its light groups share: nothing is interpolated across the part)"""
    from scipy.spatial import cKDTree
    near = cKDTree(R_mm).query(Q_mm)[1]
    qs = side(part, Q_mm)
    for sv in (-1, 1):
        gi = np.where(gside == sv)[0]; ci = np.where(qs == sv)[0]
        if len(gi) and len(ci):
            near[ci] = gi[cKDTree(R_mm[gi]).query(Q_mm[ci])[1]]
    return near


def pick_guides(P_mm, K, part, prior=None, tau=25.0, m=400):
    """K guides by pivoted QR on the first K modes of the part-cut graph over the roots (root_patterns/study.py:
    edges across the part dropped, and with a prior the drawn lines' first 40 mm weaken edges between unlike roots).
    The study's test (straight, zigzag, side and S-curve parts, against full settles): QR on the cut graph with the
    band-limited fill gives p95 5.5 mm at 64 guides and 4.1 at 128. Mirrored pairs across the part (VoroCrust's
    rule) did not help: p95 10.0 against 10.3 with the harmonic fill, and they break the band-limited fit (pairs are
    near-duplicate rows), so the cut lives in the graph, not in where the guides sit."""
    import scipy.linalg as sl
    sys.path.insert(0, os.path.join(HERE, 'root_patterns'))
    import study as ST
    _, L = ST.graph(P_mm / 1000.0, prior=prior, tau=tau, cut=side(part, P_mm))
    _, V = ST.eig(L, min(m, len(P_mm) - 1))
    _, _, piv = sl.qr(V[:, :K].T, pivoting=True, mode='economic')
    return piv[:K], V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gdir'); ap.add_argument('--end-mm', type=float, default=None)
    a = ap.parse_args()
    G = np.load(os.path.join(a.gdir, 'groom.npz'))
    part, R, ux = fit(G, a.end_mm)
    json.dump(part, open(os.path.join(a.gdir, 'part.json'), 'w'), indent=1)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    top = (R[:, 2] > R[:, 2].max() - TOP_MM) & (np.abs(R[:, 0]) < 40)
    fig, ax = plt.subplots(figsize=(5, 7))
    ax.quiver(R[top, 0], R[top, 1], ux[top], np.zeros(top.sum()), np.sign(ux[top]), cmap='coolwarm', scale=20, width=0.004)
    yy = np.linspace(part['y_front_mm'], part['y_end_mm'], 50)
    ax.plot(part_x(part, yy), yy, 'k-', lw=2, label='stroke')
    rg = np.array(part['ridge'])
    ax.plot(rg[:, 1], rg[:, 0], 'go', ms=4, label='source ridge')
    ax.set_aspect('equal'); ax.set_xlabel('x mm (right +)'); ax.set_ylabel('y mm (front -)'); ax.legend(loc='lower right')
    ax.set_title('part: separation line and stroke')
    fig.savefig(os.path.join(a.gdir, 'part.png'), dpi=110, bbox_inches='tight')
    print(json.dumps({k: v for k, v in part.items() if k != 'ridge'}))


if __name__ == '__main__':
    main()
