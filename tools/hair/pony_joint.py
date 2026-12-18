"""Open the tail's core right at the band's lower edge, so the narrow joint below the band is no longer than the band
(John 2026-12-13: "Pony tail joint is too long keep the same size as the band").

    python3 tools/hair/pony_joint.py HAIR.npz TIE.npz OUT.npz [--edge-mm 6] [--merge-mm 40] [--wisps 150] [--sheet PNG]

Diagnosis (section cuts about the tail's centre line, radius p50 / p90 in mm): at the band 12.7 / 15.8 (ratio 0.80); at
10 mm below 15.2 / 20.4 (0.75), 20 mm 17.5 / 25.7 (0.68), 40 mm 24.0 / 38.9 (0.62). The outer hairs flare at the band's
edge, but the core stays packed in a narrow column for about 30 mm: that column is the long joint.

Rule (Goldstein, Warren & Ball 2012, arXiv 1204.0371): the bundle is a continuum whose fibre density is even across a
section; below the clamp it spreads as a whole, R_s(0) = tan(theta_c), so a hair's place in the section scales with the
envelope. Here: in each 1 mm slice below the band's lower edge, each point keeps its rank in the radius distribution,
and its radius becomes the band section's radius at that rank scaled to the slice's p90 (the envelope is untouched).
The weight of the remap is 1 at the band's edge and eases to 0 by MERGE mm (EXPERIMENTAL: 40 mm, where the hair's own
locks and swing take over), so the tail below is unchanged. Points move in the section plane only; segment lengths are
then restored along each hair. The loose wisps (the last WISPS curves) are left alone.
"""
import json
import os
import sys

import numpy as np

MM = 1.0 / 219.0


def frame(ax):
    ax = ax / np.linalg.norm(ax)
    e1 = np.cross(ax, [0, 1.0, 0]); e1 /= np.linalg.norm(e1)
    return ax, e1, np.cross(ax, e1)


def sections(P, c, ax, e1, e2, lo, hi, step=1.0):
    """Centre (in e1, e2) and radius quantiles of each slice, h in mm below the band's centre."""
    q = P - c
    h = q @ ax / MM; u = q @ e1 / MM; v = q @ e2 / MM
    edges = np.arange(lo, hi + step, step); out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (h >= a) & (h < b)
        if m.sum() < 50: out.append(None); continue
        cu, cv = np.median(u[m]), np.median(v[m]); r = np.hypot(u[m] - cu, v[m] - cv)
        out.append(dict(h=0.5 * (a + b), cu=cu, cv=cv, r=np.sort(r)))
    return out


def tail_mask(P, n, c, ax, wisps=150, reach_mm=4.0):
    """Each hair's points past the band: after its last point inside the band (|h| < 6 mm and within the bundle's
    radius + reach_mm). With the band on the head, hair still on its way to the band passes at the same depth along
    the axis but far out round the head; it is not the tail."""
    ax = ax / np.linalg.norm(ax); o = np.r_[0, np.cumsum(n)]
    q = P - c; h = q @ ax / MM; r = np.linalg.norm(q - np.outer(q @ ax, ax), axis=1) / MM
    inb = (np.abs(h) < 6.0) & (r < np.percentile(r[np.abs(h) < 1.0], 50) * 1.6 + reach_mm)
    m = np.zeros(len(P), bool)
    for i in range(len(n) - wisps):
        k = np.where(inb[o[i]:o[i + 1]])[0]
        if len(k): m[o[i] + k[-1] + 1:o[i + 1]] = True
    return m


def remap(P, n, c, ax, edge=6.0, merge=40.0, wisps=150):
    ax, e1, e2 = frame(ax)
    o = np.r_[0, np.cumsum(n)]; body = tail_mask(P, n, c, ax, wisps)
    S = sections(P[body], c, ax, e1, e2, edge - 1.0, merge + 1.0)
    band = next(s for s in S if s is not None)            # the section at the band's lower edge
    qs = np.linspace(0, 1, 201)
    band_q = np.quantile(band['r'], qs); band_q /= np.quantile(band['r'], 0.9)
    hs = np.array([s['h'] for s in S if s]); cus = np.array([s['cu'] for s in S if s]); cvs = np.array([s['cv'] for s in S if s])
    p90 = np.array([np.quantile(s['r'], 0.9) for s in S if s])
    Q = np.array([np.quantile(s['r'], qs) for s in S if s])  # slice quantiles
    q = P - c; h = q @ ax / MM; u = q @ e1 / MM; v = q @ e2 / MM
    sel = body & (h > edge) & (h < merge)
    t = np.clip((h[sel] - edge) / (merge - edge), 0, 1); w = 1 - t * t * (3 - 2 * t)
    cu = np.interp(h[sel], hs, cus); cv = np.interp(h[sel], hs, cvs)
    du, dv = u[sel] - cu, v[sel] - cv; r = np.hypot(du, dv)
    k = np.clip(np.searchsorted(hs, h[sel]), 0, len(hs) - 1)
    rank = np.empty(len(r))                                  # (each point's rank in its slice: np.interp per slice)
    for ki in np.unique(k):
        m = k == ki; rank[m] = np.interp(r[m], Q[ki], qs)
    r_new = np.interp(rank, qs, band_q) * np.interp(h[sel], hs, p90)
    r_to = (1 - w) * r + w * r_new
    s = r_to / np.maximum(r, 1e-6)
    X = P.copy()
    X[sel] += ((du * (s - 1))[:, None] * e1 + (dv * (s - 1))[:, None] * e2) * MM
    # restore segment lengths along each hair from its first moved point
    moved = np.zeros(len(P), bool); moved[sel] = True; worst = 0.0
    try:                                                     # (the same walk in Rust: tools/solvers/hair/rods_rs)
        import hair_rods
        if os.environ.get('HAIR_RODS_BACKEND', 'auto') != 'python':
            worst = hair_rods.relength(X, P, np.asarray(n, np.int64), moved, int(len(n) - wisps)) / MM
            return X, dict(moved_points=int(sel.sum()), max_move_mm=round(worst, 1))
    except ImportError:
        pass
    for i in range(len(n) - wisps):
        a, b = o[i], o[i + 1]
        if not moved[a:b].any(): continue
        j0 = a + int(np.argmax(moved[a:b]))
        sl = np.linalg.norm(np.diff(P[a:b], axis=0), axis=1)
        for j in range(max(j0, a + 1), b):
            d = X[j] - X[j - 1]; X[j] = X[j - 1] + d / max(np.linalg.norm(d), 1e-12) * sl[j - 1 - a]
        worst = max(worst, np.linalg.norm(X[a:b] - P[a:b], axis=1).max() / MM)
    return X, dict(moved_points=int(sel.sum()), max_move_mm=round(worst, 1))


def table(P, n, c, ax, wisps=150, at=(-10, -5, 0, 3, 6, 10, 15, 20, 30, 40, 60)):
    """Radius p50 / p90 / p98 (mm) about the tail's centre line: above the band all the hair, below it the tails only."""
    ax, e1, e2 = frame(ax); o = np.r_[0, np.cumsum(n)]
    body = np.zeros(len(P), bool); body[:o[len(n) - wisps]] = True
    h = (P - c) @ ax / MM
    Pb = P[(body & (h < 0)) | tail_mask(P, n, c, ax, wisps)]
    rows = {}
    for h0 in at:
        s = sections(Pb, c, ax, e1, e2, h0 - 1, h0 + 1, 2.0)[0]
        if s: rows[h0] = [round(float(np.quantile(s['r'], p)), 1) for p in (0.5, 0.9, 0.98)]
    return rows


if __name__ == '__main__':
    a = sys.argv[1:]
    opt = lambda k, d: float(a[a.index(k) + 1]) if k in a else d
    H = np.load(a[0]); T = np.load(a[1])
    P, n = H['P'], H['n']; c, ax = T['c'], T['ax']
    wis = int(opt('--wisps', 150))
    X, rep = remap(P, n, c, ax, opt('--edge-mm', 6.0), opt('--merge-mm', 40.0), wis)
    np.savez_compressed(a[2], P=X, n=n)
    rep['before'] = table(P, n, c, ax, wis); rep['after'] = table(X, n, c, ax, wis)
    print(json.dumps(rep, indent=1))
