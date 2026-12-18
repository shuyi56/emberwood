"""A ponytail's tail hung spectrally: hang a few guide rods, fill the rest (John 2026-12-18: "in the future solve tail
hangs spectrally as well, you don't want to simulate every strand").

The full rod hang (pony_hang.py --merge) solves every one of the 2,014 strands twice: 27 min. The head study
(docs/hair/root-patterns-and-guide-compression.md) found that a settle is a smooth function of where its strand starts
(a low-frequency signal on the roots' graph), so a few guides placed by pivoted QR on the graph's first modes carry it
(Chen et al. 2015; Manohar et al. 2018), and a least-squares fit on those modes fills the rest (band-limited
reconstruction). For a tail the strand's start is its place in the band: the graph is built on the band points.

    python3 tools/hair/tail_spectral.py select LINES OUT --k 128            # writes OUT/guides-K.npy
    python3 tools/hair/pony_hang.py LINES HEADMESH BODY OUT/hang-K --merge --guides OUT/guides-K.npy
    python3 tools/hair/tail_spectral.py fill LINES OUT/hang-K/settled.npz OUT/guides-K.npy OUT/settled-K.npz [--ref FULL]

`fill` writes the whole hang in pony_hang's layout (X, X0, n), so the chain (pony_envelope, pony_tie, ...) runs on it
unchanged. With --ref (a full hang's settled.npz) it scores the fill: node error along the tail, tip error, and the
tail's width cuts.

Flags: K_NEIGH 10 (study.py's graph), MODES = K / 2 (half the guides, as the head study's gappy fit) SOURCED (study.py);
SEG_MM from pony_hang.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'root_patterns'))
import study as ST  # noqa: E402
import pony_hang as PH  # noqa: E402

MM = PH.MM
SEG = PH.SEG_MM * MM


def arc(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def strands(X, n):
    o = np.r_[0, np.cumsum(n)]
    return [X[o[i]:o[i + 1]] for i in range(len(n))]


def band_points(lines_npz):
    """Each strand's point at its hold length (where it enters the band) and the band's frame."""
    L = np.load(lines_npz); S = strands(L['P'], L['n']); hold = L['hold']
    B, D = [], []
    for p, h in zip(S, hold):
        s = arc(p); k = min(int(np.searchsorted(s, h)), len(p) - 1)
        B.append(p[k]); D.append(p[min(k + 1, len(p) - 1)] - p[max(k - 1, 0)])
    B = np.array(B); ax = np.mean(D, 0); ax /= np.linalg.norm(ax)
    return B, ax, hold


def graph_modes(B, m):
    _, Lg = ST.graph(B, k=10)
    Lg = Lg.toarray() if hasattr(Lg, 'toarray') else Lg
    return ST.eig(Lg, m)[1]


def tail_signal(S, hold, N):
    """Each strand's tail as N points at SEG steps from its hold length, relative to its point there."""
    Y = np.zeros((len(S), N, 3)); B = np.zeros((len(S), 3))
    for i, (p, h) in enumerate(zip(S, hold)):
        s = arc(p); t = h + SEG * np.arange(N)
        q = np.c_[[np.interp(t, s, p[:, c]) for c in range(3)]].T
        B[i] = q[0]; Y[i] = q - q[0]
    return Y, B


def cmd_select(a):
    B, ax, _ = band_points(a.lines)
    t0 = time.time()
    if a.mirror:
        # symmetry as a condition (John 2026-12-18): the band's left half is picked by QR on its own graph's modes and
        # each pick's mirror partner (the strand whose band point is nearest the mirrored one) is hung too, so the guide
        # set is mirror-symmetric and the hang sees the same sampling on both sides

        half = np.where(B[:, 0] >= 0)[0]
        V = graph_modes(B[half], a.k // 2)
        pick = half[ST.select('graph_qr', a.k // 2, B[half], V=V)]
        from scipy.spatial import cKDTree
        _, mate = cKDTree(B).query(B[pick] * [-1.0, 1.0, 1.0])
        sel = np.unique(np.r_[pick, mate])
    else:
        V = graph_modes(B, a.k)
        sel = np.sort(ST.select('graph_qr', a.k, B, V=V))
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, 'guides-%d%s.npy' % (a.k, 'm' if a.mirror else '')), sel)
    print(json.dumps(dict(guides=int(len(sel)), strands=int(len(B)), seconds=round(time.time() - t0, 1))))


def cut_widths(Y, B, ax, at_mm=(25, 55, 100, 150)):
    e1 = np.cross(ax, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
    out = {}
    for mm in at_mm:
        k = int(round(mm / PH.SEG_MM))
        if k >= Y.shape[1]:
            continue
        q = B + Y[:, k]
        out[str(mm)] = dict(width_mm=round(float(np.ptp(q @ e1)) / MM, 1), depth_mm=round(float(np.ptp(q @ e2)) / MM, 1))
    return out


def cmd_fill(a):
    t0 = time.time()
    L = np.load(a.lines); S = strands(L['P'], L['n'])
    B0, ax, hold = band_points(a.lines)
    sel = np.load(a.guides)
    G = np.load(a.hang); Sg = strands(G['X'], G['n']); Sg0 = strands(G['X0'], G['n'])
    tail_len = min(arc(p)[-1] - h for p, h in zip(S, hold))
    N = int(tail_len / SEG)
    Yg, Bg = tail_signal(Sg, hold[sel], N)
    # half as many modes as guides (the head study's gappy fit used K/2 - 1)
    K = max(len(sel) // 2, 2)
    V = graph_modes(B0, K)
    # least squares on the modes, truncated SVD (rcond 1e-3 of the largest singular value): the mirror-paired guides
    # leave some mode combinations unseen (condition 1.6e13 on f5), and a plain fit sends those to 10^5 mm
    if a.fill == 'bandlimit':
        c, *_ = np.linalg.lstsq(V[sel], Yg.reshape(len(sel), -1), rcond=1e-3)
        Yf = (V @ c).reshape(len(S), N, 3)
    else:
        # the 3 nearest guides by band place, 1/d^2 (scored the same as the mode fit on the full set: 13.1 against
        # 13.2 mm; and stable on mirror pairs, where the mode fit is not: f5's paired guides sent it to 10^3 mm)
        Yf = ST.reconstruct('idw', sel, Yg.reshape(len(sel), -1), B0).reshape(len(S), N, 3)
    Yf[sel] = Yg
    # each strand: its own head up to its hold length (as drawn: the hang holds the head), then its filled tail
    X, X0, n = [], [], []
    for i, (p, h) in enumerate(zip(S, hold)):
        s = arc(p); head = p[s < h]
        st = np.r_[head, B0[i] + Yf[i]]
        X.append(st); X0.append(st); n.append(len(st))
    np.savez_compressed(a.out, X=np.concatenate(X), X0=np.concatenate(X0), n=np.array(n))
    rep = dict(guides=int(len(sel)), strands=len(S), tail_nodes=N, fill_seconds=round(time.time() - t0, 1),
               widths=cut_widths(Yf, B0, ax))
    if a.ref:
        R = np.load(a.ref); Sr = strands(R['X'], R['n'])
        Yr, Br = tail_signal(Sr, hold, N)
        d = np.linalg.norm((B0[:, None] + Yf) - (Br[:, None] + Yr), axis=2) / MM
        rest = np.setdiff1d(np.arange(len(S)), sel)
        rep['error_mm'] = dict(mean=round(float(d[rest].mean()), 2), p95=round(float(np.percentile(d[rest], 95)), 2),
                               tip_mean=round(float(d[rest, -1].mean()), 2), tip_p95=round(float(np.percentile(d[rest, -1], 95)), 2),
                               guides_mean=round(float(d[sel].mean()), 2))
        # the same guides filled by the usual child interpolation (3 nearest, 1/d^2), for comparison
        Yi = ST.reconstruct('idw', sel, Yg.reshape(len(sel), -1), B0).reshape(len(S), N, 3)
        di = np.linalg.norm((B0[:, None] + Yi) - (Br[:, None] + Yr), axis=2) / MM
        rep['idw_error_mm'] = dict(mean=round(float(di[rest].mean()), 2), p95=round(float(np.percentile(di[rest], 95)), 2))
        rep['ref_widths'] = cut_widths(Yr, Br, ax)
    print(json.dumps(rep))
    json.dump(rep, open(os.path.splitext(a.out)[0] + '.json', 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    s1 = sub.add_parser('select'); s1.add_argument('lines'); s1.add_argument('out'); s1.add_argument('--k', type=int, default=128); s1.add_argument('--mirror', action='store_true')
    s2 = sub.add_parser('fill'); s2.add_argument('lines'); s2.add_argument('hang'); s2.add_argument('guides'); s2.add_argument('out')
    s2.add_argument('--ref', default=None); s2.add_argument('--fill', default='idw', choices=('idw', 'bandlimit'))
    a = ap.parse_args()
    {'select': cmd_select, 'fill': cmd_fill}[a.cmd](a)


if __name__ == '__main__':
    main()
