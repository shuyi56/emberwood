"""A straight ponytail whose outer edge is one smooth undulating curve continuing the head's outer lines (John
2026-12-13, with two drawn lines as "the idea", not exact: in from the ears, down the neck, out at the ends).

    python3 tools/hair/pony_envelope.py LINES SETTLED OUT_DIR [--amp A] [--wave W]

The head's outer lines close on the band like the neck below the jaw (from the ears' width to the band's, the head
field). The tail's width envelope w(d), d the depth below the band in head heights (HH), carries on from there as ONE
curve: out to the photo's width by 0.25 HH (0.37 HH: docs/hair/low-ponytail.md, the photo), then a gentle undulation
about it (amplitude AMP, wavelength WAVE: in, out), and an ease out over the last quarter for the ends (hair's own
swing at the tip). Each tail node is moved sideways about the bundle's centreline by w(d) over the width it had, so the
order of the strands across the bundle is kept and the head field is untouched. Segment lengths are kept.
"""
import json
import os
import sys

import numpy as np

MM = 1.0 / 219.0


def envelope(d, amp, wave, tip=0.06):
    """Target full width (HH) at depth d (HH) below the band: 0.15 at the band, the photo's 0.37 by 0.25, then undulating."""
    d = np.asarray(d, float)
    base = np.interp(d, [0, 0.25], [0.15, 0.37])
    ease = np.clip((d - 0.25) / 0.15, 0, 1); ease = ease * ease * (3 - 2 * ease)
    und = amp * np.sin(2 * np.pi * (d - 0.25) / wave) * ease
    L = 0.82
    ft = np.clip((d - 0.75 * L) / (0.25 * L), 0, 1); ft = ft * ft * (3 - 2 * ft)
    return base + und + tip * ft


def shape(lines, settled, amp=0.035, wave=0.5):
    hold = np.load(lines)['hold']
    S = np.load(settled); X = S['X'].copy(); n = S['n']; o = np.r_[0, np.cumsum(n)]
    zb = np.mean([np.interp(hold[i], np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[o[i]:o[i + 1]], axis=0), axis=1))], X[o[i]:o[i + 1], 2])
                  for i in range(0, len(n), 10)])
    tails = []
    for i in range(len(n)):
        p = X[o[i]:o[i + 1]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        k0 = int(np.searchsorted(s, hold[i])) + 1
        tails.append((i, k0))
    bins = np.arange(0, 0.9, 0.02)
    cx = np.zeros(len(bins)); wcur = np.zeros(len(bins))
    pts = [[] for _ in bins]
    for i, k0 in tails:
        p = X[o[i] + k0:o[i + 1]]
        db = np.clip(((zb - p[:, 2]) / 0.02).astype(int), 0, len(bins) - 1)
        for b, x in zip(db, p[:, 0]):
            pts[b].append(x)
    for b in range(len(bins)):
        if len(pts[b]) > 20:
            cx[b] = np.median(pts[b]); wcur[b] = np.percentile(pts[b], 98) - np.percentile(pts[b], 2)
        else:
            cx[b] = cx[b - 1]; wcur[b] = wcur[b - 1]
    from scipy.ndimage import gaussian_filter1d
    wcur = gaussian_filter1d(wcur, 2, mode='nearest'); cx = gaussian_filter1d(cx, 2, mode='nearest')
    k_of = envelope(bins + 0.01, amp, wave) / np.maximum(wcur, 1e-3)
    moved = 0.0
    for i, k0 in tails:
        p = X[o[i]:o[i + 1]].copy()
        d = np.clip((zb - p[k0:, 2]), 0, 0.89)
        kk = np.interp(d, bins + 0.01, k_of); cc = np.interp(d, bins + 0.01, cx)
        q = p.copy(); q[k0:, 0] = cc + (p[k0:, 0] - cc) * kk
        sl = np.linalg.norm(np.diff(p, axis=0), axis=1)
        for j in range(k0, len(q)):
            dq = q[j] - q[j - 1]; q[j] = q[j - 1] + dq / max(np.linalg.norm(dq), 1e-12) * sl[j - 1]
        X[o[i]:o[i + 1]] = q; moved = max(moved, np.linalg.norm(q - p, axis=1).max() / MM)
    return X, dict(max_move_mm=round(float(moved), 1), width_now_hh={round(float(b), 2): round(float(w), 3) for b, w in zip(bins[::5], wcur[::5])},
                   width_target_hh={round(float(b), 2): round(float(w), 3) for b, w in zip(bins[::5], envelope(bins[::5] + 0.01, amp, wave))})


if __name__ == '__main__':
    a = sys.argv[1:]
    amp = float(a[a.index('--amp') + 1]) if '--amp' in a else 0.035
    wave = float(a[a.index('--wave') + 1]) if '--wave' in a else 0.5
    X, rep = shape(a[0], a[1], amp, wave)
    S = np.load(a[1]); os.makedirs(a[2], exist_ok=True)
    np.savez_compressed(os.path.join(a[2], 'settled.npz'), X=X, X0=S['X0'], n=S['n'])
    print(json.dumps(rep))
