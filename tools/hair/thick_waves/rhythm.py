"""Rhythm check: do the crests of the front, side and back waves fall at the same heights?

John 2026-12-19 ("curve should follow the rhythm"). Each lock's sideways path as its camera sees it (front locks x
from the front, side locks y from the side, back locks x from behind; lateral.py's read) is detrended over one
wavelength; the heights of its swings (local peaks of |rest| over ONSET mm) are folded onto half a wavelength, and
the circular mean gives each group's crest height. Reported: each group's offset from the back's, in mm, and how
tightly its crests agree (the mean resultant length, 1 = all at one height).

    python3 tools/hair/thick_waves/rhythm.py SETTLE.npz SECTIONS.npy [--json OUT.json]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import barrel_set as BS  # noqa: E402
import lateral as LT  # noqa: E402


def crests(path, axis, lam):
    z = path[:, 2]
    S = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    step = np.median(np.diff(S)); w = max(3, int(round(lam / step)) | 1)
    v = path[:, axis]
    r = v - np.convolve(np.pad(v, w // 2, mode='edge'), np.ones(w) / w, mode='valid')
    a = np.abs(r)
    pk = np.where((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:]) & (a[1:-1] > LT.ONSET_MM))[0] + 1
    return z[pk]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('settle'); ap.add_argument('sections'); ap.add_argument('--json', default=None)
    a = ap.parse_args()
    d = np.load(a.settle); X = d['X'] / BS.MM; g = np.load(a.sections)
    if 'kept' in d:
        g = g[d['kept']]
    lam = LT.WAVE_MM
    sh = BS.SHOULDER_Z * BS.HH_MM
    Q = np.array([f[min(np.searchsorted(-f[:, 2], -sh), len(f) - 1)] for f in X])
    half = np.percentile(np.abs(Q[g != 1, 0]), 98)
    side = (g != 1) & (np.abs(Q[:, 0]) > (1 - LT.SIDE_SHARE) * half)
    back = (g != 1) & ~side
    out = {}
    for name, sel, axis in (('back', back, 0), ('side', side, 1), ('front', g == 1, 0)):
        zs = np.concatenate([crests(X[i], axis, lam) for i in np.where(sel)[0]] + [np.zeros(0)])
        zs = zs[zs < sh + BS.SET_ABOVE_SHOULDER_MM + 80]
        ph = np.exp(1j * 2 * np.pi * zs / (lam / 2))
        m = ph.mean()
        out[name] = dict(crests=int(len(zs)), phase_mm=float(np.angle(m) / (2 * np.pi) * lam / 2), agree=round(float(abs(m)), 2))
    for k in ('side', 'front'):
        dz = (out[k]['phase_mm'] - out['back']['phase_mm'] + lam / 4) % (lam / 2) - lam / 4
        out[k]['offset_from_back_mm'] = round(float(dz), 1)
    for k in out:
        out[k]['phase_mm'] = round(out[k]['phase_mm'], 1)
    print(json.dumps(out))
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
