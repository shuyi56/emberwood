"""Lateral test: do the side's waves echo the front's?

John 2026-12-19 ("whats the finish for this sidelock", "we want it to echo the front", "give it a lateral test that
somehow mirrors the front"). The face frame is read from the front camera and the side hair from the side camera, the
same way: what each camera sees is the wave across the line of sight.

  front  the framing locks (section 1), their x(z) below the framing set height, seen from the front.
  side   the side hair: back and top locks whose hang at the shoulder lies in the outer SIDE_SHARE of the mass's half
         width (the hair the side camera sees in front of the rest), their y(z) below the back's set height, seen from
         the side.

For each lock the path is detrended by a running mean over one wavelength; then the half amplitude (sqrt 2 x RMS of
the rest), the wavelength (twice the mean distance between zero crossings) and the onset (the highest height where
the rest passes ONSET_MM). The test is the side over the front for each; DRAFT pass: within PASS_RATIO.

    python3 tools/hair/thick_waves/lateral.py SETTLE.npz SECTIONS.npy [--json OUT.json]
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import barrel_set as BS  # noqa: E402

SIDE_SHARE = 0.25     # DRAFT: the outer quarter of the half width at the shoulder
ONSET_MM = 2.0        # DRAFT: a wave visible at clay draft scale
WAVE_MM = 103.0       # the settle's wavelength (round 12 gauge): the running mean's window
PASS_RATIO = 0.75     # DRAFT: side within 75-133% of the front


def read(path, axis, z_top):
    """path (m, 3) mm; axis 0 (seen from the front) or 1 (from the side). Returns half amp, wavelength, onset."""
    z = path[:, 2]; m = z < z_top
    if m.sum() < 12:
        return None
    zz, v = z[m], path[m, axis]
    S = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path[m], axis=0), axis=1))])
    if S[-1] < WAVE_MM:
        return None
    step = np.median(np.diff(S)); w = max(3, int(round(WAVE_MM / step)) | 1)
    pad = np.pad(v, w // 2, mode='edge')
    trend = np.convolve(pad, np.ones(w) / w, mode='valid')
    r = v - trend
    amp = float(np.sqrt(2) * np.sqrt(np.mean(r ** 2)))
    zc = np.where(np.diff(np.sign(r)) != 0)[0]
    lam = float(2 * np.mean(np.diff(S[zc]))) if len(zc) > 2 else np.nan
    big = np.where(np.abs(r) > ONSET_MM)[0]
    onset = float(zz[big[0]]) if len(big) else np.nan
    return amp, lam, onset


def test(X, g):
    sh = BS.SHOULDER_Z * BS.HH_MM
    zf = BS.FRAME_SET_Z * BS.HH_MM
    zb = sh + BS.SET_ABOVE_SHOULDER_MM
    Q = np.array([f[min(np.searchsorted(-f[:, 2], -sh), len(f) - 1)] for f in X])
    half = np.percentile(np.abs(Q[g != 1, 0]), 98)
    side = (g != 1) & (np.abs(Q[:, 0]) > (1 - SIDE_SHARE) * half)
    out = {}
    for name, sel, axis, zt in (('front', g == 1, 0, zf), ('side', side, 1, zb)):
        vals = [read(X[i], axis, zt) for i in np.where(sel)[0]]
        vals = np.array([v for v in vals if v is not None])
        out[name] = dict(locks=int(sel.sum()), read=int(len(vals)),
                         half_amp_mm=round(float(np.nanmedian(vals[:, 0])), 1),
                         wavelength_mm=round(float(np.nanmedian(vals[:, 1])), 0),
                         onset_mm_above_shoulder=round(float(np.nanmedian(vals[:, 2]) - sh), 0))
    r = {k: round(out['side'][k] / out['front'][k], 2) for k in ('half_amp_mm', 'wavelength_mm')}
    out['side_over_front'] = r
    out['pass'] = bool(all(PASS_RATIO <= v <= 1 / PASS_RATIO for v in r.values()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('settle'); ap.add_argument('sections'); ap.add_argument('--json', default=None)
    a = ap.parse_args()
    d = np.load(a.settle)
    X = d['X'] / BS.MM
    g = np.load(a.sections)
    if 'kept' in d:
        g = g[d['kept']]
    out = test(X, g)
    print(json.dumps(out))
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
