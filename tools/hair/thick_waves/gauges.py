"""Wave gauges for the thick-waves test, the same on the photo trace and on a settle, so the two compare.

    python3 tools/hair/thick_waves/gauges.py PHOTO_LINES.npy OUT_DIR SETTLE.npz [SETTLE.npz ...]

PHOTO_LINES.npy: strand streamlines traced on the reference (hair-rebuild/thick-waves/measure.py), image px.
The photo is put in mm at PX_PER_MM with its shoulder line at SHOULDER_PX (both MEASURED, diagnosis.md section 1).
A settle is seen from behind, orthographic: lateral x against height z, for the locks rooted behind the ears.

Per trace: x(z) on a 1 mm grid, detrended by a running mean of DETREND_MM, crests and troughs found with a prominence
of PROM_MM. Reported: wavelength (crest to crest), half amplitude by height band (mm above the shoulder line), onset
(the first height where the wave passes ONSET_MM), and phase coherence (Hilbert phase, |mean exp(i phi)| over the
traces at each height: 1 when every lock crests together, about 0 when their phases are random).
Writes OUT_DIR/waves.json and OUT_DIR/waves_back.png.
"""
import json
import os
import sys

import numpy as np
from scipy.ndimage import uniform_filter1d, gaussian_filter1d
from scipy.signal import find_peaks, hilbert

PX_PER_MM = 1.8          # MEASURED +/-10% (diagnosis.md)
SHOULDER_PX = 445        # MEASURED: the shoulder line, y 420-470 px
DETREND_MM = 78.0        # the photo's 140 px window
PROM_MM = 2.2            # the photo's 4 px
ONSET_MM = 2.0
BANDS = [(164, 25), (25, -86), (-86, -217)]     # mm above the shoulder line: the photo's y 150-400, 400-600, 600-836
HH_MM = 219.0
SHOULDER_Z = -0.40


def trace_xz(xs, zs, lo, hi):
    """x on a 1 mm grid of height from hi down to lo (zs falling along the trace); None if it does not span it."""
    o = np.argsort(-zs)
    zs, xs = zs[o], xs[o]
    zg = np.arange(hi, lo, -1.0)
    if zs[0] < zg[0] - 1 or zs[-1] > zg[-1] + 1:
        return None
    return zg, np.interp(-zg, -zs, xs)


def analyse(traces, lo, hi):
    """traces: list of (x mm, z mm above the shoulder). Returns the gauge dict and the detrended curves."""
    D, out = [], dict(wavelength=[], amp={str(b): [] for b in BANDS}, onset=[])
    zg = None
    for xs, zs in traces:
        r = trace_xz(np.asarray(xs), np.asarray(zs), lo, hi)
        if r is None:
            continue
        zg, x = r
        x = gaussian_filter1d(x, 2.2)
        d = x - uniform_filter1d(x, int(DETREND_MM), mode='nearest')
        D.append(d)
        pk, _ = find_peaks(d, prominence=PROM_MM, distance=17)
        tr, _ = find_peaks(-d, prominence=PROM_MM, distance=17)
        for seq in (pk, tr):
            out['wavelength'] += list(np.diff(zg[seq] * -1.0))
        for b in BANDS:
            m = [abs(d[i]) for i in np.concatenate([pk, tr]) if b[1] <= zg[i] < b[0]]
            out['amp'][str(b)] += m
        big = np.where(np.abs(d) > ONSET_MM)[0]
        if len(big):
            out['onset'].append(float(zg[big[0]]))
    if not D:
        return None, None, None
    D = np.array(D)
    ph = np.angle(hilbert(D, axis=1))
    coh = np.abs(np.exp(1j * ph).mean(0))
    g = dict(traces=len(D),
             wavelength_mm=dict(median=float(np.median(out['wavelength'])) if out['wavelength'] else None,
                                iqr=[float(v) for v in np.percentile(out['wavelength'], [25, 75])] if out['wavelength'] else None,
                                n=len(out['wavelength'])),
             half_amp_mm_by_band={k: (round(float(np.median(v)), 1) if v else None) for k, v in out['amp'].items()},
             onset_mm_above_shoulder=dict(median=float(np.median(out['onset'])) if out['onset'] else None),
             phase_coherence={str(b): round(float(coh[(zg <= b[0]) & (zg > b[1])].mean()), 2) for b in BANDS
                              if ((zg <= b[0]) & (zg > b[1])).any()})
    return g, zg, D


def photo_traces(path):
    lines = np.load(path, allow_pickle=True)
    keep = []
    for ln in lines:
        if ln[-1, 1] < 800:
            continue
        # drop traces that merged into one kept already (structure-tensor flow converges on strong edges)
        y = np.arange(150, 800)
        x = np.interp(y, ln[:, 1], ln[:, 0])
        if any(np.mean(np.abs(x - k)) < 6 for k in keep):
            continue
        keep.append(x)
    y = np.arange(150, 800)
    return [((x - 368) / PX_PER_MM, (SHOULDER_PX - y) / PX_PER_MM) for x in keep]


def settle_traces(path):
    d = np.load(path)
    X, P = d['X'], d['P']
    back = (P[:, 1] > 0.12) & (P[:, 2] > 0.45)          # rooted behind the ears, above the nape
    return [(X[i, :, 0] * HH_MM, (X[i, :, 2] - SHOULDER_Z) * HH_MM) for i in np.where(back)[0]], X, P, back


def main():
    lines, out = sys.argv[1], sys.argv[2]
    settles = sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    res = {}
    lo, hi = -195.0, 164.0
    pg, pz, pD = analyse(photo_traces(lines), lo, hi)
    res['photo'] = pg
    rows = [('photo', photo_traces(lines), None)]
    for s in settles:
        name = os.path.basename(s).replace('settle_', '').replace('.npz', '')
        tr, X, P, back = settle_traces(s)
        g, _, _ = analyse(tr, lo, hi)
        res[name] = g
        rows.append((name, tr, (X, back)))
    json.dump(res, open(os.path.join(out, 'waves.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))
    # back view sheet: every trace in mm, the shoulder line at 0, same scale for all
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(rows), figsize=(3.2 * len(rows), 7.2), sharey=True)
    for ax, (name, tr, extra) in zip(np.atleast_1d(axs), rows):
        if extra is not None:
            X, back = extra
            for i in range(len(X)):
                ax.plot(X[i, :, 0] * HH_MM, (X[i, :, 2] - SHOULDER_Z) * HH_MM, color='0.8' if not back[i] else 'C0', lw=0.6 if not back[i] else 1.0)
        else:
            for x, z in tr:
                ax.plot(x, z, color='C1', lw=1.0)
        ax.axhline(0, color='orange', lw=1)
        ax.axhline(125, color='red', lw=0.8, ls='--')
        g = res[name]
        ax.set_title('%s\nwave %s mm, coh %s' % (name, None if g is None else round(g['wavelength_mm']['median'] or 0),
                                                 None if g is None else list(g['phase_coherence'].values())), fontsize=8)
        ax.set_aspect('equal'); ax.set_xlim(-170, 170); ax.set_ylim(-260, 330)
        ax.set_xlabel('mm (back view)')
    np.atleast_1d(axs)[0].set_ylabel('mm above the shoulder line (orange); red: photo wave onset')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'waves_back.png'), dpi=110)


if __name__ == '__main__':
    main()
