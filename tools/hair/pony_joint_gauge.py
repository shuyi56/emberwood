"""Gauge of a ponytail's joint: how the head's lines pass through the band into the tail (John 2026-12-13: "how do we
merge properly ... the beautiful curves implied by inner hair").

    python3 tools/hair/pony_joint_gauge.py LINES SETTLED OUT.png [--every K]

LINES is low_pony.py's pony-lines.npz (for each strand's `hold`: its length to the band), SETTLED the joined strands
(pony_hang.py's settled.npz). Along each strand, by arc length s from the band (negative: the head's side):
  - turning per 2.5 mm step (deg): a spike is a kink; a stretch of zero between two curves is a straight stem;
  - angle to the bundle's axis (deg), signed outward (+: leaving the axis going down the hair, -: closing on it):
    one curve through the band reads as a smooth run from negative to positive;
  - order: each strand's bearing round the axis and its rank by distance from the axis, 30 mm above against 30 mm
    below (a strand that is outside going in should be outside coming out, on the same side).
Prints the numbers as JSON; draws the two profiles (median, p10 to p90 band, worst).
"""
import json
import sys

import numpy as np

MM = 1.0 / 219.0
STEP = 2.5


def gauge(lines, settled, every=1, span=(-80.0, 60.0)):
    hold = np.load(lines)['hold'][::every]
    S = np.load(settled); X, n = S['X'], S['n']; o = np.r_[0, np.cumsum(n)]
    ts = np.arange(span[0], span[1] + 1e-6, STEP)
    Q = np.full((len(n), len(ts), 3), np.nan)
    for i in range(len(n)):
        p = X[o[i]:o[i + 1]]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = hold[i] + ts * MM; ok = (t >= 0) & (t <= s[-1])
        for c in range(3):
            Q[i, ok, c] = np.interp(t[ok], s, p[:, c])
    D = np.diff(Q, axis=1); D /= np.linalg.norm(D, axis=2, keepdims=True)
    k0 = int(np.argmin(np.abs(ts)))
    ax = np.nanmean(D[:, k0 - 1:k0 + 2].reshape(-1, 3), axis=0); ax /= np.linalg.norm(ax)
    c0 = np.nanmean(Q[:, k0], axis=0)
    turn = np.degrees(np.arccos(np.clip((D[:, 1:] * D[:, :-1]).sum(2), -1, 1)))          # at ts[1:-1]
    R = Q - c0; R -= (R @ ax)[..., None] * ax
    rr = np.linalg.norm(R, axis=2)
    dr = np.diff(rr, axis=1) / (STEP * MM)                                             # d radius / d s: tan of the angle
    ang = np.degrees(np.arctan(dr))                                                   # signed: + opening, - closing
    def prof(a):
        return [[round(float(v), 1) for v in np.nanpercentile(a[:, k], [10, 50, 90, 100])] for k in range(a.shape[1])]
    ka, kb = int(np.argmin(np.abs(ts + 30))), int(np.argmin(np.abs(ts - 30)))
    ok = ~np.isnan(rr[:, ka]) & ~np.isnan(rr[:, kb])
    e1 = np.cross(ax, [1.0, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
    az = lambda k: np.degrees(np.arctan2(R[ok, k] @ e2, R[ok, k] @ e1))
    dz = (az(kb) - az(ka) + 180) % 360 - 180
    rk = lambda v: np.argsort(np.argsort(v))
    rho = float(np.corrcoef(rk(rr[ok, ka]), rk(rr[ok, kb]))[0, 1])
    stem = ts[:-1][(np.nanpercentile(np.abs(ang), 90, axis=0) < 3.0) & (ts[:-1] < 0)]
    out = dict(strands=int(ok.sum()), turn_at_mm=ts[1:-1].tolist(), turn_p10_p50_p90_max=prof(turn),
               angle_at_mm=(ts[:-1] + STEP / 2).tolist(), angle_p10_p50_p90_max=prof(ang),
               worst_turn_deg=float(np.nanmax(turn)), worst_turn_at_mm=float(ts[1:-1][np.nanargmax(np.nanmax(turn, axis=0))]),
               bearing_shift_deg_p50_p90=[round(float(v), 1) for v in np.percentile(np.abs(dz), [50, 90])],
               radius_rank_correlation=round(rho, 3),
               straight_stem_mm=float(-stem.min()) if len(stem) else 0.0,
               radius_mm_p90_at=dict((int(t), round(float(np.nanpercentile(rr[:, int(np.argmin(np.abs(ts - t)))], 90)) / MM, 1))
                                     for t in (-60, -40, -20, 0, 20, 40, 60)))
    return out, ts, turn, ang


if __name__ == '__main__':
    a = sys.argv[1:]
    every = int(a[a.index('--every') + 1]) if '--every' in a else 1
    out, ts, turn, ang = gauge(a[0], a[1], every)
    import matplotlib
    matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for a_, x, v, lab in ((axs[0], ts[1:-1], turn, 'turning per 2.5 mm step (deg)'),
                          (axs[1], ts[:-1] + STEP / 2, ang, 'angle to the axis (deg): - closing, + opening')):
        p = np.nanpercentile(v, [10, 50, 90], axis=0)
        a_.fill_between(x, p[0], p[2], color='C0', alpha=.25, label='p10 to p90'); a_.plot(x, p[1], c='C0', label='median')
        if 'turning' in lab:
            a_.plot(x, np.nanmax(v, axis=0), c='C3', lw=.8, label='worst')
        a_.axvline(0, c='k', lw=.6); a_.set_ylabel(lab); a_.legend(fontsize=8); a_.grid(alpha=.3)
    axs[1].axhline(0, c='k', lw=.6); axs[1].set_xlabel('mm along the hair from the band (head side negative, tail positive)')
    plt.tight_layout(); plt.savefig(a[2], dpi=90)
    keep = {k: v for k, v in out.items() if not k.endswith('_max') and not k.endswith('at_mm') or k == 'worst_turn_at_mm'}
    print(json.dumps(keep))
