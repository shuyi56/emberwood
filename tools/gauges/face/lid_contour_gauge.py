"""Lid contour gauge: the eye opening's outline measured the way oculoplastic surgeons measure it, against published norms.

    python3 tools/gauges/face/lid_contour_gauge.py OUT.png [k=v ...]     (k=v override lid_seat.FREE values)

Measures (front view, about the pupil centre, mm):
  * radial midpupil-to-lid distances (MPLD) every 15 degrees, nasal 0 to temporal 180, upper lid (Milbratz 2012's
    method). Compared as MPLD / MRD1 so the shape is judged apart from the lid's height.
  * the upper lid's peak and the lower lid's lowest point, across from the pupil (temporal +).
  * the canthal tilt (outer corner over inner, degrees).
Norms:
  * MPLD per angle, women: Asian population, Bezier contour study (PMC12132956, Table): 90 deg 4.62 +/- 0.70 ...
    temporal 180 deg 12.15, nasal 0 deg 9.12. Peak 1.67 +/- 1.02 mm temporal of the pupil, fissure obliquity 9.98 deg.
  * European adults (Br J Ophthalmol 2023, 107:6, Bezier curves, 50 eyes): peak -0.35 +/- 0.45 mm from the pupil,
    central MPLD 4.1 +/- 0.6 mm (the sign is not stated: the peak sits over the pupil within half a millimetre).
  * Lower lid: lowest point slightly temporal to the pupil, at the inferior limbus (PMC5330800; no number given).
  * Canthal tilt: outer corner 1.9 +/- 1.4 mm over the inner, fissure 26.7 mm (van den Bosch 1999), so about 4 deg.
"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'solvers', 'face'))
import lid_seat as LS

ANG = np.arange(0, 181, 15)
# women, nasal 0 .. temporal 180 (PMC12132956 lists 180 first; reordered here)
MPLD_ASIAN_F = dict(zip(ANG, [9.12, 7.24, 6.00, 5.23, 4.78, 4.59, 4.62, 4.87, 5.40, 6.28, 7.66, 9.73, 12.15]))
MPLD_ASIAN_F_SD = dict(zip(ANG, [1.21, 1.08, 0.91, 0.81, 0.75, 0.72, 0.70, 0.72, 0.75, 0.81, 0.86, 0.90, 0.83]))
PEAK = dict(asian_f=(1.67, 1.02), european=(-0.35, 0.45))


def ray_hit(x, y, d):
    """distance along direction d from the origin to the closed polygon (x, y): the farthest crossing"""
    P = np.c_[x, y]; Q = np.roll(P, -1, 0); best = np.nan
    for p, q in zip(P, Q):
        e = q - p; M = np.array([[d[0], -e[0]], [d[1], -e[1]]])
        if abs(np.linalg.det(M)) < 1e-12: continue
        t, s = np.linalg.solve(M, p)
        if t > 0 and 0 <= s <= 1: best = t if np.isnan(best) else max(best, t)
    return best


def measure(pr):
    a, r = LS.outline(pr); a = np.radians(np.asarray(a)); x, y = r * np.cos(a), r * np.sin(a)
    mpld = {int(A): float(ray_hit(x, y, (-np.cos(np.radians(A)), np.sin(np.radians(A))))) for A in ANG}
    up = y > 0; iu = np.argmax(np.where(up, y, -1e9)); il = np.argmin(np.where(~up, y, 1e9))
    return dict(mpld=mpld, peak_x=float(x[iu]), peak_h=float(y[iu]), low_x=float(x[il]), low_h=float(y[il]),
                tilt_deg=float(np.degrees(np.arctan2(pr['exUp'], pr['openW'])))), (x, y)


def main(argv):
    out = argv[0]; pr = {k: v[0] for k, v in LS.FREE.items()}
    for kv in argv[1:]: k, v = kv.split('='); pr[k] = float(v)
    m, (x, y) = measure(pr)
    m1 = m['mpld'][90]; gaps = {}
    for A in ANG:
        ours, ref = m['mpld'][A] / m1, MPLD_ASIAN_F[A] / MPLD_ASIAN_F[90]
        gaps[int(A)] = dict(ours=round(m['mpld'][A], 2), ours_ratio=round(ours, 3), ref_ratio=round(ref, 3), gap=round(ours - ref, 3))
    m['ratio_vs_asian_f'] = gaps
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    ax[0].plot(x, y, 'k', lw=1.5, label='ours (lid_seat.outline)'); ax[0].plot(0, 0, 'o', color='#555')
    ax[0].axvline(m['peak_x'], color='#c33', ls=':', label='our upper peak %.1f mm' % m['peak_x'])
    ax[0].axvline(m['low_x'], color='#27c', ls=':', label='our lower low %.1f mm' % m['low_x'])
    for k, (mu, sd), col in [('European peak', PEAK['european'], '#2a2'), ('Asian women peak', PEAK['asian_f'], '#a6c')]:
        ax[0].axvspan(mu - sd, mu + sd, color=col, alpha=0.18, label='%s %.2f +/- %.2f' % (k, mu, sd))
    for A in ANG:
        d = np.array([-np.cos(np.radians(A)), np.sin(np.radians(A))]); rr = MPLD_ASIAN_F[A] / MPLD_ASIAN_F[90] * m1
        ax[0].plot([0, d[0] * rr], [0, d[1] * rr], color='#a6c', lw=0.6); ax[0].plot(d[0] * rr, d[1] * rr, 'o', color='#a6c', ms=3)
    ax[0].set_aspect('equal'); ax[0].grid(alpha=.3); ax[0].legend(fontsize=7, loc='lower right')
    ax[0].set_title('front view, pupil at 0, temporal to the right (mm); purple: norm radii scaled to our MRD1')
    A = ANG; ax[1].plot(A, [gaps[a]['ours_ratio'] for a in A], 'k-o', label='ours')
    ref = np.array([MPLD_ASIAN_F[a] for a in A]); sd = np.array([MPLD_ASIAN_F_SD[a] for a in A])
    ax[1].fill_between(A, (ref - sd) / ref[6], (ref + sd) / ref[6], color='#a6c', alpha=.2); ax[1].plot(A, ref / ref[6], '-o', color='#a6c', label='women, Bezier study (PMC12132956), +/- 1 sd')
    ax[1].set_xlabel('angle from the pupil: 0 nasal, 90 up, 180 temporal'); ax[1].set_ylabel('MPLD / MRD1'); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
    ax[1].set_title('upper lid shape: radial distance over MRD1')
    plt.tight_layout(); plt.savefig(out, dpi=80)
    json.dump(m, open(os.path.splitext(out)[0] + '.json', 'w'), indent=1); print(json.dumps({k: v for k, v in m.items() if k != 'mpld'}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1:])
