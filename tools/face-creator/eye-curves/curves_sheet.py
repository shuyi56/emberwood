"""Draw eye-shape variants from the creator's lid controls: the wet lines in mm on the eye, the iris, the lids'
curvature combs, the upper peak and lower low marked with their place across the opening (from the inner corner),
and the numbers the eye gauge checks.

    python3 tools/face-creator/eye-curves/curves_sheet.py OUT.png [variants.json]
"""
import sys, os, json, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lidcurve as L

MED, LAT, IRIS = 15.3, 13.2, 5.85      # Ranger: inner corner 15.3 mm nasal of the pupil, outer 13.2 lateral; iris radius


def lids(P, g2):
    if g2 == 'v3':
        return L.lid3(True, P), L.lid3(False, P)
    return L.place(P, True, g2), L.place(P, False, g2)


def measure(P, g2):
    U, Lo = lids(P, g2)
    it, ib = np.argmax(U[:, 1]), np.argmin(Lo[:, 1])
    w = MED + LAT
    su, sl = U[np.argsort(U[:, 0])], Lo[np.argsort(Lo[:, 0])]
    zt0, zb0 = np.interp(0, su[:, 0], su[:, 1]), np.interp(0, sl[:, 0], sl[:, 1])
    zin, zout = su[0, 1], su[-1, 1]
    kU, kL = L.curvature(U), L.curvature(Lo)
    return dict(peak_frac=(U[it, 0] + MED) / w, low_frac=(Lo[ib, 0] + MED) / w, mrd1=zt0, mrd2=-zb0, height=zt0 - zb0,
                rise=zout - zin, peak_x=U[it, 0], low_x=Lo[ib, 0],
                kjump_up=float(np.abs(np.diff(kU[8:-8])).max()), kjump_lo=float(np.abs(np.diff(kL[8:-8])).max()))


def comb(ax, C, color, scale=12.0):
    k = L.curvature(C)
    d = np.gradient(C, axis=0); d /= np.maximum(1e-9, np.linalg.norm(d, axis=1))[:, None]
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    sel = np.arange(6, len(C) - 6, 4)
    tips = C[sel] - n[sel] * (k[sel] * scale)[:, None]
    for a, b in zip(C[sel], tips):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=0.5, alpha=0.5)
    ax.plot(tips[:, 0], tips[:, 1], color=color, lw=0.7, alpha=0.8)


def main():
    out = sys.argv[1]
    vf = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'variants.json')
    VARIANTS = json.load(open(vf))
    names = list(VARIANTS)
    cols = 3; rows = math.ceil(len(names) / cols)
    fig, axs = plt.subplots(rows, cols, figsize=(6.0 * cols, 3.9 * rows), facecolor='#16181c')
    for ax in np.ravel(axs): ax.axis('off')
    res = {}
    th = np.linspace(0, 2 * np.pi, 200)
    for ax, nm in zip(np.ravel(axs), names):
        V = VARIANTS[nm]; gg = V.get('g2', False); P = dict(L.DEF3 if gg == 'v3' else L.DEF); P.update(V['P'])
        ax.set_aspect('equal'); ax.set_xlim(-17, 15.5); ax.set_ylim(-11.5, 10)
        ax.fill(IRIS * np.cos(th), IRIS * np.sin(th), color='#3c5a40', alpha=0.55, lw=0)
        ax.fill(1.9 * np.cos(th), 1.9 * np.sin(th), color='#0b0b0b', lw=0)
        U, Lo = lids(P, gg)
        comb(ax, U, '#7fb7ff'); comb(ax, Lo, '#ff9f7f')
        ax.plot(U[:, 0], U[:, 1], color='#f2efe8', lw=2.2); ax.plot(Lo[:, 0], Lo[:, 1], color='#f2efe8', lw=1.6)
        m = measure(P, gg); res[nm] = m
        ax.plot([m['peak_x']] * 2, [-9.5, 9.5], color='#7fb7ff', lw=0.7, ls=':')
        ax.plot([m['low_x']] * 2, [-9.5, 9.5], color='#ff9f7f', lw=0.7, ls=':')
        for f in (1 / 3, 2 / 3):
            ax.plot([-MED + f * (MED + LAT)] * 2, [-10.2, -9.2], color='#aaa', lw=1.2)
        ax.text(-16.5, 9.4, nm, color='#ffd75a', fontsize=12, weight='bold', va='top')
        ax.text(15.2, 9.4, V.get('note', ''), color='#a0a0a0', fontsize=8, va='top', ha='right')
        ax.text(-16.5, -11.3, 'peak %.2f, low %.2f of the width | h %.1f  MRD1 %.1f  MRD2 %.1f  rise %.1f mm' % (
            m['peak_frac'], m['low_frac'], m['height'], m['mrd1'], m['mrd2'], m['rise']), color='#d0d0d0', fontsize=7.5)
    fig.text(0.01, 0.006, 'Left eye from the front, inner corner on the left, mm from the pupil. Blue and orange: curvature combs '
             '(an even comb is an even curve; a jump in it is a kink the eye reads). Ticks: a third and two thirds of the width '
             'from the inner corner. Dotted: the upper peak and the lower low.', color='#bbb', fontsize=8)
    plt.tight_layout(rect=(0, 0.025, 1, 1)); fig.savefig(out, dpi=130, facecolor=fig.get_facecolor())
    print(json.dumps({k: {a: round(b, 3) for a, b in v.items()} for k, v in res.items()}, indent=0))


if __name__ == '__main__':
    main()
