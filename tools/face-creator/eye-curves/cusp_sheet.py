"""Close-ups of the eye's corners for each lid variant: the plain lids (grey, dashed) against the lids with the
anatomical cusps (white), curvature combs on the new ones, the tip radius and the corner angles read 1.5 mm out.

    python3 tools/face-creator/eye-curves/cusp_sheet.py OUT.png [variants.json]
"""
import sys, os, json, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lidcurve as L
import cusp as K
from curves_sheet import comb, IRIS


def lidfun(g):
    if g == 'v3': return lambda top, P, a, xc: L.lid3(top, P, a, xc)
    return lambda top, P, a, xc: L.place(P, top, g, a, xc)


def main():
    out = sys.argv[1]
    vf = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'variants.json')
    V = json.load(open(vf)); names = list(V)
    fig, axs = plt.subplots(len(names), 3, figsize=(15, 3.6 * len(names)), facecolor='#16181c',
                            gridspec_kw=dict(width_ratios=[2.2, 1, 1]))
    th = np.linspace(0, 2 * np.pi, 200); res = {}
    for row, nm in zip(axs, names):
        v = V[nm]; g = v.get('g2', False); P = dict(L.DEF3 if g == 'v3' else L.DEF); P.update(v['P'])
        f = lidfun(g); U0, D0 = f(True, P, 14.26, -1.05), f(False, P, 14.26, -1.05)
        U, D, info = K.lids_with_cusps(f, P)
        m = dict(inner_before=K.corner_angle(U0, D0, True), outer_before=K.corner_angle(U0, D0, False),
                 inner_after=K.corner_angle(U, D, True), outer_after=K.corner_angle(U, D, False),
                 r_in=K.min_radius(info['blend_in']), r_out=K.min_radius(info['blend_out']))
        res[nm] = m
        for k, (ax, lim) in enumerate(zip(row, [(-17, 15.5, -9, 8), (-16.3, -11.8, -4.6, 0.6), (9.4, 13.9, -3.6, 1.6)])):
            ax.axis('off'); ax.set_aspect('equal'); ax.set_xlim(lim[0], lim[1]); ax.set_ylim(lim[2], lim[3])
            ax.set_facecolor('#16181c')
            if k == 0:
                ax.fill(IRIS * np.cos(th), IRIS * np.sin(th), color='#3c5a40', alpha=0.55, lw=0)
                ax.fill(1.9 * np.cos(th), 1.9 * np.sin(th), color='#0b0b0b', lw=0)
            sc = 12.0 if k == 0 else 1.2
            comb(ax, U, '#7fb7ff', sc); comb(ax, D, '#ff9f7f', sc)
            for C in (U0, D0): ax.plot(C[:, 0], C[:, 1], color='#8a8a8a', lw=1.0, ls='--')
            for C in (U, D): ax.plot(C[:, 0], C[:, 1], color='#f2efe8', lw=2.0 if k == 0 else 2.4)
            if k:
                # a 1 mm bar for scale
                ax.plot([lim[0] + 0.3, lim[0] + 1.3], [lim[2] + 0.3] * 2, color='#ffd75a', lw=2)
                ax.text(lim[0] + 0.3, lim[2] + 0.45, '1 mm', color='#ffd75a', fontsize=8)
        row[0].text(-16.5, 7.6, nm, color='#ffd75a', fontsize=12, weight='bold', va='top')
        row[0].text(-16.5, -8.8, 'inner corner %.0f° → %.0f°, tip radius %.1f mm    outer corner %.0f° → %.0f°, tip radius %.1f mm'
                    % (m['inner_before'], m['inner_after'], m['r_in'], m['outer_before'], m['outer_after'], m['r_out']),
                    color='#d0d0d0', fontsize=8)
        row[1].set_title('inner corner (caruncle side)', color='#bbb', fontsize=9)
        row[2].set_title('outer corner', color='#bbb', fontsize=9)
    fig.text(0.01, 0.004, 'Left eye from the front, inner corner left, mm from the pupil. Dashed grey: the plain lids. White: with the '
             'cusps (inner tip radius 1.0 mm, outer 0.4 mm, G2 blends). Combs: curvature (even comb = even curve). Angles: between '
             'the lids 1.5 mm out from the tip.', color='#bbb', fontsize=8)
    plt.tight_layout(rect=(0, 0.015, 1, 1)); fig.savefig(out, dpi=110, facecolor=fig.get_facecolor())
    print(json.dumps({k: {a: round(b, 2) for a, b in v.items()} for k, v in res.items()}, indent=0))


if __name__ == '__main__':
    main()
