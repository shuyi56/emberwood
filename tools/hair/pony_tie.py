"""The hair tie: a two-wrap elastic on the band, fitted to the hung hair (John 2026-12-13, "yes" to the tie plan).

    python3 tools/hair/pony_tie.py LINES SETTLED OUT_DIR

Numbers: a standard seamless elastic is a 4 mm cord in a loop about 50 mm across relaxed (MODANU 4 mm ties, "2inch
diameter"), so 157 mm round; the bundle at the band is about 107 mm round (r 17 mm, low_pony stage tie), so the tie
goes round twice, stretched about 1.36x. The cord is a two-turn helix on the band's own axis and centre, measured from
the hung hair (not the drafted band), at the bundle's radius plus the cord's 2 mm, 4 mm pitch so the wraps lie side by
side. Writes tie.npz (cord centreline C, radius), tie.json (fit and clearance), tie-sections.png.
Hair pinched by an elastic puffs either side of it: BULGE_MM (EXPERIMENTAL, judged on the section) is added to the
bundle's outer hair over BULGE_SPAN_MM each side of the wraps, faded in a smoothstep.
"""
import json, os, sys
import numpy as np
MM = 1 / 219
CORD_R_MM = 2.0          # MEASURED (listing): 4 mm cord
RELAXED_D_MM = 50.8      # MEASURED (listing): 2 in loop
WRAPS = 2
BULGE_MM = 1.5           # EXPERIMENTAL
BULGE_SPAN_MM = 10.0     # EXPERIMENTAL


def arclen(p):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def band_frame(X, n, hold):
    o = np.r_[0, np.cumsum(n)]; B = []; T = []
    for i in range(len(n)):
        p = X[o[i]:o[i + 1]]; s = arclen(p); k = min(int(np.searchsorted(s, hold[i])), len(p) - 2)
        B.append(p[k]); T.append(p[k + 1] - p[k])
    B = np.array(B); T = np.array(T); T /= np.linalg.norm(T, axis=1)[:, None]
    ax = T.mean(0); ax[0] = 0.0; ax /= np.linalg.norm(ax)   # the head is mirror-symmetric: the tie's axis lies in the midplane
    c = B.mean(0); c[0] = 0.0
    return c, ax, B


def radial(P, c, ax):
    d = P - c; h = d @ ax; rv = d - h[:, None] * ax
    return h, np.linalg.norm(rv, axis=1), rv


def main(lines, settled, out):
    L = np.load(lines); S = np.load(settled); X = S['X'].copy(); n = S['n']; hold = L['hold']
    c, ax, B = band_frame(X, n, hold)
    h_all, r_all, rv_all = radial(X, c, ax)
    # only the hair near its own band crossing (within 30 mm of arc): the head's lines also cross the tie's plane, far
    # off the axis (a tie at the nape hairline sits among them)
    o = np.r_[0, np.cumsum(n)]; sarc = np.zeros(len(X))
    for i in range(len(n)):
        sarc[o[i]:o[i + 1]] = arclen(X[o[i]:o[i + 1]]) - hold[i]
    band_hair = np.abs(sarc) < 30 * MM
    near = (np.abs(h_all) < 3 * MM) & band_hair
    _, rB, _ = radial(B, c, ax)
    r_b = float(np.percentile(rB, 98))                    # the bundle's outer radius where each strand crosses its band
    R = r_b + CORD_R_MM * MM
    u = np.cross(ax, [1, 0, 0]); u /= np.linalg.norm(u); v = np.cross(ax, u)
    t = np.linspace(0, 2 * np.pi * WRAPS, 400)
    pitch = 2 * CORD_R_MM * MM
    hc = (t / (2 * np.pi) - WRAPS / 2 + 0.5) * pitch * 1.0 - pitch / 2
    C = c + np.outer(R * np.cos(t), u) + np.outer(R * np.sin(t), v) + np.outer(hc, ax)
    stretch = (2 * np.pi * R * WRAPS / MM) / (np.pi * RELAXED_D_MM)
    # the bulge: outer hair either side of the wraps
    w_half = WRAPS * pitch / 2
    a = np.clip((np.abs(h_all) - w_half) / (BULGE_SPAN_MM * MM), 0, 1)
    prof = np.where(np.abs(h_all) < w_half, 0, np.sin(np.pi * a) ** 2)  # 0 at the cord, up, and back to 0 at the span
    outer = np.clip((r_all - 0.5 * r_b) / (0.5 * r_b), 0, 1)
    tailzone = (np.abs(h_all) < w_half + BULGE_SPAN_MM * MM) & band_hair
    push = BULGE_MM * MM * prof * outer * tailzone
    rv_u = rv_all / np.maximum(r_all, 1e-9)[:, None]
    # the elastic holds the hair inside it: over the wraps (and the cord's own radius either side) no hair lies past the
    # cord's inner face; the squeeze fades out over the next 3 mm
    r_in = R - (CORD_R_MM + 0.2) * MM
    ga = np.clip((np.abs(h_all) - (w_half + CORD_R_MM * MM)) / (3 * MM), 0, 1); ga = ga * ga * (3 - 2 * ga)
    over = np.maximum(r_all - r_in, 0) * (1 - ga) * band_hair
    Y = X + rv_u * (push - over)[:, None]
    # clearance: no hair inside the cord, and the gap between the cord and the hair
    from scipy.spatial import cKDTree
    kd = cKDTree(C)
    sel = (np.abs(h_all) < 6 * MM) & band_hair
    dmin, _ = kd.query(Y[sel])
    inside = int((dmin < CORD_R_MM * MM).sum())
    h2, r2, _ = radial(Y, c, ax)
    atcord = (np.abs(h2) < w_half) & band_hair
    gap_mm = float((R - CORD_R_MM * MM - np.percentile(r2[atcord], 98)) / MM)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, 'tie.npz'), C=C, radius=CORD_R_MM * MM, c=c, ax=ax)
    np.savez_compressed(os.path.join(out, 'settled.npz'), X=Y, X0=S['X0'], n=n)
    rep = dict(band_centre=np.round(c, 4).tolist(), axis=np.round(ax, 3).tolist(), bundle_r_mm=round(r_b / MM, 1),
               cord_path_r_mm=round(R / MM, 1), wraps=WRAPS, stretch=round(float(stretch), 2),
               hair_nodes_inside_cord=inside, gap_cord_to_hair_mm=round(gap_mm, 2), bulge_max_mm=round(float(push.max() / MM), 2))
    json.dump(rep, open(os.path.join(out, 'tie.json'), 'w'), indent=1)
    sections(Y[band_hair], h2[band_hair], r2[band_hair], c, ax, u, v, C, R, out)
    print(json.dumps(rep))


def sections(Y, h, r, c, ax, u, v, C, R, out):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.5))
    s = np.abs(h) < 25 * MM
    d = Y[s] - c; x = d @ u; y = d @ v
    m = np.abs(h[s]) < 1.0 * MM
    axs[0].plot(x[m] / MM, y[m] / MM, '.', ms=1, color='#6a4a3a')
    th = np.linspace(0, 2 * np.pi, 200)
    axs[0].fill_between(((R) * np.cos(th)) / MM, 0, 0, color='none')
    for rr, col in ((R - 2 * MM, '#d03030'), (R + 2 * MM, '#d03030')):
        axs[0].plot(rr * np.cos(th) / MM, rr * np.sin(th) / MM, color=col, lw=1)
    axs[0].set_aspect('equal'); axs[0].set_title('cut across the tie (hair brown, cord between the red circles), mm')
    # side profile: radius against height along the axis
    axs[1].plot(h[s] / MM, r[s] / MM, ',', color='#6a4a3a', alpha=0.3)
    dC = C - c
    axs[1].plot(dC @ ax / MM, np.linalg.norm(dC - np.outer(dC @ ax, ax), axis=1) / MM, '.', ms=2, color='#d03030')
    hb = np.linspace(-25, 25, 51)
    p98 = [np.percentile(r[s][np.abs(h[s] / MM - q) < 0.5], 98) / MM if (np.abs(h[s] / MM - q) < 0.5).sum() > 20 else np.nan for q in hb]
    axs[1].plot(hb, p98, color='k', lw=1.2, label='hair outer edge (98%)')
    axs[1].set_xlabel('along the tail axis, mm (+ down the tail)'); axs[1].set_ylabel('radius from the axis, mm')
    axs[1].legend(); axs[1].set_title('profile through the tie: cord (red) and hair edge')
    plt.savefig(os.path.join(out, 'tie-sections.png'), dpi=80, bbox_inches='tight')


if __name__ == '__main__':
    main(*sys.argv[1:4])
