"""Bun smoothness gauge: how smooth a wound bun's outer form and its top hair's flow are, measured in 3D in the bun's own
frame (the coil frame of bun_wind: x across, y up the head, z out along the skin's normal at the base).

Why it exists: John, 4 Dec 2026, on w32 against a photo of a smooth low chignon: "Figure out why the low bun isn't
getting a smooth shape like this". A render hides whether a bumpy read comes from the form (lobes, creases, voids) or
from the hair on it (hairs crossing at steep angles, waves out of step); this gauge separates them.

Measures (bun hair = every point a tied hair has past the point where it comes nearest the base):
  relief      the outer surface seen down the axis, h(x, y) = the highest hair over each 2 mm cell, minus itself
              smoothed at SMOOTH_MM (a hand's cupped palm over the bun). p95 of the dents and the bumps, mm. A smooth
              chignon's surface relief is the hair bands' own roundness; deep dents are creases between separate lobes.
  outline     the footprint's outer radius by angle round the axis, minus its first 3 harmonics (an oval and a lean):
              p95 of the residual over the mean radius. Lobes show here as scallops.
  voids       share of the 2 mm voxels between the skin and the outer surface that hold no hair (gaps between lobes
              and inside them; a pulled bun at packing 0.17 still fills nearly every 2 mm cell).
  flow        the outer 3 mm of hair: in each 4 mm cell the hairs' headings in the surface (doubled angle), their
              coherence R (1 = all parallel, 0 = random), weighted by hair; and the turn between neighbouring cells'
              mean headings, p50 and p90 degrees. A combed band has R near 1 and turns slowly; hairs from crossing
              loops, out-of-step waves or a twisted rope seen side-on lower R.
  lobes       local maxima of the outer surface at least LOBE_MM proud of their surroundings: how many humps.

    python3 -I tools/gauges/hair/bun_smooth.py PATHS.npz GATHER.npz OUT.json [--png OUT.png]
      PATHS.npz   bun_wind's bun-wind-paths.npz (paths, group, hairs)
      GATHER.npz  the gather bun_wind read (base, normal)
"""
import json
import sys

import numpy as np

MM = 1.0 / 235.0                # scalp_field.MM: one millimetre in head heights (HH = 235 mm)
BASE_OFF_MM = 4.0               # bun_gather.BASE_OFF_MM
CELL_MM = 2.0
FLOW_CELL_MM = 4.0
SMOOTH_MM = 12.0
OUTER_MM = 3.0
LOBE_MM = 4.0
RIM_MM = 10.0                   # the relief is read this far inside the footprint: the bun's own fall to the head at its rim is form, not a crease


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def frame(G):
    C, n = G['base'].astype(float), G['normal'].astype(float)
    T = C - n * BASE_OFF_MM * MM
    ex = np.array([1.0, 0, 0]); up = unit(np.array([0, 0, 1.0]) - n[2] * n)
    return T, ex, up, n


def resample(c, step=1.0):
    """A path at even STEP mm: the node spacing of a solver's output (3 to 6 mm) would otherwise print as stripes in the
    2 mm height map where every hair has its nodes at the same arc length."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    u = np.arange(0, s[-1], step)
    return np.stack([np.interp(u, s, c[:, i]) for i in range(3)], -1) if len(u) > 2 else c


def split(paths, groups, hairs, G):
    """Bun part and head part of every tied path, in the coil frame, mm."""
    T, ex, up, n = frame(G)
    C = G['base'].astype(float)
    bun, head, wb, wh = [], [], [], []
    for p, g, w in zip(paths, groups, hairs):
        if g == 'kept' or len(p) < 3:
            continue
        p = p[~np.isnan(p).any(1)]
        k = int(np.argmin(np.linalg.norm(p - C, axis=1)))
        D = (p - T) / MM
        c = np.stack([D @ ex, D @ up, D @ n], -1)
        if k + 2 < len(c):
            bun.append(resample(c[k:])); wb.append(w)
        if k > 2:
            head.append(c[:k + 1]); wh.append(w)
    return bun, head, np.array(wb), np.array(wh)


def blur(a, s):
    from scipy.ndimage import gaussian_filter
    m = np.isfinite(a).astype(float); v = np.where(np.isfinite(a), a, 0.0)
    return gaussian_filter(v, s) / np.maximum(gaussian_filter(m, s), 1e-6)


def measure(bun, wb):
    P = np.concatenate(bun); W = np.concatenate([np.full(len(b), w) for b, w in zip(bun, wb)])
    lo = P[:, :2].min(0) - 4; hi = P[:, :2].max(0) + 4
    nx, ny = (np.ceil((hi - lo) / CELL_MM)).astype(int) + 1
    ij = ((P[:, :2] - lo) / CELL_MM).astype(int)
    h = np.full((nx, ny), -np.inf); np.maximum.at(h, (ij[:, 0], ij[:, 1]), P[:, 2])
    lowz = np.full((nx, ny), np.inf); np.minimum.at(lowz, (ij[:, 0], ij[:, 1]), P[:, 2])
    foot = np.isfinite(h)
    from scipy.ndimage import binary_erosion, binary_fill_holes, maximum_filter
    foot = binary_fill_holes(foot)
    inner = binary_erosion(foot, iterations=int(round(RIM_MM / CELL_MM)))
    hh = np.where(np.isfinite(h), h, np.nan)
    hs = blur(hh, SMOOTH_MM / CELL_MM)
    rel = (hh - hs)[inner & np.isfinite(hh)]
    # outline by angle about the footprint's centroid
    xs, ys = np.nonzero(foot); cx, cy = xs.mean(), ys.mean()
    ang = np.arctan2(ys - cy, xs - cx); rad = np.hypot(xs - cx, ys - cy) * CELL_MM
    nb = 90; b = ((ang + np.pi) / (2 * np.pi) * nb).astype(int) % nb
    r = np.zeros(nb); np.maximum.at(r, b, rad)
    F = np.fft.rfft(r); F[4:] = 0; r3 = np.fft.irfft(F, nb)
    orr = (r - r3) / r.mean()
    # voids: 2 mm voxels between the lowest hair (or the head hair under it) and the outer surface
    zlo = np.nanmin(np.where(np.isfinite(lowz), lowz, np.nan))
    nz = int(np.ceil((np.nanmax(hh) - zlo) / CELL_MM)) + 1
    occ = np.zeros((nx, ny, nz), bool)
    k = ((P[:, 2] - zlo) / CELL_MM).astype(int); occ[ij[:, 0], ij[:, 1], k] = True
    env = np.zeros_like(occ)
    for i, j in zip(*np.nonzero(inner & np.isfinite(h))):
        k0 = int((lowz[i, j] - zlo) / CELL_MM); k1 = int((h[i, j] - zlo) / CELL_MM)
        env[i, j, k0:k1 + 1] = True
    voids = 1 - occ[env].mean()
    # flow of the outer hair: segment headings in x-y for segments within OUTER_MM of the surface
    segs, ws = [], []
    for c, w in zip(bun, wb):
        d = np.diff(c, axis=0); m = 0.5 * (c[1:] + c[:-1])
        q = ((m[:, :2] - lo) / CELL_MM).astype(int)
        top = m[:, 2] > h[q[:, 0], q[:, 1]] - OUTER_MM
        L = np.linalg.norm(d[:, :2], axis=1)
        top &= L > 0.3 * np.linalg.norm(d, axis=1)                # lies in the surface, not plunging
        segs.append(np.c_[m[top, :2], np.arctan2(d[top, 1], d[top, 0])]); ws.append(np.full(top.sum(), w))
    S = np.concatenate(segs); Ws = np.concatenate(ws)
    fq = ((S[:, :2] - lo) / FLOW_CELL_MM).astype(int); fx, fy = fq.max(0) + 1
    cz = np.zeros((fx, fy), complex); cw = np.zeros((fx, fy))
    np.add.at(cz, (fq[:, 0], fq[:, 1]), Ws * np.exp(2j * S[:, 2])); np.add.at(cw, (fq[:, 0], fq[:, 1]), Ws)
    ok = cw > 0
    R = np.abs(cz[ok]) / cw[ok]
    Rmean = float((R * cw[ok]).sum() / cw[ok].sum())
    mang = np.angle(cz) / 2
    turns = []
    for di, dj in ((1, 0), (0, 1)):
        a = ok[:-di or None, :-dj or None] & ok[di:, dj:]
        d = np.abs(np.angle(np.exp(2j * (mang[di:, dj:][a] - mang[:-di or None, :-dj or None][a])))) / 2
        turns.append(np.degrees(d))
    turns = np.concatenate(turns) / (FLOW_CELL_MM / 10.0)        # degrees per 10 mm
    # lobes
    hf = np.where(inner & np.isfinite(hh), hh, -1e9)
    pk = (hf == maximum_filter(hf, size=int(SMOOTH_MM / CELL_MM) * 2 + 1)) & inner & (hh - hs > LOBE_MM)
    rep = dict(footprint_mm=[round(float(r.max() * 2), 1)], depth_mm=round(float(np.nanmax(hh) - zlo), 1),
               relief_dent_p95_mm=round(float(-np.percentile(rel, 5)), 1), relief_bump_p95_mm=round(float(np.percentile(rel, 95)), 1),
               relief_rms_mm=round(float(np.sqrt((rel ** 2).mean())), 1),
               outline_scallop_p95_share=round(float(np.percentile(np.abs(orr), 95)), 3),
               voids_share=round(float(voids), 3),
               flow_coherence_R=round(Rmean, 3),
               flow_turn_deg_per_10mm_p50_p90=[round(float(v)) for v in np.percentile(turns, [50, 90])],
               lobes=int(pk.sum()))
    return rep, dict(lo=lo, h=hh, hs=hs, inner=inner, R=np.where(ok, np.abs(cz) / np.maximum(cw, 1e-9), np.nan),
                     mang=np.where(ok, mang, np.nan), r=r, r3=r3)


def head_flow(head, wh):
    """The same flow coherence on the head hair's outer layer, as the in-family control (it is combed taut)."""
    segs = []
    for c, w in zip(head, wh):
        c = c[-40:]
        d = np.diff(c, axis=0); m = 0.5 * (c[1:] + c[:-1])
        segs.append(np.c_[m[:, :2], np.arctan2(d[:, 1], d[:, 0]), np.full(len(m), w)])
    S = np.concatenate(segs)
    lo = S[:, :2].min(0); q = ((S[:, :2] - lo) / FLOW_CELL_MM).astype(int); fx, fy = q.max(0) + 1
    cz = np.zeros((fx, fy), complex); cw = np.zeros((fx, fy))
    np.add.at(cz, (q[:, 0], q[:, 1]), S[:, 3] * np.exp(2j * S[:, 2])); np.add.at(cw, (q[:, 0], q[:, 1]), S[:, 3])
    ok = cw > 0
    return round(float((np.abs(cz[ok])).sum() / cw[ok].sum()), 3)


def sheet(M, rep, out):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ext = None
    im = ax[0].imshow((M['h'] - M['hs']).T, origin='lower', cmap='RdBu_r', vmin=-10, vmax=10)
    ax[0].set_title('outer surface minus itself smoothed %d mm (mm)\ndents p95 %.1f, bumps p95 %.1f, lobes %d' %
                    (SMOOTH_MM, rep['relief_dent_p95_mm'], rep['relief_bump_p95_mm'], rep['lobes']), fontsize=9)
    plt.colorbar(im, ax=ax[0], fraction=0.04)
    im = ax[1].imshow(M['R'].T, origin='lower', cmap='viridis', vmin=0, vmax=1)
    ax[1].set_title('top hair: how parallel per 4 mm cell (1 = combed)\nmean R %.2f, turn p50/p90 %s deg per 10 mm' %
                    (rep['flow_coherence_R'], rep['flow_turn_deg_per_10mm_p50_p90']), fontsize=9)
    plt.colorbar(im, ax=ax[1], fraction=0.04)
    a = np.linspace(-np.pi, np.pi, len(M['r']), endpoint=False)
    ax[2].plot(np.degrees(a), M['r'], label='outline radius'); ax[2].plot(np.degrees(a), M['r3'], label='its oval (3 harmonics)')
    ax[2].set_title('outline by angle round the axis, mm; scallop p95 %.3f of the radius\nvoids between skin and surface %.1f%%' %
                    (rep['outline_scallop_p95_share'], 100 * rep['voids_share']), fontsize=9)
    ax[2].legend(fontsize=8)
    for x in ax[:2]:
        x.set_xticks([]); x.set_yticks([]); x.set_xlabel('seen down the axis from behind (2 mm cells)', fontsize=8)
    plt.tight_layout(); plt.savefig(out, dpi=90)


def main():
    a = sys.argv[1:]
    Z = np.load(a[0], allow_pickle=True); G = np.load(a[1], allow_pickle=True)
    bun, head, wb, wh = split(Z['paths'], Z['group'], Z['hairs'], G)
    rep, M = measure(bun, wb)
    rep['head_flow_coherence_R'] = head_flow(head, wh)
    json.dump(rep, open(a[2], 'w'), indent=1)
    print(json.dumps(rep))
    if '--png' in a:
        sheet(M, rep, a[a.index('--png') + 1])


if __name__ == '__main__':
    main()
