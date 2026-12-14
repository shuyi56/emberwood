"""Depth shade for a strand groom: how deep each strand point lies under the hair above it, as a darkening the Face
Creator's strand shader multiplies in (hair-fidelity.js, strands.ao with look.depth_dark).

    import hair_depth as HDp
    shade, rep = HDp.shade(P, counts, out, hairs_per_strand)      # P: (n, 3) points in head heights, out: unit (n, 3)
    python3 tools/hair/hair_depth.py ASSET.json OUT.json           # re-shade a written asset (seconds)

John 2026-12-01 "shade the inner layers now", on a top-down shot of the crown: the strands under the top layer were
as bright as the top, so the layers read as flat lit stripes with dark gaps, not as depth. Why: the baked light
(hair_light.py) is smoothed over a 4 mm voxel grid (wavy_flow.LIGHT_SMOOTH), which is coarser than the gap between the
top layer and the hair just under it (a few hair-widths to a few mm on the head), so a covered strand got its lit
neighbour's light; and the shader drops strands.ao whenever the baked light is there.
What is done: light into hair falls off with the number of hairs it crosses, T = exp(-sigma n) (the deep opacity /
deep shadow map model, Lokovic & Veach 2000, Kim & Neumann 2001; Yuksel & Keyser 2008). n here is the hair counted in
small probes straight out from each point (PROBE_R at PROBE_STEPS), the strands' own points, times the hairs each strand
stands for, so it is resolved per point and not per voxel. sigma is set so the median covered point sits at
DEPTH_MID (STYLE); the darkest is DEPTH_MIN, so no inner hair goes black (light in hair past the first layers is
scattered many times, Zinke et al. 2008). Smoothed along each strand only (SMOOTH_MM), never across strands, which is
what keeps the top layer apart from the one under it.
"""
import base64
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

HH_MM = 219.0
PROBE_R = 2.0 / HH_MM                    # STYLE: the probe's radius (a covering strand within this reads as over it)
PROBE_STEPS = tuple(d / HH_MM for d in (2.5, 5.0, 8.0))   # STYLE: probes straight out (from past the strand's own width)
DEPTH_MID = 0.62                         # STYLE: the shade at the median covered point
DEPTH_MIN = 0.38                         # STYLE: the deepest point
SMOOTH_MM = 8.0                          # STYLE: gaussian sigma along each strand


def shade(P, counts, out, hairs_per_strand=1.0):
    tree = cKDTree(P)
    n = sum(tree.query_ball_point(P + out * d, PROBE_R, return_length=True) for d in PROBE_STEPS).astype(float)
    n *= hairs_per_strand
    # smooth along each strand (by index; points are evenly spaced)
    step = np.median(np.linalg.norm(np.diff(P[:200], axis=0), axis=1)) * HH_MM
    sig = max(SMOOTH_MM / max(step, 1e-3), 0.5)
    k = np.arange(-int(3 * sig), int(3 * sig) + 1); w = np.exp(-0.5 * (k / sig) ** 2)
    sm = np.empty_like(n); s0 = 0
    for c in counts:
        x = n[s0:s0 + c]
        num = np.convolve(x, w, 'same'); den = np.convolve(np.ones(c), w, 'same')
        sm[s0:s0 + c] = num / den; s0 += c
    cov = sm[sm > 0.5 * hairs_per_strand]
    med = float(np.median(cov)) if len(cov) else 1.0
    sigma = -np.log(DEPTH_MID) / med
    out_shade = np.clip(np.exp(-sigma * sm), DEPTH_MIN, 1.0)
    rep = dict(covered_share=round(float(len(cov) / len(sm)), 3), hairs_over_median=round(med, 1),
               shade_median=round(float(np.median(out_shade)), 2), shade_p10=round(float(np.percentile(out_shade, 10)), 2))
    return out_shade, rep


def shade_beer(P, counts, out, hairs_per_strand=1.0, hair_mm=0.07, r_mm=0.75, far_mm=8.0, smooth_mm=2.0,
               floor=DEPTH_MIN, a_f=None):
    """Depth shade from the hair's own optical depth (Beer-Lambert), not calibrated to a median.

    John 2026-12-13, "how do you give depth proper information so [the roots] don't look flat": on the low pony the
    shade() above was 0.91 at a front root and still 0.91 20 mm along it. Its probes start 2.5 mm out with a 2 mm radius
    and it smooths 8 mm along the strand, against a front layer 0.9-2.2 mm thick: the hair just over a root was never
    told apart from the root. Here the light reaching a point is T = exp(-tau), tau the hair's projected width per area
    over it along `out` (the deep opacity / deep shadow model, Lokovic & Veach 2000; Yuksel & Keyser 2008: extinction
    = hair length per volume x hair width). Spheres of r_mm every 2 r_mm out to far_mm, the first touching the point,
    count the hair in each slab: sigma = count x point spacing x width / sphere volume, tau = sum of sigma x slab depth.
    The width is the real hair's, hair_mm (Robbins: 50-100 um) x the hairs each strand stands for. Smoothed along the
    strand by smooth_mm only. floor: the light that many scatterings still bring into deep hair (Zinke et al. 2008).
    a_f: the share of the light a hair passes on forward (dual scattering, Zinke et al. 2008: T_f = d_f a_f^n over n
    hairs crossed). tau is the expected number of hairs crossed, so the light left is a_f^tau = exp(-tau ln(1/a_f)).
    None: every hair crossed blocks it (pure opacity). On the low pony's tail (24 hairs per mm^2) pure opacity left the
    whole bundle at the floor but its outer 10% (John 2026-12-13, "what depth information is missing here").
    """
    tree = cKDTree(P)
    step = float(np.median(np.linalg.norm(np.diff(P[:2000], axis=0), axis=1)))
    r = r_mm / HH_MM
    vol = 4.0 / 3.0 * np.pi * r ** 3
    w = hair_mm / HH_MM * hairs_per_strand
    tau = np.zeros(len(P))
    for d in np.arange(r, far_mm / HH_MM, 2 * r):
        cnt = tree.query_ball_point(P + out * (d + 0.5 * r), r, return_length=True).astype(float)
        tau += cnt * step * w / vol * (2 * r)
    sig = max(smooth_mm / max(step * HH_MM, 1e-3), 0.3)
    k = np.arange(-int(np.ceil(3 * sig)), int(np.ceil(3 * sig)) + 1); wk = np.exp(-0.5 * (k / sig) ** 2)
    sm = np.empty_like(tau); s0 = 0
    for c in counts:
        x = tau[s0:s0 + c]
        sm[s0:s0 + c] = np.convolve(x, wk, 'same') / np.convolve(np.ones(c), wk, 'same'); s0 += c
    k_hair = 1.0 if a_f is None else float(np.log(1.0 / a_f))
    out_shade = np.clip(np.exp(-k_hair * sm), floor, 1.0)
    rep = dict(method='beer', a_f=a_f, tau_median=round(float(np.median(sm)), 2), tau_p90=round(float(np.percentile(sm, 90)), 2),
               shade_median=round(float(np.median(out_shade)), 2), shade_p10=round(float(np.percentile(out_shade, 10)), 2))
    return out_shade, rep


def out_from_head(P, cap):
    """Straight out of the hair mass: from the skull's centre on the head, from the vertical axis below it (as
    wavy_flow's strand AO)."""
    c = cap.mean(0) - np.array([0, 0, 0.15])
    o = P - np.where(P[:, 2:3] < c[2], np.array([c[0], c[1], 0]) + np.array([0, 0, 1]) * P[:, 2:3], c)
    return o / np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-6)


def _dec(s, dt):
    return np.frombuffer(base64.b64decode(s), dt)


def main():
    src, dst = sys.argv[1:3]
    a = json.load(open(src)); S = a['strands']
    counts = _dec(S['counts'], '<u2').astype(int)
    P = _dec(S['pos'], '<i2').reshape(-1, 3).astype(float) * S['q']
    out = out_from_head(P, _dec(a['cap']['pos'], '<f4').reshape(-1, 3))
    sh, rep = shade(P, counts, out, S.get('hairs_per_strand', 1.0))
    S['ao'] = base64.b64encode(np.round(sh * 255).astype('u1').tobytes()).decode()
    a['look']['depth_dark'] = True
    json.dump(a, open(dst, 'w'), separators=(',', ':'))
    print(json.dumps(rep))


if __name__ == '__main__':
    main()
