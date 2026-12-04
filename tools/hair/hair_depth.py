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
