"""The Blender groom of the messy low bun, as strands the face creator draws (tools/face-creator/apply-messy-low-bun.py).

The creator draws hair as a cap (its shell, which stands for the rooted inner layer) and clumps of strands over it
(hairClump: a few flat tubes round a centre line). It cannot draw 56,000 hairs, so this takes a share of the groom's
own final strands, after every fix made to them in Blender (fit to the Warden's head, bun settled, wisps brushed onto
the neck, kinks relaxed, strands over the eyes taken out): each kept strand stands for the ones round it and is drawn
as a clump as wide as their spacing. Coverage is kept, not density: the share per layer is set so the clumps of a
layer, at their width, cover the area its hairs cover in Blender (CLUMP_LAYERS deep).

usage: python3 creator_strands.py GUIDES.npz OUT.js
  GUIDES.npz: blender/hair/updo/guides.py's output (metres, our hair frame: x across, y back, z up from the chin)
  OUT.js: sets window.__UPDO_REF = { cap, bun, free: [[strand, half-width], ...] (strands as base64 Int16 x,y,z in
          1e-4 head heights, resampled every STEP_MM), bunCentre, bunRadius } for the creator
"""
import base64
import json
import sys

import numpy as np

M_PER_HH = 0.219
HH_MM = 219.0
STEP_MM = 4.0            # the creator's clump paths: a point every 4 mm (its own locks use 2-5 mm)
CLUMP_LAYERS = 2.0       # each layer's clumps cover its area this many deep (the cap shows through the gaps between them)
# the clump's half-width and how many strands it holds, per layer: the outer layer's combed sections are 3 mm bands of
# the reference's cards (2.5 mm guide spacing, refguides card_guides), the bun's wraps the same; the loose wisps are a
# few hairs each (the cards' wisp ridges, 1.2 mm reach)
LAYERS = dict(cap=dict(half_mm=1.6, strands=3, keep=None), bun=dict(half_mm=1.8, strands=3, keep=None), free=dict(half_mm=0.5, strands=1, keep=1.0))


def resample(g, step):
    g = g[np.isfinite(g[:, 0])]
    if len(g) < 2:
        return None
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
    if s[-1] < 2 * step:
        return None
    n = int(np.ceil(s[-1] / step)) + 1
    ss = np.linspace(0, s[-1], n)
    return np.c_[[np.interp(ss, s, g[:, j]) for j in range(3)]].T


def area_mm2(S):
    """the skin area a strand set covers: 3 mm cells touched by any point (a projection onto the head's own surface
    would need the head; a cell count in 3D is enough to set the share)"""
    P = S.reshape(-1, 3); P = P[np.isfinite(P[:, 0])] / M_PER_HH * HH_MM
    return len(np.unique(np.floor(P / 3.0).astype(np.int64), axis=0)) * 9.0


def main():
    G = np.load(sys.argv[1]); out = {}; rep = {}
    rng = np.random.default_rng(7)
    for k, L in LAYERS.items():
        S = G[k]
        lens = np.array([np.nansum(np.linalg.norm(np.diff(g, axis=0), axis=1)) for g in S]) / M_PER_HH * HH_MM
        if L['keep'] is None:
            # the share whose clumps (2 x half-width wide, along their length) cover the layer's area CLUMP_LAYERS deep
            need = CLUMP_LAYERS * area_mm2(S) / (2 * L['half_mm'] * max(lens.mean(), 1e-6))
            keep = min(1.0, need / len(S))
        else:
            keep = L['keep']
        idx = np.flatnonzero(rng.random(len(S)) < keep)
        strands = []
        for i in idx:
            g = resample(S[i] / M_PER_HH, STEP_MM / HH_MM)
            if g is None:
                continue
            q = np.clip(np.round(g * 1e4), -32767, 32767).astype('<i2')
            strands.append([base64.b64encode(q.tobytes()).decode(), round(L['half_mm'] / HH_MM, 5)])
        out[k] = strands; rep[k] = dict(of=int(len(S)), kept=len(strands), share=round(float(keep), 4), strands_per_clump=L['strands'])
    out['strandsPerClump'] = {k: L['strands'] for k, L in LAYERS.items()}
    out['bunCentre'] = [round(float(v) / M_PER_HH, 5) for v in G['bun_centre']]
    out['bunRadius'] = round(float(G['bun_radius']) / M_PER_HH, 5)
    with open(sys.argv[2], 'w') as f:
        f.write('// made by tools/hair/updo3d/creator_strands.py from %s\nwindow.__UPDO_REF = ' % sys.argv[1].split('/')[-1])
        json.dump(out, f, separators=(',', ':')); f.write(';\n')
    print(json.dumps(rep))


if __name__ == '__main__':
    main()
