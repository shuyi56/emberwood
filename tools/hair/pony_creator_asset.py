"""The low ponytail as the Face Creator's hair fidelity mode loads it (tools/face-creator/apply-hair-fidelity.py), so
the Blender pony can be seen on the creator's own face, lit by the creator.

    python3 tools/hair/pony_creator_asset.py HAIR.npz TIE.npz CAP_ASSET.json OUT.json [--hairs-per-strand 5]

HAIR.npz: the pony's final curves (pony_wisps_fan.py output: P in head heights, n points per curve, the creator's
          hair frame: x across, y back, z up from the chin, which is the frame rq_hair_export.cjs writes).
TIE.npz:  pony_tie.py's output (helix C, cord radius, centre c, axis ax).
CAP_ASSET.json: an asset whose scalp cap is reused (the cap lies on the same creator skull; the pony has no cards yet,
          so it has no cards.py scalp-cap.obj of its own). Its `look` is reused too, without the dye.

Strands only (lods empty): the page draws them as its strand ribbons. Each curve is resampled to a point every
STEP_MM (the creator's own locks use 2 to 5 mm). The strands' occlusion is creator_asset.py's (Scheuermann 2004
per-vertex AO, the same probe radius, steps and mid/min amounts), so the pony shades as the other grooms do.
"""
import base64
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import creator_asset as CA

HH_MM = 219.0
STEP_MM = 3.0            # DRAFT: point spacing along a strand (the creator's locks: 2 to 5 mm)
CORD_MM = 4.0            # the tie: 4 mm elastic (MODANU listing, docs/hair/low-ponytail.md)


def b64(a, dt):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dt).tobytes()).decode('ascii')


def resample(p, step):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    k = max(int(np.ceil(s[-1] / step)) + 1, 4)
    ss = np.linspace(0, s[-1], k)
    return np.c_[[np.interp(ss, s, p[:, j]) for j in range(3)]].T


def main():
    a = sys.argv[1:]
    hair, tie, capsrc, out = a[:4]
    hps = float(a[a.index('--hairs-per-strand') + 1]) if '--hairs-per-strand' in a else 5.0
    H = np.load(hair); P0, n = H['P'], H['n']; o = np.r_[0, np.cumsum(n)]
    keep = [resample(P0[o[i]:o[i + 1]], STEP_MM / HH_MM) for i in range(len(n))]
    counts = np.array([len(p) for p in keep]); P = np.concatenate(keep)
    q = 2.5 / 32767
    rep = {'lods': [], 'guides': 0}
    rep['strands'] = dict(n=int(len(keep)), counts=b64(counts, '<u2'), pos=b64(np.round(P / q), '<i2'), q=q,
                          hairs_per_strand=hps)
    # occlusion: creator_asset.py's probe, outward from the skull's centre, level from the neck's axis below it
    src = json.load(open(capsrc))
    V = np.frombuffer(base64.b64decode(src['cap']['pos']), '<f4').reshape(-1, 3)
    centre = V.mean(0) - np.array([0, 0, 0.15])
    tree = cKDTree(P[::2])
    outS = P - np.where(P[:, 2:3] < centre[2], np.array([centre[0], centre[1], 0]) + np.array([0, 0, 1]) * P[:, 2:3], centre)
    outS /= np.maximum(np.linalg.norm(outS, axis=1, keepdims=True), 1e-6)
    cs = sum(tree.query_ball_point(P + outS * d, CA.AO_R, return_length=True, workers=2) for d in CA.AO_STEPS)   # (counts only: the lists ran out of memory)
    sao = np.clip(np.exp(-cs / (np.median(cs) / -np.log(CA.SAO_MID))), CA.SAO_MIN, 1.0)
    rep['strands']['ao'] = b64(np.round(sao * 255), 'u1')
    # tone ids: each strand's lock by its root on a 12 mm grid (the page tones whole locks and clumps a little apart)
    roots = np.array([p[0] for p in keep]) * HH_MM
    hsh = lambda v: ((v.astype(np.int64) * 2654435761 + 12345) >> 7) % 251
    cell = np.floor(roots / 12.0).astype(np.int64); lk = cell[:, 0] * 1000003 + cell[:, 1] * 1009 + cell[:, 2]
    rep['strands']['ids'] = b64(np.stack([hsh(lk), hsh(np.arange(len(keep)))], 1), 'u1')
    rep['cap'] = src['cap']
    rep['look'] = {k: v for k, v in (src.get('look') or {}).items() if k != 'dye'}
    T = np.load(tie); ax = T['ax'] / np.linalg.norm(T['ax'])
    d = T['C'] - T['c']; d -= (d @ ax)[:, None] * ax
    r_hair = float(np.linalg.norm(d, axis=1).mean()) - 0.5 * CORD_MM / HH_MM      # the helix runs on the cord's centre
    rep['tie'] = dict(c=[float(x) for x in T['c']], t=[float(x) for x in ax], r=r_hair, fit='hair')
    rep['source'] = dict(hair=os.path.abspath(hair), tie=os.path.abspath(tie), cap=os.path.abspath(capsrc))
    json.dump(rep, open(out, 'w'))
    print(out, os.path.getsize(out) // 1024, 'KB', len(keep), 'strands', '%d points' % len(P),
          'ao mean %.2f' % sao.mean(), 'tie r %.1f mm' % (r_hair * HH_MM))


if __name__ == '__main__':
    main()
