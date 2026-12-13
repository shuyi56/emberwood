#!/usr/bin/env python3
"""The new head's own blend shapes for the Face Creator (John 2026-12-13, on the card: "Switch to blend shapes now").

Input: the head thread's shapes.npz (blender/face/blend_shapes.py): V0, the cleaned wrap (52,896 points, Blender mm),
its triangles, and per slider the sampled values with each sample's delta, piecewise linear between samples and zero
at the Warden's value; b2page.npz, the similarity from Blender mm to the page (s, R, mb, mw); limits.md, each slider's
range that stays free of flips and folds on the new mesh (the page clamps to it). Every point is also tied to the old
head's built surface (newtopo_map.bind) for the per-vertex layers the skin shader reads (uv, pores, light bake, hair
shade, blush masks, lid margins); only the shape comes from the blend shapes.

Deltas are kept where a slider moves a point more than 0.01 mm, as int16 at the slider's own step, then gzipped
(the page inflates them with DecompressionStream). Sliders whose samples never moved the skin (nostrils, sockets,
open and the eye-shape sliders: the head thread's sweep, 2026-12-13) carry no shape.

    python3 newtopo_shapes.py SHAPES.npz B2PAGE.npz LIMITS.md OLD_HEAD.json OUT.json
"""
import base64, gzip, hashlib, json, os, re, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from newtopo_map import bind

MM_PER_UNIT = 219.0 / 8.6


def main(shapes, b2p, limits, old, out):
    d = np.load(shapes, allow_pickle=True); b = np.load(b2p)
    s, R, mb, mw = float(b['s']), b['R'], b['mb'], b['mw']
    V = s * (d['V0'] - mb) @ R + mw
    o = json.load(open(old)); P = np.array(o['position'], float).reshape(-1, 3); I = np.array(o['index']).reshape(-1, 3)
    used = np.unique(I); dd, _ = cKDTree(P[used]).query(V)
    print('V0 against the old Warden: median %.2f mm, p99 %.2f mm' % (np.median(dd) * MM_PER_UNIT, np.percentile(dd, 99) * MM_PER_UNIT))
    F, W, _ = bind(V, P, I)
    lim = {}
    for line in open(limits):
        m = re.match(r'\|\s*(\w+)\s*\|\s*([-\d.]+) to ([-\d.]+)\s*\|\s*([-\d.]+) to ([-\d.]+)\s*\|', line)
        if m: lim[m.group(1)] = [float(m.group(4)), float(m.group(5))]
    raw = bytearray(); S = []
    for k in d['keys']:
        D = d['D_' + k]; vals = d['vals_' + k]
        if D.size == 0: continue
        D = (D * s) @ R; mag = np.abs(D).max(axis=(0, 2)); idx = np.where(mag * MM_PER_UNIT > 0.01)[0]
        if not len(idx): print('%-11s no shape' % k); continue
        q = np.abs(D[:, idx]).max() / 32000.0; Dq = np.round(D[:, idx] / q).astype('<i2')
        S.append(dict(k=k, vals=[float(v) for v in vals], lim=lim.get(k), n=int(len(idx)), q=q, off=len(raw)))
        raw += idx.astype('<u2').tobytes(); raw += Dq.tobytes()      # (samples x points x 3)
        print('%-11s %6d points, max %.2f mm, limits %s' % (k, len(idx), np.abs(D).max() * MM_PER_UNIT, lim.get(k)))
    Q = d['Q']; T = np.r_[Q[:, [0, 1, 2]], Q[:, [0, 2, 3]], d['Tr'].reshape(-1, 3)]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])].astype('<u4')
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    J = dict(n=len(V), oldTris=len(I), v0=b64(V.astype('<f4')), f=b64(F.astype('<u4')), w=b64(W.astype('<f4')), index=b64(T),
             shapes=S, deltas=base64.b64encode(gzip.compress(bytes(raw), 9)).decode())
    J['key'] = hashlib.sha1(json.dumps([J['v0'][:4096], J['deltas'][:4096], S]).encode()).hexdigest()[:12]
    json.dump(J, open(out, 'w')); print('wrote %s %d KB (deltas %d KB raw, %d KB gzipped), %d points, %d triangles' % (out, os.path.getsize(out) // 1024, len(raw) // 1024, len(J['deltas']) * 3 // 4 // 1024, len(V), len(T)))


if __name__ == '__main__':
    main(*sys.argv[1:6])
