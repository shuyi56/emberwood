#!/usr/bin/env python3
"""The new head topology in the Face Creator (John 2026-12-13: "Add the new mesh to face creator").

The head thread's wrap (blender/face/wrap_head.py: the MakeHuman base head, CC0, wrapped onto the Blender head by
optimal-step non-rigid ICP, Amberg et al. 2007) is fitted into the creator's frame by a similarity ICP (Umeyama 1991)
against the creator's built Warden, the face the Blender head was made from. Every new point is then tied to the old
head's surface: the closest old triangle, its barycentric weights and the offset from that surface point (the wrap
sits within 0.9 mm of the old skin). The page rebuilds each new point from the old head as the sliders move it, so
every slider, the paint, the light bake and every per-vertex layer carry over with no blend shapes; the head thread's
blend shapes replace this when they land.

    python3 newtopo_map.py WRAP.npz OLD_HEAD.json OUT.json   (its bind() is also used by newtopo_shapes.py, which the page now uses)
WRAP.npz: wrap_head.py's subdivided.npz (V mm, Q quads). OLD_HEAD.json: the page's Warden head geometry
(position and index), dumped with tools/gauges/face/head_dump.cjs.
"""
import base64, hashlib, json, os, sys
import numpy as np
from scipy.spatial import cKDTree

HH, MM_PER_HH = 8.6, 219.0


def umeyama(A, B):
    ma, mb = A.mean(0), B.mean(0); A0, B0 = A - ma, B - mb
    U, S, Wt = np.linalg.svd(B0.T @ A0 / len(A)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Wt))
    R = U @ D @ Wt; s = (S * np.diag(D)).sum() / (A0 ** 2).sum() * len(A); return s, R, mb - s * R @ ma


def fit(V, P):
    """similarity ICP from the unposed scale (8.6/219 page units per mm), trimmed at the 80th percentile"""
    tr = cKDTree(P); best = None
    for pitch in (-6, 0, 6):
        a = np.radians(pitch); R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        X = (V @ R.T) * HH / MM_PER_HH; X += P.mean(0) - X.mean(0)
        for _ in range(40):
            dd, ii = tr.query(X); m = dd < np.percentile(dd, 80); s, R2, t = umeyama(X[m], P[ii[m]]); X = s * X @ R2.T + t
        dd, _ = tr.query(X)
        if best is None or np.median(dd) < best[0]: best = (np.median(dd), X)
    print('fit: median gap %.2f mm' % (best[0] * MM_PER_HH / HH)); return best[1]


def closest(p, a, b, c):
    ab, ac, ap = b - a, c - a, p - a
    d00 = (ab * ab).sum(-1); d01 = (ab * ac).sum(-1); d11 = (ac * ac).sum(-1); d20 = (ap * ab).sum(-1); d21 = (ap * ac).sum(-1)
    den = d00 * d11 - d01 * d01 + 1e-30; v = (d11 * d20 - d01 * d21) / den; w = (d00 * d21 - d01 * d20) / den
    v = np.clip(v, 0, 1); w = np.clip(w, 0, 1); s = v + w; m = s > 1; v[m] /= s[m]; w[m] /= s[m]
    q = a + v[..., None] * ab + w[..., None] * ac; return v, w, ((q - p) ** 2).sum(-1)


def bind(X, P, I):
    nv = len(P); cnt = np.bincount(I.ravel(), minlength=nv); adj = -np.ones((nv, cnt.max()), int); fill = np.zeros(nv, int)
    for f, tri in enumerate(I):
        for v in tri: adj[v, fill[v]] = f; fill[v] += 1
    used = np.where(cnt > 0)[0]; _, nn = cKDTree(P[used]).query(X, k=6); nn = used[nn]; cand = adj[nn].reshape(len(X), -1)
    F = np.zeros(len(X), int); W = np.zeros((len(X), 2)); D2 = np.zeros(len(X))
    for s0 in range(0, len(X), 3000):
        sl = slice(s0, s0 + 3000); c = cand[sl]; ok = c >= 0; f = np.where(ok, c, 0); t = I[f]
        v, w, d = closest(X[sl][:, None], P[t[..., 0]], P[t[..., 1]], P[t[..., 2]]); d[~ok] = 1e30
        j = d.argmin(1); r = np.arange(len(j)); F[sl] = f[r, j]; W[sl] = np.c_[v[r, j], w[r, j]]; D2[sl] = d[r, j]
    bad = D2 > 1e20; print('bound: %d points with no triangle near, tied to their nearest old point; %d old points in no triangle' % (bad.sum(), (cnt == 0).sum()))
    if bad.any():
        used = np.where(cnt > 0)[0]; _, k = cKDTree(P[used]).query(X[bad]); nv1 = used[k]; F[bad] = adj[nv1, 0]; W[bad] = 0
        t = I[F[bad]]; W[bad, 0] = (t[:, 1] == nv1); W[bad, 1] = (t[:, 2] == nv1)
    t = I[F]; S = P[t[:, 0]] * (1 - W.sum(1))[:, None] + P[t[:, 1]] * W[:, :1] + P[t[:, 2]] * W[:, 1:]
    off = X - S; print('offset from the old surface mm: median %.2f p99 %.2f max %.2f' % tuple(np.percentile(np.linalg.norm(off, axis=1), [50, 99, 100]) * MM_PER_HH / HH))
    return F, W, off


def main(wrap, old, out):
    d = np.load(wrap); V = d['V'].astype(float); Q = d['Q']
    o = json.load(open(old)); P = np.array(o['position'], float).reshape(-1, 3); I = np.array(o['index']).reshape(-1, 3)
    X = fit(V, P); F, W, off = bind(X, P, I)
    T = np.r_[Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    J = dict(n=len(X), oldN=len(P), oldTris=len(I), f=b64(F.astype('<u4')), w=b64(W.astype('<f4')), d=b64(off.astype('<f4')),
             index=b64(T.astype('<u4')), source=os.path.basename(wrap))
    J['key'] = hashlib.sha1((J['f'] + J['w'] + J['d'] + J['index']).encode()).hexdigest()[:12]
    json.dump(J, open(out, 'w')); print('wrote', out, os.path.getsize(out) // 1024, 'KB', len(X), 'points', len(T), 'triangles', J['key'])


if __name__ == '__main__':
    main(*sys.argv[1:4])
