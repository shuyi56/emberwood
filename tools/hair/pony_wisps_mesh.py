"""Wisps laid along the mesh's own lines (John 2026-12-13, "shape them like outer lines of contours of the white", two
lines drawn on the back view: in along the neck, then out below the tie). Each released wisp (pony_wisps.py's
selection) follows the head-and-body mesh meridian nearest its root: the head mesh's column (crown to neck pole) carried
on by the body mesh's column below the seam (the white lines, round 10). Its offset from that line at the root fades
out over FADE (so it starts at its root and then lies along the line), it is held 1.5 mm off the skin (the hang's
clearance), and it is cut at CUT_Z, where John's drawn lines end (about 0.2 HH below the tie, z -0.08 HH).

    python3 tools/hair/pony_wisps_mesh.py SETTLED WISPS.npy OUT [--cut-z -0.08] [--fade 0.05] [--curl S]

--curl S: John 2026-12-13, "merge these two waves": the curled wisps and the mesh-line wisps as one, the 3A curl
(x S) wound round the mesh-line path, its coil kept on the outside of the skin.
"""
import glob, gzip, json, os, pickle, sys
import os
import numpy as np
from scipy import ndimage as ndi
MM = 1 / 219; SEG = 2.5 * MM
D0 = '/mnt/project-files/hair-rebuild/curtain-bangs/'


def meridians():
    H = np.array(json.load(gzip.open(D0 + 'headmesh.json.gz'))['parts'][0]['p'], float).reshape(-1, 3)[:282 * 300].reshape(282, 300, 3)
    B = (np.load(os.environ.get('PONY_BODY', '/mnt/project-files/mannequin/body.npz'))['body_v'] / 0.219).reshape(-1, 192, 3)   # the one mannequin (PR #123; the curtain-bangs copy is gone)
    out = {}
    for c in list(range(0, 80)) + list(range(220, 300)):
        hl = H[1:, c][::-1]                                         # crown down to the neck pole
        st = np.linalg.norm(np.diff(hl, axis=0), axis=1); bad = np.where(st > 0.03)[0]
        if len(bad):                                                # the jumps found in round 10: keep the longest clean run
            e = np.r_[-1, bad, len(hl) - 1]; j = int(np.argmax(np.diff(e))); hl = hl[e[j] + 1:e[j + 1] + 1]
        bl = B[:, int(round(c * 192 / 300)) % 192]; bl = bl[bl[:, 2] < hl[-1, 2]]
        out[c] = np.vstack([hl, bl])
    return out


def resample(p, seg):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.arange(0, s[-1] + 1e-9, seg)
    return np.c_[[np.interp(t, s, p[:, k]) for k in range(3)]].T


def main():
    a = sys.argv[1:]
    cut_z = float(a[a.index('--cut-z') + 1]) if '--cut-z' in a else -0.08
    fade = float(a[a.index('--fade') + 1]) if '--fade' in a else 0.05
    curl = float(a[a.index('--curl') + 1]) if '--curl' in a else 0.0
    S = np.load(a[0]); X = S['X']; n = S['n']; o = np.r_[0, np.cumsum(n)]; m = np.load(a[1]); out = a[2]
    os.makedirs(out, exist_ok=True)
    sdf = pickle.load(open(glob.glob('/tmp/lp/ph-cache/bodysdf*')[0], 'rb'))
    d = sdf['d']; lo = np.array(sdf['lo']); vx = sdf['voxel']; g = np.gradient(d, vx)
    def at(F, P):
        idx = ((P - lo) / vx).T
        return ndi.map_coordinates(F, idx, order=1, mode='nearest')
    Mr = meridians()
    parts = []; nout = n.copy(); rep = []
    for i in range(len(n)):
        if not m[i]:
            parts.append(X[o[i]:o[i + 1]]); continue
        r = X[o[i]]
        best = None
        for c, L in Mr.items():
            if np.sign(L[len(L) // 2, 0]) != np.sign(r[0]) or L[:, 2].min() > cut_z or L[:, 2].max() < r[2]:
                continue
            k = np.argmin(np.abs(L[:, 2] - r[2])); dd = np.linalg.norm(L[k, :2] - r[:2])
            if best is None or dd < best[0]:
                best = (dd, c, k)
        _, c, k = best; L = Mr[c][best[2]:]
        L = L[L[:, 2] >= cut_z]
        off = r - L[0]
        t = (r[2] - L[:, 2]) / fade
        P = L + off[None] * np.exp(-t)[:, None]
        if curl > 0:                                                # the curl (pony_hang's 3A: 9 mm, 45 mm pitch) wound round
            P = resample(P, SEG / 4)                                # the mesh-line path, ramped in over 20 to 60 mm
            T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
            nrm = np.stack([at(g[k_], P) for k_ in range(3)], 1); nrm /= np.linalg.norm(nrm, axis=1)[:, None] + 1e-12
            nrm = nrm - (nrm * T).sum(1)[:, None] * T; nrm /= np.linalg.norm(nrm, axis=1)[:, None] + 1e-12
            b2 = np.cross(T, nrm)
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            rr = 9 * curl * MM * np.clip((arc - 20 * MM) / (40 * MM), 0, 1)
            ph = 2 * np.pi * arc / (45 * MM) + np.arctan2(r[1], r[0])
            P = P + rr[:, None] * (np.cos(ph)[:, None] * b2 + np.sin(ph)[:, None] * nrm) + rr[:, None] * nrm   # the coil sits on the skin side out
        for _ in range(6):                                          # held 1.5 mm off the skin
            dv = at(d, P); gr = np.stack([at(g[k_], P) for k_ in range(3)], 1)
            gr /= np.linalg.norm(gr, axis=1)[:, None] + 1e-12
            push = np.maximum(1.5 * MM - dv, 0); push[0] = 0
            P = P + gr * push[:, None]
        q = resample(P, SEG); parts.append(q); nout[i] = len(q)
        rep.append(dict(guide=int(i), column=int(c), length_mm=round(float((len(q) - 1) * 2.5), 1), root_off_mm=round(float(np.linalg.norm(off) / MM), 1)))
    np.savez_compressed(os.path.join(out, 'settled.npz'), X=np.concatenate(parts), X0=np.concatenate(parts), n=nout)
    json.dump(rep, open(os.path.join(out, 'wisps.json'), 'w'), indent=1); print(json.dumps(rep))


if __name__ == '__main__':
    main()
