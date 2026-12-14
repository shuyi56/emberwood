"""Standard tie, step 1 (John 2026-12-14: "create a new standard tie based on this tail without any of the cuts or
trims"): every guide into this thread's tail and tie. The 152 guides left down for the bangs (groups 1, 2, 4, 5, 6, 7:
fringe, bridge and the long framing locks) are pulled back to the tie the way a stylist brushes a section into an
existing ponytail: each follows the pulled-back guide nearest its root on its own side (behind or level with it, not
nearer the midline), its own root kept and the offset to that guide's path faded out over BLEND_MERGE_MM (45 mm,
low_pony_bangs, after Iben et al. 2019's guide blending), quintic ease. Its length is the guide it follows, so nothing is
cut: the chin cut, the ear cut and the fringe's cuts are gone with the bangs. Then kept out of the skin.

    python3 pullback_all.py BLENDER_DIR OUT_DIR
BLENDER_DIR: an lpb render folder (guides.npz, groups.npy, lines.npz hold, tie.npz, density.npz, sdf.pkl).
OUT_DIR gets the same files with every group 0 and no part.npz (no part between bangs and the pulled-back hair).
"""
import os, sys, shutil, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import low_pony_bangs as B
MM = B.MM
def main():
    src, out = sys.argv[1:3]
    G = np.load(os.path.join(src, 'guides.npz')); X = G['X'].astype(float); n = G['n']; st = np.r_[0, np.cumsum(n)]
    g = np.load(os.path.join(src, 'groups.npy')); hold = np.load(os.path.join(src, 'lines.npz'))['hold'].copy()
    lines = [X[st[i]:st[i+1]].copy() for i in range(len(n))]
    g0 = np.where(g == 0)[0]; r0 = X[st[g0]]; fr = np.where(g > 0)[0]
    arc = lambda L: np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
    MERGE = B.BLEND_MERGE_MM * MM; follow = {}
    for i in fr:
        r = X[st[i]]; d = np.linalg.norm(r0 - r, axis=1)
        d[np.sign(r0[:, 0]) != np.sign(r[0])] += 9           # same side of the part
        d[r0[:, 1] < r[1] - 2 * MM] += 9                     # behind or level with the root (toward the tie)
        j = g0[int(np.argmin(d))]; Gp = lines[j]; s = arc(Gp)
        u = np.clip(s / MERGE, 0, 1); w = u ** 3 * (u * (6 * u - 15) + 10)
        lines[i] = Gp + np.outer(1 - w, r - Gp[0]); hold[i] = hold[j]; follow[int(i)] = int(j)
    sdf = B.glob_sdf('/tmp/tuck/cache'); lines = B.keep_out(lines, list(fr), sdf, iters=4)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, 'guides.npz'), X=np.concatenate(lines).astype(np.float32), n=np.array([len(l) for l in lines]))
    np.save(os.path.join(out, 'groups.npy'), np.zeros_like(g))
    np.savez(os.path.join(out, 'lines.npz'), hold=hold)
    for f in ('tie.npz', 'density.npz', 'sdf.pkl'):
        shutil.copy(os.path.join(src, f), out)
    json.dump(dict(src=src, pulled_back=len(fr), follow=follow, merge_mm=B.BLEND_MERGE_MM), open(os.path.join(out, 'pullback.json'), 'w'))
    print('pulled back', len(fr), 'guides; all', len(n), 'in group 0')
if __name__ == '__main__': main()
