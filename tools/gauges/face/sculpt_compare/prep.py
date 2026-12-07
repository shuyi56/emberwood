# Build the two heads the gauges read, into $FACE_WF (default /tmp/wf); cached: skipped when the file exists.
#   python3 prep.py SCULPT.glb   -> sculpt_w.npz (face meshes 1-4 welded at 1e-4, eyeballs = mesh 0 unwelded; V,F,EV,EF)
#   python3 prep.py FACE.json    -> ours.npz (a dump-face.cjs face.json; V,F,E0V,E0F,E1V,E1F)
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); WF = os.environ.get('FACE_WF', '/tmp/wf')
import numpy as np
def weld(parts, tol=1e-4):
    V = np.vstack([v for v, f in parts]); F = []; o = 0
    for v, f in parts: F.append(f + o); o += len(v)
    F = np.vstack(F)
    if not tol: return V, F
    key = np.round(V / tol).astype(np.int64)
    _, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    F = inv.reshape(-1)[F]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V[idx], F
if __name__ == '__main__':
    src = sys.argv[1]; os.makedirs(WF, exist_ok=True)
    if src.endswith('.glb'):
        out = WF + '/sculpt_w.npz'
        if not os.path.exists(out):
            from load import load
            j, M = load(src)
            V, F = weld([p for mi in (1, 2, 3, 4) for p in M[mi]]); EV, EF = weld(M[0], tol=0)
            np.savez(out, V=V, F=F, EV=EV, EF=EF)
    else:
        out = WF + '/ours.npz'
        if not os.path.exists(out):
            from load_ours import load_ours
            (V, F), eyes, ears, _ = load_ours(src)
            np.savez(out, V=V, F=F, E0V=eyes[0][0], E0F=eyes[0][1], E1V=eyes[1][0], E1F=eyes[1][1])
    print(out)
