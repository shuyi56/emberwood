import sys, json, numpy as np
def stats(P, n, zb=-0.08):
    o = np.r_[0, np.cumsum(n)]; sag = []; turn = []
    for i in range(len(n)):
        p = P[o[i]:o[i+1]]; p = p[(p[:, 2] < zb) & (p[:, 1] > 0.1)]
        if len(p) < 20: continue
        a, b = p[0], p[-1]; u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        d = p - a; perp = d - (d @ u)[:, None] * u; sag.append(np.linalg.norm(perp, axis=1).max() * 219)
        t = np.diff(p, axis=0); t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
        L = np.linalg.norm(np.diff(p, axis=0), axis=1).sum() * 219
        turn.append(np.degrees(np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1))).sum() / L * 100)
    return dict(curves=len(sag), sag_mm_median=round(float(np.median(sag)), 1), sag_p90=round(float(np.percentile(sag, 90)), 1),
                turn_deg_per_100mm=round(float(np.median(turn)), 1))
out = {}
for f in sys.argv[1:]:
    d = np.load(f); P = d['P'] if 'P' in d.files else d['X']; out[f.split('/')[-1]] = stats(P, d['n'])
print(json.dumps(out, indent=0))
