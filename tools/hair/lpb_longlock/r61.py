"""Round 61: apply the Lock curve tool's exported settings to the line data.

    python3 r61.py SETTINGS.json BASE_DIR OUT_DIR [--tool-data curve-tool/data.json]

BASE_DIR holds the r54 lines.npz and groups.npy, plus r40d/regrow.json beside it (the 12 long locks).
The long locks are taken from the tool's own strands (data.json: the r54 locks, resampled to 140 points and
extended to the shoulder), so the field view shows exactly what the tool shows. Below key 0 each strand's |x| is
T(ring_side, z) plus its offset from its side's mean, the same rule as the tool's strandsNow(), with the +x side's big S
(keys 1 and 2) phase_mm lower and every segment eased by its Richards curve (Richards 1959:
r(t) = (1 + exp(-k (t - t0)))^(-1/nu), normalised to 0..1). Strands are cut at end_z_mm and kept out of the skin.
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import low_pony_bangs as B
MM = B.MM

def rich(t, k, nu, t0):
    r = lambda u: (1 + np.exp(-k * (u - t0))) ** (-1 / nu)
    return (r(t) - r(0.0)) / (r(1.0) - r(0.0))

def T(R, z):
    if z >= R['z'][0]: return None
    for i in range(1, len(R['z'])):
        if z >= R['z'][i]:
            t = (R['z'][i-1] - z) / (R['z'][i-1] - R['z'][i]); k, nu, t0 = R['seg'][i-1]
            return R['x'][i-1] + (R['x'][i] - R['x'][i-1]) * rich(t, k, nu, t0)
    return R['x'][-1]

def ring_side(R, s, phase):
    if s < 0: return R
    z = list(R['z'])
    for i in (1, 2): z[i] = R['z'][i] - phase
    for i in range(1, len(z)): z[i] = min(z[i], z[i-1] - 2)
    return dict(z=z, x=R['x'], seg=R['seg'])

def main():
    a = sys.argv[1:]; tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'curve-tool', 'data.json')
    if '--tool-data' in a: i = a.index('--tool-data'); tool = a[i+1]; del a[i:i+2]
    S = json.load(open(a[0])); base, out = a[1], a[2]
    D = json.load(open(tool)); R0 = D['ring']; R = S['ring']; end = S.get('end_z_mm', -60); ph = S.get('phase_mm', 0)
    Z = np.load(os.path.join(base, 'lines.npz')); n = Z['n']; st = np.r_[0, np.cumsum(n)]; P = Z['P'].astype(float)
    reg = json.load(open(os.path.join(base, '..', 'r40d', 'regrow.json')))['locks']
    lines = [P[st[i]:st[i+1]].copy() for i in range(len(n))]
    # Rebuild, not offset (round 61b): r61 first moved each strand by T(ring) - T(default ring), but the tool's base
    # strands carry r54's own S, whose jaw in-turn sits about 4 mm higher than the default ring's, so the difference
    # of two rings added to a third curve left an in-out notch at z 12-16 on the shifted side. Now each lock's |x|
    # below key 0 is the ring's curve itself plus the lock's own offset from its side's mean (the locks' spread),
    # eased in over the 10 mm below key 0, so the lock is the ring's Richards curve and nothing else.
    zg = np.arange(-130.0, 231.0, 1.0); STR = [np.array(Sx, float) for Sx in D['strands']]
    def mean_x(sd):
        Ls = [L for L in STR if np.sign(L[0, 0]) == sd]
        return np.nanmean([np.interp(zg, L[::-1, 2], np.abs(L[::-1, 0]), left=np.nan, right=np.nan) for L in Ls], 0)
    MX = {1: mean_x(1), -1: mean_x(-1)}
    for i, Q in zip(reg, STR):
        Q = Q[Q[:, 2] >= end].copy(); sd = int(np.sign(Q[0, 0]) or 1); Rs = ring_side(R, sd, ph)
        for p in Q:
            t = T(Rs, p[2])
            if t is None: continue
            u = min(1.0, max(0.0, (R['z'][0] - p[2]) / 10.0)); w = u * u * (3 - 2 * u)
            off = abs(p[0]) - np.interp(p[2], zg, MX[sd])
            p[0] = sd * ((1 - w) * abs(p[0]) + w * (t + off))
        lines[i] = Q * MM
    # keep-out: the tool has no collision, and on the +x side the jaw's in-turn (3 mm lower) crosses the back of the
    # jaw (y -13 mm is wider than the front outline), so keep_out pushes those points out point by point and leaves a
    # notch. The push is smoothed along the lock (Gaussian, 4 mm: r54's along-lock smoothing scale was 2.5-6 mm) and
    # kept out again, twice, so the lock bends around the jaw instead of stepping.
    from scipy.ndimage import gaussian_filter1d
    sdf = B.glob_sdf('/tmp/tuck/cache')
    for _ in range(3):
        pre = [lines[i].copy() for i in reg]; lines = B.keep_out(lines, list(reg), sdf, iters=4)
        for i, L0 in zip(reg, pre):
            seg = max(float(np.median(np.linalg.norm(np.diff(L0, axis=0), axis=1))), 1e-9)
            lines[i] = L0 + gaussian_filter1d(lines[i] - L0, 4 * MM / seg, axis=0, mode='nearest')
    lines = B.keep_out(lines, list(reg), sdf, iters=4)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, 'lines.npz'), P=np.concatenate(lines).astype(np.float32),
                        n=np.array([len(l) for l in lines]), front=Z['front'], laid=Z['laid'])
    np.save(os.path.join(out, 'groups.npy'), np.load(os.path.join(base, 'groups.npy')))
    json.dump(dict(base='r54 + Lock curve tool', settings=S), open(os.path.join(out, 'r61.json'), 'w'), indent=1)

if __name__ == '__main__': main()
