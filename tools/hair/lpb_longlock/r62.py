"""Round 62 (John: "go back to r54 and draw it with a slight offset"): r54's long locks, with the +x side's big S
(cheek out, in at the jaw, out to the neck crest: r54 ring keys 0 to 2) drawn PHASE mm lower.

The points of each +x lock slide down by PHASE * w(z): w eases in from 0 at key 0 (54.3 mm) to 1 by 20 mm lower, stays
1 through the jaw in-turn and the neck crest, and eases out to 0 at r54's end key (-53.7 mm), so the curve's own shape
is kept and only its timing moves; the stretch this adds is under 6 % (3 mm over 50 mm) and smooth.
    python3 r62.py R54_DIR OUT_DIR [--phase 3] [--locks LOCKS.json]
"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import low_pony_bangs as B
MM = B.MM
PHASE = 3.0   # mm, DRAFT: "slight"; r59's 6 mm was called too strong ("make it more subtle")
def ss(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)
def main():
    a = sys.argv[1:]; ph = PHASE
    if '--phase' in a: i = a.index('--phase'); ph = float(a[i+1]); del a[i:i+2]
    lk = None
    if '--locks' in a: i = a.index('--locks'); lk = a[i+1]; del a[i:i+2]
    base, out = a
    Z = np.load(os.path.join(base, 'lines.npz')); n = Z['n']; st = np.r_[0, np.cumsum(n)]; P = Z['P'].astype(float)
    ring = json.load(open(os.path.join(base, 'r54.json')))['ring']; kz = ring['z_mm']   # r63's mirrored base carries r54's ring
    reg = json.load(open(lk or os.path.join(base, '..', 'r40d', 'regrow.json')))['locks']
    lines = [P[st[i]:st[i+1]].copy() for i in range(len(n))]
    for i in reg:
        L = lines[i]
        if L[0, 0] <= 0: continue
        z = L[:, 2] / MM
        w = ss((kz[0] - z) / 20.0) * (1 - ss((kz[2] - z) / (kz[2] - kz[3])))
        L[:, 2] -= ph * w * MM
    sdf = B.glob_sdf('/tmp/tuck/cache'); lines = B.keep_out(lines, list(reg), sdf, iters=4)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, 'lines.npz'), P=np.concatenate(lines).astype(np.float32),
                        n=np.array([len(l) for l in lines]), front=Z['front'], laid=Z['laid'])
    np.save(os.path.join(out, 'groups.npy'), np.load(os.path.join(base, 'groups.npy')))
    json.dump(dict(base='r54', phase_mm=ph, side='+x', span_mm=[kz[0], kz[3]], ring=ring), open(os.path.join(out, 'r62.json'), 'w'), indent=1)
if __name__ == '__main__': main()
