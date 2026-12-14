"""Round 63 (John on #537's back view: "even gather between the locks, right side is right, left is too wispy").

Diagnosis: the long locks were picked in r40d as "the outermost 6 bangs a side by |x| at z 100 mm", and the hair is
not mirror-built there, so the two sides got different roots. The -x side's six roots are all fringe roots; on the +x
side the sixth is guide 151, a fringe root at |x| 22 mm near the part, where the -x side has guide 40 at |x| 38 mm.
Blender's Interpolate Hair Curves gives each child the offset of its root from its guides, so 151's root pulled a wider
patch of scalp into group 7 (234 children against 194) and their offsets fan out below the jaw: |x| p5-p95 at z -10 mm
is 16 mm on +x against 10 mm on -x, and 23 against 17 at z 10.

Fix: the +x long locks are the mirror of the -x ones (John: the right side is right). Each -x lock's root has an exact
mirror guide: 43-119, 73-149, 44-120, 40-116, 31-107, 55-131. Guide 116 (a bridge guide at the mirror of 40) takes 151's
place in group 7 with the mirrored path; 151 goes back to the fringe (group 2) with its r38c path. r62's 3 mm offset is
applied after, by r62.py --locks.
    python3 r63.py R54_DIR R38_CHINCUT_LINES OUT_DIR
"""
import sys, os, json, numpy as np
PAIRS = [(43, 119), (73, 149), (44, 120), (40, 116), (31, 107), (55, 131)]
def main():
    base, r38, out = sys.argv[1:4]
    Z = np.load(os.path.join(base, 'lines.npz')); n = Z['n']; st = np.r_[0, np.cumsum(n)]; P = Z['P']
    g = np.load(os.path.join(base, 'groups.npy')).copy()
    O = np.load(r38); on = O['n']; ost = np.r_[0, np.cumsum(on)]
    lines = [P[st[i]:st[i+1]].copy() for i in range(len(n))]
    for a, b in PAIRS:
        assert np.allclose(lines[a][0] * [-1, 1, 1], lines[b][0], atol=1e-4), (a, b)
        lines[b] = lines[a] * np.array([-1, 1, 1], np.float32); g[b] = 7
    lines[151] = O['P'][ost[151]:ost[152]].astype(np.float32); g[151] = 2
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, 'lines.npz'), P=np.concatenate(lines).astype(np.float32),
                        n=np.array([len(l) for l in lines]), front=Z['front'], laid=Z['laid'])
    np.save(os.path.join(out, 'groups.npy'), g)
    json.dump(dict(base='r54', locks=[a for a, _ in PAIRS] + [b for _, b in PAIRS], pairs=PAIRS,
                   rule='+x long locks mirrored from -x; 151 back to fringe (r38c path), 116 takes its place'),
              open(os.path.join(out, 'locks.json'), 'w'), indent=1)
    import shutil; shutil.copy(os.path.join(base, 'r54.json'), os.path.join(out, 'r54.json'))
if __name__ == '__main__': main()
