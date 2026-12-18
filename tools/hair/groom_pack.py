"""Store a finished groom compressed, and rebuild it. John 2026-12-18: "store hair compressed from now".

A groom of tens of thousands of hairs is the output of a generator (Blender's Interpolate Hair Curves, noise, clump,
the hold mix, the joint and the wisps) run on a few thousand guides. Store the guides and the settings, not the hairs:
the low ponytail's 91,102 hairs (13.7 M points, 270 MB as npz) are 2.9 MB packed, and rebuild in about 2.7 minutes.
Spectral analysis of that groom (docs/hair/low-ponytail.md) is why this works: the groom is a smooth field plus a
shuffle in the tail, and about 2,000 guides rebuild it to 2 mm; here the guides are Blender's inputs, so the rebuild is
the same hairs (curves within 0.014 mm median of the original, roots 0.005 mm).

    python3 tools/hair/groom_pack.py pack OUT.npz NAME=FILE.npz [NAME=FILE.npz ...]
        each file is stored under its NAME with every float array of points (P, X, X0, C, R, c, ax, g0) quantised to
        int16 at 2.5 / 32767 head heights (0.017 mm), the rest as is.
    python3 tools/hair/groom_pack.py unpack PACK.npz OUT_DIR
        writes OUT_DIR/NAME.npz, quantised arrays back to float64.

Pair a pack with a MANIFEST.md that names the repo commit and the commands that rebuild the groom from it (the low
ponytail's is docs/hair/low-ponytail.md, "Stored compressed").
"""
import os
import sys

import numpy as np

Q = 2.5 / 32767
PTS = ('P', 'X', 'X0', 'C', 'R', 'c', 'ax', 'g0')


def pack(out, items):
    d = {'q': np.array(Q)}
    for name, path in items:
        Z = np.load(path)
        for k in Z.files:
            a = Z[k]
            if k == 'X0' and 'X' in Z.files and np.array_equal(a, Z['X']):
                d['%s__same__X0' % name] = np.array(1)        # X0 is a copy of X: stored once
            elif k in PTS and a.dtype.kind == 'f':
                d['%s__q__%s' % (name, k)] = np.round(a / Q).astype('<i2')
            elif a.dtype.kind in 'iu' and a.size and a.max() < 65536 and a.min() >= 0 and k == 'n':
                d['%s__%s' % (name, k)] = a.astype('<u2')
            else:
                d['%s__%s' % (name, k)] = a
    np.savez_compressed(out, **d)
    print(out, round(os.path.getsize(out) / 1e6, 2), 'MB')


def unpack(path, out):
    Z = np.load(path); q = float(Z['q']); os.makedirs(out, exist_ok=True)
    groups = {}
    for k in Z.files:
        if k == 'q':
            continue
        name, rest = k.split('__', 1)
        if rest.startswith('same__'):
            continue
        if rest.startswith('q__'):
            groups.setdefault(name, {})[rest[3:]] = Z[k].astype(np.float64) * q
        else:
            groups.setdefault(name, {})[rest] = Z[k].astype(int) if rest == 'n' else Z[k]
    for k in Z.files:
        if '__same__X0' in k:
            n_ = k.split('__')[0]; groups[n_]['X0'] = groups[n_]['X']
    for name, d in groups.items():
        np.savez(os.path.join(out, name + '.npz'), **d)
        print('wrote', os.path.join(out, name + '.npz'))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'pack':
        pack(sys.argv[2], [a.split('=', 1) for a in sys.argv[3:]])
    elif cmd == 'unpack':
        unpack(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
