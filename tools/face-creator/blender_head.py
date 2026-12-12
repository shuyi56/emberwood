#!/usr/bin/env python3
"""The Blender head as the Face Creator's base (John 2026-12-11: "rebuild face creator model around this new model";
"unify everything, blender is the single source of truth, build it first then derive and map").

Blender builds the head (blender/face/guide_face.py: the creator's own head of commit 6270139, set rigidly on the skull
and moved by one gentle warp through the tissue-depth pegs). The creator page is that same commit's page, so its
Warden head has the same 84,619 skin points, 6,543 per eyeball and 11,801 per ear, in the same order (checked: the
page's export and the guide match to 0.000 mm). This script takes the Blender result back into the creator's frame
(the rigid pose undone, so only the warp remains) and writes it as one offset per vertex: Blender minus the creator's
Warden. apply-blender-head.py adds the offsets to every face, so each face is the Blender head plus its own sliders'
change from the Warden.

    python3 tools/face-creator/blender_head.py GUIDE_FACE.npz OUT.json
GUIDE_FACE.npz is guide_face.py's output (python3 blender/face/guide_face.py SKULL_DIR OUT --cache DIR).
"""
import base64, gzip, hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GUIDE = os.path.join(HERE, '..', '..', 'blender', 'face', 'data', 'guide_head_creator.json.gz')
MM_PER_HH = 219.0      # mm per head height (the guide's unit)
HH = 8.6               # page units per head height (the page's HH)
DQ = 0.002             # mm per step of the int16 table (range +-65 mm)


def unpose(P, c0, c1, pitch, scale):
    """guide_face.similarity undone: back from the skull's pose to the creator's"""
    a = np.radians(pitch); R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return ((P - c1) / scale) @ R + c0


def main(npz, out):
    b = np.load(npz); d = json.load(gzip.open(GUIDE))
    cv = lambda o: (lambda P: np.c_[P[:, 0], P[:, 2], -P[:, 1]] * MM_PER_HH)(np.array(o['p'], float).reshape(-1, 3))
    parts = [cv(o) for o in d['parts']]      # skin, eye, eye, ear, ear (mm: x, up, forward)
    back = lambda P: unpose(P, b['align_c0'], b['align_c1'], float(b['align_pitch']), float(b['align_scale']))
    V0 = back(b['V0']); assert np.abs(V0 - parts[0]).max() < 1e-6, 'guide_face.npz was not built on this guide'
    new = [back(b['V'])]; n1 = len(parts[1]); n3 = len(parts[3])
    new += [back(b['eyeV'][:n1]), back(b['eyeV'][n1:]), back(b['earV'][:n3]), back(b['earV'][n3:])]
    names = ['skin', 'eye', 'eye', 'ear', 'ear']; T = dict(dq=DQ, unit='page', parts=[])
    for nm, a, c in zip(names, parts, new):
        D = c - a; q = np.round(D / DQ).astype(np.int64); assert np.abs(q).max() < 32767, nm
        m = np.linalg.norm(D, axis=1)
        T['parts'].append(dict(name=nm, n=len(a), side=int(np.sign(a[:, 0].mean())) if nm != 'skin' else 0,
                               d=base64.b64encode(q.astype('<i2').tobytes()).decode()))
        print('%-4s %6d points  moved mm: median %.2f p95 %.2f max %.2f' % (nm, len(a), np.median(m), np.percentile(m, 95), m.max()))
    T['scale'] = HH / MM_PER_HH      # (mm to page units)
    # the pose Blender sets the head in (the rigid fit to the skull: pitch and scale about the eyeball's centre on the
    # midline), so the creator can show the head as Blender does (John 2026-12-12, "chin position and lighting not the
    # same, use the blender one"); the page turns its whole scene by it, not the vertices, so the hair turns with the head
    T['pose'] = dict(pitch=float(b['align_pitch']), scale=float(b['align_scale']), pivot=[float(v) * HH / MM_PER_HH for v in b['align_c0']])
    T['key'] = hashlib.sha1(json.dumps(T['parts']).encode()).hexdigest()[:12]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True); json.dump(T, open(out, 'w'))
    print('wrote', out, os.path.getsize(out) // 1024, 'KB', T['key'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
