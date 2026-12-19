"""The parting line on the scalp cap: where the hair parts, as a strength per cap vertex, read by the creator's cap
shader (hair-fidelity.js, look.part) to paint the scalp's skin in the part and the hair's tone either side of it. The
cap's triangles are about 5 mm, wider than the line, so the cap carries only how strongly the hair parts there (per
vertex, 0..255) and the shader takes the distance from the midline per pixel.

    import part_line as PL; cap['part'], rep = PL.cap_part(V, P, counts)      # in wavy_flow.py
    python3 tools/hair/part_line.py ASSET.json OUT.json                       # re-mark a written asset (seconds)

John 2026-12-01 "fix shading on parting line", after the raised roots (raised_roots.py): the roots stand up off the
part, so along it the strands are few and steep and the cap shows between them. The cap is painted in the hair's root
tone (SCALP_SHADE 0.4 of it), so the part read as a dark furrow 8 to 10 mm wide, CHECKED by turning off the depth
shade, the baked light and the mid layer in turn: none of them changed it. A real centre part shows a line of scalp a
few mm wide, the skin, with the hair either side lit as hair (STYLE).

Where it parts is measured on the strands, not set: along the midline, the share of roots within ROOT_MM of it whose
hair leaves away from the midline, at AT_MM along. Full where that share is FULL or more, none at HALF or less; the
shader divides the distance by it, so the line narrows out where the hair stops parting.
"""
import base64
import json
import sys

import numpy as np

HH_MM = 219.0
MM = 1.0 / HH_MM
ROOT_MM = 6.0       # roots this near the midline are asked
AT_MM = 10.0        # how far along the hair the way it leaves is read
FULL, HALF = 0.92, 0.82
BIN = 0.025         # HH along the part (5.5 mm)
TOP_Z = 0.6         # roots above this height are on the top of the head


def _sm(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def strength(P, counts):
    st = np.r_[0, np.cumsum(counts)[:-1]]
    R = P[st]
    seg = np.median(np.linalg.norm(P[st + 1] - P[st], axis=1)) / MM
    dx = P[st + np.minimum(counts - 1, max(1, int(round(AT_MM / seg)))), 0] - R[:, 0]
    m = (np.abs(R[:, 0]) < ROOT_MM * MM) & (R[:, 2] > TOP_Z)
    ys = np.arange(R[m, 1].min(), R[m, 1].max() + BIN, BIN)
    share = np.array([np.mean(np.sign(dx[b]) == np.sign(R[b, 0])) if (b := m & (np.abs(R[:, 1] - y) < BIN)).sum() >= 3 else 0.0
                      for y in ys])
    sm = np.convolve(np.r_[share[0], share, share[-1]], np.ones(3) / 3, 'valid')     # (over three bins: one sparse bin
    return ys, share, _sm(HALF, FULL, sm)                                             #  does not break the line)


def cap_part(V, P, counts):
    ys, share, s = strength(P, counts)
    sv = np.interp(V[:, 1], ys, s, left=s[0], right=0.0)
    sv = sv * _sm(TOP_Z - 0.15, TOP_Z - 0.05, V[:, 2])
    d = np.abs(V[:, 0]) / MM / np.maximum(sv, 1e-3)
    code = np.clip(np.round(sv * 255), 0, 255).astype('u1')
    on = ys[s > 0.5]
    rep = dict(part_y=[round(float(on.min()), 3), round(float(on.max()), 3)] if len(on) else None,
               share_by_y={'%.3f' % y: round(float(v), 2) for y, v in zip(ys[::2], share[::2])},
               cap_vertices_within_5mm=int((d < 5).sum()))
    return base64.b64encode(code.tobytes()).decode(), rep


def main():
    src, dst = sys.argv[1:3]
    a = json.load(open(src)); S = a['strands']
    P = np.frombuffer(base64.b64decode(S['pos']), '<i2').reshape(-1, 3).astype(float) * S['q']
    counts = np.frombuffer(base64.b64decode(S['counts']), '<u2').astype(int)
    V = np.frombuffer(base64.b64decode(a['cap']['pos']), '<f4').reshape(-1, 3)
    a['cap']['part'], rep = cap_part(V, P, counts)
    json.dump(a, open(dst, 'w'), separators=(',', ':'))
    print(json.dumps(rep))


if __name__ == '__main__':
    main()
