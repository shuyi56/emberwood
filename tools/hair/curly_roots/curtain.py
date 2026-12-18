"""Simple curtain bangs on a settled head of hair (John 2026-12-18: "do some simple curtain bang styling now", on the
natural-lift full solve of the curly-roots study).

Styled hair is combed along the Face Creator's strands and ends where they end; it is not solved (CLAUDE.md, hair
grooms: a lone hair holds a shape over only 4.5 cm, so a solve lets styled hair fall straight). The creator's Warden
(`wavyFull`, the same wave as the study's) carries the curtain bangs as its lock -1 (134 strands, main.js rangerBangs):
rooted at the centre part 0.25 HH behind the trichion, lifted off the forehead in a C, sweeping out and down to
end between the cheekbone and the jaw (128 to 204 mm long).

  - SECTION: a triangle off the centre part, its apex SECTION_DEPTH_MM behind the front hairline on the part, its
    base along the hairline SECTION_HALF_MM either side (Ogle School, "a triangle shape from even portions of hair on
    each side of a center part"; depth 60 mm from the creator, CLAUDE.md, overriding the guides' 32 mm; the half width
    is EXPERIMENTAL, about to the recessions).
  - SET FROM ONE HALF: the section is mirrored from the character's right half (standard_profile.symmetric_set, the
    house rule for a centre-parted set section).
  - COMB: each root takes a creator bang strand on its side, by rank from the part outward (the inner hairs to the
    creator's short inner locks, the outer to the long ones that sweep to the temples). It leaves along its own root
    direction (from the settle) and joins the creator strand JOIN_MM out with a cubic Hermite (G1 at both ends), then
    follows it to its end: the creator's length is the cut (Behind the Chair: the cheekbones set where the curtain
    begins).
  - OFF THE SKIN: every node is kept CLEAR_MM off the head and body (the study's body field).

    python3 tools/hair/curly_roots/curtain.py HEAD.json.gz CREATOR/wavyFull.json.gz SETTLE.pkl OUT
Writes OUT/settle-curtain.pkl (the study's (X, report) form, nan past a cut hair's end), OUT/fibres.npz (for
creator_truth.py --fibres) and OUT/curtain.json.
"""
import gzip
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, os.path.join(HERE, '../root_patterns'))
sys.path.insert(0, os.path.join(HERE, '../../solvers/hair'))
import scalp_field as SF  # noqa: E402
import hang_rods as HR  # noqa: E402
import standard_profile as SP  # noqa: E402

MM = SF.MM
SECTION_DEPTH_MM = 60.0     # the creator's bang section depth (CLAUDE.md, hair grooms, point 4)
SECTION_HALF_MM = 45.0      # EXPERIMENTAL: the triangle's half width at the hairline, about to the recessions
JOIN_MM = 18.0              # TOOL: how far out a hair joins its creator strand
CLEAR_MM = 1.0              # standard_profile: no node nearer the skin than this
BANG_LOCK = -1              # the creator export's lock id for the curtain bangs (rangerBangs)
TOTAL_HAIRS = 76462


def creator_bangs(path):
    d = json.load(gzip.open(path))
    return [np.array(s['p'], float).reshape(-1, 3) for s in d['strands'] if s['lock'] == BANG_LOCK]


def resample(p, step):
    L = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.arange(0, L[-1] + 1e-12, step)
    return np.stack([np.interp(s, L, p[:, k]) for k in range(3)], 1)


def in_section(P, trichion):
    """Roots in the triangle: chart distance behind the hairline on the part, and across from it (mm). The chart
    measures arc length from the top of the head (root_patterns.study.chart), so the hairline's own chart y is the
    trichion's."""
    import study as RP
    x, y = RP.chart(P)
    _, yt = RP.chart(trichion[None])
    back = y - yt[0]                                             # mm behind the trichion along the chart
    half = SECTION_HALF_MM * np.clip(1 - back / SECTION_DEPTH_MM, 0, 1)
    return (back < SECTION_DEPTH_MM) & (np.abs(x) <= half) & (P[:, 2] > trichion[2] - 0.08)


def comb(root, d0, C, step):
    """Root to the creator strand C: leave along d0, join C at JOIN_MM out (Hermite), then follow C to its end."""
    tgt = root + d0 * JOIN_MM * MM
    half = len(C) // 2
    j = int(np.argmin(np.linalg.norm(C[:half] - tgt, axis=1)))
    j = max(j, 1)
    Pj = C[j]; Tj = C[min(j + 1, len(C) - 1)] - C[j - 1]; Tj /= np.linalg.norm(Tj)
    L = np.linalg.norm(Pj - root)
    t = np.linspace(0, 1, max(3, int(L / step)))[:, None]
    h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    H = h00 * root + h10 * d0 * L + h01 * Pj + h11 * Tj * L
    return np.vstack([H[:-1], C[j:]])


def main():
    head, style, settle, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    import study as RP
    X, rep = pickle.load(open(settle, 'rb'))
    S, N, _ = X.shape
    surf = SF.Surface(SF.load_head(head))
    F = SF.build(surf)
    tri = F['landmarks']['trichion']
    roots = X[:, 0]
    sec = in_section(roots, tri)
    step = np.linalg.norm(X[0, 1] - X[0, 0])
    side = SP.SET_SYMMETRIC_SIDE
    keep = np.where(sec & (np.sign(roots[:, 0]) == side))[0]
    # the creator's strands on the kept side, ranked from the part outward by where they end
    Cs = [resample(c, step) for c in creator_bangs(style)]
    Cs = [c for c in Cs if np.sign(c[-1, 0]) == side]
    Cs.sort(key=lambda c: abs(c[-1, 0]))
    order = keep[np.argsort(np.abs(roots[keep, 0]))]
    lines = []
    for r, i in enumerate(order):
        c = Cs[int(round(r * (len(Cs) - 1) / max(len(order) - 1, 1)))]
        d0 = X[i, 1] - X[i, 0]; d0 /= np.linalg.norm(d0)
        lines.append(comb(roots[i], d0, c, step))
    lines = SP.symmetric_set(lines, side)
    # off the skin: the study's body field
    sdf = RP.stage_sdf(head)
    for k, l in enumerate(lines):
        for _ in range(3):
            dd, g = HR._sample(sdf, l)
            g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            push = np.maximum(CLEAR_MM * MM - dd, 0.0); push[0] = 0
            l = l + g * push[:, None]
        lines[k] = l
    # the new head of hair: the settle without the section, then the bangs (nan past each one's cut)
    rest = X[~sec]
    M = max(N, max(len(l) for l in lines))
    out_X = np.full((len(rest) + len(lines), M, 3), np.nan)
    out_X[:len(rest), :N] = rest
    for k, l in enumerate(lines):
        out_X[len(rest) + k, :len(l)] = l
    lens = np.array([np.linalg.norm(np.diff(l, axis=0), axis=1).sum() / MM for l in lines])
    info = dict(section_roots=int(sec.sum()), kept_half=int(len(keep)), bang_lines=len(lines),
                creator_strands_used=len(Cs), length_mm=np.percentile(lens, [5, 50, 95]).round(0).tolist(),
                tip_z_hh=np.percentile([l[-1, 2] for l in lines], [5, 50, 95]).round(3).tolist(),
                section=dict(depth_mm=SECTION_DEPTH_MM, half_width_mm=SECTION_HALF_MM))
    pickle.dump((out_X, dict(rep, curtain=info)), open(os.path.join(out, 'settle-curtain.pkl'), 'wb'))
    np.savez_compressed(os.path.join(out, 'fibres.npz'), paths=out_X.astype(np.float32),
                        hairs=np.full(len(out_X), TOTAL_HAIRS / S, np.float32))
    json.dump(info, open(os.path.join(out, 'curtain.json'), 'w'), indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
