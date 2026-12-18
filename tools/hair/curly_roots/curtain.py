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

    python3 tools/hair/curly_roots/curtain.py HEAD.json.gz CREATOR/wavyFull.json.gz SETTLE.pkl OUT [BLEND_MM]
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
BLEND_MM = 20.0            # EXPERIMENTAL: width of the cosine band at the section's edge, about 3 root spacings of
                            # the 1061-line solve (7.5 mm); 0 gives the old hard triangle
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


def section_weight(P, trichion):
    """The field-aware cut's weight (John 2026-12-18: "New field aware bang cut is required so you preserve continuity
    and smoothness with side flow"). 1 deep in the triangle, 0 outside it, and between them Yu 2001's smooth cosine
    transition (Modeling realistic virtual hairstyles, Eq. 2) across BLEND_MM outside the triangle's edge (the whole
    section stays bang; the band reaches into the side hair, as the blending point-cut does), so a
    root's share of the bang comb falls off with its distance from the section instead of switching at a line.
    Returns (w, u): u in [0, 1] is how far out across the section the root sits (0 on the part, 1 at the edge), which
    picks its creator strand."""
    import study as RP
    x, y = RP.chart(P)
    _, yt = RP.chart(trichion[None])
    back = y - yt[0]
    H, D = SECTION_HALF_MM, SECTION_DEPTH_MM
    edge = (np.abs(x) - H * (1 - back / D)) / np.hypot(1.0, H / D)     # signed distance to the slanted edges (mm)
    d = np.maximum(edge, back - D)                                       # and to the apex behind
    low = P[:, 2] < trichion[2] - 0.08                                   # below the temples: never part of the fringe
    if BLEND_MM <= 0:
        w = (d <= 0).astype(float)
    else:
        t = np.clip(d / BLEND_MM, 0, 1)
        w = 0.5 * (1 + np.cos(np.pi * t))
    w[low] = 0
    u = np.clip(np.abs(x) / np.maximum(H * np.clip(1 - back / D, 0.15, 1), 1e-6), 0, 1)
    return w, u


def strand_at(Cs, u, n=120):
    """The creator's bang field at u (0 innermost strand, 1 outermost): the two neighbouring strands by rank,
    resampled to the same arc fractions and blended linearly, so neighbouring roots get neighbouring targets."""
    f = u * (len(Cs) - 1); a = int(np.floor(f)); b = min(a + 1, len(Cs) - 1); t = f - a

    def frac(c):
        L = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        q = np.linspace(0, L[-1], n)
        return np.stack([np.interp(q, L, c[:, k]) for k in range(3)], 1)
    return (1 - t) * frac(Cs[a]) + t * frac(Cs[b])


def arc(p):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


def at_s(p, s):
    L = arc(p)
    return np.stack([np.interp(s, L, p[:, k]) for k in range(3)], 1)


def blend_line(S, B, w, step):
    """A root's line: its solved line S (the side flow) and its bang comb B, mixed by arc length with weight w.
    The cut length grades from the bang's to the solved length with the same w (Ogle School step 4: point-cut from
    shortest to longest to blend the bangs into the surrounding hair). Past the bang's own end B goes on along S's
    shape from there, so a partly-bang line flows on into the side hair instead of stopping."""
    Lb, Ls = arc(B)[-1], arc(S)[-1]
    Lc = w * Lb + (1 - w) * Ls
    s = np.arange(0, Lc + 1e-9, step)
    Sb = at_s(S, s)
    Bs = at_s(B, np.minimum(s, Lb))
    past = s > Lb
    if past.any():
        Bs[past] = B[-1] + Sb[past] - at_s(S, np.array([Lb]))[0]
    return (1 - w) * Sb + w * Bs


CENTRE_MM = 8.0             # STYLE: a curtain opens at the part; a bang still this near the midline
DROP_MM = 15.0              # this far below the trichion hangs down the middle of the forehead


def pull_aside(lines, roots, w, lm):
    """Pull a bang that hangs down the middle to its own side (John 2026-12-18: "Pull that single strand in the middle
    to one side"): each side of a curtain is combed away from the part (Ogle School step 2), so a bang line (w > 0)
    that still runs within CENTRE_MM of the midline more than DROP_MM below the trichion (down the forehead, not just
    leaving the part) is re-combed along its nearest bang neighbour on the same side that
    does open out, carried to its own root (the neighbour's shape, the strand's own root and length). Returns the lines
    and the indices pulled."""
    zt = float(lm['trichion'][2]) - DROP_MM * MM
    mid = np.array([bool(((np.abs(l[:, 0]) < CENTRE_MM * MM) & (l[:, 2] < zt)).any()) for l in lines])
    bad = np.where((w > 0) & mid)[0]
    good = np.where((w > 0) & ~mid)[0]
    out = list(lines)
    for i in bad:
        same = good[np.sign(roots[good, 0]) == np.sign(roots[i, 0] if roots[i, 0] != 0 else -1)]
        if not len(same):
            continue
        j = same[np.argmin(np.linalg.norm(roots[same] - roots[i], axis=1))]
        L = arc(lines[i])[-1]
        nb = lines[j] - lines[j][0] + roots[i]
        out[i] = at_s(nb, np.linspace(0, min(L, arc(nb)[-1]), max(3, len(lines[i]))))
    return out, bad


def eye_zone(lm):
    """The window in front of the eyes, from the head's landmarks (HH): below the brow (the glabella's height), above
    the nose tip, out to the eye's outer corner (pupil x 1.4: the eye mesh ends at 0.196 HH for a pupil at 0.14), and
    in front of the eyes (forward of the pupil plus 0.08 HH, so hair lying back along the temples is not counted)."""
    return dict(z_hi=float(lm['glabella'][2]), z_lo=float(lm['pronasale'][2]), x=1.4 * abs(float(lm['pupil'][0])),
                y=float(lm['pupil'][1]) + 0.08)


def eye_cut(lines, lm):
    """Cut every line at the first node that falls in front of the eyes (John 2026-12-18: "cut the strands flowing
    down the eyes"): a curtain is opened off the eyes, and a piece that still falls across them is cut at the brow.
    Returns the lines (cut ones shortened) and how many were cut."""
    z = eye_zone(lm); out = []; k = 0
    for l in lines:
        inside = (np.abs(l[:, 0]) < z['x']) & (l[:, 2] < z['z_hi']) & (l[:, 2] > z['z_lo']) & (l[:, 1] < z['y'])
        inside[:3] = False
        if inside.any():
            j = int(np.argmax(inside)); out.append(l[:max(j, 3)]); k += 1
        else:
            out.append(l)
    return out, k


def gauges(lines, roots, w_any, mm=MM):
    """Continuity with the side flow: for each line touched by the cut and each of its 6 nearest roots, how far the
    two lines (same side of the part) move apart at 30, 60 and 90 mm out beyond their root spacing (mm), and the jump in cut length between
    them (mm). Reported as median and p95; a hard section edge shows as a long tail."""
    from scipy.spatial import cKDTree
    tr = cKDTree(roots); dd, nb = tr.query(roots, 7)
    spread = {30: [], 60: [], 90: []}; dl = []
    L = np.array([arc(l)[-1] for l in lines])
    for i in np.where(w_any)[0]:
        for j, r in zip(nb[i, 1:], dd[i, 1:]):
            if np.sign(roots[i, 0]) != np.sign(roots[j, 0]):
                continue                                 # across the part the two sides are meant to split
            dl.append(abs(L[i] - L[j]) / mm)
            for s in spread:
                if L[i] > s * mm and L[j] > s * mm:
                    a = at_s(lines[i], np.array([s * mm]))[0]; b = at_s(lines[j], np.array([s * mm]))[0]
                    spread[s].append((np.linalg.norm(a - b) - r) / mm)
    q = lambda v: [round(float(np.median(v)), 1), round(float(np.percentile(v, 95)), 1)] if len(v) else None
    return dict(spread_mm={str(k): q(v) for k, v in spread.items()}, length_jump_mm=q(dl), pairs=len(dl))


def crown_bare(lines, sdf, roots, w_any, hairs_per_line, cell_mm=4.0, region=((-40, 40), (-70, 30))):
    """Bare scalp over the crown and the cut, by hairline_gap.py's rule (HL_OFF_MM, HL_COVER): the hair is drawn as
    the render's children (blender_render.children), every node up to 20 mm off the skin is laid on the skin along
    the head's radius, and a chart cell (cell_mm square, region in chart mm) is covered when 4 or more hairs per mm of
    its width pass over it. Returns the cell count, the bare cells and their centroid (chart mm)."""
    import study as RP
    import blender_render as BR
    M = max(len(l) for l in lines)
    pad = np.full((len(lines), M, 3), np.nan)
    for k, l in enumerate(lines):
        pad[k, :len(l)] = l
    P, _ = BR.children(pad, hairs_per_line, 20)
    per = hairs_per_line[0] / 20.0
    n, m, _ = P.shape
    Q = P.reshape(-1, 3); dd, _ = HR._sample(sdf, Q)
    on = (dd > -1 * MM) & (dd < 20 * MM)
    x, y = RP.chart(Q)
    ix = np.floor(x / cell_mm).astype(int); iy = np.floor(y / cell_mm).astype(int)
    hid = np.repeat(np.arange(n), m)
    (x0, x1), (y0, y1) = region
    sel = on & (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    cells = {}
    for k in set(zip(ix[sel], iy[sel], hid[sel])):
        cells[k[:2]] = cells.get(k[:2], 0) + 1
    gx = np.arange(int(np.floor(x0 / cell_mm)), int(np.ceil(x1 / cell_mm)))
    gy = np.arange(int(np.floor(y0 / cell_mm)), int(np.ceil(y1 / cell_mm)))
    bare = [(i, j) for i in gx for j in gy if cells.get((i, j), 0) * per / cell_mm < 4.0]
    cen = (np.mean(bare, 0) * cell_mm + cell_mm / 2).round(1).tolist() if bare else None
    return dict(cells=int(len(gx) * len(gy)), bare=len(bare), bare_centroid_mm=cen, bare_cells=bare)


def main():
    global BLEND_MM
    head, style, settle, out = sys.argv[1:5]
    if len(sys.argv) > 5:
        BLEND_MM = float(sys.argv[5])
    os.makedirs(out, exist_ok=True)
    import study as RP
    X, rep = pickle.load(open(settle, 'rb'))
    S, N, _ = X.shape
    surf = SF.Surface(SF.load_head(head))
    F = SF.build(surf)
    tri = F['landmarks']['trichion']
    roots = X[:, 0]
    step = np.linalg.norm(X[0, 1] - X[0, 0])
    w, u = section_weight(roots, tri)
    touched = w > 1e-3
    bangs = [resample(c, step) for c in creator_bangs(style)]
    sdf = RP.stage_sdf(head)
    lines = [X[i] for i in range(S)]
    for side in (-1, 1):
        # each side combs its own roots to the creator's strands on that side (no mirror: a mirrored set would meet
        # the other side's own solved flow with a step at the band's outer edge)
        Cs = sorted([c for c in bangs if np.sign(c[-1, 0]) == side], key=lambda c: abs(c[-1, 0]))
        for i in np.where(touched & (np.sign(roots[:, 0]) == side))[0]:
            d0 = X[i, 1] - X[i, 0]; d0 /= np.linalg.norm(d0)
            B = comb(roots[i], d0, strand_at(Cs, u[i]), step)
            lines[i] = blend_line(X[i], B, w[i], step)
    for i in np.where(touched)[0]:
        l = lines[i]
        for _ in range(3):
            dd, g = HR._sample(sdf, l)
            g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
            push = np.maximum(CLEAR_MM * MM - dd, 0.0); push[0] = 0
            l = l + g * push[:, None]
        lines[i] = l
    lines, pulled = pull_aside(lines, roots, w, F['landmarks'])
    lines, n_eye = eye_cut(lines, F['landmarks'])
    M = max(len(l) for l in lines)
    out_X = np.full((S, M, 3), np.nan)
    for k, l in enumerate(lines):
        out_X[k, :len(l)] = l
    lens = np.array([arc(lines[i])[-1] / MM for i in np.where(w > 0.5)[0]])
    info = dict(mode='field', blend_mm=BLEND_MM, eye_cut=n_eye, pulled_aside=[int(i) for i in pulled], touched=int(touched.sum()), bang_core=int((w > 0.99).sum()),
                length_mm_core=np.percentile(lens, [5, 50, 95]).round(0).tolist(),
                continuity=gauges(lines, roots, touched), bare={k: v for k, v in crown_bare(lines, sdf, roots, touched, np.full(S, TOTAL_HAIRS / S)).items() if k != 'bare_cells'},
                section=dict(depth_mm=SECTION_DEPTH_MM, half_width_mm=SECTION_HALF_MM))
    pickle.dump((out_X, dict(rep, curtain=info)), open(os.path.join(out, 'settle-curtain.pkl'), 'wb'))
    np.savez_compressed(os.path.join(out, 'fibres.npz'), paths=out_X.astype(np.float32),
                        hairs=np.full(S, TOTAL_HAIRS / S, np.float32), bang=w.astype(np.float32))
    json.dump(info, open(os.path.join(out, 'curtain.json'), 'w'), indent=1)
    print(json.dumps(info))


if __name__ == '__main__':
    main()
