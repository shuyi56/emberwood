"""h19: the bang's ends as a haircut, not a gather (John on h18: "you don't just gather, you need to cut").

    python3 blender/hair/curtain/cut.py GUIDES.npz OUT.npz [--map OUT.png]

How a curtain bang is cut (sources named in the thread):
  * Each side of the triangle is combed into one piece and over-directed across the face, to the far end of the
    opposite brow (Free Salon Education, "Everything you need to know about cutting bangs") or the opposite cheekbone
    (Behind the Chair, "The cheekbone guide"), flat, medium tension, and cut "vertical to the wall".
  * Released, the hair nearest the part and the front is shortest and the length grows toward the outside: "the
    center is the shortest, and the ends fall longer" (Sam Villa, twist-cut fringe). Over-directing "saves length".
  * The line is then point-cut (chipped into, shears at 45 deg; Sam Villa) so the edge is soft, not blunt; shallow
    cuts soften, deep ones take weight (Sam Villa, "How to point cut").

Model: the section is combed flat over the skin toward T, the opposite brow's tail, pinched there, and cut a fixed
distance C past the pinch, square to the held section (vertical to the wall). Each hair's length is then its skin
path from the root to T, plus C. C is set so the shortest hair (the front of the part, nearest T) keeps the innermost
guide's length, the length John approved in g16. The point cut takes a V notch off each hair by its place across the
pinched ribbon (RIBBON_MM wide, the hair's order across it kept from the roots): one notch per SNIP_MM, up to
POINT_MM deep, each notch's depth random in [0.5, 1] (seeded). POINT_MM is not from a cited number (the sources give
no depth): experimental, a shallow cut, about a quarter of the 25 mm brush radius.
"""
import argparse, json, os, sys
import numpy as np

HC = np.array([0.0, 0.0, 0.62]) * 0.219           # head centre (m), guides.HC in metres
BROW_TAIL_X_MM = 50.0     # the brow's tail: 7 mm past the eyeball's lateral edge (43 mm on this head)
BROW_Z_MM = 139.0         # brow height: 10 mm over the eye opening's top (0.589 HH = 129 mm)
SNIP_MM, POINT_MM, RIBBON_MM, SEED = 3.0, 6.0, 25.0, 20261219     # RIBBON_MM: a section pinched between two fingers
NS = 120
FRONT_LEN_MM = 191.2     # h19: the front-of-part guide's length in g17 (John's approved g16 inner length)
# h20: calibrate on the longest hair instead: the apex hair keeps the photo bell's full length to its flick tip (the
# g17 outer guide, 246 mm), since the bell's outline is the ground truth and the guides no longer carry the flick
# h20b: 246 mm put the longest tip at z 22 mm, 52 mm under the photo's flick tip (z 74 mm), because a straight fall
# plus an end curl hangs lower than the bell's own curve. The apex hair is shortened by 52 / cos 16 deg (the fall's
# lean) = 54 mm, to 192 mm, so the longest tip lands at the photo's flick height. Check: the shortest hair then ends
# about 54 mm higher, near the cheekbone, which is where straight-hair curtain bangs start (Curl Centric:
# "cheekbone height or just below").
# Result: the longest tips rose to z 62 to 69 mm, but the 80 mm curl then starts near the brow on the shortest hairs
# (140 mm) and they flick out at eye level: worse. Reverted to 246 mm; the next step is the curl's length, not this.
CALIBRATE, OUTER_LEN_MM = 'apex', 246.0


def surface_paths(mesh, roots, T):
    t = np.linspace(0, 1, NS)
    L = roots[:, None, :] * (1 - t)[None, :, None] + T[None, None, :] * t[None, :, None]
    flat = L.reshape(-1, 3)
    D = flat - HC; D /= np.linalg.norm(D, axis=1)[:, None]
    far = HC + D * 0.5                                   # 50 cm out, then back onto the skin along the same ray
    idx, ri, loc = mesh.ray.intersects_id(far, -D, multiple_hits=False, return_locations=True)
    P = flat.copy(); P[ri] = loc
    return P.reshape(len(roots), NS, 3)


def _unused_length_to_plane(P, x_cut, sd):
    """Skin path length from the root to where the comb line crosses x = x_cut (it runs toward -sd)."""
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2); s = np.c_[np.zeros(len(P)), np.cumsum(seg, 1)]
    x = sd * P[:, :, 0]; xc = sd * x_cut                 # falls along the path
    out = np.full(len(P), np.nan); zc = np.full(len(P), np.nan)
    for i in range(len(P)):
        j = np.where(x[i] <= xc)[0]
        if not len(j): continue
        j = j[0]
        if j == 0: out[i] = 0; zc[i] = P[i, 0, 2]; continue
        f = (x[i, j - 1] - xc) / (x[i, j - 1] - x[i, j])
        out[i] = s[i, j - 1] + f * (s[i, j] - s[i, j - 1]); zc[i] = P[i, j - 1, 2] + f * (P[i, j, 2] - P[i, j - 1, 2])
    return out, zc


def main():
    import trimesh
    ap = argparse.ArgumentParser(); ap.add_argument('guides'); ap.add_argument('out'); ap.add_argument('--map')
    a = ap.parse_args()
    d = dict(np.load(a.guides))
    mesh = trimesh.Trimesh(d['head_v'], d['head_f'], process=False)
    G, S, R = d['guides'], d['side'], d['roots']
    glen = np.array([np.linalg.norm(np.diff(g[np.isfinite(g[:, 0])], axis=0), axis=1).sum() for g in G])
    CR, CS = d['child_roots'], d['child_side']
    rng = np.random.default_rng(SEED)
    child_len = np.zeros(len(CR)); child_notch = np.zeros(len(CR)); child_cut = np.zeros(len(CR)); info = {}
    for sd in (-1, 1):
        T = np.array([-sd * BROW_TAIL_X_MM, -200.0, BROW_Z_MM]) / 1000
        T = surface_paths(mesh, T[None], T[None])[0, 0]     # T on the skin of the brow
        gi = np.where(S == sd)[0]
        front = gi[np.argmin(np.abs(R[gi, 0]) * 10 + R[gi, 2])]    # the part's front root (smallest |x|, lowest)
        path = lambda roots: np.linalg.norm(np.diff(surface_paths(mesh, roots, T), axis=1), axis=2).sum(1)
        apex = gi[np.argmax(R[gi, 2])]
        C = (OUTER_LEN_MM / 1000 - path(R[apex][None])[0]) if CALIBRATE == 'apex' else (FRONT_LEN_MM / 1000 - path(R[front][None])[0])
        m = CS == sd
        L = path(CR[m]) + C
        # place across the pinched ribbon: the root's offset square to its comb line's mean direction, in the front view
        dirn = T[[0, 2]] - CR[m][:, [0, 2]].mean(0); dirn /= np.linalg.norm(dirn); perp = np.array([-dirn[1], dirn[0]])
        w = CR[m][:, [0, 2]] @ perp; w = (w - w.min()) / (w.max() - w.min()) * RIBBON_MM / 1000
        u = w / (SNIP_MM / 1000)
        k = np.floor(u).astype(int); fr = u - k
        depth = rng.uniform(0.5, 1.0, k.max() + 2)[k] * POINT_MM / 1000
        notch = depth * (1 - np.abs(2 * fr - 1))
        Lc = L - notch
        x_cut = C
        child_notch[m] = notch; child_cut[m] = L
        # each child's own guide length (its nearest guide root), so the map says where the cut is reached
        near = gi[np.argmin(np.linalg.norm(CR[m][:, None, :] - R[gi][None], axis=2), axis=1)]
        child_len[m] = Lc
        info[str(sd)] = dict(past_pinch_mm=round(x_cut * 1000, 1), front_guide_len_mm=round(glen[front] * 1000, 1),
                             cut_len_mm=[round(float(np.nanmin(Lc) * 1000), 1), round(float(np.nanmedian(Lc) * 1000), 1), round(float(np.nanmax(Lc) * 1000), 1)],
                             guide_len_mm=[round(float(glen[gi].min() * 1000), 1), round(float(glen[gi].max() * 1000), 1)],
                             share_cut_reached=round(float(np.mean(Lc < glen[near])), 3))
    # Blender trims each hair to min(cut, its own length) less its notch: where the photo's flick ends before the cut
    # (the outer corner's hair), the photo's outline wins (CLAUDE.md hair rule 4) and the point cut still softens it
    d['child_len'] = child_len; d['child_cut'] = child_cut; d['child_notch'] = child_notch
    np.savez_compressed(a.out, **d)
    print(json.dumps(info))
    if a.map:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        sc = ax.scatter(CR[:, 0] * 1000, CR[:, 2] * 1000, c=child_len * 1000, s=3, cmap='viridis')
        plt.colorbar(sc, label='cut length (mm)'); ax.set_aspect('equal'); ax.set_xlabel('x mm'); ax.set_ylabel('z mm')
        ax.set_title('h19 cut length by root (front view of the scalp)')
        plt.tight_layout(); plt.savefig(a.map, dpi=90)


if __name__ == '__main__':
    main()
