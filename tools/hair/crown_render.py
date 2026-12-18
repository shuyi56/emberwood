"""The crown, looked at: before and after renders from the same cameras, and section cuts through the whorl (John
2026-12-18, the low ponytail's cross at the crown: "the hair is saying it wants a crown whorl").

    python3 tools/hair/crown_render.py HEAD.json.gz OUT NAME=LINES.npz [NAME=LINES.npz ...] [--children N] [--size PX]

LINES: a style's lines (low_pony.py's pony-lines.npz: P, n). Each is drawn as child hairs with render.py's fibre
renderer (never the guides as rods), clay and full, from three cameras on the crown: the back (level), the back from
55 deg above, and straight down. The head part of a low ponytail is held as brushed in the Blender settle
(blender_settle --hold-len), so the crown in the lines is the crown after the settle; only the tail would move.

Section cuts: two cuts through the whorl (across the pull and along it). Along each, the hair's outer surface (the
98th percentile height of the child hairs over the skin within 2 mm of the cut) and the hair count over the skin.
A cross or a bald spot is a dip in both.

Stages cached on their own inputs (stage_cache): the scalp field, each style's children, each view.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render as RD  # noqa: E402
import scalp_field as SF  # noqa: E402
import stage_cache as SC  # noqa: E402

MM = SF.MM
VIEWS = (('back', 180, 0.0), ('back-above', 180, 55.0), ('top', 180, 89.0))
HALF = 0.36                     # TOOL: the close-up's half-width round the crown (HH)
CUT_MM = 90.0                   # TOOL: each cut runs this far either side of the whorl
EL = 0.0


def view_basis(az_deg):
    """render.view_basis, tilted down by EL degrees (the camera above the head looking down at the crown)."""
    a = math.radians(az_deg); e = math.radians(EL)
    fh = np.array([-math.sin(a), math.cos(a), 0.0]); right = np.array([math.cos(a), math.sin(a), 0.0])
    fwd = math.cos(e) * fh + math.sin(e) * np.array([0, 0, -1.0])
    up = math.cos(e) * np.array([0, 0, 1.0]) + math.sin(e) * fh
    return right, up, fwd


def lines_to_groom(path, total):
    d = np.load(path); P = d['P'].astype(float); n = d['n']; st = np.r_[0, np.cumsum(n)]
    Y = np.zeros((len(n), 46, 3))
    for i in range(len(n)):
        g = P[st[i]:st[i + 1]]; sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
        t = np.linspace(0, sl[-1], 46)
        Y[i] = np.c_[[np.interp(t, sl, g[:, k]) for k in range(3)]].T
    return dict(roots=Y[:, 0], X=Y, total=total)


def section(surf, paths, w, along_dir):
    """Outer height (98th percentile) and the hair count over the skin, by position along a cut through w."""
    nw = SF.unit(w - SF.CENTRE)
    t = SF.unit(along_dir - (along_dir @ nw) * nw)
    pn = np.cross(nw, t)                                    # the cut's plane normal
    X = paths.reshape(-1, 3)
    m = (np.abs((X - w) @ pn) < 2 * MM) & (np.linalg.norm(X - w, axis=1) < (CUT_MM + 20) * MM) & (X[:, 2] > 0.6)
    X = X[m]
    h = -surf.depth(X) / MM
    s = ((X - w) @ t) / MM
    bins = np.arange(-CUT_MM, CUT_MM + 1e-9, 4.0)
    outer, count = [], []
    for b0 in bins[:-1]:
        k = (s >= b0) & (s < b0 + 4)
        outer.append(np.percentile(h[k], 98) if k.sum() > 5 else 0.0)
        count.append(int(k.sum()))
    return 0.5 * (bins[1:] + bins[:-1]), np.array(outer), np.array(count)


def main():
    global EL
    a = sys.argv[1:]
    nch = int(a[a.index('--children') + 1]) if '--children' in a else 20000
    size = int(a[a.index('--size') + 1]) if '--size' in a else 600
    for f in ('--children', '--size'):
        if f in a:
            i = a.index(f); a = a[:i] + a[i + 2:]
    head, out = a[0], a[1]
    styles = [s.split('=', 1) for s in a[2:]]
    os.makedirs(out, exist_ok=True); cache = os.path.join(out, 'cache')
    hk = SC.arr_key(SF.load_head(head))
    RD.HEAD_CLOUD = SF.load_head(head)
    surf = SF.Surface(RD.HEAD_CLOUD)
    F = SC.cached(cache, 'scalp', (hk, SC.file_key(SF.__file__)), lambda: SF.build(surf))
    RD.SCALP_F = F
    import mannequin as MQ
    body = MQ.body_table()
    w = F['whorl']
    RD.view_basis = view_basis
    total = 90826.0
    from PIL import Image
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    rows, cuts = [], {}
    for name, path in styles:
        Gm = lines_to_groom(path, total)
        paths, share = SC.cached(cache, 'children-' + name, (SC.arr_key(Gm['X']), nch, SC.file_key(RD.__file__)),
                                 lambda: RD.grow_children(F, Gm, nch))
        hpc = total * share
        row = []
        for vn, az, el in VIEWS:
            EL = el
            r_, u_, _ = view_basis(az)
            cu, cv_ = w @ r_, w @ u_
            box = (cu - HALF, cu + HALF, cv_ - HALF, cv_ + HALF)
            def draw():
                imgs = []
                for mode in ('clay', 'full'):
                    cv = RD.Canvas(size, az, box)
                    bg, zb = RD.clay_backdrop(cv, surf, body, mode)
                    imgs.append((RD.to_srgb(RD.render_hair(cv, paths, mode, bg, zb, hpc)) * 255).astype(np.uint8))
                return imgs
            imgs = SC.cached(cache, 'view-%s-%s' % (name, vn), (SC.arr_key(paths), size, box, el, SC.file_key(RD.__file__)), draw)
            row.append(imgs)
        rows.append((name, row))
        back = np.array([0, 1.0, 0]); side = np.array([1.0, 0, 0])
        cuts[name] = (section(surf, paths, w, side), section(surf, paths, w, back))
    # sheets: one per mode, styles as rows, views as columns
    for mi, mode in enumerate(('clay', 'full')):
        img = np.concatenate([np.concatenate([r[mi] for r in row], 1) for _, row in rows], 0)
        Image.fromarray(img).save(os.path.join(out, 'crown-%s.png' % mode))
    fig, axs = plt.subplots(2, 2, figsize=(14, 8))
    for name, (c1, c2) in cuts.items():
        for col, (ttl, c) in enumerate((('across the pull (character right to left)', c1), ('along the pull (front to back)', c2))):
            axs[0, col].plot(c[0], c[1], label=name); axs[1, col].plot(c[0], c[2], label=name)
            axs[0, col].set_title('outer surface over the skin, ' + ttl); axs[1, col].set_title('child hair points in the cut, ' + ttl)
    for ax in axs.ravel():
        ax.axvline(0, color='g', lw=0.8); ax.legend(); ax.grid(alpha=0.3); ax.set_xlabel('mm from the whorl')
    axs[0, 0].set_ylabel('mm'); fig.tight_layout(); fig.savefig(os.path.join(out, 'crown-sections.png'), dpi=80)
    rep = {n: dict(across_min_outer_mm=round(float(c1[1][np.abs(c1[0]) < 40].min()), 1),
                   along_min_outer_mm=round(float(c2[1][np.abs(c2[0]) < 40].min()), 1),
                   across_min_count=int(c1[2][np.abs(c1[0]) < 40].min()), along_min_count=int(c2[2][np.abs(c2[0]) < 40].min()))
           for n, (c1, c2) in cuts.items()}
    rep['stages'] = SC.report()
    import json
    json.dump(rep, open(os.path.join(out, 'crown.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
