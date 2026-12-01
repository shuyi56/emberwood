"""A centre part and its root lift, tested on a few strands before any full hair (John, 2026-12-01: "Get the parting
and lift correct test on few strands first and research how to do part and lift").

    python3 tools/hair/part_lift.py HEAD.json.gz OUT_DIR [--field-cache DIR]

It sets ponytail_flow.PART (see the note there for the model and its sources), builds the flow field, and draws a few
strands from rows beside the part (ROWS_MM from the midline, STATIONS from the front hairline to the crown, both
sides) over the clay head from five cameras, with each strand's height off the skin along its length. Nothing is groomed,
solved or rendered as hair. Writes OUT_DIR/part-strands.png, part-lift.png and part.json (the gauges: the angle
each strand leaves the part at, its height off the skin along its length, strands that cross the midline or each
other).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
import ponytail_flow as PF  # noqa: E402

MM = SF.MM
# DRAFT, by eye against John's photo (the parted low pony, 2026-12-01): the hair leaves the part about 55 degrees off
# the way straight back at the front, the part stands about a centimetre high, and it closes behind the crown.
PART = dict(g=1.1, lift_mm=4.0, elev_deg=40.0, stack_mm=2.5, back=(-0.1, 0.45), side=(0.1, 0.8))
ROWS_MM = ((1.5, 6.0), (14.0, 20.0), (32.0, 40.0))
ROW_COL = ('#c2337a', '#2f6fb3', '#2c9c5a')
STATIONS = 7


def install():
    PF.PART = dict(PART)


def pick(B):
    """One root per row, station and side: the nearest root to the row's middle at that station along the part."""
    P = B['P']
    top = (B['basin'] == 0) & (B['part_w'] > 0.5)
    y = P[top, 1]
    ys = np.linspace(np.percentile(y, 3), np.percentile(y, 90), STATIONS)
    out = []
    for r, (a, b) in enumerate(ROWS_MM):
        for sgn in (-1, 1):
            for y0 in ys:
                dx = np.abs(sgn * (P[:, 0] - SF.AXIS[0]) / MM - 0.5 * (a + b))
                c = np.where(top & (sgn * (P[:, 0] - SF.AXIS[0]) > 0), dx + np.abs(P[:, 1] - y0) / MM, 1e9)
                out.append((int(np.argmin(c)), r, sgn))
    return out


def gauges(B, sel):
    rep = dict(strands=len(sel), rows_mm=ROWS_MM, part=PART)
    X, S = B['X'], B['S']
    ang, cross = [], 0
    for i, r, sgn in sel:
        d = S[i, 4] - S[i, 0]
        ang.append(np.degrees(np.arctan2(sgn * d[0], d[1])))            # 0: straight back, 90: straight out to the side
        cross += int((sgn * (S[i, :, 0] - SF.AXIS[0]) < -0.5 * MM).any())
    rep['leave_deg_from_back_by_row'] = [round(float(np.mean([a for a, (i, r, s) in zip(ang, sel) if r == k])), 1) for k in range(len(ROWS_MM))]
    rep['cross_midline'] = cross
    sl = B['rho0'][:, None] - B['rho']
    for k in range(len(ROWS_MM)):
        ii = [i for i, r, s in sel if r == k]
        rep['lift_mm_at_5_10_20_40_80_row%d' % k] = [round(float(np.mean([np.interp(v, sl[i], B['lift_mm'][i]) for i in ii])), 1) for v in (5, 10, 20, 40, 80)]
    # rank: on one side, a strand rooted nearer the part stays on the part's side of one rooted further out (in |x|
    # at the same y, read where both lines pass y = their roots' mean y + 30 mm)
    bad = 0
    for sgn in (-1, 1):
        for st in range(STATIONS):
            row = [(i, r) for (i, r, s) in sel if s == sgn][st::STATIONS]
            xs = []
            for i, r in row:
                yy = S[i, :, 1]
                j = int(np.argmin(np.abs(yy - (S[i, 0, 1] + 30 * MM))))
                xs.append(sgn * (S[i, j, 0] - SF.AXIS[0]))
            bad += int(any(xs[k] > xs[k + 1] for k in range(len(xs) - 1)))
    rep['rank_broken'] = bad
    return rep


def draw(B, sel, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    Pc = SF.load_head(PF.HEAD)
    Pc = Pc[Pc[:, 2] > 0.05]
    views = (('front', 0, 8), ('three-quarter', 40, 15), ('side', 90, 8), ('from above', 0, 70), ('back, from above', 180, 40))
    fig, axs = plt.subplots(1, len(views), figsize=(5 * len(views), 5.6), dpi=110)
    for ax, (title, az, el) in zip(axs, views):
        right, up, fwd = PF.camera(az, el)
        nrm = PF.unit(Pc - SF.CENTRE)
        o = np.argsort(Pc @ fwd)
        L = PF.unit(fwd + 0.5 * up - 0.4 * right)
        sh = np.clip(0.72 + 0.28 * (nrm @ L), 0.5, 1.0)
        vis = (nrm @ fwd) > -0.15
        ax.scatter((Pc @ right)[o][vis[o]], (Pc @ up)[o][vis[o]], c=np.c_[sh, sh, sh][o][vis[o]] * [0.86, 0.84, 0.82], s=16, linewidths=0, zorder=1)
        segs, cols, zs = [], [], []
        for i, r, sgn in sel:
            pts = B['X'][i]
            hid = PF.hidden(B['surf'], pts - B['surf'].normals(PF.unit(pts - SF.CENTRE)) * 0.0, fwd)
            x, y = pts @ right, pts @ up
            ok = np.where(~(hid[:-1] | hid[1:]))[0]
            segs.extend(np.stack([np.c_[x[ok], y[ok]], np.c_[x[ok + 1], y[ok + 1]]], axis=1)); cols.extend([ROW_COL[r]] * len(ok))
            zs.extend(0.5 * (pts[ok] + pts[ok + 1]) @ fwd)
        o = np.argsort(zs)
        ax.add_collection(LineCollection([segs[j] for j in o], colors=[cols[j] for j in o], linewidths=1.6, zorder=3))
        ax.scatter([B['T'] @ right], [B['T'] @ up], c='#e02020', s=40, zorder=5)
        ax.set_aspect('equal'); ax.set_xlim(-0.62, 0.62); ax.set_ylim(0.25, 1.2) if el < 30 else ax.set_ylim(-0.75, 0.75)
        ax.axis('off'); ax.set_title(title, fontsize=12)
    fig.suptitle('The part on a few strands: rows %s mm from the midline (pink, blue, green), red: the tie' % (ROWS_MM,), fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'part-strands.png')); plt.close(fig)
    # the lift: each strand's height off the skin along its own length (a section through the head would read the
    # skull's own rise toward the crown as lift)
    fig, ax = plt.subplots(1, 1, figsize=(8, 3.6), dpi=110)
    sl = B['rho0'][:, None] - B['rho']
    for i, r, sgn in sel:
        ax.plot(sl[i], B['lift_mm'][i], color=ROW_COL[r], lw=1.0, alpha=0.7)
    ax.set_xlim(0, 120); ax.set_ylim(0, 16); ax.set_xlabel('mm along the strand from its root'); ax.set_ylabel('mm off the skin')
    ax.set_title('Root lift at the part, every test strand', fontsize=10); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'part-lift.png')); plt.close(fig)


def render(B, sel, out, head, size=750, name='part-render'):
    """The test strands as hair on the clay head (render.py's own hair pass, as loose_hang's), from the front, the
    three-quarter and the side, the whole head over a close-up of the part. Each strand stands for RENDER_HAIRS."""
    import gzip
    from PIL import Image
    import render as RD
    import ponytail_render as PR
    RD.HEAD_CLOUD = SF.load_head(head)
    RD.SCALP_F = B['F']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    paths = np.array([PR.resample(B['X'][i]) for i, r, s in sel])
    H = np.full(len(paths), RENDER_HAIRS)
    rows = []
    for box in ((-0.62, 0.62, 0.2, 1.2), (-0.4, 0.4, 0.7, 1.15)):
        row = []
        for az in (0, 45, 90):
            cv = RD.Canvas(size, az, box)
            bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
            row.append((RD.to_srgb(RD.render_hair(cv, paths, 'full', bg, zb, H)) * 255).astype(np.uint8))
        rows.append(np.concatenate(row, 1))
    w = min(r.shape[1] for r in rows)
    Image.fromarray(np.concatenate([r[:, :w] for r in rows], 0)).save(os.path.join(out, name + '.png'))


RENDER_HAIRS = 12.0


def more(B, n, seed=5):
    """n roots beside the part, even by hair count, both sides: a thin layer, to see the part itself."""
    top = np.where((B['basin'] == 0) & (B['part_w'] > 0.3))[0]
    rng = np.random.default_rng(seed)
    ii = rng.choice(top, size=min(n, len(top)), replace=False, p=B['hairs'][top] / B['hairs'][top].sum())
    return [(int(i), 0, int(np.sign(B['P'][i, 0] - SF.AXIS[0]))) for i in ii]


def front(B, n, depth_mm=70.0, seed=9):
    """n roots of the tied hair within depth_mm of the front hairline, even by hair count: the front, filled in
    (John, 2026-12-01: "Add more strands to the front and show me")."""
    f = np.where((B['basin'] == 0) & (B['inside_mm'] < depth_mm) & (B['P'][:, 1] < 0))[0]
    rng = np.random.default_rng(seed)
    ii = rng.choice(f, size=min(n, len(f)), replace=False, p=B['hairs'][f] / B['hairs'][f].sum())
    return [(int(i), 0, int(np.sign(B['P'][i, 0] - SF.AXIS[0]))) for i in ii]


def main():
    a = sys.argv[1:]
    head, out = a[0], a[1]
    os.makedirs(out, exist_ok=True)
    PF.HEAD = head
    PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'cache')
    os.makedirs(PF.CACHE, exist_ok=True)
    import front_locks as FL
    FL.install()
    install()
    B = PF.build(head)
    sel = pick(B)
    rep = gauges(B, sel)
    draw(B, sel, out)
    if '--render' in a:
        render(B, sel, out, head)
        render(B, more(B, 600), out, head, name='part-render-600')
        fr = {i: (i, r, sg) for i, r, sg in more(B, 600) + front(B, 2400)}
        render(B, list(fr.values()), out, head, name='part-render-front')
        print('front render: %d strands' % len(fr), file=sys.stderr)
    json.dump(rep, open(os.path.join(out, 'part.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))


if __name__ == '__main__':
    main()
