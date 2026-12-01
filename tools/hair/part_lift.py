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


# The natural part, no tie (John, 2026-12-01: "Get rid of the tie and show how it naturally parts"). Each hair leaves
# its root away from the part and runs over the skin along v = the skin's share of (side * LAT + down): on top of the
# head, where down points into the skin, the push to the side wins and the hair crosses away from the part; down the
# sides it turns to fall. That is its start; from where the skin turns under (the widest point) it hangs plumb as in
# loose_hang, and the hang (hang_rods, loose_hang's settings) settles every strand under gravity on the head and the
# shoulders. The root lift is the part's own (PART). Lengths: the loose hang's (431 mm median, MEASURED there), each
# root its own share of NAT_LEN_MM. Behind the crown the push to the side fades out (PART['back']) and the hair
# is pushed back instead, so the back of the head has no part (round 1 split down the back seam).
NAT_LAT = 1.5                   # DRAFT: the push to the side against the pull down
NAT_LEN_MM = (380.0, 460.0)
NAT_SEG_MM = 2.5               # the hang's step (loose_hang's 5 mm held the root's direction over 5 mm only)
NAT_SET_MM = (20.0, 45.0)      # the root set: full over the first 20 mm, gone by 45 (Iben et al. 2019, as hang_rods)
NAT_END_Z = -0.36              # MEASURED on the mannequin: its side radius rises from 0.27 to 0.39 HH between z -0.3
                                # and -0.4 (the shoulder's top). Shoulder length: each hair cut where it reaches here
                                # (John, 2026-12-01: "Shoulder length hair at 1500"). None: NAT_LEN_MM
NAT_END_STAGGER_MM = 15.0       # DRAFT: each root's own share of this lower, so the ends are not one straight cut
NAT_N = (900, 600)             # strands: over the whole scalp, and more in the front (about 3 minutes a round)
NAT_SET_W = 0.3                # the set's pull per pass (DRAFT)
NAT_LIFT = dict(lift_mm=7.0, elev_deg=60.0)    # DRAFT: the root's lift with no tie, by eye against John's photo
NAT_FACE_TH = 0.95              # rad round the head from the front: hair rooted in front of the ear keeps crossing the
                                # skin to the side until it is past the face's edge, so it falls beside the face, not
                                # over it (round 1 of this test: the front hair hung straight down over the face)


def natural_starts(B, roots, head, sg):
    import gzip
    import bang_comb as BC
    import loose_hang as LH
    import stage_cache as SC
    surf = B['surf']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    u = SC.unit_hash(SC.point_keys(roots), 41)
    L = (NAT_LEN_MM[0] + (NAT_LEN_MM[1] - NAT_LEN_MM[0]) * u) * MM
    n = np.maximum((L / sg).astype(int) + 1, 4)
    N = int(n.max())
    X0 = np.zeros((len(roots), N, 3))
    t = np.arange(N) * sg
    s0 = NAT_LIFT['lift_mm'] / np.tan(np.radians(NAT_LIFT['elev_deg']))
    for k, r in enumerate(roots):
        side = 1.0 if r[0] >= SF.AXIS[0] else -1.0
        U = PF.unit(r - SF.CENTRE)
        wl = 1 - PF.sm(PART['back'][0], PART['back'][1], U[1])     # (behind the crown no part: the hair falls back)
        back = 0.6 * (1 - wl)
        walk = [r]
        for _ in range(200):                            # (1 mm steps over the skin)
            q = surf.point(U[None])[0]
            nq = surf.normals(U[None])[0]
            th_q = abs(SF.theta(q[None])[0])
            if nq[2] < 0.25 and len(walk) > 3 and (q[1] > SF.AXIS[1] or th_q > NAT_FACE_TH):
                break
            v = np.array([side * NAT_LAT * wl, back, -1.0])
            v = v - (v @ nq) * nq
            q2 = q + PF.unit(v) * MM
            U = PF.unit(q2 - SF.CENTRE)
            walk.append(surf.point(U[None])[0])
        walk = np.array(walk)
        th = SF.theta(walk[-1:])[0]
        z = walk[-1, 2] - np.linspace(0, 1.6 * L[k] + 0.05, 400)
        Sk, d = BC._on_skin(surf, np.full_like(z, th), z)
        rho = np.hypot(Sk[:, 0] - SF.AXIS[0], Sk[:, 1] - SF.AXIS[1])
        rho = np.maximum(rho, np.hypot(walk[-1, 0] - SF.AXIS[0], walk[-1, 1] - SF.AXIS[1]))
        rho = np.maximum.accumulate(np.maximum(rho, np.where(z < 0.2, LH.body_radius(body, np.full_like(z, th), z), 0)))
        Sk = np.c_[SF.AXIS[0] + rho * d[:, 0], SF.AXIS[1] + rho * d[:, 1], z]
        q = np.r_[walk, Sk[1:]]
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        nrm = PF.unit(q - SF.CENTRE)
        nrm[len(walk):] = np.c_[d[1:, 0], d[1:, 1], np.zeros(len(d) - 1)]
        nrm[:len(walk)] = surf.normals(PF.unit(walk - SF.CENTRE))
        slm = sl / MM                                   # (mm: round 3 divided heads by mm, so the lift was 0.1 mm and the start lay on the skin)
        lift = (NAT_LIFT['lift_mm'] * (1 - np.exp(-slm / max(s0, 1e-6))) * (1 - 0.7 * PF.sm(20.0, 70.0, slm)) + 1.5) * MM
        q = q + nrm * lift[:, None]
        q[0] = r
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        if NAT_END_Z is not None:                       # (cut where the start reaches the shoulder line, each its own share lower)
            ze = NAT_END_Z - NAT_END_STAGGER_MM * MM * u[k]
            j = np.where(q[:, 2] < ze)[0]
            if len(j):
                L[k] = min(L[k], s[j[0]])
                n[k] = max(int(L[k] / sg) + 1, 4)
        X0[k] = np.c_[[np.interp(t, s, q[:, c]) for c in range(3)]].T
    return X0, n, L


def natural(B, sel, head, cache):
    import loose_hang as LH
    import root_solve as RS
    import stage_cache as SC
    import inspect
    import hair_volume as HV
    roots = np.array([B['P'][i] for i, r, sg in sel])
    hairs = np.array([B['hairs'][i] for i, r, sg in sel])
    sg = NAT_SEG_MM * MM
    X0, n, L = SC.cached(cache, 'natstart', (SC.arr_key(roots), sg, sorted(PART.items()), sorted(NAT_LIFT.items()), NAT_LAT, NAT_LEN_MM,
                                             SC.src_key(inspect.getsource(natural_starts))),
                         lambda: natural_starts(B, roots, head, sg), keep=2)
    import gzip
    body = json.load(gzip.open(head))['bodies']['mannequin']
    hsdf = LH.body_sdf(B['surf'], body, cache, SC.arr_key(B['surf'].u, B['surf'].r))
    Lp = dict(LH.LOOSE, seg_mm=NAT_SEG_MM)
    # The root set (John, 2026-12-01: "why is hair falling and not standing ... at the roots"). The hang pins a strand's
    # first two nodes only, one step (5 mm) of its leaving direction; past that its rest shape is straight and gravity
    # laid the lift flat on the scalp (round 1: the top lay on the skin). A blow-dried root is a set, not a pin: each
    # node is drawn to its styled place by a weight, 1 over the first NAT_SET_MM[0] from the root and 0 past
    # NAT_SET_MM[1] (hang_rods `styled`, after Iben et al. 2019's soft constraint to the groom: "weight the first
    # 45 mm from the root, what a blow-dried set holds"), and kept at least its styled height off the skin there
    # (hang_rods `floor`, Iben et al.'s scalp-relative constraint). The step is NAT_SEG_MM so the lift, which rises over
    # its first 5 to 10 mm, is held by more than one segment.
    arc = np.arange(X0.shape[1])[None] * sg * np.ones((len(n), 1))
    wset = 1 - PF.sm(NAT_SET_MM[0] * MM, NAT_SET_MM[1] * MM, arc)
    d0 = RS.HR._sample(hsdf, X0.reshape(-1, 3))[0].reshape(X0.shape[:2])
    styled = (X0, wset * NAT_SET_W)
    floor = (np.maximum(d0, 0) * wset, 1.0)
    Xr, rep = SC.cached(cache, 'nathang', (SC.arr_key(X0, n, hairs), sorted(Lp.items()), HV.PACKING, NAT_SET_MM, NAT_SET_W, SC.src_key(open(RS.HR.__file__).read())),
                        lambda: RS.HR.solve(X0, n, hsdf, sg, hairs=hairs, passes=Lp['passes'], gravity=Lp['gravity'], bend=Lp['bend'],
                                            bend_tip=Lp['bend_tip'], clear=Lp['clear_mm'] * MM, friction=Lp['friction'],
                                            fill_rest=HV.PACKING, fill_voxel=Lp['fill_voxel_mm'] * MM, mm=MM, styled=styled, floor=floor,
                                            log=lambda m: print(m, file=sys.stderr)), keep=2)
    dr = RS.HR._sample(hsdf, Xr.reshape(-1, 3))[0].reshape(Xr.shape[:2])
    top = np.array([B['part_w'][i] > 0.5 for i, r, sg_ in sel])
    for nm, D in (('start', d0), ('settled', dr)):
        rep['off_skin_mm_top_at_5_10_20_40_' + nm] = [round(float(np.median(D[top, int(round(v * MM / sg))] / MM)), 1) for v in (5, 10, 20, 40)]
    return Xr, n, hairs, rep


def render_natural(B, Xr, n, hairs, out, head, size=750, name='natural-part'):
    import gzip
    from PIL import Image
    import render as RD
    import ponytail_render as PR
    RD.HEAD_CLOUD = SF.load_head(head)
    RD.SCALP_F = B['F']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    paths = np.array([PR.resample(Xr[k, :n[k]]) for k in range(len(n))])
    H = np.full(len(paths), RENDER_HAIRS)
    rows = []
    for box, azs in (((-1.0, 1.0, -0.9, 1.2), (0, 45, 90, 180)), ((-0.45, 0.45, 0.55, 1.15), (0, 30, 90, 180))):
        row = []
        for az in azs:
            cv = RD.Canvas(size, az, box)
            bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
            row.append((RD.to_srgb(RD.render_hair(cv, paths, 'full', bg, zb, H)) * 255).astype(np.uint8))
        rows.append(np.concatenate(row, 1))
    w = min(r.shape[1] for r in rows)
    Image.fromarray(np.concatenate([r[:, :w] for r in rows], 0)).save(os.path.join(out, name + '.png'))


def scalp_sample(B, n, seed=11):
    """n roots over the whole scalp, even by hair count, and every root of the front's sample kept too."""
    a = np.where(B['hairs'] > 0)[0]
    rng = np.random.default_rng(seed)
    ii = rng.choice(a, size=min(n, len(a)), replace=False, p=B['hairs'][a] / B['hairs'][a].sum())
    return [(int(i), 0, int(np.sign(B['P'][i, 0] - SF.AXIS[0]))) for i in ii]


SCALP_MM = 50.0                 # how much of each hair the scalp view draws, from its root


def scalp_paths(B, length_mm=SCALP_MM, step_mm=1.0):
    """Every root's hair over its first length_mm as the part lays it (natural_starts' rule: away from the part over
    the skin, lifted at the root, the back of the head falling back), with no gravity and no settle: the parting
    alone (John, 2026-12-01: "Show me a full head no gravity solve ... only want to see the scalp parting line").
    All roots at once, step_mm steps."""
    surf, P = B['surf'], B['P']
    side = np.where(P[:, 0] >= SF.AXIS[0], 1.0, -1.0)
    U = PF.unit(P - SF.CENTRE)
    wl = 1 - PF.sm(PART['back'][0], PART['back'][1], U[:, 1])
    back = 0.6 * (1 - wl)
    k = int(length_mm / step_mm) + 1
    W = np.zeros((len(P), k, 3)); Nn = np.zeros_like(W)
    for j in range(k):
        q = surf.point(U); nq = surf.normals(U)
        W[:, j] = q; Nn[:, j] = nq
        v = np.c_[side * NAT_LAT * wl, back, -np.ones(len(P))]
        v = v - (v * nq).sum(1, keepdims=True) * nq
        U = PF.unit(q + PF.unit(v) * step_mm * MM - SF.CENTRE)
    W[:, 0] = P
    slm = np.arange(k) * step_mm
    s0 = NAT_LIFT['lift_mm'] / np.tan(np.radians(NAT_LIFT['elev_deg']))
    lift = (NAT_LIFT['lift_mm'] * (1 - np.exp(-slm / s0)) * (1 - 0.7 * PF.sm(20.0, 70.0, slm)) + 0.5) * MM
    lift[0] = 0
    return W + Nn * lift[None, :, None]


DEPTH = dict(px=1.0 / 750, light=(-0.8, -0.35, 0.28), shadow=2.4, ao_mm=7.0, ao_floor=0.25, root_mm=22.0, root_floor=0.45, tone=0.18)


def with_depth(RD, surf):
    """Depth cues for a closed sheet of near-parallel hair seen from outside (John, 2026-12-01: "Better shading to make
    the depth more visible"). The page's own look is flat there: the sheet is lit by one steep key, so it is one tone.
      * a raking light, low and from the side (DEPTH['light']), so each strand's shadow falls on its neighbours;
      * the hair's shadow on itself taken harder (DEPTH['shadow'] power of the deep shadow's transmittance);
      * occlusion by height: a hair lying on the skin is darker than one lying on the others (Scheuermann 2004's
        per-vertex ambient occlusion for hair; here the skin's distance, ao_floor at the skin to 1 at ao_mm)."""
    RD.LIGHT0 = np.array(DEPTH['light'])
    orig = RD.shade

    def shade(P, T, along, view, mode, shadow):
        h = np.maximum(-surf.depth(P), 0) / MM
        ao = DEPTH['ao_floor'] + (1 - DEPTH['ao_floor']) * PF.sm(0.0, DEPTH['ao_mm'], h)
        # root to tip: the root sits in the stack and is dark, the hair brightens as it comes out of it (the page's own
        # ROOT_DARK, hair-fidelity.js); and each strand its own tone so neighbours read as separate hairs
        rt = DEPTH['root_floor'] + (1 - DEPTH['root_floor']) * PF.sm(0.0, DEPTH['root_mm'] * MM, along * DEPTH['px'])   # (along: pixels from the root)
        k = np.floor(P * 4000).astype(np.int64)
        tn = 1 + DEPTH['tone'] * (2 * ((k[:, 0] * 73856093 ^ k[:, 1] * 19349663 ^ k[:, 2] * 83492791) % 997) / 997.0 - 1)
        return orig(P, T, along, view, mode, shadow ** DEPTH['shadow']) * (ao * rt * tn)[:, None]
    RD.shade = shade
    return orig


def render_scalp(B, out, head, size=750, name='scalp-part', depth=True):
    import gzip
    from PIL import Image
    import render as RD
    RD.HEAD_CLOUD = SF.load_head(head)
    RD.SCALP_F = B['F']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    paths = scalp_paths(B)
    H = np.maximum(B['hairs'], 1e-3)
    orig = with_depth(RD, B['surf']) if depth else None
    rows = []
    for box, azs in (((-0.62, 0.62, 0.2, 1.2), (0, 45, 90, 180)), ((-0.4, 0.4, 0.7, 1.15), (0, 30, 90, 150))):
        row = []
        for az in azs:
            cv = RD.Canvas(size, az, box)
            DEPTH['px'] = cv.px
            bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
            row.append((RD.to_srgb(RD.render_hair(cv, paths, 'full', bg, zb, H)) * 255).astype(np.uint8))
        rows.append(np.concatenate(row, 1))
    w = min(r.shape[1] for r in rows)
    Image.fromarray(np.concatenate([r[:, :w] for r in rows], 0)).save(os.path.join(out, name + '.png'))
    if orig:
        RD.shade = orig
    return len(paths)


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
    if '--scalp' in a:
        print('scalp roots: %d' % render_scalp(B, out, head), file=sys.stderr)
    if '--natural' in a:
        cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
        sel_n = list({i: x for x in scalp_sample(B, NAT_N[0]) + front(B, NAT_N[1]) for i in [x[0]]}.values())
        Xr, n, hairs, hrep = natural(B, sel_n, head, cache)
        rep['natural'] = {k: v for k, v in hrep.items() if k in ('strands', 'moved_mm', 'inside') or k.startswith('off_skin')}
        render_natural(B, Xr, n, hairs, out, head)
    json.dump(rep, open(os.path.join(out, 'part.json'), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))


if __name__ == '__main__':
    main()
