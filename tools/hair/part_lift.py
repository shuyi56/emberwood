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
# The kept hairline strip pulled up off its roots, as John's bridal photo (2026-12-01: "Pull the hair up from the
# roots like the picture"): the face-framing pieces rise steeply from the hairline and stand off the head before
# they fall. Same model as the part's root lift (American Salon: dried at 90 degrees off the scalp for lift), set
# higher and held longer. DRAFT, by eye against the photo.
KEPT_LIFT = dict(lift_mm=15.0, elev_deg=75.0, hold_mm=45.0)
# (14 mm held 45 mm stood out as bristles when the strip began at the temple, round 7; from the part, the lift is spent
# on the arch over the forehead, as John marked on the photo: "You have to pull the hair up from the roots")
NAT_FALL_SPREAD = (7.0, 6.0, 30.0)   # mm: a falling hair's spread round the head, out from it, over this much fall
NAT_N = (900, 600)             # strands: over the whole scalp, and more in the front (about 3 minutes a round)
NAT_SET_W = 0.3                # the set's pull per pass (DRAFT)
NAT_LIFT = dict(lift_mm=7.0, elev_deg=60.0)    # DRAFT: the root's lift with no tie, by eye against John's photo
NAT_FACE_TH = 0.95              # rad round the head from the front: hair rooted in front of the ear keeps crossing the
                                # skin to the side until it is past the face's edge, so it falls beside the face, not
                                # over it (round 1 of this test: the front hair hung straight down over the face)


# NAT_AROUND: the walk's push to the side taken round the head's axis (the tangent at the node's own angle), not
# along x. Along x, on the temple and cheek the push lies across the skin's normal and is projected out, and front roots
# walked down over the cheek to the jaw (200 mm of walk) and hung in front of the face: 353 of 3,106 strands of the
# wavy's gravity solve, 2026-12-01. False: as before (the ponytail's solves)
NAT_AROUND = False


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
            if NAT_AROUND:                              # (the push to the side taken round the head, not along x)
                thq = SF.theta(q[None])[0]
                ra = PF.sm(0.12, 0.28, np.hypot(q[0] - SF.AXIS[0], q[1] - SF.AXIS[1]))   # (near the axis, on the top, the
                tx, ty = (1 - ra) + ra * np.cos(thq), ra * np.sin(thq)                    #  angle is undefined: along x there)
                pw = side * NAT_LAT * wl * (1 - PF.sm(NAT_FACE_TH, NAT_FACE_TH + 0.3, abs(thq)) * ra)   # (once past the face's
                v = np.array([pw * tx, pw * ty + back, -1.0])                                    #  edge, no more push round)
            else:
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
        # (NAT_LIFT 'drop', 'drop_mm': the share of the lift given up, and over what length; defaults as before.
        # Set 0 for hair blow-dried to hold its height round a big curve, the wavy's photo 2026-12-01)
        dr_, dm_ = NAT_LIFT.get('drop', 0.7), NAT_LIFT.get('drop_mm', (20.0, 70.0))
        lift = (NAT_LIFT['lift_mm'] * (1 - np.exp(-slm / max(s0, 1e-6))) * (1 - dr_ * PF.sm(dm_[0], dm_[1], slm)) + 1.5) * MM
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

    def shade(P, T, along, view, mode, shadow, **kw):      # (kw: render.shade's sky and child, passed through)
        h = np.maximum(-surf.depth(P), 0) / MM
        ao = DEPTH['ao_floor'] + (1 - DEPTH['ao_floor']) * PF.sm(0.0, DEPTH['ao_mm'], h)
        # root to tip: the root sits in the stack and is dark, the hair brightens as it comes out of it (the page's own
        # ROOT_DARK, hair-fidelity.js); and each strand its own tone so neighbours read as separate hairs
        rt = DEPTH['root_floor'] + (1 - DEPTH['root_floor']) * PF.sm(0.0, DEPTH['root_mm'] * MM, along * DEPTH['px'])   # (along: pixels from the root)
        k = np.floor(P * 4000).astype(np.int64)
        tn = 1 + DEPTH['tone'] * (2 * ((k[:, 0] * 73856093 ^ k[:, 1] * 19349663 ^ k[:, 2] * 83492791) % 997) / 997.0 - 1)
        return orig(P, T, along, view, mode, shadow ** DEPTH['shadow'], **kw) * (ao * rt * tn)[:, None]
    RD.shade = shade
    return orig


# The front sections (John, 2026-12-01: "Grow the hair longer then show the sectioning for the front"; his photo of
# the parted low pony): one section each side of the part, from the part out to the temple, a band behind the front
# hairline: the hair a stylist takes out first to frame the face before the rest goes back. DRAFT sizes, by eye
# against the photo: SECTION_DEPTH_MM behind the hairline, out to SECTION_TH round the head from the front (the
# temple, in front of the ear's top).
# (John, 2026-12-01, marking the temple's corner on the side view: "Wrong section it's this one that needs to be
# picked". The kept front is the thin strip along the front hairline from a little off the part down to the temple,
# as his bridal photo's face-framing pieces; the hair at the part and behind the strip goes back to the tie. The
# first cut, 35 mm deep from the part out, kept the whole top of the head loose.)
# (Then, round 8: "the locks come from the fringes of the front look at the picture". The photo's locks start at the
# front hairline on each side of the part, over the forehead, and swing down past the temple to frame the face: the
# strip is the forehead's hairline beside the part, not the temple's.)
SECTION_DEPTH_MM = 25.0          # (his marked lock reaches back from the hairline at the part, about the width of a finger and more)
SECTION_TH = 0.7
SECTION_TH_MIN = 0.05
SECTION_COL = {1: (0.85, 0.25, 0.45), 2: (0.15, 0.55, 0.85)}      # the right section pink, the left blue


def sections(B):
    """0: the rest; 1, 2: the front section on the right and the left of the part."""
    P = B['P']
    th = SF.theta(P)
    # (a triangle, deepest at the part and run out at SECTION_TH: "SECTION the fringe to create a 1-inch-deep triangle",
    # Sexy Hair Education Workbook, Upstyling, 2025; "pull out two small pieces of hair on either side of the part",
    # TRESemme, Milly low pony with middle part)
    depth = SECTION_DEPTH_MM * (1 - 0.5 * np.abs(th) / SECTION_TH)      # (run out to nothing, each lock was 150 roots: wisps)
    front = (B['inside_mm'] < depth) & (np.abs(th) < SECTION_TH) & (np.abs(th) > SECTION_TH_MIN) & (P[:, 1] < SF.AXIS[1])
    return np.where(front, np.where(P[:, 0] >= SF.AXIS[0], 1, 2), 0)


def head_radius(head, th, z, dth=0.08, dzz=0.015):
    """The head's radius round the axis at angle th and height z, from the head's point cloud: the largest in each
    cell, then the largest of each cell's neighbours (so a hair dropped plumb from the temple clears the ear and the
    cheek; it only cleared the body below z 0.2 before, pulled-back round 5)."""
    from scipy.ndimage import maximum_filter
    X = SF.load_head(head)
    t = np.arctan2(X[:, 0] - SF.AXIS[0], -(X[:, 1] - SF.AXIS[1]))
    r = np.hypot(X[:, 0] - SF.AXIS[0], X[:, 1] - SF.AXIS[1])
    nt = int(np.ceil(2 * np.pi / dth)); z0 = X[:, 2].min(); nz = int((X[:, 2].max() - z0) / dzz) + 2
    G = np.zeros((nt, nz))
    np.maximum.at(G, (((t + np.pi) / dth).astype(int) % nt, ((X[:, 2] - z0) / dzz).astype(int)), r)
    G = maximum_filter(G, size=3, mode=('wrap', 'nearest'))
    it = ((np.asarray(th) + np.pi) / dth).astype(int) % nt
    iz = ((np.asarray(z) - z0) / dzz).astype(int)
    return np.where((iz >= 0) & (iz < nz), G[it, np.clip(iz, 0, nz - 1)], 0.0)


def grown_paths(B, head, end_z=None, step_mm=2.0):
    """Every root grown to its full length as the part lays it, no gravity: over the skin away from the part (front
    hair until past the face's edge), then plumb from where the skin turns under, kept out of the neck and shoulders by
    the mannequin's radius, cut at the shoulder line (NAT_END_Z, each root its own share lower). All roots at once."""
    import gzip
    import loose_hang as LH
    import stage_cache as SC
    import ponytail_render as PR
    end_z = NAT_END_Z if end_z is None else end_z
    surf, P = B['surf'], B['P']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    m = len(P)
    side = np.where(P[:, 0] >= SF.AXIS[0], 1.0, -1.0)
    U = PF.unit(P - SF.CENTRE)
    wl = 1 - PF.sm(PART['back'][0], PART['back'][1], U[:, 1])
    back = 0.6 * (1 - wl)
    walk, nrm = [], []
    going = np.ones(m, bool)
    turned = np.zeros(m, bool)
    q = surf.point(U)
    # (each root falls from its own place round the face's edge, by its own root's place across the section: all at
    # NAT_FACE_TH, the kept front hung as one strip edge-on beside the face, pulled-back round 1)
    # (and never inside the face's edge: from 0.6 rad the inner hair hung plumb over the cheeks, pulled-back round 2;
    # the inner hair now falls at the face's edge and the outer toward the ear, so the section frames the face)
    th_root = np.abs(SF.theta(P))
    face_th = np.clip(NAT_FACE_TH - 0.15 + 0.45 * th_root, NAT_FACE_TH - 0.15, NAT_FACE_TH + 0.35)
    for j in range(200):
        nq = surf.normals(U)
        walk.append(q.copy()); nrm.append(nq.copy())
        th_q = np.abs(SF.theta(q))
        stop = (nq[:, 2] < 0.25) & (j > 3) & ((q[:, 1] > SF.AXIS[1]) | (th_q > face_th))
        going &= ~stop
        if not going.any():
            break
        v = np.c_[side * NAT_LAT * wl, back, -np.ones(m)]
        # past the skull's turn and still in front of its own place to fall, a hair goes back along the side of the
        # head at that height, never down: going down, the kept front walked 50-80 cm painted on the cheek and the
        # neck and then hung as one bundle from the jaw (John, pulled-back round 4: "thin locks then a bundle")
        turned |= going & (nq[:, 2] < 0.25) & (j > 3)
        v = np.where(turned[:, None], np.c_[side * 0.15, np.ones(m), np.zeros(m)], v)
        v = v - (v * nq).sum(1, keepdims=True) * nq
        Un = PF.unit(q + PF.unit(v) * step_mm * MM - SF.CENTRE)
        U = np.where(going[:, None], Un, U)
        q = np.where(going[:, None], surf.point(U), q)
    W = np.stack(walk, 1); Nn = np.stack(nrm, 1)
    W[:, 0] = P
    # plumb below: x, y on the ray out from the axis through the walk's end, never inside the head or the body
    q = W[:, -1]
    th = SF.theta(q); rho0 = np.hypot(q[:, 0] - SF.AXIS[0], q[:, 1] - SF.AXIS[1])
    d = np.c_[np.sin(th), -np.cos(th)]
    u = SC.unit_hash(SC.point_keys(P), 41)
    ze = end_z - NAT_END_STAGGER_MM * MM * u
    dz = np.arange(1, 400) * step_mm * MM
    Z = q[:, 2:3] - dz[None]
    # each hair spreads off its walk's end as it falls, by its own share round the head and out from it: the walks
    # of a section run together, so dropped straight down they fell as a few clumped lines (pulled-back round 3)
    ku = SC.point_keys(P)
    jt = (SC.unit_hash(ku, 61) - 0.5) * 2 * NAT_FALL_SPREAD[0] * MM / np.maximum(rho0, 1e-3)
    jr = SC.unit_hash(ku, 67) * NAT_FALL_SPREAD[1] * MM
    ramp = PF.sm(0.0, NAT_FALL_SPREAD[2] * MM, dz)[None]
    TH = th[:, None] + jt[:, None] * ramp
    rb = LH.body_radius(body, TH.ravel(), Z.ravel()).reshape(Z.shape)
    rb = np.where(Z < 0.2, rb + 1.5 * MM, head_radius(head, TH.ravel(), Z.ravel()).reshape(Z.shape) + 1.5 * MM)
    R = np.maximum.accumulate(np.maximum(rho0[:, None] + jr[:, None] * ramp, rb), axis=1)
    Pl = np.stack([SF.AXIS[0] + R * np.sin(TH), SF.AXIS[1] - R * np.cos(TH), Z], 2)
    # lift on the skin's part, as the starts; the kept hairline strip stands up steeply off its roots and holds it
    # (KEPT_LIFT). Each hair's lift runs by its own walked length, and its plumb fall starts from its lifted end:
    # by step count, a stopped walk's repeated end stacked a spike along the normal, and the fall began on the skin.
    k = W.shape[1]
    kept = sections(B) > 0
    Wr = W.copy()
    sl_u = np.r_[0, np.cumsum(np.ones(k - 1) * step_mm)]
    s0 = NAT_LIFT['lift_mm'] / np.tan(np.radians(NAT_LIFT['elev_deg']))
    lift_u = (NAT_LIFT['lift_mm'] * (1 - np.exp(-sl_u / s0)) * (1 - 0.7 * PF.sm(20.0, 70.0, sl_u)) + 0.5) * MM
    lift_u[0] = 0
    W = W + Nn * lift_u[None, :, None]

    def lift_of(sl, kp):
        L = KEPT_LIFT if kp else NAT_LIFT
        s0_ = L['lift_mm'] / np.tan(np.radians(L['elev_deg']))
        hold = L.get('hold_mm', 20.0)
        f = L['lift_mm'] * (1 - np.exp(-sl / s0_)) * (1 - 0.7 * PF.sm(hold, hold + 50.0, sl)) + 0.5
        f[0] = 0
        return f * MM
    out = []
    for i in range(m):
        keep = np.r_[True, np.linalg.norm(np.diff(Wr[i], axis=0), axis=1) > 1e-9]   # (a stopped walk repeats its end)
        w0, n0 = Wr[i][keep], Nn[i][keep]
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(w0, axis=0), axis=1))] / MM
        lf = lift_of(sl, kept[i])
        w = w0 + n0 * lf[:, None]
        pl = Pl[i][Pl[i][:, 2] > ze[i]]
        if len(pl):
            off = (w[-1] - w0[-1]) * np.array([1.0, 1.0, 0.0])
            pl = pl + off[None]
        pts = np.r_[w, pl]
        if w[-1, 2] <= ze[i]:
            pts = w[w[:, 2] > ze[i]] if (w[:, 2] > ze[i]).sum() >= 2 else w[:2]
        out.append(PR.resample(pts))
    return np.array(out), W, ze


# The front sections' tie (John, 2026-12-01, edited: "show the sectioning and tie for the front"). Read here as his
# photo's first step: each front section is swept back from the part over the ear and the two meet in a low tie at
# the back (TIE_Z on the midline, TIE_OFF_MM off the skin), the rest still loose under it; from the tie they hang
# as one tail, TIE_R_MM across. DRAFT, by eye against the photo (the tie at the ear lobe's height, behind).
TIE_Z = 0.33                    # (0.36 sat level with the nape's hairline: the back ended in a flat shelf, round 2)
TIE_OFF_MM = 5.0
TIE_R_MM = 9.0
SECTION_LAY_MM = 14.0           # the swept section lies this far off the skin, on the loose hair under it


def tie_point(B):
    el = np.linspace(-0.6, 0.9, 3000)
    Pm = B['surf'].point(np.c_[np.zeros_like(el), np.cos(el), np.sin(el)])
    T = Pm[np.argmin(np.abs(Pm[:, 2] - TIE_Z) + 10 * (Pm[:, 1] < SF.AXIS[1]))]
    n = B['surf'].normals(PF.unit(T - SF.CENTRE)[None])[0]
    return T, n


def tied_paths(B, head, W, ze, sel, step_mm=2.0):
    """The front sections' strands: their own walk off the part as far as the face's edge, then over the head to the
    tie on the shortest way over the skull (a great arc, as ponytail_flow's blue lines), lying on the loose hair, then
    down from the tie as one tail, each strand at its own place in the tail's round section, cut at its own end."""
    import gzip
    import loose_hang as LH
    import stage_cache as SC
    import ponytail_render as PR
    surf = B['surf']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    T, nT = tie_point(B)
    C = T + nT * TIE_OFF_MM * MM
    UT = PF.unit(T - SF.CENTRE)
    u = SC.unit_hash(SC.point_keys(B['P'][sel]), 43); v = SC.unit_hash(SC.point_keys(B['P'][sel]), 47)
    out = {}
    for q, i in enumerate(sel):
        w = W[i]
        w = w[np.r_[True, np.linalg.norm(np.diff(w, axis=0), axis=1) > 1e-9]]
        th = np.abs(SF.theta(w))
        k = int(np.argmax(th > NAT_FACE_TH)) if (th > NAT_FACE_TH).any() else len(w) - 1
        k = max(k, 2)
        w = w[:k + 1]
        U0 = PF.unit(w[-1] - SF.CENTRE)
        t = np.linspace(0, 1, 80)[1:, None]
        om = np.arccos(np.clip(U0 @ UT, -1, 1)); so = max(np.sin(om), 1e-9)
        Ua = np.sin((1 - t) * om) / so * U0 + np.sin(t * om) / so * UT
        A = surf.point(Ua) + surf.normals(Ua) * SECTION_LAY_MM * MM * PF.sm(0.0, 0.25, t)
        A[-1] = C
        # into the tail: each strand at its place in the tail's section (around the tie's axis, which hangs down)
        a = 2 * np.pi * u[q]; r = TIE_R_MM * MM * np.sqrt(v[q])
        off = np.array([np.cos(a) * r, np.sin(a) * r * 0.6, 0.0])
        dz = np.arange(1, 400) * step_mm * MM
        tail = C[None] + off[None] + np.c_[np.zeros((len(dz), 2)), -dz]
        rb = LH.body_radius(body, np.full(len(dz), np.pi), tail[:, 2]) + 2 * MM
        rho = np.hypot(tail[:, 0] - SF.AXIS[0], tail[:, 1] - SF.AXIS[1])
        push = np.maximum.accumulate(np.maximum(rb - rho, 0) * (tail[:, 2] < 0.2))
        tail[:, 1] += push
        tail = tail[tail[:, 2] > ze[i]]
        out[i] = PR.resample(np.r_[w, A, tail])
    return out


# Everything pulled back but the front (John, 2026-12-01: "Make the fixes and show hair pulled back and the front
# that's kept"): the front sections hang loose as grown; every other root goes to the low tie. The fixes from the
# tied-sections round: the hair lies on the head, PULL_LAY_MM rising from the root toward the tie with the stack (a
# fixed 14 mm stood out over the ears like earmuffs); the tail is TAIL_R_MM across, not a strip; and the back's step
# is gone with the back hair, which goes to the tie. Each hair keeps its length: what is left past the tie hangs as
# the tail, never under TAIL_MIN_MM. DRAFT sizes, by eye against John's photo.
# The pulled hair stands up off its roots before it lies back to the tie (John, 2026-12-01: "Pull the hair up from the
# roots like the picture"; his photo has a soft rise all along the front hairline and the top). Same root-lift model.
PULL_LIFT = dict(lift_mm=10.0, elev_deg=60.0, hold_mm=25.0)
PULL_LAY_MM = (1.5, 5.0)        # off the skin at the root, and at the tie (9 stood the back out as a shelf, round 2)
PULL_PART_MM = 12.0             # top hair first leaves the part over this much of its walk, then goes to the tie
TAIL_R_MM = 22.0
HAIR_MM = (300.0, 340.0)        # every hair's length (a shoulder-length cut, measured from the crown to the shoulder)
TAIL_MIN_MM = 30.0
TAIL_SPREAD = 0.18              # the tail widens by this much of its length below the tie (a straight column, round 2)


def pulled_paths(B, head, W, sel, step_mm=2.0):
    import gzip
    import loose_hang as LH
    import stage_cache as SC
    import ponytail_render as PR
    surf = B['surf']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    T, nT = tie_point(B)
    C = T + nT * TIE_OFF_MM * MM
    UT = PF.unit(T - SF.CENTRE)
    keys = SC.point_keys(B['P'][sel])
    u, v, w_ = SC.unit_hash(keys, 43), SC.unit_hash(keys, 47), SC.unit_hash(keys, 53)
    U0all = PF.unit(B['P'][sel] - SF.CENTRE)
    wl = 1 - PF.sm(PART['back'][0], PART['back'][1], U0all[:, 1])
    out = {}
    dz = np.arange(1, 300) * step_mm * MM
    for q, i in enumerate(sel):
        w = W[i]
        w = w[np.r_[True, np.linalg.norm(np.diff(w, axis=0), axis=1) > 1e-9]]
        k = max(1, int(round(PULL_PART_MM * wl[q] / step_mm)))
        w = w[:k + 1]
        U0 = PF.unit(w[-1] - SF.CENTRE)
        om = np.arccos(np.clip(U0 @ UT, -1, 1)); so = max(np.sin(om), 1e-9)
        nA = max(int(om * 0.45 / (step_mm * MM)), 4)
        t = np.linspace(0, 1, nA)[1:, None]
        Ua = np.sin((1 - t) * om) / so * U0 + np.sin(t * om) / so * UT
        lay = (PULL_LAY_MM[0] + (PULL_LAY_MM[1] - PULL_LAY_MM[0]) * t[:, 0] ** 2) * MM
        # pulled up off the roots (PULL_LIFT), the most at the front and top, settling onto the head toward the tie
        s_mm = (np.linalg.norm(np.diff(w, axis=0), axis=1).sum() + t[:, 0] * om * 0.45) / MM
        s0 = PULL_LIFT['lift_mm'] / np.tan(np.radians(PULL_LIFT['elev_deg']))
        rise = PULL_LIFT['lift_mm'] * (1 - np.exp(-s_mm / s0)) * (1 - PF.sm(PULL_LIFT['hold_mm'], PULL_LIFT['hold_mm'] + 60.0, s_mm))
        lay = np.maximum(lay, (PULL_LAY_MM[0] + rise * (0.35 + 0.65 * wl[q])) * MM)
        A = surf.point(Ua) + surf.normals(Ua) * lay[:, None]
        nb = max(3, int(0.25 * len(A)))                  # (into the tie over its last quarter)
        bl = PF.sm(0.0, 1.0, np.linspace(0, 1, nb))[:, None]
        A[-nb:] = A[-nb:] * (1 - bl) + C[None] * bl
        head_part = np.r_[w, A]
        used = float(np.linalg.norm(np.diff(head_part, axis=0), axis=1).sum()) / MM
        L = HAIR_MM[0] + (HAIR_MM[1] - HAIR_MM[0]) * w_[q]
        rest = max(L - used, TAIL_MIN_MM)
        a = 2 * np.pi * u[q]; r = TAIL_R_MM * MM * np.sqrt(v[q])
        off = np.array([np.cos(a) * r, np.sin(a) * r * 0.55, 0.0])
        fan = PF.sm(0.0, 40 * MM, dz)[:, None]           # (the tail opens out of the tie over its first 40 mm)
        spread = 1 + TAIL_SPREAD * dz / (TAIL_R_MM * MM) * 0.5
        tail = C[None] + off[None] * (0.35 + 0.65 * fan) * spread[:, None] + np.c_[np.zeros((len(dz), 2)), -dz]
        rb = LH.body_radius(body, np.full(len(dz), np.pi), tail[:, 2]) + 2 * MM
        rho = np.hypot(tail[:, 0] - SF.AXIS[0], tail[:, 1] - SF.AXIS[1])
        tail[:, 1] += np.maximum.accumulate(np.maximum(rb - rho, 0) * (tail[:, 2] < 0.2))
        tail = tail[: max(2, int(rest / step_mm))]
        out[i] = PR.resample(np.r_[head_part, tail])
    return out


def render_sections(B, out, head, size=750, name='front-sections', tie=False, colour=True):
    """The grown groom with the front sections coloured (sections()), from the front, three-quarter, side and back,
    and the front close up. Shaded with the depth cues (with_depth)."""
    import gzip
    from PIL import Image
    from scipy.spatial import cKDTree
    import render as RD
    RD.HEAD_CLOUD = SF.load_head(head)
    RD.SCALP_F = B['F']
    body = json.load(gzip.open(head))['bodies']['mannequin']
    paths, W, ze = grown_paths(B, head)
    sec = sections(B)
    if tie == 'back':
        for i, pth in pulled_paths(B, head, W, np.where(sec == 0)[0]).items():
            paths[i] = pth
    elif tie:
        for i, pth in tied_paths(B, head, W, ze, np.where(sec > 0)[0]).items():
            paths[i] = pth
    H = np.maximum(B['hairs'], 1e-3)
    pts = paths[:, ::2].reshape(-1, 3)
    lab = np.repeat(sec, paths[:, ::2].shape[1])
    tree = cKDTree(pts)
    orig = with_depth(RD, B['surf'])
    depth_shade = RD.shade

    def shade(P_, T, along, view, mode, shadow):
        c = depth_shade(P_, T, along, view, mode, shadow)
        l = lab[tree.query(P_, k=1)[1]]
        lum = c.mean(1, keepdims=True) * 3.2
        for kk, col in (SECTION_COL.items() if colour else ()):
            c = np.where((l == kk)[:, None], lum * np.array(col), c)
        return c
    RD.shade = shade
    rows = []
    for box, azs in (((-0.75, 0.75, -0.55, 1.2), (0, 45, 90, 180)), ((-0.5, 0.5, 0.35, 1.15), (0, 30, 90, 150) if tie else (0, 30, 60, 90))):
        row = []
        for az in azs:
            cv = RD.Canvas(size, az, box)
            DEPTH['px'] = cv.px
            bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
            row.append((RD.to_srgb(RD.render_hair(cv, paths, 'full', bg, zb, H)) * 255).astype(np.uint8))
        rows.append(np.concatenate(row, 1))
    RD.shade = orig
    w = min(r.shape[1] for r in rows)
    Image.fromarray(np.concatenate([r[:, :w] for r in rows], 0)).save(os.path.join(out, name + '.png'))
    return dict(roots=len(paths), section_roots={int(k): int((sec == k).sum()) for k in (1, 2)},
                section_hair_share=round(float(B['hairs'][sec > 0].sum() / B['hairs'].sum()), 3))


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
    if '--sections' in a:
        if '--pulled' in a:
            rep['pulled'] = render_sections(B, out, head, name='pulled-back' + ('-colour' if '--colour' in a else ''), tie='back', colour='--colour' in a)
        elif '--tie' in a:
            rep['sections_tied'] = render_sections(B, out, head, name='front-sections-tied', tie=True)
        else:
            rep['sections'] = render_sections(B, out, head)
        print('sections', rep.get('sections') or rep.get('sections_tied'), file=sys.stderr)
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
