"""Sharp swept fringe over the gravity solve (grav3). John 2026-12-01: "Try styling the current roots try creating sharp
fringes that sweep". Curtain fringe from the centre part: the front triangle's roots, lifted, swept across the forehead
and out to the temples, gathered into pieces that each taper to a point."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import sys, json, gzip, os
sys.path.insert(0, '/home/user/emberwood/tools/hair')
import numpy as np
from scipy.cluster.vq import kmeans2
import part_lift as PL, ponytail_flow as PF, scalp_field as SF, loose_hang as LH, root_solve as RS
import stage_cache as SC, hair_volume as HV
MM = SF.MM
S = os.environ.get('FRINGE_SCRATCH', '/tmp/claude-0/-home-user/f494d1aa-4f09-545a-a714-77e6aafe2d25/scratchpad')
L = S + '/lift'; O = S + '/fringe'
head = L + '/warden-head.json.gz'
PF.HEAD = head; PF.CACHE = L + '/field'
import front_locks as FL; FL.install(); PL.install()
B = PF.build(head)
body = MQ.body_table()
hsdf = LH.body_sdf(B['surf'], body, L + '/stages', SC.arr_key(B['surf'].u, B['surf'].r))
smp = lambda p: RS.HR._sample(hsdf, p)

V = dict(SECT_TH=0.75, SECT_MM=38.0, PIECES=7, LIFT_MM=14.0, LAY_MM=7.0, TIP_TH=(0.52, 0.88), TIP_Z=(0.50, 0.44),
         MID_Z=0.67, MID_TH=(0.26, 0.60), TAPER=1.0, CONV=0.35, SMOOTH=25, POINT=0.35, PER=5, MID_OFF=0.6, TIP_OFF=3.0, HAND_MM=0.0, MID_AT=0.6, TAN=0.45, CLEAR_MM=3.0, COMB=0.0, COMB_MM=10.0, COMB_K=12, P1=(0.04, 0.05), SOLVE=1, SET_MM=(50.0, 150.0), SET_TIP=0.35, SET_W=0.5, PASSES=1500, OWN=0, HOLD_MM=(15.0, 55.0), TRI=0, FLICK_MM=0.0, FLICK_TH=0.0, FLICK_AT=0.7, DENS=2.0, SEED=3)
V.update(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})
name = sys.argv[2] if len(sys.argv) > 2 else 'fringe'
rng = np.random.default_rng(V['SEED'])

# the hairline in front, by theta: the lowest roots
P = B['P'][B['hairs'] > 0]; th = SF.theta(P)
bins = np.linspace(-1.0, 1.0, 41); hl = []
for a, b in zip(bins[:-1], bins[1:]):
    m = (th >= a) & (th < b) & (P[:, 1] < 0.1)
    hl.append(P[m][np.argsort(P[m, 2])[:3]])
hl = np.concatenate(hl)
from scipy.spatial import cKDTree
kh = cKDTree(hl)
def section(R):
    t = np.abs(SF.theta(R)); d = kh.query(R)[0] / MM
    D = V['SECT_MM'] * (np.clip(1 - t / V['SECT_TH'], 0, 1) if V['TRI'] else np.sqrt(np.clip(1 - (t / V['SECT_TH']) ** 2, 0, 1)))
    return (t < V['SECT_TH']) & (d < D) & (R[:, 1] < 0.1), d

d3 = dict(np.load(L + '/%s.npz' % V.get('BASE', 'grav3'))); X, n, hairs, roots = d3['X'], d3['n'], d3['hairs'], d3['roots']
gone, _ = section(roots)
# fringe roots: the scalp points in the section, PER per replaced guide
cand = B['P'][B['hairs'] > 0]; ins, dep = section(cand)
cand, dep = cand[ins], dep[ins]
k = int(gone.sum()) * V['PER']
ii = rng.choice(len(cand), size=k, replace=len(cand) < k)
R = cand[ii] + rng.normal(0, 0.6 * MM, (k, 3)) * [1, 1, 0]; dR = dep[ii]
gi = np.where(gone)[0]
if V['OWN']:                                  # the solved strands themselves, on their own roots (John: "manipulating the roots not creating new ones")
    R = roots[gi]; dR = section(R)[1]; k = len(R)
HK = [SC.unit_hash(SC.point_keys(R), salt) for salt in (71, 72, 73)]
print('replaced guides', int(gone.sum()), 'fringe strands', k)

def skin_out(thz, off):
    """Points at (theta, z), off (HH) out from the skin along the ray from the axis."""
    t, z = thz[:, 0], thz[:, 1]
    dr = np.stack([np.sin(t), -np.cos(t), 0 * t], 1); o = np.stack([SF.AXIS[0] + 0 * t, SF.AXIS[1] + 0 * t, z], 1)
    lo, hi = np.zeros(len(t)), np.full(len(t), 0.8)
    for _ in range(30):
        mid = 0.5 * (lo + hi); inside = smp(o + mid[:, None] * dr)[0] < 0
        lo = np.where(inside, mid, lo); hi = np.where(inside, hi, mid)
    p = o + lo[:, None] * dr
    g = smp(p)[1]; g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    return p + g * off[:, None]

def bez(c, t):
    t = t[:, None]
    return (1 - t) ** 3 * c[0] + 3 * (1 - t) ** 2 * t * c[1] + 3 * (1 - t) * t ** 2 * c[2] + t ** 3 * c[3]

def turn_line(own, s, u):
    """One line swept as the bell asks: a turn added to the line's own heading on the skin's tangent plane, grown in
    from its start (ARCH), each point held at the height off the skin it had. Used on a piece's middle line (MID_TURN):
    the piece then sweeps as one sheet. Turned hair by hair, the hairs rooted deep along the part turned for longer than
    those at the hairline, and the inner pieces crossed the hairline 100 mm wide and 100 mm thick (f115's sheets)."""
    so = np.r_[0, np.cumsum(np.linalg.norm(np.diff(own, axis=0), axis=1))]
    kp = np.where(own[:, 2] < V.get('HAIRLINE_Z', 0.85))[0]
    if not len(kp) or kp[0] == 0: return own.copy()
    p0 = kp[0]; sp = so - so[p0]
    f0i, f0o, f1i, f1o, m0, m1 = V['BELL'][:6]
    ph = np.radians(f0i + (f0o - f0i) * u + ((f1i + (f1o - f1i) * u) - (f0i + (f0o - f0i) * u)) * PF.sm(m0 * MM, m1 * MM, sp))[1:]
    if len(V['BELL']) > 6:
        dd_, dm_ = V['BELL'][6], V['BELL'][7]
        ph = ph + np.radians(dd_ * (1 - u) * (1 - PF.sm(0.0, dm_ * MM, sp)))[1:]
    e_ = np.diff(own, axis=0)
    nn_ = smp(own[:-1])[1]; nn_ /= np.maximum(np.linalg.norm(nn_, axis=1, keepdims=True), 1e-12)
    dv = np.array([0, 0, -1.0]) + nn_[:, 2:3] * nn_; dv /= np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), 1e-12)
    ov = s * np.cross(nn_, dv)
    en_ = (e_ * nn_).sum(1, keepdims=True) * nn_; et_ = e_ - en_
    mg = np.linalg.norm(et_, axis=1, keepdims=True)
    back_, ease_, win_ = V['ARCH']
    ps_ = int(np.searchsorted(so, max(so[p0] - back_ * MM, 0.0)))
    f_own = np.arctan2((et_ * ov).sum(1), (et_ * dv).sum(1))
    be = (ph - f_own + np.pi) % (2 * np.pi) - np.pi
    zb_ = SF.PUPIL[1] + 0.06; ib = np.where(own[:-1, 2] < zb_)[0]
    if len(ib): be[ib[0]:] = be[ib[0]]
    be[:ps_] = be[min(ps_, len(be) - 1)]
    sgm = float(np.median(np.linalg.norm(e_, axis=1))); wn = max(3, int(win_ * MM / max(sgm, 1e-9)) | 1)
    for _ in range(2):
        be = np.convolve(np.pad(be, wn // 2, mode='edge'), np.ones(wn) / wn, mode='valid')
    xq = np.clip((so[1:] - so[ps_]) / (ease_ * MM), 0, 1); wq_ = xq ** 3 * (10 - 15 * xq + 6 * xq * xq)
    fa = f_own + wq_ * be
    hd_ = np.cos(fa)[:, None] * dv + np.sin(fa)[:, None] * ov
    e2 = np.where((np.arange(len(e_)) >= ps_)[:, None], en_ + mg * hd_, e_)
    # (below the brow the line keeps the direction it had there, and its height is no longer matched to the unswept
    # line's: that one runs on down over the eye socket and the cheek, and matched to it the swept line swung 100
    # degrees and back within 20 mm, which pulled the last 15 mm above the brow inward, f127)
    hw_ = np.ones(len(own))
    if V.get('BROW_STRAIGHT') and len(ib) and ib[0] > 6:
        dr_ = e2[ib[0] - 5:ib[0]].sum(0); dr_ /= np.linalg.norm(dr_)
        e2[ib[0]:] = np.linalg.norm(e2[ib[0]:], axis=1, keepdims=True) * dr_
        hw_ = 1 - PF.sm(so[ib[0]] - 10 * MM, so[ib[0]], so)
    Y = np.r_[own[:1], own[0] + np.cumsum(e2, 0)]
    hown = smp(own)[0]
    for _ in range(4):
        dd_, gg_ = smp(Y); gg_ /= np.maximum(np.linalg.norm(gg_, axis=1, keepdims=True), 1e-12)
        df_ = (hown - dd_) * (np.arange(len(Y)) > ps_) * hw_ + np.maximum(2.0 * MM - dd_, 0) * (1 - hw_)
        df_ = np.convolve(np.pad(df_, 4, mode='edge'), np.ones(9) / 9, mode='valid')
        gg_ = np.stack([np.convolve(np.pad(gg_[:, c], 4, mode='edge'), np.ones(9) / 9, mode='valid') for c in range(3)], 1)
        gg_ /= np.maximum(np.linalg.norm(gg_, axis=1, keepdims=True), 1e-12)
        Y = Y + gg_ * df_[:, None]
    return Y

NT = 120; t = np.linspace(0, 1, NT)
paths, pid, qid = [], [], []; DIAG = []
for s in (+1, -1):
    if V.get('SIDE_BY_FALL') and V['OWN']:
        # (a hair belongs to the side it falls to, not the side of the part its root is on: roots within 11 mm of the
        # part fell either way, and the innermost piece held hairs from both curtains, 89 mm wide at the hairline, f117)
        if s == 1:
            SIDE = np.zeros(len(R))
            for q_ in range(len(R)):
                o_ = X[gi[q_], :n[gi[q_]]]; kz = np.where(o_[:, 2] < 0.83)[0]
                SIDE[q_] = np.sign(o_[kz[0] if len(kz) else -1, 0] + 1e-9)
            print('hairs falling across the part: %d of %d' % ((SIDE != np.sign(R[:, 0] + 1e-9)).sum(), len(R)))
        m = np.where(SIDE == s)[0]
    else:
        m = np.where(np.sign(R[:, 0] + 1e-9) == s)[0]
    f = np.c_[SF.theta(R[m]) * 3, R[m, 2] * 3]
    if V.get('BY_ANGLE'):                     # side by side: wedges from the part out, front to back of the section together
        f = np.c_[np.abs(SF.theta(R[m])) * 3, 0 * R[m, 2]]
    _, lab = kmeans2(f, V['PIECES'], seed=V['SEED'] + s, minit='++')
    if V.get('BY_ANGLE') == 2:
        # (even pieces, the same on both sides: k-means cut pieces 6 to 100 mm wide, different left and right, and a
        # plate 80 mm wide cannot roll: its edges would pass through the head. Cut by |theta| into PIECES bands whose
        # widths grow evenly from the part out, PIECE_GROW the ratio of the outermost to the innermost)
        at = np.abs(SF.theta(R[m])); gr_ = V.get('PIECE_GROW', 1.0)
        wd = np.linspace(1.0, gr_, V['PIECES']); ed = np.r_[0, np.cumsum(wd)] / wd.sum() * V['SECT_TH']
        lab = np.clip(np.searchsorted(ed, at, side='right') - 1, 0, V['PIECES'] - 1)
    if V.get('BY_ANGLE') == 3:
        # (pieces cut by where each hair comes over the hairline, not by where it is rooted: hairs rooted on top of the
        # head 5 mm from the part fall out to the temple, and cut by root they sat in the innermost piece, which came
        # over the hairline 56 to 88 mm wide and threw 59 hairs 30 to 54 mm off the skin as the sheet rolled, f118)
        if s == 1:
            CTH = np.zeros(len(R))
            for q_ in range(len(R)):
                o_ = X[gi[q_], :n[gi[q_]]]; kz = np.where(o_[:, 2] < 0.83)[0]
                CTH[q_] = abs(SF.theta(o_[kz[0] if len(kz) else -1][None])[0])
            if V.get('CROSS_REACH'):
                # (a hair rooted at the part that fell all the way to the temple put the part's roots in the outermost
                # piece: on the right that piece was 36 mm wide against 10 on the left, and its hairs arced from the part
                # out over the temple into a ball, John 2026-12-02 "the left looks weird like a bulb". A hair is
                # placed no further out than CROSS_REACH rad past its own root)
                n_ = (CTH > np.abs(SF.theta(R)) + V['CROSS_REACH']).sum()
                CTH = np.minimum(CTH, np.abs(SF.theta(R)) + V['CROSS_REACH']); print('hairs held nearer their roots: %d' % n_)
            print('theta at the hairline crossing p10/50/90/max', np.round(np.percentile(CTH, [10, 50, 90, 100]), 2))
        if V.get('CROSS_DROP'):
            # (and such hairs leave the bangs: held near their roots they widened the inner pieces to 90 mm, f147. Their
            # roots lie at the part, among hundreds of others)
            far_ = CTH > np.abs(SF.theta(R)) + V['CROSS_DROP']; m = m[~far_[m]]
            if s == 1: print('hairs falling past the temple from the part, left out: %d' % far_.sum())
        at = CTH[m]; gr_ = V.get('PIECE_GROW', 1.0)
        if V.get('PIECE_EQUAL'):
            ed = np.quantile(at, np.linspace(0, 1, V['PIECES'] + 1))        # (the same number of hairs in each piece)
        else:                                                              # (the same width at the hairline)
            wd = np.linspace(1.0, gr_, V['PIECES']); ed = np.r_[0, np.cumsum(wd)] / wd.sum() * V.get('CROSS_TH', V['SECT_TH'])
        lab = np.clip(np.searchsorted(ed, at, side='right') - 1, 0, V['PIECES'] - 1)
    # stagger (stylists: a chunky fringe cut in alternating directions): pieces ranked part to temple, every other one
    # ends STAGGER (HH) shorter, so each point is seen against skin and not against its neighbour
    cth = np.array([np.abs(SF.theta(R[m[lab == p_]])).mean() if (lab == p_).any() else 9 for p_ in range(V['PIECES'])])
    rank = np.argsort(np.argsort(cth))
    for p in range(V['PIECES']):
        mm = m[lab == p]
        if len(mm) == 0: continue
        thz = np.c_[SF.theta(R[mm]), R[mm, 2]]; c0 = thz.mean(0)
        if V.get('BY_ANGLE') == 3: c0 = np.array([s * CTH[mm].mean() * V['SECT_TH'] / V.get('CROSS_TH', V['SECT_TH']), c0[1]])
        u = np.clip(abs(c0[0]) / V['SECT_TH'] + (SC.unit_hash(SC.point_keys(R[mm].mean(0)[None]), 81)[0] - 0.5) * 0.12, 0, 1)     # part (0) to temple (1)
        dp = np.clip(dR[mm].mean() / V['SECT_MM'], 0, 1)                       # hairline (0) to the back of the section (1)
        tip = np.array([s * (V['TIP_TH'][0] + (V['TIP_TH'][1] - V['TIP_TH'][0]) * u), V['TIP_Z'][0] + (V['TIP_Z'][1] - V['TIP_Z'][0]) * u])
        tip[1] += V.get('STAGGER', 0.0) * (rank[p] % 2)
        tip[1] += (SC.unit_hash(SC.point_keys(R[mm].mean(0)[None]), 82)[0] - 0.5) * 0.03 - 0.03 * dp
        if V.get('TIP_PIECE'): tip[1] = V['TIP_PIECE'][min(p, len(V['TIP_PIECE']) - 1)]     # (each piece's cut height, part to temple)
        mid = np.array([s * (V['MID_TH'][0] + (V['MID_TH'][1] - V['MID_TH'][0]) * u), (V['MID_Z'] - 0.03 * u) if np.isscalar(V['MID_Z']) else V['MID_Z'][0] + (V['MID_Z'][1] - V['MID_Z'][0]) * u])
        C = [np.r_[c0, 0.0], np.r_[c0[0] + s * V['P1'][0], c0[1] - V['P1'][1], V['LIFT_MM']], np.r_[mid, V['MID_OFF'] * V['LIFT_MM']], np.r_[tip, V['TIP_OFF']]]
        C = [np.array(c) for c in C]
        cen = bez(C, t)
        lay = V['LAY_MM'] * dp                                                 # the back of the section lies on top
        spread = thz - c0; rad = np.linalg.norm(spread / [1, 1], axis=1); rad = rad / max(rad.max(), 1e-9)
        for j, q in enumerate(mm):
            tp = 1 - PF.sm(V['CONV'], 1.0, t) ** V['TAPER']
            pt = cen[:, :2] + spread[j] * tp[:, None] + (HK[0][q] - 0.5) * 0.008 * (1 - tp)[:, None] * [1, 0.5]
            off = (cen[:, 2] + lay * np.sin(np.pi * np.minimum(t * 1.5, 1)) ** 0.5 + HK[1][q] * 2.5) * MM
            fl = PF.sm(V['FLICK_AT'], 1.0, t); off += V['FLICK_MM'] * fl * MM; pt[:, 0] += s * V['FLICK_TH'] * fl
            off[0] = 0
            Y = skin_out(pt, off); Y[0] = R[q]
            for _ in range(V['SMOOTH']):
                Y[1:-1] = 0.5 * Y[1:-1] + 0.25 * (Y[:-2] + Y[2:]); Y[-1] = 0.5 * Y[-1] + 0.5 * Y[-2] + 0.5 * (Y[-2] - Y[-3])
            dd, gg = smp(Y); gg /= np.maximum(np.linalg.norm(gg, axis=1, keepdims=True), 1e-9)
            Y[1:] += (gg * np.maximum(1.5 * MM - dd, 0)[:, None])[1:]
            if V['OWN']:
                own = X[gi[q], :n[gi[q]]]; so = np.r_[0, np.cumsum(np.linalg.norm(np.diff(own, axis=0), axis=1))]
                sy = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]
                Oy = np.stack([np.interp(sy, so, own[:, c]) for c in range(3)], 1)
                wb = PF.sm(V['HOLD_MM'][0] * MM, V['HOLD_MM'][1] * MM, sy)[:, None]
                i30 = int(np.searchsorted(sy, 30 * MM)); i10 = int(np.searchsorted(sy, 8 * MM))
                a_, b_ = Oy[i30] - Oy[i10], Y[i30] - Y[i10]
                DIAG.append((s, np.degrees(np.arccos(np.clip(a_ @ b_ / np.linalg.norm(a_) / np.linalg.norm(b_), -1, 1))), a_[0] / np.linalg.norm(a_) * s, a_[2] / np.linalg.norm(a_), b_[0] / np.linalg.norm(b_) * s, b_[2] / np.linalg.norm(b_), R[q, 0]))
                if V.get('FOLLOW'):
                    # the bangs cut from the fallen strand itself (John: "let the front fall more then do the bangs",
                    # "you are fighting the roots"): the strand as it fell, swept to its side by a turn round the head
                    # that grows down its length (comb direction, pow(along, 1.3)), and cut where it crosses the piece's
                    # line (the umbrella cut). Nothing is turned at the root.
                    Ln_ = so[-1]; f_ = (so / Ln_) ** 1.3
                    thz_ = np.c_[SF.theta(own) + s * V['SWEEP'] * f_, own[:, 2] - V.get('DROPZ', 0.0) * f_]
                    off_ = np.maximum(smp(own)[0], 1.5 * MM)
                    if V.get('BRUSH_DEG') and not V.get('MID_TURN'):
                        # the round-brush sweep (ghd, Brad Mondo, Sam Villa): the direction is set at the root, where the
                        # brush lifts the hair and pulls it toward its own temple; past that the hair hangs straight on
                        # the diagonal. The strand's own steps, from where it passes the hairline, are turned outward on
                        # the forehead by an angle that rises over BRUSH_MM and then holds (inner pieces more than outer)
                        zh = V.get('HAIRLINE_Z', 0.85); kp = np.where(own[:, 2] < zh)[0]
                        Y = own.copy()
                        if len(kp) and kp[0] > 0:
                            p0 = kp[0]; sp = so - so[p0]
                            ang = np.radians(V['BRUSH_DEG'][0] + (V['BRUSH_DEG'][1] - V['BRUSH_DEG'][0]) * u) * PF.sm(0.0, V.get('BRUSH_MM', 30.0) * MM, sp)
                            rho = np.hypot(own[:, 0] - SF.AXIS[0], own[:, 1] - SF.AXIS[1]); th_o = SF.theta(own)
                            uu = rho * th_o; zz = own[:, 2]
                            du = np.diff(uu); dz = np.diff(zz); b = s * ang[1:]
                            du2 = du * np.cos(b) - dz * np.sin(b); dz2 = du * np.sin(b) + dz * np.cos(b)
                            if V.get('BELL'):
                                # the bell (John 2026-12-02: "that bell shape near the forehead"; the photo's opening is
                                # a rounded arch, pupil-wide at the brow, bell.py): each step's heading on the forehead,
                                # off straight down, set absolutely: phi0 (inner piece to outer) past the hairline,
                                # flaring to phi1 over mm0..mm1 (the sheet falls first, then sweeps out)
                                f0i, f0o, f1i, f1o, m0, m1 = V['BELL'][:6]
                                ph = np.radians(f0i + (f0o - f0i) * u + ((f1i + (f1o - f1i) * u) - (f0i + (f0o - f0i) * u)) * PF.sm(m0 * MM, m1 * MM, sp))[1:]
                                if len(V['BELL']) > 6:
                                    # (the bell's dome: the inner pieces leave the part heading out by DOME degrees more and
                                    # turn down over dome_mm, so the opening widens fast at the top and its sides fall
                                    # straight, as the photo's arch: 0.09 HH wide at a fifth of the way to the brow)
                                    dd_, dm_ = V['BELL'][6], V['BELL'][7]
                                    ph = ph + np.radians(dd_ * (1 - u) * (1 - PF.sm(0.0, dm_ * MM, sp)))[1:]
                                ln_ = np.hypot(du, dz); wbl = PF.sm(0.0, 8 * MM, sp)[1:]
                                tu, tz = s * np.sin(ph), -np.cos(ph)
                                hu, hz = du / np.maximum(ln_, 1e-12), dz / np.maximum(ln_, 1e-12)
                                hu, hz = (1 - wbl) * hu + wbl * tu, (1 - wbl) * hz + wbl * tz
                                nh_ = np.maximum(np.hypot(hu, hz), 1e-12)
                                du2, dz2 = ln_ * hu / nh_, ln_ * hz / nh_
                            if V.get('BELL') and V.get('TANGENT', 1):
                                # (in 3D, on the skin's tangent plane: each step keeps its part along the skin's normal
                                # and its length, and only its heading across the skin is turned. The (u, z) map
                                # re-projected from the head's axis folded the inner hairs back on themselves where they
                                # come over the hairline heading forward, a turn of 150 degrees in one node, f85)
                                e_ = np.diff(own, axis=0)
                                nn_ = smp(own[:-1])[1]; nn_ /= np.maximum(np.linalg.norm(nn_, axis=1, keepdims=True), 1e-12)
                                dv = np.array([0, 0, -1.0]) + nn_[:, 2:3] * nn_; dv /= np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), 1e-12)
                                ov = s * np.cross(nn_, dv)      # (toward the piece's own side everywhere: signed by its own x it flipped node to node over the part, and hairs crossed the forehead)
                                en_ = (e_ * nn_).sum(1, keepdims=True) * nn_; et_ = e_ - en_
                                mg = np.linalg.norm(et_, axis=1, keepdims=True)
                                tg_ = np.cos(ph)[:, None] * dv + np.sin(ph)[:, None] * ov
                                if V.get('BROW_HOLD'):
                                    # (below the brow the skin under the hair is the eye socket, whose normal swings: the
                                    # heading turned against it curled the ends into hooks within 10 mm. There the hair
                                    # keeps the heading it had at the brow)
                                    zb_ = SF.PUPIL[1] + 0.06
                                    hold_ = PF.sm(zb_ - 0.01, zb_ + 0.02, own[:-1, 2])
                                    tg_ = tg_ * hold_[:, None] + (1 - hold_[:, None]) * tg_[np.maximum(np.argmax(hold_ < 0.5) - 1, 0)] if (hold_ < 0.5).any() else tg_
                                if V.get('FREEZE'):
                                    # (past the flare the heading is held in space: turned against the skin's normal it
                                    # followed the temple round and the outer ends curled back into loops, f95)
                                    i1 = np.where(sp[1:] > m1 * MM)[0]
                                    if len(i1): tg_[i1[0]:] = tg_[i1[0]]
                                hd_ = (1 - wbl[:, None]) * et_ / np.maximum(mg, 1e-12) + wbl[:, None] * tg_
                                hd_ /= np.maximum(np.linalg.norm(hd_, axis=1, keepdims=True), 1e-12)
                                ps_ = p0
                                if V.get('ARCH'):
                                    # The hair continues its own root's arch (John 2026-12-02: "The bend is not smooth and
                                    # not respecting the arch of the roots", "solve it properly for a smooth bend"). The
                                    # sweep is no longer a heading put in place of the hair's own: it is a turn added to
                                    # the solved hair's own heading, the angle between the bell's heading and its own,
                                    # eased along the hair (box of ARCH[2] mm twice) and grown in from nothing over
                                    # ARCH[1] mm with a quintic, starting ARCH[0] mm before the hairline. The join has the
                                    # solve's own tangent and curvature; the added bend is the eased angle's slope.
                                    back_, ease_, win_ = V['ARCH']
                                    ps_ = int(np.searchsorted(so, max(so[p0] - back_ * MM, 0.0)))
                                    f_own = np.arctan2((et_ * ov).sum(1), (et_ * dv).sum(1))
                                    be = (ph - f_own + np.pi) % (2 * np.pi) - np.pi
                                    zb_ = SF.PUPIL[1] + 0.06; ib = np.where(own[:-1, 2] < zb_)[0]
                                    if len(ib): be[ib[0]:] = be[ib[0]]        # (below the brow the turn is held, not chased)
                                    be[:ps_] = be[min(ps_, len(be) - 1)]
                                    sgm = float(np.median(np.linalg.norm(e_, axis=1))); wn = max(3, int(win_ * MM / max(sgm, 1e-9)) | 1)
                                    for _ in range(2):
                                        be = np.convolve(np.pad(be, wn // 2, mode='edge'), np.ones(wn) / wn, mode='valid')
                                    xq = np.clip((so[1:] - so[ps_]) / (ease_ * MM), 0, 1); wq_ = xq ** 3 * (10 - 15 * xq + 6 * xq * xq)
                                    fa = f_own + wq_ * be
                                    hd_ = np.cos(fa)[:, None] * dv + np.sin(fa)[:, None] * ov
                                e2 = np.where((np.arange(len(e_)) >= ps_)[:, None], en_ + mg * hd_, e_)
                                Y = np.r_[own[:1], own[0] + np.cumsum(e2, 0)]
                                # (and each point held at the solved hair's own height off the skin: the turned steps
                                # keep their normal part, which near the brow points into the skin)
                                hown = smp(own)[0]
                                for _ in range(4):
                                    dd_, gg_ = smp(Y); gg_ /= np.maximum(np.linalg.norm(gg_, axis=1, keepdims=True), 1e-12)
                                    df_ = (hown - dd_) * (np.arange(len(Y)) > ps_)
                                    if V.get('ARCH'):
                                        df_ = np.convolve(np.pad(df_, 4, mode='edge'), np.ones(9) / 9, mode='valid')
                                        gg_ = np.stack([np.convolve(np.pad(gg_[:, c], 4, mode='edge'), np.ones(9) / 9, mode='valid') for c in range(3)], 1)
                                        gg_ /= np.maximum(np.linalg.norm(gg_, axis=1, keepdims=True), 1e-12)
                                    Y = Y + gg_ * df_[:, None]
                            else:
                                u2 = np.r_[uu[:p0 + 1], uu[p0] + np.cumsum(du2[p0:])]; z2 = np.r_[zz[:p0 + 1], zz[p0] + np.cumsum(dz2[p0:])]
                                off_b = np.maximum(smp(own)[0], 1.5 * MM)
                                Q = skin_out(np.c_[u2 / np.maximum(rho, 1e-6), z2], off_b)
                                wq = PF.sm(0.0, 6 * MM, sp)[:, None] * (sp > 0)[:, None]
                                Y = (1 - wq) * own + wq * Q
                        below = np.where((Y[:, 2] < tip[1]) & (so > 20 * MM))[0]
                        Y = Y[:below[0] + 1] if len(below) else Y
                    elif V['SWEEP'] == 0 and V.get('DROPZ', 0.0) == 0:
                        Y = own.copy()          # (no sweep: the strand exactly as it fell; re-projecting it from the axis
                                                #  bent the top of the head into hooks at the part)
                    else:
                        Y = skin_out(thz_, off_); kk = so < 12 * MM; Y[kk] = own[kk]     # (over the part theta is undefined: the root as solved)
                        wb_ = PF.sm(12 * MM, 30 * MM, so)[:, None]; Y = (1 - wb_) * own + wb_ * Y
                    below = np.where((Y[:, 2] < tip[1] - (0.2 if V.get('MID_TURN') else 0.0)) & (so[:len(Y)] > 20 * MM))[0]
                    Y = Y[:below[0] + 1] if len(below) else Y
                elif V['HAND_MM'] > 0:
                    # follow the root (John: "your choice of direction is fighting the roots"): the solved strand as it is up
                    # to HAND_MM, then a curve leaving it along its own heading there and bending to the piece's tip
                    h = int(np.searchsorted(so, V['HAND_MM'] * MM)); P0 = own[h]; tg = own[h] - own[h - 2]; tg /= np.linalg.norm(tg)
                    tip3 = Y[-1]; mid3 = Y[int(len(Y) * V['MID_AT'])]
                    Lr = np.linalg.norm(tip3 - P0)
                    cc = [P0, P0 + tg * Lr * V['TAN'], mid3, tip3]
                    tt = np.linspace(0, 1, 200)[:, None]
                    Bz = (1 - tt) ** 3 * cc[0] + 3 * (1 - tt) ** 2 * tt * cc[1] + 3 * (1 - tt) * tt ** 2 * cc[2] + tt ** 3 * cc[3]
                    Y = np.r_[own[:h], Bz]
                    for _ in range(3):
                        dd, gg = smp(Y); gg /= np.maximum(np.linalg.norm(gg, axis=1, keepdims=True), 1e-9)
                        Y[1:] += (gg * np.maximum(V['CLEAR_MM'] * MM - dd, 0)[:, None])[1:]
                    for _ in range(10):
                        Y[h:-1] = 0.5 * Y[h:-1] + 0.25 * (Y[h - 1:-2] + Y[h + 1:])
                else:
                    Y = (1 - wb) * Oy + wb * Y
                dd, gg = smp(Y); gg /= np.maximum(np.linalg.norm(gg, axis=1, keepdims=True), 1e-9)
                Y[1:] += (gg * np.maximum(1.5 * MM - dd, 0)[:, None])[1:]
            te = 1 - V['POINT'] * rad[j] ** 1.5 * (0.6 + 0.4 * HK[2][q])                 # point cut: the edges shorter
            ne = max(3, int(round(te * len(Y))))
            paths.append(Y[:ne]); pid.append((p + 1) * s); qid.append(q)
print('pieces', len(set(pid)))
DG = np.array(DIAG)
for sd_ in (1, -1):
    m_ = DG[:, 0] == sd_
    print('side', sd_, 'n', m_.sum(), 'own vs styled at 8-30mm deg p50/p90', np.round(np.percentile(DG[m_, 1], [50, 90]), 0),
          'own out/up', np.round(np.median(DG[m_, 2:4], 0), 2), 'styled out/up', np.round(np.median(DG[m_, 4:6], 0), 2),
          'roots x mm p10/50/90', np.round(np.percentile(DG[m_, 6] / MM, [10, 50, 90]), 0))

import ponytail_render as PR, render as RD
if V['COMB'] > 0:
    # combed together (John: "Comb them together"): each strand's heading drawn toward the mean heading of the strands
    # rooted round it on its side, rebuilt from its root at its own length (bang_comb.comb's step 1), off the skin
    K = 60; Rr = np.array([y[0] for y in paths]); sd = np.sign(Rr[:, 0] + 1e-9)
    Rs = np.zeros((len(paths), K, 3)); Ln = np.zeros(len(paths))
    for i, y in enumerate(paths):
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(y, axis=0), axis=1))]; Ln[i] = a[-1]
        Rs[i] = np.stack([np.interp(np.linspace(0, a[-1], K), a, y[:, c]) for c in range(3)], 1)
    T = np.gradient(Rs, axis=1); T /= np.maximum(np.linalg.norm(T, axis=2, keepdims=True), 1e-12)
    dd, nn = cKDTree(Rr).query(Rr, k=V['COMB_K'])
    w = ((dd < V['COMB_MM'] * MM) & (sd[nn] == sd[:, None])).astype(float)
    Tm = (T[nn] * w[..., None, None]).sum(1) / np.maximum(w.sum(1), 1)[:, None, None]
    lock = PF.sm(0.0, 0.15, np.linspace(0, 1, K))[None, :, None]               # (the solved root is kept)
    Tc = T + V['COMB'] * lock * (Tm - T); Tc /= np.maximum(np.linalg.norm(Tc, axis=2, keepdims=True), 1e-12)
    C = Rs[:, :1] + np.concatenate([np.zeros((len(paths), 1, 3)), np.cumsum(Tc[:, :-1] * (Ln / (K - 1))[:, None, None], 1)], 1)
    for _ in range(2):
        dd_, gg = smp(C.reshape(-1, 3)); gg /= np.maximum(np.linalg.norm(gg, axis=1, keepdims=True), 1e-9)
        C = C + (gg * np.maximum(1.5 * MM - dd_, 0)[:, None]).reshape(C.shape) * (np.arange(K) > 0)[None, :, None]
    print('comb moved mm p50/p90', np.round(np.percentile(np.linalg.norm(C - Rs, axis=2).max(1) / MM, [50, 90]), 1))
    paths = list(C)
if V['OWN'] and V['SOLVE']:
    sg = PL.NAT_SEG_MM * MM
    ns = np.array([max(4, int(np.linalg.norm(np.diff(y, axis=0), axis=1).sum() / sg) + 1) for y in paths]); Nn = int(ns.max())
    X0 = np.zeros((len(paths), Nn, 3))
    for i, y in enumerate(paths):
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(y, axis=0), axis=1))]; ss = np.arange(ns[i]) * sg
        X0[i, :ns[i]] = np.stack([np.interp(ss, a, y[:, c]) for c in range(3)], 1); X0[i, ns[i]:] = X0[i, ns[i] - 1]
    arc = np.arange(Nn)[None] * sg * np.ones((len(paths), 1))
    wset = 1 - (1 - V['SET_TIP']) * PF.sm(V['SET_MM'][0] * MM, V['SET_MM'][1] * MM, arc)
    d0 = RS.HR._sample(hsdf, X0.reshape(-1, 3))[0].reshape(X0.shape[:2])
    keep_ = np.where(~gone)[0]; live = np.arange(X.shape[1])[None] < n[keep_][:, None]
    under = (X[keep_][live], np.repeat(hairs[keep_], live.sum(1)) * RS.HR.HAIR_AREA_MM2 * PL.NAT_SEG_MM)
    Lp = dict(LH.LOOSE, seg_mm=PL.NAT_SEG_MM)
    hs = hairs[gi][np.array(qid)]
    key = (SC.arr_key(X0, ns, hs, wset), sorted(V.items()), SC.src_key(open(RS.HR.__file__).read()))
    Xs, rep = SC.cached(O + '/stages', 'fringerods', key, lambda: RS.HR.solve(
        X0, ns, hsdf, sg, hairs=hs, rest=X0, passes=V['PASSES'], gravity=Lp['gravity'], bend=Lp['bend'], bend_tip=Lp['bend_tip'],
        clear=1.5 * MM, friction=Lp['friction'], fill_rest=HV.PACKING, fill_voxel=Lp['fill_voxel_mm'] * MM, mm=MM,
        styled=(X0, wset * V['SET_W']), floor=(np.maximum(d0, 0) * wset, 1.0), under=under, final_lengths=30))
    rep = {k_: rep[k_] for k_ in ('moved_mm', 'inside', 'stretch_worst') if k_ in rep}
    drop = [float(np.linalg.norm(Xs[i, ns[i] - 1] - X0[i, ns[i] - 1]) / MM) for i in range(len(ns))]
    print('solve', rep, 'tip moved by gravity mm p50/p90', np.round(np.percentile(drop, [50, 90]), 1))
    paths = [Xs[i, :ns[i]] for i in range(len(ns))]
    allpts = np.concatenate(paths); hh = smp(allpts)[0] / MM; zz = allpts[:, 2]
    brow = SF.PUPIL[1] + 0.06
    tips = np.array([p[-1] for p in paths]); ht = smp(tips)[0] / MM
    print('fringe off skin mm: above brow p50 %.1f, below brow p50 %.1f p90 %.1f, tips p50 %.1f p90 %.1f' % (np.median(hh[zz > brow + 0.05]), np.median(hh[zz < brow]), np.percentile(hh[zz < brow], 90), np.median(ht), np.percentile(ht, 90)))
# (John 2026-12-02: "Fix your code for the ends get rid of it": the end gather is gone; the ends are as cut)
KCH = int(V.get('CHILDREN', 1)); hch = np.ones(len(paths))
SHEET_REPORT = {}
if V.get('SHEET'):
    # Each piece as one sheet, as the creator's ponytail does it (bangs_creator_asset.tail_locks and root_solve._style,
    # John 2026-12-02: "Look at how the pony tail bent and twisted a sheet of hair and do the same for bangs"): the
    # piece's middle line carries a frame (Bishop: carried along the line without spin), every hair keeps its place
    # across the sheet in that frame, the sheet is flattened to RIBBON of its width, and the frame rolls at ROLL_DEG per
    # 10 mm past the hairline. Hairs keep their own roots and join the sheet over JOIN_MM past the hairline.
    ds = 1.0 * MM; rib = V.get('RIBBON', 0.5); roll = np.radians(V.get('ROLL_DEG', 12.0)) / (10 * MM)
    jn = V.get('JOIN_MM', [5.0, 25.0]); gtip = V.get('SHEET_TIP', 1.0)
    rng3 = np.random.default_rng(13); new = []; npid = []; hch = []; ACR = []
    pid_a = np.array(pid)
    for p_ in np.unique(pid_a):
        gi_ = np.where(pid_a == p_)[0]; s_ = np.sign(p_)
        u_piece = float(np.clip(np.median(np.abs(SF.theta(np.array([paths[i][0] for i in gi_])))) / V['SECT_TH'], 0, 1)); G = []; Lg = []; C0 = []
        zh_ = V.get('HAIRLINE_Z', 0.85) - 0.02
        for i in gi_:
            y = paths[i]; a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(y, axis=0), axis=1))]
            ss = np.arange(0, a[-1], ds); g = np.stack([np.interp(ss, a, y[:, c]) for c in range(3)], 1)
            G.append(g); Lg.append(len(ss))
            below = np.where(g[:, 2] < zh_)[0]; C0.append(int(below[0]) if len(below) else len(g) - 1)
        # (each hair is placed by its arc past where it crosses the hairline, not from its root: the pieces span 60 mm of
        # depth, and averaging a hair still on top of the head with one already on the forehead bent the middle line
        # and cut the left inner piece 7 mm high, f76)
        C0 = np.array(C0)
        if V.get('BY_ANGLE') == 3: u_piece = float(np.clip(np.median([abs(SF.theta(g[c][None])[0]) for g, c in zip(G, C0)]) / V.get('CROSS_TH', V['SECT_TH']), 0, 1))
        # The sheet starts ROOT_BACK mm before the hairline, on the scalp (John 2026-12-02: "Need to see some twisting
        # and bending of the roots not just bend the ends"): each hair joins from as far back as it has (bk nodes),
        # still placed by its arc from the hairline crossing, and the roll runs from the sheet's start.
        bk = np.minimum(int(V.get('ROOT_BACK', 0.0) * MM / ds), np.maximum(C0 - 3, 0)); NBk = int(bk.max()); S0 = C0 - bk; off = NBk - bk
        post = np.array(Lg) - S0
        Nm = int((post + off).max()); A = np.full((len(G), Nm, 3), np.nan)
        for k_, g in enumerate(G): A[k_, off[k_]:off[k_] + post[k_]] = g[S0[k_]:]
        alive = (~np.isnan(A[..., 0])).sum(0); thr_ = min(V.get('MID_ALIVE', max(2, len(G) // 3)), len(G))
        Nm = max(NBk + 4, int(np.where(alive >= thr_)[0].max()) + 1)
        if V.get('MID_PAD', 1):
            # (each hair carried on along its last heading to the middle's end before the mean: as hairs ended the mean
            # of those left jumped sideways, and the sheet's ends followed it into hooks)
            for k_ in range(len(G)):
                e_ = off[k_] + post[k_]
                if e_ < Nm:
                    tl = A[k_, e_ - 1] - A[k_, e_ - 2] if e_ > 1 else np.array([0, 0, -ds])
                    A[k_, e_:Nm] = A[k_, e_ - 1] + np.outer(np.arange(1, Nm - e_ + 1), tl)
        mid = np.nanmean(A[:, :Nm], 0)
        if V.get('MID_TAN'):
            # (the middle line built from the hairs' mean heading, station by station, out from the hairline crossing:
            # the mean of their positions jumped wherever a hair began, since each hair joins at its own root, and the
            # sheet on the scalp turned 21 degrees per 10 mm where the solve's own hairs turn 11, f119)
            dA = np.diff(A[:, :Nm], axis=1); cnt = (~np.isnan(dA[..., 0])).sum(0)
            mT = np.where(cnt[:, None] > 0, np.nansum(dA, 0) / np.maximum(cnt, 1)[:, None], np.nan)
            for c in range(3):
                bad = np.isnan(mT[:, c])
                if bad.any(): mT[bad, c] = np.interp(np.where(bad)[0], np.where(~bad)[0], mT[~bad, c])
            for _ in range(6): mT[1:-1] = 0.5 * mT[1:-1] + 0.25 * (mT[:-2] + mT[2:])
            mT *= ds / np.maximum(np.linalg.norm(mT, axis=1, keepdims=True), 1e-12)
            m0_ = np.nanmean(A[:, NBk], 0); mid = np.zeros((Nm, 3)); mid[NBk] = m0_
            mid[NBk + 1:] = m0_ + np.cumsum(mT[NBk:], 0); mid[:NBk] = m0_ - np.cumsum(mT[:NBk][::-1], 0)[::-1]
        for c in range(3):                                       # (a station no hair reaches: carried from its neighbours)
            bad = np.isnan(mid[:, c])
            if bad.any(): mid[bad, c] = np.interp(np.where(bad)[0], np.where(~bad)[0], mid[~bad, c])
        for _ in range(8): mid[1:-1] = 0.5 * mid[1:-1] + 0.25 * (mid[:-2] + mid[2:])
        if V.get('MID_TURN'):
            # (the outermost piece is face framing and falls as solved: on the right its middle line never passed the
            # hairline test and it hung as solved, on the left it was swept over the temple into a ball 30 mm wide
            # and 26 mm thick, John 2026-12-02: "the left looks weird like a bulb")
            _m0 = mid.copy(); mid = turn_line(mid, s_, u_piece) if u_piece < V.get('SWEEP_MAX_U', 9) else mid
            _hd = lambda m_: ' '.join('%4.0f' % np.degrees(np.arctan2((m_[min(k_ + 5, Nm - 1), 0] - m_[k_ - 5, 0]) * s_, -(m_[min(k_ + 5, Nm - 1), 2] - m_[k_ - 5, 2]))) for k_ in range(NBk, min(NBk + 91, Nm - 5), 10))
            print('middle %3d u %.2f heading off down, front view, per 10 mm past the hairline: own %s | swept %s' % (p_, u_piece, _hd(_m0), _hd(mid)))
        if False: pass        # (the piece swept as one sheet: its middle line turned, not each hair)
        T = np.gradient(mid, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
        k0 = NBk
        nrm = smp(mid[k0:k0 + 1])[1][0]; nrm /= np.linalg.norm(nrm)
        d1 = np.cross(T[k0], nrm); d1 /= np.linalg.norm(d1)        # across the piece, on the skin
        D1 = np.zeros_like(mid); D1[k0] = d1
        for k_ in range(k0 + 1, Nm):                               # (Bishop frame: no spin of its own)
            v = D1[k_ - 1] - (D1[k_ - 1] @ T[k_]) * T[k_]; D1[k_] = v / np.linalg.norm(v)
        for k_ in range(k0 - 1, -1, -1):
            v = D1[k_ + 1] - (D1[k_ + 1] @ T[k_]) * T[k_]; D1[k_] = v / np.linalg.norm(v)
        D2 = np.cross(T, D1)
        sm_ = np.arange(Nm) * ds                                   # arc from the sheet's start
        psi = s_ * roll * sm_
        if V.get('ROLL_MM'):
            # (the roll is made at the roots and then held, as a round brush sets it: ROLL_DEG per 10 mm at the sheet's
            # start, easing off over ROLL_MM. Rolled at one rate to the tip a 140 mm piece turned 140 degrees, stood on
            # its edge on the forehead and threw its edge hairs 30 to 43 mm off the skin, f124)
            Lr_ = V['ROLL_MM'] * MM; psi = s_ * roll * Lr_ * np.tanh(sm_ / Lr_)
        flat = 1 - (1 - rib) * PF.sm(jn[0] * MM, jn[1] * MM, sm_)
        gw = 1 - (1 - gtip) * PF.sm(V.get('GATHER_FROM', 0.5), 1.0, np.arange(Nm) / max(Nm - 1, 1))
        wj = PF.sm(jn[0] * MM, jn[1] * MM, sm_)
        ab = np.array([[(A[k_, k0] - mid[k0]) @ D1[k0], (A[k_, k0] - mid[k0]) @ D2[k0]] for k_ in range(len(G))])
        order = np.argsort(ab[:, 0])
        SHEET_REPORT[int(p_)] = dict(width_mm=round(float(np.ptp(ab[:, 0]) / MM), 1), thick_mm=round(float(np.ptp(ab[:, 1]) / MM), 1),
                                     length_mm=round(float(Nm * ds / MM), 0), hairs=len(G))
        for r_, k_ in enumerate(order):
            j_ = order[r_ + 1] if r_ < len(order) - 1 else order[max(r_ - 1, 0)]
            for c_ in range(KCH):
                u_ = 0.0 if c_ == 0 else rng3.uniform(0.0, 1.0) * (1 if r_ < len(order) - 1 else 0.5)
                own = G[k_]; c0_ = S0[k_]
                pk_ = int(post[k_] + u_ * (post[j_] - post[k_])); pk_ = max(2, min(pk_, Nm - off[k_] + (0 if V.get('NO_EXT') else 4)))
                Lc = c0_ + pk_
                if len(own) < Lc: own = np.r_[own, own[-1] + np.outer(np.arange(1, Lc - len(own) + 1), own[-1] - own[-2])]
                own = own[:Lc]
                # the neighbour's line, aligned at the hairline too, for the child's fan
                oj = G[j_][max(C0[j_] - bk[k_], 0):]
                if len(oj) < pk_:                # (on along its last heading: padded with its last point, the neighbour stood
                    tj = oj[-1] - oj[-2] if len(oj) > 1 else T[-1] * ds          #  still and drew the child's end back into a loop)
                    oj = np.r_[oj, oj[-1] + np.outer(np.arange(1, pk_ - len(oj) + 1), tj)]
                oj = oj[:pk_]
                a_, b_ = ab[k_] + u_ * (ab[j_] - ab[k_]); b_ += (rng3.random() - 0.5) * 1.0 * MM
                jl = np.arange(pk_); jj = jl + off[k_]; kk = np.minimum(jj, Nm - 1)
                cu, su = np.cos(psi[kk]), np.sin(psi[kk])
                pa, pb = a_ * gw[kk], b_ * flat[kk] * gw[kk]
                sheet = mid[kk] + (pa * cu - pb * su)[:, None] * D1[kk] + (pa * su + pb * cu)[:, None] * D2[kk]
                sheet = sheet + np.maximum(jj - (Nm - 1), 0)[:, None] * ds * T[-1]
                post_own = own[c0_:]
                fan = PF.sm(0.0, 15 * MM, (jj - NBk) * ds)[:, None]
                base = post_own + u_ * fan * (oj - post_own)
                wjh = PF.sm(jn[0] * MM, jn[1] * MM, jl * ds)       # (each hair eases onto the sheet from its own start)
                Yp = base + wjh[:, None] * (sheet - base)
                d0_ = np.maximum(smp(base)[0], 1.5 * MM)
                for _ in range(3):
                    dd, gg = smp(Yp); gg /= np.maximum(np.linalg.norm(gg, axis=1, keepdims=True), 1e-9)
                    Yp += gg * np.maximum(d0_ - dd, 0)[:, None]
                Y = np.r_[own[:c0_], Yp]
                if V.get('END_LIFT'):
                    # (the round brush lifts the ends off the face, John 2026-12-02: "not lifting on the bottom properly":
                    # each hair's last END_LIFT[1] share stands off the skin by up to END_LIFT[0] mm at the tip, more on
                    # the inner pieces, whose ends lay on the forehead)
                    fr_ = np.arange(len(Y)) / max(len(Y) - 1, 1)
                    gl_ = PF.sm(1 - V['END_LIFT'][1], 1.0, fr_) * (1 - 0.5 * u_piece)
                    nn2 = smp(Y)[1]; nn2 /= np.maximum(np.linalg.norm(nn2, axis=1, keepdims=True), 1e-9)
                    ns_ = np.stack([np.convolve(np.pad(nn2[:, c], 4, mode='edge'), np.ones(9) / 9, mode='valid') for c in range(3)], 1)
                    Y = Y + ns_ * (V['END_LIFT'][0] * MM * gl_)[:, None]
                if V.get('FAIR', 0):
                    # (faired as the ponytail's lines are, docs/hair/ponytail-recipe.md: no node turning over 20 degrees;
                    # the root's first nodes kept, then held off the skin at the height it had)
                    hY = np.maximum(smp(Y)[0], 1.5 * MM)
                    # (the solve crumples the inner hairs where they crest the lift, 20 to 50 mm from the root: zigzags
                    # 1 to 3 mm across that turn 90 to 170 degrees, 254 of 825 front strands; a box of FAIR_W nodes
                    # passed three times takes them out, the root's first nodes held)
                    w_ = int(V.get('FAIR_W', 7)); w_ += 1 - w_ % 2
                    for _ in range(int(V['FAIR'])):
                        Z_ = np.stack([np.convolve(np.pad(Y[:, c], w_ // 2, mode='reflect', reflect_type='odd'), np.ones(w_) / w_, mode='valid') for c in range(3)], 1)
                        ramp = PF.sm(2.0, 8.0, np.arange(len(Y)).astype(float))[:, None]
                        Y = Y + ramp * (Z_ - Y)
                    for _ in range(3):
                        dd, gg = smp(Y); gg /= np.maximum(np.linalg.norm(gg, axis=1, keepdims=True), 1e-9)
                        df = np.maximum(hY - dd, 0)
                        for _ in range(3):              # (the push eased along the hair: a node-by-node push made bumps)
                            df = np.maximum(df, np.convolve(np.pad(df, 4, mode='edge'), np.ones(9) / 9, mode='valid'))
                            df = np.convolve(np.pad(df, 4, mode='edge'), np.ones(9) / 9, mode='valid')
                        gs = np.stack([np.convolve(np.pad(gg[:, c], 4, mode='edge'), np.ones(9) / 9, mode='valid') for c in range(3)], 1)
                        gs /= np.maximum(np.linalg.norm(gs, axis=1, keepdims=True), 1e-9)      # (and the push's direction eased too:
                        Y[3:] += (gs * df[:, None])[3:]                                      #  under the brow it swings node to node)
                if V.get('TRUE_LEN', 1):
                    # (each hair at its own length along its own path, John 2026-12-02: "The inner hairs are still
                    # strained". Offset copies of a turning middle line stretched the hairs on the outside of the turn
                    # 1.2x, 2.4x the worst; drawn at its own length a hair outside the turn ends sooner)
                    sa_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]
                    want = np.arange(len(Y)) * ds
                    Y = np.stack([np.interp(want, sa_, Y[:, c]) for c in range(3)], 1)[want <= sa_[-1] + 1e-12]
                # (the umbrella cut kept: the sheet hair ends where it passes its guide's cut height)
                zc_ = G[k_][-1, 2] + u_ * (G[j_][-1, 2] - G[k_][-1, 2])
                if V.get('MID_TURN'): zc_ += 0.2                   # (the hairs came uncut by 0.2 HH: cut here, after the sweep)
                cut_ = np.where((Y[:, 2] < zc_) & (np.arange(len(Y)) > c0_ + 5))[0]
                if len(cut_): Y = Y[:cut_[0] + 1]
                if V.get('END_CUT'):
                    # (the ends point cut and thinned, John 2026-12-02: "Improve the ends of the bangs they are clumps":
                    # the umbrella cut left every tip within 2 mm of one height and the guide's children ending together,
                    # 46% of tips within 1 mm of four others. A stylist point cuts into the ends with the scissors held
                    # upright, a few mm to 20 mm deep, deeper at a piece's edges so each piece ends in a soft point, and
                    # the cut hairs separate. Here each hair loses a random length, up to END_CUT[0] mm, more toward the
                    # piece's edges (END_CUT[1] the edge's extra share), and its last END_CUT[2] mm drift apart across
                    # the piece and off the skin by up to END_CUT[3] mm, eased in, so the tips fan instead of bunching)
                    dep_, edge_, fan_mm, fan_ = V['END_CUT']
                    wpc = max(np.ptp(ab[:, 0]), 1e-9); ed_ = np.clip(abs(a_ - np.median(ab[:, 0])) / (0.5 * wpc), 0, 1)
                    cut_mm = dep_ * rng3.random() ** 1.5 * (1 - edge_ + edge_ * ed_ ** 1.5) + edge_ * dep_ * 0.5 * ed_ ** 2
                    nk = int(round(cut_mm * MM / ds))
                    if len(Y) - nk > c0_ + 10: Y = Y[:len(Y) - nk]
                    sY = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]
                    wf = PF.sm(sY[-1] - fan_mm * MM, sY[-1], sY)[:, None]
                    kq = np.minimum(np.arange(len(Y)) - c0_ + off[k_], Nm - 1).clip(0)
                    ac_ = D1[kq] * np.cos(psi[kq])[:, None] + D2[kq] * np.sin(psi[kq])[:, None]
                    nrm_ = smp(Y)[1]; nrm_ /= np.maximum(np.linalg.norm(nrm_, axis=1, keepdims=True), 1e-9)
                    Y = Y + wf * (fan_ * MM * ((rng3.random() - 0.5) * 2 * ac_ + rng3.random() * 0.6 * nrm_))
                new.append(Y); npid.append(p_); hch.append(1.0 / KCH); ACR.append((p_, a_, c0_))
        # the bend per 10 mm along the middle past the hairline
        tt_ = T[k0:]; ang = np.degrees(np.arccos(np.clip((tt_[10:] * tt_[:-10]).sum(1), -1, 1)))
        SHEET_REPORT[int(p_)]['bend_deg_per_10mm'] = round(float(np.median(ang)), 1) if len(ang) else 0
    paths = new; pid = npid; hch = np.array(hch); np.save(O + '/%s-across.npy' % name, np.array(ACR, float))
    print('sheets', json.dumps(SHEET_REPORT))
    print('roll %.0f deg per 10 mm, ribbon %.2f of width' % (V.get('ROLL_DEG', 12.0), rib))
elif KCH > 1:
    # the guide's hair spread across the gap to its neighbour (docs/hair-building-guide.md Layer 3.6: spread the
    # strands across the whole gap so the fringe reads as one mass); the same hair, RENDER_HAIRS shared by the children
    K = 60; Rs = np.zeros((len(paths), K, 3))
    for i, y in enumerate(paths):
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(y, axis=0), axis=1))]
        Rs[i] = np.stack([np.interp(np.linspace(0, a[-1], K), a, y[:, c]) for c in range(3)], 1)
    mid = Rs[:, K // 2]; sd = np.sign(Rs[:, 0, 0] + 1e-9)
    _, nn = cKDTree(mid).query(mid, k=4)
    rng2 = np.random.default_rng(11); new = []
    for i in range(len(paths)):
        cand = [j for j in nn[i, 1:] if sd[j] == sd[i]] or [i]
        for c_ in range(KCH):
            j = cand[c_ % len(cand)]; u_ = 0.0 if c_ == 0 else rng2.uniform(0.15, 0.85)
            # (each child grows from its own guide's root and fans out toward the neighbour only below the
            # hairline: a blend from the root put roots in the air between two roots and crossed the part, John
            # 2026-12-02 "What are those clumps")
            zr = Rs[i, 0, 2]; fan = PF.sm(zr - 0.01, zr - 0.09, Rs[i, :, 2])[:, None]
            Y = Rs[i] + u_ * fan * (Rs[j] - Rs[i])
            dd, gg = smp(Y); gg /= np.maximum(np.linalg.norm(gg, axis=1, keepdims=True), 1e-9)
            Y[1:] += (gg * np.maximum(1.5 * MM - dd, 0)[:, None])[1:]
            new.append(Y)
    paths = new; pid = list(np.repeat(pid, KCH)); hch = np.full(len(paths), 1.0 / KCH)
    print('children', KCH, 'fringe paths', len(paths))
# the lift gauge (John 2026-12-02: "Your comb messed with the lift again it should be hanging not on the skin"): every
# step after the solve may move the fringe but not lower it. Median height off the skin at 10/20/40/60 mm of arc,
# bangs against the base solve's strand on the same root; more than LIFT_TOL_MM lower fails the build.
def _prof(y, at=(10, 20, 40, 60)):
    a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(y, axis=0), axis=1))] / MM
    pts = np.array([[np.interp(m_, a, y[:, c]) for c in range(3)] for m_ in at])
    h = smp(pts)[0] / MM; h[np.array(at) > a[-1]] = np.nan
    return h
_ri = cKDTree(roots).query(np.array([p[0] for p in paths[::7]]))[1]
_hb = np.array([_prof(X[i, :n[i]]) for i in _ri]); _hf = np.array([_prof(p) for p in paths[::7]])
_lb, _lf = np.nanmedian(_hb, 0), np.nanmedian(_hf, 0)
print('lift gauge, off skin mm at 10/20/40/60: base %s  bangs %s' % (np.round(_lb, 1), np.round(_lf, 1)))
if np.nanmax(_lb - _lf) > V.get('LIFT_TOL_MM', 1.0):
    sys.exit('FAIL lift gauge: the bangs sit %.1f mm lower than the solve (limit %.1f)' % (np.nanmax(_lb - _lf), V.get('LIFT_TOL_MM', 1.0)))
tips = np.array([p[-1] for p in paths]); tz = tips[:, 2]; tt = SF.theta(tips)
for sd_ in (1, -1):
    m_ = np.sign(tips[:, 0]) == sd_
    print('side', sd_, 'tip theta p10/50/90', np.round(np.percentile(np.abs(tt[m_]), [10, 50, 90]), 2), 'tip z p10/50/90', np.round(np.percentile(tz[m_], [10, 50, 90]), 2))
from PIL import Image
RD.HEAD_CLOUD = SF.load_head(head); RD.SCALP_F = B['F']
keep = np.where(~gone)[0]
allp = np.array([PR.resample(X[q, :n[q]]) for q in keep] + [PR.resample(y) for y in paths])
H = np.r_[np.full(len(keep), PL.RENDER_HAIRS), PL.RENDER_HAIRS * hch * (1 if V['OWN'] else V['DENS'] / V['PER'])]
np.save(O + '/%s-paths.npy' % name, np.array([PR.resample(y) for y in paths])); np.save(O + '/%s-pid.npy' % name, np.array(pid)); np.save(O + '/%s-gone.npy' % name, np.where(gone)[0]); np.save(O + '/%s-raw.npy' % name, np.array(paths, dtype=object), allow_pickle=True)
if V.get('NO_RENDER'): print('wrote', name); sys.exit()
rows = []
for box, azs in (((-1.0, 1.0, -0.9, 1.2), (0, 35, 90, 180)), ((-0.5, 0.5, 0.36, 1.12), tuple(V.get('CLOSE_AZ', (0, 25, 55, 90))))):
    row = []
    for az in azs:
        cv = RD.Canvas(750, az, box)
        bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
        row.append((RD.to_srgb(RD.render_hair(cv, allp, 'full', bg, zb, H)) * 255).astype(np.uint8))
    rows.append(np.concatenate(row, 1))
w = min(r.shape[1] for r in rows)
Image.fromarray(np.concatenate([r[:, :w] for r in rows], 0)).save(O + '/%s.png' % name)
print('wrote', name)
