"""The face rebuilt from the guide head (John 2026-12-11: "study the face model the hair thread is currently using for clay
renders", then "rebuild the face properly using that as a guide").

The guide is the Face Creator's own export, the head the hair thread renders in clay (data/guide_head_creator.json.gz, a
copy of hair-rebuild/curtain-bangs/headmesh.json.gz: skin, two eyeballs, two ears, in head heights). Its lids are one
closed skin that rolls over the margin and closes behind the eyeball; its mouth is closed with a soft lip line.

What went wrong before (the old tissue_warp.py on reference_head_v32b, both deleted 2026-12-11): a cut-open head with a loose caruncle, then five stacked
repairs (feature warp, lid stretch, eyeball seating, lip sculpt, fairing), each trading the approved shape for an average.

Here there is ONE smooth move and nothing after it:
  1. align: the guide set rigidly on the skull, turning and scaling about the eyeball's centre (no bending), to the
     pose and size that best agree with the depth pegs (De Greef 2006);
  2. warp: one smoothing biharmonic warp (Kaehler 2003; spline_fit below) through the pegs, the vault, the eyes and the neck
     base. No feature rules: the eye opening, lids, nose and mouth keep the guide's own shape and only ride the warp;
  3. the eyeballs are the guide's own, set on our measured centres at the measured radius (Bekerman 2014, 24.2 mm).
Numpy only (it runs inside Blender). Stages cached on disk.

    python3 blender/face/guide_face.py SKULL_DIR OUT [--cache DIR]
"""
import gzip, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skull_landmarks as SL, skull_sdf as SS, tissue_sdf as TS, face_pegs as FP

GUIDE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'guide_head_creator.json.gz')
PAINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'guide_head_paint.npz')
MM_PER_HH = 219.0      # the creator's unit, mm per head height (blender/hair/curtain/guides.py M_PER_HH)
ALIGN_PITCH = (-12.0, 12.0)   # degrees searched
ALIGN_SCALE = (0.90, 1.12)
ALIGN_CLIP = 4.0       # a peg's pull on the pose is capped at this many SD, so one bad peg cannot tip the head


def load_guide():
    d = json.load(gzip.open(GUIDE)); cv = lambda P: np.c_[P[:, 0], P[:, 2], -P[:, 1]] * MM_PER_HH      # (creator: x, -forward, up) to (x, up, forward) mm
    parts = [(cv(np.array(o['p'], float).reshape(-1, 3)), np.array(o['f'], np.int64).reshape(-1, 3)) for o in d['parts']]
    skin, eyes, ears = parts[0], [p for p in parts[1:3]], [p for p in parts[3:5]]
    e = max(eyes, key=lambda p: p[0][:, 0].mean())[0]; c = e.mean(0)
    for _ in range(30):
        r = np.linalg.norm(e - c, axis=1); c = c + ((e - c) * ((r - np.median(r)) / r)[:, None]).mean(0)
    cat = lambda ps: (np.concatenate([p[0] for p in ps]), np.concatenate([p[1] + k for p, k in zip(ps, np.cumsum([0] + [len(p[0]) for p in ps[:-1]]))]))
    eV, eF = cat(eyes); aV, aF = cat(ears)
    return dict(V=skin[0], F=skin[1], eyeV=eV, eyeF=eF, earV=aV, earF=aF, eye_c=c, eye_r=float(np.median(np.linalg.norm(e - c, axis=1))))


def similarity(P, c0, c1, pitch, scale):
    """turn about the x axis and scale about c0, then carry c0 to c1"""
    a = np.radians(pitch); R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return (P - c0) @ R.T * scale + c1


def align(g, pegs):
    """the pose and size (pitch, scale, about the eyeball) that best agree with the pegs; x stays mirrored"""
    L, _ = SL.landmarks(); _, ec = TS.eyeballs(L); c0 = g['eye_c'] * [0, 1, 1]; c1 = ec * [0, 1, 1]
    def cost(p, s):
        V = similarity(g['V'], c0, c1, p, s); tot = 0.0
        for (mu, sd), q, n in zip(pegs['pegs'], pegs['pq'], pegs['pn']):
            th = FP.first_hit(V, g['F'], q, n); tot += ALIGN_CLIP ** 2 if th is None else min(((th - mu) / sd) ** 2, ALIGN_CLIP ** 2)
        return tot
    best = (1e18, 0.0, 1.0); trail = []
    P = np.linspace(*ALIGN_PITCH, 7); S = np.linspace(*ALIGN_SCALE, 7)
    for rnd in range(3):
        for p in P:
            for s in S:
                c = cost(p, s); trail.append((round(float(p), 2), round(float(s), 4), round(c, 1)))
                if c < best[0]: best = (c, float(p), float(s))
        dp = (P[1] - P[0]); ds = (S[1] - S[0]); P = np.linspace(best[1] - dp, best[1] + dp, 5); S = np.linspace(best[2] - ds, best[2] + ds, 5)
    return dict(pitch=best[1], scale=best[2], cost=best[0], c0=c0, c1=c1, cost_unaligned=cost(0.0, 1.0))


WARP_SMOOTH = float(os.environ.get('GUIDE_SMOOTH', '30'))   # John 2026-12-11 "gentle warp". At 10 one peg (Sub canina, 3.6 mm out at one point 20 mm
                       # from the midline while its neighbours asked 0.4) raised a ridge from the mouth corner down the chin; at 30 the
                       # pegs steer only the broad shape (bend added beside the chin 0.05 deg/mm against 0.14; face points bent more
                       # than 1 deg/mm over the master 13 against 72; pegs within one SD 15 of 30, within two 27). EXPERIMENTAL weight. 0 passes through every peg exactly, which dents the
                       # guide's surface at each peg (preview 2026-12-11: dimples on the forehead, lower lip and cheeks, because the
                       # pegs are single points 10 to 30 mm apart asking for moves of up to 6 mm that their neighbours do not share).
                       # Each peg is allowed its own tolerance, weighted by its SD squared (De Greef 2006), so a peg the population
                       # itself varies on is held more loosely.
PAIR_TOL = dict(eye=0.01, vault=1.0, neck=0.25)   # tolerances (mm squared) of the pairs that are not pegs: the eyes are held tight


JAW_STEP = 6.0         # the mandible's lower border sampled this often, mm (John 2026-12-11: two pegs left bone showing between them)
JAW_PEGS = ('Beneath chin', 'Mid mandibular', 'Gonion')   # De Greef 2006: 5.6 (SD 1.3), 11.4 (2.4), 14.4 (2.6); the border's depth runs between them
DROP_PAIRS = ('Labrale inferius',)   # John 2026-12-11: the master's lower lip is kept (the lip's shape is the design, not a bone fact); still gauged


def jaw_border(cp, V0, F, skull):
    """pairs along the mandible's lower border: at each JAW_STEP along the path chin, mid mandible, angle, the lowest bone
    point in the slice across the path, its skin along the bone's normal sent to the depth interpolated between the pegs"""
    nm = [str(n) for n in cp['pname']]; Q = []; MU = []; SD = []
    for p in JAW_PEGS:
        k = nm.index(p); Q.append(cp['pq'][k] * [1 if cp['pq'][k][0] >= 0 else -1, 1, 1]); MU.append(cp['pegs'][k][0]); SD.append(cp['pegs'][k][1])
    Q = np.array(Q); Q[0, 0] = 0.0; seg = np.linalg.norm(np.diff(Q, axis=0), axis=1); arc = np.r_[0, np.cumsum(seg)]
    Vm = skull['Vm']; Nm = SS.normals(skull['Vm'], skull['Qm']); src, dst, names = [], [], []
    for a in np.arange(JAW_STEP, arc[-1] - JAW_STEP / 2, JAW_STEP):
        i = min(np.searchsorted(arc, a) - 1, len(seg) - 1); f = (a - arc[i]) / seg[i]; P = Q[i] + f * (Q[i + 1] - Q[i]); tng = (Q[i + 1] - Q[i]) / seg[i]
        sl = np.abs((Vm - P) @ tng) < 1.0; sl &= np.linalg.norm(Vm - P, axis=1) < 15
        if not sl.any(): continue
        k = np.nonzero(sl)[0][np.argmin(Vm[sl, 1])]; q, n = Vm[k], Nm[k]
        mu = np.interp(a, arc, MU); sd = np.interp(a, arc, SD); th = FP.first_hit(V0, F, q, n)
        if th is None: continue
        for sx in (1, -1):
            src.append((q + th * n) * [sx, 1, 1]); dst.append((q + mu * n) * [sx, 1, 1]); names.append('jaw border sd=%.2f' % sd)
    keep = np.array([str(n).replace(' (mirror)', '') not in DROP_PAIRS for n in cp['names']])
    out = dict(cp); out['S'] = np.r_[cp['S'][keep], np.array(src)]; out['D'] = np.r_[cp['D'][keep], np.array(dst)]; out['names'] = np.r_[cp['names'][keep], np.array(names)]
    return out


def pair_weights(cp):
    sd = {str(n): float(v[1]) for n, v in zip(cp['pname'], cp['pegs'])}; w = []
    for n in cp['names']:
        b = str(n).replace(' (mirror)', '')
        if b.startswith('jaw border sd='): w.append(float(b.split('=')[1]) ** 2); continue
        w.append(sd[b] ** 2 if b in sd else PAIR_TOL['eye'] if b in ('cornea', 'eyeball centre') else PAIR_TOL['vault'] if b == 'vault' else PAIR_TOL['neck'])
    return np.array(w)


def spline_fit(P, Q, lam, w):
    """smoothing biharmonic spline: kernel -r (the 3D biharmonic's energy-minimising kernel), lam * w on the diagonal (Wahba 1990)"""
    n = len(P); K = -np.linalg.norm(P[:, None] - P[None], axis=2) + lam * np.diag(w); A = np.c_[np.ones(n), P]
    M = np.zeros((n + 4, n + 4)); M[:n, :n] = K; M[:n, n:] = A; M[n:, :n] = A.T
    rhs = np.zeros((n + 4, 3)); rhs[:n] = Q; return P, np.linalg.solve(M, rhs)


def spline_apply(model, X, chunk=20000):
    P, W = model; n = len(P); out = np.empty_like(X)
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]; d = np.sqrt(np.maximum((x ** 2).sum(1)[:, None] + (P ** 2).sum(1)[None] - 2 * x @ P.T, 0))
        out[i:i + chunk] = -d @ W[:n] + np.c_[np.ones(len(x)), x] @ W[n:]
    return out




def paint():
    """the creator's own bare skin paint, read at each vertex's uv in the creator (data/guide_head_paint.npz, written by
    tools/face-creator/skin_paint_table.py with the makeup and painted lashes off). The guide is the creator's mesh vertex
    for vertex, so there is no transfer between meshes. sRGB, 0 to 1."""
    return np.load(PAINT)['col'].astype(float) / 255.0, dict(source='creator bare skin map, per vertex')


def build(skull, cache=None, times=None):
    times = {} if times is None else times; L, _ = SL.landmarks(); _, ec = TS.eyeballs(L)
    os.makedirs(cache, exist_ok=True); g = load_guide(); kg = FP._key(FP._file_key(GUIDE), MM_PER_HH, FP._src_key(load_guide))
    # the pegs' own places on the bone (any template gives the same: they are read off the skull)
    t0 = dict(V=g['V'] + (ec - g['eye_c']) * [0, 1, 1], F=g['F'], landmarks=dict(cornea=np.zeros(3), ball=np.zeros(3)))
    ks = FP._key(skull['V'].shape, float(skull['V'].sum()), FP.VAULT_DEPTH, FP.INION_Y, FP.VAULT_STEP, FP.NECK_BAND, FP.RHINION, FP._src_key(FP.correspondences, FP.first_hit, FP.ray_hits, TS.anchors, TS.locate, SL.landmarks))
    cp0 = FP._cached(cache, 'guide-pegs', FP._key(kg, ks), lambda: FP.correspondences(t0, skull), times)
    ka = FP._key(kg, ks, ALIGN_PITCH, ALIGN_SCALE, ALIGN_CLIP, FP._src_key(align, similarity))
    al = FP._cached(cache, 'guide-align', ka, lambda: {k: np.array(v) for k, v in align(g, cp0).items()}, times)
    mv = lambda P: similarity(P, al['c0'], al['c1'], float(al['pitch']), float(al['scale']))
    V0 = mv(g['V']); c = mv(g['eye_c'][None])[0]; r = g['eye_r'] * float(al['scale'])
    cornea = c + [0, 0, r]
    t = dict(V=V0, F=g['F'], landmarks=dict(cornea=cornea, ball=c))
    cp = FP._cached(cache, 'guide-pairs', FP._key(ka, 'v1'), lambda: FP.correspondences(t, skull), times)
    cp = jaw_border(cp, V0, g['F'], skull)
    def warp():
        m1 = spline_fit(cp['S'], cp['D'], WARP_SMOOTH, pair_weights(cp)); V = spline_apply(m1, V0); ear = spline_apply(m1, mv(g['earV']))
        # the eyeballs: the guide's own, on our centres at the measured radius (not bent by the warp)
        e = mv(g['eyeV']); side = np.sign(e[:, 0]); e = (e - c * np.c_[side, np.ones(len(e)), np.ones(len(e))]) * (FP.GLOBE_R / r) + ec * np.c_[side, np.ones(len(e)), np.ones(len(e))]
        return dict(V=V, V0=V0, earV=ear, eyeV=e, moved=np.linalg.norm(V - V0, axis=1))
    w = FP._cached(cache, 'guide-warp', FP._key(ka, WARP_SMOOTH, sorted(PAIR_TOL.items()), FP.GLOBE_R, JAW_STEP, JAW_PEGS, DROP_PAIRS, FP._src_key(spline_fit, spline_apply, pair_weights, jaw_border), 'v3'), warp, times)
    # the nose side of the socket carved and the lining seated on the globe (socket_carve.py, John 2026-12-12), on the warped head
    import socket_carve as SC, seat_lining as SLn
    pt0 = np.load(PAINT)['col'].astype(float) / 255.0
    sc = FP._cached(cache, 'guide-socket', FP._key(FP._src_key(SC.carve, SLn.seat_shell, SLn._smooth), SC.CORNER, SC.WALL, SC.WALL_R, SC.HOLD_FROM, SC.RING, SC.LAM, SLn.CARUNCLE, SLn.BLEND_C, SLn.MARGIN_W, SLn.UNDER, SLn.LINING_G, FP._file_key(PAINT), float(w['V'].sum()), 'v1'),
                    lambda: dict(V=SC.carve(w['V'], g['F'], ec, pt0)), times)
    w = dict(w); w['V'] = sc['V']
    # the narrow curvature bands beside the mouth faired (cheek_fair.py, John 2026-12-12: the plane break at the nasolabial folds)
    import cheek_fair as CF
    fr = FP._cached(cache, 'guide-fair', FP._key(FP._src_key(CF.fair, CF.mask), CF.LIPS, CF.NOSE, CF.CHIN_X, CF.CHIN_Y, CF.CHIN_F, CF.TOP, CF.SIDE, CF.FRONT, CF.BOTTOM, CF.K, float(np.asarray(w['V']).sum())),
                    lambda: dict(V=CF.fair(w['V'], g['F'])), times)
    w['V'] = fr['V']
    rep = dict(align=dict(pitch_deg=round(float(al['pitch']), 2), scale=round(float(al['scale']), 4), cost=round(float(al['cost']), 1), cost_unaligned=round(float(al['cost_unaligned']), 1)),
               warp_move_mm=dict(median=round(float(np.median(w['moved'])), 2), p95=round(float(np.percentile(w['moved'], 95)), 2), max=round(float(w['moved'].max()), 2)),
               guide=dict(vertices=int(len(g['V'])), eye_radius=round(g['eye_r'], 2)))
    pt = FP._cached(cache, 'guide-paint', FP._key(FP._file_key(PAINT), FP._src_key(paint), 'v2'), lambda: (lambda c, rp: dict(col=c, rep=np.array(json.dumps(rp))))(*paint()), times)
    rep['paint'] = json.loads(str(pt['rep']))
    return dict(col=pt['col'], V=w['V'], V0=w['V0'], F=g['F'], earV=w['earV'], earF=g['earF'], eyeV=w['eyeV'], eyeF=g['eyeF'], cp=cp, report=rep, moved=w['moved'], align=dict(c0=np.asarray(al['c0'], float), c1=np.asarray(al['c1'], float), pitch=float(al['pitch']), scale=float(al['scale'])))


def main(skull_dir, out, cache=None):
    os.makedirs(out, exist_ok=True); times = {}; skull = dict(np.load(os.path.join(skull_dir, 'skull_sdf.npz')))
    cache = cache or os.path.join(out, 'cache'); os.makedirs(cache, exist_ok=True); b = build(skull, cache, times)
    rows0 = FP.gauge(b['V0'], b['F'], b['cp']); rows = FP.gauge(b['V'], b['F'], b['cp'])
    print('%-24s %5s %4s  %9s %9s' % ('peg', 'mean', 'SD', 'aligned', 'warped'))
    for a, r in zip(rows0, rows): print('%-24s %5.1f %4.1f  %5s %-9s %5s %s' % (r[0], r[1], r[2], a[3], a[4], r[3], r[4]))
    z = np.array([(r[3] - r[1]) / r[2] for r in rows]); print('within one SD: aligned only %d of %d, warped %d of %d; within two SD %d; worst %.1f SD' % (sum(a[4] == 'OK' for a in rows0), len(rows0), sum(r[4] == 'OK' for r in rows), len(rows), int((np.abs(z) <= 2).sum()), float(np.abs(z).max())))
    print(json.dumps(b['report'])); print('times', times)
    np.savez_compressed(os.path.join(out, 'guide_face.npz'), V=b['V'], V0=b['V0'], F=b['F'], earV=b['earV'], earF=b['earF'], eyeV=b['eyeV'], eyeF=b['eyeF'], moved=b['moved'],
                        align_c0=b['align']['c0'], align_c1=b['align']['c1'], align_pitch=b['align']['pitch'], align_scale=b['align']['scale'])      # (the rigid pose, so the creator can take the warp back into its own frame)
    json.dump(dict(report=b['report'], pegs_aligned=rows0, pegs=rows, times=times), open(os.path.join(out, 'guide_face.json'), 'w'), indent=1)


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; main(a[0], a[1], cache=sys.argv[sys.argv.index('--cache') + 1] if '--cache' in sys.argv else None)
