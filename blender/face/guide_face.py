"""The face rebuilt from the guide head (John 2026-12-11: "study the face model the hair thread is currently using for clay
renders", then "rebuild the face properly using that as a guide").

The guide is the Face Creator's own export, the head the hair thread renders in clay (data/guide_head_creator.json.gz, a
copy of hair-rebuild/curtain-bangs/headmesh.json.gz: skin, two eyeballs, two ears, in head heights). Its lids are one
closed skin that rolls over the margin and closes behind the eyeball; its mouth is closed with a soft lip line.

What went wrong before (tissue_warp.py on reference_head_v32b): a cut-open head with a loose caruncle, then five stacked
repairs (feature warp, lid stretch, eyeball seating, lip sculpt, fairing), each trading the approved shape for an average.

Here there is ONE smooth move and nothing after it:
  1. align: the guide set rigidly on the skull, turning and scaling about the eyeball's centre (no bending), to the
     pose and size that best agree with the depth pegs (De Greef 2006);
  2. warp: one biharmonic warp (Kaehler 2003, tissue_warp.tps_fit) through the pegs, the vault, the eyes and the neck
     base. No feature rules: the eye opening, lids, nose and mouth keep the guide's own shape and only ride the warp;
  3. the eyeballs are the guide's own, set on our measured centres at the measured radius (Bekerman 2014, 24.2 mm).
Numpy only (it runs inside Blender). Stages cached on disk.

    python3 blender/face/guide_face.py SKULL_DIR OUT [--cache DIR]
"""
import gzip, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skull_landmarks as SL, skull_sdf as SS, tissue_sdf as TS, tissue_warp as TW

GUIDE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'guide_head_creator.json.gz')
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
            th = TW.first_hit(V, g['F'], q, n); tot += ALIGN_CLIP ** 2 if th is None else min(((th - mu) / sd) ** 2, ALIGN_CLIP ** 2)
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
        mu = np.interp(a, arc, MU); sd = np.interp(a, arc, SD); th = TW.first_hit(V0, F, q, n)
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


PAINT_ICP = 8          # rounds of rigid nearest-point alignment of the painted creator head onto the guide before the paint moves


def paint(g, Vfinal):
    """the creator's own skin paint on the guide: reference_head_v32b carries the creator's per-vertex paint (sRGB) on a
    face 1.2 mm (median) from the guide once aligned, the mouth 1.5 mm. Each guide vertex takes the colour of the nearest
    painted point. The lips keep the creator's own red (the guide's mouth is the creator's, so no outline is imposed);
    makeup is taken off and the skin smoothed with tissue_warp's bare-face passes (strip_makeup, smooth_skin_paint)"""
    L, _ = SL.landmarks(); _, ec = TS.eyeballs(L); t = TW.load_template(); S = t['V'].copy(); G = g['V'] + (ec - g['eye_c']) * [0, 1, 1]
    face = (G[:, 2] > 40) & (G[:, 1] > -70) & (G[:, 1] < 60); Gf = G[face]
    for _ in range(PAINT_ICP):      # (translation and rotation, Kabsch, on the face only)
        idx = _nearest(S, Gf); P = S[idx]; mp, mg = P.mean(0), Gf.mean(0); U, _, Wt = np.linalg.svd((P - mp).T @ (Gf - mg)); D = np.diag([1, 1, np.sign(np.linalg.det(Wt.T @ U.T))])
        R = Wt.T @ D @ U.T; S = (S - mp) @ R.T + mg
    idx = _nearest(S, G); d = np.linalg.norm(S[idx] - G, axis=1); col = np.asarray(t['col'], float)[idx]
    V = Vfinal; r = col[:, 0] - col[:, 1]; box = (np.abs(V[:, 0]) < 36) & (V[:, 1] > -62) & (V[:, 1] < -28) & (V[:, 2] > 80)
    lo_, hi_ = np.percentile(r[box], 60), np.percentile(r[box], 90); red = np.clip((r - lo_) / max(hi_ - lo_, 1e-6), 0, 1) * box
    col = TW.smooth_skin_paint(TW.strip_makeup(col, V, g['F'], L, red), V, g['F'], red)
    return col, dict(paint_distance_mm=dict(median=round(float(np.median(d[face])), 2), p90=round(float(np.percentile(d[face], 90)), 2)))


def _nearest(S, Q, chunk=4000):
    """index of the nearest point of S for each point of Q (numpy only: a coarse grid then exact distances)"""
    h = 2.0; key = np.floor(S / h).astype(np.int64); order = np.lexsort(key.T[::-1]); ks = key[order]; out = np.empty(len(Q), np.int64)
    cells = {}; 
    for i, k in zip(order, map(tuple, ks)): cells.setdefault(k, []).append(i)
    cells = {k: np.array(v) for k, v in cells.items()}
    for j, q in enumerate(Q):
        c = np.floor(q / h).astype(np.int64); best = None; rad = 1
        while best is None:
            cand = [cells[k] for k in ((c[0] + a, c[1] + b, c[2] + e) for a in range(-rad, rad + 1) for b in range(-rad, rad + 1) for e in range(-rad, rad + 1)) if k in cells]
            if cand: cand = np.concatenate(cand); best = cand[np.argmin(((S[cand] - q) ** 2).sum(1))]
            rad += 1
        out[j] = best
    return out


def build(skull, cache=None, times=None):
    times = {} if times is None else times; L, _ = SL.landmarks(); _, ec = TS.eyeballs(L)
    os.makedirs(cache, exist_ok=True); g = load_guide(); kg = TW._key(TW._file_key(GUIDE), MM_PER_HH, TW._src_key(load_guide))
    # the pegs' own places on the bone (any template gives the same: they are read off the skull)
    t0 = dict(V=g['V'] + (ec - g['eye_c']) * [0, 1, 1], F=g['F'], landmarks=dict(cornea=np.zeros(3), ball=np.zeros(3)))
    ks = TW._key(skull['V'].shape, float(skull['V'].sum()), TW.VAULT_DEPTH, TW.INION_Y, TW.VAULT_STEP, TW.NECK_BAND, TW.RHINION, TW._src_key(TW.correspondences, TW.first_hit, TW.ray_hits, TS.anchors, TS.locate, SL.landmarks))
    cp0 = TW._cached(cache, 'guide-pegs', TW._key(kg, ks), lambda: TW.correspondences(t0, skull), times)
    ka = TW._key(kg, ks, ALIGN_PITCH, ALIGN_SCALE, ALIGN_CLIP, TW._src_key(align, similarity))
    al = TW._cached(cache, 'guide-align', ka, lambda: {k: np.array(v) for k, v in align(g, cp0).items()}, times)
    mv = lambda P: similarity(P, al['c0'], al['c1'], float(al['pitch']), float(al['scale']))
    V0 = mv(g['V']); c = mv(g['eye_c'][None])[0]; r = g['eye_r'] * float(al['scale'])
    cornea = c + [0, 0, r]
    t = dict(V=V0, F=g['F'], landmarks=dict(cornea=cornea, ball=c))
    cp = TW._cached(cache, 'guide-pairs', TW._key(ka, 'v1'), lambda: TW.correspondences(t, skull), times)
    cp = jaw_border(cp, V0, g['F'], skull)
    def warp():
        m1 = spline_fit(cp['S'], cp['D'], WARP_SMOOTH, pair_weights(cp)); V = spline_apply(m1, V0); ear = spline_apply(m1, mv(g['earV']))
        # the eyeballs: the guide's own, on our centres at the measured radius (not bent by the warp)
        e = mv(g['eyeV']); side = np.sign(e[:, 0]); e = (e - c * np.c_[side, np.ones(len(e)), np.ones(len(e))]) * (TW.GLOBE_R / r) + ec * np.c_[side, np.ones(len(e)), np.ones(len(e))]
        return dict(V=V, V0=V0, earV=ear, eyeV=e, moved=np.linalg.norm(V - V0, axis=1))
    w = TW._cached(cache, 'guide-warp', TW._key(ka, WARP_SMOOTH, sorted(PAIR_TOL.items()), TW.GLOBE_R, JAW_STEP, JAW_PEGS, DROP_PAIRS, TW._src_key(spline_fit, spline_apply, pair_weights, jaw_border), 'v3'), warp, times)
    rep = dict(align=dict(pitch_deg=round(float(al['pitch']), 2), scale=round(float(al['scale']), 4), cost=round(float(al['cost']), 1), cost_unaligned=round(float(al['cost_unaligned']), 1)),
               warp_move_mm=dict(median=round(float(np.median(w['moved'])), 2), p95=round(float(np.percentile(w['moved'], 95)), 2), max=round(float(w['moved'].max()), 2)),
               guide=dict(vertices=int(len(g['V'])), eye_radius=round(g['eye_r'], 2)))
    pt = TW._cached(cache, 'guide-paint', TW._key(kg, ka, TW._file_key(TW.TEMPLATE), PAINT_ICP, TW.MAKEUP_FILL, TW.SKIN_PASSES, WARP_SMOOTH, JAW_STEP, JAW_PEGS, DROP_PAIRS, TW._src_key(paint, _nearest, TW.strip_makeup, TW.smooth_skin_paint), 'v1'),
                    lambda: (lambda c, rp: dict(col=c, rep=np.array(json.dumps(rp))))(*paint(g, w['V'])), times)
    rep['paint'] = json.loads(str(pt['rep']))
    return dict(col=pt['col'], V=w['V'], V0=w['V0'], F=g['F'], earV=w['earV'], earF=g['earF'], eyeV=w['eyeV'], eyeF=g['eyeF'], cp=cp, report=rep, moved=w['moved'])


def main(skull_dir, out, cache=None):
    os.makedirs(out, exist_ok=True); times = {}; skull = dict(np.load(os.path.join(skull_dir, 'skull_sdf.npz')))
    cache = cache or os.path.join(out, 'cache'); os.makedirs(cache, exist_ok=True); b = build(skull, cache, times)
    rows0 = TW.gauge(b['V0'], b['F'], b['cp']); rows = TW.gauge(b['V'], b['F'], b['cp'])
    print('%-24s %5s %4s  %9s %9s' % ('peg', 'mean', 'SD', 'aligned', 'warped'))
    for a, r in zip(rows0, rows): print('%-24s %5.1f %4.1f  %5s %-9s %5s %s' % (r[0], r[1], r[2], a[3], a[4], r[3], r[4]))
    z = np.array([(r[3] - r[1]) / r[2] for r in rows]); print('within one SD: aligned only %d of %d, warped %d of %d; within two SD %d; worst %.1f SD' % (sum(a[4] == 'OK' for a in rows0), len(rows0), sum(r[4] == 'OK' for r in rows), len(rows), int((np.abs(z) <= 2).sum()), float(np.abs(z).max())))
    print(json.dumps(b['report'])); print('times', times)
    np.savez_compressed(os.path.join(out, 'guide_face.npz'), V=b['V'], V0=b['V0'], F=b['F'], earV=b['earV'], earF=b['earF'], eyeV=b['eyeV'], eyeF=b['eyeF'], moved=b['moved'])
    json.dump(dict(report=b['report'], pegs_aligned=rows0, pegs=rows, times=times), open(os.path.join(out, 'guide_face.json'), 'w'), indent=1)


if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; main(a[0], a[1], cache=sys.argv[sys.argv.index('--cache') + 1] if '--cache' in sys.argv else None)
