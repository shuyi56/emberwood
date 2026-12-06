"""Panel 2 as a hand move: the topsy flip run in the rope solver (tools/solvers/hair/lock_rods.py).

Why (John 2026-12-06, after the drawn rolls of tries 21 to 32 and sandbox rounds r02 to r13: "This is worse"; the
diagnosis: a drawn roll takes the shape of the drawing, the same failure lock_rods.py was written to fix for the buns).
The roll is what the topsy flip leaves behind, so the flip is done and the rolls are what is left.

The move (Lulus, "Topsy Ponytail": tie a low ponytail, loosen the elastic by pulling it down a little, split the hair
above it in two with a finger, flip the tail up and push it through the gap from behind, pull it down underneath and
tighten; Missy Sue, "Half-up topsy tail", the same):
  0. settle   panel 1: the first section's wisps from their roots to the elastic, held there, and the tail below.
  1. loosen   the elastic slid LOOSEN_MM down the tail and opened (LOOSEN_SCALE across).
  2. flip     the hand takes the tail's end up behind the elastic, forward through the gap just above it, and down
              between the elastic and the neck. The elastic turns over with it: the tail now leaves it upward (the elastic
              rotated half a turn about the line across the head through its centre, its lower edge going back and up).
              The hair above it parts round the tail by contact: nothing tells it where to go.
  3. pull     the hand pulls the tail down (PULL_N) to tighten, then lets go; everything settles under gravity.

Wisps (lock_rods: Plante et al. 2001; Choe et al. 2005): the first section's guides clustered by root into WISPS
wisps; each wisp runs along its medoid guide's combed path (half_up's comb, panel 1), carries its guides' hair, and has
the radius of that hair at PHI_LOOSE (the elastic's packing PHI_GRIP within GRIP_BLEND_MM of the grip). The tail is cut
TAIL_MM below the elastic, the weight of the rest hung on its last node. Heads, stretch, bending, friction: lock_rods.

    import topsy_move as TM; paths, cl, info = TM.run(S, p, sdf, HR, log, cache)   (from roll_sandbox --model topsy)

Stages cached (stage_cache) on the inputs, the parameters and this file's source: 'tm-settle', 'tm-flip', 'tm-pull'.
"""
import inspect
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'solvers', 'hair'))
import half_up as HU  # noqa: E402
import lock_rods as LR  # noqa: E402
import stage_cache as SC  # noqa: E402

U = 0.219                    # m per head unit (MM = 1/219 u)
P = dict(
    WISPS=64,                # DRAFT: lock_bench uses 19 for a tail alone; a section spread over the head needs more to part
    SEG_MM=4.0,              # node spacing
    TAIL_MM=110.0,           # tail kept below the elastic (the rest hung as weight)
    PHI_GRIP=0.5,            # the elastic's packing (half_up PHI_GRIP, pull_solve TIE_PACKING)
    GRIP_BLEND_MM=15.0,
    LOOSEN_MM=25.0,          # SOURCED: "pull the elastic down about an inch" (Lulus topsy ponytail)
    LOOSEN_SCALE=1.3,        # DRAFT: the loosened elastic opens a third
    FLIP_DEG=180.0,          # the elastic turns over (half a turn)
    PULL_N=1.0,              # DRAFT: a firm pull on a tail, the bench's twist pull (lock_bench PULL_N)
    SETTLE_S=0.4, LOOSEN_S=0.3, FLIP_S=1.0, PULL_S=0.5, REST_S=0.6,
    DAMP=8.0,
    HOLD=1,              # nodes held each side of the grip node: the elastic holds a short length of each wisp, so turning it
                         # over turns the wisps' direction through it (t02 held one node: a point carries no turn, nothing rolled)
    ROUND=1,             # 1: the elastic round, its slots packed in a disc (a plain ponytail elastic; half_up's wide 60 mm grip,
                         # GRIP_ASPECT 2.2, was for panel 1's look, and spread across x the elastic's turn over x moves nothing)
    RELAX_S=0.3,         # the combed wisps start overlapping (drawn paths): their radii grown from RELAX_R0 to full over this
    RELAX_R0=0.3,
    PULL_DOWN_MM=70.0,   # the hand draws the tail's ends this far under the elastic to tighten (within the 85 mm of tail kept past it: t03's 140 mm overstretched the rods to 1.67)
)


def wisps_from(S, p, log):
    """The first section's guides clustered into wisps (k-means on the roots, seeded by a fixed draw)."""
    from scipy.cluster.vq import kmeans2
    starts, clamp, w = list(S['starts']), np.asarray(S['clamp']), np.asarray(S['wt'], float)
    R = np.array([q[0] for q in starts])
    rng = np.random.default_rng(7)
    cent, lab = kmeans2(R, R[rng.choice(len(R), p['WISPS'], replace=False)], minit='matrix', seed=7)
    rods = []
    for k in range(p['WISPS']):
        m = np.where(lab == k)[0]
        if not len(m):
            continue
        med = m[np.argmin(np.linalg.norm(R[m] - R[m].mean(0), axis=1))]
        q = starts[med]; c = clamp[med]
        sq = HU.arclen(q); cut = sq[c] + p['TAIL_MM'] * HU.MM
        keep = q[sq <= cut + 1e-9]
        X = HU.resample(keep, p['SEG_MM'] * HU.MM) * U
        sx = HU.arclen(X / U) / HU.MM
        g = int(np.argmin(np.abs(sx - sq[c] / HU.MM)))
        rest = float(np.mean([HU.arclen(starts[i])[-1] for i in m]) - cut) / HU.MM / 1000.0      # m of hair below the cut
        rods.append(dict(X=X, members=m, n=float(w[m].sum()), grip=g, rest_m=max(rest, 0.0), medoid=int(med)))
    log('topsy move: %d wisps, %d to %d hairs each, %d nodes' % (len(rods), min(r['n'] for r in rods), max(r['n'] for r in rods), sum(len(r['X']) for r in rods)))
    return rods, lab


def build(rods, p, sdf, HR):
    X = np.concatenate([r['X'] for r in rods]); rod = np.concatenate([np.full(len(r['X']), k) for k, r in enumerate(rods)])
    n = np.concatenate([np.full(len(r['X']), r['n']) for r in rods])
    idx = np.concatenate([np.arange(len(r['X'])) for r in rods])
    gi = np.concatenate([np.full(len(r['X']), r['grip']) for r in rods])
    dmm = np.abs(idx - gi) * p['SEG_MM']
    u = np.clip(dmm / p['GRIP_BLEND_MM'], 0, 1); u = u * u * (3 - 2 * u)
    phi = p['PHI_GRIP'] + (LR.PHI_LOOSE - p['PHI_GRIP']) * u
    rad = LR.wisp_radius(n, phi)

    def collide(Pm, r):
        d, g = HR._sample(sdf, Pm / U)
        nrm = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
        return d * U - r, nrm
    Sm = LR.Sim(X, rod, rad, n, collide=collide, damp=p['DAMP'])
    Sm.fixed[idx < 2] = True                                                    # the roots
    grip = np.where(idx == gi)[0]
    Sm.fixed[grip] = True                                                       # the elastic
    last = np.r_[np.where(np.diff(rod) != 0)[0], len(rod) - 1]
    Sm.ext[last] = np.array([[0, 0, -r['n'] * LR.HAIR_LAMBDA * r['rest_m'] * LR.G] for r in rods])   # the cut tail's weight
    return Sm, grip, last, idx


def state(Sm):
    return dict(X=Sm.X.copy(), V=Sm.V.copy(), fixed=Sm.fixed.copy(), t=Sm.t)


def restore(Sm, st):
    Sm.X = st['X'].copy(); Sm.V = st['V'].copy(); Sm.fixed = st['fixed'].copy(); Sm.t = st['t']


def path_pt(W, f):
    """A point f (0..1) along the polyline W, by length."""
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(W, axis=0), axis=1))]
    s = f * L[-1]; k = int(np.clip(np.searchsorted(L, s) - 1, 0, len(W) - 2))
    a = (s - L[k]) / max(L[k + 1] - L[k], 1e-12)
    return W[k] + a * (W[k + 1] - W[k])


def run(S, p, sdf, HR, log, cache):
    p = {**P, **{k: v for k, v in p.items() if k in P}}
    rods, lab = wisps_from(S, p, log)
    Sm, grip, last, idx = build(rods, p, sdf, HR)
    tie = np.asarray(S['tie']) * U
    G0 = Sm.X[grip].copy(); C0 = G0.mean(0); off0 = G0 - C0
    if p['ROUND']:
        # the slots re-packed in a disc of the elastic's radius at PHI_GRIP, each wisp keeping its rank across and in depth
        ntot = sum(r['n'] for r in rods); Rg = float(np.sqrt(ntot * LR.HAIR_AREA / (np.pi * p['PHI_GRIP'])))
        rx = np.argsort(np.argsort(off0[:, 0])) / max(len(rods) - 1, 1) * 2 - 1; ry = np.argsort(np.argsort(off0[:, 1])) / max(len(rods) - 1, 1) * 2 - 1
        off0 = np.c_[Rg * rx * np.sqrt(1 - ry ** 2 / 2), Rg * ry * np.sqrt(1 - rx ** 2 / 2), np.zeros(len(rods))]
        log('topsy move: elastic round, radius %.1f mm' % (Rg * 1000))
    hold = np.concatenate([grip + d for d in range(-p['HOLD'], p['HOLD'] + 1)])
    hold_off = Sm.X[hold] - np.tile(G0, (2 * p['HOLD'] + 1, 1)) + np.tile(off0, (2 * p['HOLD'] + 1, 1))   # each held node's place from the centre
    base = (SC.arr_key(Sm.X), tuple(sorted(p.items())), SC.src_key(inspect.getsource(sys.modules[__name__])), SC.src_key(inspect.getsource(LR)))
    stats = {}

    def go(seconds, ctl=None, tag=''):
        n = int(seconds / Sm.dt); t0 = time.time()
        for it in range(n):
            if ctl is not None:
                ctl((it + 1) / n)
            Sm.step(1)
            if it % 200 == 0:
                log('  %s t %.2f KE %.1e stretch %.4f contacts %d pen %.1f mm' % (tag, Sm.t, Sm.kinetic(), Sm.stretch(), Sm.stats.get('contacts', 0), 1000 * Sm.stats.get('pen_max', 0)))
        stats[tag + '_s'] = round(time.time() - t0, 1)

    # 0. settle
    def st0():
        r_full = Sm.r.copy(); Sm.fixed[grip] = False; Sm.fixed[hold] = True
        def relax(f):
            Sm.r = r_full * (p['RELAX_R0'] + (1 - p['RELAX_R0']) * f)
            Sm.X[hold] = Sm.X[hold] + 0.1 * (C0 + hold_off - Sm.X[hold]); Sm.V[hold] = 0
        go(p['RELAX_S'], relax, 'relax')
        Sm.r = r_full
        go(p['SETTLE_S'], tag='settle'); return state(Sm)
    restore(Sm, SC.cached(cache, 'tm-settle', base, st0)); stageX = {'settle': Sm.X / U}

    # 1 + 2. loosen, then flip with the hand carrying the tail's end through the gap
    def drag(nodes, tgt, a):
        """A hand's soft hold: the nodes drawn a share a of the way to their targets each step, the rods' stretch still
        solved after (t01 held them fixed on the hand's way and the hair stretched to 2.8 times its length: rejected by self)."""
        Sm.X[nodes] += a * (tgt - Sm.X[nodes]); Sm.V[nodes] *= 0.5

    def st1():
        # loosening slides the elastic down the tail (LOOSEN_MM further from the roots on every wisp) and opens it; the
        # held segment moves down the wisps by whole nodes
        k = int(round(p['LOOSEN_MM'] / p['SEG_MM']))
        Sm.fixed[hold] = False
        h1 = np.minimum(hold + k, np.repeat(last, 1)[np.searchsorted(last, hold)] - 1) if False else hold + k
        h1 = np.minimum(h1, np.tile(last - 1, 2 * p['HOLD'] + 1))
        Sm.fixed[h1] = True
        C1 = C0 + np.array([0, 0, -p['LOOSEN_MM'] / 1000.0])
        X1s = Sm.X[h1].copy(); tgt1 = C1 + hold_off * p['LOOSEN_SCALE']
        def loosen(f):
            Sm.X[h1] = X1s + (tgt1 - X1s) * (f * f * (3 - 2 * f)); Sm.V[h1] = 0
        go(p['LOOSEN_S'], loosen, 'loosen')
        E0 = Sm.X[last].copy(); Em = E0.mean(0); eoff = E0 - Em
        W = np.array([Em, C1 + [0, 0.05, -0.03], C1 + [0, 0.055, 0.05], C1 + [0, 0.0, 0.035], C1 + [0, -0.012, 0.0], C1 + [0, -0.012, -0.09]])
        th = np.radians(p['FLIP_DEG']); o1 = hold_off * p['LOOSEN_SCALE']
        def flip(f):
            a_ = th * (f * f * (3 - 2 * f)); ca, sa = np.cos(a_), np.sin(a_)
            Sm.X[h1] = C1 + np.c_[o1[:, 0], o1[:, 1] * ca - o1[:, 2] * sa, o1[:, 1] * sa + o1[:, 2] * ca]; Sm.V[h1] = 0
            drag(last, path_pt(W, f) + eoff * (1 - 0.8 * f), 0.05)
        go(p['FLIP_S'], flip, 'flip')
        st = state(Sm); st['g1'] = h1; st['ring'] = Sm.X[h1].copy(); return st
    st_ = SC.cached(cache, 'tm-flip', base, st1); restore(Sm, st_); g1, ringX = st_['g1'], st_['ring']; stageX['flip'] = Sm.X / U

    # 3. pull to tighten, let go, rest
    def st2():
        ext0 = Sm.ext.copy()
        Sm.ext[last] = ext0[last] + np.array([0, 0, -p['PULL_N'] / len(last)])
        E0 = Sm.X[last].copy(); Ct = ringX.mean(0)
        tgt = np.c_[Ct[0] + 0.3 * (E0[:, 0] - Ct[0]), np.full(len(E0), Ct[1] - 0.005), np.full(len(E0), Ct[2] - p['PULL_DOWN_MM'] / 1000.0)]
        hold = lambda f: drag(last, tgt, 0.03) if f < 0.999 else None              # the hand draws the tail's ends down to tighten
        go(p['PULL_S'], hold, 'pull')
        hold = None
        Sm.ext = ext0
        go(p['REST_S'], hold, 'rest')
        return state(Sm)
    restore(Sm, SC.cached(cache, 'tm-pull', base, st2)); stageX['pull'] = Sm.X / U

    ov, body = Sm.overlap()
    log('topsy move: stretch %.4f, overlap %.2f, into the head %.1f mm, bend radius min %.1f mm' % (Sm.stretch(), ov, body * 1000, Sm.bend_radius_min()[0] * 1000))
    # the guides along their wisps: each keeps its own root and its own comb near the root, and lies in its wisp past it
    X = Sm.X / U
    starts = list(S['starts']); clamp = np.asarray(S['clamp'])
    out, cl = [None] * len(starts), np.zeros(len(starts), int)
    rng = np.random.default_rng(3)
    for k, r in enumerate(rods):
        wp = X[Sm.rod == k]; L = HU.arclen(wp); rw = float(Sm.r[Sm.rod == k].mean()) / U
        med = HU.resample(starts[r['medoid']], HU.SEG_MM * HU.MM)
        for i in r['members']:
            q = starts[i]; Lq = HU.arclen(q)[-1]
            ang = rng.uniform(0, 2 * np.pi); rr = rw * np.sqrt(rng.uniform(0, 1))
            pts = HU.resample(wp, HU.SEG_MM * HU.MM)
            T = np.gradient(pts, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
            a1 = np.cross(T, [0, 0, 1.0]); a1 /= np.maximum(np.linalg.norm(a1, axis=1, keepdims=True), 1e-9); a2 = np.cross(T, a1)
            disc = rr * (np.cos(ang) * a1 + np.sin(ang) * a2)
            own = HU.resample(q, HU.SEG_MM * HU.MM)[:len(pts)]
            m_ = min(len(own), len(pts), len(med))
            rootoff = np.zeros_like(pts); rootoff[:m_] = own[:m_] - med[:m_]
            f = np.clip(np.arange(len(pts)) / max(0.3 * r['grip'] * p['SEG_MM'] / HU.SEG_MM, 1), 0, 1)[:, None]
            path = pts + (1 - f) * rootoff + f * disc
            tail = q[HU.arclen(q) > HU.arclen(q)[clamp[i]] + p['TAIL_MM'] * HU.MM]
            if len(tail) > 1:
                d0 = path[-1] - path[-2]
                path = np.vstack([path, path[-1] + HU.col_tail(tail - tail[0])[1:] ])
            out[i] = HU.fit_length(path, Lq); cl[i] = min(int(r['grip'] * p['SEG_MM'] / HU.SEG_MM), len(out[i]) - 1)
    info = {}
    th = np.radians(36.0)
    for nm, sg in (('left', -1.0), ('right', 1.0)):                           # panel 2's roll line, for the stations
        E = np.asarray(S['tie']) + np.array([sg * 10 * HU.MM, 0, 0]); A = E + 63 * HU.MM * np.array([sg * np.cos(th), 0, np.sin(th)])
        t = np.linspace(0, 1, 32); AX = A + np.outer(t, E - A)
        AX[:, 1] = HU.back_y(AX[:, 0], AX[:, 2], 10 * HU.MM, sdf, HR, S['tie'][1])
        info[nm] = dict(axis=AX.tolist(), E=E.tolist())
    info['solver'] = dict(stretch=round(Sm.stretch(), 4), overlap=round(ov, 2), into_head_mm=round(body * 1000, 1), wisps=len(rods),
                          bend_radius_min_mm=round(Sm.bend_radius_min()[0] * 1000, 1), timing=stats,
                          wisp_paths=[X[Sm.rod == k].tolist() for k in range(len(rods))], wisp_r_mm=[float(Sm.r[Sm.rod == k].mean() * 1000) for k in range(len(rods))],
                          stages={k: v.tolist() for k, v in stageX.items()}, rod=Sm.rod.tolist(), X0=(build(rods, p, sdf, HR)[0].X / U).tolist())
    return out, cl, info
