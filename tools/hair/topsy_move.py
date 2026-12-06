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
FINGER = dict(on=False, A=np.zeros(3), B=np.zeros(3), R=0.0)
FRAMES = {}
P = dict(
    WISPS=64,                # DRAFT: lock_bench uses 19 for a tail alone; a section spread over the head needs more to part
    SEG_MM=4.0,              # node spacing
    TAIL_MM=110.0,           # tail kept below the elastic (the rest hung as weight)
    PHI_GRIP=0.5,            # the elastic's packing (half_up PHI_GRIP, pull_solve TIE_PACKING)
    GRIP_BLEND_MM=15.0,
    LOOSEN_MM=25.0,          # SOURCED: "pull the elastic down about an inch" (Lulus topsy ponytail)
    LOOSEN_SCALE=1.3,        # DRAFT: the loosened elastic opens a third
    FLIP_DEG=180.0,          # the elastic turns over (half a turn)
    PULL_N=3.0,              # DRAFT: the hand's firm pull on a tail (lock_bench PULL_N: the tail weighs 1.7 N)
    SETTLE_S=0.4, LOOSEN_S=0.3, FLIP_S=1.0, PULL_S=0.5, REST_S=0.6,
    DAMP=8.0,
    HOLD=1,              # nodes held each side of the grip node: the elastic holds a short length of each wisp, so turning it
                         # over turns the wisps' direction through it (t02 held one node: a point carries no turn, nothing rolled)
    ROUND=1,             # 1: the elastic round, its slots packed in a disc (a plain ponytail elastic; half_up's wide 60 mm grip,
                         # GRIP_ASPECT 2.2, was for panel 1's look, and spread across x the elastic's turn over x moves nothing)
    RELAX_S=0.3,         # the combed wisps start overlapping (drawn paths): their radii grown from RELAX_R0 to full over this
    RELAX_R0=0.3,
    FINGER_MM=9.0,       # SOURCED: an adult index finger is 16 to 20 mm across at the middle joint (anthropometry, e.g. Greiner 1991
                         # US Army hand data): radius 9 mm. It goes in from behind on the midline just over the elastic, and
                         # spreads to the tail's own radius to hold the gap while the tail goes through (t05)
    GAP_OVER_MM=18.0,    # where the finger goes in, over the elastic's centre (DRAFT: a finger's width over it)
    TIE_K=0.3,           # the tail's wisps tied side by side (Sim.links): it goes through the gap as one tail, not 64 strands (t05)
    RING_A=0.2,          # the elastic's hold on each wisp: the node nearest its slot drawn this share of the way each step; the
                         # node nearest changes as hair is pulled, so hair slides through the elastic (t05; t03, t04 held fixed
                         # nodes and the pull stretched the hair to 1.67 and 2.03 times)
    HAND_NODES=8,        # the gathering hand holds 32 mm of the tail, just under the elastic
    GATHER_V=0.04,       # m/s: how fast the hand draws hair through the elastic (numerical: how fast, not where)
    GATHER_S=0.8,
    GRAB_NODES=11,       # the flipping hand grips the tail's last 44 mm as one block (t06)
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
        gap = d * U - r
        if FINGER['on']:                                                        # the finger: a capsule from A to B, radius R
            A, B, R = FINGER['A'], FINGER['B'], FINGER['R']
            ab = B - A; t = np.clip(((Pm - A) @ ab) / max(ab @ ab, 1e-12), 0, 1)
            dv = Pm - (A + t[:, None] * ab); L = np.linalg.norm(dv, axis=1)
            gf = L - R - r; m = gf < gap
            gap = np.where(m, gf, gap); nrm = np.where(m[:, None], dv / np.maximum(L, 1e-12)[:, None], nrm)
        return gap, nrm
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

    # 0. gather (John 2026-12-06: "Gather first into a ponytail before you start rolling"): the section drawn through the
    # elastic by a hand holding the tail until it is taut on the head (PULL_N, the bench's firm pull), then the elastic tied
    # (it grips: no more sliding) and the hand lets go. t01 to t05 started from the comb's drawn paths held at the elastic,
    # loose: the section hung slack and nothing pulled it round the head
    def drag(nodes, tgt, a):
        """A hand's soft hold: the nodes drawn a share a of the way to their targets each step, the rods' stretch solved after."""
        Sm.X[nodes] += a * (tgt - Sm.X[nodes]); Sm.V[nodes] *= 0.5

    starts_ = np.r_[0, last[:-1] + 1]
    ring = dict(j=grip.copy())

    def hold_ring(slots, axis, a):
        """The elastic: each wisp's node nearest its slot (searched a few nodes either side of where it was) drawn onto the
        slot, its neighbours onto the elastic's axis through it, so the hair passes through the ring along the axis and
        slides through it when pulled."""
        J = ring['j']
        cand = np.clip(J[:, None] + np.arange(-3, 4)[None], starts_[:, None] + 2, last[:, None] - 1)
        dd = np.linalg.norm(Sm.X[cand] - slots[:, None], axis=2)
        J = cand[np.arange(len(J)), dd.argmin(1)]; ring['j'] = J
        seg = p['SEG_MM'] / 1000.0
        drag(J, slots, a); drag(J - 1, slots + axis * seg, 0.5 * a); drag(J + 1, slots - axis * seg, 0.5 * a)

    def ties():
        """Each tail node tied to the same node, counted from the tail's end, of its 3 nearest wisps."""
        from scipy.spatial import cKDTree
        I, Jn, L0 = [], [], []
        for m in range(0, int(p['TAIL_MM'] / p['SEG_MM']) - 8):
            nodes = last - m
            ok = nodes > ring['j'] + 2
            nodes = nodes[ok]
            if len(nodes) < 4:
                continue
            tr = cKDTree(Sm.X[nodes]); dd, nb = tr.query(Sm.X[nodes], k=4)
            for a_ in range(len(nodes)):
                for b_ in nb[a_, 1:]:
                    if nodes[a_] < nodes[b_]:
                        I.append(nodes[a_]); Jn.append(nodes[b_]); L0.append(np.linalg.norm(Sm.X[nodes[a_]] - Sm.X[nodes[b_]]))
        Sm.links = (np.array(I), np.array(Jn), np.array(L0), p['TIE_K'])

    def tension_above():
        J = ring['j']; seg = np.searchsorted(Sm.si, J - 2)
        return float(np.maximum(Sm.tension(seg), 0).sum())

    def st0():
        r_full = Sm.r.copy(); Sm.fixed[:] = False; Sm.fixed[idx < 2] = True
        axg = np.array([0, 0.4, -1.0]); axg /= np.linalg.norm(axg)               # the tail's way out of the elastic: down and back
        slots0 = C0 + off0
        def relax(f):
            Sm.r = r_full * (p['RELAX_R0'] + (1 - p['RELAX_R0']) * f); hold_ring(slots0, axg, p['RING_A'])
        go(p['RELAX_S'], relax, 'relax')
        Sm.r = r_full
        hand = np.concatenate([np.minimum(ring['j'] + 3 + d, last) for d in range(p['HAND_NODES'])])
        hand = np.unique(hand); Sm.fixed[hand] = True; H0 = Sm.X[hand].copy()
        pulled = dict(s=0.0, T=0.0)
        def gather(f):
            T = tension_above(); pulled['T'] += 0.05 * (T - pulled['T'])
            if pulled['T'] < p['PULL_N']:
                pulled['s'] += p['GATHER_V'] * Sm.dt
            Sm.X[hand] = H0 + axg * pulled['s']; Sm.V[hand] = 0
            hold_ring(slots0, axg, p['RING_A'])
        go(p['GATHER_S'], gather, 'gather')
        log('topsy move: gathered, the hand drew %.0f mm, pull %.2f N' % (pulled['s'] * 1000, pulled['T']))
        # tied: the elastic grips the nodes it holds; the hand lets go; the tail hangs as one bundle
        J = ring['j']; tied = np.concatenate([J - 1, J, J + 1]); Sm.fixed[tied] = True; Sm.fixed[hand] = False
        ties()
        go(p['SETTLE_S'], tag='settle')
        st = state(Sm); st['ring_j'] = ring['j'].copy(); st['links'] = Sm.links; st['tied'] = tied; st['gather'] = dict(pulled); return st
    st0_ = SC.cached(cache, 'tm-settle', base, st0); restore(Sm, st0_); ring['j'] = st0_['ring_j']; Sm.links = st0_['links']
    stageX = {'gathered': Sm.X / U}; stats['gather'] = st0_['gather']

    # 1 + 2 + 3. loosen, part with a finger, pass the tail through, pull
    def st1():
        Sm.fixed[st0_['tied']] = False                                       # the elastic loosened: hair slides again
        C1 = C0 + np.array([0, 0, -p['LOOSEN_MM'] / 1000.0])
        o1 = off0 * p['LOOSEN_SCALE']; ax0 = np.array([0, 0, -1.0])            # the elastic's axis: the way the hair runs through it
        # 1. loosen: the elastic drawn down the tail and opened; the hair slides through it
        go(p['LOOSEN_S'], lambda f: hold_ring(C0 + (C1 - C0) * (f * f * (3 - 2 * f)) + off0 + (o1 - off0) * f, ax0, p['RING_A']), 'loosen')
        # 2. the finger goes in from behind just over the elastic and opens the gap
        Cn = C1.copy(); zf = Cn[2] + p['GAP_OVER_MM'] / 1000.0
        yb = Cn[1] + 0.06; yf = tie[1] - 0.004                                  # from well behind the hair to near the skin
        FINGER.update(on=True, R=p['FINGER_MM'] / 1000.0)
        def finger_in(f):
            y = yb + (yf - yb) * f
            FINGER['A'] = np.array([Cn[0], y, zf]); FINGER['B'] = np.array([Cn[0], y + 0.06, zf])
            hold_ring(Cn + o1, ax0, p['RING_A'])
        go(0.4, finger_in, 'finger')
        Rt = float(np.sqrt(sum(r['n'] for r in rods) * LR.HAIR_AREA / (np.pi * LR.PHI_LOOSE)))
        def finger_open(f):
            FINGER['R'] = p['FINGER_MM'] / 1000.0 + (max(Rt, p['FINGER_MM'] / 1000.0) - p['FINGER_MM'] / 1000.0) * f
            hold_ring(Cn + o1, ax0, p['RING_A'])
        go(0.3, finger_open, 'open')
        # 3. the hand takes the tail's end up behind, forward through the gap, down by the neck; the elastic turns over
        grab = np.unique(np.concatenate([last - d for d in range(p['GRAB_NODES'])]))   # the hand grips the tail's last GRAB_NODES
        Sm.fixed[grab] = True; B0 = Sm.X[grab].copy(); Em = B0.mean(0)                  # (t05 pushed its end point only: it crumpled)
        W = np.array([Em, Cn + [0, 0.06, -0.02], Cn + [0, 0.06, zf - Cn[2] + 0.03], Cn + [0, 0.025, zf - Cn[2]],
                      Cn + [0, yf - Cn[1], zf - Cn[2]], Cn + [0, yf - Cn[1], -0.07]])
        th = np.radians(p['FLIP_DEG'])
        def flip(f):
            a_ = th * (f * f * (3 - 2 * f)); ca, sa = np.cos(a_), np.sin(a_)
            sl = Cn + np.c_[o1[:, 0], o1[:, 1] * ca - o1[:, 2] * sa, o1[:, 1] * sa + o1[:, 2] * ca]
            axf = np.array([0, -sa * ax0[2] * -1, ca * ax0[2]]) if False else np.array([0, ax0[1] * ca - ax0[2] * sa, ax0[1] * sa + ax0[2] * ca])
            hold_ring(sl, axf, p['RING_A'])
            Sm.X[grab] = B0 + (path_pt(W, f) - Em); Sm.V[grab] = 0
            if f > 0.75:
                FINGER['on'] = False                                            # the finger comes out once the tail is through
            for fr in (0.25, 0.5, 0.75):
                if abs(f - fr) < 0.5 / max(int(p['FLIP_S'] / Sm.dt), 1):
                    FRAMES['flip %.0f%%' % (100 * fr)] = (Sm.X / U).copy(); FRAMES['finger %.0f%%' % (100 * fr)] = (np.array([FINGER['A'], FINGER['B']]) / U, FINGER['R'] / U, FINGER['on'])
        go(p['FLIP_S'], flip, 'flip')
        FINGER['on'] = False
        st = state(Sm); st['ring_j'] = ring['j'].copy(); st['slots'] = Cn + np.c_[o1[:, 0], o1[:, 1] * np.cos(th) - o1[:, 2] * np.sin(th), o1[:, 1] * np.sin(th) + o1[:, 2] * np.cos(th)]
        st['grab'] = grab; st['frames'] = dict(FRAMES); st['ring_slots'] = st['slots'] / U
        st['axis'] = np.array([0, ax0[1] * np.cos(th) - ax0[2] * np.sin(th), ax0[1] * np.sin(th) + ax0[2] * np.cos(th)]); st['links'] = Sm.links
        return st
    st_ = SC.cached(cache, 'tm-flip', base, st1); restore(Sm, st_); ring['j'] = st_['ring_j']; Sm.links = st_['links']; stageX['flip'] = Sm.X / U
    for k_, v_ in st_.get('frames', {}).items():
        if k_.startswith('flip'):
            stageX[k_] = v_

    def st2():
        sl, axf = st_['slots'], st_['axis']
        grab = st_['grab']; B1 = Sm.X[grab].copy(); Ct = sl.mean(0)
        dz = (Ct[2] - p['PULL_DOWN_MM'] / 1000.0) - B1[:, 2].mean()
        def pull(f):
            hold_ring(sl, axf, p['RING_A']); Sm.X[grab] = B1 + np.array([0, 0, dz * (f * f * (3 - 2 * f))]); Sm.V[grab] = 0
        go(p['PULL_S'], pull, 'pull')
        Sm.fixed[grab] = False
        go(p['REST_S'], lambda f: hold_ring(sl, axf, p['RING_A']), 'rest')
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
