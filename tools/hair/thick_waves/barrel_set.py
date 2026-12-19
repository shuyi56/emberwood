"""Thick waves from a barrel set, brushed out: a test of the diagnosis in hair-rebuild/thick-waves/diagnosis.md
(John 2026-12-18, back-view reference: long hair, big soft S waves about a hand wide, stacked in phase down the back).

The diagnosis: the curl is set, not grown. Straight hair is wound round a curling iron, so its rest shape below the
point where the iron starts becomes a helix of the barrel's radius (keratin's glass transition: Kaplan, J Cosmet Sci
62(2) 2011). Gravity then opens it (Miller, Lazarus, Audoly, Reis, PRL 112 068103, 2014: a hanging curved rod keeps
its helix only over its last 1.5 EI k0^2 / w). Every section is wound from the same height, so the waves start level
and stay in step across the back.

Cases (all on the standard profile's head and roots, natural root lift, 550 mm one length):
  set_D32, set_D38, set_D44   barrel sets of 1.25, 1.5 and 1.75 in (Paul Mitchell, curling irons 101; Tymo)
  natural_R21                 the counter-test: the same curl radius as the 1.5 in set, grown from the root with
                              each lock its own hand and phase (Thibaut 2005; the curly study's ringlet model)

Each guide is one lock, a Kirchhoff rod (tools/solvers/hair/tail_lock_rods.py, Rust), as in curly_roots/curly_study.py,
whose stages (scalp, roots, walk, guides) this reuses. The body field reaches down to the lower back here, because the
hair is long.

    python3 tools/hair/thick_waves/barrel_set.py HEAD.json.gz OUT [--cache DIR] [--K 128] [--cases a,b]

Gauges (gauges.py): the back guides' lateral wave seen from behind, measured the way the photo was measured
(measure.py in hair-rebuild/thick-waves): wavelength, half amplitude by height band, onset, phase coherence across
neighbours. The contour sheet (sheet.py): back and side profiles and section cuts.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../curly_roots'))
import curly_study as CS  # noqa: E402
SF, SC, HR, TR, RP = CS.SF, CS.SC, CS.HR, CS.TR, CS.RP
MM = SF.MM
HH_MM = 1 / MM

LENGTH_MM = 550.0          # STYLE: one length to the mid back (the photo shows 3 waves below the set start, ends cut off)
SHOULDER_Z = -0.40         # MEASURED: the mannequin's shoulder (warden-photo-waves body_at_z)
SET_ABOVE_SHOULDER_MM = 125.0   # MEASURED (photo): the waves start this far above the shoulder line, level across the back
SET_EASE_TURNS = 1.0       # EXPERIMENTAL: the set grows in over one turn (the photo's first wave is the lowest)
END_FREE_MM = 25.0         # DRAFT: the last inch left off the iron (stylists, as warden-photo-waves; ends are cropped in the photo)
SECTION_MM = 25.0          # SOURCED: a 1 in section (Dyson, flat-iron waves: "Take a 1-inch section")
LOCK_THICK_MM = 4.0        # EXPERIMENTAL: a 1 in section wound flat on the barrel is about this thick
PHASE_JITTER = 0.25        # MEASURED target: crests across the back within +/-45 deg (+/-0.125 turn): uniform +/-0.125 turn
CASES = {
    'set_D32': dict(kind='set', D=32.0),
    'set_D38': dict(kind='set', D=38.0),
    'set_D44': dict(kind='set', D=44.0),
    'natural_R21': dict(kind='natural', D=38.0),
    'brushed_D38': dict(kind='brushed', D=38.0),
    'aimed_D38': dict(kind='aimed', D=38.0),
    'aimed_D32': dict(kind='aimed', D=32.0),
    'straight': dict(kind='straight', D=38.0),
}
# aimed_D38 (round 4, John 2026-12-19 "yes"): brushed_D38 aimed where the set starts. brushed_D38 set the wave's
# direction in the root frame, but the set starts about 200 mm down the hair, and over the skull the hair's frame turns
# by a different amount in every lock (wave_plane.py: planes spread evenly over 0-180 deg; 40x the twist stiffness
# changed nothing, so it is not twist). Here a straight hang (rest 0) gives each lock's path; its root frame is carried
# down that path without twist (Bishop frame: a rod with no rest twist and no twist load settles in it) to the arc where
# the hair passes the set height, and the wave is aimed there across the sheet, toward +x as seen from behind (the
# brush pulls every section the same way at once). The set start and phase are taken at that arc, not at P_z - s.
# brushed_D38 (EXPERIMENTAL, round 1b): the brush lays each wound turn flat in the hair sheet, so a turn of the helix
# becomes one S of a planar wave with the same arc (pi D, DERIVED: brushing does not change the fibre's length) and the
# same peak curvature (no loss of set assumed), bending across the sheet (the lock's d1), in step by height because
# every section was wound from the same height and the brush passes them together.


def set_helix(D):
    """The wound lock: centreline radius D/2 + half the lock's thickness, pitch one section width (a spiral wrap)."""
    R = D / 2 + LOCK_THICK_MM / 2
    c = SECTION_MM / (2 * math.pi)
    return R, R / (R * R + c * c), c / (R * R + c * c)


def stage_sdf(head):
    import loose_hang as LH
    import mannequin as MQ
    surf = SF.Surface(SF.load_head(head))
    body = MQ.body_table()
    return HR.body_field(lambda Q: (surf.depth(Q) > 0) | LH.body_inside(body, Q), (-0.85, -0.85, -2.2),
                         (0.85, 0.9, 1.2), 4.0 * MM)


def bishop_aim(X0, fr, z_on, seg):
    """Per lock: the arc (mm) where the straight hang passes z_on (mm) and the angle, in the root frame carried down
    without twist, of the direction across the sheet (+x projected off the tangent) there."""
    n, N, _ = X0.shape
    s_on, phi = np.zeros(n), np.zeros(n)
    for i in range(n):
        x = X0[i]
        t = np.diff(x, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
        below = np.where(x[:, 2] < z_on)[0]
        k = int(below[0]) if len(below) else N - 1
        k = max(1, min(k, N - 2))
        d1 = fr[i, :, 0].copy()
        tp = fr[i, :, 2]
        for j in range(k):                                  # parallel transport: rotate d1 with the tangent
            tn = t[j]
            ax = np.cross(tp, tn); sa = np.linalg.norm(ax); ca = float(np.dot(tp, tn))
            if sa > 1e-12:
                ax /= sa; ang = math.atan2(sa, ca)
                d1 = d1 * math.cos(ang) + np.cross(ax, d1) * math.sin(ang) + ax * np.dot(ax, d1) * (1 - math.cos(ang))
            tp = tn
        d1 -= np.dot(d1, tp) * tp; d1 /= np.linalg.norm(d1)
        d2 = np.cross(tp, d1)
        b = np.array([1.0, 0.0, 0.0]) - tp[0] * tp; b /= np.linalg.norm(b)
        s_on[i] = k * seg
        # (the solver's rest K0 is the curvature vector, t x dt/ds, a quarter turn on from the way the hair bends)
        phi[i] = math.atan2(np.dot(b, d2), np.dot(b, d1)) + math.pi / 2
    return s_on, phi


def hang_case(R, sel, sdf, name, hairs_each, keys, X0=None):
    cfg = CASES[name]
    Rc, kap, tau = set_helix(cfg['D'])
    P = R['P'][sel] / MM
    n = len(sel)
    fr = CS.root_frames(dict(P=R['P'][sel], N=R['N'][sel], exit=R['exit'][sel]), None)
    turn = 2 * math.pi * math.sqrt(Rc ** 2 + (SECTION_MM / 2 / math.pi) ** 2)
    TR.SEG_MM = min(4.0, turn / CS.SEGS_PER_TURN)
    TR.ITERS, TR.RAMP = CS.ITERS, CS.RAMP
    Ls = np.full(n, LENGTH_MM)
    if cfg['kind'] == 'set':
        # sections round the head, each SECTION_MM of arc at the head's widest; the iron's direction alternates by
        # section (Dyson: "Alternate curl direction for each section"); every section wound from the same height
        th = np.arctan2(P[:, 0], -(P[:, 1] - SF.CENTRE[1] / MM))
        sec = np.floor(th * 75.0 / SECTION_MM).astype(int)
        hand = np.where(sec % 2 == 0, 1.0, -1.0)
        phase = 2 * np.pi * PHASE_JITTER * (SC.unit_hash(keys, 22) - 0.5)
        z_on = (SHOULDER_Z * HH_MM + SET_ABOVE_SHOULDER_MM)        # mm

        def rest(s):
            z = P[:, 2:3] - s                                           # the depth the hair reaches, hanging (mm)
            grow = SF.sm(z_on, z_on - SET_EASE_TURNS * turn, z) * SF.sm(Ls[:, None], Ls[:, None] - END_FREE_MM, s)
            return kap * grow, hand * tau, phase
    elif cfg['kind'] == 'brushed':
        phase0 = 2 * np.pi * PHASE_JITTER * (SC.unit_hash(keys, 22) - 0.5)
        phase0 = phase0 + np.where(fr[:, 0, 0] < 0, np.pi, 0.0)     # (d1 to the same side for all: in step as seen from behind)
        z_on = (SHOULDER_Z * HH_MM + SET_ABOVE_SHOULDER_MM)

        def rest(s):
            z = P[:, 2:3] - s
            grow = SF.sm(z_on, z_on - SET_EASE_TURNS * turn, z) * SF.sm(Ls[:, None], Ls[:, None] - END_FREE_MM, s)
            wave = np.sin(2 * np.pi * (z_on - z) / turn + phase0[:, None])
            return kap * grow * wave, np.zeros(n), np.zeros(n)
    elif cfg['kind'] == 'straight':
        def rest(s):
            return np.zeros_like(s), np.zeros(n), np.zeros(n)
    elif cfg['kind'] == 'aimed':
        z_on = (SHOULDER_Z * HH_MM + SET_ABOVE_SHOULDER_MM)
        s_on, phi = bishop_aim(X0 / MM, fr, z_on, LENGTH_MM / (X0.shape[1] - 1))
        jit = 2 * np.pi * PHASE_JITTER * (SC.unit_hash(keys, 22) - 0.5)

        def rest(s):
            u = s - s_on[:, None]
            grow = SF.sm(0.0, SET_EASE_TURNS * turn, u) * SF.sm(Ls[:, None], Ls[:, None] - END_FREE_MM, s)
            wave = np.sin(2 * np.pi * u / turn + jit[:, None])
            return kap * grow * wave, np.zeros(n), phi
    else:
        hand = np.where(SC.unit_hash(keys, 21) < 0.5, -1.0, 1.0)
        phase = 2 * np.pi * SC.unit_hash(keys, 22)

        def rest(s):
            grow = np.clip(s / CS.CURL_FROM_MM, 0, 1)
            return kap * grow * grow * (3 - 2 * grow), hand * tau, phase
    rad = np.full(n, math.sqrt(hairs_each * HR.HAIR_AREA_MM2 / (math.pi * CS.PACKING)))
    t0 = time.time()
    # the body field sampled natively in Rust (same contact as curly_study.head_fn; a Python head cost 55 ms an iteration
    # on 1,061 locks: thick-waves telemetry)
    out = TR.solve(P, fr, Ls, np.full(n, float(hairs_each)), rad, head=dict(sdf=sdf, mm_per_unit=1 / MM, clear_mm=CS.CLEAR_MM), rest=rest,
                   log=lambda m: print('   ', m, file=sys.stderr))
    rep = dict(out['report'], seconds=round(time.time() - t0, 1), seg_mm=round(TR.SEG_MM, 2), R_mm=Rc,
               kappa=kap, tau=tau, turn_mm=turn, lock_radius_mm=float(rad[0]),
               miller_helix_mm=round(1.5 * TR.EI_HAIR / TR.W_HAIR * kap * kap, 0))
    return out['x'] * MM, rep


def fill(method, sel, Xk, Pall, L):
    """Every root's strand from the guides' settle (HH). 'naive': each node's offset from its root filled
    harmonically over the root graph (curly_study.fill, the root-pattern study's decompression): it averages
    neighbouring guides, so waves out of step cancel (the curly study measured -31% on curls). 'clump': each root
    copies its nearest guide's shape from its own root (XGen Clump with Copy 1): the wave is kept whole and every root
    of a guide's patch waves in step with it, at the cost of patches that move as one."""
    if method == 'naive':
        return CS.fill('naive', sel, Xk, Pall, L, 'straight', 4.0, None)
    from scipy.spatial import cKDTree
    _, j = cKDTree(Pall[sel]).query(Pall)
    return Pall[:, None] + (Xk - Xk[:, :1])[j]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('out')
    ap.add_argument('--cache', default=None)
    ap.add_argument('--K', type=int, default=128)
    ap.add_argument('--cases', default=','.join(CASES))
    ap.add_argument('--iters', type=int, default=CS.ITERS, help='rod iterations (a short run for telemetry)')
    ap.add_argument('--fill', default='', help="fill every root from the guides: naive (harmonic, as the root-pattern "
                    "study) and/or clump (each root takes its nearest guide's shape at its own root), comma-separated")
    ap.add_argument('--gj', type=float, default=None, help='EXPERIMENTAL: a lock\'s twist to bend stiffness ratio (tune)')
    ap.add_argument('--full', action='store_true', help='every root a lock (the check the guides are held to)')
    a = ap.parse_args()
    CS.ITERS = a.iters
    if a.gj is not None:
        TR.GJ_OVER_EI = a.gj
    CS.RAMP = min(CS.RAMP, max(1, a.iters // 3))
    os.makedirs(a.out, exist_ok=True)
    cache = a.cache or os.path.join(a.out, 'cache')
    t0 = time.time()
    hk = SC.arr_key(SF.load_head(a.head))
    F = SC.cached(cache, 'scalp', (hk, SC.file_key(SF.__file__)), lambda: RP.stage_scalp(a.head))
    R = SC.cached(cache, 'roots', (SC.arr_key(F['P'], F['density']), SC.fn_key(RP.stage_roots), RP.GUIDE_MM),
                  lambda: RP.stage_roots(F))
    sdf = SC.cached(cache, 'sdf_long', (hk, SC.fn_key(stage_sdf)), lambda: stage_sdf(a.head))
    pat = RP.PATTERNS['straight']
    code = [SC.fn_key(f) for f in (RP.growth, RP.comb, RP.chart, RP.frame, RP.to3d, RP.part_x, RP._noise, RP.stage_walk)]
    Xd = SC.cached(cache, 'walk_straight', (SC.arr_key(R['P']), repr(pat), code), lambda: RP.stage_walk(a.head, R, pat))
    K = a.K
    sel, L1 = SC.cached(cache, 'guides', (SC.arr_key(Xd), K, SC.fn_key(CS.pick_guides), SC.fn_key(RP.graph)),
                       lambda: CS.pick_guides(R, Xd, K))
    if a.full:
        sel, K = np.arange(len(R['P'])), len(R['P'])
    keys = SC.point_keys(R['P'])
    hpg = RP.HAIRS / len(R['P'])
    tr_key = SC.file_key(TR.__file__)
    res = {}
    X0 = None
    for name in a.cases.split(','):
        if CASES[name]['kind'] == 'aimed' and X0 is None:
            k0 = (SC.arr_key(R['P'][sel]), K, SC.fn_key(hang_case), tr_key, SC.arr_key(sdf['d']), LENGTH_MM, CS.ITERS,
                  TR.GJ_OVER_EI)
            X0, _ = SC.cached(cache, 'hang_straight_K%d' % K, k0,
                              lambda: hang_case(R, sel, sdf, 'straight', hpg * len(R['P']) / K, keys[sel]), keep=2)
        key = (SC.arr_key(R['P'][sel]), K, CASES[name], SC.fn_key(hang_case), SC.fn_key(set_helix), tr_key,
               SC.arr_key(sdf['d']), LENGTH_MM, SET_ABOVE_SHOULDER_MM, SET_EASE_TURNS, END_FREE_MM, SECTION_MM,
               LOCK_THICK_MM, PHASE_JITTER, CS.ITERS, TR.GJ_OVER_EI, SC.fn_key(bishop_aim))
        X, rep = SC.cached(cache, 'hang_%s_K%d_gj%g' % (name, K, TR.GJ_OVER_EI), key,
                           lambda: hang_case(R, sel, sdf, name, hpg * len(R['P']) / K, keys[sel], X0), keep=3)
        res[name] = dict(rep={k: v for k, v in rep.items() if not isinstance(v, np.ndarray)})
        np.savez_compressed(os.path.join(a.out, 'settle_%s.npz' % name), X=X, P=R['P'][sel], seg=rep['seg_mm'],
                            lock_radius=rep['lock_radius_mm'])
        print(name, json.dumps(res[name]['rep'], default=str), file=sys.stderr)
        for meth in [m for m in a.fill.split(',') if m] if not a.full else []:
            t1 = time.time()
            Xf = fill(meth, sel, X, R['P'], L1)
            np.savez_compressed(os.path.join(a.out, 'settle_%s_fill_%s.npz' % (name, meth)), X=Xf, P=R['P'],
                                seg=rep['seg_mm'], lock_radius=rep['lock_radius_mm'])
            print('fill', meth, '%.1f s' % (time.time() - t1), file=sys.stderr)
    json.dump(dict(cases=res, stages=SC.report(), seconds=round(time.time() - t0, 1), K=K, roots=len(R['P'])),
              open(os.path.join(a.out, 'solve.json'), 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
