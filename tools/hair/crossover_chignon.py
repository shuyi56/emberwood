"""The crossover chignon from John's six-panel sheet, built step by step in the stylist's order.

John, 2026-12-05: "Replicate these steps step by step" (hair-rebuild/messy-low-bun/ref6/steps-john.png). The panels read:

  1  the top section parted off at the crown and held up out of the way; the rest hangs loose
  2  a section from above each ear taken to the centre back and crossed, left over right, pinned; ends drop
  3  the next pair down crossed the same way just below
  4  repeated down to the nape: the crossings stack into one smooth panel
  5  everything left gathered low and rolled under into a small bun at the nape, pinned
  6  the top section brushed back over the crossings and tucked in

Every hair is one curve from its root to its tip at every step. Nothing is solved, pulled to a point or joined.
Each step is a stage that starts from the step before it, cached on its own inputs, and drawn on its own.

    python3 tools/hair/crossover_chignon.py HEAD GATHER OUT --step N [--cache DIR] [--field-cache DIR] [--quick]

GATHER supplies only the roots (the first point of each hair), the hairs each stands for, and the loose face-framing
hair that stays out of the style.
"""
import inspect
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'solvers', 'hair')]
import chignon_ponytail as CP  # noqa: E402

MM, HC = CP.MM, CP.HC
unit, sm, wrank, on_head, height_mm = CP.unit, CP.sm, CP.wrank, CP.on_head, CP.height_mm
HAIR_MM = CP.HAIR_MM
STEP_MM = 2.0
TOP_SHARE = 0.30                    # DRAFT: the top section's share of the hair (panel 1: the crown section, temple to temple across the top)
BRUSH_BACK = 0.6                    # DRAFT: loose hair is brushed back as it falls (back over the top, not forward over the face)
PILE_PER_MM = 0.03                  # DRAFT: loose hair lies this much higher over the skin per mm it has travelled (longer travel = rooted higher = on top)
HAND_UP_MM = 110.0                  # DRAFT: the hand holding the top section, this far above the top of the head (panel 1)
HANK_R_MM = 100.0                   # DRAFT: past the hand the held ends arch over to her left and fall clear of the head (panel 1: they fall to one side)


def brush_down(roots, log):
    """Loose hair: each hair from its root over the head, brushed back and down, then hanging straight down once the
    head turns away under it. Returns one polyline per hair."""
    N = len(roots); nstep = int(HAIR_MM / STEP_MM)
    P = on_head(roots, np.full(N, 1.0)); out = np.zeros((N, nstep + 1, 3)); out[:, 0] = P
    trav = np.zeros(N); free = np.zeros(N, bool)
    down = np.array([0, 0, -1.0]); back = np.array([0, 1.0, 0])
    for k in range(nstep):
        n = unit(P - HC)
        g = down + BRUSH_BACK * back * sm(-0.3, 0.1, -n[:, 1:2])                 # brushed back wherever it lies forward of the head's back (cr: hair from the temples fell over the face)
        t = g - (g * n).sum(1, keepdims=True) * n
        free = free | (n[:, 2] < -0.05)                                          # past the head's widest line it hangs free
        d = np.where(free[:, None], down[None], unit(t))
        Q = P + d * STEP_MM * MM; trav += STEP_MM
        on = ~free
        Q[on] = on_head(Q[on], 1.0 + PILE_PER_MM * trav[on])
        # hanging free, it never comes nearer the head's axis than where it left the head (the neck is narrower)
        P = Q; out[:, k + 1] = P
    log('brush_down: %d hairs, free at the end %.3f' % (N, free.mean()))
    return list(out)


def held_up(roots, log):
    """The top section held up in a hand above the crown (panel 1): each hair straight from its root to its place in
    the hand, keeping its neighbours, then on past the hand arching over to her left and falling clear of the head."""
    N = len(roots)
    top = np.array([0.0, float(np.mean(roots[:, 1])), float(roots[:, 2].max())])
    hand = top + np.array([0, 0, HAND_UP_MM * MM])
    # place in the hand: bearing of the root about the section's centre kept, radius by distance (a held bundle 12 mm across)
    c = roots.mean(0); v = roots - c; ang = np.arctan2(v[:, 1], v[:, 0]); r = np.sqrt(wrank(np.linalg.norm(v, axis=1), np.ones(N)))
    slot = hand + 6.0 * MM * np.c_[r * np.cos(ang), r * np.sin(ang), np.zeros(N)]
    out = []
    for i in range(N):
        p0 = on_head(roots[i][None], np.array([1.0]))[0]
        L1 = np.linalg.norm(slot[i] - p0) / MM; n1 = max(int(L1 / STEP_MM), 2)
        t = np.linspace(0, 1, n1)[:, None]
        a = p0 + (slot[i] - p0) * t
        h = height_mm(a); a = np.where((h < 1.0)[:, None], on_head(a, np.ones(len(a))), a)
        rem = HAIR_MM - L1
        # past the hand: up, over to her left on an arc, then down
        s = np.arange(STEP_MM, rem, STEP_MM)
        arc = np.pi * HANK_R_MM / 2
        th = np.clip(s / HANK_R_MM, 0, np.pi / 2)
        x = HANK_R_MM * (1 - np.cos(th)); z = HANK_R_MM * np.sin(th)
        z = np.where(s > arc, HANK_R_MM - (s - arc), z); x = np.where(s > arc, HANK_R_MM, x)
        b = slot[i] + (np.c_[x, np.zeros(len(s)), z] + np.c_[0 * s, 0 * s, 0 * s]) * MM
        out.append(np.vstack([a, b]))
    log('held_up: %d hairs, hand %s' % (N, np.round(hand, 3).tolist()))
    return out


def main():
    a = sys.argv[1:]
    head, gather, out = a[:3]
    step = int(a[a.index('--step') + 1])
    os.makedirs(out, exist_ok=True)
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'stages')
    import stage_cache as SC
    log = lambda m: print(m, file=sys.stderr, flush=True)
    t0 = time.time(); tm = {}
    G = np.load(gather, allow_pickle=True)
    roots = G['head_paths'][:, 0].astype(float); wh = G['hairs'][G['tied']].astype(float)
    CP._GRID['g'] = SC.cached(cache, 'cp-headgrid', (os.path.basename(head), SC.arr_key(HC), SC.src_key(inspect.getsource(CP.head_grid)), SC.src_key(inspect.getsource(CP.BGa.head_r))),
                              lambda: CP.head_grid(head), keep=2)
    # step 1: the top section parted off by root height (the crown, temple to temple across the top)
    zr = roots[:, 2]
    top = wrank(zr, wh) > 1 - TOP_SHARE
    k1 = (SC.arr_key(roots, wh), TOP_SHARE, BRUSH_BACK, PILE_PER_MM, HAND_UP_MM, HANK_R_MM,
          SC.src_key(inspect.getsource(brush_down)), SC.src_key(inspect.getsource(held_up)), SC.src_key(inspect.getsource(CP.on_head)))
    t1 = time.time()

    def step1():
        p = [None] * len(roots)
        it, il = np.where(top)[0], np.where(~top)[0]
        for i, q in zip(it, held_up(roots[it], log)):
            p[i] = q
        for i, q in zip(il, brush_down(roots[il], log)):
            p[i] = q
        return p
    P1 = SC.cached(cache, 'xc-step1', k1, step1, keep=2)
    tm['step1_s'] = round(time.time() - t1, 1)
    paths = P1; group = np.where(top, 'middle', 'side_r_rear').tolist(); hairs = list(wh)
    kept = np.where(G['groups'] == 'kept')[0]
    n_tied = len(paths)
    paths = list(paths) + [p.astype(float) for p in G['paths'][kept]]; group += ['kept'] * len(kept); hairs += list(G['hairs'][kept])
    group = np.array(group); hairs = np.array(hairs, float)
    L = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() / MM for p in paths[:n_tied]])
    low = np.array([float(height_mm(p[1:40]).min()) for p in paths[:n_tied]])
    rep = dict(step=step, top_share=round(float(wh[top].sum() / wh.sum()), 3),
               gauges=dict(hairs=n_tied, pieces_per_hair=1, joins=0, length_mm_p1_p50_p99=[round(float(np.percentile(L, x)), 1) for x in (1, 50, 99)],
                           under_skin_share=round(float((low < -0.5).mean()), 4)))
    np.savez_compressed(os.path.join(out, 'xc-step%d.npz' % step), paths=np.array(paths, dtype=object), group=group, hairs=hairs)
    if '--no-render' not in a:
        import bun_wind as BW
        import ponytail_flow as PF
        import part_lift as PL
        import bun_gather as BG
        import front_locks as FL
        PF.HEAD = head
        PF.CACHE = a[a.index('--field-cache') + 1] if '--field-cache' in a else os.path.join(out, 'field')
        FL.install(); PL.install(); PL.TIE_Z = BG.BUN_Z; PL.sections = BG.temple_sections
        t3 = time.time(); Bb = PF.build(head)
        BW.render(Bb, head, paths, group, hairs, out, 'xc-step%d-coded' % step, coded=True, quick=True)
        BW.render(Bb, head, paths, group, hairs, out, 'xc-step%d-clay' % step, coded=False, quick='--quick' in a)
        tm['render_s'] = round(time.time() - t3, 1)
    tm['total_s'] = round(time.time() - t0, 1); tm['stages'] = SC.report(); rep['timing'] = tm
    json.dump(rep, open(os.path.join(out, 'xc-step%d.json' % step), 'w'), indent=1, default=float)
    print(json.dumps(rep, default=float))


if __name__ == '__main__':
    main()
