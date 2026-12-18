"""Where the tail wants to go: a map of tie places scored by the hair itself (John 2026-12-18: "how do you read where
the tail wants to go? how do you make the pull follow the curves?").

    python3 tools/hair/tie_map.py HEAD.json.gz OUT [--cache DIR]

The pull under tension (Patrick Wilson, SheerLuxe: "keep tension with the brush and your hands") lays each hair on
the shortest way over the head to the tie: a geodesic. The field whose flow lines are the geodesics to a point is the
gradient of the distance to it. The distance is found by the heat method (Crane, Weischedel & Wardetzky 2013,
"Geodesics in Heat", ACM TOG 32(5)): diffuse heat from the tie for a short time, normalise its gradient, and solve one
Poisson problem for the function with that gradient. On a point cloud it is the same with a point-cloud Laplacian
and a moving least squares gradient (as root_patterns/hodge_fit.py). Flow lines of a distance gradient never cross,
and they split only on the cut locus opposite the tie, where a natural part opens.

For each candidate tie on the back of the head, every scalp sample (weighted by its hair count, scalp_field density x
area) is scored by:
  - turn: how far the pull turns it off its growth at the root, (1 - cos angle) / 2: 0 along its growth, 1 against
    it. A stylist reads the same thing by feel ("run fingers through the hair in different directions to feel for
    resistance", Pure Spa Direct, mapping a head's topography), and blow-dries a crown whorl against it before
    following it;
  - reach: the hair's geodesic distance to the tie (mm), how far it is pulled.
Each is shown as a map over the candidates, with the jawline rule's height (the line from the chin along the jaw,
carried straight back behind the ears, Woman & Home / PureWow: the pony sits there, slightly above the occipital
bone) and low_pony's current tie (the nape hairline) marked.

Writes OUT/tie-map.png and OUT/tie-map.json. Stages cached (stage_cache): the scalp field, the operators and their
factorisations are rebuilt only when the head or this code changes.
"""
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'root_patterns'))
import scalp_field as SF  # noqa: E402
import stage_cache as SC  # noqa: E402
import hodge_fit as HF  # noqa: E402

MM = SF.MM
N_SKIN = 14000            # TOOL: skin samples on the sphere of directions (the head above the neck)
Z_LOW = 0.12              # TOOL: the skin used goes down to this height (below the nape hairline, z ~ 0.30)
HEAT_T = 2.0              # TOOL: heat time in units of h^2 (h the mean sample spacing), Crane 2013's choice t = h^2
CAND_STEP_MM = 10.0       # TOOL: candidate spacing over the back of the head


def stage_skin(head):
    surf = SF.Surface(SF.load_head(head))
    F = SF.build(surf, n=N_SKIN)
    keep = F['P'][:, 2] > Z_LOW
    out = {k: F[k][keep] for k in ('P', 'N', 'mask', 'density', 'dir', 'theta')}
    out['area'] = SF.point_area(F)[keep]
    out['whorl'] = F['whorl']
    return out


def stage_ops(S):
    O = HF.operators(S['P'], S['N'])
    G, L = O['G'], O['L']
    n = len(S['P'])
    d, _ = cKDTree(S['P']).query(S['P'], 2)
    h = float(np.median(d[:, 1]))
    # the graph Laplacian's scale against the true Laplacian: calibrated on x^2 + y^2 + z^2 restricted to the samples is
    # not needed for the heat method (only the direction of the heat's gradient is used), so t is set on the graph
    t = HEAT_T
    A = (sp.identity(n) + t * L).tocsc()
    GtG = (G.T @ G).tocsc() + 1e-8 * sp.identity(n, format='csc')
    return dict(G=G, A=A, GtG=GtG, h=h)


def distance(S, O, lu_A, lu_P, i0):
    """Geodesic distance (mm) from sample i0 by the heat method."""
    n = len(S['P'])
    d0 = np.zeros(n); d0[i0] = 1.0
    u = lu_A.solve(d0)
    gu = (O['G'] @ u).reshape(n, 3)
    X = -gu / np.maximum(np.linalg.norm(gu, axis=1, keepdims=True), 1e-14)
    phi = lu_P.solve(O['G'].T @ X.ravel())
    phi -= phi[i0]
    return phi / MM


def main():
    a = sys.argv[1:]
    head, out = a[0], a[1]
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(out, 'cache')
    os.makedirs(out, exist_ok=True)
    hk = SC.arr_key(SF.load_head(head))
    S = SC.cached(cache, 'skin', (hk, SC.file_key(SF.__file__), N_SKIN, Z_LOW), lambda: stage_skin(head))
    O = SC.cached(cache, 'ops', (SC.arr_key(S['P']), SC.file_key(HF.__file__), HEAT_T), lambda: stage_ops(S))
    lu_A = sla.splu(O['A']); lu_P = sla.splu(O['GtG'])
    P, N = S['P'], S['N']
    n = len(P)
    hair = S['density'] * S['area'] * S['mask']                            # hairs per sample
    roots = hair > 0
    # check the distance against straight-line chords on the skull (a geodesic is never shorter than the chord)
    # candidates: the back of the head, from above the crown to below the nape hairline, both sides of the midline
    cand = np.where((P[:, 1] > 0.12) & (P[:, 2] > 0.18) & (P[:, 2] < 1.0) & (np.abs(P[:, 0]) < 0.32))[0]
    pick = []
    for i in cand[np.argsort(-P[cand, 2])]:
        if all(np.linalg.norm(P[i] - P[j]) > CAND_STEP_MM * MM for j in pick):
            pick.append(i)
    pick = np.array(pick)

    def score(i0):
        D = distance(S, O, lu_A, lu_P, i0)
        g = (O['G'] @ D).reshape(n, 3)
        pull = -g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
        pull -= (pull * N).sum(1, keepdims=True) * N
        pull /= np.maximum(np.linalg.norm(pull, axis=1, keepdims=True), 1e-12)
        c = np.clip((pull * S['dir']).sum(1), -1, 1)
        turn = (1 - c) / 2
        chord = np.linalg.norm(P - P[i0], axis=1) / MM
        return dict(turn=float((turn * hair)[roots].sum() / hair[roots].sum()),
                    reach=float((np.maximum(D, 0) * hair)[roots].sum() / hair[roots].sum()),
                    against=float(hair[roots & (turn > 0.75)].sum() / hair[roots].sum()),
                    geo_vs_chord=float(np.median((D / np.maximum(chord, 1e-9))[chord > 30])))
    res = SC.cached(cache, 'scores', (SC.arr_key(P[pick]), SC.fn_key(score), SC.fn_key(distance), SC.arr_key(S['dir'])),
                    lambda: [score(i) for i in pick])
    turn = np.array([r['turn'] for r in res]); reach = np.array([r['reach'] for r in res])
    against = np.array([r['against'] for r in res])
    tn = (turn - turn.min()) / np.ptp(turn); rn = (reach - reach.min()) / np.ptp(reach)
    comb = 0.5 * (tn + rn)
    best_turn, best_comb = pick[np.argmin(turn)], pick[np.argmin(comb)]
    # low_pony's current tie: the band's skin point on the midline at the nape hairline (stage_tie, no drop)
    zn = float(P[roots & (np.abs(P[:, 0]) < 0.04)][:, 2].min())
    cur = pick[np.argmin(np.abs(P[pick, 0]) + np.abs(P[pick, 2] - zn) + 0.3 * (P[pick, 1] < 0.2))]
    rep = dict(candidates=len(pick), geodesic_over_chord_median=round(float(np.median([r['geo_vs_chord'] for r in res])), 3),
               best_turn=dict(point=np.round(P[best_turn], 3).tolist(), turn=round(float(turn.min()), 3),
                              against=round(float(against[np.argmin(turn)]), 3)),
               best_combined=dict(point=np.round(P[best_comb], 3).tolist(), turn=round(float(turn[np.argmin(comb)]), 3),
                                  reach_mm=round(float(reach[np.argmin(comb)]), 1)),
               current_nape_tie=dict(point=np.round(P[cur], 3).tolist(), turn=round(float(turn[pick == cur][0]), 3),
                                     reach_mm=round(float(reach[pick == cur][0]), 1),
                                     against=round(float(against[pick == cur][0]), 3)),
               whorl=np.round(S['whorl'], 3).tolist(), stages=SC.report())
    # draw: the back of the head seen from behind (x mirrored so the character's right is on the right)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(19, 7.2))
    back = P[:, 1] > 0.0
    for ax, v, ttl, cm in ((axs[0], turn, 'turn off the growth (hair-weighted mean, 0 along, 1 against)', 'viridis'),
                           (axs[1], reach, 'reach: mean geodesic distance to the tie (mm)', 'magma'),
                           (axs[2], comb, 'both, normalised (lower is where the tail wants to go)', 'cividis')):
        ax.scatter(-P[back, 0], P[back, 2], s=2, c='#ddd')
        sc = ax.scatter(-P[pick, 0], P[pick, 2], c=v, s=70, cmap=cm)
        fig.colorbar(sc, ax=ax, shrink=0.8)
        ax.plot(-S['whorl'][0], S['whorl'][2], 'o', ms=14, mfc='none', mec='r', mew=2, label='crown whorl')
        ax.plot(-P[cur, 0], P[cur, 2], 's', ms=13, mfc='none', mec='k', mew=2, label='current tie (nape)')
        ax.plot(-P[best_turn, 0], P[best_turn, 2], '*', ms=18, mfc='w', mec='k', label='least turn')
        ax.plot(-P[best_comb, 0], P[best_comb, 2], 'P', ms=15, mfc='c', mec='k', label='least turn + reach')
        ax.set_aspect('equal'); ax.set_title(ttl, fontsize=10); ax.set_xlabel("x (HH), character's right on the right")
        ax.legend(fontsize=8, loc='lower left')
    fig.suptitle('Where the tail wants to go: candidate ties on the back of the head, scored by the hair '
                 '(pull = geodesic to the tie, heat method)')
    fig.savefig(os.path.join(out, 'tie-map.png'), dpi=80)
    json.dump(rep, open(os.path.join(out, 'tie-map.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
