"""How a layer's ends sit on the hair under it: field alignment, smoothness and end stagger.

Why: John 2026-12-14 (render #519, close-up of the temple): "what do you do when you have layering hair that causes
weird problems like this", then "make this fixes with proper smoothness gauges of how the fields align". The bridge
locks were cut to the head's outline (silcut) and all ended on one curve over the pulled-back hair, crossing it at
about 35 deg: a weight line (Milady ch. 16: a line where a layer's ends stack into a visible edge). Three things make a
layer's ends read as one with the hair beneath, and each is measured here:

  angle   the angle between the layer's tangent and the under-layer's local flow (the inverse-distance mean tangent of the
          under-layer's nearest nodes), read along the layer's last END_MM and at its tip. Fu et al. 2007 and Yu 2001
          build hair from one smooth direction field; where two fields meet they should agree (round 15's notes).
          Pass: tip angle p90 <= TIP_DEG.
  bend    the bend radius over the layer's last END_MM + 10 mm: nodes under styled hair's set bound
          (flow_smooth.SET_R_MM, 17.5 mm: a 35 mm round brush) are counted (hair lying on the skull is held by the
          contact, so the bridge already has many: compare before and after); nodes under KINK_MM fail it.
  comb    the curvature comb along each lock past its root (G2): its peak over its median, and the spikes (local
          peaks over 3 x the median). An even line has one gentle rise and fall.
  step    (with the skin field, --sdf) the tip's height over the hair beneath: the tip's height off the skin less
          the median height of the under-layer's guide nodes within STEP_R_MM. A layer lying one layer up to its tip
          leaves this step as an edge the light shades (#523's notches, round 34). Pass: p90 <= STEP_MM.
  stagger how far each tip ends from its neighbours' tips along its own direction (the 3 locks rooted
          nearest): a blunt line
          has near 0. Point cutting into a layer's ends breaks the line (Milady: point cutting and slide cutting
          remove weight lines). Pass: median >= STAGGER_MM.

    python3 tools/gauges/hair/layer_align.py LINES.npz [--sdf SKIN_FIELD.pkl] [--json OUT.json]

LINES.npz: P, n, front, laid (low_pony_bangs stages). The layer is the laid locks, the under-layer the pulled-back
guides (not front, not laid).
"""
import json, sys
import numpy as np
from scipy.spatial import cKDTree

MM = 1 / 219.0
END_MM = 20.0          # the end stretch read (the length turned into the flow beneath)
ALIGN_K = 8            # the under-layer's flow: inverse-square-distance mean of its 8 nearest tangents (round 15's comb)
ALIGN_R_MM = 20.0      # read only where the under-layer is this near (measured: the green's tips lie 6 to 16 mm from
                       # the nearest pulled-back guide node, p10 to p90, since the guides' nodes are sparse there)
TIP_DEG = 15.0         # DRAFT: a tip within 15 deg of the flow beneath reads as following it
SET_R_MM = 17.5        # flow_smooth.SET_R_MM
KINK_MM = 5.0          # a kink: the rounds' standing count (bends under 5 mm, as frdeclump and the bridge)
SPIKE = 3.0            # DRAFT: a curvature peak over 3 x the lock's median is a spike
ROOT_MM = 6.0          # the root's lift is not read (as LAYEREND_ROOT_MM)
STEP_R_MM = 15.0       # TOOL: as low_pony_bangs.TUCK_UNDER_MM
STEP_MM = 1.0          # DRAFT: about one lock's thickness at the tip after the point cut's taper
STAGGER_MM = 6.0       # DRAFT: about the mean gap of uniform 0 to 20 mm cuts (6.7 mm)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def gauge(P, n, front, laid, sdf=None):
    st = np.r_[0, np.cumsum(n)]; gid = np.repeat(np.arange(len(n)), n)
    T = np.zeros_like(P)
    for i in range(len(n)):
        L = P[st[i]:st[i + 1]]
        if len(L) > 1:
            T[st[i]:st[i + 1]] = unit(np.gradient(L, axis=0))
    und = (~front[gid]) & (~laid[gid])
    tree = cKDTree(P[und]); Tu = T[und]
    R0 = P[st[:-1]]; C = np.r_[R0[:, 0].mean(), R0[:, 1].mean(), R0[:, 2].min()]   # the skull's centre: the roots'
                                                                                 # centroid across, their lowest height

    def flow(Q):
        d, j = tree.query(Q, ALIGN_K)
        w = 1.0 / np.maximum(d, 0.5 * MM) ** 2
        return unit((Tu[j] * w[..., None]).sum(1)), d[:, 0] < ALIGN_R_MM * MM
    ang_end, ang_tip, rmin, tips, tdir, roots = [], [], [], [], [], []
    tight = kinks = spikes = 0; comb = []
    for i in np.where(laid)[0]:
        L = P[st[i]:st[i + 1]]; Tl = T[st[i]:st[i + 1]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))]
        e = s >= s[-1] - END_MM * MM
        f, ok = flow(L[e])
        nrm = unit(L[e] - C)                         # compared in the head's tangent plane: a lift off the skin is
        ta, fa = unit(Tl[e] - (Tl[e] * nrm).sum(1, keepdims=True) * nrm), unit(f - (f * nrm).sum(1, keepdims=True) * nrm)
        a = np.degrees(np.arccos(np.clip((ta * fa).sum(1), -1, 1)))[ok]    # height, not a change of direction
        ang_end += a.tolist()
        if ok[-1]:
            ang_tip.append(float(a[-1]))
        b = np.where(s >= s[-1] - (END_MM + 10) * MM)[0]
        if len(b) >= 3:
            d1 = np.diff(L[b], axis=0); l1 = np.linalg.norm(d1, axis=1)
            th = np.arccos(np.clip((d1[1:] * d1[:-1]).sum(1) / np.maximum(l1[1:] * l1[:-1], 1e-18), -1, 1))
            r = 0.5 * (l1[1:] + l1[:-1]) / np.maximum(th, 1e-9) / MM
            rmin.append(float(r.min())); tight += int((r < SET_R_MM).sum()); kinks += int((r < KINK_MM).sum())
        tips.append(L[-1]); tdir.append(Tl[-1]); roots.append(L[0])
        # the curvature comb (G2): curvature along the lock past its root, smoothed over 3 mm; a spike is a local peak
        # over SPIKE x the lock's median curvature, the corner the eye reads as a kink
        q = np.where(s >= ROOT_MM * MM)[0]
        if len(q) >= 5:
            d1 = np.diff(L[q], axis=0); l1 = np.linalg.norm(d1, axis=1)
            th = np.arccos(np.clip((d1[1:] * d1[:-1]).sum(1) / np.maximum(l1[1:] * l1[:-1], 1e-18), -1, 1))
            kc = th / np.maximum(0.5 * (l1[1:] + l1[:-1]), 1e-12)
            from scipy.ndimage import gaussian_filter1d
            kc = gaussian_filter1d(kc, max(1.5 * MM / np.median(l1), 0.5), mode='nearest')
            med = max(np.median(kc), 1e-9); pk = (kc[1:-1] > kc[:-2]) & (kc[1:-1] >= kc[2:]) & (kc[1:-1] > SPIKE * med)
            comb.append(kc.max() / med); spikes += int(pk.sum())
    tips, tdir = np.array(tips), np.array(tdir)
    k = min(4, len(tips))
    nb = cKDTree(np.array(roots)).query(np.array(roots), k)[1][:, 1:]   # the neighbouring locks (by root), not the
                                                                        # nearest tips: those end together by construction
    along = np.abs(((tips[nb] - tips[:, None]) * tdir[:, None]).sum(-1)) / MM
    pc = lambda v, q: np.round(np.percentile(v, q), 1).tolist() if len(v) else None
    G = dict(layer_locks=int(laid.sum()),
             angle_end_deg_p50_p90=pc(ang_end, [50, 90]), angle_tip_deg_p50_p90_max=pc(ang_tip, [50, 90, 100]),
             tip_read=len(ang_tip),
             bend_min_radius_mm_p10_min=pc(rmin, [10, 0]), nodes_under_set=tight, kinks_under_5mm=kinks,
             comb_peak_over_median_p50_p90=pc(comb, [50, 90]), comb_spikes=spikes,
             stagger_mm_p50_p90=pc(along.mean(1), [50, 90]))
    G['ok'] = dict(angle=bool(G['angle_tip_deg_p50_p90_max'] and G['angle_tip_deg_p50_p90_max'][1] <= TIP_DEG),
                   bend=kinks == 0, stagger=bool(G['stagger_mm_p50_p90'][0] >= STAGGER_MM))
    if sdf is not None:
        from scipy.ndimage import map_coordinates
        D = sdf['d'].astype(float)
        h = lambda Q: map_coordinates(D, ((Q - sdf['lo']) / sdf['voxel']).T, order=1, mode='nearest')
        hu = h(P[und]); step = []
        for i in np.where(laid)[0]:
            q = P[st[i + 1] - 1]; d, j = tree.query(q, 16); ok = d < STEP_R_MM * MM
            if ok.any():
                step.append((h(q[None])[0] - np.median(hu[j[ok]])) / MM)
        G['tip_step_mm_p50_p90_max'] = pc(step, [50, 90, 100]); G['step_read'] = len(step)
        G['ok']['step'] = bool(step and G['tip_step_mm_p50_p90_max'][1] <= STEP_MM)
    return G
    return G


if __name__ == '__main__':
    Z = np.load(sys.argv[1])
    sdf = None
    if '--sdf' in sys.argv:
        import pickle
        sdf = pickle.load(open(sys.argv[sys.argv.index('--sdf') + 1], 'rb'))
    G = gauge(Z['P'].astype(float), Z['n'], Z['front'].astype(bool), Z['laid'].astype(bool), sdf=sdf)
    print(json.dumps(G, indent=1))
    if '--json' in sys.argv:
        json.dump(G, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)
