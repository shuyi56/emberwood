"""Blink strain gauge: how much a blink stretches, squashes and shears each lid's stiff plate, pose by pose.

    node tools/solvers/face/eye_generative.mjs --blink 8 FRAMES.json      # the poses (open to shut)
    python3 tools/gauges/face/blink_strain.py FRAMES.json OUT.png [--json OUT.json] [--rest REST.json]

One stage, a second to run (nothing to cache: the poses are the cache). Each lid's plate comes as a grid of its own
material points (station along the edge, row up the lid), the same points in every pose, so strain is read the way
the cloth gauges read it (contours.py, rq_flow.py): each triangle's deformation against its shape in the open eye,
the first fundamental form compared, as the two principal stretches (1 is unstrained) and the shear between the
grid's two directions. A plate lying on a ball can move without strain only by turning about the ball's centre, so
the gauge also fits that turn and reports what is left over (mm): the part of the motion that has to strain.

Read it by: stretch or squash over 3 % is red, as on cloth; the tarsal plate is dense fibrous tissue and the lid's
edge does not visibly lengthen in a blink. Beside the plates: the edge's length, the straight soft part from the
inner corner to where the lid meets the ball (its length should not change: every tangent from one point to a ball
is the same length), and the gaps at the puncta.
"""
import json, sys
import numpy as np

RED = 0.03      # strain shown as fully red, as contours.py


def tris(G):
    nv, ns = G.shape[:2]; i = np.arange(nv * ns).reshape(nv, ns); a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    return np.r_[np.c_[a, b, c], np.c_[a, c, d]]


def stretches(P0, P1, T):
    """principal stretches and grid shear (degrees) per triangle, P0 the rest"""
    def frame(P):
        e1, e2 = P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]; return np.einsum('ij,ij->i', e1, e1), np.einsum('ij,ij->i', e1, e2), np.einsum('ij,ij->i', e2, e2)
    a0, b0, c0 = frame(P0); a1, b1, c1 = frame(P1); out = np.zeros((len(T), 2))
    for k in range(len(T)):      # (C = F^T F in the rest triangle's own axes: G0^-1/2 G1 G0^-1/2)
        G0 = np.array([[a0[k], b0[k]], [b0[k], c0[k]]]); G1 = np.array([[a1[k], b1[k]], [b1[k], c1[k]]]); L = np.linalg.cholesky(G0); Li = np.linalg.inv(L); out[k] = np.sqrt(np.maximum(np.linalg.eigvalsh(Li @ G1 @ Li.T), 0))
    return out


def turn_left_over(P0, P1):
    """the best turn about the ball's centre taking P0 to P1, and the rms of what it leaves (mm)"""
    U, _, Vt = np.linalg.svd(P0.T @ P1); R = (U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt).T; res = P1 - P0 @ R.T
    return float(np.sqrt((res ** 2).sum(1).mean())), float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def main(a):
    js = a[a.index('--json') + 1] if '--json' in a else None; frames = json.load(open(a[0])); out = a[1]; rep = []; maps = []
    R0 = json.load(open(a[a.index('--rest') + 1])) if '--rest' in a else frames[0]      # (--rest REST.json: strain against the plates' unloaded shape, blink_elastic rest=1, not against the open eye)
    rest = {nm: np.array(R0['lids'][nm]['grid'], float) for nm in ('upper', 'lower')}
    for f in frames:
        row = dict(b=f['b'], gap_upper_punctum=f['numbers']['gapAtUpperPunctum'], gap_lower_punctum=f['numbers']['gapAtLowerPunctum'], meet_angle=f['numbers']['meetAngleSeen']); m = {}
        for nm in ('upper', 'lower'):
            G = np.array(f['lids'][nm]['grid'], float); T = tris(G); P0, P1 = rest[nm].reshape(-1, 3), G.reshape(-1, 3); st = stretches(P0, P1, T)
            du0, du1 = np.diff(rest[nm], axis=1), np.diff(G, axis=1); dv0, dv1 = np.diff(rest[nm], axis=0), np.diff(G, axis=0)
            ang = lambda A, B: np.degrees(np.arccos(np.clip(np.einsum('ijk,ijk->ij', A, B) / np.linalg.norm(A, axis=2) / np.linalg.norm(B, axis=2), -1, 1)))
            sh = np.abs(ang(du1[:-1], dv1[:, :-1]) - ang(du0[:-1], dv0[:, :-1])); res, turn = turn_left_over(P0, P1)
            A = np.array(f['corner']); soft = float(np.linalg.norm(np.array(f['lids'][nm]['touch']) - A)); e0 = frames[0]['lids'][nm]['edgeLength']
            row[nm] = dict(stretch_max=float(st.max()), stretch_p95=float(np.percentile(st[:, 1], 95)), squash_min=float(st.min()), squash_p5=float(np.percentile(st[:, 0], 5)),
                           red_share=float((np.abs(st - 1).max(1) > RED).mean()), shear_max_deg=float(sh.max()), edge_length=f['lids'][nm]['edgeLength'], edge_change_pct=100 * (f['lids'][nm]['edgeLength'] / e0 - 1),
                           edge_row_stretch=[float(x) for x in (np.linalg.norm(du1[0], axis=1) / np.linalg.norm(du0[0], axis=1))[[0, len(du0[0]) // 2, -1]]], top_row_stretch_mean=float((np.linalg.norm(du1[-1], axis=1) / np.linalg.norm(du0[-1], axis=1)).mean()),
                           soft_part_length=soft, turn_deg=turn, left_over_mm=res, off_ball_mm=float(np.abs(np.linalg.norm(P1, axis=1) - f['r']).max()))
            m[nm] = (G, T, np.abs(st - 1).max(1) * np.sign((st - 1)[np.arange(len(st)), np.abs(st - 1).argmax(1)]))
        rep.append(row); maps.append(m)
    print('share shut | lid   | stretch max (p95) | squash min (p5) | over 3 %% | shear | edge mm (change) | soft part mm | turn deg, left over mm | punctum gap')
    for r_ in rep:
        for nm in ('upper', 'lower'):
            q = r_[nm]; print('   %.2f    | %-5s |  %.3f (%.3f)    |  %.3f (%.3f)  |  %3.0f %%  | %4.1f  | %5.2f (%+5.1f %%)  |    %.2f     |   %5.1f, %.2f          | %.2f' % (r_['b'], nm, q['stretch_max'], q['stretch_p95'], q['squash_min'], q['squash_p5'], 100 * q['red_share'], q['shear_max_deg'], q['edge_length'], q['edge_change_pct'], q['soft_part_length'], q['turn_deg'], q['left_over_mm'], r_['gap_%s_punctum' % nm]))
    if js: json.dump(rep, open(js, 'w'), indent=1)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    pick = sorted(set(np.linspace(0, len(frames) - 1, min(5, len(frames))).round().astype(int))); fig = plt.figure(figsize=(3.4 * len(pick), 6.4), dpi=110)
    for k, i in enumerate(pick):
        ax = fig.add_subplot(2, len(pick), k + 1); f = frames[i]; th = np.linspace(0, 2 * np.pi, 200); ax.plot(f['r'] * np.cos(th), f['r'] * np.sin(th), color='0.8', lw=1)
        for nm in ('upper', 'lower'):
            G, T, s = maps[i][nm]; P = G.reshape(-1, 3); pc = PolyCollection(P[T][:, :, :2], array=s, cmap='coolwarm', clim=(-RED, RED), edgecolors='none'); ax.add_collection(pc)
            L = np.array(f['lids'][nm]['line']); ax.plot(L[:, 0], L[:, 1], 'k-', lw=1.2)
        ax.plot(*np.array(f['corner'])[:2], 'ko', ms=3); ax.set_aspect('equal'); ax.set_xlim(17, -15); ax.set_ylim(-13, 16); ax.set_title('%d %% shut' % round(100 * f['b']), fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    cax = fig.add_axes([0.92, 0.56, 0.012, 0.32]); fig.colorbar(pc, cax=cax, label='strain (red stretched, blue squashed; full colour at 3 %)')
    b = [r_['b'] * 100 for r_ in rep]; ax = fig.add_subplot(2, 3, 4)
    for nm, c_ in (('upper', 'C3'), ('lower', 'C0')): ax.plot(b, [100 * (r_[nm]['stretch_max'] - 1) for r_ in rep], c_ + '-', label=nm + ' most stretched'); ax.plot(b, [100 * (r_[nm]['squash_min'] - 1) for r_ in rep], c_ + '--', label=nm + ' most squashed')
    ax.axhspan(-3, 3, color='0.9'); ax.set_xlabel('% shut'); ax.set_ylabel('strain in the plate, %'); ax.legend(fontsize=7); ax.set_title('plate strain against the open eye', fontsize=10)
    ax = fig.add_subplot(2, 3, 5)
    for nm, c_ in (('upper', 'C3'), ('lower', 'C0')): ax.plot(b, [r_[nm]['edge_length'] for r_ in rep], c_ + '-', label=nm + ' edge on the ball'); ax.plot(b, [r_[nm]['soft_part_length'] for r_ in rep], c_ + ':', label=nm + ' soft part, corner to ball')
    ax.set_xlabel('% shut'); ax.set_ylabel('mm'); ax.legend(fontsize=7); ax.set_title('lengths', fontsize=10)
    ax = fig.add_subplot(2, 3, 6)
    for nm, c_ in (('upper', 'C3'), ('lower', 'C0')): ax.plot(b, [r_['gap_%s_punctum' % nm] for r_ in rep], c_ + '-', label=nm + ' gap at the tear duct'); ax.plot(b, [r_[nm]['left_over_mm'] for r_ in rep], c_ + '--', label=nm + ' motion a pure turn cannot make')
    ax.set_xlabel('% shut'); ax.set_ylabel('mm'); ax.legend(fontsize=7); ax.set_title('tear duct gaps; strain-free turn left over', fontsize=10)
    fig.subplots_adjust(left=0.04, right=0.9, top=0.95, bottom=0.08, wspace=0.25); fig.savefig(out); print('map', out)


if __name__ == '__main__':
    main(sys.argv[1:])
