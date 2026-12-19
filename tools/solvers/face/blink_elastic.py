"""A blink with the lids' plates deformed by the forces on them: an elastic shell solve. EXPERIMENTAL.

    python3 tools/solvers/face/blink_elastic.py TURN.json OUT.json [steps=8] [drop=1.0] [quick=1] [cache=DIR]
    python3 tools/gauges/face/blink_strain.py OUT.json OUT.png

TURN.json is blink_turn.py's poses (its first pose, the open eye, is the rest shape; its later poses only seed the
solve). OUT.json has the same shape, so the strain gauge reads it unchanged.

Why: a rigid turn about the ball's centre moves each plate without strain, but it cannot do the two things a blink
asks for at once. The soft inner band must keep its length while the plate's inner end leaves its tangent circle, and
at shut the two lid margins must lie on each other along the whole line, not only at the middle (rigid misfit: 1.4 mm
open and 0.44 mm overlapped). Here the plates are elastic and take up that misfit as strain, where the forces put it.

The model, each value with its source or tag:
- Each lid's tarsal plate is the gauge's grid (9 rows by 41 stations; 10 mm tall upper, 4 mm lower), a spring shell:
  struts along the edge, up the lid and on both diagonals for stretch and shear, and struts over two cells for bending.
  Stretch stiffness E*h: E 1.73 MPa, the tarsus's elastic modulus (Flinders, "The biomechanics of eyelid tarsus
  tissue", 10 samples, 1.73 +- 0.61 MPa; another study found 6.3 MPa, BMC Ophthalmology 2019), h 1 mm (MEASURED, the
  tarsus's thickness). Bending E*h^3/12 (thin plate).
- The plate slides on the ball without friction (the tear film) and stays on it (the orbicularis presses it there).
- The outer end of the margin hangs on the lateral canthal tendon ("the lateral fissure contacts the ocular globe",
  Turvey and Golden 2012), a spring, not a pin: the lateral canthus moves 1.6 mm on average (up to 4.7) in profile as
  the eye turns (Arch Facial Plast Surg 2003, PMID 12878878). Stiffness E*A/L with the tarsus's modulus, A 3 mm^2 and
  L 7 mm (INFERRED: no measured stiffness found). A pin made 36 % of the upper plate and 23 % of the lower strain
  over 3 % at shut.
- The inner end hangs on the soft band to the inner corner, a tension-only spring of rest length t (the tangent
  length): pushed, it goes slack and Horner's muscle takes it up (Shinohara 2001). Its
  stiffness is the tarsus's toe modulus, 0.14 MPa (Flinders), over 1 mm^2 and length t: INFERRED (the band is the
  canaliculi and the medial canthal tendon, for which no modulus was found; clinically it gives about 2 mm under a
  lateral pull, Aesthetic Plast Surg 2021).
- The drive: the upper margin's middle is brought down to the lower's (the orbicularis); the lower margin's middle
  drops `drop` mm as the upper reaches it (Doane 1980). At shut the margins are tied to each other station by station
  at the same height across, both free to move; before that they may not cross.
The constraints are stiff penalties (100 times the plate's stretch stiffness).

Stages: one per pose, cached on disk keyed on the rest shape, the settings, this file and the pose before it. quick=1
solves the open, half and shut poses only.
"""
import hashlib, json, os, sys, time
import numpy as np
from scipy.optimize import minimize

E_TARSUS, H_TARSUS, E_SOFT, A_SOFT, STIFF = 1.73, 1.0, 0.14, 1.0, 100.0
A_LCT, L_LCT = 3.0, 7.0      # (the lateral canthal tendon's section, mm^2, and length, mm: INFERRED)


def struts(nv, ns):
    i = np.arange(nv * ns).reshape(nv, ns); S, B = [], []
    S += [np.c_[i[:, :-1].ravel(), i[:, 1:].ravel()], np.c_[i[:-1].ravel(), i[1:].ravel()], np.c_[i[:-1, :-1].ravel(), i[1:, 1:].ravel()], np.c_[i[:-1, 1:].ravel(), i[1:, :-1].ravel()]]
    B += [np.c_[i[:, :-2].ravel(), i[:, 2:].ravel()], np.c_[i[:-2].ravel(), i[2:].ravel()]]
    return np.concatenate(S), np.concatenate(B)


class Lid:
    def __init__(s, G0):
        s.nv, s.ns = G0.shape[:2]; s.P0 = G0.reshape(-1, 3).copy(); s.S, s.B = struts(s.nv, s.ns)
        s.l0S = np.linalg.norm(s.P0[s.S[:, 0]] - s.P0[s.S[:, 1]], axis=1); s.l0B = np.linalg.norm(s.P0[s.B[:, 0]] - s.P0[s.B[:, 1]], axis=1)
        du = np.median(np.linalg.norm(np.diff(G0, axis=1), axis=2)); dv = np.median(np.linalg.norm(np.diff(G0, axis=0), axis=2))
        s.kS = E_TARSUS * H_TARSUS      # (lumped: a strut per cell edge carries E*h, N/mm)
        s.kB = E_TARSUS * H_TARSUS ** 3 / 12 / (du * dv)      # (thin plate bending, lumped onto the strut over two cells)
        s.margin = np.arange(s.ns); s.inner, s.outer, s.mid = 0, s.ns - 1, s.ns // 2


def springs(P, I, l0, k, g):
    d = P[I[:, 0]] - P[I[:, 1]]; l = np.linalg.norm(d, axis=1); f = k * (l - l0) / l0; e = 0.5 * float((k * (l - l0) ** 2 / l0).sum())
    gd = (f / l)[:, None] * d; np.add.at(g, I[:, 0], gd); np.add.at(g, I[:, 1], -gd); return e


def solve_pose(lids, X0, r, A, t, targets, tie, pairs, outer0):
    """one pose: minimise the plates' elastic energy under the constraints; X0 is the start (both lids' points)"""
    n = [lid.nv * lid.ns for lid in lids]; off = [0, n[0]]; kc = STIFF * E_TARSUS * H_TARSUS; ksoft = E_SOFT * A_SOFT / t; klct = E_TARSUS * A_LCT / L_LCT

    def fg(x):
        X = x.reshape(-1, 3); g = np.zeros_like(X); e = 0.0
        for li, lid in enumerate(lids):
            P = X[off[li]:off[li] + n[li]]; gp = g[off[li]:off[li] + n[li]]
            e += springs(P, lid.S, lid.l0S, lid.kS, gp) + springs(P, lid.B, lid.l0B, lid.kB, gp)
            rr = np.linalg.norm(P, axis=1); e += kc * float(((rr - r) ** 2).sum()); gp += (2 * kc * (rr - r) / rr)[:, None] * P      # (on the ball)
            d = P[lid.outer] - outer0[li]; e += 0.5 * klct * float(d @ d); gp[lid.outer] += klct * d      # (outer corner on the lateral canthal tendon, a spring, not a pin)
            d = P[lid.inner] - A; L = np.linalg.norm(d); ex = max(L - t, 0.0); e += 0.5 * ksoft * ex ** 2; gp[lid.inner] += ksoft * ex * d / L      # (the soft band pulls only when stretched: a tendon goes slack when pushed, and Horner's muscle takes up the slack)
            dy = P[lid.mid, 1] - targets[li]; e += kc * dy * dy; gp[lid.mid, 1] += 2 * kc * dy      # (the drive)
        U, Lw = X[:n[0]], X[off[1]:]
        for i0, w, il in pairs:      # (margins: at shut each lower station lies on the upper margin at the same x, free to slide along it; before shut they may not cross)
            d = (1 - w) * U[i0] + w * U[i0 + 1] - Lw[il]
            if tie: e += kc * float(d @ d); g[i0] += 2 * kc * (1 - w) * d; g[i0 + 1] += 2 * kc * w * d; g[off[1] + il] -= 2 * kc * d
            elif d[1] < 0: e += kc * d[1] ** 2; g[i0, 1] += 2 * kc * (1 - w) * d[1]; g[i0 + 1, 1] += 2 * kc * w * d[1]; g[off[1] + il, 1] -= 2 * kc * d[1]
        return e, g.ravel()
    res = minimize(fg, X0.ravel(), jac=True, method='L-BFGS-B', options=dict(maxiter=20000, maxcor=30, ftol=1e-14, gtol=1e-9))
    return res.x.reshape(-1, 3), res


def pair_margins(U, Lw, ns):
    """each lower margin station paired with the point of the upper margin straight across it (same x), inside the
    shared span: (upper station, weight toward the next, lower station)"""
    xu = U[:ns, 0]; out = []
    for il in range(ns):
        x = Lw[il, 0]
        for i0 in range(ns - 1):
            a_, b_ = xu[i0], xu[i0 + 1]
            if min(a_, b_) <= x <= max(a_, b_) and abs(b_ - a_) > 1e-9: out.append((i0, float((x - a_) / (b_ - a_)), il)); break
    return out


def main(a):
    kv = dict(x.split('=', 1) for x in a[2:] if '=' in x); steps = int(kv.get('steps', 8)); drop = float(kv.get('drop', 1.0)); quick = kv.get('quick', '0') == '1'
    turn = json.load(open(a[0])); f0 = turn[0]; r = f0['r']; A = np.array(f0['corner']); t = float(np.sqrt(A @ A - r * r))
    G0 = {nm: np.array(f0['lids'][nm]['grid'], float) for nm in ('upper', 'lower')}; lids = [Lid(G0['upper']), Lid(G0['lower'])]; ns = lids[0].ns
    outer0 = [G0['upper'][0, -1], G0['lower'][0, -1]]; mu, ml = G0['upper'][0, ns // 2, 1], G0['lower'][0, ns // 2, 1]
    cache = kv.get('cache', os.path.join(os.path.dirname(os.path.abspath(a[1])), 'cache_elastic')); os.makedirs(cache, exist_ok=True)
    code = hashlib.sha1(open(__file__, 'rb').read()).hexdigest()[:10]; key = hashlib.sha1(json.dumps([G0['upper'].tolist(), G0['lower'].tolist(), r, A.tolist(), drop, code]).encode()).hexdigest()[:12]
    bs = [0.0, 0.5, 1.0] if quick else [i / steps for i in range(steps + 1)]; X = np.r_[lids[0].P0, lids[1].P0]; out = []; T = {}
    for b in bs:
        lo_t = ml - drop * max(0.0, (b - 0.75) / 0.25); up_t = mu + (ml - drop - mu) * b; tie = b >= 1.0 - 1e-9
        seed = min(turn, key=lambda f: abs(f['b'] - b)); Xs = np.r_[np.array(seed['lids']['upper']['grid']).reshape(-1, 3), X[lids[0].nv * ns:]] if b > 0 else X
        key = hashlib.sha1((key + '%.4f' % b).encode()).hexdigest()[:12]; f = os.path.join(cache, 'pose_%s.npz' % key); t0 = time.time()
        if os.path.exists(f): X = np.load(f)['X']; hit = True
        else:
            X = Xs.copy()
            for it in range(4):      # (re-pair the margins after each solve)
                pairs = pair_margins(X[:lids[0].nv * ns], X[lids[0].nv * ns:], ns) if (tie or b >= 0.75) else []
                X, res = solve_pose(lids, X, r, A, t, [up_t, lo_t], tie, pairs, outer0)
                if not pairs: break
            np.savez_compressed(f, X=X); hit = False
        T['pose %.2f' % b] = (round(time.time() - t0, 2), 'cached' if hit else 'run')
        fr = dict(b=b, r=r, corner=A.tolist(), numbers=dict(f0['numbers']), lids={})
        for li, nm in enumerate(('upper', 'lower')):
            G = X[li * lids[0].nv * ns:(li + 1) * lids[0].nv * ns].reshape(G0[nm].shape); Tn = G[0, 0]; soft = Tn - A
            fr['lids'][nm] = dict(grid=G.tolist(), edgeLength=float(np.linalg.norm(np.diff(G[0], axis=0), axis=1).sum()), line=np.r_[[A + soft * s_ for s_ in np.linspace(0, 1, 13)], G[0]].tolist(), touch=Tn.tolist(),
                                  direction=(soft / np.linalg.norm(soft)).tolist(), band_length=float(np.linalg.norm(soft)), band_strain_pct=float(100 * (np.linalg.norm(soft) / t - 1)), outer_end_moved=float(np.linalg.norm(G[0, -1] - G0[nm][0, -1])))
            fr['numbers']['gapAt%sPunctum' % nm.capitalize()] = float(max(np.linalg.norm(A + soft / np.linalg.norm(soft) * (6.0 if nm == 'upper' else 6.5)) - r, 0.0))
        a_, b_ = (np.array(fr['lids'][k]['direction']) for k in ('upper', 'lower')); fr['numbers']['meetAngleSeen'] = float(np.degrees(np.arccos(np.clip(a_[:2] @ b_[:2] / np.linalg.norm(a_[:2]) / np.linalg.norm(b_[:2]), -1, 1))))
        U, Lw = np.array(fr['lids']['upper']['grid'])[0], np.array(fr['lids']['lower']['grid'])[0]; pr = pair_margins(U, Lw, ns); gap = np.array([(1 - w) * U[i] + w * U[i + 1] - Lw[j] for i, w, j in pr])
        fr['numbers'].update(margin_gap_max=float(np.linalg.norm(gap, axis=1).max()) if len(gap) else None, edges_apart_mid=float(U[ns // 2, 1] - Lw[ns // 2, 1]))
        print('%3d %% shut: margins %.2f mm apart at the middle, widest gap along the line %.2f mm; soft band upper %+.1f %%, lower %+.1f %%; outer ends moved %.2f / %.2f mm' % (
            100 * b, fr['numbers']['edges_apart_mid'], fr['numbers']['margin_gap_max'] or -1, fr['lids']['upper']['band_strain_pct'], fr['lids']['lower']['band_strain_pct'], fr['lids']['upper']['outer_end_moved'], fr['lids']['lower']['outer_end_moved']))
        out.append(fr)
    json.dump(out, open(a[1], 'w')); print('stages (seconds):', T)


if __name__ == '__main__':
    main(sys.argv[1:])
