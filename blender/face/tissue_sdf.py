"""Step 2 of the face's one source: the soft tissue laid over the skull at its measured depths (numpy only).

The skin is the outside of a union of balls: one ball on every point of the bone (skull, jaw, teeth, eyeballs), its
radius the tissue depth there. The depth field is interpolated (Gaussian weights, sigma SIGMA) from the 27 landmarks
of De Greef et al. 2006 (Forensic Science International 157S: S12-S23), women aged 18 to 29 with a BMI of 20 to 25
(their Table 2a, the same numbers as tools/face-creator/face-structure/scripts/tissue_audit.py). Each landmark is
found on this skull the way the paper places its probe: on the bone's surface at the named place, the depth taken
along the bone's outward normal. The union is then blurred by about 1.5 mm, because skin does not follow the bone's
sharp creases.

Not in this step (they are the next steps, on top of this one): the nose's cartilage (the nose here is the tissue
over the bony opening only), the lips' own shape, the eyelids' opening, the ears, the neck.

    python3 blender/face/tissue_sdf.py SKULL_DIR OUT_DIR [--h 0.8]     SKULL_DIR holds skull_sdf.npz (skull_sdf.py)
"""
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import skull_landmarks as SL
import skull_sdf as SS

SIGMA = 15.0         # EXPERIMENTAL: how far one landmark's depth reaches, mm (the landmarks lie 10 to 30 mm apart)
DEFAULT = (5.5, 0.04)    # PROVISIONAL: the scalp over the vault, mm, and its weight against the landmarks: scalp 5 to 7 mm
LIPS = (12.5, 13.5)  # PROVISIONAL: the lips' depth over the incisors' crowns, upper and lower, mm (cephalometric norms of about 12 to 15; a sourced female table still to find)
SMOOTH = 2.5         # EXPERIMENTAL: how far the skin's blur reaches (sigma, mm): skin and fat bridge the bone's small forms
TEMPORALIS_FILL = 0.85   # EXPERIMENTAL: the temporalis and the temporal fat fill this share of the fossa's depth (a young woman's temple is flat to faintly hollow)
MASSETER = (14.7, 10.1)  # the masseter's thickness at rest, upper and lower, mm: Lee et al. 2020 (Sci Rep 10: 14315, PMC7463001), 15.5 and 11.1 for both sexes less the women's 0.8 and 1.0
LID = 3.0            # PROVISIONAL: the closed eyelid over the cornea, mm (skin, orbicularis and tarsus, about 3 mm)

# De Greef et al. 2006, Table 2a, women 18 to 29, BMI 20 to 25: name, mean, SD, where on this skull
#   front (x, y): the bone's most forward point at that place; side (y, z): its most lateral; under (x, z): its lowest
def anchors(L, J):
    g, n, ss, pr, ek, zy, go, me, pog, idn = (L.get(k, J.get(k)) for k in ('g', 'n', 'ss', 'pr', 'ek', 'zy', 'go', 'me', 'pog', 'id'))
    cx = float(L['cornea'][0]); top = float(L['orbit_centre_y'] + SL.HOWELLS['OBH'] / 2)
    return [
        ('Supraglabella', 4.1, 0.6, 'front', 0.0, g[1] + 12), ('Glabella', 5.1, 0.8, 'front', 0.0, g[1]), ('Nasion', 6.3, 1.2, 'front', 0.0, n[1]),
        ('Mid-philtrum', 9.8, 1.6, 'front', 0.0, (ss[1] + pr[1]) / 2), ('Mental eminence', 9.6, 1.7, 'front', 0.0, pog[1]), ('Beneath chin', 5.6, 1.3, 'under', 0.0, me[2] - 3),
        ('Frontal eminence', 3.9, 0.6, 'front', 25.0, top + 32), ('Supraorbital', 5.4, 1.0, 'front', cx, top + 4), ('Lateral glabella', 5.7, 1.1, 'front', 14.0, g[1] - 3),
        ('Lateral nasal', 3.7, 0.6, 'front', 12.0, 14.0), ('Suborbital', 9.4, 2.1, 'front', cx, float(L['zo'][1]) - 6), ('Inferior malar', 17.9, 2.7, 'front', cx + 5, float(L['zm'][1]) + 2),
        ('Lateral nostril', 9.5, 1.3, 'front', 16.0, float(L['na'][1]) + 8), ('Naso-labial ridge', 9.5, 1.6, 'front', 9.0, -26.0), ('Supra canina', 9.5, 1.9, 'front', 20.0, -27.0),
        ('Sub canina', 10.3, 1.5, 'front', 18.0, idn[1] - 8), ('Mental tubercle ant.', 9.6, 1.6, 'front', 12.0, me[1] + 9), ('Mid lateral orbit', 5.0, 1.1, 'side', ek[1], ek[2] - 2),
        ('Supraglenoid', 9.6, 2.2, 'side', 8.0, 8.0), ('Zygomatic arch', 6.9, 1.5, 'side', zy[1], zy[2]), ('Lateral orbit', 10.0, 1.7, 'front', 47.0, 10.0),
        ('Supra-M2', 26.6, 3.8, 'side', -24.0, 46.0), ('Mid-masseter', 17.2, 3.5, 'side', -25.0, 24.0), ('Occlusal line', 19.4, 2.0, 'side', float(pr[1]) - 10, 46.0),
        ('Sub-M2', 19.0, 3.1, 'side', idn[1] - 6, 46.0), ('Labrale superius', LIPS[0], 1.5, 'front', 0.0, float(pr[1]) - 6.0), ('Labrale inferius', LIPS[1], 1.5, 'front', 0.0, idn[1] + 5.0), ('Gonion', 14.4, 2.6, 'side', go[1] + 3, go[2] - 2), ('Mid mandibular', 11.4, 2.4, 'under', 25.0, 50.0),
    ]


def locate(V, N, how, a, b, tol=1.5):
    if how == 'front':
        m = (np.abs(V[:, 0] - a) < tol) & (np.abs(V[:, 1] - b) < tol); k = np.argmax(np.where(m, V[:, 2], -1e9))
    elif how == 'side':
        m = (np.abs(V[:, 1] - a) < tol) & (np.abs(V[:, 2] - b) < tol) & (V[:, 0] > 0); k = np.argmax(np.where(m, V[:, 0], -1e9))
    else:
        m = (np.abs(V[:, 0] - a) < tol) & (np.abs(V[:, 2] - b) < 4 * tol); k = np.argmin(np.where(m, V[:, 1], 1e9))
    return (int(k) if m.any() else None)


def eyeballs(L, r=12.1, n=40):
    c = np.array([L['cornea'][0], L['cornea'][1], L['cornea'][2] - r - SS.EYE['bulge']])
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 2 * n, endpoint=False), np.linspace(0.05, np.pi - 0.05, n))
    D = np.stack([np.sin(v) * np.cos(u), np.cos(v), np.sin(v) * np.sin(u)], -1).reshape(-1, 3)
    P = c + r * D; P = P[D[:, 2] > -0.2]      # (the front of the ball: the back is buried in the orbit's fat)
    return np.r_[P, P * [-1, 1, 1]], c


def depth_field(Q, A, apex):
    """the tissue depth at the points Q, from the anchors A = [(point, depth)] (mirrored), Gaussian weights"""
    P = np.array([a[0] for a in A]); d = np.array([a[1] for a in A]); P = np.r_[P, P * [-1, 1, 1]]; d = np.r_[d, d]
    W = np.exp(-((Q[:, None, :] - P[None]) ** 2).sum(-1) / (2 * SIGMA ** 2)); w0, t0 = DEFAULT[1], DEFAULT[0]
    T = (W @ d + w0 * t0) / (W.sum(1) + w0)
    # the closed lid over the eye: thin, falling off with distance from the cornea's apex
    for s in (1, -1):
        dd = np.linalg.norm(Q - apex * [s, 1, 1], axis=1); k = np.exp(-dd ** 2 / (2 * 7.0 ** 2)); T = T * (1 - k) + LID * k
    return T


def muscles(L, J, Vm):
    """surface points of the muscles that shape the face, each with its thickness: the temporalis (with the temporal
    fat) filling the fossa, the masseter from the cheek's arch to the jaw's angle"""
    C = np.array(SL.VAULT_C); _, _, vf = SL.vault(L, nu=8, nv=6); rad = vf['rad']
    # temporalis: the vault's own outline less what the fossa leaves unfilled
    u, v = np.meshgrid(np.linspace(-0.2, 1.3, 160), np.linspace(0.6, 2.4, 140)); D = np.stack([np.sin(v) * np.cos(u), np.cos(v), np.sin(v) * np.sin(u)], -1).reshape(-1, 3)
    P0 = C + D * rad(D)[:, None]; dep = SS.temporal_depth(P0, C); m = dep > 0.3
    Pt = C + D[m] * (rad(D[m]) - (1 - TEMPORALIS_FILL) * dep[m])[:, None]; tt = TEMPORALIS_FILL * dep[m]
    # masseter: its outer face from just under the arch (upper thickness) to the jaw's lower border (lower thickness)
    go, me = J['go'], J['me']; out = []; th = []
    for a in np.linspace(0, 1, 26):      # front (a 0) to back (a 1)
        top = np.array([0.0, -6.0 + 2.0 * a, 50.0 - 36.0 * a]); bz = 50.0 - 36.0 * a      # (the front border from the cheekbone's lower edge behind zygomaxillare, PROVISIONAL)
        by = go[1] + (bz - go[2]) / (me[2] - go[2]) * (me[1] - go[1]) + 4.0
        for b in np.linspace(0, 1, 22):
            y = top[1] * (1 - b) + by * b; z = top[2] * (1 - b) + bz * b; t_ = MASSETER[0] * (1 - b) + MASSETER[1] * b
            near = Vm[(np.abs(Vm[:, 1] - y) < 2.0) & (np.abs(Vm[:, 2] - z) < 2.0)]
            xin = float(near[:, 0].max()) if len(near) else 58.0 - MASSETER[0]
            if b < 0.25 and not len(near): xin = 61.7 - t_      # (under the arch: the muscle's face flush with the arch, ZYB)
            out.append([xin + t_, y, z]); th.append(t_)
    return np.array(Pt), tt, np.array(out), np.array(th)


def subsample(V, step):
    key = np.floor(V / step).astype(np.int64); _, i = np.unique(key, axis=0, return_index=True); return np.sort(i)


def build(d, h=0.8):
    t0 = time.time(); L, _ = SL.landmarks(); J = SS.mandible_landmarks(L)
    V, Q, Vm, Qm, Vt, Qt = (d[k] for k in ('V', 'Q', 'Vm', 'Qm', 'Vt', 'Qt'))
    N = SS.normals(V, Q); Nm = SS.normals(Vm, Qm); Nt = SS.normals(Vt, Qt)
    E, ec = eyeballs(L)
    B = np.r_[V, Vm, Vt]; BN = np.r_[N, Nm, Nt]
    rows = []; A = []
    for name, mu, sd, how, a, b in anchors(L, J):
        k = locate(B, BN, how, a, b)
        if k is None:
            k = locate(B, BN, how, a, b, tol=3.0)
        rows.append(dict(name=name, mean=mu, sd=sd, at=B[k].round(1).tolist() if k is not None else None, normal=BN[k].round(3).tolist() if k is not None else None))
        if k is not None: A.append((B[k], mu))
    apex = np.array(L['cornea'], float)
    Pt, tt, Pm, tm = muscles(L, J, Vm)
    S = np.r_[B, E]; keep = subsample(S, 1.4); S = S[keep]
    T = depth_field(S, A, apex)
    # over a muscle the tissue left is the measured depth less the muscle (never under 3 mm of skin and fat)
    Tt = np.maximum(depth_field(Pt, A, apex) - tt, 3.0); Tm = np.maximum(depth_field(Pm, A, apex) - tm, 3.0)
    S = np.r_[S, Pt, Pt * [-1, 1, 1], Pm, Pm * [-1, 1, 1]]; T = np.r_[T, Tt, Tt, Tm, Tm]
    lo = S.min(0) - 32; hi = S.max(0) + 32; G = SS.Grid(lo, hi, h)
    F = np.full(tuple(G.n), 1e3, np.float32)
    for lo_t in np.arange(0, 32, 2.0):      # (balls of like size together, so each splat call is one size)
        m = (T >= lo_t) & (T < lo_t + 2.0)
        if m.any(): G.splat(F, S[m], T[m], 4.0)
    F = np.clip(F, -4.0, 4.0); F = SS.smooth3(F, max(2, int(round(2 * (SMOOTH / h) ** 2))))      # (clipped to the band the balls wrote, then blurred)
    Vs, Qs = SS.surface_nets(F, G.lo, G.h)
    Vs, Qs = outer_shell(Vs, Qs)
    return dict(Vs=Vs, Qs=Qs, rows=rows, seconds=round(time.time() - t0, 1), G=G, F=F, T=T, S=S)


def outer_shell(V, Q):
    """the largest connected piece of the surface (the skin; small pieces are cavities left inside)"""
    n = len(V); parent = np.arange(n)
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    E = np.r_[Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]]]
    # union by label propagation (vectorised): repeat min-label over edges until stable
    lab = np.arange(n)
    for _ in range(400):
        a, b = lab[E[:, 0]], lab[E[:, 1]]; m = np.minimum(a, b)
        new = lab.copy(); np.minimum.at(new, E[:, 0], m); np.minimum.at(new, E[:, 1], m); new = new[new]
        if (new == lab).all(): break
        lab = new
    big = np.bincount(lab).argmax(); keepv = lab == big; idx = -np.ones(n, np.int64); idx[keepv] = np.arange(keepv.sum())
    Qk = Q[keepv[Q].all(1)]; return V[keepv], idx[Qk]


def gauge(res):
    """the built depth at each landmark: along the bone's normal from the bone point to where the skin field turns positive"""
    G, F = res['G'], res['F']; out = []
    def f_at(P):
        i = np.clip(np.round((P - G.lo) / G.h).astype(int), 0, G.n - 1); return F[i[:, 0], i[:, 1], i[:, 2]]
    for r in res['rows']:
        if r['at'] is None: out.append((r['name'], r['mean'], r['sd'], None, 'NOT FOUND')); continue
        p = np.array(r['at']); n = np.array(r['normal']); ts = np.arange(0, 45, 0.2); v = f_at(p + ts[:, None] * n)
        hit = np.nonzero(v > 0)[0]; dep = float(ts[hit[0]]) if len(hit) else None
        flag = 'OK' if dep is not None and abs(dep - r['mean']) <= r['sd'] else ('TOO THIN' if dep is not None and dep < r['mean'] else 'TOO THICK')
        out.append((r['name'], r['mean'], r['sd'], dep, flag))
    return out


def main(skull_dir, out, h=0.8):
    os.makedirs(out, exist_ok=True); d = np.load(os.path.join(skull_dir, 'skull_sdf.npz'))
    res = build(d, h); g = gauge(res)
    np.savez_compressed(os.path.join(out, 'skin.npz'), Vs=res['Vs'], Qs=res['Qs'])
    for row in g: print('%-22s De Greef %5.1f +- %3.1f   built %5s   %s' % (row[0], row[1], row[2], '%.1f' % row[3] if row[3] is not None else '-', row[4]))
    json.dump(dict(seconds=res['seconds'], gauge=g, anchors=res['rows']), open(os.path.join(out, 'tissue_report.json'), 'w'), indent=1)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    parts = [(res['Vs'], res['Qs'], 0.85)]
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.4))
    for ax, (name, az, el) in zip(axs, (('front', 0, 0), ('three quarter', 35, 0), ('profile', 90, 0))):
        ax.imshow(SS.clay(parts, az, el, size=420, width=260, at=(0, 15, 5)), cmap='gray', vmin=0, vmax=1); ax.set_title('TEST (local preview): tissue, ' + name); ax.axis('off')
    fig.tight_layout(); fig.savefig(os.path.join(out, 'preview.png'), dpi=60); plt.close(fig)
    print('seconds', res['seconds'])
    return res


if __name__ == '__main__':
    h = float(sys.argv[sys.argv.index('--h') + 1]) if '--h' in sys.argv else 0.8
    main(sys.argv[1], sys.argv[2], h)
