"""The local fabric solver tuned to the woven embedding (EXPERIMENTAL; John, 2026-12-19: "Use our local for now",
"Tune it for our new embedding of cloth").

blender/shared/fabric.py starts every sheet as an isotropic net of ties: every edge keeps its flat (ARAP) length, a
tie across each edge resists bending as the angle squared, and nothing knows the grain, the bias, the seam's two
lengths, which way a roll turns or the layer beneath. The bodice re-diagnosis (the diagnosis doc and PR #153) found
each of those to be the cause of a failure. Here the same solver (XPBD in small steps, Gauss-Seidel, a body with
Coulomb friction, compliance divided by the step squared so stiffness belongs to the cloth) starts from the embedding
instead:

  1. Rest shape from the net. Each piece is flattened as a Chebyshev net (codesign_net.net_flatten: warp and weft keep
     their length, only the angle between them changes), with the warp along flat x on the piece's grain (the
     repattern's: centre front and back on the straight grain). That flat cut is the rest state.
  2. Woven triangles, not ties (Mueller, Chentanez, Kim and Macklin 2014, "Strain Based Dynamics"): per triangle,
     F = [x1-x0, x2-x0] Dinv in the grain frame; warp stretch |f1| - 1, weft stretch |f2| - 1 and normalised shear
     f1.f2 / |f1||f2| (the sine of the shear angle: asin's gradient, 1 / cos, threw sliver triangles near 90 deg), each
     with its own compliance 1 / (stiffness x area) from the material table; past the material's shear lock a
     one-sided lock constraint (|sin shear| - sin lock >= 0) with the weft thread's own stiffness (the
     jammed weave: stiffness rises sharply past the locking angle and the cloth wrinkles, Allaoui et al. 2011).
  3. Bending as signed hinges (Bridson, Marino and Fedkiw 2003) with the discrete-shell weight 3|e|^2 / (A1 + A2)
     (Grinspun et al. 2003), its rigidity by the bend's direction against the grain (B_warp sin^2 + B_weft cos^2 of
     the edge's angle to the warp: INFERRED, the cos^2 interpolation of a polar bending diagram, Cooper 1960). A roll
     line's hinges carry a signed rest angle: the stored side (the blink thread: distance-built bending cannot tell
     curl up from curl down, so only the start picks the side, and a flattened start flips).
  4. Seams sewn by share of length, not by index: each point of one edge is held to the point at the same share of
     the other edge's length, so the longer edge's surplus is eased evenly along the whole seam (the seam-pair and ease
     rule; never collected at one end, never one side held still).
  5. Layers: each layer is its own sheet on its own offset surface, the one beneath it a one-sided floor along its
     normal (the fat-as-floor idea: the layer under a fold controls its side); the layers slide freely along each
     other and are joined only where they are sewn.

The heavy loop is Rust (woven_rs/, pyo3; John's rule: start in Rust); woven_ref.py is the numpy reference it is
checked against step for step on small sheets (tools/solvers/tests/test_woven.py). The bench that tunes and measures
it on the habit bodice's pieces is woven_bench.py.

Units: SI (metres, kilograms, seconds, newtons), as the repattern's shell.
"""
import math

import numpy as np

# ------------------------------------------------------------------ materials
# Per material: K_warp, K_weft (N/m, membrane tensile stiffness), G (N/m, in-plane shear), B_warp, B_weft (N m, bending
# rigidity per unit width), rho (kg/m^2), t (m), lock (deg, shear locking angle), friction against the layer beneath.
# Each value carries its flag: MEASURED (with its source), INFERRED (derived, the reasoning given) or GUESSED.
MATERIALS = {
    'wool': dict(
        K_warp=49.0 / 0.00325, K_weft=49.0 / 0.010, G=18.5, B_warp=6.15e-6, B_weft=4.23e-6, rho=0.138, t=0.473e-3,
        lock=40.0, friction=0.5,
        flags=dict(
            K='INFERRED: secant at the FAST low load (5 gf/cm = 49 N/m): warp extension 0.325 %, weft 1.0 % '
              '(MEASURED, Kocic et al. 2008, AUTEX Res. J. 8(3), FAST on a 138 g/m2 untreated wool), taken as linear',
            G='MEASURED via the FAST formula G = 123 / EB5, EB5 6.65 % (Kocic et al. 2008)',
            B='MEASURED, FAST bending rigidity warp 6.15, weft 4.23 uN m (Kocic et al. 2008)',
            rho='MEASURED, 138 g/m2 (Kocic et al. 2008)', t='MEASURED, T2 0.473 mm (Kocic et al. 2008)',
            lock='GUESSED (no measured value for apparel wool found; woven reinforcements lock near 40-60 deg in '
                 'picture-frame tests; codesign_net.py and fishnet.py use 40)',
            friction='INFERRED: fabric-on-fabric kinetic friction 0.5 to 0.7 (MEASURED on bandages, Chassagne et al. '
                     '2020, AUTEX Res. J. 20(2)); the low end, also fabric.py\'s default')),
    'silk lining': dict(
        K_warp=49.0 / 0.00325, K_weft=49.0 / 0.010, G=18.5 * 0.5, B_warp=6.15e-6 * (0.2 / 0.473) ** 3,
        B_weft=4.23e-6 * (0.2 / 0.473) ** 3, rho=0.060, t=0.2e-3, lock=45.0, friction=0.3,
        flags=dict(
            K='GUESSED: the wool\'s (a filament silk stretches as little on the grain)',
            G='GUESSED: half the wool\'s (a twill shears more freely)',
            B='INFERRED: the wool\'s scaled by thickness cubed (plate bending; codesign_spectral.py)',
            rho='GUESSED: a lining silk of 60 g/m2', t='INFERRED: fishnet_pieces.py LAYERS (thin lining silk)',
            lock='GUESSED (fishnet_pieces.py: a twill shears further than a plain weave)',
            friction='GUESSED: silk is slipperier than wool')),
    'cotton interlining': dict(
        K_warp=49.0 / 0.002, K_weft=49.0 / 0.004, G=18.5 * 2.0, B_warp=6.15e-6 * (0.4 / 0.473) ** 3 * 2.0,
        B_weft=4.23e-6 * (0.4 / 0.473) ** 3 * 2.0, rho=0.110, t=0.4e-3, lock=30.0, friction=0.5,
        flags=dict(
            K='GUESSED: a close plain weave, stiffer on the grain than the wool',
            G='GUESSED: twice the wool\'s (a stiff, close weave)',
            B='GUESSED: the wool\'s scaled by thickness cubed, doubled for sizing',
            rho='GUESSED: 110 g/m2', t='GUESSED (fishnet_pieces.py LAYERS)',
            lock='GUESSED (fishnet_pieces.py: a stiff, close plain weave jams early)',
            friction='INFERRED: as the wool (Chassagne et al. 2020 range)')),
}


def material(name, **over):
    m = dict(MATERIALS[name])
    m.update(over)
    return m


# ------------------------------------------------------------------ triangles in the grain frame
def tri_constraints(U, T, mat):
    """Per triangle of the flat cut U [n, 2] (warp along flat x): Dinv [m, 4], area [m], compliance [m, 4] (warp,
    weft, shear, lock: 1 / (stiffness x rest area)), lock [m] (rad). The lock's stiffness is the weft thread's: once
    the yarns jam, shear is carried by the yarns (INFERRED)."""
    e1 = U[T[:, 1]] - U[T[:, 0]]
    e2 = U[T[:, 2]] - U[T[:, 0]]
    D = np.stack([e1, e2], 2)                       # columns are the edges: D[:, :, 0] = e1
    det = D[:, 0, 0] * D[:, 1, 1] - D[:, 0, 1] * D[:, 1, 0]
    A = 0.5 * np.abs(det)
    Di = np.linalg.inv(D)                           # F = [e1 e2]_3d @ Di
    alpha = np.stack([1.0 / (mat['K_warp'] * A), 1.0 / (mat['K_weft'] * A), 1.0 / (mat['G'] * A),
                      1.0 / (mat['K_weft'] * A)], 1)
    lock = np.full(len(T), math.radians(mat['lock']))
    return Di.reshape(-1, 4), A, alpha, lock


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def masses(U, T, mat, n):
    """Lumped point masses (kg) from the flat cut's area and the cloth's areal density."""
    A = 0.5 * np.abs(cross2(U[T[:, 1]] - U[T[:, 0]], U[T[:, 2]] - U[T[:, 0]]))
    m = np.zeros(n)
    for k in range(3):
        np.add.at(m, T[:, k], A * mat['rho'] / 3.0)
    return m


# ------------------------------------------------------------------ hinges
def hinges(T):
    """Inner edges as hinges (a, b, c, d) from the oriented triangles: c from the triangle with a -> b, d from the one
    with b -> a. Returns H [k, 4]."""
    half = {}
    for f, t in enumerate(T):
        for k in range(3):
            half[(int(t[k]), int(t[(k + 1) % 3]))] = int(t[(k + 2) % 3])
    H = []
    for (a, b), c in half.items():
        if a < b and (b, a) in half:
            H.append((a, b, c, half[(b, a)]))
    return np.array(H, np.int64).reshape(-1, 4)


def hinge_constraints(U, T, H, mat, rest=None):
    """Compliance per hinge from the bending rigidity across the edge: E = 1/2 k (theta - rest)^2 with
    k = 3 B |e|^2 / (A1 + A2) (discrete shells, Grinspun et al. 2003), B by the edge's angle psi to the warp:
    B = B_warp sin^2 psi + B_weft cos^2 psi (a bend across an edge along the weft bends the warp yarns)."""
    e = U[H[:, 1]] - U[H[:, 0]]
    el = np.linalg.norm(e, axis=1)
    A1 = 0.5 * np.abs(cross2(U[H[:, 1]] - U[H[:, 0]], U[H[:, 2]] - U[H[:, 0]]))
    A2 = 0.5 * np.abs(cross2(U[H[:, 1]] - U[H[:, 0]], U[H[:, 3]] - U[H[:, 0]]))
    c2 = (e[:, 0] / np.maximum(el, 1e-12)) ** 2
    B = mat['B_warp'] * (1 - c2) + mat['B_weft'] * c2
    k = 3.0 * B * el ** 2 / np.maximum(A1 + A2, 1e-18)
    return np.zeros(len(H)) if rest is None else np.asarray(rest, float), 1.0 / k


def dihedral(X, H):
    """Signed dihedral angles of the hinges at X (numpy; the same formula as the Rust core)."""
    x3, x4, x1, x2 = X[H[:, 0]], X[H[:, 1]], X[H[:, 2]], X[H[:, 3]]
    e = x4 - x3
    n1 = np.cross(x1 - x3, x1 - x4)
    n2 = np.cross(x2 - x4, x2 - x3)
    m1 = n1 / np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-18)
    m2 = n2 / np.maximum(np.linalg.norm(n2, axis=1, keepdims=True), 1e-18)
    eh = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-18)
    return np.arctan2(np.einsum('ij,ij->i', np.cross(m1, m2), eh), np.einsum('ij,ij->i', m1, m2))


# ------------------------------------------------------------------ seams
def boundary_edges(T):
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    u, c = np.unique(E, axis=0, return_counts=True)
    return {tuple(e) for e in u[c == 1]}


def seams(T, src, group):
    """The seams of a cut mesh: every two points with the same source (src) on the shell are a pair; pairs whose
    points are joined by boundary edges on both sides are one seam. group(v) names the side a point is on (a piece,
    or a dart's leg). Returns a list of dict(a=[...], b=[...], ga, gb): the two edges' points, in order along the
    seam."""
    be = boundary_edges(T)
    on_b = np.zeros(len(src), bool)
    for a, b in be:
        on_b[a] = on_b[b] = True
    by = {}
    for v in np.nonzero(on_b)[0]:
        by.setdefault(int(src[v]), []).append(int(v))
    pairs = []
    for s, vs in by.items():
        for i in range(len(vs)):
            for j in range(i + 1, len(vs)):
                pairs.append((vs[i], vs[j]))
    key = {p: k for k, p in enumerate(pairs)}
    key.update({(b, a): k for (a, b), k in list(key.items())})
    nb = {}
    for a, b in be:
        nb.setdefault(a, set()).add(b)
        nb.setdefault(b, set()).add(a)
    adj = [set() for _ in pairs]
    for k, (a, b) in enumerate(pairs):
        for a2 in nb.get(a, ()):
            for b2 in nb.get(b, ()):
                k2 = key.get((a2, b2))
                if k2 is not None and k2 != k:
                    adj[k].add(k2)
                    adj[k2].add(k)
    seen = np.zeros(len(pairs), bool)
    out = []
    for k0 in range(len(pairs)):
        if seen[k0]:
            continue
        comp, stack = [], [k0]
        seen[k0] = True
        while stack:
            k = stack.pop()
            comp.append(k)
            for k2 in adj[k]:
                if not seen[k2]:
                    seen[k2] = True
                    stack.append(k2)
        if len(comp) < 2:
            continue
        ends = [k for k in comp if len(adj[k]) == 1] or [comp[0]]
        order, prev, cur = [], None, ends[0]
        while cur is not None:
            order.append(cur)
            nxt = [k for k in adj[cur] if k != prev and k not in order]
            prev, cur = cur, (nxt[0] if nxt else None)
        A, B = [pairs[order[0]][0]], [pairs[order[0]][1]]
        for k in order[1:]:
            p, q = pairs[k]
            if p in nb[A[-1]] and q in nb[B[-1]]:
                A.append(p); B.append(q)
            else:
                A.append(q); B.append(p)
        # a dart's tip (and any end where the two edges meet at one point): the point they share closes the chain
        for end in (0, -1):
            com = (nb[A[end]] & nb[B[end]]) - set(A) - set(B)
            if len(com) == 1:
                v = com.pop()
                if end == 0:
                    A.insert(0, v); B.insert(0, v)
                else:
                    A.append(v); B.append(v)
        ga, gb = group(A[len(A) // 2]), group(B[len(B) // 2])
        if ga > gb:
            A, B, ga, gb = B, A, gb, ga
        out.append(dict(a=np.array(A), b=np.array(B), ga=ga, gb=gb))
    return out


def arclen(P, idx):
    d = np.linalg.norm(np.diff(P[idx], axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def sew_by_share(U, seam):
    """Sews for one seam: each point of each edge held to the point at the same share of the other edge's flat
    length (on the flat cut U). Returns (a, b0, b1, t) arrays, and the two flat lengths."""
    A, B = seam['a'], seam['b']
    sa, sb = arclen(U, A), arclen(U, B)
    La, Lb = sa[-1], sb[-1]
    out = []
    for P, sp, Q, sq in ((A, sa / max(La, 1e-12), B, sb / max(Lb, 1e-12)), (B, sb / max(Lb, 1e-12), A, sa / max(La, 1e-12))):
        for k, v in enumerate(P):
            if P is B and (k == 0 or k == len(P) - 1):
                continue                       # the ends are already held both ways by the first pass
            s = sp[k]
            j = int(np.clip(np.searchsorted(sq, s) - 1, 0, len(Q) - 2))
            t = (s - sq[j]) / max(sq[j + 1] - sq[j], 1e-12)
            t = float(np.clip(t, 0.0, 1.0))
            if Q[j] == v or Q[j + 1] == v:
                continue
            out.append((int(v), int(Q[j]), int(Q[j + 1]), t))
    o = np.array(out, dtype=object).reshape(-1, 4)
    return (o[:, 0].astype(np.int64), o[:, 1].astype(np.int64), o[:, 2].astype(np.int64), o[:, 3].astype(float),
            float(La), float(Lb))


def sew_by_index(seam):
    """fabric.py's sew: each point tied to its partner by index (the pair from the shell), whatever the edge lengths."""
    A, B = (seam['pairs'][:, 0], seam['pairs'][:, 1]) if 'pairs' in seam else (seam['a'], seam['b'])
    keep = A != B
    return A[keep], B[keep], B[keep], np.zeros(int(keep.sum()))


# ------------------------------------------------------------------ the sheet
def make_sheet(X, w, backend='rust'):
    if backend == 'rust':
        import woven_rs
        return woven_rs.Sheet(np.ascontiguousarray(X, float), np.ascontiguousarray(w, float))
    import woven_ref
    return woven_ref.Sheet(X, w)


def src_key():
    """A key of the Rust core's source for the stage caches, comments and blank lines left out (a note added to the
    source must not rebuild every solve: tools/solvers/README.md)."""
    import hashlib
    import os
    import re
    h = hashlib.sha1()
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'woven_rs', 'src')
    for f in sorted(os.listdir(d)):
        for line in open(os.path.join(d, f)).read().splitlines():
            line = re.sub(r'//.*$', '', line).strip()
            if line:
                h.update(line.encode())
    return h.hexdigest()[:16]
