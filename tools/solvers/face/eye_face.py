#!/usr/bin/env python3
"""The Face Creator's own head round the traced eye: the skin near one eye as a signed distance grid in the eye's frame
(mm, the eyeball's centre at the origin, z forward, the nose on +x), with the same calls as eye_lids.Lids (march, normal,
solid, P), so eye_trace.py can stand its eye in the real face instead of in a shell of lids.

    python3 tools/solvers/face/eye_face.py GEO.json OUT [--cache DIR]

GEO.json is tools/face-creator/dump-geo.cjs's. Writes OUT/face-opening.json (the opening measured from the eyeball's
centre against the landmarks eye_lids.LID is solved to) and OUT/face-sections.png (the cuts through the pupil).

Stages, each cached on its own inputs (tools/hair/stage_cache.py): the frame (the eyeball's fitted centre and the scale
that makes its radius 12 mm), the grid (distance, then inside or outside by counting the skin along z), the opening (rays
from the centre). A change to the gauge rebuilds none of them.
"""
import argparse, hashlib, inspect, json, math, os, sys, time
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, '..', '..', 'hair'), HERE]
import stage_cache as sc

FACE = dict(
    globe_r=12.0,                         # the creator's eyeball, ORBIT_LIFE.globe_r: the scale is set from it
    mesh='nt',                            # the head the page draws (the retopologized one)
    eye=0,                                # the eye on -x of the page, so the nose is on +x here, as in eye_lids
    box=[[-26.0, 32.0], [-24.0, 26.0], [-8.0, 28.0]],      # the block of face kept, mm
    voxel=0.2,                            # PROVISIONAL: half the tightest radius the lids carry (0.4 mm at the outer corner)
    band=1.2,                             # within this of the skin the distance is exact to the triangle, mm
    blur=1.0,                             # voxels: the grid the normals are read from (the triangles' facets, not the form)
    skin=[0.62, 0.42, 0.34], margin=[0.60, 0.36, 0.32], caruncle=[0.62, 0.30, 0.28],      # eye_lids.LID's clay
)


def file_md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()


def frame(geo, P):
    """the head's triangles in the eye's frame"""
    d = json.load(open(geo)); e = np.array(d['eyes'][P['eye']]['v'], float).reshape(-1, 3)
    c = e.mean(0)
    for _ in range(60):      # a sphere through the eyeball's points: its median radius, its centre moved until they agree
        r = np.linalg.norm(e - c, axis=1); c = c + ((e - c) * ((r - np.median(r)) / r)[:, None]).mean(0)
    s = P['globe_r'] / float(np.median(np.linalg.norm(e - c, axis=1)))
    flip = np.array([1.0 if c[0] < 0 else -1.0, 1, 1])      # the nose on +x
    V = (np.array(d[P['mesh']]['v'], float).reshape(-1, 3) - c) * s * flip
    F = np.array(d[P['mesh']]['f']).reshape(-1, 3)
    E = (e - c) * s * flip
    return dict(T=V[F].astype(np.float32), eye_r=[float(np.linalg.norm(E, axis=1).min()), float(np.linalg.norm(E, axis=1).max())],
                eye_apex_z=float(E[:, 2].max()), centre=c.tolist(), mm_per_unit=s)


def tri_dist(p, a, b, c):
    """distance from each point to its triangle (Ericson, Real-Time Collision Detection, 5.1.5)"""
    ab, ac, ap = b - a, c - a, p - a
    d1 = (ab * ap).sum(1); d2 = (ac * ap).sum(1)
    bp = p - b; d3 = (ab * bp).sum(1); d4 = (ac * bp).sum(1)
    cp = p - c; d5 = (ab * cp).sum(1); d6 = (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4; vb = d5 * d2 - d1 * d6; vc = d1 * d4 - d3 * d2
    den = np.maximum(va + vb + vc, 1e-20); v = vb / den; w = vc / den
    q = a + ab * v[:, None] + ac * w[:, None]
    def put(m, val): q[m] = val[m]
    safe = lambda x, y: x / np.where(np.abs(y) > 1e-20, y, 1e-20)
    m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0); put(m, b + (c - b) * safe(d4 - d3, (d4 - d3) + (d5 - d6))[:, None])
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0); put(m, a + ac * safe(d2, d2 - d6)[:, None])
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0); put(m, a + ab * safe(d1, d1 - d3)[:, None])
    put((d6 >= 0) & (d5 <= d6), c); put((d3 >= 0) & (d4 <= d3), b); put((d1 <= 0) & (d2 <= 0), a)
    return np.linalg.norm(p - q, axis=1)


def grid(T, P):
    """the signed distance to the skin on a grid: negative inside the head. The head is open at the eye (the lids roll
    back onto the ball and stop), so inside is counted along z: a point is inside when an odd number of skin sheets lie
    in front of it. The pocket the eyeball sits in comes out as outside."""
    from scipy.spatial import cKDTree
    from scipy.ndimage import gaussian_filter
    h = P['voxel']; box = np.array(P['box']); off = 1e-4 * math.pi
    ax = [np.arange(box[k, 0], box[k, 1] + 1e-6, h) + off for k in range(3)]
    nx, ny, nz = (len(a) for a in ax)
    lo, hi = T.min(1), T.max(1)
    near = ((hi >= box[:, 0] - 3) & (lo <= box[:, 1] + 3)).all(1); Tn = T[near].astype(float)
    # points on the skin, 0.08 mm apart, each remembering its triangle
    e1, e2 = Tn[:, 1] - Tn[:, 0], Tn[:, 2] - Tn[:, 0]; area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    rng = np.random.default_rng(5); cnt = np.maximum(3, np.ceil(area / 0.08 ** 2).astype(int)); tid = np.repeat(np.arange(len(Tn)), cnt)
    u, v = rng.uniform(0, 1, len(tid)), rng.uniform(0, 1, len(tid)); f = u + v > 1; u[f], v[f] = 1 - u[f], 1 - v[f]
    S = Tn[tid, 0] + e1[tid] * u[:, None] + e2[tid] * v[:, None]
    tree = cKDTree(S); far = cKDTree(S[::25])
    from scipy.ndimage import zoom
    # far from the skin a coarse answer does (every 4th grid point, a thinned set of skin points); near it, the triangles
    cx = [a[::4] for a in ax]; Gc = np.stack(np.meshgrid(*cx, indexing='ij'), -1).reshape(-1, 3)
    dc = far.query(Gc, k=1, workers=-1)[0].reshape([len(a) for a in cx])
    dist = zoom(dc, 4, order=1, mode='nearest', grid_mode=False)
    pad = [(0, max(0, n - m)) for n, m in zip((nx, ny, nz), dist.shape)]
    dist = np.pad(dist, pad, mode='edge')[:nx, :ny, :nz].astype(np.float32)
    # (zoom lays the coarse points at the ends of the block: put them on every 4th index instead)
    ii = [np.minimum(np.arange(n) / 4.0, len(c) - 1) for n, c in zip((nx, ny, nz), cx)]
    from scipy.ndimage import map_coordinates
    dist = map_coordinates(dc, np.stack(np.meshgrid(*ii, indexing='ij')), order=1, mode='nearest').astype(np.float32)
    m = np.nonzero(dist.ravel() < P['band'] + 4 * h)[0]
    for i in range(0, len(m), 1000000):      # exact near the skin: the nearest of the triangles of the 4 nearest points
        k4 = m[i:i + 1000000]; g = np.stack([ax[0][k4 // (ny * nz)], ax[1][(k4 // nz) % ny], ax[2][k4 % nz]], 1)
        _, i4 = tree.query(g, k=4, workers=-1); best = np.full(len(k4), np.inf)
        for k in range(4):
            t = Tn[tid[i4[:, k]]]; best = np.minimum(best, tri_dist(g, t[:, 0], t[:, 1], t[:, 2]))
        dist.ravel()[k4] = best
    dist = dist.ravel()
    # skin sheets in front of each grid point, by column
    C = np.zeros((nx, ny, nz), np.int16)
    col = (hi[:, 0] >= box[0, 0]) & (lo[:, 0] <= box[0, 1]) & (hi[:, 1] >= box[1, 0]) & (lo[:, 1] <= box[1, 1])
    for t in T[col].astype(float):
        i0, i1 = np.searchsorted(ax[0], [t[:, 0].min(), t[:, 0].max()]); j0, j1 = np.searchsorted(ax[1], [t[:, 1].min(), t[:, 1].max()])
        if i0 == i1 or j0 == j1: continue
        X, Y = np.meshgrid(ax[0][i0:i1], ax[1][j0:j1], indexing='ij')
        a, b, c = t; den = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(den) < 1e-12: continue
        w1 = ((X - a[0]) * (c[1] - a[1]) - (Y - a[1]) * (c[0] - a[0])) / den
        w2 = ((b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0])) / den
        m = (w1 >= 0) & (w2 >= 0) & (w1 + w2 <= 1)
        if not m.any(): continue
        z = a[2] + w1[m] * (b[2] - a[2]) + w2[m] * (c[2] - a[2])
        k = np.searchsorted(ax[2], z)      # grid points below the sheet: indices < k
        I, J = np.nonzero(m); ok = k > 0
        np.add.at(C, (I[ok] + i0, J[ok] + j0, k[ok] - 1), 1)
    inside = (np.cumsum(C[:, :, ::-1], axis=2)[:, :, ::-1] % 2) == 1
    sdf = np.where(inside, -1.0, 1.0).astype(np.float32) * dist.reshape(nx, ny, nz)
    return dict(sdf=sdf, soft=gaussian_filter(sdf, P['blur']).astype(np.float32), lo=[a[0] for a in ax], h=h, tris=int(near.sum()))


def opening(T, step=0.5):
    """the skin as the eyeball's centre sees it: the first two sheets along each direction (azimuth to the nose,
    elevation), inf where the eye is open"""
    keep = np.linalg.norm(T.mean(1), axis=1) < 45; A = np.stack([T[keep, 0], T[keep, 1], T[keep, 2]], 2).astype(float)
    A = A[np.abs(np.linalg.det(A)) > 1e-9]; Minv = np.linalg.inv(A).astype(np.float32)
    az = np.radians(np.arange(-84, 84.01, step)); el = np.radians(np.arange(-70, 70.01, step))
    AZ, EL = np.meshgrid(az, el); D = np.stack([np.sin(AZ) * np.cos(EL), np.sin(EL), np.cos(AZ) * np.cos(EL)], -1).reshape(-1, 3).astype(np.float32)
    R = np.full((len(D), 2), np.inf, np.float32)
    for i in range(0, len(D), 400):      # a direction lies in a triangle's cone when it is a positive mix of its corners
        w = np.einsum('mij,nj->nmi', Minv, D[i:i + 400]); t = np.where((w >= -1e-6).all(2), 1 / np.maximum(w.sum(2), 1e-9), np.inf)
        t.partition(1, axis=1); R[i:i + 400] = np.sort(t[:, :2], 1)
    return dict(R=R.reshape(len(el), len(az), 2), az=az, el=el)


class Face:
    """the creator's skin round the eye, with eye_lids.Lids's calls"""

    def __init__(self, geo, cache=None, P=None):
        self.P = dict(FACE, **(P or {})); P = self.P; kg = [file_md5(geo), P['eye'], P['mesh'], P['globe_r']]
        self.frame = sc.cached(cache, 'face-frame', [sc.fn_key(frame), kg], lambda: frame(geo, P))
        kT = [sc.fn_key(frame), kg]
        g = sc.cached(cache, 'face-grid', [kT, sc.fn_key(grid), sc.fn_key(tri_dist), P['box'], P['voxel'], P['band'], P['blur']], lambda: grid(self.frame['T'], P))
        self.sdf, self.soft, self.lo, self.h = g['sdf'], g['soft'], np.array(g['lo']), g['h']
        self.hi = self.lo + (np.array(self.sdf.shape) - 1) * self.h
        self.open = sc.cached(cache, 'face-opening', [kT, sc.fn_key(opening)], lambda: opening(self.frame['T']))
        self.key = [kT, sc.fn_key(grid), sc.fn_key(tri_dist), P, sc.src_key(inspect.getsource(Face))]

    def value(self, p, soft=False):
        from scipy.ndimage import map_coordinates
        q = ((p - self.lo) / self.h).T
        return map_coordinates(self.soft if soft else self.sdf, q, order=1, mode='nearest')

    def inside(self, p):
        return (self.value(p) < 0) & ((p >= self.lo) & (p <= self.hi)).all(1)

    def solid(self, p):
        """as eye_lids.Lids.solid's second value: the material at p (all skin; the creator paints its caruncle)"""
        return None, np.zeros(len(p), int)

    def march(self, o, d, tmax=None, step=0.3):
        """the nearest hit of each ray with the skin, t in (0, tmax): stepped by the distance to the skin (never less
        than a quarter of `step`), then halved 8 times. A ray that starts inside the skin is hit at once."""
        n = len(o); hit = np.full(n, np.inf); d = np.asarray(d, float)
        with np.errstate(divide='ignore', invalid='ignore'):
            ta = (self.lo - o) / d; tb = (self.hi - o) / d
        ta = np.where(np.isnan(ta), -np.inf, ta); tb = np.where(np.isnan(tb), np.inf, tb)
        t0 = np.maximum(np.minimum(ta, tb).max(1), 1e-4); t1 = np.maximum(ta, tb).min(1)
        if tmax is not None: t1 = np.minimum(t1, tmax)
        idx = np.nonzero(t1 > t0)[0]
        if not len(idx): return hit
        t = t0[idx].copy(); prev = t.copy(); lo_all, hi_all, id_all = [], [], []
        while len(idx):
            v = self.value(o[idx] + t[:, None] * d[idx]); ins = v < 0
            if ins.any():
                id_all.append(idx[ins]); hi_all.append(t[ins]); lo_all.append(prev[ins])
            adv = np.maximum(0.9 * v, 0.25 * step); keep = ~ins & (t + adv < t1[idx])
            prev = t[keep]; idx, t = idx[keep], t[keep] + adv[keep]
        if not id_all: return hit
        ids = np.concatenate(id_all); lo = np.concatenate(lo_all); hi = np.concatenate(hi_all)
        for _ in range(8):
            m = 0.5 * (lo + hi); ins = self.value(o[ids] + m[:, None] * d[ids]) < 0
            hi = np.where(ins, m, hi); lo = np.where(ins, lo, m)
        hit[ids] = hi
        return hit

    def normal(self, p, h=None):
        h = h or self.h
        g = np.stack([self.value(p + h * e, True) - self.value(p - h * e, True) for e in np.eye(3)], 1)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)

    # ---- the opening, measured from the eyeball's centre --------------------------------------------------------

    def gauges(self, E, G):
        """the creator's opening against the landmarks the lids are solved to (eye_lids.LID), and how far its lid edge
        stands off the traced eye"""
        R, az, el = self.open['R'], self.open['az'], self.open['el']; openm = ~np.isfinite(R[..., 0])
        j0 = int(np.argmin(np.abs(el))); i0 = int(np.argmin(np.abs(az)))
        # the hole round the pupil only (the rays past the nose's bridge are open too)
        from scipy.ndimage import label, binary_dilation
        lab, _ = label(openm); hole = lab == lab[j0, i0]
        rim = binary_dilation(hole) & ~hole      # the lid's edge: the first skin beside the hole
        jj, ii = np.nonzero(rim); r = R[jj, ii, 0]
        D = np.stack([np.sin(az[ii]) * np.cos(el[jj]), np.sin(el[jj]), np.cos(az[ii]) * np.cos(el[jj])], 1); Pm = D * r[:, None]
        def eye_r(D):      # the traced eye's surface along a direction: the white or the cornea, whichever is outside
            o = np.zeros_like(D) + 1e-9; best = np.full(len(D), E['globe_r'])
            from eye_trace import hit_conic
            t = hit_conic(D * 40, -D, G['za'], E['cornea_R'], E['cornea_Q'], E['limbus_r'])
            return np.where(np.isfinite(t), np.maximum(40 - t, best), best)
        off = r - eye_r(D)
        lid = r < E['globe_r'] + 6.0      # the lid's edge, not the nose's bridge seen past the inner corner
        Pm, D, off, azr = Pm[lid], D[lid], off[lid], az[ii][lid]
        nas, tem = Pm[np.argmax(azr)], Pm[np.argmin(azr)]
        line = lambda x: nas[1] + (tem[1] - nas[1]) * (x - nas[0]) / (tem[0] - nas[0]); upm = Pm[:, 1] > line(Pm[:, 0])
        mid = np.abs(Pm[:, 0]) < 0.8
        g = dict(
            fissure_width_mm=float(nas[0] - tem[0]), corner_nasal=nas.round(2).tolist(), corner_temporal=tem.round(2).tolist(),
            outer_corner_above_inner_mm=float(tem[1] - nas[1]),
            inner_corner_behind_apex_mm=float(G['za'] - nas[2]), outer_corner_ahead_of_centre_mm=float(tem[2]),
            mrd1_mm=float(Pm[mid & upm, 1].min()), mrd2_mm=float(-Pm[mid & ~upm, 1].max()),
            upper_peak_x_mm=float(Pm[upm][np.argmax(Pm[upm, 1]), 0]), lower_low_x_mm=float(Pm[~upm][np.argmin(Pm[~upm, 1]), 0]),
            edge_off_the_eye_upper_mm=[float(np.percentile(off[upm], q)) for q in (10, 50, 90)],
            edge_off_the_eye_lower_mm=[float(np.percentile(off[~upm], q)) for q in (10, 50, 90)],
            edge_off_the_eye_at_pupil_mm=[float(np.median(off[mid & upm])), float(np.median(off[mid & ~upm]))],
            eye_mesh_radius_mm=self.frame['eye_r'], eye_mesh_apex_z_mm=self.frame['eye_apex_z'], traced_apex_z_mm=G['za'], mm_per_page_unit=self.frame['mm_per_unit'])
        # the traced eye must not come through the skin: where a sheet of skin lies inside the eye's surface, and how deep
        AZ, EL = np.meshgrid(az, el); Da = np.stack([np.sin(AZ) * np.cos(EL), np.sin(EL), np.cos(AZ) * np.cos(EL)], -1).reshape(-1, 3)
        deep = eye_r(Da) - R[..., 0].ravel(); deep = np.where(np.isfinite(deep), deep, 0)
        g['eye_through_skin_mm'] = float(max(0.0, deep.max())); g['eye_through_skin_share'] = float((deep > 0.05).mean())
        self._rim = (Pm, upm, off)
        return g

    def section_sheet(self, E, G, path):
        """two cuts of the grid through the pupil, the traced eye drawn in: the vertical one from the side and the level
        one from above"""
        s = 12; im = Image.new('RGB', (2 * 62 * s + 30, 56 * s + 40), (250, 250, 248)); dr = ImageDraw.Draw(im)
        def cut(x0, title, ax):      # ax 0: the plane x = 0 (y up, z right). ax 1: the plane y = 0 (x right, z up)
            n1, n2 = 58 * s, 54 * s; a = (np.arange(n1) + 0.5) / s; b = (np.arange(n2) + 0.5) / s
            if ax == 0:
                Z, Y = np.meshgrid(a - 14, 26 - b); p = np.stack([np.zeros(Z.size), Y.ravel(), Z.ravel()], 1)
            else:
                X, Z = np.meshgrid(a - 26, 30 - b); p = np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], 1)
            ins = self.inside(p).reshape(n2, n1); r = np.linalg.norm(p, axis=1).reshape(n2, n1)
            w = G['za'] - p[:, 2]; lat2 = (p[:, 1 - ax if ax == 0 else 0] ** 2)
            cor = ((lat2 + (1 + E['cornea_Q']) * w * w - 2 * E['cornea_R'] * w) < 0) & (p[:, 2] > G['zl'])
            eye = (r < E['globe_r']) | cor.reshape(n2, n1)
            img = np.full((n2, n1, 3), 250, np.uint8); img[eye] = (205, 215, 235); img[ins] = (222, 170, 150); img[ins & eye] = (200, 60, 60)
            im.paste(Image.fromarray(img), (x0, 34)); dr.text((x0 + 6, 8), title, fill=(20, 20, 20))
        cut(8, 'Vertical cut through the pupil (side view, front to the right): skin, traced eye (blue), overlap (red)', 0)
        cut(58 * s + 22, 'Level cut through the pupil (from above, nose right, front up)', 1)
        im.save(path)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('geo'); ap.add_argument('out'); ap.add_argument('--cache', default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    import eye_trace
    Fc = Face(a.geo, a.cache or os.path.join(a.out, 'cache')); G = eye_trace.geometry(eye_trace.EYE)
    g = Fc.gauges(eye_trace.EYE, G); Fc.section_sheet(eye_trace.EYE, G, os.path.join(a.out, 'face-sections.png'))
    g['seconds'] = dict(sc.report(), total='%.1f s' % (time.time() - t0))
    json.dump(g, open(os.path.join(a.out, 'face-opening.json'), 'w'), indent=1); print(json.dumps(g, indent=1))
