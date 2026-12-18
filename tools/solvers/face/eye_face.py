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


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

FACE = dict(
    globe_r=12.0,                         # the creator's eyeball, ORBIT_LIFE.globe_r: the scale is set from it
    mesh='nt',                            # the head the page draws (the retopologized one)
    eye=0,                                # the eye on -x of the page, so the nose is on +x here, as in eye_lids
    box=[[-26.0, 32.0], [-24.0, 26.0], [-8.0, 28.0]],      # the block of face kept, mm
    voxel=0.15,                           # PROVISIONAL: under half the tightest radius the lids carry (0.4 mm at the outer corner)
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
            front=self.front_opening(E),
            # (from the centre the lids' edge is followed only while it is near the ball: these two are where the lids
            # leave the ball, NOT the corners. The inner corner lies up to 3.5 mm further in, in the tear lake's pocket.)
            lids_leave_ball_nasal=nas.round(2).tolist(), lids_leave_ball_temporal=tem.round(2).tolist(), outer_corner_ahead_of_centre_mm=float(tem[2]),
            upper_peak_x_mm=float(Pm[upm][np.argmax(Pm[upm, 1]), 0]), lower_low_x_mm=float(Pm[~upm][np.argmin(Pm[~upm, 1]), 0]),
            first_skin_over_the_eye_upper_mm=[float(np.percentile(off[upm], q)) for q in (10, 50, 90)],
            first_skin_over_the_eye_lower_mm=[float(np.percentile(off[~upm], q)) for q in (10, 50, 90)],
            first_skin_over_the_eye_at_pupil_mm=[float(np.median(off[mid & upm])), float(np.median(off[mid & ~upm]))],
            eye_mesh_radius_mm=self.frame['eye_r'], eye_mesh_apex_z_mm=self.frame['eye_apex_z'], traced_apex_z_mm=G['za'], mm_per_page_unit=self.frame['mm_per_unit'])
        # the traced eye must not come through the skin: where a sheet of skin lies inside the eye's surface, and how deep
        AZ, EL = np.meshgrid(az, el); Da = np.stack([np.sin(AZ) * np.cos(EL), np.sin(EL), np.cos(AZ) * np.cos(EL)], -1).reshape(-1, 3)
        deep = eye_r(Da) - R[..., 0].ravel(); deep = np.where(np.isfinite(deep), deep, 0)
        g['eye_through_skin_mm'] = float(max(0.0, deep.max())); g['eye_through_skin_share'] = float((deep > 0.05).mean())
        self._rim = (Pm, upm, off)
        return g

    def front_opening(self, E):
        """the opening as a front view shows it: where the eyeball is seen past the skin (0.1 mm columns). The eyeball
        ends 12 mm from the pupil, so an inner corner further in than that (the tear lake's pocket) is not in this
        width: read the corner itself from the head's own build, or from the picture."""
        from scipy.ndimage import label
        xs = np.arange(-20, 20.01, 0.1); ys = np.arange(-12, 12.01, 0.1); X, Y = np.meshgrid(xs, ys)
        o = np.stack([X.ravel(), Y.ravel(), np.full(X.size, self.hi[2] - 0.5)], 1); d = np.tile([0, 0, -1.0], (len(o), 1))
        r2 = o[:, 0] ** 2 + o[:, 1] ** 2; on = r2 < E['globe_r'] ** 2 - 0.5; ze = np.sqrt(np.clip(E['globe_r'] ** 2 - r2, 0, None))
        t = self.march(o[on], d[on], None, 0.2); zs = np.where(np.isfinite(t), o[on, 2] - t, -99.0)
        vis = np.zeros(len(o), bool); vis[on] = zs < ze[on] - 0.05; vis = vis.reshape(X.shape)
        lab, _ = label(vis); vis = lab == lab[len(ys) // 2, len(xs) // 2]
        cols = np.nonzero(vis.any(0))[0]; i0, i1 = cols[0], cols[-1]; j = int(np.argmin(np.abs(xs))); col = ys[np.nonzero(vis[:, j])[0]]
        ym = lambda i: float(ys[np.nonzero(vis[:, i])[0]].mean())
        return dict(eyeball_seen_x_mm=[float(xs[i0]), float(xs[i1])], eyeball_seen_width_mm=float(xs[i1] - xs[i0]),
                    temporal_end_y_mm=ym(i0 + 2), nasal_end_y_mm=ym(i1 - 2), mrd1_mm=float(col.max()), mrd2_mm=float(-col.min()))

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


LOFT = dict(
    # the opening's landmarks, mm in the front view from the pupil (women, n = 215: Australian cohort, PMC10371930, table 1)
    fissure=25.1, mrd1=3.6, mrd2=5.0,
    nasal_share=0.537, line_below=1.3, outer_up=2.0,      # eye_lids.LID's: where the corners' line lies
    peak_x=-0.25, low_x=0.3,              # eye_lids.LID's gauges' norms: the upper peak 0.25 mm lateral, the lower low near the pupil
    inner_z=8.0, outer_z=3.6,             # eye_lids.LID's (Mowlavi 2003 with Rohrich 2020; docs/face/eye-socket-seating.md)
    half_n=25.0, half_t=20.0,             # PROVISIONAL: each lid's angle to the corners' line at the inner and outer corner (no source read)
    canthus_r_med=1.0, canthus_r_lat=0.4, # ORBIT_LIFE's corner radii
    lake_len=6.5,                         # the lids' lacrimal parts, corner to punctum: 6.0 and 6.5 mm (Messiha 2017)
    lift_reach=8.0,                       # PROVISIONAL: the bed is back on the ball this far from the inner corner (the puncta, plus 1.5)
    margin_t=2.0, lip_r=0.6, taper=3.0,   # eye_lids.LID's margin
    hold=[2.0, 2.0], blend=[6.0, 7.0],    # PROVISIONAL: upper, lower: mm of lid lying on the ball from its edge, and where the creator's skin has taken over.
                                          # (the tarsal plates that hold the lid to the ball are 10 and 5 mm high, Wikipedia, Tarsal plate)
    plica_r=2.3, caruncle_at=2.2, caruncle_seen=[1.8, 3.7, 1.5], lake_dip=0.4,      # eye_lids.LID's (Valencia 2019, PMC3566239); the plica an arc round the caruncle
    chart=0.2,                            # degrees per cell of the map round the eyeball
    conj=[0.74, 0.50, 0.46],
)


def eye_radius(E, G, D):
    """the traced eye's surface along directions D from its centre: the white, or the cornea where it stands outside"""
    from eye_trace import hit_conic
    t = hit_conic(D * 40, -D, G['za'], E['cornea_R'], E['cornea_Q'], E['limbus_r'])
    return np.where(np.isfinite(t), np.maximum(40 - t, E['globe_r']), E['globe_r'])


def hermite(p0, p1, t0, t1, n=200):
    s = np.linspace(0, 1, n)[:, None]
    return (2 * s ** 3 - 3 * s ** 2 + 1) * p0 + (s ** 3 - 2 * s ** 2 + s) * t0 + (-2 * s ** 3 + 3 * s ** 2) * p1 + (s ** 3 - s ** 2) * t1


def loft_maps(face, E, G, P):
    """the lids as maps round the eyeball's centre (azimuth to the nose, elevation; `chart` degrees a cell; distances in
    mm of arc on the 12 mm ball): the opening's outline drawn through the landmarks, the bed the lids lie on, the skin
    lofted from the lid's edge out to the creator's skin, the opening's floor at the inner corner."""
    from scipy.ndimage import distance_transform_edt as edt, gaussian_filter, map_coordinates
    R0 = E['globe_r']; st = math.radians(P['chart']); k = R0 * st      # mm per cell
    az = np.arange(-math.radians(100), math.radians(100) + 1e-9, st); el = np.arange(-math.radians(75), math.radians(75) + 1e-9, st)
    AZ, EL = np.meshgrid(az, el); D = np.stack([np.sin(AZ) * np.cos(EL), np.sin(EL), np.cos(AZ) * np.cos(EL)], -1).reshape(-1, 3)
    er = eye_radius(E, G, D).reshape(AZ.shape)
    chart = lambda p: np.array([math.atan2(p[0], p[2]), math.asin(p[1] / np.linalg.norm(p))]) * R0      # a point's place on the map, mm
    def on_eye(x, y):      # the point of the eye's surface seen at (x, y) from the front
        z = math.sqrt(R0 * R0 - x * x - y * y)
        for _ in range(8):
            d = np.array([x, y, z]); d /= np.linalg.norm(d); r = float(eye_radius(E, G, d[None])[0]); z = math.sqrt(max(r * r - x * x - y * y, 1e-6))
        return np.array([x, y, z])
    xn = P['fissure'] * P['nasal_share']; xt = xn - P['fissure']; yc = lambda x: -P['line_below'] - P['outer_up'] * x / P['fissure']      # the corners' line
    N3 = np.array([xn, yc(xn), P['inner_z']]); T3 = np.array([xt, yc(xt), P['outer_z']])
    U3 = on_eye(P['peak_x'], P['mrd1']); L3 = on_eye(P['low_x'], -P['mrd2'])
    N, T, U, L = chart(N3), chart(T3), chart(U3), chart(L3)
    ax = (N - T) / np.linalg.norm(N - T); rot = lambda v, a: np.array([v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)])
    hn, ht = math.radians(P['half_n']), math.radians(P['half_t'])
    def lid(M, sgn):      # corner, landmark, corner: two cubic spans, the landmark's tangent along the corners' line
        c1, c2 = np.linalg.norm(M - T), np.linalg.norm(N - M)
        return np.concatenate([hermite(T, M, rot(ax, sgn * ht) * c1, ax * c1), hermite(M, N, ax * c2, rot(ax, -sgn * hn) * c2)[1:]])
    up, lo = lid(U, 1), lid(L, -1); poly = np.concatenate([up, lo[::-1][1:-1]])
    # the outline on the map, its corners rounded to their radii (opened by a disc: only the convex corners change)
    to_px = lambda q: np.stack([(q[:, 0] / R0 - az[0]) / st, (q[:, 1] / R0 - el[0]) / st], 1)
    im = Image.new('L', (len(az), len(el)), 0); ImageDraw.Draw(im).polygon([tuple(v) for v in to_px(poly)], fill=1); M = np.array(im, bool)
    def opened(M, r):
        core = edt(M) > r / k
        return edt(~core) <= r / k if core.any() else M
    def signed(M):
        return (edt(~M) - edt(M)) * k + np.where(M, 0.5, -0.5) * k
    sn, stp = signed(opened(M, P['canthus_r_med'])), signed(opened(M, P['canthus_r_lat']))
    wn = sstep(-2.0, 2.0, AZ * R0)      # nasal half: the inner corner's radius
    s = gaussian_filter(sn * wn + stp * (1 - wn), 1.0)      # mm outside the outline (negative in the opening)
    # the bed: the eye's surface, lifted to the corners (the canthal tendons hold them off the ball)
    Q = np.stack([AZ * R0, EL * R0], -1); dn = np.linalg.norm(Q - N, axis=-1); dt = np.linalg.norm(Q - T, axis=-1)
    hill = lambda t: np.where(t < 1, (1 - t) ** 3 * (1 + 3 * t), 0.0)      # level at the corner, back on the ball with no crease
    bn = np.linalg.norm(N3) - R0; bt = max(np.linalg.norm(T3) - R0, 0.0)
    b = bn * hill(dn / P['lift_reach']) + bt * hill(dt / 3.0); bed = er + b
    # the lid: its edge's thickness with a rounded lip, thinning to the corners
    thin = 0.2 + 0.8 * sstep(0.0, P['taper'], np.minimum(dn, dt)); sc_ = np.clip(s, 0, None); lip = P['lip_r'] * thin
    Tk = P['margin_t'] * thin - lip + np.sqrt(np.clip(lip * lip - (lip - np.minimum(sc_, lip)) ** 2, 0, None))
    # the creator's skin along each direction: where the ray leaves skin for air, from just inside the ball outward
    # (the first skin only: what lies past the air beyond it, the nose's bridge seen past the inner corner, is left alone)
    rs = np.arange(R0 - 0.5, 40.0, 0.1); st2 = math.radians(0.25)
    az2 = np.arange(az[0], az[-1] + 1e-9, st2); el2 = np.arange(el[0], el[-1] + 1e-9, st2); A2, E2 = np.meshgrid(az2, el2)
    D2 = np.stack([np.sin(A2) * np.cos(E2), np.sin(E2), np.cos(A2) * np.cos(E2)], -1).reshape(-1, 3)
    Rf = np.full(len(D2), np.nan); prev = face.inside(D2 * rs[0]); gone = ~prev & False      # gone: this ray's first skin starts too far out to be the lid's
    for r in rs[1:]:
        todo = np.nonzero(np.isnan(Rf) & ~gone)[0]; cur = face.inside(D2[todo] * r); leave = prev[todo] & ~cur; Rf[todo[leave]] = r - 0.05
        if r > R0 + 6.0: gone[todo[~prev[todo] & cur]] = True      # (skin first met more than 6 mm off the ball: the nose's bridge past the corner)
        prev[todo] = cur
    Rf = Rf.reshape(A2.shape); miss = np.isnan(Rf)
    from scipy.ndimage import maximum_filter
    idx = edt(miss, return_distances=False, return_indices=True); fill = np.where(miss, gaussian_filter(Rf[tuple(idx)], 3.0), Rf)      # (the open eye filled from its rim)
    # the skin moved must end up under its target, never through it: the highest skin within a degree, then smoothed.
    # (Each ray's own skin, unsmoothed, lands exactly but leaves fins where the skin's radius jumps: tried, rejected.)
    Rhi = gaussian_filter(maximum_filter(fill, size=9), 2.0)
    cc = np.stack([(EL - el2[0]) / st2, (AZ - az2[0]) / st2]); Rface = map_coordinates(Rhi, cc, order=1, mode='nearest')
    missf = map_coordinates(gaussian_filter(maximum_filter(miss.astype(np.float32), size=5), 1.0), cc, order=1, mode='nearest')
    # the loft: on the ball for `hold`, the creator's skin from `blend` on; upper and lower numbers turned into one another round the corners
    mid = 0.5 * (N + T); sv = ((Q - mid) @ np.array([-ax[1], ax[0]])) / np.maximum(np.linalg.norm(Q - mid, axis=-1), 1e-6); wu = sstep(-0.35, 0.35, sv)
    hold = P['hold'][1] + (P['hold'][0] - P['hold'][1]) * wu; blend = P['blend'][1] + (P['blend'][0] - P['blend'][1]) * wu
    w = sstep(0, 1, (s - hold) / (blend - hold))
    lidS = bed + Tk
    # where the creator's first skin is to land: just under the lid while the lid lies on the ball, its own place past
    # `blend`; inside the opening, inside the eye (out of sight)
    tgt = np.where(s > 0, lidS * (1 - w) + Rface * w, er - 0.5)
    # the opening's floor: the eye; past the plica (an arc round the caruncle, hollow side to the cornea) the lake's floor
    # just under the lids' bed, the caruncle a swell of it
    e = (T - N) / np.linalg.norm(T - N); sl = (Q - N) @ e; vv = (Q - N) @ np.array([-e[1], e[0]]); C = N + e * P['caruncle_at']
    fold = 1 - sstep(P['plica_r'] - 0.7, P['plica_r'] + 0.7, np.linalg.norm(Q - C, axis=-1))
    cw, ch, chi = P['caruncle_seen']; q = ((sl - P['caruncle_at']) / (0.5 * cw)) ** 2 + (vv / (0.5 * ch)) ** 2
    swell = chi * np.clip(1 - q, 0, None) ** 1.5
    floor = er + (b - P['lake_dip'] * sstep(0, 0.8, -s)) * fold * (b > 0.02) + swell * sstep(-0.2, 0.6, -s)
    floor = np.maximum(floor, er)
    S = np.where(s > 0, lidS, floor)
    mat = np.where(s > 0, np.where(s < 1.0, 2, 1), np.where(swell > 0.05, 3, np.where(floor > er + 0.03, 4, 0))).astype(np.uint8)
    lm = dict(N=N3.tolist(), T=T3.tolist(), U=U3.tolist(), L=L3.tolist(), bed_lift_inner_mm=float(bn), bed_lift_outer_mm=float(bt))
    f32 = lambda a: a.astype(np.float32)
    return dict(az=az, el=el, s=f32(s), S=f32(S), w=f32(w), Rface=f32(Rface), tgt=f32(tgt), lidS=f32(lidS), floor=f32(floor), hold=f32(hold), miss=f32(missf), er=f32(er),
                bare=((s <= 0) & (floor <= er + 0.03)), mat=mat, up=up, lo=lo, lm=lm, moved=f32(tgt - Rface))


def loft_grid(face, m):
    """the lofted lids and the creator's face as one signed grid, on the face's own cells. The creator's skin is not cut:
    space is drawn in along each ray from the eyeball's centre until its first skin lies at its target (a smooth move, so
    the brow and the nose's wall stay whole), and the lid's own strip, the opening's floor and a skin over the creator's
    own opening are added to it."""
    from scipy.ndimage import distance_transform_edt as edt, gaussian_filter, map_coordinates
    nx, ny, nz = face.sdf.shape; out = np.empty_like(face.sdf); st = m['az'][1] - m['az'][0]
    xs, ys, zs = (face.lo[i] + np.arange(n) * face.h for i, n in enumerate((nx, ny, nz)))
    for i in range(0, nx, 16):
        X, Y, Z = np.meshgrid(xs[i:i + 16], ys, zs, indexing='ij'); r = np.sqrt(X * X + Y * Y + Z * Z) + 1e-9
        a = np.arctan2(X, Z); e = np.arcsin(Y / r); cc = np.stack([(e - m['el'][0]) / st, (a - m['az'][0]) / st]).reshape(2, -1)
        edge = np.minimum(m['az'][-1] - np.abs(a), m['el'][-1] - np.abs(e)); ok = (edge > 0) & (Z > -6)
        look = lambda f: map_coordinates(f, cc, order=1, mode='nearest').reshape(X.shape)
        s, w, R, tgt, lidS, floor, hold, miss = (look(m[k]) for k in ('s', 'w', 'Rface', 'tgt', 'lidS', 'floor', 'hold', 'miss'))
        bare = look(m['bare'].astype(np.float32)) > 0.5
        fade = sstep(0.0, math.radians(8), edge) * sstep(-6.0, -2.0, Z)      # the move dies out at the map's rim and behind the eye
        tgt = R + (tgt - R) * fade; dl = R - tgt; lam = np.maximum(2.5 * np.abs(dl), 6.0)
        rs = np.where(r <= tgt, r * R / np.maximum(tgt, 1e-6), r + dl * (1 - sstep(0, 1, (r - tgt) / lam)))      # where each point's skin comes from
        k = rs / r; v = map_coordinates(face.sdf, np.stack([(X * k - face.lo[0]) / face.h, (Y * k - face.lo[1]) / face.h, (Z * k - face.lo[2]) / face.h]).reshape(3, -1), order=1, mode='nearest').reshape(X.shape)
        v = np.where(ok, v, face.sdf[i:i + 16])
        lid = np.where(ok & (s > 0), r - (lidS - 1.5 * sstep(0.4 * hold, 1.6 * hold, s)), 1.0)      # the lid's own strip, sinking under the creator's skin past `hold`
        skin = np.where(ok & (s > 0) & (miss > 0.5), r - tgt, 1.0)
        flo = np.where(ok & (s <= 0) & ~bare, r - floor, 1.0)
        out[i:i + 16] = np.minimum(np.minimum(v, lid), np.minimum(skin, flo))
    ins = out < 0; d = (edt(~ins) - edt(ins)) * face.h      # true distances away from the skin; the fields' own values at it
    sdf = np.where(np.abs(out) < 0.45, out, np.sign(out) * np.maximum(np.abs(d), 0.45)).astype(np.float32)
    return dict(sdf=sdf, soft=gaussian_filter(sdf, face.P['blur']).astype(np.float32))


class Loft(Face):
    """the creator's face with its lids rebuilt: the lid's edge a curve through the measured landmarks, on the eye, the
    skin lofted from it out into the creator's own"""

    def __init__(self, geo, E, G, cache=None, P=None, L=None):
        Face.__init__(self, geo, cache, P); self.L = dict(LOFT, **(L or {})); self.E, self.G = E, G
        km = [self.key, sc.fn_key(loft_maps), sc.fn_key(eye_radius), sc.fn_key(hermite), self.L, E]
        face = Face.__new__(Face); face.__dict__.update(self.__dict__)      # (the creator's own skin, kept for the maps)
        self.face = face
        self.m = sc.cached(cache, 'loft-maps', km, lambda: loft_maps(face, E, G, self.L))
        g = sc.cached(cache, 'loft-grid', [km, sc.fn_key(loft_grid)], lambda: loft_grid(face, self.m))
        self.sdf, self.soft = g['sdf'], g['soft']; self.P = dict(self.P, conj=self.L['conj'])
        self.key = [km, sc.fn_key(loft_grid), sc.src_key(inspect.getsource(Loft))]

    def solid(self, p):
        from scipy.ndimage import map_coordinates
        m = self.m; r = np.linalg.norm(p, axis=1) + 1e-9; st = m['az'][1] - m['az'][0]
        cc = np.stack([(np.arcsin(p[:, 1] / r) - m['el'][0]) / st, (np.arctan2(p[:, 0], p[:, 2]) - m['az'][0]) / st])
        mat = map_coordinates(m['mat'], cc, order=0, mode='nearest'); S = map_coordinates(m['S'], cc, order=1, mode='nearest')
        return None, np.where(np.abs(r - S) < 0.6, mat, 1)

    def gauges(self, E, G):
        m, L = self.m, self.L; k = E['globe_r']
        def front(c):      # a curve of the map as the front view sees it, on the bed
            a, e = c[:, 0] / k, c[:, 1] / k; D = np.stack([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)], 1)
            return D * eye_radius(E, G, D)[:, None]
        def bends(c, sign):      # the share of the edge's length that bends the right way in the front view
            d1 = np.gradient(c[:, :2], axis=0); d2 = np.gradient(d1, axis=0); cr = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
            return float((np.sign(cr) == -sign).mean())
        u, l = front(m['up']), front(m['lo']); lm = m['lm']
        at = lambda c, d: c[np.argmin(np.abs(np.linalg.norm(m['up' if c is u else 'lo'] - m['up'][-1], axis=1) - d))]
        zone = (m['s'] > 0) & (m['w'] < 0.999) & (m['miss'] < 0.5)
        g = dict(landmarks=lm, fissure_width_mm=float(lm['N'][0] - lm['T'][0]), mrd1_mm=float(u[np.argmin(np.abs(u[:, 0])), 1]), mrd2_mm=float(-l[np.argmin(np.abs(l[:, 0])), 1]),
                 outer_corner_above_inner_mm=float(lm['T'][1] - lm['N'][1]), upper_peak_x_mm=float(u[np.argmax(u[:, 1]), 0]), lower_low_x_mm=float(l[np.argmin(l[:, 1]), 0]),
                 upper_bends_down_share=bends(u, 1.0), lower_bends_up_share=bends(l, -1.0),
                 opening_height_at_puncta_mm=float(at(u, 6.0)[1] - at(l, 6.5)[1]),
                 lid_edge_off_the_eye_mm=0.0,
                 creator_skin_moved_mm=dict(inward_max=float(-m['moved'][zone].min()), outward_max=float(m['moved'][zone].max()), median=float(np.median(m['moved'][zone]))),
                 creator_opening=Face.gauges(self.face, E, G))
        return g


CORNER = dict(
    caruncle_seen=[1.8, 3.7, 1.5],        # across, high, standing, mm: the middle of Valencia 2019's range (eye_lids.LID's)
    floor_lift=0.35,          # PROVISIONAL: the plica's edge this far to the cornea's side of the caruncle (the fold is 3 to 4 mm wide in all, PMC3566239), and its rolled edge's radius
    reach=5.0, reach_up=4.2,              # PROVISIONAL: the pocket lies within this of its tip, and no higher than this above it, mm
    basin=0.5, close_r=2.5,               # the pocket is found, not placed: skin this far under its surroundings, the surroundings bridged over this radius, mm
    conj=[0.74, 0.50, 0.46], caruncle=[0.62, 0.30, 0.28],
    # the modellers' form (docs/face/eye-catchlight-study.md, "How modellers build the caruncle"):
    swell_k=0.6,                          # PROVISIONAL: the caruncle and floor join the skin over this blend, mm (it is lid skin, not an added body)
    plica_arc=4.0,                        # the plica runs this far over the eyeball from the caruncle, mm (3 to 4 mm wide, PMC3566239)
    plica_k=1.0,                          # PROVISIONAL: the floor runs onto the eyeball over this blend, mm (the plica is a fold of the eye's own lining, not a shelf)
    plica_feather=0.6, plica_half=4.0, plica_tint=0.7, plica_h=0.1,      # PROVISIONAL: its leading edge fades over this many mm; half height; share of conjunctiva colour; thickness
    tear_up=0.267, tear_lo=0.339,         # tear meniscus height, upper and lower, mm (Wang, Palakuru and Aquavella 2008, Am J Ophthalmol 145:795, 36 eyes)
    tear_lake=0.6, lake_r=3.0,            # PROVISIONAL: the ribbon thickens to this within lake_r of the caruncle (the tear lake; no measured depth read)
)


def corner_parts(face, E, P):
    """the inner corner's pocket read off the head (a front depth map, 0.1 mm), and the parts set in it: the caruncle as
    a mound on the pocket's floor, sized to the pocket; the plica's rolled edge as an arc round it on the eye"""
    from scipy.ndimage import grey_closing, label
    h = 0.1; xs = np.arange(7.0, 19.01, h); ys = np.arange(-9.0, 4.01, h); X, Y = np.meshgrid(xs, ys)
    o = np.stack([X.ravel(), Y.ravel(), np.full(X.size, face.hi[2] - 0.5)], 1); d = np.tile([0, 0, -1.0], (len(o), 1))
    t = face.march(o, d, None, 0.2); zs = np.where(np.isfinite(t), o[:, 2] - t, -99.0).reshape(X.shape)
    r2 = X * X + Y * Y; ze = np.where(r2 < E['globe_r'] ** 2, np.sqrt(np.clip(E['globe_r'] ** 2 - r2, 0, None)), -99.0)
    z = np.maximum(zs, ze); on_eye = ze > zs      # what a front view sees: the skin or the eyeball
    n = int(P['close_r'] / h); yy, xx = np.mgrid[-n:n + 1, -n:n + 1]; depth = grey_closing(z, footprint=(xx * xx + yy * yy <= n * n)) - z
    lab, _ = label((depth > P['basin']) & ~on_eye & (X > 9.0)); sizes = np.bincount(lab.ravel()); sizes[0] = 0
    m_all = lab == int(np.argmax(sizes))
    # the basin runs on along the groove above the upper lid: keep only the corner's own triangle, within `reach` of its tip
    dp = m_all & (depth > 1.0); k0 = int(np.argmax(np.where(dp, X, -99))); tx, ty = X.ravel()[k0], Y.ravel()[k0]
    m_all &= ((X - tx) ** 2 + (Y - ty) ** 2 < P['reach'] ** 2) & (Y < ty + P['reach_up']) & (Y > ty - 1.2)
    m = m_all & (depth < 2.0) & (zs > -50)      # (deeper than 2 mm: the slit beside the eyeball, open to the socket; the floor bridges it)
    px, py, pz = X[m], Y[m], z[m]
    tip = np.array([px[np.argmax(px)], py[np.argmax(px)]]); cen = np.array([px.mean(), py.mean()])
    e = (cen - tip) / np.linalg.norm(cen - tip); v = np.array([-e[1], e[0]]); u_ = (px - tip[0]) * e[0] + (py - tip[1]) * e[1]; w_ = (px - tip[0]) * v[0] + (py - tip[1]) * v[1]
    L = float(u_.max()); core = depth[m] > 0.6 * depth[m].max()
    A = np.stack([px[core], py[core], np.ones(core.sum())], 1); pl = np.linalg.lstsq(A, pz[core], rcond=None)[0]      # the floor: z = pl . (x, y, 1)
    uc = 0.45 * L; band = np.abs(u_ - uc) < 0.3; wide = float(np.ptp(w_[band])) if band.any() else 2.0; wmid = float(w_[band].mean()) if band.any() else 0.0
    c2 = tip + e * uc + v * wmid; k = int(np.argmin((px - c2[0]) ** 2 + (py - c2[1]) ** 2)); stand = float(min(P['caruncle_seen'][2], depth[m][k] + 0.3))
    side = math.sqrt(m.sum() * h * h); a_al = float(min(0.5 * P['caruncle_seen'][0], 0.25 * side)); a_ac = float(min(0.5 * P['caruncle_seen'][1], 0.36 * side))      # (sized to the pocket: it must leave floor round it)
    zf = float(pl @ [c2[0], c2[1], 1.0]); car = dict(c=[float(c2[0]), float(c2[1]), zf - 0.25 * stand / 0.75], e=e.tolist(), v=v.tolist(), ax=[a_al, a_ac, stand / 0.75])
    return dict(car=car, plane=pl.tolist(), tip=tip.tolist(), length=L, width=wide, depth_max=float(depth[m].max()), area_mm2=float(m.sum() * h * h),
                slit_area_mm2=float((m_all & ~m).sum() * h * h), mask=m_all, x0=float(xs[0]), y0=float(ys[0]), h=h)


class Corner(Face):
    """the head with the inner corner's parts set into its pocket (the caruncle, the plica's edge, the pocket's floor
    as conjunctiva). Material is only added: no skin is moved."""

    def __init__(self, geo, E, cache=None, P=None, C=None):
        Face.__init__(self, geo, cache, P); self.C = dict(CORNER, **(C or {})); face = Face.__new__(Face); face.__dict__.update(self.__dict__); self.face = face
        kc = [self.key, sc.fn_key(corner_parts), self.C, E['globe_r']]
        self.R0 = E['globe_r']; self.C['sclera'] = list(E['sclera']); self.parts = sc.cached(cache, 'corner-parts', kc, lambda: corner_parts(face, E, self.C))
        g = sc.cached(cache, 'corner-grid', [kc, sc.src_key(inspect.getsource(Corner))], self._grid)
        self.sdf, self.soft = g['sdf'], g['soft']; self.P = dict(self.P, conj=self.C['conj'], caruncle=self.C['caruncle'])
        self.key = [kc, sc.src_key(inspect.getsource(Corner))]

    def _car(self, p):
        c = self.parts['car']; q = p - np.array(c['c']); e, v = np.array(c['e']), np.array(c['v'])
        k = np.sqrt(((q[:, :2] @ e) / c['ax'][0]) ** 2 + ((q[:, :2] @ v) / c['ax'][1]) ** 2 + (q[:, 2] / c['ax'][2]) ** 2)
        return (k - 1) * min(c['ax'])      # about mm from the mound's surface

    def plica(self, p):
        """the plica's share at points on the eyeball, 0 to 1: a thin sheet from the caruncle `plica_arc` over the white,
        its leading edge an arc about the gaze axis (so concave to the cornea) faded over `plica_feather`. It is drawn by
        shading (colour and a slight tilt), not relief: the modellers' flap with a transparent leading edge"""
        C = self.C; c = np.array(self.parts['car']['c']); R = self.R0
        th = np.arctan2(np.hypot(p[:, 0], p[:, 1]), p[:, 2]); thc = math.atan2(math.hypot(c[0], c[1]), c[2])
        e0 = thc - C['plica_arc'] / R
        return np.where(p[:, 0] > 0, sstep(e0, e0 + C['plica_feather'] / R, th) * sstep(C['plica_half'], 0.6 * C['plica_half'], np.abs(p[:, 1] - c[1])), 0.0)

    def plica_normal(self, p, n):
        """the eyeball's normal tilted by the sheet's thickness (plica_h times its share)"""
        h = 0.05; g = np.stack([self.plica(p + h * e) - self.plica(p - h * e) for e in np.eye(3)], 1) * (self.C['plica_h'] / (2 * h))
        m = n - (g - np.einsum('ij,ij->i', g, n)[:, None] * n); return m / np.linalg.norm(m, axis=1, keepdims=True)

    def tear_k(self, p):
        C = self.C; c = np.array(self.parts['car']['c'])
        k = np.where(p[:, 1] > c[1] + 1.0, C['tear_up'], C['tear_lo'])
        return k + (C['tear_lake'] - k) * sstep(C['lake_r'], 0.5 * C['lake_r'], np.linalg.norm(p - c, axis=1))

    def tear(self, p, eye_d, soft=False):
        """the tear ribbon's field: the skin and the eye (eye_d, mm outside the eye's surface) joined by a concave fillet
        whose height up each is the meniscus height. Negative inside skin, eye or tear"""
        a = self.value(p, soft); k = self.tear_k(p); h = np.clip(k - np.abs(a - eye_d), 0, None) / k
        return np.minimum(a, eye_d) - 0.25 * h * h * k

    def _mask(self, p):
        """the pocket's outline at p's front-view place, 0 to 1, its edge softened over 0.3 mm"""
        from scipy.ndimage import map_coordinates, gaussian_filter
        m = self.parts
        if not hasattr(self, '_mk'): self._mk = gaussian_filter(np.asarray(m['mask'], np.float32), 0.3 / m['h'])
        return map_coordinates(self._mk, np.stack([(p[:, 1] - m['y0']) / m['h'], (p[:, 0] - m['x0']) / m['h']]), order=1, mode='constant')

    def _zfloor(self, p):
        pl = self.parts['plane']; return pl[0] * p[:, 0] + pl[1] * p[:, 1] + pl[2] + self.C['floor_lift']

    def _floor(self, p):
        """the pocket's floor carried across the slit beside the eyeball (solid under the floor's plane, inside the
        pocket's outline), and run onto the eyeball in one curve: the plica's body"""
        out = (0.5 - self._mask(p)) * 2.0; f = np.maximum(p[:, 2] - self._zfloor(p), out); e = np.maximum(np.linalg.norm(p, axis=1) - self.R0, out)
        k = self.C['plica_k']; h = np.clip(k - np.abs(f - e), 0, None) / k
        return np.minimum(f, e) - 0.25 * h * h * k

    def albedo(self, p):
        """the corner's colour at skin points, blended: conjunctiva on the floor, paling to the white where it runs onto
        the eyeball; the caruncle's red fading into it. None of it has an edge"""
        C = self.C; n = len(p); skin = np.tile(np.array(self.P['skin'], float), (n, 1)); white = np.array(C['sclera']); conj = np.array(C['conj'])
        wf = np.clip(self._mask(p) * 1.4 - 0.2, 0, 1) * sstep(0.5, 0.0, p[:, 2] - self._zfloor(p))
        near = sstep(0.0, 0.6, np.linalg.norm(p, axis=1) - self.R0)[:, None]; cj = white[None] * (1 - near) + conj[None] * near
        a = skin * (1 - wf)[:, None] + cj * wf[:, None]; wc = sstep(0.35, -0.05, self._car(p))[:, None]
        return a * (1 - wc) + np.array(C['caruncle'])[None] * wc

    def _grid(self):
        from scipy.ndimage import gaussian_filter
        f = self.face; sdf = f.sdf.copy(); c = np.array(self.parts['car']['c']); lo = np.floor((c - 8.0 - f.lo) / f.h).astype(int); hi = np.ceil((c + 8.0 - f.lo) / f.h).astype(int)
        lo = np.maximum(lo, 0); hi = np.minimum(hi, np.array(sdf.shape))
        G = np.stack(np.meshgrid(*[f.lo[i] + np.arange(lo[i], hi[i]) * f.h for i in range(3)], indexing='ij'), -1).reshape(-1, 3)
        def smin(a, b, k):
            h = np.clip(k - np.abs(a - b), 0, None) / k; return np.minimum(a, b) - 0.25 * h * h * k
        k = self.C['swell_k']; sl = tuple(slice(a, b) for a, b in zip(lo, hi))
        add = smin(self._car(G), self._floor(G), k).reshape(hi - lo)      # the caruncle swells out of the floor
        sdf[sl] = smin(sdf[sl], add, k)                                   # and both run into the lids' skin
        return dict(sdf=sdf, soft=gaussian_filter(sdf, f.P['blur']).astype(np.float32))

    def solid(self, p):
        """the material at p: 3 caruncle, 4 conjunctiva (the plica, the pocket's floor), else skin"""
        from scipy.ndimage import map_coordinates
        m = self.parts; mk = map_coordinates(m['mask'].astype(np.float32), np.stack([(p[:, 1] - m['y0']) / m['h'], (p[:, 0] - m['x0']) / m['h']]), order=1, mode='constant') > 0.5
        pl = m['plane']; low = p[:, 2] < pl[0] * p[:, 0] + pl[1] * p[:, 1] + pl[2] + 0.5 + self.C['floor_lift']      # (the floor, not the lids' edges over it)
        mat = np.where(mk & low, 4, 1)
        return None, np.where(self._car(p) < 0.12, 3, mat)

    def gauges(self, E, G):
        g = Face.gauges(self.face, E, G); m = self.parts
        g['corner'] = dict(pocket_tip_xy=m['tip'], pocket_length_mm=m['length'], pocket_width_mm=m['width'], pocket_depth_max_mm=m['depth_max'], pocket_area_mm2=m['area_mm2'], slit_beside_the_eyeball_mm2=m['slit_area_mm2'],
                           caruncle_centre=m['car']['c'], caruncle_half_axes_mm=m['car']['ax'], caruncle_seen_mm=[2 * m['car']['ax'][0], 2 * m['car']['ax'][1], 0.75 * m['car']['ax'][2]],
                           caruncle_norm_mm=self.C['caruncle_seen'])
        return g


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('geo'); ap.add_argument('out'); ap.add_argument('--cache', default=None); ap.add_argument('--loft', action='store_true'); ap.add_argument('--corner', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); t0 = time.time()
    import eye_trace
    G = eye_trace.geometry(eye_trace.EYE); cache = a.cache or os.path.join(a.out, 'cache')
    Fc = Loft(a.geo, eye_trace.EYE, G, cache) if a.loft else Corner(a.geo, eye_trace.EYE, cache) if a.corner else Face(a.geo, cache)
    tag = 'loft' if a.loft else 'corner' if a.corner else 'face'
    g = Fc.gauges(eye_trace.EYE, G); Fc.section_sheet(eye_trace.EYE, G, os.path.join(a.out, tag + '-sections.png'))
    g['seconds'] = dict(sc.report(), total='%.1f s' % (time.time() - t0))
    json.dump(g, open(os.path.join(a.out, tag + ('-opening.json' if tag == 'face' else '.json')), 'w'), indent=1); print(json.dumps(g, indent=1))
