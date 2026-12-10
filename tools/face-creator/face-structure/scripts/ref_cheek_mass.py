# The cheek's front from the cheekbone down to the jaw, filled out as one convex mass (John 2026-12-10: two long lines
# from the cheekbone to the jaw on both cheeks, "read how you get the clean lines there and why your fat did not").
# The creator's cheek is convex across (horizontal cuts: under 0.4 mm short of convex) but wavy down: in vertical cuts
# 28-47 mm out it is hollow at y 62-72 (between the malar mound and the mouth-level bulge) and at y 35-40 (above the jaw,
# the labiomandibular groove), with a bump between; under the key light the waves end at the cheek's turn as the long
# lines. A young cheek is one convex sweep from the lower lid over the malar mound down to the mouth's level and the jaw
# (the youthful ogee; the labiomandibular fold and the hollow under the malar fat come with age as the fat pads deflate
# and descend: Rohrich and Pessa 2007, the fat compartments; Proko, planes of the head: the front and side planes meet
# along one convex turn from the cheekbone to the jaw's corner). Sculptors add such volume as masses and carve the
# planes' meeting into one curve (anatomy4sculptors, Forming the head). Here the mass is the least convex fill: in each
# vertical section the surface's upper convex envelope (the deficit is the lower malar, buccal and jowl fat a young face
# keeps), low-passed and faded out over the region's border. Only ever adds (the v26 fill took 1.1 mm away).
#   python3 ref_cheek_mass.py COMPOSED.npz OUT.npz
import numpy as np, sys, os, json, hashlib, time, trimesh
from scipy.ndimage import gaussian_filter, map_coordinates
IN, OUT = sys.argv[1:3]
P = dict(X=(16.0, 52.0), XFADE=(22.0, 32.0, 46.0, 52.0), Y=(26.0, 92.0), YFADE=5.0, RES=0.25, SMOOTH=1.5, SMOOTHX=3.0, LIP=(26.0, 8.0), LIPFADE=6.0, ZMIN=30.0)      # (round 3. Round 1: envelope from x 24, faded over 24-28 mm: a 1.6 mm wall beside the lower lip. Round 2: envelope from x 14: it bridged the lower lip to the chin and filled under the lip 3 mm. Here the mass ramps in from 22 to 32 mm out (the vertices from 16 take it, so the ramp's foot has no cut; round 3a cut at 22 and printed a line), the deficit is low-passed across (3 mm) and ramps in over 20-31 mm and 6 mm from the lip's outline, so the labiomandibular groove is filled by a ramp, not a wall)
CACHE = os.environ.get('CHEEKMASS_CACHE', '/mnt/project-files/face-sculpt-study/cache/cheekmass'); os.makedirs(CACHE, exist_ok=True)
CODE = hashlib.sha1(open(__file__, 'rb').read()).hexdigest()[:10]
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def env(x, z):
    ok = np.isfinite(z); out = np.full(z.shape, np.nan)
    if ok.sum() < 3: return out
    H = []
    for p in zip(x[ok], z[ok]):
        while len(H) >= 2 and (H[-1][0] - H[-2][0]) * (p[1] - H[-2][1]) - (H[-1][1] - H[-2][1]) * (p[0] - H[-2][0]) >= 0: H.pop()
        H.append(p)
    hx, hz = np.array(H).T; out[ok] = np.interp(x[ok], hx, hz); return out
if __name__ == '__main__':
    t0 = time.time(); d = dict(np.load(IN)); V = d['V'].astype(float); F = d['F']
    key = hashlib.sha1(open(IN, 'rb').read() + json.dumps([P, CODE]).encode()).hexdigest()[:16]; cf = os.path.join(CACHE, 'mass_' + key + '.npz')
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from zbuf import raster
    r = P['RES']; xs = np.arange(P['X'][0] - 6, P['X'][1] + 2, r) + r / 2; ys = np.arange(P['Y'][0] - 6, P['Y'][1] + 6, r) + r / 2
    if os.path.exists(cf): dz = np.load(cf)['dz']; st = 'cached'
    else:
        fk = (V[F][:, :, 0] > 0).all(1) & (V[F][:, :, 2] > P['ZMIN']).all(1)
        buf = np.full((len(ys), len(xs)), -1e9); lab = np.zeros(buf.shape, np.int8)
        raster(V, F[fk], xs[0] - r / 2, xs[-1] + r / 2, ys[0] - r / 2, ys[-1] + r / 2, r, buf, 1, lab)
        Z = np.where(lab > 0, buf, np.nan)[::-1]
        sy = (ys >= P['Y'][0]) & (ys <= P['Y'][1]); D = np.zeros(Z.shape)
        for j in range(len(xs)):
            e = env(ys[sy], Z[sy, j]) - Z[sy, j]; D[sy, j] = np.nan_to_num(e)
        D = gaussian_filter(D, (P['SMOOTH'] / r, P['SMOOTHX'] / r))
        a, b, c, e_ = P['XFADE']; GX, GY = np.meshgrid(xs, ys)
        W = ss(a, b, GX) * (1 - ss(c, e_, GX)) * ss(P['Y'][0], P['Y'][0] + P['YFADE'], GY) * (1 - ss(P['Y'][1] - P['YFADE'], P['Y'][1], GY))
        # (the lips and the mouth's corner are not cheek: the mass fades out over 5 mm from the lip outline, so the corner keeps
        # its own small pit and no wall forms beside the lip; round 1 faded over 4 mm at x 24-28 and stood a 1.6 mm wall there)
        from scipy.ndimage import distance_transform_edt
        lip = np.hypot(GX / P['LIP'][0], (GY - 50.0) / P['LIP'][1]) < 1
        W *= ss(0.0, P['LIPFADE'], distance_transform_edt(~lip) * r)
        from scipy.ndimage import distance_transform_edt
        dz = np.maximum(D, 0) * W; np.savez_compressed(cf, dz=dz); st = round(time.time() - t0, 1)
    N = trimesh.Trimesh(V, F, process=False).vertex_normals; ax = np.abs(V[:, 0])
    m = (ax > P['X'][0]) & (ax < P['X'][1]) & (V[:, 1] > P['Y'][0]) & (V[:, 1] < P['Y'][1]) & (V[:, 2] > P['ZMIN']) & (N[:, 2] > 0.05)
    add = map_coordinates(dz, [(V[m, 1] - ys[0]) / r, (ax[m] - xs[0]) / r], order=1)
    V2 = V.copy(); V2[m, 2] += add; d['V'] = V2; np.savez_compressed(OUT, **d)
    print(json.dumps(dict(stage=st, added_max=float(add.max()), added_mean=float(add.mean()), volume_ml_side=float(dz.sum() * r * r / 1000), params=P)))
