"""Light features of every strand node, for picking the denoiser's light guides (John 2026-12-19: "Rethink the sampling
how should we pick guides").

    python3 tools/hair/hair_rt_light_features.py SCENE_DIR      # writes SCENE_DIR/light_feat.npz (cached on its inputs)

The bounced light at a point in hair is set by how much hair lies between it and the light, not by which lock the
groom put it in. Dual scattering (Zinke et al. 2008, "Dual scattering approximation for fast multiple scattering in
hair") writes the global multiple scattering at x as the forward-scattered transmittance along the shadow ray from the
light to x, a function of the number of fibres crossed; deep opacity maps (Kim and Neumann 2001, "Opacity shadow
maps"; Yuksel and Keyser 2008, "Deep opacity maps") store that optical depth on a grid. Here:
- the hair is splatted into a VOX_MM grid as extinction: each fibre piece adds its projected area 2 r dl, times pi/4
  for random orientation, per voxel volume; the head and body triangles add an opaque shell (HEAD_SIGMA per mm);
- tau_sun: the optical depth from each node toward the sun;
- tau_sky: the optical depth averaged over SKY_DIRS directions of the upper hemisphere (the sky lights the hair from
  all of it), and tau_out the smallest of them (the shortest way out of the hair);
- the node's own absorption sigma_a (its colour) and position.
Computed on every NODE_STEP-th node and interpolated along the strand.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy.ndimage import map_coordinates

VOX_MM = 2.0            # DRAFT: about two neighbour spacings (0.61 mm median) times the lock width scale
HEAD_SIGMA = 5.0        # per mm: the head shell stops the light within a voxel
MARCH_MM = 2.0
MARCH_MAX_MM = 420.0
NODE_STEP = 4
SKY_DIRS = 8            # ring at 45 degrees elevation, plus the zenith below


def sky_dirs():
    d = [np.array([0.0, 0.0, 1.0])]
    for k in range(SKY_DIRS - 1):
        a = 2 * np.pi * k / (SKY_DIRS - 1)
        d.append(np.array([np.cos(a) * 0.7071, np.sin(a) * 0.7071, 0.7071]))
    return np.array(d)


def optical_depth(sig, lo, pts, d):
    """integral of the extinction from pts along unit direction d, to the grid's edge"""
    tau = np.zeros(len(pts))
    n = int(MARCH_MAX_MM / MARCH_MM)
    for k in range(1, n + 1):
        q = (pts + d * (k * MARCH_MM) - lo) / VOX_MM
        inside = ((q >= 0) & (q <= np.array(sig.shape) - 1)).all(1)
        if not inside.any():
            break
        v = map_coordinates(sig, q[inside].T, order=1, mode='constant')
        tau[inside] += v * MARCH_MM
    return tau


def forward_table(js):
    """the per-crossing forward share a_f(sigma_a) from hair_rt's own Chiang BSDF"""
    import subprocess
    rt = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../solvers/hair/hair_rt/target/release/hair_rt'))
    hp = js['hair']
    sg = [0.0] + list(np.geomspace(0.01, 12.8, 22))
    out = subprocess.run([rt, '--forward-albedo', str(hp['eta']), str(hp['beta_m']), str(hp['beta_n']), str(hp['alpha_deg'])]
                         + ['%.5f' % x for x in sg], capture_output=True, text=True, check=True).stdout
    t = np.array(json.loads(out))
    return t[:, 0], t[:, 1]


def transmittance_grid(sdir, js):
    """hair_tau.f32: per channel, the hair's forward-scattering loss per mm, sum over fibre pieces of
    2 r dl pi/4 (1 - a_f(sigma_a)) / voxel volume. Light crossing n fibres keeps a_f^n; with n Poisson in the optical
    depth tau, the mean is exp(-tau (1 - a_f)) (dual scattering's forward transmittance, Zinke et al. 2008). The
    VOX_MM grid is below the sun's penumbra (8 degrees half-angle: 2.8 mm at 20 mm from the hair), and splatting keeps
    each ray's integral, so the grid needs no sheet-aligned kernel for shadows."""
    f = js['files']
    P = np.fromfile(os.path.join(sdir, f['crv_p']), np.float32).reshape(-1, 3).astype(float)
    cs = np.fromfile(os.path.join(sdir, f['crv_start']), np.uint32).astype(np.int64)
    R = np.fromfile(os.path.join(sdir, f['crv_r']), np.float32).astype(float)
    SIG = np.fromfile(os.path.join(sdir, f['crv_sig']), np.float32).reshape(-1, 3).astype(float)
    nS = len(cs) - 1; M = int(cs[1] - cs[0])
    lo = P.min(0) - 4 * VOX_MM
    shape = tuple(int(x) for x in np.ceil((P.max(0) + 4 * VOX_MM - lo) / VOX_MM).astype(int) + 1)
    sg_t, af_t = forward_table(js)
    A, B = P.reshape(nS, M, 3)[:, :-1], P.reshape(nS, M, 3)[:, 1:]
    S = 0.5 * (SIG.reshape(nS, M, 3)[:, :-1] + SIG.reshape(nS, M, 3)[:, 1:])
    dl = np.linalg.norm(B - A, axis=2)
    grid = np.zeros((3,) + shape, np.float32)
    nsub = 4
    for c in range(3):
        loss = 1.0 - np.interp(S[..., c], sg_t, af_t)
        w = (2 * R[:, None] * dl * np.pi / 4 * loss / nsub).ravel()
        for k in range(nsub):
            q = A + (B - A) * ((k + 0.5) / nsub)
            idx = np.round((q.reshape(-1, 3) - lo) / VOX_MM).astype(int)
            np.add.at(grid[c], tuple(idx.T), w)
    grid /= VOX_MM ** 3
    # stored x fastest for the tracer: index ((c * nz + k) * ny + j) * nx + i
    np.ascontiguousarray(grid.transpose(0, 3, 2, 1)).astype('<f4').tofile(os.path.join(sdir, 'hair_tau.f32'))
    js['hair_tau'] = dict(file='hair_tau.f32', lo=[float(x) for x in lo], vox=VOX_MM, shape=list(shape))
    json.dump(js['hair_tau'], open(os.path.join(sdir, 'hair_tau.json'), 'w'))
    json.dump(js, open(os.path.join(sdir, 'scene.json'), 'w'), indent=1)
    return dict(shape=list(shape), a_f=dict(zip([round(float(x), 3) for x in sg_t[::4]], [round(float(x), 3) for x in af_t[::4]])))


def main():
    sdir = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == '--trans':
        js = json.load(open(os.path.join(sdir, 'scene.json')))
        print(json.dumps(transmittance_grid(sdir, js))); return
    js = json.load(open(os.path.join(sdir, 'scene.json')))
    f = js['files']
    key = hashlib.sha1(json.dumps([os.path.getsize(os.path.join(sdir, f[k])) for k in ('crv_p', 'tri_v', 'crv_r')]
                                  + [js['light']['sun_dir'], VOX_MM, HEAD_SIGMA, MARCH_MM, NODE_STEP, SKY_DIRS, 1]).encode()).hexdigest()[:12]
    out = os.path.join(sdir, 'light_feat.npz')
    if os.path.exists(out) and str(np.load(out)['key']) == key:
        print('light features cached', out); return
    t0 = time.time()
    P = np.fromfile(os.path.join(sdir, f['crv_p']), np.float32).reshape(-1, 3).astype(float)
    cs = np.fromfile(os.path.join(sdir, f['crv_start']), np.uint32).astype(np.int64)
    R = np.fromfile(os.path.join(sdir, f['crv_r']), np.float32).astype(float)
    SIG = np.fromfile(os.path.join(sdir, f['crv_sig']), np.float32).reshape(-1, 3).astype(float)
    TV = np.fromfile(os.path.join(sdir, f['tri_v']), np.float32).reshape(-1, 3).astype(float)
    TF = np.fromfile(os.path.join(sdir, f['tri_f']), np.uint32).reshape(-1, 3).astype(np.int64)
    nS = len(cs) - 1; M = int(cs[1] - cs[0])
    assert (np.diff(cs) == M).all()
    lo = np.minimum(P.min(0), TV.min(0)) - 4 * VOX_MM
    hi = np.maximum(P.max(0), TV.max(0)) + 4 * VOX_MM
    shape = tuple(np.ceil((hi - lo) / VOX_MM).astype(int) + 1)
    sig = np.zeros(shape)
    # hair: segment midpoints carry 2 r dl pi/4 of projected area
    A, B = P.reshape(nS, M, 3)[:, :-1], P.reshape(nS, M, 3)[:, 1:]
    dl = np.linalg.norm(B - A, axis=2)
    nsub = 4
    for k in range(nsub):
        q = A + (B - A) * ((k + 0.5) / nsub)
        idx = np.round((q.reshape(-1, 3) - lo) / VOX_MM).astype(int)
        w = (2 * R[:, None] * dl * np.pi / 4 / nsub).ravel()
        np.add.at(sig, tuple(idx.T), w)
    sig /= VOX_MM ** 3
    hair_sig = sig.copy()
    # head and body: an opaque shell
    a, b, c = TV[TF[:, 0]], TV[TF[:, 1]], TV[TF[:, 2]]
    rng = np.random.default_rng(1)
    for _ in range(6):
        u, v = rng.random(len(TF)), rng.random(len(TF))
        m = u + v > 1; u[m], v[m] = 1 - u[m], 1 - v[m]
        q = a + (b - a) * u[:, None] + (c - a) * v[:, None]
        idx = np.round((q - lo) / VOX_MM).astype(int)
        sig[tuple(idx.T)] = np.maximum(sig[tuple(idx.T)], HEAD_SIGMA)
    for q in (a, b, c):
        idx = np.round((q - lo) / VOX_MM).astype(int)
        sig[tuple(idx.T)] = np.maximum(sig[tuple(idx.T)], HEAD_SIGMA)
    t1 = time.time()
    sel = np.arange(0, M, NODE_STEP)
    if sel[-1] != M - 1:
        sel = np.append(sel, M - 1)
    pts = P.reshape(nS, M, 3)[:, sel].reshape(-1, 3)
    sun = np.array(js['light']['sun_dir'], float); sun /= np.linalg.norm(sun)
    # start each march one voxel out, so a node does not count its own voxel twice over
    tau_sun = optical_depth(sig, lo, pts, sun)
    dirs = sky_dirs()
    taus = np.stack([optical_depth(sig, lo, pts, d) for d in dirs], 1)
    local = map_coordinates(hair_sig, ((pts - lo) / VOX_MM).T, order=1)
    t2 = time.time()

    def along(x):                           # interpolate the sampled nodes back to every node
        x = x.reshape(nS, len(sel), *x.shape[1:])
        s_all = np.arange(M)
        return np.stack([np.stack([np.interp(s_all, sel, x[i, :, j]) for j in range(x.shape[2])], 1) if x.ndim == 3
                         else np.interp(s_all, sel, x[i]) for i in range(nS)])
    tau_sun_a = along(tau_sun)
    tau_sky_a = along(-np.log(np.exp(-taus).mean(1)))        # the sky's mean transmittance, as an optical depth
    tau_out_a = along(taus.min(1))
    local_a = along(local)
    np.savez_compressed(out, key=key, tau_sun=tau_sun_a.astype(np.float32), tau_sky=tau_sky_a.astype(np.float32),
                        tau_out=tau_out_a.astype(np.float32), density=local_a.astype(np.float32),
                        sig=SIG.reshape(nS, M, 3).astype(np.float32), pos=P.reshape(nS, M, 3).astype(np.float32))
    print(json.dumps(dict(grid=[int(x) for x in shape], splat_s=round(t1 - t0, 1), march_s=round(t2 - t1, 1), total_s=round(time.time() - t0, 1),
                          tau_sun_pct=np.percentile(tau_sun, [10, 50, 90]).round(2).tolist(),
                          tau_sky_pct=np.percentile(-np.log(np.exp(-taus).mean(1)), [10, 50, 90]).round(2).tolist())))


if __name__ == '__main__':
    main()
