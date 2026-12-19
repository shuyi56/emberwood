"""Hair swatches for hair_rt and Cycles: the same fibres, absorption and light in both, read back as CIELAB.

    python3 tools/hair/hair_rt_swatch.py OUT [--spp 64] [--fit-natural]     # writes OUT/scene (hair_rt), OUT/swatch.npz
                                                                             # (for blender/hair/hair_rt_swatch.py), renders
                                                                             # hair_rt, prints L*a*b* per patch
    python3 tools/hair/hair_rt_swatch.py OUT --compare CYCLES.json           # hair_rt against the Cycles patch means

Each patch is a 20 x 30 mm swatch of straight vertical fibres (HAIR_R_MM), LAYERS deep (hex-staggered, 1.2 diameters
apart), so it is optically thick like a lock lying flat. Beside the patches a white Lambert card (albedo 1) sets the
reference white: L* = 116 f(Y / Y_white) - 16 under the same light (CIE 1976). The light is a sun (8 deg half angle)
at LIGHT0 and a uniform grey sky, so a renderer's sky model does not enter the comparison.

--fit-natural adds patches of eumelanin-dominated hair for the natural root: sigma_a = ce * EU + cp * PHEO (pbrt-v3's
SigmaAFromConcentration coefficients, the ones hair_blonde.py uses), with the trace pheomelanin of brown hair (Ito et
al. 2011, Pigment Cell Melanoma Res 24(4): brown hair has eumelanin falling from black to blond and "a trace but
constant level of pheomelanin"), so ce can be read off for the measured dark brown, L* 15.15 (NATURAL_TONE).
"""
import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RT = os.path.normpath(os.path.join(HERE, '../solvers/hair/hair_rt'))
HAIR_R_MM = 0.035
LAYERS = 12
EU = np.array([0.419, 0.697, 1.37])
PHEO = np.array([0.187, 0.4, 1.05])
CP_TRACE = 0.05             # DRAFT: a trace of pheomelanin (Ito 2011 gives it as trace and constant, no number here)
PATCHES = [('lengths', (0.002, 0.011, 0.029)), ('ends', (0.001, 0.007, 0.020)), ('root band now', (0.039, 0.085, 0.135)),
           ('creator natural', (0.323, 0.604, 1.385))]
NATURAL_CE = [0.8, 1.3, 2.0, 3.0, 4.5]
LIGHT = (-0.12, -0.65, 0.75)
SUN_E, SKY = 3.0, 0.5


def lab(rgb, white):
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    XYZ = M @ np.asarray(rgb); W = M @ np.asarray(white)
    f = lambda t: np.where(t > 216 / 24389, np.cbrt(t), (24389 / 27 * t + 16) / 116)  # noqa: E731
    fx, fy, fz = f(XYZ / W)
    return np.array([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)])


def build(out, patches):
    os.makedirs(os.path.join(out, 'scene'), exist_ok=True)
    pts, sig, start, rad, boxes = [], [], [0], [], []
    W, Hh, gap = 20.0, 30.0, 6.0
    step = 2 * HAIR_R_MM * 1.2
    nper = int(W / step)
    for k, (_, s) in enumerate(patches):
        x0 = k * (W + gap)
        for L in range(LAYERS):
            y = L * step * 0.866
            for i in range(nper):
                x = x0 + i * step + (step / 2 if L % 2 else 0)
                P = np.stack([np.full(8, x), np.full(8, y), np.linspace(Hh, 0, 8)], 1)
                pts.append(P); sig.append(np.tile(s, (8, 1))); start.append(start[-1] + 8); rad.append(HAIR_R_MM)
        boxes.append((x0 + 3, x0 + W - 3, 8, Hh - 8))
    xw = len(patches) * (W + gap)
    # the white card, facing -y (the camera), behind nothing
    V = np.array([[xw, -1, 0], [xw + W, -1, 0], [xw + W, -1, Hh], [xw, -1, Hh]], np.float32)
    F = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)
    boxes.append((xw + 3, xw + W - 3, 8, Hh - 8))
    pts = np.concatenate(pts).astype(np.float32); sig = np.concatenate(sig).astype(np.float32)
    sd = os.path.join(out, 'scene')
    V.tofile(os.path.join(sd, 'tri_v.f32')); F.tofile(os.path.join(sd, 'tri_f.u32'))
    np.ones((4, 3), np.float32).tofile(os.path.join(sd, 'tri_c.f32'))
    pts.tofile(os.path.join(sd, 'crv_p.f32')); sig.tofile(os.path.join(sd, 'crv_sig.f32'))
    np.array(start, np.uint32).tofile(os.path.join(sd, 'crv_start.u32')); np.array(rad, np.float32).tofile(os.path.join(sd, 'crv_r.f32'))
    box = [-4.0, xw + W + 4, -4.0, Hh + 4]
    return pts, sig, np.array(start), np.array(rad), V, F, box, boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--spp', type=int, default=64); ap.add_argument('--fit-natural', action='store_true')
    ap.add_argument('--compare', default=None); ap.add_argument('--px-per-mm', type=float, default=4.0)
    a = ap.parse_args()
    patches = list(PATCHES)
    if a.fit_natural:
        patches += [('natural ce %.1f' % c, tuple(c * EU + CP_TRACE * c * PHEO)) for c in NATURAL_CE]
    pts, sig, start, rad, V, F, box, boxes = build(a.out, patches)
    L = np.array(LIGHT) / np.linalg.norm(LIGHT)
    om = 2 * math.pi * (1 - math.cos(math.radians(8.0)))
    w = int((box[1] - box[0]) * a.px_per_mm); h = int((box[3] - box[2]) * a.px_per_mm)
    js = dict(files=dict(tri_v='tri_v.f32', tri_f='tri_f.u32', tri_c='tri_c.f32', crv_p='crv_p.f32', crv_sig='crv_sig.f32',
                         crv_start='crv_start.u32', crv_r='crv_r.f32'),
              spp=a.spp, max_depth=64, seed=3,
              camera=dict(forward=[0, 1.0, 0], up=[0, 0, 1.0], box=box, w=w, h=h),
              light=dict(sun_dir=list(L), sun_radiance=[SUN_E / om] * 3, sun_half_deg=8.0, sky_top=[SKY] * 3,
                         sky_horizon=[SKY] * 3, ground=[SKY] * 3),
              hair=dict(eta=1.55, beta_m=0.3, beta_n=0.3, alpha_deg=2.0))
    json.dump(js, open(os.path.join(a.out, 'scene', 'scene.json'), 'w'), indent=1)
    np.savez(os.path.join(a.out, 'swatch.npz'), p=pts, sig=sig, start=start, r=rad, tri_v=V, tri_f=F, box=np.array(box),
             patch_boxes=np.array(boxes), light=L, sun_e=SUN_E, sky=SKY, w=w, h=h, names=np.array([p[0] for p in patches]))
    subprocess.run(['cargo', 'build', '--release', '-q'], cwd=RT, check=True)
    raw = os.path.join(a.out, 'hair_rt')
    subprocess.run([os.path.join(RT, 'target/release/hair_rt'), os.path.join(a.out, 'scene'), raw], check=True)
    img = np.fromfile(raw + '.rgb.f32', np.float32).reshape(h, w, 3).astype(float)

    def mean(b):
        i0 = int((b[0] - box[0]) * a.px_per_mm); i1 = int((b[1] - box[0]) * a.px_per_mm)
        j0 = int((box[3] - b[3]) * a.px_per_mm); j1 = int((box[3] - b[2]) * a.px_per_mm)
        return img[j0:j1, i0:i1].reshape(-1, 3).mean(0)
    white = mean(boxes[-1])
    rep = {}
    for (name, s), b in zip(patches, boxes):
        m = mean(b); rep[name] = dict(sigma=[round(x, 4) for x in s], rgb=m.round(4).tolist(), lab=lab(m, white).round(1).tolist())
    rep['white'] = white.round(4).tolist()
    if a.compare:
        cy = json.load(open(a.compare))
        for name in rep:
            if name in cy and name != 'white':
                c = np.array(cy[name]['lab']); r = np.array(rep[name]['lab'])
                rep[name]['cycles_lab'] = c.round(1).tolist(); rep[name]['dE76'] = round(float(np.linalg.norm(c - r)), 2)
    json.dump(rep, open(os.path.join(a.out, 'report.json'), 'w'), indent=1)
    for k, v in rep.items():
        print(k, v if k == 'white' else (v['lab'], v.get('cycles_lab'), v.get('dE76')))


if __name__ == '__main__':
    main()
