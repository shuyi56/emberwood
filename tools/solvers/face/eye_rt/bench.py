"""The eye ray tracer against Cycles: the same scene, cameras, lights and size, timed, and measured effect by effect.

    python3 tools/solvers/face/eye_rt/bench.py BUNDLE GEO OUT [--quick] [--cycles-python PY | --blender BIN]

BUNDLE, GEO: as scene.py (for the Warden's T1 eye, /mnt/project-files/eye-catchlight/truth/T1.npz and
/mnt/project-files/eye-catchlight/final-eye/geo.json.gz). PY is a Python with Blender as a module (pip's `bpy`);
BIN a Blender binary. Both renderers run on the same machine's CPU (there is no GPU here).

Stages, each cached under OUT on its own inputs: the scene (scene.py), the scene with the temple's test light alone
(for Cycles' nasal focusing test), each eye_rt run (its own stage caches under OUT/rust-cache), each Cycles run
(OUT/cycles/<config>, keyed on the scene, the script and the settings), then the gauges and the sheet, which are
cheap and always redrawn. Every render is made twice with different seeds, so noise is read from the pair
(std(A - B) / sqrt 2) with no reference image.

--quick: 600 pixels wide, the front views (eye, iris), eye_rt at 16 samples, Cycles at 16 (plain and MNEE).
Full: 1200 wide, eye, corner and iris views, eye_rt at 16 and 64, Cycles plain 64, MNEE 64 and MNEE 256.

The gauges (all on the same pixels, masks from eye_rt's surface ids, which share the camera):
  time          seconds per view, scene build excluded (Cycles' own build is reported apart)
  noise         per region (iris, white, skin): seed-pair noise over the region's mean, in percent
  level         per region: mean luminance against Cycles' plain path tracing (unbiased; MNEE is biased here)
  catchlight    the key's image on the cornea: centre (mm from the pupil's centre), equivalent diameter, peak
  lid shadow    on the white beside the iris: luminance 0 to 0.4 mm under the upper lid's edge over 1.0 to 1.6 mm
  nasal focus   the temple light alone: the nasal limbus band over the temporal one (King-Smith et al. 2020 put the
                gain near 20 at the nasal limbus for light 100 to 120 degrees off the axis)
  iris colour   CIELAB of the iris ring 2.5 to 4.5 mm from the pupil's centre, and its distance from the reference
                (the ring's mean colour: a mean converges under noise, so plain path tracing serves)
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, HERE)
import scene as SCENE      # noqa: E402

CYCLES_SCRIPT = os.path.join(REPO, 'blender', 'face', 'eye_rt_cycles.py')
K_WHITE, K_IRIS, K_PUPIL, K_RIM, K_SKIN, K_LASH, K_WET = 1, 2, 3, 4, 5, 6, 7


def h(*parts):
    m = hashlib.sha1()
    for p in parts: m.update(json.dumps(p, sort_keys=True, default=str).encode())
    return m.hexdigest()[:16]


def files_key(*paths):
    m = hashlib.sha1()
    for p in paths:
        for root, _, fs in sorted(os.walk(p)) if os.path.isdir(p) else [(os.path.dirname(p), None, [os.path.basename(p)])]:
            for f in sorted(fs):
                if f.endswith(('.rs', '.py', '.toml')): m.update(open(os.path.join(root, f), 'rb').read())
    return m.hexdigest()[:16]


def tonemap(a, ex=0.7):
    """the one look both renderers get: exposure, the ACES fit (Narkowicz 2015), sRGB"""
    x = np.asarray(a, np.float32) * ex; x = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    return (np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055) * 255 + 0.5).astype(np.uint8)


def lum(a):
    return a @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def lab(rgb):
    """linear sRGB (D65) to CIELAB"""
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = M @ np.asarray(rgb, float) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return [float(116 * f[1] - 16), float(500 * (f[0] - f[1])), float(200 * (f[1] - f[2]))]


# ---------------------------------------------------------------- stages

def temple_scene(src, dst):
    """the scene with the temple's test light alone and no sky (what that light alone puts on the eye)"""
    S = json.load(open(os.path.join(src, 'scene.json'))); key = S['key'] + '-temple'
    os.makedirs(dst, exist_ok=True); f = os.path.join(dst, 'scene.json')
    if os.path.exists(f) and json.load(open(f)).get('key') == key: return
    for n in os.listdir(src):
        if n != 'scene.json':
            t = os.path.join(dst, n)
            if os.path.lexists(t): os.remove(t)
            os.symlink(os.path.abspath(os.path.join(src, n)), t)
    S.update(key=key, lights=S['test_lights'], test_lights=[], sky=dict(radiance=0.0)); json.dump(S, open(f, 'w'), indent=1)


def run_rust(scene_dir, out, views, size, spp, seed, cache, photons=None):
    """one eye_rt run, reused when the scene and the program are unchanged"""
    crate = HERE; key = h(json.load(open(os.path.join(scene_dir, 'scene.json')))['key'], files_key(os.path.join(crate, 'src'), os.path.join(crate, 'Cargo.toml')), views, size, spp, seed, photons)
    j = os.path.join(out, 'eye_rt.json'); kf = os.path.join(out, 'bench.key')
    if os.path.exists(j) and os.path.exists(kf) and open(kf).read() == key:
        return json.load(open(j)), 'cached'
    if os.path.isdir(out): shutil.rmtree(out)
    cmd = [os.path.join(crate, 'target', 'release', 'eye_rt'), scene_dir, out, '--views', ','.join(views), '--size', str(size), '--spp', str(spp), '--seed', str(seed), '--cache', cache]
    if photons: cmd += ['--photons', str(photons)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    open(kf, 'w').write(key); return json.load(open(j)), 'built'


def run_cycles(runner, scene_dir, out, views, size, spp, seed, mnee):
    key = h(json.load(open(os.path.join(scene_dir, 'scene.json')))['key'], open(CYCLES_SCRIPT).read(), views, size, spp, seed, mnee)
    j = os.path.join(out, 'cycles.json'); kf = os.path.join(out, 'bench.key')
    if os.path.exists(j) and os.path.exists(kf) and open(kf).read() == key:
        return json.load(open(j)), 'cached'
    if os.path.isdir(out): shutil.rmtree(out)
    args = ['--scene', scene_dir, '--out', out, '--size', str(size), '--samples', str(spp), '--views', ','.join(views), '--seed', str(seed)] + (['--mnee'] if mnee else [])
    cmd = runner + (['--'] if '-P' in runner else []) + args
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    open(kf, 'w').write(key); return json.load(open(j)), 'built'


def load_img(d, view, w, hgt):
    return np.fromfile(os.path.join(d, view + '.f32'), np.float32).reshape(hgt, w, 3)


# ---------------------------------------------------------------- gauges

def frame_of(kind, mm):
    """the pupil's centre in pixels (from eye_rt's surface ids) and a radius grid in mm"""
    ys, xs = np.nonzero(kind == K_PUPIL)
    cy, cx = (ys.mean(), xs.mean()) if len(xs) else (kind.shape[0] / 2, kind.shape[1] / 2)
    Y, X = np.mgrid[:kind.shape[0], :kind.shape[1]]
    return cx, cy, (X - cx) * mm, (cy - Y) * mm


def catchlight(img, kind, mm, side):
    """the key's image: the bright blob over the cornea (3x3 mean, over half its peak), nearest the light's side"""
    cx, cy, X, Y = frame_of(kind, mm); R = np.hypot(X, Y)
    L = lum(img); Lb = L.copy()
    Lb[1:-1, 1:-1] = sum(L[1 + a:L.shape[0] - 1 + a, 1 + b:L.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9
    on = (R < 5.0) & np.isin(kind, [K_IRIS, K_PUPIL, K_RIM])
    if not on.any(): return None
    pk = float(np.percentile(Lb[on], 99.95)); m = on & (Lb > 0.5 * pk)
    from collections import deque
    # the connected piece holding the brightest pixel
    seed = np.unravel_index(np.argmax(np.where(on, Lb, -1)), L.shape); lab_ = np.zeros(L.shape, bool); q = deque([seed]); lab_[seed] = True
    while q:
        y, x = q.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < L.shape[0] and 0 <= xx < L.shape[1] and m[yy, xx] and not lab_[yy, xx]: lab_[yy, xx] = True; q.append((yy, xx))
    a = lab_.sum() * mm * mm
    bg = float(np.median(L[on & ~m]))
    return dict(centre_mm=[float(X[lab_].mean()), float(Y[lab_].mean())], diameter_mm=float(2 * math.sqrt(a / math.pi)), area_mm2=float(a),
                peak=float(L[lab_].max()), mean=float(L[lab_].mean()), over_iris=float(L[lab_].mean() / max(bg, 1e-6)),
                clock=float((90 - math.degrees(math.atan2(Y[lab_].mean(), X[lab_].mean() * side * -1))) % 360 / 30))


def lid_shadow(img, kind, mm):
    """the white beside the iris, by depth under the upper lid's edge: the band 0 to 0.4 mm under it over 1.0 to 1.6"""
    cx, cy, X, Y = frame_of(kind, mm); L = lum(img); near, far = [], []
    for x in range(kind.shape[1]):
        if abs(X[0, x]) < 6.8 or abs(X[0, x]) > 11.0: continue
        col = np.nonzero(kind[:, x] == K_WHITE)[0]
        if len(col) < int(2.5 / mm): continue
        top = col.min(); d = (np.arange(kind.shape[0]) - top) * mm; w = kind[:, x] == K_WHITE
        near += list(L[(d >= 0) & (d < 0.4) & w, x]); far += list(L[(d >= 1.0) & (d < 1.6) & w, x])
    if not near or not far: return None
    return dict(under_edge=float(np.mean(near)), lower=float(np.mean(far)), ratio=float(np.mean(near) / np.mean(far)), columns=len(near))


def nasal_focus(img, kind, mm, limbus_r, chamber_r):
    cx, cy, X, Y = frame_of(kind, mm); R = np.hypot(X, Y); L = lum(img)
    band = (R > chamber_r - 0.6) & (R < limbus_r + 0.4) & (np.abs(Y) < 1.5)
    nas, tmp = band & (X > 0), band & (X < 0)
    return dict(nasal_band=float(L[nas].mean()), temporal_band=float(L[tmp].mean()), nasal_peak=float(np.percentile(L[nas], 99)),
                nasal_over_temporal=float(L[nas].mean() / max(L[tmp].mean(), 1e-6)))      # (the temporal band is lit directly: a scale, not a focus)


def regions(kind):
    return {'iris': kind == K_IRIS, 'white': kind == K_WHITE, 'skin': np.isin(kind, [K_SKIN, K_WET])}


def font(s):
    try: return ImageFont.load_default(size=s)
    except TypeError: return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bundle'); ap.add_argument('geo'); ap.add_argument('out')
    ap.add_argument('--quick', action='store_true'); ap.add_argument('--cycles-python', default=None); ap.add_argument('--blender', default=None)
    a = ap.parse_args(); out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True); t0 = time.time(); stages = {}
    size = 600 if a.quick else 1200
    views = ['eye', 'iris']
    rust_cfg = [16] if a.quick else [16, 64]
    # (Cycles: the last is the reference; it is rendered once, the others twice for their noise)
    cyc_cfg = [('path', 16, False, (1, 2)), ('mnee', 16, True, (1, 2))] if a.quick else [('path', 64, False, (1, 2)), ('mnee', 64, True, (1, 2)), ('mnee', 256, True, (1,))]
    runner = [a.cycles_python, CYCLES_SCRIPT] if a.cycles_python else [a.blender, '-b', '--python-exit-code', '1', '-P', CYCLES_SCRIPT] if a.blender else None

    t = time.time(); subprocess.run(['cargo', 'build', '--release', '--quiet'], cwd=HERE, check=True); stages['cargo build'] = round(time.time() - t, 1)
    t = time.time(); sc_dir = os.path.join(out, 'scene'); S = SCENE.build(a.bundle, a.geo, sc_dir); stages['scene'] = round(time.time() - t, 1)
    tp_dir = os.path.join(out, 'scene-temple'); temple_scene(sc_dir, tp_dir)
    cams = {c['name']: c for c in S['cameras']}; side = S['side']
    dims = {v: (size, int(size * cams[v]['aspect'])) for v in views}
    runs = {}
    for spp in rust_cfg:
        for seed in (1, 2):
            name = 'eye_rt %d spp' % spp; d = os.path.join(out, 'rust', 'spp%d-s%d' % (spp, seed))
            t = time.time(); rep, how = run_rust(sc_dir, d, views + (['iris-temple'] if seed == 1 and spp == rust_cfg[-1] else []), size, spp, seed, os.path.join(out, 'rust-cache'))
            stages['%s seed %d' % (name, seed)] = '%s %.1f s' % (how, time.time() - t)
            runs.setdefault(name, dict(kind='eye_rt', spp=spp, dirs=[], secs={}, maps=rep['maps']))['dirs'].append(d)
            if seed == 1:
                runs[name]['secs'] = {v: rep['timing']['view-' + v]['seconds'] for v in views}
                runs[name]['maps_secs'] = sum(v['seconds'] for k, v in rep['timing'].items() if k.startswith('map-'))
                runs[name]['threads'] = rep['threads']
    if runner:
        for tag, spp, mnee, seeds in cyc_cfg:
            for seed in seeds:
                name = 'Cycles %s %d' % ('MNEE' if mnee else 'path', spp); d = os.path.join(out, 'cycles', '%s%d-s%d' % (tag, spp, seed))
                t = time.time(); rep, how = run_cycles(runner, sc_dir, d, views, size, spp, seed, mnee); stages['%s seed %d' % (name, seed)] = '%s %.1f s' % (how, time.time() - t)
                runs.setdefault(name, dict(kind='cycles', spp=spp, mnee=mnee, dirs=[], secs={}))['dirs'].append(d)
                if seed == 1: runs[name]['secs'] = {v: rep['views'][v]['seconds'] for v in views}; runs[name]['build'] = rep['build_seconds']; runs[name]['blender'] = rep['blender']; runs[name]['threads'] = rep['threads']
        tag, spp, mnee, _ = cyc_cfg[-2]; d = os.path.join(out, 'cycles', 'temple-%s%d' % (tag, spp))
        t = time.time(); rep, how = run_cycles(runner, tp_dir, d, ['iris'], size, spp, 1, mnee); stages['Cycles temple'] = '%s %.1f s' % (how, time.time() - t)
        cyc_temple = (d, rep['views']['iris']['seconds'])
    else:
        cyc_temple = None
    # gauges
    kinds = {v: np.fromfile(os.path.join(runs['eye_rt %d spp' % rust_cfg[-1]]['dirs'][0], v + '.kind'), np.uint8).reshape(dims[v][1], dims[v][0]) for v in views}
    # the level's reference is Cycles' plain path tracing: unbiased (its mean converges, however noisy). MNEE is not:
    # with all the rig's lights on it put 27 % more light on the iris than the sum of its lights alone (docs)
    ref = [n for n in runs if runs[n]['kind'] == 'cycles' and not runs[n]['mnee']][-1] if runner else None
    mmv = {v: cams[v]['width'] / size for v in views}
    res = {}
    imgs = {}
    for name, r in runs.items():
        g = dict(kind=r['kind'], spp=r['spp'], seconds=r['secs'], threads=r.get('threads'))
        if r['kind'] == 'eye_rt': g['light_map_seconds'] = r['maps_secs']
        else: g['build_seconds'] = r['build']; g['mnee'] = r['mnee']; g['blender'] = r['blender']
        for v in views:
            A = load_img(r['dirs'][0], v, *dims[v]); imgs[(name, v)] = A
            B = load_img(r['dirs'][1], v, *dims[v]) if len(r['dirs']) > 1 else None
            for rn, m in regions(kinds[v]).items():
                la = lum(A)[m]
                # noise from the seed pair; the median absolute difference too, which fireflies do not swamp
                if B is not None:
                    dd = la - lum(B)[m]
                    g.setdefault('noise_pct', {}).setdefault(v, {})[rn] = float(np.std(dd) / math.sqrt(2) / max(la.mean(), 1e-6) * 100)
                    g.setdefault('noise_mad_pct', {}).setdefault(v, {})[rn] = float(1.4826 * np.median(np.abs(dd)) / math.sqrt(2) / max(np.median(la), 1e-6) * 100)
                g.setdefault('level', {}).setdefault(v, {})[rn] = float(la.mean())
        g['catchlight'] = catchlight(imgs[(name, 'iris')], kinds['iris'], mmv['iris'], side)
        g['lid_shadow'] = lid_shadow(imgs[(name, 'eye')], kinds['eye'], mmv['eye'])
        cx, cy, X, Y = frame_of(kinds['iris'], mmv['iris']); ring = (np.hypot(X, Y) > 2.5) & (np.hypot(X, Y) < 4.5) & (kinds['iris'] == K_IRIS)
        g['iris_rgb'] = imgs[(name, 'iris')][ring].mean(0).tolist(); g['iris_lab'] = lab(g['iris_rgb'])
        res[name] = g
    if ref:
        for name, g in res.items():
            g['level_vs_reference'] = {v: {rn: g['level'][v][rn] / max(res[ref]['level'][v][rn], 1e-9) for rn in g['level'][v]} for v in views}
            g['iris_delta_e_vs_reference'] = float(np.linalg.norm(np.array(g['iris_lab']) - np.array(res[ref]['iris_lab'])))
    # nasal focus
    E = S['eye']; O = S['optics']; rd = runs['eye_rt %d spp' % rust_cfg[-1]]['dirs'][0]
    tw, th_ = dims['iris']; ki = kinds['iris']
    rt = load_img(rd, 'iris-temple', tw, th_)
    focus = {'eye_rt': nasal_focus(rt, ki, mmv['iris'], O['limbus_r'], E['chamber_r']),
             'eye_rt map gains': runs['eye_rt %d spp' % rust_cfg[-1]]['maps'].get('temple')}
    if cyc_temple:
        ct = load_img(cyc_temple[0], 'iris', tw, th_); focus['Cycles'] = nasal_focus(ct, ki, mmv['iris'], O['limbus_r'], E['chamber_r']); focus['Cycles seconds'] = cyc_temple[1]
    rep = dict(machine=dict(cpus=os.cpu_count(), gpu='none'), size=size, views=views, scene_key=S['key'], reference=ref, runs=res, nasal_focus=focus,
               scene=dict(pupil_mm=S['iris']['pupil_diameter_mm'], cornea_fit=E['cornea_fit'], lining_inside_eye=S['seat'], lashes=S['lashes']), stages=stages)
    # the sheet: each view per run, the iris close, the temple light alone
    names = list(runs); tw0 = 360
    tiles = []
    for v in views:
        row = []
        for n in names:
            im = Image.fromarray(tonemap(imgs[(n, v)])); row.append(im.resize((tw0, int(tw0 * im.height / im.width)), Image.LANCZOS))
        tiles.append((v, row))
    W = tw0 * len(names); Hs = 40 + sum(r[1][0].height + 22 for r in tiles) + 22 + int(tw0 * 0.75)
    sh = Image.new('RGB', (W, Hs), (18, 18, 18)); dr = ImageDraw.Draw(sh)
    dr.text((8, 8), 'Eye ray tracer (Rust, eye_rt) against Cycles: same scene, cameras, lights, %d px wide, CPU only (%d cores, no GPU)' % (size, os.cpu_count()), fill=(235, 235, 235), font=font(17))
    y = 40
    for v, row in tiles:
        for i, im in enumerate(row):
            n = names[i]; g = res[n]; x = i * tw0
            nz = ('iris noise %.1f %%' % g['noise_mad_pct'][v]['iris']) if 'noise_mad_pct' in g else '1 seed, MNEE (biased on the iris)'
            dr.text((x + 6, y + 3), '%s, %s: %.1f s, %s' % (n, v, g['seconds'][v], nz), fill=(255, 220, 120), font=font(12))
            sh.paste(im, (x, y + 20))
        y += row[0].height + 22
    temple = [Image.fromarray(tonemap(rt, 2.0))] + ([Image.fromarray(tonemap(ct, 2.0))] if cyc_temple else [])
    dr.text((6, y + 3), 'The temple light alone (105 degrees off the axis, exposure x2.9): eye_rt%s; nasal band over temporal: %s' % (
        ', Cycles MNEE' if cyc_temple else '', ', '.join('%s %.2f' % (k, focus[k]['nasal_over_temporal']) for k in ('eye_rt', 'Cycles') if k in focus)), fill=(255, 220, 120), font=font(12))
    for i, im in enumerate(temple): sh.paste(im.resize((int(tw0 * 1.0), int(tw0 * 0.75)), Image.LANCZOS), (i * tw0, y + 20))
    sh.save(os.path.join(out, 'bench-sheet.png'))
    # close crops of the iris (the middle 60 %) at 2x, per run
    crops = []
    for n in names:
        im = tonemap(imgs[(n, 'iris')]); hh, ww = im.shape[:2]; c = im[int(hh * 0.12):int(hh * 0.88), int(ww * 0.2):int(ww * 0.8)]
        crops.append(Image.fromarray(c).resize((int(c.shape[1] * 400 / c.shape[0]), 400), Image.LANCZOS))
    cw = sum(c.width for c in crops); cs = Image.new('RGB', (cw, 430), (18, 18, 18)); dc = ImageDraw.Draw(cs); x = 0
    for n, c in zip(names, crops):
        cs.paste(c, (x, 30)); dc.text((x + 6, 8), '%s: %.1f s' % (n, res[n]['seconds']['iris']), fill=(255, 220, 120), font=font(13)); x += c.width
    cs.save(os.path.join(out, 'bench-iris-close.png'))
    rep['seconds_total'] = round(time.time() - t0, 1)
    json.dump(rep, open(os.path.join(out, 'bench.json'), 'w'), indent=1)
    print(json.dumps({n: dict(seconds=g['seconds'], noise_iris=g.get('noise_mad_pct'), level_vs_ref=g.get('level_vs_reference'),
                              catchlight=g['catchlight'], lid=g['lid_shadow'], dE=g.get('iris_delta_e_vs_reference')) for n, g in res.items()}, indent=1, default=lambda x: round(x, 3)))
    print(json.dumps(focus, indent=1)); print('stages', json.dumps(stages, indent=1))


if __name__ == '__main__':
    main()
