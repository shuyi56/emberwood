"""The pupil's response to light, drawn by eye_rt: the iris close-up at several adapting luminances.

    python3 tools/solvers/face/eye_rt/pupil.py BUNDLE GEO OUT [--lum 1,10,100,1000] [--size 500] [--spp 16]

The pupil's diameter at each luminance is Watson and Yellott's unified formula (2012, J Vision 12(10):12) for a
60 degree field, both eyes, age 28 (scene.PUPIL); the stroma is stretched linearly between the pupil and the limbus
(GUESSED, scene.iris_texture). One scene per luminance (cached by scene.py, the iris texture under it), one eye_rt run
each (its own caches), and the sheet OUT/pupil-sheet.png. The exposure is the same in every tile: only the pupil
changes, not the light.
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scene as SCENE      # noqa: E402
from bench import font, tonemap      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bundle'); ap.add_argument('geo'); ap.add_argument('out')
    ap.add_argument('--lum', default='1,10,100,1000'); ap.add_argument('--size', type=int, default=500); ap.add_argument('--spp', type=int, default=16)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); tiles = []; rep = {}
    subprocess.run(['cargo', 'build', '--release', '--quiet'], cwd=HERE, check=True)
    for L in [float(x) for x in a.lum.split(',')]:
        sd = os.path.join(a.out, 'scene-%g' % L); S = SCENE.build(a.bundle, a.geo, sd, pupil_lum=L)
        rd = os.path.join(a.out, 'render-%g' % L)
        subprocess.run([os.path.join(HERE, 'target', 'release', 'eye_rt'), sd, rd, '--views', 'iris', '--size', str(a.size), '--spp', str(a.spp),
                        '--cache', os.path.join(a.out, 'cache')], check=True, stdout=subprocess.DEVNULL)
        R = json.load(open(os.path.join(rd, 'eye_rt.json'))); v = R['views']['iris']
        img = np.fromfile(os.path.join(rd, 'iris.f32'), np.float32).reshape(v['h'], v['w'], 3)
        kind = np.fromfile(os.path.join(rd, 'iris.kind'), np.uint8).reshape(v['h'], v['w'])
        mm = S['cameras'][[c['name'] for c in S['cameras']].index('iris')]['width'] / v['w']
        seen = 2 * np.sqrt((kind == 3).sum() * mm * mm / np.pi)      # (the pupil as seen through the cornea, enlarged by it)
        rep[L] = dict(diameter_mm=S['iris']['pupil_diameter_mm'], seen_diameter_mm=float(seen), seconds=R['timing']['view-iris']['seconds'])
        im = Image.fromarray(tonemap(img)); hh, ww = im.height, im.width; im = im.crop((int(ww * 0.2), int(hh * 0.1), int(ww * 0.8), int(hh * 0.9)))
        dr = ImageDraw.Draw(im); dr.rectangle([0, 0, im.width, 40], fill=(16, 16, 16))
        dr.text((8, 4), '%g cd/m2: pupil %.2f mm' % (L, S['iris']['pupil_diameter_mm']), fill=(255, 220, 120), font=font(16))
        dr.text((8, 22), 'seen through the cornea %.2f mm' % seen, fill=(200, 200, 200), font=font(13))
        tiles.append(im)
    sh = Image.new('RGB', (sum(t.width for t in tiles), tiles[0].height + 30), (16, 16, 16)); x = 0
    ImageDraw.Draw(sh).text((8, 6), 'Pupil response (Watson and Yellott 2012: 60 degree field, both eyes, age 28); same light and exposure in every tile', fill=(235, 235, 235), font=font(15))
    for t in tiles: sh.paste(t, (x, 30)); x += t.width
    sh.save(os.path.join(a.out, 'pupil-sheet.png')); json.dump(rep, open(os.path.join(a.out, 'pupil.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
