"""Coverage gauge: what the Face Creator's coverage renderer did to a groom's colour and strand contrast.

    python3 tools/gauges/hair/coverage_gauge.py OUT.png [--json OUT.json] LABEL=DIR [LABEL=DIR ...]
        [--regions head=300,90,28 tail=372,270,28] [--view profile] [--zoom 290,170,450,390]

Each DIR is an output folder of tools/hair/coverage_lab.cjs (its index.json lists the shots). For every tone and
every LABEL's shot of `--view` the gauge measures, in each square region (x, y, half-size in canvas pixels):

  rgb, sat   the mean colour and its HSV saturation
  luma       the mean linear luminance
  strand     strand-scale contrast: the std of what a 3 px blur removes, over the mean luminance
  lock       lock-scale contrast: the std of the 3 to 12 px band, over the mean

and writes a sheet (one row per tone, one column per LABEL, the --zoom crop at 3x) and the numbers.

Trouble looks like: luma or sat moving between the one-pass path and the coverage renderer by more than a tenth
(the blend is weighting the wrong hairs: check the `wsum` shot, which is white where the weights are right), or
`strand` falling to a third (every strand is a few percent of a pixel and the blend has averaged them away).
The reference for both is a `fast` shot at scale=2: shots taller than --height are averaged down in linear light.
"""
import argparse
import colorsys
import json
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter


def lin(u):
    u = u / 255.0
    return np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4)


def srgb(d):
    return np.where(d <= 0.0031308, d * 12.92, 1.055 * d ** (1 / 2.4) - 0.055)


def load(path, height=None):
    im = np.asarray(Image.open(path).convert('RGB')).astype(float)
    if height and im.shape[0] > height:                 # a supersampled shot: averaged down in linear light
        f = im.shape[0] // height
        h, w, _ = im.shape
        im = srgb(lin(im).reshape(h // f, f, w // f, f, 3).mean((1, 3))) * 255
    return im


def measure(im, regions):
    Y = (lin(im) * [0.2126, 0.7152, 0.0722]).sum(-1)
    b3, b12 = gaussian_filter(Y, 3), gaussian_filter(Y, 12)
    out = {}
    for name, (x, y, r) in regions.items():
        sl = (slice(y - r, y + r), slice(x - r, x + r))
        m = im[sl].reshape(-1, 3).mean(0)
        mean = Y[sl].mean()
        out[name] = dict(rgb=[int(round(v)) for v in m], sat=round(colorsys.rgb_to_hsv(*(m / 255))[1], 3),
                         luma=round(float(mean), 4), strand=round(float((Y - b3)[sl].std() / mean), 3),
                         lock=round(float((b3 - b12)[sl].std() / mean), 3))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('sets', nargs='+', help='LABEL=DIR[:mode] (mode: fast, oit, ...; default oit, or fast when the label says so)')
    ap.add_argument('--json')
    ap.add_argument('--view', default='profile')
    ap.add_argument('--regions', nargs='+', default=['head=300,90,28', 'tail=372,270,28'])
    ap.add_argument('--zoom', default='290,170,450,390')
    ap.add_argument('--height', type=int, default=432, help="the 1x canvas height: taller shots are averaged down to it")
    a = ap.parse_args()
    regions = {s.split('=')[0]: tuple(int(v) for v in s.split('=')[1].split(',')) for s in a.regions}
    box = tuple(int(v) for v in a.zoom.split(','))
    cols = []
    for s in a.sets:
        label, d = s.split('=', 1)
        mode = 'oit'
        if ':' in d:
            d, mode = d.rsplit(':', 1)
        idx = json.load(open(os.path.join(d, 'index.json')))
        cols.append((label, {j['tone']: j for j in idx if j['view'] == a.view and j['mode'] == mode}))
    tones = [t for t in cols[0][1] if all(t in c for _, c in cols)]
    zw, zh = (box[2] - box[0]) * 3, (box[3] - box[1]) * 3
    sheet = Image.new('RGB', (zw * len(cols), (zh + 34) * len(tones)), 'white')
    dr = ImageDraw.Draw(sheet)
    rows = {}
    for ti, tone in enumerate(tones):
        rows[tone] = {}
        for ci, (label, shots) in enumerate(cols):
            j = shots[tone]
            im = load(os.path.join(os.path.dirname(os.path.abspath(a.sets[ci].split('=', 1)[1].rsplit(':', 1)[0] + '/x')), os.path.basename(j['file'])), a.height)
            m = measure(im, regions)
            rows[tone][label] = m
            tile = Image.fromarray(im.astype(np.uint8)).crop(box).resize((zw, zh), Image.LANCZOS)
            sheet.paste(tile, (ci * zw, ti * (zh + 34) + 34))
            t = m.get('tail') or next(iter(m.values()))
            dr.text((ci * zw + 6, ti * (zh + 34) + 4), '%s %s, %s' % (tone, j['hex'], label), fill='black')
            dr.text((ci * zw + 6, ti * (zh + 34) + 18), 'tail luma %.3f  sat %.2f  strand %.2f  lock %.2f' % (t['luma'], t['sat'], t['strand'], t['lock']), fill='black')
    sheet.save(a.out)
    if a.json:
        json.dump(rows, open(a.json, 'w'), indent=1)
    for tone, r in rows.items():
        for label, m in r.items():
            print(tone.ljust(10), label.ljust(22), ' | '.join('%s rgb %s sat %.2f luma %.3f strand %.2f lock %.2f' % (k, v['rgb'], v['sat'], v['luma'], v['strand'], v['lock']) for k, v in m.items()))


if __name__ == '__main__':
    main()
