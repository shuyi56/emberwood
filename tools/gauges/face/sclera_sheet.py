"""The sclera gauge's sheet: two reference photos and a render, at the same iris radius, with the limbus profile,
the tone and hue of the white from limbus to corner, and albedo swatches in colour and grey.

    cd <folder with the images and their .sclera.json from sclera_gauge.py>
    python3 tools/gauges/face/sclera_sheet.py sheet.png

The image list (file, iris centre, iris radius, title) is at the top of the script: edit it for other references.
"""
import json, sys, math
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, sys.path[0])

def lab2srgb(L, a, b):
    fy = (L + 16) / 116; fx = fy + a / 500; fz = fy - b / 200
    def inv(f): return f ** 3 if f ** 3 > 216 / 24389 else (116 * f - 16) / (24389 / 27)
    X, Y, Z = inv(fx) * 0.95047, inv(fy), inv(fz) * 1.08883
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    c = M @ np.array([X, Y, Z]); c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)

imgs = [('john_brown_eye.png', 184.5, 133, 74.5, "John's photo (brown eye, 2026-11-20)"),
        ('wiki_eye.png', 524, 250, 164, 'Wikimedia photo (ranger-eyes reference)'),
        ('render_front.png', 395, 345, 140, 'Creator now (Ranger, front)')]
G = {f: json.load(open(f.rsplit('.', 1)[0] + '.sclera.json')) for f, *_ in imgs}
fig = plt.figure(figsize=(15, 10), dpi=110)
# row 1: crops at the same iris radius (sight-size), centre on the iris
for i, (f, cx, cy, R, title) in enumerate(imgs):
    ax = fig.add_subplot(3, 3, i + 1)
    im = Image.open(f).convert('RGB'); s = 120 / R
    im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    X, Y = cx * s, cy * s
    ax.imshow(np.asarray(im)); ax.set_xlim(X - 330, X + 330); ax.set_ylim(Y + 170, Y - 170)
    for rr, st in ((1, '-'), (G[f]['limbus']['edge_R'] + G[f]['limbus']['width_10_90_R'], ':')):
        t = np.linspace(0, 2 * np.pi, 200); ax.plot(X + 120 * rr * np.cos(t), Y + 120 * rr * np.sin(t), 'c' + st, lw=0.8)
    ax.axvline(X, color='m', lw=0.5); ax.axhline(Y, color='m', lw=0.5)
    ax.set_title(title, fontsize=9); ax.axis('off')
# row 2: limbus profile, bands
ax = fig.add_subplot(3, 3, 4)
for (f, *_, title), c in zip(imgs, ['#b5651d', '#888', '#2a8']):
    p = G[f]['profile']; ax.plot(p['r'], p['L'], color=c, label=title.split(' (')[0] + ' w=%.2fR' % G[f]['limbus']['width_10_90_R'])
ax.set_xlabel('distance from iris centre (iris radii)'); ax.set_ylabel('L*'); ax.set_title('Limbus: L* across the iris edge (rays 0-35 deg below horizontal)', fontsize=9)
ax.axvspan(1.0, 1.2, color='#9cf', alpha=0.25, label='blue-grey zone ~1.2 mm = 0.2R'); ax.legend(fontsize=7)
ax = fig.add_subplot(3, 3, 5)
for (f, *_, title), c in zip(imgs, ['#b5651d', '#888', '#2a8']):
    for side, ls in (('temporal', '-'), ('nasal', '--')):
        b = G[f]['bands_Lab_dLrel'][side]; ax.plot([0.1, 0.5, 0.82], [b[k][3] for k in ('near', 'mid', 'corner')], ls, color=c, marker='o', label=title.split(' (')[0] + ' ' + side)
ax.set_xlabel('limbus -> corner (fraction)'); ax.set_ylabel('L* below the brightest white'); ax.set_title('Tone of the white from limbus to corner', fontsize=9); ax.legend(fontsize=6)
ax = fig.add_subplot(3, 3, 6)
for (f, *_, title), c in zip(imgs, ['#b5651d', '#888', '#2a8']):
    for side, mk in (('temporal', 'o'), ('nasal', 's')):
        b = G[f]['bands_Lab_dLrel'][side]
        ax.plot([b[k][1] for k in ('near', 'mid')], [b[k][2] for k in ('near', 'mid')], '-' + mk, color=c, label=title.split(' (')[0] + ' ' + side)
ax.add_patch(plt.Rectangle((0, 2), 3.5, 5, color='#fd0', alpha=0.3, label='proposed young white'))
ax.set_xlabel('a* (red +)'); ax.set_ylabel('b* (yellow +)'); ax.set_title('Hue of the white (near and mid bands)', fontsize=9); ax.legend(fontsize=6)
# row 3: colour swatches, colour and grey
sw = [('Creator mid white\n(measured, temporal)', G['render_front.png']['bands_Lab_dLrel']['temporal']['mid'][:3]),
      ('Creator near white', G['render_front.png']['bands_Lab_dLrel']['temporal']['near'][:3]),
      ('Wiki photo mid white\n(nasal, unclipped)', G['wiki_eye.png']['bands_Lab_dLrel']['nasal']['mid'][:3]),
      ('PROPOSED young\nalbedo Lab(79,1.5,4)', [79, 1.5, 4]), ('PROPOSED adult\nLab(77,3,8)', [77, 3, 8]), ('PROPOSED older (exp.)\nLab(74,5,13)', [74, 5, 13]),
      ('Hammer 1995 sclera\nR,G,B = .59,.54,.53', None)]
ax = fig.add_subplot(3, 1, 3); ax.axis('off'); ax.set_xlim(0, len(sw)); ax.set_ylim(0, 2.3)
for i, (nm, lab) in enumerate(sw):
    if lab is None:
        lin = np.array([0.59, 0.54, 0.53]); c = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    else:
        c = lab2srgb(*lab)
    g = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    ax.add_patch(plt.Rectangle((i + 0.05, 1.05), 0.9, 0.9, color=c)); ax.add_patch(plt.Rectangle((i + 0.05, 0.25), 0.9, 0.75, color=(g, g, g)))
    ax.text(i + 0.5, 2.0, nm, ha='center', va='bottom', fontsize=8); ax.text(i + 0.5, 0.1, 'sRGB %d,%d,%d' % tuple((c * 255).round()), ha='center', fontsize=7)
fig.suptitle('Sclera gauge: photos against the Face Creator (same iris radius, same unit: R = iris radius = 5.85 mm)', fontsize=11)
fig.tight_layout(); fig.savefig(sys.argv[1])
