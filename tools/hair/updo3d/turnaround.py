"""8-view sheet: reference row, our clay row, our design-part row, gap row.
    python3 tools/hair/updo3d/turnaround.py RUN_DIR REF_VIEWS_DIR OUT.png"""
import os
import sys
from PIL import Image, ImageDraw
run, ref, out = sys.argv[1:4]
V = ['front', 'front34L', 'sideL', 'back34L', 'back', 'back34R', 'sideR', 'front34R']
S = 260
rows = [('reference', lambda v: os.path.join(ref, v + '.png')), ('clay', lambda v: os.path.join(run, 'clay-%s.png' % v)),
        ('design parts', lambda v: os.path.join(run, 'parts-%s.png' % v)), ('gap', lambda v: os.path.join(run, 'cmp', 'gap-%s.png' % v))]
sh = Image.new('RGB', (len(V) * S, len(rows) * (S + 14)), 'white')
d = ImageDraw.Draw(sh)
for r, (name, f) in enumerate(rows):
    for c, v in enumerate(V):
        p = f(v)
        if os.path.exists(p):
            im = Image.open(p).convert('RGB')
            if name != 'reference':
                w, h = im.size; im = im.crop((0, int(h * 0.12), w, int(h * 0.12) + w))
            im.thumbnail((S, S)); sh.paste(im, (c * S, r * (S + 14) + 14))
        d.text((c * S + 4, r * (S + 14) + 1), '%s %s' % (name, v), fill='black')
sh.save(out)
