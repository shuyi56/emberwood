"""Side-by-side sheet: the reference view, our clay, our design-part pass, for each view in a run.
    python3 tools/hair/updo3d/sheet.py RUN_DIR REF_VIEWS_DIR OUT.png [views...]"""
import os
import sys
from PIL import Image, ImageDraw
run, ref, out = sys.argv[1:4]
views = sys.argv[4:] or ['front', 'sideL', 'back']
S = 360
sheet = Image.new('RGB', (3 * S, len(views) * (S + 16)), 'white')
for r, v in enumerate(views):
    for c, f in enumerate([os.path.join(ref, v + '.png'), os.path.join(run, 'clay-%s.png' % v), os.path.join(run, 'parts-%s.png' % v)]):
        if os.path.exists(f):
            im = Image.open(f).convert('RGB'); im.thumbnail((S, S)); sheet.paste(im, (c * S, r * (S + 16) + 16))
    ImageDraw.Draw(sheet).text((4, r * (S + 16) + 2), v + ': reference | our clay | design parts', fill='black')
sheet.save(out)
