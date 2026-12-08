"""The strand render beside the reference, same scale, all views: strandsheet.py RUN OUT.png [prefix]
Top row the reference (900 px captures, 0.3986 mm per px), bottom row ours (600 px over 1.5 head heights)."""
import os
import sys
from PIL import Image, ImageDraw
run, out = sys.argv[1:3]
pre = sys.argv[3] if len(sys.argv) > 3 else 'strands-full'
ref = '/mnt/project-files/hair-rebuild/updo-3dref/refA/views/'
V = [v for v in ('front', 'front34L', 'sideL', 'back34L', 'back', 'back34R', 'sideR', 'front34R')
     if os.path.exists('%s/%s-%s.png' % (run, pre, v))]
w, h = 400, 467
S = Image.new('RGB', (len(V) * (w + 6) + 6, 2 * h + 40), 'white')
d = ImageDraw.Draw(S)
for c, v in enumerate(V):
    a = Image.open(ref + v + '.png').convert('RGB').crop((150, 100, 750, 800)).resize((w, h), Image.LANCZOS)
    o = Image.open('%s/%s-%s.png' % (run, pre, v)).convert('RGB')
    o = o.crop((300 - 218, 300 - 225, 300 + 219, 300 + 285)).resize((w, h), Image.LANCZOS)   # 239 mm across, as the reference's crop
    S.paste(a, (6 + c * (w + 6), 18)); S.paste(o, (6 + c * (w + 6), h + 36))
    d.text((8 + c * (w + 6), 4), 'reference, ' + v, fill=(160, 30, 30)); d.text((8 + c * (w + 6), h + 22), 'ours', fill=(160, 30, 30))
S.save(out)
