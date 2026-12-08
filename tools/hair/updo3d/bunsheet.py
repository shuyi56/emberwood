"""Close-up sheet of the bun: reference, our clay, our parts, from side, 3/4s and back. bunsheet.py RUN OUT.png [prefix]"""
import sys, os
from PIL import Image
run, out = sys.argv[1:3]
pre = sys.argv[3:] or ['clay', 'parts']
ref = '/mnt/project-files/hair-rebuild/updo-3dref/refA/views/'
Y0 = float(os.environ.get('BUN_Y0', 0.58))   # strand renders frame the head higher: BUN_Y0=0.38
V = ['sideL', 'back34L', 'back', 'back34R']
S = Image.new('RGB', (4 * 400, (1 + len(pre)) * 300), 'white')
for c, v in enumerate(V):
    S.paste(Image.open(ref + v + '.png').convert('RGB').crop((0, 300, 900, 750)).resize((400, 200)), (c * 400, 50))
    for r, p in enumerate(pre):
        o = Image.open('%s/%s-%s.png' % (run, p, v)).convert('RGB'); w, h = o.size
        S.paste(o.crop((0, int(w * Y0), w, int(w * (Y0 + 0.5)))).resize((400, 200)), (c * 400, (r + 1) * 300 + 50))
S.save(out)
