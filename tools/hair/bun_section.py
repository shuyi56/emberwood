"""Side section cuts of the bun gather (bun_gather.py paths): the inner layer against the top, by colour.

    python3 tools/hair/bun_section.py OUT/bun-gather-paths.npz HEAD OUT/bun-gather-section.png
"""
import sys, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from PIL import Image, ImageDraw
D = np.load(sys.argv[1], allow_pickle=True); P = D['paths']; g = D['groups']; C = D['base']
MM = 1/219.
COL = {'inner': (0x3b,0x6f,0xd1), 'middle': (0xe0,0xa3,0x2c), 'side_r': (0x2c,0xa0,0x6e), 'side_l': (0x9b,0x4f,0xd0), 'kept': (0xd8,0x3a,0x6a)}
import scalp_field as SF
H = SF.load_head(sys.argv[2])
W, Hh = 900, 900; box = (-0.15, 0.75, 0.15, 1.08)   # y from front to back, z
s = W / (box[1] - box[0])
def px(y, z): return ((y - box[0]) * s, (box[3] - z) * s)
panels = []
for xc, name in ((0.0, 'midline cut (x = 0)'), (0.05, 'cut 11 mm off the midline, her left')):
    im = Image.new('RGB', (W, int((box[3]-box[2])*s)), (245,245,245)); dr = ImageDraw.Draw(im)
    hs = H[np.abs(H[:, 0] - xc) < 1.2*MM]
    for y, z in hs[:, 1:3]: dr.point(px(y, z), fill=(150,150,150))
    for k in ('middle', 'side_l', 'side_r', 'inner'):
        Q = P[g == k].reshape(-1, 3); Q = Q[np.abs(Q[:, 0] - xc) < 0.6*MM]
        for y, z in Q[:, 1:3]:
            x0, y0 = px(y, z); dr.rectangle([x0, y0, x0+1, y0+1], fill=COL[k])
    cx, cy = px(C[1], C[2]); dr.line([cx-8, cy, cx+8, cy], fill=0); dr.line([cx, cy-8, cx, cy+8], fill=0)
    x0, y0 = px(-0.1, 1.05); dr.line([x0, y0, x0 + 20*MM*s, y0], fill=0, width=3); dr.text((x0, y0+6), '20 mm', fill=0)
    dr.text((10, 10), name + '   blue: inner layer   gold/purple/green: top (middle, sides)   grey: skin   +: bun base', fill=0)
    panels.append(im)
out = Image.new('RGB', (W*2, panels[0].height), 'white'); out.paste(panels[0], (0, 0)); out.paste(panels[1], (W, 0)); out.save(sys.argv[3])
