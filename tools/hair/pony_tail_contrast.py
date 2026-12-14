"""Tail contrast gauge: inner-layer (dark 10th pct over median), strand-scale (under 2 mm) and lock-scale (6 to 20 mm
band) luminance variation across a tail crop, to compare a creator shot with the Blender render.
    python3 pony_tail_contrast.py IMAGE@x0,y0,x1,y1@mm_per_px [...]
"""
import sys, numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d
def m(path, box, mm_per_px):
    a=np.asarray(Image.open(path).convert('L').crop(box),float)/255
    med=np.median(a); p10,p90=np.percentile(a,[10,90])
    rows=a[::4]
    # lock scale: band 6-20 mm across the tail; strand scale: under 2 mm
    s=lambda w: gaussian_filter1d(rows, w/mm_per_px/2.355, axis=1)
    lock=(s(6)-s(20)).std(); strand=(rows-s(2)).std()
    print('%-40s median %.2f  dark10/median %.2f  light90/median %.2f  lock-scale %.3f  strand-scale %.3f  lock/strand %.2f'%(path.split('/')[-1][:40],med,p10/med,p90/med,lock/med,strand/med,lock/strand))
for spec in sys.argv[1:]:
    p,b,s=spec.split('@'); m(p,tuple(int(x) for x in b.split(',')),float(s))
