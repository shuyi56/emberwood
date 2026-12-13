import sys, pickle, numpy as np, glob
sys.path.insert(0,'tools/mannequin'); import clay_views as CV, mh_body as MB
import bpy
from PIL import Image, ImageDraw
d=np.load(sys.argv[1]); out=sys.argv[2]; key=sys.argv[3] if len(sys.argv)>3 else 'V'
mm=float(d['mm']); s=9.29*mm   # mm per HH approx for framing
V=d[key]/s; Q=d['Q']; F=[list(q) for q in Q]
ims=[]
for az in (0,90,180):
    p='/tmp/mhb/r_%d.png'%az; CV.render_view(bpy,[(V,F)],(np.zeros((0,3)),[]),az,300,6,p,ortho=8.2,cz=3.3); im=Image.open(p).convert('RGB'); ims.append(im)
sh=Image.new('RGB',(900,345)); [sh.paste(im,(i*300,0)) for i,im in enumerate(ims)]; sh.save(out)
