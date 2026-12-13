import sys, numpy as np, os
sys.path.insert(0,'tools/mannequin'); import clay_views as CV
import bpy
from PIL import Image, ImageDraw
d=np.load('/tmp/mhb/skin.npz'); V,F=d['V'],[list(f) for f in d['F']]
tiles=[]
for vn,az in CV.VIEWS:
    p='/tmp/mhb/v_%d.png'%az; CV.render_view(bpy,[(V,F)],(np.zeros((0,3)),[]),az,600,16,p)
    im=Image.open(p).convert('RGB'); tiles.append((vn,im))
W,H=tiles[0][1].size; s=Image.new('RGB',(W*4,H))
for j,(vn,im) in enumerate(tiles): ImageDraw.Draw(im).text((8,6),'MakeHuman body  '+vn,fill=(255,255,255)); s.paste(im,(j*W,0))
s.save('/tmp/mhb/merge-clay.png')
c=Image.new('RGB',(340*3,320))
for k,j in enumerate((1,2,3)): c.paste(tiles[j][1].crop((130,150,470,470)),(k*340,0))
c.save('/tmp/mhb/merge-closeup.png')
