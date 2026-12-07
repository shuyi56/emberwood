import sys; sys.path.insert(0,'/tmp/wf/s'); import numpy as np
from rast import render,rot_y,clay; from PIL import Image,ImageDraw
rows=[]
for a in sys.argv[2:]:
    lab,mf=a.split('='); d=np.load(mf); V,F=d['V'],d['F']; o=[]
    for R,cc,h,l in [(rot_y(0),[-72,12,-90],34,'lower ear from the front'),(rot_y(35),[-72,12,-90],34,'lower ear 3/4'),(rot_y(60),[-76,14,-92],36,'lower ear 3/4 front'),(rot_y(90),[-80,14,-95],36,'lower ear side'),(rot_y(0),[0,30,-60],110,'front'),(rot_y(35),[0,22,-45],125,'3/4')]:
        zb,nb,m=render(V,F,R,np.array(cc,float),h,500); im=Image.fromarray(clay(nb,m,'key')); ImageDraw.Draw(im).text((6,6),lab+', '+l,fill=(255,255,90)); o.append(np.array(im))
    rows.append(np.hstack(o))
Image.fromarray(np.vstack(rows)).save(sys.argv[1])
