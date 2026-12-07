import sys; sys.path.insert(0,'/tmp/wf/s'); import numpy as np
from rast import render,rot_y,clay; from PIL import Image,ImageDraw
d=np.load(sys.argv[1]); V,F=d['V'],d['F']
rx=lambda q:(lambda c,s_:np.array([[1,0,0],[0,c,-s_],[0,s_,c]]))(np.cos(np.radians(q)),np.sin(np.radians(q)))
def row(views,res=520):
    o=[]
    for R,c,h,lab in views:
        zb,nb,m=render(V,F,R,np.array(c,float),h,res); im=Image.fromarray(clay(nb,m,'key')); ImageDraw.Draw(im).text((6,6),lab,fill=(255,255,90)); o.append(np.array(im))
    return np.hstack(o)
c=[80,31,-95]
r1=row([(rot_y(-90),c,42,'ear side'),(rot_y(-55),c,42,'ear 3/4 front'),(rot_y(-125),c,42,'ear 3/4 back'),(rot_y(-180),c,42,'ear from behind')])
r2=row([(rot_y(0),[0,30,-60],110,'front'),(rot_y(-35),[0,22,-45],125,'3/4'),(rot_y(-90),[0,22,-45],125,'side'),(rot_y(180),[0,30,-60],110,'behind')])
Image.fromarray(np.vstack([r1,r2])).save(sys.argv[2])
