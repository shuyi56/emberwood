# clay sheet of a mesh npz (x, up, forward; mm): python3 vsheet.py mesh.npz out.png [eyes.npz]
import sys; sys.path.insert(0,'/tmp/wf/s'); import numpy as np
from rast import render,rot_y,clay; from PIL import Image,ImageDraw
d=np.load(sys.argv[1]); V,F=d['V'],d['F']
if len(sys.argv)>3:
    e=np.load(sys.argv[3]); F=np.vstack([F,e['EF']+len(V)]); V=np.vstack([V,e['EV']])
rx=lambda q:(lambda c,s_:np.array([[1,0,0],[0,c,-s_],[0,s_,c]]))(np.cos(np.radians(q)),np.sin(np.radians(q)))
def row(c,half,views,res=560):
    o=[]
    for Rm,lab in views:
        zb,nb,m=render(V,F,Rm,np.array(c,float),half,res); im=Image.fromarray(clay(nb,m,'key')); ImageDraw.Draw(im).text((6,6),lab,fill=(255,255,90)); o.append(np.array(im))
    return np.hstack(o)
rows=[row([0,22,-45],125,[(rot_y(0),'front'),(rot_y(-35),'3/4'),(rot_y(-90),'side'),(rot_y(-145),'back 3/4')]),
      row([0,5,0],62,[(rot_y(0),'face front'),(rot_y(-35),'face 3/4'),(rot_y(-90),'face side'),(rx(-55),'from below')]),
      row([0,-24,5],32,[(rot_y(0),'mouth front'),(rot_y(-35),'mouth 3/4'),(rot_y(-90),'mouth side'),(rot_y(35),'mouth 3/4 other')]),
      row([82,38,-100],42,[(rot_y(-90),'ear side'),(rot_y(-50),'ear 3/4 front'),(rot_y(-140),'ear 3/4 back'),(rot_y(0),'ear from the front')])]
rows.append(row([-30,-36,0],26,[(rot_y(0),'jaw crease zone front'),(rot_y(25),'turned 25'),(rot_y(50),'turned 50'),(rx(-30),'from below')]))
rows.append(row([0,38,-95],110,[(rot_y(0),'ears from the front'),(rot_y(-20),'turned 20'),(rot_y(180),'from behind'),(rx(60),'from above')]))
sel=[int(q) for q in sys.argv[4].split(',')] if len(sys.argv)>4 else range(4)
Image.fromarray(np.vstack([rows[i] for i in sel])).save(sys.argv[2])
