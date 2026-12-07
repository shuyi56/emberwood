import sys; sys.path.insert(0,'/tmp/wf/s'); import numpy as np
from rast import render,rot_y,clay; from PIL import Image,ImageDraw
def grid_faces(nr,ns,wrap=True,off=0):
    F=[]
    for j in range(nr-1):
        for i in range(ns if wrap else ns-1):
            a=j*ns+i; b_=j*ns+(i+1)%ns; c=a+ns; d=b_+ns; F+= [[a,b_,d],[a,d,c]]
    return np.array(F)+off
def meshes(f):
    d=np.load(f); S=d['head']; nr,ns,_=S.shape; V=[S.reshape(-1,3)]; F=[grid_faces(nr,ns)]; off=nr*ns
    E=d['ear']; NT,NC,_=E.shape
    for sg in (1,-1):
        Q=E.reshape(-1,3)*np.array([sg,1,1]); V.append(Q)
        FF=[]
        for i in range(NT):
            for j in range(NC-1):
                a=i*NC+j; b_=((i+1)%NT)*NC+j; FF+=[[a,b_,b_+1],[a,b_+1,a+1]]
        FF=np.array(FF)+off; F.append(FF if sg==1 else FF[:,::-1]); off+=len(Q)
    V=np.vstack(V); F=np.vstack(F); return V[:,[0,1,2]],F
V,F=meshes(sys.argv[1])
np.savez(sys.argv[2].replace('.png','.npz'),V=V,F=F)
o=[]
for R,c,h,lab in [(rot_y(0),[0,30,-60],120,'front'),(rot_y(-35),[0,22,-45],130,'3/4'),(rot_y(-90),[0,22,-45],130,'side'),(rot_y(180),[0,30,-60],120,'back'),(rot_y(-55),[80,31,-95],42,'ear 3/4 front')]:
    for k in range(2):
        zb,nb,m=render(V,F,R,np.array(c,float),h,520); im=Image.fromarray(clay(nb,m,'key')); ImageDraw.Draw(im).text((6,6),lab,fill=(255,255,90)); o.append(np.array(im)); break
Image.fromarray(np.hstack(o)).save(sys.argv[2])
