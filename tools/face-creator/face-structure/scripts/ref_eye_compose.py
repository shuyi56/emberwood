# Put the joined eye (ref_eye_join.py) into the whole head, both sides mirrored.  python3 ref_eye_compose.py HEAD.npz EYE_JOINED.npz OUT.npz [D1]
# head outside D1-1.5 mm from each opening, the fitted eye inside D1+0.5 (the two overlap on the same surface: no crack)
import numpy as np, sys
from scipy.ndimage import distance_transform_edt
from matplotlib import path as mpath
from scipy.ndimage import map_coordinates
h=np.load(sys.argv[1]); E=np.load(sys.argv[2]); out=sys.argv[3]; D1=float(sys.argv[4]) if len(sys.argv)>4 else 13.0
V=h['V'].astype(float); F=h['F']; o=np.array([29.69,115.15,79.26]); SV=E['skinV'].astype(float); SF=E['skinF']; L=E['loopxy']
x0,x1,y0,y1,res=-40,40,-34,34,0.1; W=int((x1-x0)/res); H=int((y1-y0)/res)
gx,gy=np.meshgrid(x0+(np.arange(W)+0.5)*res, y1-(np.arange(H)+0.5)*res)
Dout=distance_transform_edt(~mpath.Path(L).contains_points(np.c_[gx.ravel(),gy.ravel()]).reshape(H,W))*res
samp=lambda p: map_coordinates(Dout,[(y1-p[:,1])/res-0.5,(p[:,0]-x0)/res-0.5],order=1,mode='nearest',cval=99)
keep=np.ones(len(F),bool); C=V[F].mean(1)
# where the fitted eye really covers (its triangles in front view, eroded 0.5 mm): the head is only removed there
from scipy.ndimage import binary_erosion
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from zbuf import raster
bc=np.full((H,W),-1e9); Lc=np.zeros((H,W),np.int8); dpt0=E['dopen'][SF].mean(1); raster(SV,SF[dpt0<D1+0.5],x0,x1,y0,y1,res,bc,1,Lc); cov=binary_erosion(Lc>0,iterations=5).astype(float)
covs=lambda p: map_coordinates(cov,[(y1-p[:,1])/res-0.5,(p[:,0]-x0)/res-0.5],order=0,mode='constant',cval=0)
for s in (1,-1):
    Q=(C-o*[s,1,1])*[s,1,1]; inb=(np.abs(Q[:,0])<x1)&(np.abs(Q[:,1])<y1)&(Q[:,2]>-30)
    keep&=~(inb&(samp(Q)<D1-1.5)&(covs(Q)>0.5))
Vs=[V]; Fs=[F[keep]]; dpt=E['dopen'][SF].mean(1); kp=dpt<D1+0.5
for s in (1,-1):
    P=SV*[s,1,1]+o*[s,1,1]; P[:,2]-=0.03*(E['dopen']>D1-1.5); Ff=SF[kp][:,::-1] if s==1 else SF[kp]; Fs.append(Ff+sum(len(v) for v in Vs)); Vs.append(P)      # (the eye patch's own faces wind inward; reversed here so its normals face out like the head's, 2026-12-10)
np.savez_compressed(out,V=np.vstack(Vs),F=np.vstack(Fs),ballV=E['ballV'],carV=E['carV'],carF=E['carF'],ballF=E['ballF'],o=o)
