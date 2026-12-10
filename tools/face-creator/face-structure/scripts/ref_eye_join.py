# The eye's surroundings taken from the face: the built eye keeps its lids (out to the upper fold and the lower lid's roll);
# past them the surface eases (C1 smoothstep in front-view distance from the opening) onto the face's own skin, so the
# brow, sulcus, lid-cheek junction, nasal wall and temple come from the face, not from the cage's straight ramp and
# its drifting outer rings.   python3 fitband.py EYE.npz HEAD.npz OUT.npz [D0 D1]
import numpy as np, sys, trimesh
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from zbuf import raster
from scipy.ndimage import map_coordinates, distance_transform_edt
from matplotlib import path as mpath
E=dict(np.load(sys.argv[1])); h=np.load(sys.argv[2]); out=sys.argv[3]
D0=float(sys.argv[4]) if len(sys.argv)>4 else 5.5; D1=float(sys.argv[5]) if len(sys.argv)>5 else 13.0
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
o=np.array([29.69,115.15,79.26]); SV=E['skinV'].astype(float); SF=E['skinF']
pm=trimesh.Trimesh(SV,SF,process=False)
e=np.sort(pm.edges,axis=1); g=trimesh.grouping.group_rows(e,require_count=1); comps=trimesh.graph.connected_components(e[g],min_len=3)
loop=[c for c in comps if np.abs(SV[c][:,1]).max()<8][0]; L=SV[loop][:,:2]; L=L[np.argsort(np.arctan2(L[:,1]+1,L[:,0]))]
x0,x1,y0,y1,res=-34,34,-26,26,0.1; W=int((x1-x0)/res); H=int((y1-y0)/res)
gx,gy=np.meshgrid(x0+(np.arange(W)+0.5)*res, y1-(np.arange(H)+0.5)*res)
Om=mpath.Path(L).contains_points(np.c_[gx.ravel(),gy.ravel()]).reshape(H,W); Dout=distance_transform_edt(~Om)*res
b=np.full((H,W),-1e9); Lb=np.zeros((H,W),np.int8); raster(h['V'].astype(float)-o,h['F'],x0,x1,y0,y1,res,b,1,Lb)
samp=lambda A,p: map_coordinates(A,[(y1-p[:,1])/res-0.5,(p[:,0]-x0)/res-0.5],order=1,mode='nearest')
# the face's skin round the eye still carries the creator's old lids (its fold and lower-lid creases, cut for the old,
# smaller opening); next to the new lids the target is the face's form without them: its depth low-passed over 2.5 mm
# (sigma), which keeps the brow, the cheek and the nasal wall as masses; the raw skin comes back further out
from scipy.ndimage import gaussian_filter
mk=(Lb==1)&~Om; bm=np.where(mk,b,0.0); sm=gaussian_filter(bm,25)/np.maximum(gaussian_filter(mk.astype(float),25),1e-6)
d=samp(Dout,SV); hz=samp(b,SV); hs=samp(sm,SV); w1=ss(D0,D0+5,d); w2=ss(D0+5,D1,d)
# and the raw skin again at the patch's own outer edge (the export oval and its cut above the brow), so it meets the face there
oute=np.unique(e[g][~np.isin(e[g],loop).any(1)]); from scipy.spatial import cKDTree; de,_=cKDTree(SV[oute][:,:2]).query(SV[:,:2]); w2=np.maximum(w2,ss(3.0,0.5,de))
tgt=hs*(1-w2)+hz*w2; w=w1*(SV[:,2]>-12)*(hz>-60)      # (the socket's lining behind the opening stays)
SV2=SV.copy(); SV2[:,2]=SV[:,2]*(1-w)+tgt*w
E['skinV']=SV2.astype(np.float32); E['dopen']=d.astype(np.float32); E['loopxy']=L.astype(np.float32); np.savez_compressed(out,**E)
print('moved max %.2f mm; band %.1f..%.1f mm from the opening'%(np.abs(SV2-SV).max(),D0,D1))
