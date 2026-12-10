import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, distance_transform_edt
from matplotlib import path as mpath
x0,x1,y0,y1,res=-75,75,80,135,0.2
F=dict(np.load('latdeps.npz')); ext=[x0,x1,y0,y1]
gx,gy=np.meshgrid(x0+(np.arange(F['v23'].shape[1])+0.5)*res, y1-(np.arange(F['v23'].shape[0])+0.5)*res)
o=np.array([29.69,115.15,79.26]); E=np.load('eye21t.npz'); L=E['loopxy']
SV=E['skinV']; 
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
Dl={}
for s in (1,-1):
    Lw=np.c_[(L[:,0]+o[0])*s, L[:,1]+o[1]]
    Dl[s]=distance_transform_edt(~mpath.Path(Lw).contains_points(np.c_[gx.ravel(),gy.ravel()]).reshape(gx.shape))*res
D=np.minimum(Dl[1],Dl[-1])
# patch outer edge: convex hull-ish of patch xy -> use raster coverage of patch
import sys; sys.path.insert(0,'/home/user/emberwood/tools/face-creator/face-structure/scripts'); from zbuf import raster
cov=np.zeros(gx.shape)
for s in (1,-1):
    P=SV*[s,1,1]+o*[s,1,1]; b=np.full(gx.shape,-1e9); Lz=np.zeros(gx.shape,np.int8); raster(P,E['skinF'],x0,x1,y0,y1,res,b,1,Lz); cov=np.maximum(cov,Lz>0)
def shade(B,l):
    g=gaussian_filter(np.nan_to_num(B,nan=0),1.0); gy_,gx_=np.gradient(g,res); n=np.stack([-gx_,gy_,np.ones_like(gx_)],-1); n/=np.linalg.norm(n,axis=-1,keepdims=True)
    l=np.array(l,float); l/=np.linalg.norm(l); return np.clip((n*l).sum(-1),0,1)
def curv(B,s=3): g=gaussian_filter(np.nan_to_num(B,nan=0),s); return -(np.gradient(np.gradient(g,res,axis=0),res,axis=0)+np.gradient(np.gradient(g,res,axis=1),res,axis=1))
fig,ax=plt.subplots(2,3,figsize=(27,13))
for a,k in zip(ax[0],['creator','v22','v23']):
    a.imshow(shade(F[k],[0,0.35,1]),cmap='gray',extent=ext,vmin=0.6,vmax=1); a.set_title(k+': front light (as the Blender front view), contrast stretched')
kc=curv(F['creator'])
for a,k in zip(ax[1],['v17','v22','v23']):
    im=a.imshow(np.clip(curv(F[k])-kc,-0.06,0.06),cmap='PuOr',extent=ext); a.set_title(k+': curvature minus the creator (purple new crease, orange new ridge)')
for a in ax.ravel():
    a.contour(gx,gy,D,levels=[5.5,15,24],colors=['m','r','b'],linewidths=0.7)
    a.contour(gx,gy,cov,levels=[0.5],colors=['g'],linewidths=0.9)
    a.set_xlim(x0,x1); a.set_ylim(y0,y1)
fig.suptitle('magenta: lid kept (5.5 mm); red: eye band ends (15 mm); blue: 24 mm (v23 fill, under the eye only); green: edge of the eye patch',fontsize=14)
plt.tight_layout(); plt.savefig('/mnt/project-files/face-sculpt-study/lateral_arcs_map.png',dpi=40)
