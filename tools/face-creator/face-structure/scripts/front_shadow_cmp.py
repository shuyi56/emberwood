# Before/after of the cheek front: lit clay, depth against the creator, change in curvature.  python3 front_shadow_cmp.py OUT.png  (paths inside: creator head, c17, c21)
import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/home/user/emberwood/tools/face-creator/face-structure/scripts'); from zbuf import raster
from scipy.ndimage import gaussian_filter
x0,x1,y0,y1,res=-5,65,40,125,0.2
def dep(fn):
    d=np.load(fn); b=np.full((int((y1-y0)/res),int((x1-x0)/res)),-1e9); L=np.zeros(b.shape,np.int8); raster(d['V'].astype(float),d['F'],x0,x1,y0,y1,res,b,1,L); return np.where(L>0,b,np.nan)
A=dep('/tmp/wf/jw/ref_head.npz'); C0=dep('c17.npz'); C1=dep('/tmp/wf/v21/c21.npz')
def shade(B):
    g=gaussian_filter(np.nan_to_num(B,nan=0),1.0); gy,gx=np.gradient(g,res); n=np.stack([-gx,gy,np.ones_like(gx)],-1); n/=np.linalg.norm(n,axis=-1,keepdims=True)
    l=np.array([-0.45,0.55,0.70]); l/=np.linalg.norm(l); return np.clip((n*l).sum(-1),0,1)
def curv(B):
    g=gaussian_filter(np.nan_to_num(B,nan=0),4); return -(np.gradient(np.gradient(g,res,axis=0),res,axis=0)+np.gradient(np.gradient(g,res,axis=1),res,axis=1))
ext=[x0,x1,y0,y1]; ka=curv(A)
fig,ax=plt.subplots(3,2,figsize=(14,25))
for j,(C,t) in enumerate([(C0,'v17 (before)'),(C1,'v21 (after)')]):
    ax[0,j].imshow(shade(C),cmap='gray',extent=ext); ax[0,j].set_title(t+', lit clay, left side of face')
    im=ax[1,j].imshow(np.clip(C-A,-3,3),cmap='RdBu_r',vmin=-3,vmax=3,extent=ext); ax[1,j].set_title(t+' minus creator, mm (red forward)')
    im2=ax[2,j].imshow(np.clip(curv(C)-ka,-0.08,0.08),cmap='PuOr',extent=ext); ax[2,j].set_title(t+': new creases (purple) and ridges (orange)')
    k=curv(C)-ka; reg=(~np.isnan(C))&(np.mgrid[y1:y0:-res,x0:x1:res][0][:k.shape[0],:k.shape[1]]<100)&(np.mgrid[y1:y0:-res,x0:x1:res][0][:k.shape[0],:k.shape[1]]>65)
    print(t,'cheek-front |curv change| mean %.4f p95 %.4f; |depth change| p95 %.2f max %.2f'%(np.nanmean(abs(k[reg])),np.nanpercentile(abs(k[reg]),95),np.nanpercentile(abs((C-A)[reg]),95),np.nanmax(abs((C-A)[reg]))))
plt.colorbar(im,ax=ax[1,1]); plt.colorbar(im2,ax=ax[2,1])
for a in ax.ravel(): a.set_xlim(x0,x1); a.set_ylim(y0,y1)
plt.tight_layout(); plt.savefig(sys.argv[1],dpi=40)
