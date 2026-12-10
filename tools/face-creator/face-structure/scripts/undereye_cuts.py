# Top-lit zoom under the eye and vertical cuts at x 22, 32, 42.  python3 undereye_cuts.py OUT.png A.npz B.npz C.npz
import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/home/user/emberwood/tools/face-creator/face-structure/scripts'); from zbuf import raster
from scipy.ndimage import gaussian_filter
x0,x1,y0,y1,res=0,60,70,125,0.1
def dep(fn):
    d=np.load(fn); b=np.full((int((y1-y0)/res),int((x1-x0)/res)),-1e9); L=np.zeros(b.shape,np.int8); raster(d['V'].astype(float),d['F'],x0,x1,y0,y1,res,b,1,L); return np.where(L>0,b,np.nan)
fs=sys.argv[2:]; D=[dep(f) for f in fs]; names=[f.split('/')[-1] for f in fs]
def shade(B):
    g=gaussian_filter(np.nan_to_num(B,nan=0),1.5); gy,gx=np.gradient(g,res); n=np.stack([-gx,gy,np.ones_like(gx)],-1); n/=np.linalg.norm(n,axis=-1,keepdims=True)
    l=np.array([0.0,0.6,0.8]); return np.clip((n*l).sum(-1),0,1)
ext=[x0,x1,y0,y1]
fig,ax=plt.subplots(2,len(fs)+0,figsize=(7*len(fs),13))
for j,(B,nm) in enumerate(zip(D,names)):
    ax[0,j].imshow(shade(B),cmap='gray',extent=ext,vmin=0.3,vmax=1); ax[0,j].set_title(nm+' top light (sculptor\'s)')
    for xc in (22,32,42): ax[0,j].axvline(xc,color='r',lw=0.6)
ys=y1-(np.arange(D[0].shape[0])+0.5)*res
for k,xc in enumerate((22,32,42)):
    a=ax[1,k]; c=int((xc-x0)/res)
    for B,nm in zip(D,names): a.plot(B[:,c],ys,label=nm)
    a.set_title('vertical cut x=%d (z forward right)'%xc); a.set_ylim(75,108); a.legend(fontsize=8); a.set_aspect('equal'); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(sys.argv[1],dpi=45)
