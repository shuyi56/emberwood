# Vertical cuts across the lid-cheek junction (creator, skull skin, versions) with the orbit, zygoma and maxilla bone and the band lines, plus curvature.
import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/home/user/emberwood/tools/face-creator/face-structure/scripts'); from zbuf import raster
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
from matplotlib import path as mpath
sys.path.insert(0,'/home/user/emberwood/tools/face-creator/face-structure/scripts'); from skull_complex import build, TISSUE
x0,x1,y0,y1,res=20,62,80,118,0.1
def dep(fn):
    d=np.load(fn); b=np.full((int((y1-y0)/res),int((x1-x0)/res)),-1e9); L=np.zeros(b.shape,np.int8); raster(d['V'].astype(float),d['F'],x0,x1,y0,y1,res,b,1,L); return np.where(L>0,b,np.nan)
F={'creator':dep('/tmp/wf/jw/ref_head.npz'),'skull skin only':dep('/tmp/wf/sk2/new21.npz'),'v17':dep('/tmp/wf/conn/c17.npz'),'v22 final':dep('c21t.npz')}
o=np.array([29.69,115.15,79.26]); L=np.load('eye21t.npz')['loopxy']
gx,gy=np.meshgrid(x0+(np.arange(F['creator'].shape[1])+0.5)*res, y1-(np.arange(F['creator'].shape[0])+0.5)*res)
Dop=distance_transform_edt(~mpath.Path(L+o[:2]).contains_points(np.c_[gx.ravel(),gy.ravel()]).reshape(gx.shape))*res
ys=y1-(np.arange(gx.shape[0])+0.5)*res
xs=[34,38,42,46,50]
fig,ax=plt.subplots(2,len(xs),figsize=(5*len(xs),13))
for k,xc in enumerate(xs):
    c=int((xc-x0)/res); a=ax[0,k]
    for nm,B in F.items(): a.plot(B[:,c],ys,label=nm,lw=1.3 if nm!='v22 final' else 2.2)
    # bone: zygoma/orbit surface along z at this x
    zz=np.arange(40,100,0.5); P=np.stack(np.meshgrid([xc],ys[::10],zz,indexing='ij'),-1)[0]
    _,_,_,bone=build(P,TISSUE)
    for nm,col in (('orbit','k'),('zygoma','brown'),('maxilla','gray')):
        bz=np.array([zz[np.nonzero(r<0)[0].max()] if (r<0).any() else np.nan for r in bone[nm]]); a.plot(bz,ys[::10],':',color=col,label=nm+' bone')
    for D,st in ((5.5,'--'),(15,'-.')):
        i=np.argmin(abs(Dop[:,c]-D)+ (ys>o[1])*99); a.axhline(ys[i],ls=st,color='m',lw=0.8)
    a.set_title('vertical cut x=%d (magenta: lid band 5.5 / face 15 mm)'%xc,fontsize=9); a.set_ylim(84,112); a.set_aspect('equal'); a.grid(alpha=.3)
    if k==0: a.legend(fontsize=7)
    a=ax[1,k]
    for nm in ('creator','v22 final','v17'):
        z=gaussian_filter1d(F[nm][:,c],6); kk=-np.gradient(np.gradient(z,res),res); a.plot(kk,ys,label=nm)
    a.axvline(0,color='k',lw=.5); a.set_ylim(84,112); a.set_title('curvature (+ = convex crest)',fontsize=9); a.grid(alpha=.3)
    if k==0: a.legend(fontsize=7)
plt.tight_layout(); plt.savefig('/mnt/project-files/face-sculpt-study/lid_cheek_ridge_cuts.png',dpi=45)
for xc in xs:
    c=int((xc-x0)/res)
    for nm in F:
        z=gaussian_filter1d(F[nm][:,c],6); kk=-np.gradient(np.gradient(z,res),res); m=(ys>88)&(ys<108)
        j=np.nanargmax(np.where(m,kk,-9)); print('x%d %-16s crest y%.1f k%+.2f z%.1f  Dopen %.1f'%(xc,nm,ys[j],kk[j],z[j],Dop[j,c]))
