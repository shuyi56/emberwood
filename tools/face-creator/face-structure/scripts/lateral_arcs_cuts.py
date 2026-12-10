import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, gaussian_filter1d, distance_transform_edt
from matplotlib import path as mpath
sys.path.insert(0,'/home/user/emberwood/tools/face-creator/face-structure/scripts'); from zbuf import raster
x0,x1,y0,y1,res=-75,75,80,135,0.2
F=dict(np.load('latdeps.npz'))
gx,gy=np.meshgrid(x0+(np.arange(F['v23'].shape[1])+0.5)*res, y1-(np.arange(F['v23'].shape[0])+0.5)*res)
o=np.array([29.69,115.15,79.26]); E=np.load('eye21t.npz'); L=E['loopxy']; SV=E['skinV']
xs=gx[0]; ys=gy[:,0]
Lw=np.c_[L[:,0]+o[0], L[:,1]+o[1]]; Dp=distance_transform_edt(~mpath.Path(Lw).contains_points(np.c_[gx.ravel(),gy.ravel()]).reshape(gx.shape))*res
b=np.full(gx.shape,-1e9); Lz=np.zeros(gx.shape,np.int8); raster(SV+o,E['skinF'],x0,x1,y0,y1,res,b,1,Lz); cov=Lz>0
fig,ax=plt.subplots(2,4,figsize=(26,12))
for k,yc in enumerate([100,106,112,120]):
    r=np.argmin(abs(ys-yc)); a=ax[0,k]
    for nm in ('creator','v17','v22','v23'):
        a.plot(xs,F[nm][r],label=nm+' (+x side)',lw=2 if nm=='v23' else 1)
    a.plot(-xs,F['v23'][r],'--',color='k',lw=0.8,label='v23 other side, mirrored')
    xe=xs[(xs>30)&cov[r]].max() if ((xs>30)&cov[r]).any() else np.nan; x15=xs[(xs>30)&(Dp[r]<15)].max()
    a.axvline(xe,color='g',lw=0.8); a.axvline(x15,color='r',lw=0.8,ls=':')
    a.set_xlim(34,68); a.set_ylim(np.nanmin(F['v23'][r][(xs>34)&(xs<68)])-1,np.nanmax(F['v23'][r][(xs>34)&(xs<68)])+1)
    a.set_title('horizontal cut y=%d, x 34..68 (green: patch edge, red dotted: 15 mm)'%yc,fontsize=9); a.grid(alpha=.3)
    if k==0: a.legend(fontsize=7)
    a=ax[1,k]
    for nm in ('creator','v23'):
        z=gaussian_filter1d(F[nm][r],4); a.plot(xs,np.degrees(np.arctan(np.gradient(z,res))),label=nm+' slope deg')
    a.plot(-xs,np.degrees(np.arctan(-np.gradient(gaussian_filter1d(F['v23'][r],4),res))),'--k',lw=.8,label='v23 other side')
    a.axvline(xe,color='g',lw=0.8); a.axvline(x15,color='r',lw=0.8,ls=':'); a.set_xlim(34,68); a.grid(alpha=.3); a.set_title('slope across the cut (a kink = a line in the render)',fontsize=9)
    if k==0: a.legend(fontsize=7)
plt.tight_layout(); plt.savefig('/mnt/project-files/face-sculpt-study/lateral_arcs_cuts.png',dpi=45)
for yc in [96,100,106,112,120]:
    r=np.argmin(abs(ys-yc)); xe=xs[(xs>30)&cov[r]].max()
    for nm in ('creator','v23'):
        z=gaussian_filter1d(F[nm][r],4); sl=np.degrees(np.arctan(np.gradient(z,res)))
        j=np.nonzero((xs>34)&(xs<66))[0]; t=[abs(sl[i+15]-sl[i]) for i in j]; i=j[int(np.argmax(t))]
        print('y%d %-7s patch edge x%.1f | sharpest slope change over 3 mm: %.1f deg at x%.1f | z gap v23-creator at edge %+.2f'%(yc,nm,xe,max(t),xs[i]+1.5,F['v23'][r][np.argmin(abs(xs-xe))]-F['creator'][r][np.argmin(abs(xs-xe))]))
