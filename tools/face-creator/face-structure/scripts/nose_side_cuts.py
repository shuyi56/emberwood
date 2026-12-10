import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
D=dict(np.load('nosedeps25.npz')); x0,y1,res=-40,125,0.1
xs=x0+(np.arange(D['v25'].shape[1])+0.5)*res
ys_=[112,104,96,84,70]; lab=['inner corner','tear trough','below it','alar groove','nasolabial fold']
fig,ax=plt.subplots(2,5,figsize=(30,10))
for k,(y,l) in enumerate(zip(ys_,lab)):
    r=int((y1-y)/res)
    for nm,st in (('creator','-'),('v24',':'),('v25','-')):
        a=ax[0,k]; a.plot(xs,D[nm][r],st,label=nm,lw=2 if nm=='v25' else 1)
        z=gaussian_filter1d(D[nm][r],4); ax[1,k].plot(xs,np.degrees(np.arctan(np.gradient(z,res))),st,label=nm,lw=2 if nm=='v25' else 1)
    ax[0,k].plot(-xs,D['v25'][r],'--k',lw=.7,label='v25 other side mirrored')
    ax[0,k].set_xlim(0,36); ax[1,k].set_xlim(0,36); ax[0,k].set_title('y=%d (%s): depth, x from the midline'%(y,l),fontsize=9); ax[1,k].set_title('slope (a kink = a line)',fontsize=9)
    zz=D['v25'][r][(xs>0)&(xs<36)]; ax[0,k].set_ylim(np.nanmin(zz)-1,np.nanmax(zz)+1)
    for a in ax[:,k]: a.grid(alpha=.3)
ax[0,0].legend(fontsize=7)
plt.tight_layout(); plt.savefig('/mnt/project-files/face-sculpt-study/nose_side_cuts_v25.png',dpi=40)
