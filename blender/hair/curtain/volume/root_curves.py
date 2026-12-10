import sys, numpy as np
sys.path.insert(0,'blender/hair/curtain'); sys.path.insert(0,'blender/hair/curtain/volume')
import lift_field as LF
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=dict(np.load(sys.argv[1])); G=d['guides']*1000; R=d['roots']*1000; p=d['part']
V=d['head_v']*1000; tree=cKDTree(V)
HC=np.array(LF.GD.HC)*LF.GD.M_PER_HH*1000
fig,ax=plt.subplots(1,2,figsize=(14,5.5))
groups={'part / top':(np.abs(R[:,0])<8)&(R[:,1]<0)&(R[:,2]>215),'side (temple)':(np.abs(R[:,0])>45)&(R[:,1]<0)&(R[:,2]>150)&(R[:,2]<190),'crown/back':(R[:,1]>40)&(R[:,2]>190)}
cols=['r','g','b']; stats={}
for (nm,m),c in zip(groups.items(),cols):
    idx=np.where(m&(p==1))[0][::max(1,m.sum()//12)]
    for k,i in enumerate(idx):
        g=G[i][~np.isnan(G[i][:,0])]; L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(g,axis=0),axis=1))]; g=g[L<90]; L=L[L<90]
        h=tree.query(g)[0]
        ax[0].plot(L,h,c=c,lw=0.7,label=nm if k==0 else None)
        # height reached after 10 mm and the arc length to reach 80% of the max
        stats.setdefault(nm,[]).append((np.interp(10,L,h), L[np.argmax(h>=0.8*h.max())], h.max()))
ax[0].set_xlabel('length along the hair from the root, mm'); ax[0].set_ylabel('height above scalp, mm'); ax[0].legend(); ax[0].set_title('Our root curves: height off the scalp')
# reference: base-control rise + 19 mm round-brush arc onto a 30 mm lift
Rb=19.05
for base,ls in ((135,'-'),(90,'--'),(45,':')):
    a=np.radians(min(base,90)); x=[0];y=[0];th=a
    # rise straight until arc of radius Rb tops out at 30 mm, then arc over to horizontal
    top=30.0; rise=max(0,(top-Rb*(1-np.cos(th)))/np.sin(th)) if th>0 else 0
    s=np.linspace(0,rise,30); x=list(s*np.cos(th)); y=list(s*np.sin(th))
    ph=np.linspace(th,0,40); cx=x[-1]-(-Rb*np.sin(th)); 
    xa=x[-1]+Rb*(np.sin(th)-np.sin(ph)); ya=y[-1]+Rb*(np.cos(ph)-np.cos(th))
    X=np.r_[x,xa,xa[-1]+np.linspace(0,40,10)]; Y=np.r_[y,ya,np.full(10,ya[-1])]
    LL=np.r_[0,np.cumsum(np.hypot(np.diff(X),np.diff(Y)))]
    ax[1].plot(X,Y,'k',ls=ls,label=f'{base}° base control + 19 mm brush arc')
ax[1].set_aspect('equal'); ax[1].set_xlabel('along the scalp, mm'); ax[1].set_ylabel('height, mm'); ax[1].legend(fontsize=8); ax[1].set_title('Reference root shape (side section)')
# our curves in the same section terms: height vs distance along the scalp
for (nm,m),c in zip(groups.items(),cols):
    for i in np.where(m&(p==1))[0][::max(1,m.sum()//6)]:
        g=G[i][~np.isnan(G[i][:,0])][:90]; h=tree.query(g)[0]; s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(tree.data[tree.query(g)[1]],axis=0),axis=1))]
        ax[1].plot(s,h,c=c,lw=0.6,alpha=0.7)
ax[1].set_xlim(0,90); ax[1].set_ylim(0,40)
plt.tight_layout(); plt.savefig(sys.argv[2],dpi=90)
for k,v in stats.items():
    v=np.array(v); print(k,'height at 10 mm: %.1f, length to 80%% of lift: %.0f mm, max %.1f'%(np.median(v[:,0]),np.median(v[:,1]),np.median(v[:,2])))
