import sys, json, numpy as np
sys.path.insert(0,'/home/user/emberwood/blender/hair/curtain/volume'); sys.path.insert(0,'/home/user/emberwood/blender/hair/curtain')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import lift_field as LF; GD=LF.GD

from cutexp_helpers import envelope, crest
P='/mnt/project-files/hair-rebuild/curtain-bangs'
parts=GD.load_head(P+'/headmesh.json.gz'); V=parts[0][0]*GD.M_PER_HH*1000; F=parts[0][1]
Nv=LF.vertex_normals(V,F); tree=cKDTree(V)
sets={'h83':P+'/foundations-v/h83-guides.npz','v02':P+'/foundations-v/v02-guides.npz','smooth':'/tmp/w/smooth/guides.npz'}
LONG=True
D={k:dict(np.load(v)) for k,v in sets.items()}
S=D['smooth']; G=S['guides']*1000; p=S['part']; sd=S['side']
fig=plt.figure(figsize=(20,15))
views=[('Front',0,2,lambda g:g[:,1]<0),('Side (left)',1,2,None),('Back',0,2,None),('Top',0,1,None)]
long=np.where(p==1)[0]
for j,(nm,a,b,_) in enumerate(views):
    ax=fig.add_subplot(3,4,j+1); ax.scatter(V[::3,a],V[::3,b],s=0.3,c='#ccc')
    for i in long[::3]:
        g=G[i][~np.isnan(G[i][:,0])]
        ax.plot(g[:,a]*(-1 if nm=='Back' else 1),g[:,b],lw=0.5,c='#b5651d' if sd[i]>0 else '#3b6ea5')
    ax.set_aspect('equal'); ax.set_title(nm+' (every 3rd long guide; brown = left of part, blue = right)'); ax.axis('off')
xb=np.arange(-45,46,1.5); res={}
for j,y in enumerate((-45,-30,-15,0)):
    ax=fig.add_subplot(3,4,5+j)
    for k,c in (('h83','#999'),('v02','#d62728'),('smooth','#2ca02c')):
        g=D[k]['guides']*1000; e=envelope(g,D[k]['part']==1,y,xb); ok=~np.isnan(e); e=np.where(ok,e,np.interp(xb,xb[ok],e[ok])) if ok.sum()>3 else e; ax.plot(xb,e,c=c,label=k,lw=1.6 if k=='smooth' else 1)
        res[f'{k} y{y}']=crest(e,xb)
    
    ax.set_title(f'Coronal cut y={y} mm, long guides only (outer height)'); ax.legend(fontsize=7); ax.set_xlabel('x from part, mm')
# turns and penetration
T={}; pen={}
for k in ('h83','smooth'):
    g=D[k]['guides']*1000; t=[]; inside=0; tot=0
    for i in np.where(D[k]['part']==1)[0]:
        c=g[i][~np.isnan(g[i][:,0])]; e=np.diff(c,axis=0); l=np.linalg.norm(e,axis=1); u=e/(l[:,None]+1e-12)
        a=np.degrees(np.arccos(np.clip((u[1:]*u[:-1]).sum(1),-1,1)))/np.maximum(l[1:],1e-6)  # deg per mm
        t.append(a.max())
        dd,ii=tree.query(c); sgn=((c-V[ii])*Nv[ii]).sum(1); m=(dd<15)&(sgn<-1.0); inside+=m.sum(); tot+=len(c)
    T[k]=np.array(t); pen[k]=round(100*inside/tot,2)
ax=fig.add_subplot(3,2,5); bins=np.r_[0:20:0.5,200]
for k,c in (('h83','#999'),('smooth','#2ca02c')): ax.hist(np.clip(T[k],0,19.9),bins=np.r_[0:20:0.5],alpha=0.6,color=c,label=f'{k}: median {np.median(T[k]):.1f}, max {T[k].max():.0f} deg/mm')
ax.axvline(np.degrees(1/19.05),c='k',ls='--',lw=0.8); ax.text(np.degrees(1/19.05)+0.2,ax.get_ylim()[1]*0.9,'19 mm brush radius',fontsize=8)
ax.set_title('Sharpest bend on each long guide (degrees per mm)'); ax.legend(fontsize=8)
ax=fig.add_subplot(3,2,6); ax.axis('off')
txt=['Coronal cuts, dip at the part / highs (photo: dip 2-6 mm, highs at about +/-20 mm):']
for k,v in res.items(): txt.append(f'  {k}: {v}')
txt.append(f'Points under the scalp >1 mm: h83 {pen["h83"]}%, smooth {pen["smooth"]}%')
ax.text(0,1,'\n'.join(txt),va='top',family='monospace',fontsize=8)
plt.tight_layout(); plt.savefig(sys.argv[1],dpi=90)
Lr=[]
for i in long:
    a=G[i][~np.isnan(G[i][:,0])]; b=D['h83']['guides'][i]*1000; b=b[~np.isnan(b[:,0])]
    Lr.append(np.linalg.norm(np.diff(a,axis=0),axis=1).sum()/np.linalg.norm(np.diff(b,axis=0),axis=1).sum())
print('length ratio', np.percentile(Lr,[5,50,95]))
print(json.dumps(dict(cuts=res,pen=pen,turn={k:[round(float(np.median(v)),2),round(float(v.max()),1)] for k,v in T.items()})))
