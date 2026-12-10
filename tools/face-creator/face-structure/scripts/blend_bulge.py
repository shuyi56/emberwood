# Where the skull skin pushes out, split the push into the parts, their smooth union and the join with the old skin.
import numpy as np, sys, trimesh
sys.path.insert(0,'.'); from skull_complex import build, TISSUE, smin, carve
from skull_skin import weight
d=np.load('/tmp/wf/jw/ref_head.npz'); V=d['V'].astype(float); F=d['F']
n19=np.load('/tmp/wf/sk2/new19.npz')
m=trimesh.Trimesh(V,F,process=True); 
key=np.round(V/0.01).astype(np.int64); _,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
nu=inv.max()+1; Vu=np.zeros((nu,3)); Vu[inv]=V; N=trimesh.Trimesh(Vu,inv[F],process=False).vertex_normals[inv]
w=weight(V)
def root(f,ts):
    sg=np.sign(f); cr=(sg[:,:-1]<=0)&(sg[:,1:]>0); tm=0.5*(ts[:-1]+ts[1:]); dist=np.where(cr,np.abs(tm)[None,:],1e9); j=np.argmin(dist,1); ok=cr[np.arange(len(f)),j]
    f0=f[np.arange(len(f)),j]; f1=f[np.arange(len(f)),j+1]; return np.where(ok, ts[j]+(ts[j+1]-ts[j])*(-f0)/np.maximum(f1-f0,1e-9), np.nan)
for name,sel in [('cheekbone',(V[:,0]>35)&(V[:,1]>88)&(V[:,1]<108)&(V[:,2]>-15)),('jaw',(V[:,0]>20)&(V[:,1]>15)&(V[:,1]<45)&(V[:,2]>-15))]:
    ii=np.nonzero(sel&(w>0.3))[0]; ii=ii[np.argsort(-n19['disp'][ii])][:400:20]
    ts=np.arange(-14,14.01,0.25); P=V[ii][:,None,:]+N[ii][:,None,:]*ts[None,:,None]
    _,s,parts,_=build(P,TISSUE)
    hard=np.min(np.stack([parts[k] for k in parts if k not in('orbit','arch')]),0)
    old=ts[None,:]+3*carve(P)
    r_s=root(s,ts); r_hard=root(hard,ts); r_union=root(np.minimum(old,s),ts); r_full=root(smin(old,s,TISSUE['k']),ts)
    best=[min(((parts[k][i]-0)**2).argmin() for k in []) if False else '' for i in range(len(ii))]
    print(name)
    for q,i in enumerate(ii):
        pv={k:round(float(root(parts[k][q:q+1],ts)[0]),1) for k in parts if k not in('orbit','arch')}
        print(' y%.0f z%.0f disp19 %.2f | hardmin %.2f smin-parts %.2f union-with-old %.2f full %.2f | %s'%(V[i,1],V[i,2],n19['disp'][i],r_hard[q],r_s[q],r_union[q],r_full[q],pv))
