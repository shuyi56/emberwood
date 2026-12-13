"""Lone outer-edge guides become real locks (John 07:59: 'let the currently stray strands that continue the line
between side and chest be real hair to continue the curve properly'). In the render a guide in no lock (tips of 5 or
more within 3 mm) is blended with its root neighbours, so a lone guide on the outer edge shows only as a few stray
hairs. Here the lone front chest guides on the outer edge (chest run beyond the 60th percentile of |x|, per side) are
grouped by path (8-point signature, chained under SIG_MM), and each group of at least MIN members is laid onto its
median path across one piece width (13 mm, curtain.jpg), narrowing over the last 40 mm to the 1.1 mm tip, eased in
over 40 mm from the shoulder (z -50 mm). Smaller groups join the nearest group. Displacement smoothed along length."""
import numpy as np, sys
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
src,out=sys.argv[1],sys.argv[2]; SIG_MM=float(sys.argv[3]) if len(sys.argv)>3 else 12.0; MIN=5
PIECE=0.013; TIP=0.0011; TAPER=0.040; EASE=0.040; NF=120
s_=open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'john_locks.py')).read(); exec(s_[s_.index('def smooth_off'):s_.index('def bez')])
d=dict(np.load(src,allow_pickle=True)); G=d['guides'].copy(); SD=d['side']; Ly=d['depth_layer']
def info(i):
    ok=np.where(np.isfinite(G[i][:,0]))[0]; q=G[i][ok]
    if len(q)<5 or q[-1,2]>=-0.11: return None
    j=np.where(q[:,2]<-0.05)[0]
    if not len(j) or q[j[0],1]>=0.02: return None
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; return ok,q,j[0],s
C={i:info(i) for i in range(len(G))}; C={i:c for i,c in C.items() if c is not None}
ids=np.array(list(C)); T=np.array([C[i][1][-1] for i in ids])
pr=np.array(list(cKDTree(T).query_pairs(0.003)) or [(0,0)])
_,lab=connected_components(coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(len(ids),len(ids))),directed=False)
lone=np.bincount(lab)[lab]<5
def sig(i):
    ok,q,j0,s=C[i]; f=(s[j0:]-s[j0])/(s[-1]-s[j0]); F=np.linspace(0,1,8)
    return np.c_[[np.interp(F,f,q[j0:,a]) for a in (0,2)]].T
def path(i):
    ok,q,j0,s=C[i]; f=(s[j0:]-s[j0])/(s[-1]-s[j0]); F=np.linspace(0,1,NF)
    return np.c_[[np.interp(F,f,q[j0:,a]) for a in (0,1,2)]].T
tot=0; ng=0
for sd in (-1,1):
    m=np.where((SD[ids]==sd))[0]
    xo=np.array([np.abs(C[i][1][C[i][1][:,2]<-0.11,0]).mean() for i in ids[m]])
    edge=m[(xo>np.percentile(xo,60))&lone[m]]
    E=ids[edge]
    if len(E)<MIN: continue
    S=np.array([sig(i).ravel() for i in E])/np.sqrt(8)
    pr=np.array(list(cKDTree(S).query_pairs(SIG_MM/1000)) or [(0,0)])
    _,gl=connected_components(coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(len(E),len(E))),directed=False)
    sz=np.bincount(gl); big=np.where(sz>=MIN)[0]
    if not len(big): big=[np.argmax(sz)]
    cent={g:np.median(S[gl==g],0) for g in big}
    for k in range(len(E)):
        if gl[k] not in cent: gl[k]=min(cent,key=lambda g:np.linalg.norm(S[k]-cent[g]))
    for g in cent:
        mem=E[gl==g]; Pm=np.median([path(i) for i in mem],axis=0)
        A=Pm[:,[0,2]]; Tn=np.gradient(A,axis=0); Tn/=np.linalg.norm(Tn,axis=1)[:,None]+1e-12; N=np.c_[-Tn[:,1],Tn[:,0]]
        sA=np.r_[0,np.cumsum(np.linalg.norm(np.diff(A,axis=0),axis=1))]; w=np.clip((sA[-1]-sA)/TAPER,0,1); w=w*w*(3-2*w); half=(TIP+(PIECE-TIP)*w)/2
        cv=np.sign(np.cross(np.r_[Tn[0],0],np.r_[Tn[-1],0])[2]) or 1.0     # lime on the convex (outer) side
        order=sorted(mem,key=lambda i:(0 if Ly[i]==0 else 1, -cv*float(((sig(i)-Pm[::NF//8][:8,[0,2]])*N[::NF//8][:8]).sum())))
        for r,i in enumerate(order):
            v=1-2*r/max(len(order)-1,1); ok,q,j0,s=C[i]; f=np.clip((s-s[j0])/(s[-1]-s[j0]),0,1); F=np.linspace(0,1,NF)
            E2=A-cv*N*(v*half)[:,None]
            tgt=np.c_[np.interp(f,F,E2[:,0]),np.interp(f,F,E2[:,1])]
            e=np.clip((s-s[j0]+EASE)/EASE,0,1); e=e*e*(3-2*e)
            off=np.zeros_like(q); off[:,[0,2]]=tgt-q[:,[0,2]]; off[:j0]=off[j0]
            G[i][ok]=q+smooth_off(s,e[:,None]*off)
        tot+=len(mem); ng+=1
d['guides']=G; np.savez_compressed(out,**d); print('edge locks',ng,'guides gathered',tot)
