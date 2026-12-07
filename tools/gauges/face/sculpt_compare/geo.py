import numpy as np
from collections import defaultdict
def boundary_loops(F):
    E=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]])
    Es=np.sort(E,1); u,inv,cnt=np.unique(Es,axis=0,return_inverse=True,return_counts=True)
    b=E[cnt[inv]==1]
    nxt=defaultdict(list)
    for a,c in b: nxt[a].append(c)
    seen=set(); loops=[]
    for a,c in b:
        if (a,c) in seen: continue
        loop=[a]; cur=a; nx=c
        while True:
            seen.add((cur,nx)); loop.append(nx); cur=nx
            cand=[q for q in nxt[cur] if (cur,q) not in seen]
            if not cand: break
            nx=cand[0]
            if nx==loop[0]: seen.add((cur,nx)); break
        loops.append(np.array(loop))
    return loops
def slice_plane(V,F,axis,val):
    """segments of mesh ∩ plane coord[axis]=val -> (n,2,3)"""
    d=V[:,axis]-val; s=np.sign(d[F])
    m=~((s[:,0]==s[:,1])&(s[:,1]==s[:,2]))
    T=F[m]; segs=[]
    for i,j in [(0,1),(1,2),(2,0)]:
        a,b=T[:,i],T[:,j]; c=(d[a]*d[b])<0
        t=d[a]/(d[a]-d[b]+1e-30); P=V[a]+(V[b]-V[a])*t[:,None]
        P[~c]=np.nan; segs.append(P)
    S=np.stack(segs,1)  # (n,3,3) with 2 valid
    out=[]
    for row in S:
        v=row[~np.isnan(row[:,0])]
        if len(v)>=2: out.append(v[:2])
    return np.array(out)
