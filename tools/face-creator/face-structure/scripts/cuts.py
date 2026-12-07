# section cuts of a mesh npz (x, up z, forward y; mm): plane slices as line segments
import numpy as np
def cut(V,F,axis,val,keep=None):
    d=V[:,axis]-val; T=F
    if keep is not None: T=F[keep(V[F].mean(1))]
    s=d[T]; m=(s.min(1)<0)&(s.max(1)>=0); T=T[m]; s=s[m]; segs=[]
    P=V[T]
    out=[]
    for a,b in ((0,1),(1,2),(2,0)):
        cr=(s[:,a]<0)!=(s[:,b]<0); t=np.where(cr,s[:,a]/(s[:,a]-s[:,b]+1e-12),np.nan)
        out.append(P[:,a]+t[:,None]*(P[:,b]-P[:,a]))
    out=np.stack(out,1)      # n,3,3 with nan rows
    ok=~np.isnan(out[:,:,0]); segs=np.array([o[k][:2] for o,k in zip(out,ok) if k.sum()>=2])
    return segs
