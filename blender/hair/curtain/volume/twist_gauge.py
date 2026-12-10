import numpy as np, sys
from scipy.spatial import cKDTree
def twist(d, sel, zs=(150,100,50,0,-50,-100)):
    G=d['guides']*1000; R=d['roots']*1000
    th0=np.degrees(np.arctan2(R[sel,0],-R[sel,1]))
    tr=cKDTree(R[sel]); pairs=np.array(sorted(tr.query_pairs(8.0)))
    pairs=pairs[np.abs(th0[pairs[:,0]]-th0[pairs[:,1]])>2]   # pairs that differ around the head
    out={}
    for z in zs:
        th=np.full(len(sel),np.nan)
        for k,i in enumerate(sel):
            g=G[i][~np.isnan(G[i][:,0])]; m=np.where(np.abs(g[:,2]-z)<1.5)[0]
            if len(m): q=g[m[0]]; th[k]=np.degrees(np.arctan2(q[0],-q[1]))
        a,b=pairs[:,0],pairs[:,1]; ok=np.isfinite(th[a])&np.isfinite(th[b])
        flip=np.sign(th0[a]-th0[b])!=np.sign(th[a]-th[b])
        out[z]=(int(ok.sum()), round(100*flip[ok].mean(),1) if ok.any() else None)
    return out
if __name__=='__main__':
    d=dict(np.load(sys.argv[1])); R=d['roots']*1000
    for side in (-1,1):
        sel=np.where((R[:,1]<12)&(d['side']==side)&(d['part']==1))[0]
        print('side',side,'front section: z -> (pairs, % crossed)', twist(d,sel))
