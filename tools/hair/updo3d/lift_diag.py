import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
A=np.load('/tmp/u3/blr10/guides.npz'); B=np.load(sys.argv[1]); out=sys.argv[2]
hv=B['head_v']*1000; tr=cKDTree(hv)
def hairs(G):
    return [p[np.isfinite(p).all(1)]*1000 for p in G['cap']]
H0=hairs(A); H1=hairs(B)
R0=np.array([p[0] for p in H0]); R1=np.array([p[0] for p in H1])
j=cKDTree(R0).query(R1)[1]
def arcl(p): return np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
def at(p,s): 
    S=arcl(p); return np.array([np.interp(s,S,p[:,k]) for k in range(3)]).T
lifted=np.array([np.abs(at(p,[10])-at(H0[j[i]],[10])).max()>1.0 for i,p in enumerate(H1)])
print('lifted', lifted.sum(), 'of', len(H1))
L=np.where(lifted)[0]; RL=R1[L]
# 1. neighbour coherence: hairs rooted within 2.5 mm of each other: spread of the offset (point - root) at 5/10/20/40 mm along
SS=[5,10,20,40]; Off=np.array([at(H1[i],SS)-H1[i][0] for i in L])     # (n,4,3)
Off0=np.array([at(H0[j[i]],SS)-H0[j[i]][0] for i in L])
t=cKDTree(RL); pairs=t.query_pairs(2.5,output_type='ndarray')
for nm,O in (('b19',Off0),('b35',Off)):
    d=np.linalg.norm(O[pairs[:,0]]-O[pairs[:,1]],axis=2)
    print(nm,'neighbour spread mm (median/p90) at',SS,':',np.median(d,0).round(1),np.percentile(d,90,0).round(1))
# 2. root frame: per-hair normal (6 mm SVD) and heading, vs neighbours
def normal(r):
    nb=hv[tr.query_ball_point(r,6)]
    if len(nb)<4: return np.full(3,np.nan)
    n=np.linalg.svd(nb-nb.mean(0))[2][2]; return n if np.dot(n,r-np.array([0,-10,110]))>0 else -n
N=np.array([normal(r) for r in RL])
dn=np.degrees(np.arccos(np.clip(np.abs((N[pairs[:,0]]*N[pairs[:,1]]).sum(1)),-1,1)))
print('normal difference between neighbours deg median/p90/max', np.nanmedian(dn).round(1), np.nanpercentile(dn,90).round(1), np.nanmax(dn).round(1))
Hd=np.array([at(H0[j[i]],[6])[0]-H0[j[i]][0] for i in L]); Hd-= (Hd*N).sum(1)[:,None]*N; Hd/=np.linalg.norm(Hd,axis=1)[:,None]
dh=np.degrees(np.arccos(np.clip((Hd[pairs[:,0]]*Hd[pairs[:,1]]).sum(1),-1,1)))
print('heading difference between neighbours deg median/p90', np.nanmedian(dh).round(1), np.nanpercentile(dh,90).round(1))
# 3. kinks: max turning angle per hair over 2 mm steps
def maxturn(p):
    q=at(p,np.arange(0,arcl(p)[-1],2.0)); v=np.diff(q,axis=0); v/=np.linalg.norm(v,axis=1)[:,None]+1e-9
    a=np.degrees(np.arccos(np.clip((v[1:]*v[:-1]).sum(1),-1,1)))
    return (a.max(), np.argmax(a)*2) if len(a) else (0.0, 0.0)
K=np.array([maxturn(H1[i]) for i in L[::10]]); K0=np.array([maxturn(H0[j[i]]) for i in L[::10]])
print('max turn per 2 mm deg median/p90: b19',np.median(K0[:,0]).round(1),np.percentile(K0[:,0],90).round(1),' b35',np.median(K[:,0]).round(1),np.percentile(K[:,0],90).round(1),' where (mm along, median)',np.median(K[:,1]))
# 4. outer envelope roughness on coronal cuts
P=np.concatenate([p for p in H1]); d=tr.query(P)[0]
P0=np.concatenate([p for p in H0]); d0=tr.query(P0)[0]
fig,ax=plt.subplots(2,3,figsize=(21,12))
for c,yc in enumerate((-70,-50,-30)):
    for r,(Q,dq,nm) in enumerate(((P0,d0,'b19'),(P,d,'b35'))):
        Ax=ax[r,c]; m=(np.abs(Q[:,1]-yc)<0.7)&(Q[:,2]>140); hm=(np.abs(hv[:,1]-yc)<0.7)&(hv[:,2]>140)
        Ax.scatter(hv[hm,0],hv[hm,2],s=1,c='0.5'); Ax.scatter(Q[m,0],Q[m,2],s=0.3,c='tab:blue')
        xb=np.arange(-80,90,3); env=[]
        for x in xb:
            k=m&(np.abs(Q[:,0]-x)<1.5); env.append(np.percentile(dq[k],97) if k.sum()>10 else np.nan)
        env=np.array(env); dd=np.diff(env,2); rough=np.sqrt(np.nanmean(dd**2))
        Ax.axvline(21.5,c='r',lw=0.6); Ax.set_aspect('equal'); Ax.set_xlim(-90,95); Ax.set_title('%s coronal cut y=%d mm  envelope roughness %.2f mm'%(nm,yc,rough)); Ax.grid(alpha=.3)
        print(nm,'y=%d envelope 2nd-diff rms %.2f mm, height mm by x:'%(yc,rough), dict(zip(xb[::4].tolist(),np.round(env[::4],1).tolist())))
plt.tight_layout(); plt.savefig(out,dpi=60)
