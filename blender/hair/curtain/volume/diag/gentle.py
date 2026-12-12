"""Gentler last curve (John 07:58: 'last curve fans out more so it's gentler, fix that lock, show lines only').
Each chosen guide's turn below the shoulder (z -50 mm) is scaled by k in the front plane (x, z), its length kept
(the curl relaxed, as merge_pair's uncurl). The outer edge: front chest guides ranked by how far out their chest run
lies (mean |x| below z -110); k falls from 1 at the 70th percentile to K_OUT at the 95th. The circled lock: the
left neck lock's members, k = K_LOCK. Displacement smoothed along length."""
import numpy as np, sys, json
src,out,neck=sys.argv[1],sys.argv[2],sys.argv[3]; K_OUT=float(sys.argv[4]); K_LOCK=float(sys.argv[5])
s_=open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'john_locks.py')).read(); exec(s_[s_.index('def smooth_off'):s_.index('def bez')])
d=dict(np.load(src,allow_pickle=True)); G=d['guides'].copy(); SD=d['side']
def info(i):
    ok=np.where(np.isfinite(G[i][:,0]))[0]; q=G[i][ok]
    if len(q)<5: return None
    j=np.where(q[:,2]<-0.05)[0]
    if not len(j) or q[j[0],1]>=0.02: return None
    return ok,q,j[0]
def uncurl(q,j0,k):
    P=q[j0:,[0,2]]; D=np.diff(P,axis=0); l=np.linalg.norm(D,axis=1); a=np.unwrap(np.arctan2(D[:,1],D[:,0])); a=a[0]+(a-a[0])*k
    P2=np.r_[P[:1],P[0]+np.cumsum(np.c_[np.cos(a),np.sin(a)]*l[:,None],axis=0)]
    off=np.zeros_like(q); off[j0:,0]=P2[:,0]-P[:,0]; off[j0:,2]=P2[:,1]-P[:,1]
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    return q+smooth_off(s,off)
K=np.ones(len(G)); outer={}
for i in range(len(G)):
    c=info(i)
    if c is None or c[1][-1,2]>=-0.11: continue
    q=c[1]; m=q[:,2]<-0.11; outer[i]=np.abs(q[m,0]).mean()
for sd in (-1,1):
    ids=[i for i in outer if SD[i]==sd]; v=np.array([outer[i] for i in ids]); p70,p95=np.percentile(v,[70,95])
    for i,x in zip(ids,v): K[i]=1-(1-K_OUT)*np.clip((x-p70)/(p95-p70),0,1)
# one k per lock (tips within 3 mm, chained), so a lock relaxes as one piece and its tip stays together
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
ids=np.array(list(outer)); T=np.array([G[i][np.isfinite(G[i][:,0])][-1] for i in ids])
pr=np.array(list(cKDTree(T).query_pairs(0.003)) or [(0,0)])
_,lab=connected_components(coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(len(ids),len(ids))),directed=False)
for l in np.unique(lab):
    m=ids[lab==l]; K[m]=K[m].mean()
nk=json.load(open(neck)); nl=[i for l in nk for i in l]
for i in nl: K[i]=min(K[i],K_LOCK)
n=0
for i in np.where(K<0.999)[0]:
    c=info(i)
    if c is None: continue
    ok,q,j0=c; G[i][ok]=uncurl(q,j0,K[i]); n+=1
d['guides']=G; np.savez_compressed(out,**d); print('guides relaxed',n,'(outer edge',int(((K<0.999)&~np.isin(np.arange(len(G)),nl)).sum()),', neck lock',len(nl),')')
