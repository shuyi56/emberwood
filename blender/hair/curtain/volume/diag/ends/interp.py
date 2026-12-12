import numpy as np
from scipy.spatial import cKDTree
import sys
E=np.load(sys.argv[2]); d=np.load(sys.argv[1],allow_pickle=True)  # GUIDES.npz EVAL.npz (from export_eval.py); G=d['guides']; L=d['depth_layer']
gl=[g[np.isfinite(g[:,0])] for g in G]
ok=np.array([len(q)>4 for q in gl]); idx=np.where(ok)[0]
R0=np.array([gl[i][0] for i in idx]); T=np.array([gl[i][-1] for i in idx]); Ly=L[idx]
def fc(q):
    j=np.where(q[:,2]<-0.05)[0]; return len(j)>0 and q[j[0],1]<0.02 and q[-1,2]<-0.085
FC=np.array([fc(gl[i]) for i in idx])
# shared roots across depth layers
tr=cKDTree(R0); pairs=tr.query_pairs(1e-4); print('guide root pairs closer than 0.1 mm:',len(pairs),'of',len(R0),'guides')
same=[(a,b) for a,b in pairs if FC[a] or FC[b]]
dt=np.array([np.linalg.norm(T[a]-T[b]) for a,b in same])*1e3
print('chest guides sharing a root with another layer: pairs',len(same),' their tip distance mm p50/p90',np.percentile(dt,[50,90]).round(0))
# children
roots=[]; tips=[]; lens=[]
for nm in ('layers_her_left','layers_her_right'):
    P=E[nm+'__P']; off=E[nm+'__off']; roots.append(P[off[:-1]]); tips.append(P[off[1:]-1])
    seg=np.linalg.norm(np.diff(P,axis=0),axis=1); cs=np.r_[0,np.cumsum(seg)]; lens.append(cs[off[1:]-1]-cs[off[:-1]])
roots=np.concatenate(roots); tips=np.concatenate(tips); lens=np.concatenate(lens)
dd,nn=tr.query(roots,4)
chest=FC[nn].any(1)
tipspread=np.array([max(np.linalg.norm(T[a][:,None]-T[a][None],axis=2).max(),0) for a in nn[chest]])*1e3
print('render hairs near chest guides',chest.sum(),' spread between their 4 guide tips mm p25/50/75/90',np.percentile(tipspread,[25,50,75,90]).round(0))
w=1/np.maximum(dd[chest],1e-5); w/=w.sum(1)[:,None]; pt=(T[nn[chest]]*w[:,:,None]).sum(1)
dtip=np.linalg.norm(pt[:,None,[0,2]]-T[FC][None,:,[0,2]],axis=2).min(1)*1e3
print('interpolated tip (IDW of 4) distance to the nearest guide tip mm p50/p90',np.percentile(dtip,[50,90]).round(1))
rt=tips[chest]; dr=np.linalg.norm(rt[:,None,[0,2]]-T[FC][None,:,[0,2]],axis=2).min(1)*1e3
print('rendered tip distance to the nearest guide tip mm p50/p90',np.percentile(dr,[50,90]).round(1))
glen=np.array([np.linalg.norm(np.diff(gl[i],axis=0),axis=1).sum() for i in idx]); plen=(glen[nn[chest]]*w).sum(1)
print('rendered length vs interpolated guide length mm: median short by',np.round(np.median(plen-lens[chest])*1e3,1),' p90',np.round(np.percentile(plen-lens[chest],90)*1e3,1))
# layer mix among the 4
print('children whose 4 guides mix depth layers: %.0f%%'%(100*(np.ptp(Ly[nn[chest]],axis=1)>0).mean()))
