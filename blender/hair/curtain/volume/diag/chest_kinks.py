import numpy as np,sys
d=np.load(sys.argv[1],allow_pickle=True); G=d['guides']; mem=set(np.load(sys.argv[2]).tolist()) if len(sys.argv)>2 else set(); L=d['depth_layer']
rows=[]
for i,g in enumerate(G):
    q=g[np.isfinite(g[:,0])]
    if len(q)<8 or q[-1,2]>-0.11: continue
    j=np.where(q[:,2]<-0.05)[0]
    if not len(j) or q[j[0],1]>=0.02: continue
    q=q[j[0]:]; s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    u=np.arange(0,s[-1],0.002); P=np.c_[[np.interp(u,s,q[:,a]) for a in range(3)]].T
    if len(P)<5: continue
    T=np.diff(P,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]; ang=np.arccos(np.clip((T[1:]*T[:-1]).sum(1),-1,1))
    k=ang.argmax(); r=0.002/max(ang[k],1e-9)*1e3
    if r<5: rows.append((i in mem, L[i], round(P[k+1,0]*1e3), round(P[k+1,2]*1e3), round((s[-1]-u[k+1])*1e3), round(r,1)))
import collections
print(len(rows)); print(collections.Counter((r[0],r[1]>0) for r in rows))
print('dist from tip mm pct',np.percentile([r[4] for r in rows],[10,50,90]))
for r in rows[:25]: print(r)
