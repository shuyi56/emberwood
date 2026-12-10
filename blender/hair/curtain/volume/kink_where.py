import numpy as np, sys
d=np.load(sys.argv[1]); G=d['guides']*1000
rows=[]
for gi,g in enumerate(G):
    g=g[np.isfinite(g).all(1)]
    l=np.r_[0,np.cumsum(np.linalg.norm(np.diff(g,axis=0),axis=1))]; t=np.arange(0,l[-1],2.0)
    p=np.stack([np.interp(t,l,g[:,c]) for c in range(3)],1)
    e=np.diff(p,axis=0); e/=np.linalg.norm(e,axis=1)[:,None]+1e-12
    w=5; c=np.einsum('ij,ij->i',e[:-w],e[w:]); ang=np.arccos(np.clip(c,-1,1)); R=(w*2.0)/np.maximum(ang,1e-6)
    s=t[w//2+1:len(R)+w//2+1]; mid=p[w//2+1:len(R)+w//2+1]
    k=(R<19.05)&(mid[:,2]<200)
    if k.any():
        i=np.argmin(np.where(k,R,1e9)); rows.append((gi,R[i],s[i],*mid[i],*p[0],*e[max(i-3,0)],*e[min(i+w+3,len(e)-1)]))
rows=np.array(rows)
np.set_printoptions(precision=1,suppress=True,linewidth=200)
print('n',len(rows)); print('cols gi Rmin s_from_root x y z | root xyz | dir before | dir after')
print(rows[:30])
