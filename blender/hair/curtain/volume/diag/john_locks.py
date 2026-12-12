import numpy as np, sys, json
src,lines_f,out=sys.argv[1],sys.argv[2],sys.argv[3]
CORR=0.010; W=0.9; EASE=0.015
d=dict(np.load(src,allow_pickle=True)); G=d['guides'].copy()
lines=[]
for l in json.load(open(lines_f)):
    P=np.array(l)/1000.0; sl=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    t=np.linspace(0,sl[-1],int(sl[-1]/0.001)+2); lines.append(np.c_[np.interp(t,sl,P[:,0]),np.interp(t,sl,P[:,1])])
stats=[]
for li,Lp in enumerate(lines):
    n=0
    for i,g in enumerate(G):
        ok=np.isfinite(g[:,0]); q=g[ok]
        if len(q)<5: continue
        j=np.where(q[:,2]<-0.05)[0]
        if not len(j) or q[j[0],1]>=0.02: continue
        F=q[:,[0,2]]
        D=np.linalg.norm(F[:,None]-Lp[None],axis=2); k=D.argmin(1); dmin=D.min(1)
        near=(dmin<CORR)&(np.arange(len(q))>=j[0])
        # a guide joins the lock if it runs along the line for at least a third of the line's length
        if near.sum()==0 or (np.ptp(k[near])+1)<len(Lp)/3: continue
        # ease in from where the guide first comes near, hold, then carry the rest of the guide by the same offset
        j1=int(np.where(near)[0][0]); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
        e=np.clip((s-s[j1])/EASE,0,1); e=e*e*(3-2*e)
        tgt=Lp[k]; off=(tgt-F)
        # beyond the line's last point, keep the last offset (the hair carries on from the line)
        last=np.where(near)[0][-1]; off[last+1:]=off[last]
        F2=F+W*e[:,None]*off*(np.arange(len(q))>=j1)[:,None]
        q2=q.copy(); q2[:,0]=F2[:,0]; q2[:,2]=F2[:,1]
        g2=g.copy(); g2[np.where(ok)[0]]=q2; G[i]=g2; n+=1
    stats.append(n)
d['guides']=G; np.savez_compressed(out,**d); print('guides per line',stats)
