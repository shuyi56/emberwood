"""Comb front guides onto John's drawn lock lines, smoothed and filled.
Smoothing: least-squares cubic Bezier with fixed ends and Newton reparametrisation
(Schneider, 'An Algorithm for Automatically Fitting Digitized Curves', Graphics Gems 1990).
Fill: lock members spread in rank order across the lock width, 13 mm (median piece width
measured on curtain.jpg, 10-16 mm), narrowing over the last 40 mm to the 1.1 mm tip invariant."""
import numpy as np, sys, json
src,lines_f,out=sys.argv[1],sys.argv[2],sys.argv[3]
CORR=0.010; EASE=0.040; HALF=0.0065; TIP=0.0011; TAPER=0.040

def smooth_off(s,off,sig=0.008):
    # Gaussian smoothing of the comb displacement along arclength: removes the bend jumps where a guide
    # joins or leaves a drawn line, while the guide keeps its own shape (displacement fairing)
    u=np.arange(0,s[-1]+1e-9,0.0005); D=np.c_[[np.interp(u,s,off[:,a]) for a in range(off.shape[1])]].T
    r=int(3*sig/0.0005); x=np.arange(-r,r+1)*0.0005; k=np.exp(-0.5*(x/sig)**2); k/=k.sum()
    Dp=np.pad(D,((r,r),(0,0)),mode='edge'); Ds=np.c_[[np.convolve(Dp[:,a],k,'valid') for a in range(D.shape[1])]].T
    return np.c_[[np.interp(s,u,Ds[:,a]) for a in range(off.shape[1])]].T
def bez(C,t):
    t=t[:,None]; return (1-t)**3*C[0]+3*(1-t)**2*t*C[1]+3*(1-t)*t**2*C[2]+t**3*C[3]
def fit(P):
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]; t=s/s[-1]
    for _ in range(8):
        b0,b1,b2,b3=(1-t)**3,3*(1-t)**2*t,3*(1-t)*t**2,t**3
        R=P-np.outer(b0,P[0])-np.outer(b3,P[-1]); A=np.c_[b1,b2]
        X=np.linalg.lstsq(A,R,rcond=None)[0]; C=np.array([P[0],X[0],X[1],P[-1]])
        # Newton step on t (Schneider)
        Q=bez(C,t); d1=3*((1-t)[:,None]**2*(C[1]-C[0])+2*((1-t)*t)[:,None]*(C[2]-C[1])+t[:,None]**2*(C[3]-C[2]))
        d2=6*((1-t)[:,None]*(C[2]-2*C[1]+C[0])+t[:,None]*(C[3]-2*C[2]+C[1]))
        num=((Q-P)*d1).sum(1); den=(d1*d1).sum(1)+((Q-P)*d2).sum(1)
        t=np.clip(t-num/np.where(abs(den)>1e-12,den,1e-12),0,1); t[0]=0; t[-1]=1; t=np.maximum.accumulate(t)
    return C, np.abs(np.linalg.norm(bez(C,t)-P,axis=1)).max()
d=dict(np.load(src,allow_pickle=True)); G=d['guides'].copy()
lines=[];rep=[]
for l in json.load(open(lines_f)):
    P=np.array(l)/1000.0; C,err=fit(P)
    tt=np.linspace(0,1,4000); B=bez(C,tt); sl=np.r_[0,np.cumsum(np.linalg.norm(np.diff(B,axis=0),axis=1))]
    u=np.linspace(0,sl[-1],int(sl[-1]/0.0005)+2); L=np.c_[np.interp(u,sl,B[:,0]),np.interp(u,sl,B[:,1])]
    nL=len(L); ext=np.arange(1,61)[:,None]*0.0005*((L[-1]-L[-2])/np.linalg.norm(L[-1]-L[-2])); L=np.r_[L,L[-1]+ext]
    u=np.r_[u,u[-1]+np.arange(1,61)*0.0005]   # 30 mm straight run-out past the drawn end, so passing hairs do not bunch at it
    T=np.gradient(L,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]; N=np.c_[-T[:,1],T[:,0]]
    k=(T[:-1,0]*T[1:,1]-T[:-1,1]*T[1:,0])/0.0005  # signed curvature 1/m
    lines.append((L,N,u,nL)); rep.append(dict(len_mm=round(sl[-1]*1e3,1),fit_dev_mm=round(err*1e3,2),
        radius_min_mm=round(1e3/np.abs(k).max(),1),curv_sign_changes=int((np.diff(np.sign(k[np.abs(k)>0.5]))!=0).sum())))
import os; ONLY_SIDE=int(os.environ.get('ONLY_SIDE','0'))
stats=[]; ALL=set(); LC=[]; PER=[]
for li,(Lp,N,u,nL) in enumerate(lines):
    mem=[]
    for i,g in enumerate(G):
        ok=np.isfinite(g[:,0]); q=g[ok]
        if len(q)<5: continue
        if ONLY_SIDE and d['side'][i]!=ONLY_SIDE: continue   # a lock drawn on one side takes only that side's hair
        j=np.where(q[:,2]<-0.05)[0]
        if not len(j) or q[j[0],1]>=0.02: continue
        F=q[:,[0,2]]; D=np.linalg.norm(F[:,None]-Lp[None],axis=2); k=D.argmin(1); dmin=D.min(1)
        near=(dmin<CORR)&(np.arange(len(q))>=j[0])
        if near.sum()==0 or (np.ptp(np.minimum(k[near],nL-1))+1)<nL/3: continue
        so=((F[near]-Lp[k[near]])*N[k[near]]).sum(1).mean()
        mem.append((i,so,k,near,ok,q,F))
    # lime (outer layer) on the convex edge of the lock, greys toward the curl centre
    T_=np.gradient(Lp,axis=0); dT=np.diff(T_,axis=0); kap=(T_[:-1,0]*dT[:,1]-T_[:-1,1]*dT[:,0]).sum(); cv=-np.sign(kap) if kap!=0 else 1.0
    lay=d['depth_layer']
    mem.sort(key=lambda m:(0 if lay[m[0]]==0 else 1, -cv*m[1])); n=len(mem)
    mem=[mem[r] for r in range(n)]
    for r,(i,so,k,near,ok,q,F) in enumerate(mem):
        o=cv*HALF*(1-2*r/max(n-1,1))
        j1=int(np.where(near)[0][0]); last=int(np.where(near)[0][-1])
        s_=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
        # the drawn line is the lock's cut: the hair from the join to its tip is laid along the line from the join
        # to the line's end, so every member ends at the crescent tip (no tail runs past the end and hooks)
        k=k.copy(); k1=min(int(k[j1]),nL-2); fr=(s_[j1:]-s_[j1])/(s_[-1]-s_[j1]); k[j1:]=np.round(k1+fr*(nL-1-k1)).astype(int); last=len(q)-1
        rem=u[nL-1]-u[k]; w=np.clip(rem/TAPER,0,1); w=w*w*(3-2*w); half=TIP/2+(HALF-TIP/2)*w
        tgt=Lp[k]+N[k]*(o/HALF*half)[:,None]
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
        e=np.clip((s-s[j1]+EASE)/EASE,0,1); e=e*e*(3-2*e)
        off=tgt-F; off[last+1:]=off[last]; off[:j1]=off[j1]
        F2=F+smooth_off(s,e[:,None]*off); LC.append((np.linalg.norm(np.diff(F2,axis=0),axis=1).sum()-np.linalg.norm(np.diff(F,axis=0),axis=1).sum())*1e3)
        q2=q.copy(); q2[:,0]=F2[:,0]; q2[:,2]=F2[:,1]; g2=G[i].copy(); g2[np.where(ok)[0]]=q2; G[i]=g2
    stats.append(n); ALL.update(m[0] for m in mem); PER.append([int(m[0]) for m in mem])
d['guides']=G; np.savez_compressed(out,**d)
json.dump(dict(members=stats,lines=rep,smoothed=[[list(np.round(l[0][:l[3]:20]*1e3,2).tolist())] for l in lines]),open(out+'.json','w'))
print('members',stats,'front-view length change mm p10/50/90',np.percentile(LC,[10,50,90]).round(1)); np.save(out+'.members.npy',np.array(sorted(ALL))); json.dump(PER,open(out+'.perline.json','w')); [print(r) for r in rep]
