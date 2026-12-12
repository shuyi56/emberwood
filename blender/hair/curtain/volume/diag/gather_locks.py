"""Gather the grey (under-layer) chest guides into the green (outer-layer) locks.
Each grey front chest guide joins the green guide whose chest path is nearest (8-point RMS),
and follows it at matched path fraction, so the tips meet (1.1 mm tip invariant). Greys sit on
the concave (curl-centre) side of the green and 2 mm behind it, so lime is the lock's outer edge
(stylists cut and set the underlayer inside the outer lock; Sam Villa V face framing)."""
import numpy as np, sys
src,out=sys.argv[1],sys.argv[2]; skip=set(np.load(sys.argv[3]).tolist()) if len(sys.argv)>3 else set()
HALF=0.0065; TIP=0.0011; TAPER=0.040; EASE=0.040; BEHIND=0.002; ZC=-0.05
d=dict(np.load(src,allow_pickle=True)); G=d['guides'].copy(); L=d['depth_layer']; SD=d['side']

def smooth_off(s,off,sig=0.008):
    # Gaussian smoothing of the comb displacement along arclength: removes the bend jumps where a guide
    # joins or leaves a drawn line, while the guide keeps its own shape (displacement fairing)
    u=np.arange(0,s[-1]+1e-9,0.0005); D=np.c_[[np.interp(u,s,off[:,a]) for a in range(off.shape[1])]].T
    r=int(3*sig/0.0005); x=np.arange(-r,r+1)*0.0005; k=np.exp(-0.5*(x/sig)**2); k/=k.sum()
    Dp=np.pad(D,((r,r),(0,0)),mode='edge'); Ds=np.c_[[np.convolve(Dp[:,a],k,'valid') for a in range(D.shape[1])]].T
    return np.c_[[np.interp(s,u,Ds[:,a]) for a in range(off.shape[1])]].T
def chest(i):
    g=G[i]; ok=np.where(np.isfinite(g[:,0]))[0]; q=g[ok]
    if len(q)<5 or q[-1,2]>=-0.11: return None
    j=np.where(q[:,2]<ZC)[0]
    if not len(j) or q[j[0],1]>=0.02: return None
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    return ok,q,j[0],s
def sig(c):
    ok,q,j0,s=c; f=np.linspace(0,1,8); t=s[j0]+f*(s[-1]-s[j0])
    return np.c_[[np.interp(t,s,q[:,a]) for a in range(3)]].T
C={i:chest(i) for i in range(len(G))}; C={i:c for i,c in C.items() if c is not None}
green=[i for i in C if L[i]==0]; grey=[i for i in C if L[i]>0 and i not in skip]
gs={i:sig(C[i]) for i in green}
groups={}
for i in grey:
    si=sig(C[i]); cand=[g for g in green if SD[g]==SD[i]]
    b=min(cand,key=lambda g:np.sqrt(((gs[g]-si)**2).sum(1).mean())); groups.setdefault(b,[]).append(i)
for b,mem in groups.items():
    okb,qb,jb,sb=C[b]; fb=(sb-sb[jb])/(sb[-1]-sb[jb])
    Fb=qb[:,[0,2]]; T=np.gradient(Fb,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]+1e-12; N=np.c_[-T[:,1],T[:,0]]
    dT=np.diff(T,axis=0); kap=(T[:-1,0]*dT[:,1]-T[:-1,1]*dT[:,0])[jb:].sum(); cc=np.sign(kap) or 1.0   # +N side holds the curl centre when kap>0
    rem=(sb[-1]-sb); w=np.clip(rem/TAPER,0,1); w=w*w*(3-2*w); width=TIP+(2*HALF-TIP)*w
    mem.sort(key=lambda i:-sig(C[i]).mean(0)[1])   # deeper greys further in
    for r,i in enumerate(mem):
        ok,q,j0,s=C[i]; f=np.clip((s-s[j0])/(s[-1]-s[j0]),0,1)
        frac=(r+1)/(len(mem)+1)
        tx=np.interp(f,fb[jb:],Fb[jb:,0]); tz=np.interp(f,fb[jb:],Fb[jb:,1]); ty=np.interp(f,fb[jb:],qb[jb:,1])+BEHIND
        nx=np.interp(f,fb[jb:],N[jb:,0]); nz=np.interp(f,fb[jb:],N[jb:,1]); wd=np.interp(f,fb[jb:],width[jb:])
        tgt=np.c_[tx+cc*nx*wd*frac, ty, tz+cc*nz*wd*frac]
        e=np.clip((s-s[j0]+EASE)/EASE,0,1); e=e*e*(3-2*e)
        off=tgt-q; off[:j0]=off[j0]
        q2=q+smooth_off(s,e[:,None]*off); g2=G[i].copy(); g2[ok]=q2; G[i]=g2
d['guides']=G; np.savez_compressed(out,**d)
print('green locks',len(groups),'greys gathered',sum(map(len,groups.values())),'skipped (in drawn locks)',len(skip))
