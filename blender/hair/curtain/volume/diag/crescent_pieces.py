import numpy as np, sys
from scipy.spatial import cKDTree
src,out=sys.argv[1],sys.argv[2]; NL=int(sys.argv[3])
R=0.072; LMAX=0.112; ZB=-0.050; ZLOW=-0.110; YF=0.020
HALF=0.0065   # half a piece: curtain.jpg's chest creases every 10-16 mm, median 13 (v20, MEASURED)
TIP=0.0011    # the circled lock's tip spread (John's invariant)
MIDFIX=len(sys.argv)>4 and sys.argv[4]=='mid'   # John reverted the middle changes ("revert keep those locks"): off by default
DROP_TOP=int(sys.argv[5]) if len(sys.argv)>5 else 1   # "but not the one above": the topmost crescent left unrolled
DROP_Z=-0.115
MID_GAP=0.008 # no roll crosses within this of the middle (about one piece's half-width plus a little; EXPERIMENTAL)
MID_X=0.060   # John: "too many locks in the middle": inside this |x| a piece is up to MID_SCALE x wider (EXPERIMENTAL)
MID_SCALE=2.5
EASE=0.040    # the gather starts this far above the roll and eases in
d=dict(np.load(src,allow_pickle=True)); G=d['guides'].copy()
rolled={}
for i,g in enumerate(G):
    ok=np.isfinite(g[:,0]); q=g[ok]
    if len(q)<5: continue
    j=np.where(q[:,2]<ZB)[0]
    if not len(j) or q[j[0],1]>=YF or q[-1,2]>=ZLOW: continue
    sl=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    L=min(sl[-1]-sl[j[0]],LMAX); j0=int(np.searchsorted(sl,sl[-1]-L))
    if len(q)-j0<4: continue
    sx=np.sign(q[0,0]) or 1.0
    t0=q[min(j0+2,len(q)-1)]-q[j0]; t0/=np.linalg.norm(t0)
    inw=np.array([-sx,0,0.]); nrm=inw-t0*(inw@t0); nrm/=np.linalg.norm(nrm)
    # John: "angle the top most ones so they don't cross one another": a roll that would carry the hair past
    # MID_GAP of the middle is opened out (radius up 15% a step, so it turns less and angles down) until it stays on
    # its own side
    Rk=R; q2=q.copy()
    for _ in range(40):
        a=(sl[j0:]-sl[j0])/Rk
        q2[j0:]=q[j0]+Rk*np.sin(a)[:,None]*t0+Rk*(1-np.cos(a))[:,None]*nrm
        if not MIDFIX or np.min(sx*q2[j0:,0]) >= MID_GAP: break
        Rk*=1.15
    # "not the one above": the topmost crescent, the dense grey band that reaches the middle (within 20 mm of it) above
    # DROP_Z (measured: 158 guides cross the middle at z -90..-110, the next band at -130), is left hanging as combed
    if DROP_TOP:
        kx=int(np.argmin(np.abs(q2[j0:,0])))+j0
        if abs(q2[kx,0])<0.020 and q2[kx,2]>DROP_Z:
            continue
    rolled[i]=[q2,j0,ok,sl]
keys=list(rolled); side=np.array([np.sign(rolled[k][0][0,0]) for k in keys])
info=[]
dl=d['depth_layer']
def sig(k):
    q2,j0,ok,sl=rolled[k]; t=q2[j0:]; u=np.linspace(0,1,len(t)); v=np.linspace(0,1,8)
    return np.c_[[np.interp(v,u,t[:,c]) for c in range(3)]].T.ravel()
for s in (-1,1):
    ks=[k for k,sd in zip(keys,side) if sd==s]
    S=np.array([sig(k) for k in ks])
    # John: "the outer edge is a must and the dark grey at the neck": two anchors kept as they are, the outermost
    # crescent (outer layer, reaching lowest) and the grey's innermost crescent at the neck (deepest layer, its roll
    # nearest the middle); the rest of the locks spread between them in path space; each hair joins the lock whose
    # crescent its own rolled path is nearest
    o0=[m for m,k in enumerate(ks) if dl[k]==0]; o2=[m for m,k in enumerate(ks) if dl[k]==dl.max()]
    # the outer edge: the outer layer's crescent that sweeps widest and lowest (largest mean distance from the neck
    # base along its roll)
    A=max(o0,key=lambda m: np.mean(np.linalg.norm(rolled[ks[m]][0][rolled[ks[m]][1]:][:,[0,2]]-np.array([0,-0.06]),axis=1)))
    B=min(o2,key=lambda m: np.mean(np.abs(rolled[ks[m]][0][rolled[ks[m]][1]:,0])))
    pick=[A,B]
    if NL == 0:
        # John chose "Pieces side by side in the flow": pieces 2 x HALF wide tiling the flow. Centres by farthest point
        # in path space (RMS distance of 8 points along the roll) at least a piece apart, the two anchors first; each
        # hair joins the nearest, so a piece holds hair already running beside it and nothing leaves the flow
        rms=lambda X,Y: np.linalg.norm((X-Y).reshape(-1,8,3),axis=2).mean(1)
        # a piece's spacing widens toward the middle (by the mean |x| of its roll)
        mx=np.array([np.mean(np.abs(rolled[k][0][rolled[k][1]:,0])) for k in ks])
        sp=2*HALF*(1+(MID_SCALE-1)*np.clip(1-mx/MID_X,0,1)) if MIDFIX else np.full(len(ks),2*HALF)
        dmin=np.minimum(rms(S,S[A][None]),rms(S,S[B][None]))
        while (dmin/sp).max()>=1.0:
            m=int(np.argmax(dmin/sp)); pick.append(m); dmin=np.minimum(dmin,rms(S,S[m][None]))
    else:
      while len(pick)<NL:
        dd=np.min(np.linalg.norm(S[:,None]-S[pick][None],axis=2),axis=1); pick.append(int(np.argmax(dd)))
    _,cj=cKDTree(S[pick]).query(S)  # (Euclidean on the stacked points: the same order as the RMS for near paths)
    # the pieces' crescents from the top: the DROP_TOP highest that reach the middle (tip within 30 mm of it) are left
    # hanging as combed, unrolled
    drop=set()
    for p in range(len(pick)):
        if p in drop:
            for k in [ks[m] for m in range(len(ks)) if cj[m]==p]:
                G[k]=d['guides'][k]
            info.append((s,p,-1,0.0)); continue
        mem=[ks[m] for m in range(len(ks)) if cj[m]==p]; c=ks[pick[p]]
        qc,jc,_,slc=rolled[c]
        for k in mem:
            q2,j0,ok,sl=rolled[k]
            # the centre's path by arc from the gather's start, laid from this hair's own point there
            js=int(np.searchsorted(sl,max(sl[j0]-EASE,0)))
            jcs=int(np.searchsorted(slc,max(slc[jc]-EASE,0)))
            n=len(q2)-js; u=np.linspace(0,1,n)
            tc=qc[jcs:]; uc=np.linspace(0,1,len(tc))
            P=np.c_[[np.interp(u,uc,tc[:,c_]) for c_ in range(3)]].T
            D=np.linalg.norm(q2[js:]-P,axis=1)+1e-9
            # allowed distance from the centre: eased from free to HALF over EASE, then HALF -> TIP to the tip
            e=np.clip((sl[js:]-sl[js])/EASE,0,1); e=e*e*(3-2*e)
            lim=np.where(sl[js:]<sl[j0], np.inf, HALF+(TIP-HALF)*np.clip((sl[js:]-sl[j0])/max(sl[-1]-sl[j0],1e-9),0,1))
            lim=np.minimum(lim, np.where(e<1, D*(1-e)+HALF*e, lim))
            f=np.minimum(1.0, lim/D)
            q2[js:]=P+(q2[js:]-P)*f[:,None]
            g2=G[k].copy(); g2[np.where(ok)[0]]=q2; G[k]=g2
        T=np.array([G[k][np.isfinite(G[k][:,0])][-1] for k in mem])
        info.append((s,p,len(mem),round(float(np.max(np.linalg.norm(T-T.mean(0),axis=1))*1000),2)))
d['guides']=G; np.savez_compressed(out,**d); print('locks',info)
