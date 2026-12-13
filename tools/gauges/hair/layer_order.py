import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import sys, json, gzip, hashlib, numpy as np
sys.path.insert(0,'/home/user/emberwood/tools/hair'); sys.path.insert(0,'/home/user/emberwood/tools/solvers/hair')
import scalp_field as SF, photo_waves as PW, wavy_flow as WF
head, cache = sys.argv[1:3]
md5 = lambda p: hashlib.md5(open(p,'rb').read()).hexdigest()[:12]; hk = md5(head)
surf, F = PW._cached(cache,'head',(hk, md5(SF.__file__)), lambda: None)
coll, depth = WF.colliders(surf, MQ.body_table())
Fd = PW.field2(F, surf, depth, 16000, cache=cache, head_key=hk, log=lambda *a: None)
L=Fd['line']; B=np.asarray(Fd['basin']); I=np.asarray(Fd['inner']); H=Fd['release']
def pts(sel):
    P=[];Q=[]
    for i in np.where(sel)[0]:
        l=L[i][H[i]:]; P.append(l)
    P=np.vstack(P); th=SF.theta(P); r=np.hypot(P[:,0]-SF.AXIS[0],P[:,1]-SF.AXIS[1])
    return np.c_[np.abs(th), P[:,2], r, np.sign(P[:,0])]
G=pts(I); 
for nm,b in (('pink',1),('blue',2)):
    S_=pts((B==b)&~I)
    ia=lambda X:(np.clip((X[:,0]/np.pi*48).astype(int),0,47), np.clip(((X[:,1]+0.9)/1.5*60).astype(int),0,59), (X[:,3]<0).astype(int))
    gmax=np.full((2,48,60),np.nan); smin=np.full((2,48,60),np.nan)
    a,z,k=ia(G)
    for u,v,w,r in zip(a,z,k,G[:,2]): gmax[w,u,v]=r if not (gmax[w,u,v]>=r) else gmax[w,u,v]
    a,z,k=ia(S_)
    for u,v,w,r in zip(a,z,k,S_[:,2]): smin[w,u,v]=r if not (smin[w,u,v]<=r) else smin[w,u,v]
    both=np.isfinite(gmax)&np.isfinite(smin)
    bad=both&(gmax>smin)
    print(nm,'cells shared',int(both.sum()),'green outside',int(bad.sum()),'worst mm',round(float(np.nanmax(np.where(bad,gmax-smin,np.nan))/PW.MM),1) if bad.any() else 0)
    if bad.any():
        w,u,v=np.where(bad); print('  at z', np.round(np.percentile(-0.9+(v+0.5)*1.5/60,[5,50,95]),2),' angle', np.round(np.percentile((u+0.5)*np.pi/48,[5,50,95]),2))
