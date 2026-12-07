import sys;import os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); WF=os.environ.get('FACE_WF','/tmp/wf'); import numpy as np
from geo import slice_plane
def dense(S,n=12):
    t=np.linspace(0,1,n)[None,:,None]; return (S[:,0:1]*(1-t)+S[:,1:2]*t).reshape(-1,3)
def front_profile(V,F,x=1e-4,frac=0.55,nb=3000):
    P=dense(slice_plane(V,F,0,x))[:,1:]
    zt=P[:,1].min()+frac*(P[:,1].max()-P[:,1].min()); P=P[P[:,1]>zt]
    ys=np.linspace(P[:,0].min(),P[:,0].max(),nb); bi=np.clip(np.digitize(P[:,0],ys)-1,0,nb-1)
    z=np.full(nb,np.nan); np.maximum.at(z, bi, P[:,1]) if False else None
    z=np.full(nb,-np.inf); np.maximum.at(z,bi,P[:,1]); ok=np.isfinite(z)
    return ys[ok],z[ok]
def landmarks(V,F):
    y,z=front_profile(V,F)
    vt=V[:,1].max()
    def win(a,b): return (y>=a)&(y<=b)
    # rough H from bbox, refined after menton
    lo=y.min(); H0=vt-lo
    # pronasale: max z in the middle band of the face profile
    m=win(vt-0.75*H0,vt-0.3*H0); i=np.argmax(np.where(m,z,-np.inf)); prn=np.array([y[i],z[i]])
    # lips/chin below prn: find stomion region later; first menton via pogonion
    m=win(prn[0]-0.45*H0,prn[0]-0.18*H0)
    # pogonion: max z in lower window after the lips: take the lowest local max
    yy,zz=y[m],z[m]
    # menton: lowest y with z > zmax(chin)-small
    return y,z,prn
