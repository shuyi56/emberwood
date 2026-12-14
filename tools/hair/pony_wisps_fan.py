"""Wisps fanned and run into the tail (John 2026-12-13: "fan them out, let the curves smooth connect with the tail").
Each wisp's centre line is a cubic Hermite from its root, leaving along its mesh-line path (pony_wisps_mesh, no curl),
to a point on the tail's outer edge, arriving along that edge (the tail's outline continues the wisp). The three a side
fan to the edge at 30, 50 and 70 mm below the tie. The 3A curl (9 mm, 45 mm pitch) is wound round that line, easing in
over 20 to 60 mm and out over the last 25 mm so the end lies into the tail. 25 hairs a wisp, mirrored."""
import numpy as np, pickle, glob
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
MM=1/219
import os
PH1=float(os.environ.get('PH1', str(np.pi)))   # John: "more phase shift again": pi (was pi/2; 3pi/4 also rendered). Second crests 10.2, 9.9, 10.1 mm out
CREST=[]
S=np.load(os.environ.get('WISP_MESH','/tmp/lp/w4/settled.npz'));m=np.load(os.environ.get('WISP_MASK','/tmp/lp/w2/wisps.npy'));n=S['n'];o=np.r_[0,np.cumsum(n)]
D=np.load(os.environ.get('HAIR','/tmp/lp/bl/w2mix.npz'));P=D['P'];nc=D['n'];oc=np.r_[0,np.cumsum(nc)]
T=np.load(os.environ.get('TIE','/tmp/lp/tie1/tie.npz')); c=T['c']; ax=T['ax']
sdf=pickle.load(open(glob.glob('/tmp/lp/ph-cache/bodysdf*')[0],'rb')); dg=sdf['d']; lo=np.array(sdf['lo']); vx=sdf['voxel']; gr=np.gradient(dg,vx)
at=lambda F,Q: ndi.map_coordinates(F,((Q-lo)/vx).T,order=1,mode='nearest')
roots=S['X'][o[:-1]]; R=P[oc[:-1]]; _,j=cKDTree(roots).query(R)
tail=P[((P-c)@ax>0)]; h_t=(tail-c)@ax
def edge(depth_mm, side):
    s=np.abs(h_t-depth_mm*MM)<1.5*MM; Q=tail[s]; k=np.argsort(side*Q[:,0])[-max(5,len(Q)//100):]; return Q[k].mean(0)
src=[g for g in np.where(m)[0] if roots[g,0]<0]
src=sorted(src,key=lambda g: roots[g,2], reverse=True)          # highest root to the shallowest point
def hermite(p0,t0,p1,t1,N):
    u=np.linspace(0,1,N)[:,None]; h00=2*u**3-3*u**2+1; h10=u**3-2*u**2+u; h01=-2*u**3+3*u**2; h11=u**3-u**2
    return h00*p0+h10*t0+h01*p1+h11*t1
def resample(p,seg):
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]; t=np.arange(0,s[-1]+1e-9,seg)
    return np.c_[[np.interp(t,s,p[:,k]) for k in range(3)]].T
rng=np.random.default_rng(5); parts=[];nn=[]; rep=[]
for cc in range(len(nc)):
    if not m[j[cc]]: parts.append(P[oc[cc]:oc[cc+1]]); nn.append(nc[cc])
FAN_MM=tuple(float(v) for v in os.environ.get('FAN_MM','30,50,70').split(','))   # mm below the tie where each wisp meets the tail's edge
for wi,(g,dep) in enumerate(zip(src,FAN_MM)):
    path=S['X'][o[g]:o[g+1]]; r=path[0]; t0=path[4]-path[0]; t0/=np.linalg.norm(t0)
    e=edge(dep,-1); e2=edge(dep+10,-1); t1=e2-e; t1/=np.linalg.norm(t1)
    e=e+np.array([-1.5*MM,0,0])                                   # just outside the tail's edge
    L=np.linalg.norm(e-r); C=hermite(r,t0*L*1.2,e,t1*L*1.2,400); C=resample(C,0.5*MM)
    Tn=np.gradient(C,axis=0); Tn/=np.linalg.norm(Tn,axis=1)[:,None]
    nr=np.stack([at(gr[k],C) for k in range(3)],1); nr-= (nr*Tn).sum(1)[:,None]*Tn; nr/=np.linalg.norm(nr,axis=1)[:,None]+1e-12
    if os.environ.get('FRAME','1')=='1':   # the skin normal under the wisp turns fast over the neck; the curl rides that
        from scipy.ndimage import gaussian_filter1d   # frame, so its twist adds bend. Smooth it over ~12 mm (sigma 24
        nr=gaussian_filter1d(nr,24,axis=0,mode='nearest')   # samples at 0.5 mm) and re-orthogonalise
        nr-=(nr*Tn).sum(1)[:,None]*Tn; nr/=np.linalg.norm(nr,axis=1)[:,None]+1e-12
    b2=np.cross(Tn,nr); arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(C,axis=0),axis=1))]
    SOFT=os.environ.get('SOFT','1')=='1'
    if SOFT:   # John: "curve can be slightly smoother on the first bend": the curl eases in on a smoothstep over 15 to 70 mm
        ri=np.clip((arc-15*MM)/(55*MM),0,1); ri=ri*ri*(3-2*ri)                  # (was linear over 20 to 60 mm: a kink in
    else:                                                                       # the curvature where it starts)
        ri=np.clip((arc-20*MM)/(40*MM),0,1)
    ramp=ri*np.clip((arc[-1]-arc)/(25*MM),0,1)
    # John: "top curve large, bottom curve smoother instead of two humps": the curl opens down the wisp, radius 12 mm
    # falling to 3 mm and pitch 45 mm growing to 110 mm, so the first loop is the big one and the rest is a long wave
    # then "use the golden ratio": each turn is 1/phi the radius of the one before and phi times its pitch (a golden
    # spiral's step, phi = 1.618), from the first loop's 12 mm radius and 45 mm pitch
    PHI=(1+5**0.5)/2; ph=np.zeros(len(arc)); rr=np.zeros(len(arc))
    for i_ in range(1,len(arc)):
        k_=ph[i_-1]/(2*np.pi); ph[i_]=ph[i_-1]+2*np.pi*(arc[i_]-arc[i_-1])/((52 if SOFT else 45)*MM*PHI**k_)   # first turn 52 mm (was 45): a slightly longer, softer first bend
    rr=12*MM*PHI**(-ph/(2*np.pi))*ramp
    # John: "go back ... change the phase so you see the second crest", "keep the locks before we mirrored them": every
    # wisp's curl turned by the same PH1 (the locks keep their shapes relative to each other), PH1 chosen by sweep so the
    # second crests reach furthest outward in x, side-on to the front camera
    ph = ph + PH1
    Q=C+rr[:,None]*(np.cos(ph)[:,None]*b2+np.sin(ph)[:,None]*nr)+rr[:,None]*nr
    Qpre=Q.copy()
    for _ in range(6):
        dv=at(dg,Q); gg=np.stack([at(gr[k],Q) for k in range(3)],1); gg/=np.linalg.norm(gg,axis=1)[:,None]+1e-12
        push=np.maximum(1.5*MM-dv,0); push[0]=0; Q=Q+gg*push[:,None]
    if True:
        k2=(ph-ph[0]>=2*np.pi)&(ph-ph[0]<4*np.pi); dx=(Q[k2]-C[k2])[:,0]*-1     # outward is -x on this side
        CREST.append(round(float(dx.max()/MM),1) if len(dx) else None)
        t1=(ph-ph[0]<2*np.pi); d1=np.gradient(Q,axis=0); d2=np.gradient(d1,axis=0); a_=np.gradient(arc)
        kap=np.linalg.norm(np.cross(d1,d2),axis=1)/np.maximum(np.linalg.norm(d1,axis=1)**3,1e-12)
        CREST.append(('first-bend min radius mm', round(float(1/kap[t1][10:].max()/MM),1)))
    if os.environ.get('DIAG'):
        def rad(X):
            Xs=resample(X,2.0*MM); d1=np.gradient(Xs,axis=0); d2=np.gradient(d1,axis=0)
            k=np.linalg.norm(np.cross(d1,d2),axis=1)/np.maximum(np.linalg.norm(d1,axis=1)**3,1e-12)
            return 1/np.maximum(k,1e-9)/MM
        for nm,X in (('base',C),('curl',Qpre),('pushed',Q)):
            rr_=rad(X); a_=np.arange(len(rr_))*2.0; sel=a_<90
            i=np.argmin(rr_[3:][sel[3:]])+3
            print(wi,nm,'min radius %.1f mm at %.0f mm'%(rr_[i],a_[i]), 'radii 0-90mm every 6:', np.round(rr_[3:46:3],1).tolist())
    q=resample(Q,2.5*MM); rep.append((int(g),dep,round(len(q)*2.5)))
    for _ in range(25):
        a=rng.uniform(0,2*np.pi); rad=2.0*MM*np.sqrt(rng.uniform())
        off=np.array([np.cos(a)*rad,0.0,np.sin(a)*rad]); t=np.linspace(0,1,len(q))[:,None]
        hh=q+off*(1-0.6*t)+rng.normal(0,0.4*MM,3)*np.sin(np.pi*t*rng.uniform(1,3)); cut=max(int(len(hh)*(1-rng.uniform(0,0.06))),4)
        parts.append(hh[:cut]); nn.append(cut); parts.append(hh[:cut]*np.array([-1,1,1.0])); nn.append(cut)
print('wisp, depth on tail mm, length mm:', rep, 'second crest outward mm:', CREST)
np.savez_compressed(os.environ.get('OUT','/tmp/lp/bl/w15fix.npz'),P=np.concatenate(parts),n=np.array(nn))
