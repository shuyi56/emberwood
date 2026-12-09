# The Reference's lids by the original method (John 2026-12-09 "Go back to the original method with the new eye"): a light
# control cage from the measured sections, creased only at the margin and the upper crease, smoothed by subdivision. The cage
# is a regular quad net (rings round the opening x spokes), and Catmull-Clark on a regular net is the uniform bicubic B-spline
# (Catmull and Clark 1978), so the limit surface is evaluated directly; a crease is a ring repeated three times (the spline
# then passes through it as a sharp line). python3 lidcage.py IN.npz OUT.npz
import os, sys, json, numpy as np
sys.path.insert(0,'/tmp/wf/cusp'); from zbuf import raster
from scipy.ndimage import binary_fill_holes, label, gaussian_filter, map_coordinates, gaussian_filter1d
from matplotlib import path as mpath
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=dict(np.load(sys.argv[1])); V=d['skinV'].astype(float); F=d['skinF']; C=d['centre'].astype(float); R=float(d['radius'])
IRIS=2*R*np.sin(np.radians(29.2)); M=json.load(open('/mnt/project-files/face-sculpt-study/eye-build/reference_lids_measured.json'))
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
x0,x1,z0,z1,res=-28,28,-20,18,0.1; W=int((x1-x0)/res); H=int((z1-z0)/res)
b=np.full((H,W),-1e9); L=np.zeros((H,W),np.int8); raster(V,F,x0,x1,z0,z1,res,b,1,L); raster(d['ballV'],d['ballF'],x0,x1,z0,z1,res,b,2,L); raster(d['carV'],d['carF'],x0,x1,z0,z1,res,b,2,L)
lab,_=label(L==2); O=binary_fill_holes(lab==np.argmax(np.bincount(lab.ravel())[1:])+1)
cs=plt.contour(np.linspace(x0,x1,W),np.linspace(z1,z0,H),gaussian_filter(O.astype(float),1),[0.5]); poly=np.array(max(cs.allsegs[0],key=len)); plt.close()
if np.sum(poly[:,0]*np.roll(poly[:,1],-1)-np.roll(poly[:,0],-1)*poly[:,1])<0: poly=poly[::-1]
# ---- the cage's spokes: K points on the outline, closer together at the two corners
sl=np.r_[0,np.cumsum(np.hypot(*np.diff(np.r_[poly,poly[:1]],axis=0).T))]; P1=lambda t: np.c_[np.interp(t,sl,np.r_[poly[:,0],poly[0,0]]),np.interp(t,sl,np.r_[poly[:,1],poly[0,1]])]
dense=P1(np.linspace(0,sl[-1],2000,endpoint=False)); im,io=np.argmin(dense[:,0]),np.argmax(dense[:,0])
cur=np.linalg.norm(np.diff(np.r_[dense[-1:],dense,dense[:1]],2,axis=0),axis=1); dens=1+6*gaussian_filter1d(cur/cur.max(),20,mode='wrap')
cd=np.r_[0,np.cumsum(dens)]; K=36; tk=np.interp(np.linspace(0,cd[-1],K,endpoint=False),cd,np.r_[np.arange(2000),2000])*sl[-1]/2000
P0=P1(tk); cO=P0.mean(0); ray=(P0-cO)/np.linalg.norm(P0-cO,axis=1)[:,None]
u=np.clip((P0[:,0]-P0[:,0].min())/np.ptp(P0[:,0]),0,1); zi,zo=P0[np.argmin(P0[:,0]),1],P0[np.argmax(P0[:,0]),1]
wu=ss(-1.0,1.0,P0[:,1]-(zi+(zo-zi)*u))      # upper lid 1, lower 0, eased across the corner line
# ---- sections (mm): creator ORBIT_LIFE margin_t 2.0, crease_d 0.5, fold_r 1.2, fold_k 0.6; photo: skin under the fold 0.18, lower crease 0.22 iris widths
MT=2.0; FILM=0.06; SHOW=M['pretarsal_show']*IRIS; LOC=M['lower_crease_below_margin']*IRIS; FR=1.2; FK=0.6
tpu=ss(0.0,0.35,u)*(0.5+0.5*ss(1.0,0.7,u))      # the fold peaks over the pupil, gone at the nose, half round the outer corner
def ballfront(x,z,r): q=r*r-x*x-z*z; return np.where(q>0,C[2]+np.sqrt(np.maximum(q,0)),np.nan)
bs=np.full((H,W),-1e9); Ls=np.zeros((H,W),np.int8); raster(V,F,x0,x1,z0,z1,res,bs,1,Ls)
mk=((Ls==1)&~O).astype(float); Tm=gaussian_filter(np.where(mk>0,bs,0),30)/np.maximum(gaussian_filter(mk,30),1e-6); Bm=np.where(Ls==1,bs,np.nan)
def samp(A,p):
    a=map_coordinates(np.nan_to_num(A,nan=-1e3),[(z1-p[:,1])/res-0.5,(p[:,0]-x0)/res-0.5],order=1,mode='nearest')
    t=map_coordinates(Tm,[(z1-p[:,1])/res-0.5,(p[:,0]-x0)/res-0.5],order=1,mode='nearest'); return np.where(a<-100,t,a)
# rings: (v out along the ray, depth rule, crease); upper and lower lids each with the same number of rings
def ring(v, kind, lidoff=None):
    p=P0+ray*v; yb=ballfront(p[:,0],p[:,1],R)
    if kind=='ball': y=yb+lidoff
    elif kind=='mix': y=(1-lidoff)*(yb+MT)+lidoff*samp(Bm,p)      # (the lower lid off the ball toward the cheek)
    elif kind=='form': y=samp(Tm,p)
    else: y=samp(Bm,p)
    return np.c_[p, np.where(np.isfinite(y), y, samp(Tm,p))]
# past the fold (upper) and the lower lid's own roll the cage goes straight to the head's skin 12 mm out, so the spline
# alone draws the lid's slope up to the brow and down to the cheek (rings in between taken from the head's smoothed
# skin stood behind the fold and made a second crease)
U=[('ball',1.6,FILM-1.0),('ball',0.6,FILM-0.3),('ball',0.0,FILM,'c'),('ball',0.15,MT,'c'),('ball',1.3,MT),('ball',SHOW,MT-0.5,'c'),
   ('ball',SHOW+0.7,MT+FK+0.7*FR),('lin',8.0),('skin',12.0),('skin',13.5)]
Lo=[('ball',1.6,FILM-1.0),('ball',0.6,FILM-0.3),('ball',0.0,FILM,'c'),('ball',0.15,MT,'c'),('ball',1.5,MT),('ball',LOC,MT-0.3),
   ('ball',LOC+1.4,MT),('lin',8.0),('skin',12.0),('skin',13.5)]
MARGIN_ROWS=(2,3); CR_ROW=5
net=[]; crease=[]
for ru,rl in zip(U,Lo):
    # the lining rings lie behind the lid: their v runs back under it (negative along the ray means into the opening)
    def mk_(r, sgn):
        if r[0]=='lin': return ring(r[1],'form')
        if r[0]=='ball':
            v=r[1]*(-1 if r[2]<0.5 and r[1]>0.2 else 1)
            return ring(v,'ball',np.full(K,r[2]))
        return ring(r[1],r[0],r[2] if r[0]=='mix' else None)
    a=mk_(ru,1); bq=mk_(rl,0)
    if ru[0]=='ball' and ru[2]==MT+FK+0.7*FR: a[:,2]=ballfront(a[:,0],a[:,1],R)+MT+tpu*(FK+0.7*FR)
    if ru[0]=='ball' and ru[2]==MT+FK+FR: a[:,2]=ballfront(a[:,0],a[:,1],R)+MT+tpu*(FK+FR)
    if ru[0]=='ball' and ru[2]==MT-0.5: a[:,2]=ballfront(a[:,0],a[:,1],R)+MT-0.5*tpu
    a[:,2]=np.where(np.isfinite(a[:,2]),a[:,2],samp(Tm,a)); bq[:,2]=np.where(np.isfinite(bq[:,2]),bq[:,2],samp(Tm,bq))
    net.append(wu[:,None]*a+(1-wu[:,None])*bq); crease.append(len(ru)>3 and ru[3]=='c')
for j,(ru,rl) in enumerate(zip(U,Lo)):
    if ru[0]=='lin':
        pa,pb=net[j-1],net[j+1]; va=wu*U[j-1][1]+(1-wu)*Lo[j-1][1]; t_=((8.0-va)/(12.0-va))[:,None]
        net[j]=net[j].copy(); net[j][:,2]=(pa[:,2]+(pb[:,2]-pa[:,2])*t_[:,0])      # (the slope from the lid to the head's skin drawn straight: a ring on the ball there sagged into a groove and the lids read as a rim)
# ---- Catmull-Clark on the cage (3 levels), with the margin's two rings creased and the two canthi as corner vertices, so
# the corners come to points while everything else smooths (DeRose, Kass and Truong 1998; Blender's edge and vertex creases)
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from ccsub import subdivide
NG=np.array(net); nrg=NG.shape[0]; Vc=NG.reshape(-1,3); vid=lambda r,k: r*K+(k%K)
Qc=np.array([[vid(r,k),vid(r,k+1),vid(r+1,k+1),vid(r+1,k)] for r in range(nrg-1) for k in range(K)])
sharp=set()
for r,c in enumerate(crease):
    if not c: continue
    for k in range(K):
        if r==CR_ROW and wu[k]<0.5 and wu[(k+1)%K]<0.5: continue      # (the upper crease only on the upper lid)
        if r==CR_ROW and (tpu[k]<0.15 or tpu[(k+1)%K]<0.15): continue      # (and only where the fold is)
        a_,b_=vid(r,k),vid(r,k+1); sharp.add((min(a_,b_),max(a_,b_)))
ki,ko=np.argmin(P0[:,0]),np.argmax(P0[:,0]); corners={vid(r,k) for r in MARGIN_ROWS for k in (ki,ko)}
Vs,Qs,Ss,Cs=Vc,Qc,sharp,corners
for _ in range(3): Vs,Qs,Ss,Cs=subdivide(Vs,Qs,Ss,Cs)
NF=np.r_[Qs[:,[0,1,2]],Qs[:,[0,2,3]]]
# the outer edge: the boundary ring of the subdivided sheet (its last ring of points, in order)
outer_ids=[vid(nrg-1,k) for k in range(K)]
outer=mpath.Path(NG[-1,:,:2]); cen=V[F].mean(1); keep=~outer.contains_points(cen[:,:2])
d['skinV']=np.r_[V,Vs].astype(np.float32); d['skinF']=np.r_[F[keep],NF+len(V)].astype(np.int32)
np.savez_compressed(sys.argv[2],**d); np.save(sys.argv[2].replace('.npz','_cage.npy'),np.array(net))
print('cage %d rings x %d spokes -> %d quads; creased edges %d, corners %d; skin under fold %.2f, lower crease %.2f mm'%(len(net),K,len(Qs),len(sharp),len(corners),SHOW,LOC))
