# The Reference's lids by the original method (John 2026-12-09 "Go back to the original method with the new eye"): a light
# control cage from the measured sections, creased only at the margin and the upper crease, smoothed by subdivision. The cage
# is a regular quad net (rings round the opening x spokes), and Catmull-Clark on a regular net is the uniform bicubic B-spline
# (Catmull and Clark 1978), so the limit surface is evaluated directly; a crease is a ring repeated three times (the spline
# then passes through it as a sharp line). python3 lidcage.py IN.npz OUT.npz
import sys, json, numpy as np
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from zbuf import raster
from scipy.ndimage import binary_fill_holes, label, gaussian_filter, map_coordinates, gaussian_filter1d
from matplotlib import path as mpath
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
PRESEPTAL='--no-preseptal' not in sys.argv; sys.argv=[a for a in sys.argv if a!='--no-preseptal']
d=dict(np.load(sys.argv[1])); V=d['skinV'].astype(float); F=d['skinF']; C=d['centre'].astype(float); R=float(d['radius'])
IRIS=2*R*np.sin(np.radians(29.2)); M=json.load(open('/mnt/project-files/face-sculpt-study/eye-build/reference_lids_measured.json'))
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
x0,x1,z0,z1,res=-28,28,-20,18,0.1; W=int((x1-x0)/res); H=int((z1-z0)/res)
b=np.full((H,W),-1e9); L=np.zeros((H,W),np.int8); raster(V,F,x0,x1,z0,z1,res,b,1,L); raster(d['ballV'],d['ballF'],x0,x1,z0,z1,res,b,2,L); raster(d['carV'],d['carF'],x0,x1,z0,z1,res,b,2,L)
lab,_=label(L==2); O=binary_fill_holes(lab==np.argmax(np.bincount(lab.ravel())[1:])+1)
cs=plt.contour(np.linspace(x0,x1,W),np.linspace(z1,z0,H),gaussian_filter(O.astype(float),1),[0.5]); poly=np.array(max(cs.allsegs[0],key=len)); plt.close()
if np.sum(poly[:,0]*np.roll(poly[:,1],-1)-np.roll(poly[:,0],-1)*poly[:,1])<0: poly=poly[::-1]
# ---- the outline redrawn as two smooth lids meeting at pointed corners: each lid a degree-4 polynomial z(x) fitted to the
# traced outline and held through both corners (weight 1e4), so each lid keeps its own slope into the corner and the two
# meet at an angle, as the photo's corners do; the traced outline (the old lids' edge, blurred by the raster) was round there
ia_,ib_=np.argmin(poly[:,0]),np.argmax(poly[:,0]); cA,cB=poly[ia_],poly[ib_]
zl=lambda x: cA[1]+(cB[1]-cA[1])*(x-cA[0])/(cB[0]-cA[0])
upm=poly[:,1]>zl(poly[:,0])
# each lid a cubic z(x) fitted to the traced outline away from the rounded outer end and held through the inner corner
# (weight 1e3 on cA): a cubic pinned there runs into the corner on its own slope, with no blend to bend it into an S
def fitlid(m, x_lo, x_hi, pins):
    k=m&(poly[:,0]>x_lo)&(poly[:,0]<x_hi); pp=np.array(pins)
    xx=np.r_[pp[:,0],poly[k,0]]; zz=np.r_[pp[:,1],poly[k,1]]
    return np.polyfit(xx,zz,3,w=np.r_[np.full(len(pp),1e3),np.ones(k.sum())])
cu_,cl_=fitlid(upm,cA[0]+1.0,cB[0]-3.0,[cA]),fitlid(~upm,cA[0]+1.0,cB[0]-3.0,[cA])
# the outer corner where the two fitted lids cross: the canthus is where the lids meet, at their own angle; then each
# lid is fitted again held through both canthi, so the two lids end on the same two points
rr=np.roots(np.polysub(cu_,cl_)); rr=rr[np.isreal(rr)].real; rr=rr[(rr>cB[0]-4)&(rr<cB[0]+6)]
if len(rr): xB=rr.min(); cB=np.array([xB,np.polyval(cu_,xB)])
print('outer corner', cB, 'traced end', poly[ib_], 'crossing found', len(rr)>0)
cu_,cl_=fitlid(upm,cA[0]+1.0,cB[0]-3.0,[cA,cB]),fitlid(~upm,cA[0]+1.0,cB[0]-3.0,[cA,cB])
# ---- the cage's spokes, K/2 on each lid, with the two canthi exactly on spokes (DeRose et al. 1998 and Biermann, Levin
# and Zorin 2000: a corner vertex is interpolated and each crease beside it is an endpoint-interpolating cubic B-spline,
# so the corner is only sharp at a control vertex; the old spokes were spread round the whole outline and missed it).
# Spokes crowd toward the corners by cosine spacing so the crease spline follows the lid's turn into each corner.
K=36; Kh=K//2
# the inner end: the lids part round the lacus lacrimalis, the triangular space that holds the caruncle and runs a short way
# toward the nose (Gray's Anatomy via Wikipedia "Canthi": the lateral commissure is more acute than the medial). So over
# the lacus the lid line follows the traced edge round the caruncle and joins the fitted lid by a smoothstep; it is not
# drawn as a straight line to a point (LC7 cut across the caruncle that way). Lacus length 3.5 mm, measured on the traced
# outline from the caruncle tip to where the lids' margins start (experimental, from this mesh, not from a cited number).
LAC=3.5
from scipy.ndimage import gaussian_filter1d as g1
def traced(m):
    q=poly[m]; o=np.argsort(q[:,0]); q=q[o]; return lambda x: np.interp(x,q[:,0],g1(q[:,1],6,mode='nearest'))
tU,tL=traced(upm),traced(~upm)
def lidz(c,x):
    t=tU if c is cu_ else tL; w=ss(cA[0]+LAC+1.5,cA[0]+LAC,x)
    return np.polyval(c,x)*(1-w)+t(x)*w
def lidpts(c, n):
    xs=np.linspace(cA[0],cB[0],4000); zs=lidz(c,xs); s_=np.r_[0,np.cumsum(np.hypot(np.diff(xs),np.diff(zs)))]
    t=(1-np.cos(np.pi*np.linspace(0,1,n+1)))/2; t=0.55*t+0.45*np.linspace(0,1,n+1)
    st=t*s_[-1]; return np.c_[np.interp(st,s_,xs),np.interp(st,s_,zs)]
lo_=lidpts(cl_,Kh); up_=lidpts(cu_,Kh)
P0=np.r_[lo_[:-1],up_[::-1][:-1]]          # lower lid inner->outer, then upper lid outer->inner (counter-clockwise)
xs_=np.linspace(cA[0],cB[0],400); poly=np.r_[np.c_[xs_,lidz(cl_,xs_)],np.c_[xs_[::-1],lidz(cu_,xs_[::-1])][1:-1]]
cO=P0.mean(0); ray=(P0-cO)/np.linalg.norm(P0-cO,axis=1)[:,None]
ki,ko=0,Kh
u=np.clip((P0[:,0]-P0[:,0].min())/np.ptp(P0[:,0]),0,1)
zline=cA[1]+(cB[1]-cA[1])*(P0[:,0]-cA[0])/(cB[0]-cA[0])
wu=ss(-1.5,1.5,P0[:,1]-zline)      # upper lid 1, lower 0, eased over 1.5 mm across the corner line (exactly 0.5 on the canthi):
                                    # a hard switch at the corner spoke put the upper and lower rings side by side and streaked it
# ---- sections (mm): creator ORBIT_LIFE margin_t 2.0, crease_d 0.5, fold_r 1.2, fold_k 0.6; photo: skin under the fold 0.18, lower crease 0.22 iris widths
MT=2.0; FILM=0.06; SHOW=M['pretarsal_show']*IRIS; LOC=M['lower_crease_below_margin']*IRIS; FR=1.2; FK=0.6
tpu=ss(0.0,0.35,u)*(0.5+0.5*ss(1.0,0.7,u))      # the fold peaks over the pupil, gone at the nose, half round the outer corner
def ballfront(x,z,r): q=r*r-x*x-z*z; return np.where(q>0,C[2]+np.sqrt(np.maximum(q,0)),np.nan)
# the lids lie on the globe (the lid's thickness over it, margin 2.0 mm, ORBIT_LIFE); the canthi sit on the globe, but past
# them the skin leaves it for the orbital rim (the canthal tendons run to the rim). So the margin and lining rings always
# take the globe's depth plus their offset, and the rings further out ease from the globe onto the head's own skin as their
# point nears the globe's silhouette (2.5 mm before it to the rim), with the globe's depth held at 0.3 mm inside the rim so
# its vertical edge never enters (LC11 switched there in one step and kinked; LC12-13 put the rings on bigger spheres,
# which ran behind the head's skin past the inner corner and dug a pit).
def lidfront(p, off, onglobe=False):
    rho=np.hypot(p[:,0]-C[0],p[:,1]-C[1]); y=C[2]+np.sqrt(R*R-np.minimum(rho,R-0.3)**2)+off
    if onglobe: return y
    w=ss(R-2.5,R,rho); return y*(1-w)+samp(Tm,p)*w
bs=np.full((H,W),-1e9); Ls=np.zeros((H,W),np.int8); raster(V,F,x0,x1,z0,z1,res,bs,1,Ls)
mk=((Ls==1)&~O).astype(float); Tm=gaussian_filter(np.where(mk>0,bs,0),30)/np.maximum(gaussian_filter(mk,30),1e-6); Bm=np.where(Ls==1,bs,np.nan)
def samp(A,p):
    a=map_coordinates(np.nan_to_num(A,nan=-1e3),[(z1-p[:,1])/res-0.5,(p[:,0]-x0)/res-0.5],order=1,mode='nearest')
    t=map_coordinates(Tm,[(z1-p[:,1])/res-0.5,(p[:,0]-x0)/res-0.5],order=1,mode='nearest'); return np.where(a<-100,t,a)
# rings: (v out along the ray, depth rule, crease); upper and lower lids each with the same number of rings
# rings away from the margin follow the true offset of the outline (the set of points v mm from it), not points pushed out
# along rays: an offset curve rounds a convex corner with radius v, so the canthus's point stays in the margin and the
# rings round it off further out, as the skin does (a ray offset kept the V in every ring and streaked out from the
# corner in LC10). Offset curves: e.g. Maekawa 1999, "An overview of offset curves and surfaces".
from scipy.ndimage import distance_transform_edt
Om=mpath.Path(poly).contains_points(np.c_[np.tile(np.linspace(x0,x1,W),H),np.repeat(np.linspace(z1,z0,H),W)]).reshape(H,W)
Dout=distance_transform_edt(~Om)*res
def offp(v):
    ts=np.arange(0,45,0.02); out=P0.copy()
    for k in range(K):
        q=P0[k]+ray[k]*ts[:,None]; dd=map_coordinates(Dout,[(z1-q[:,1])/res,(q[:,0]-x0)/res],order=1,mode='nearest')
        i=np.argmax(dd>=v); out[k]=q[i] if dd[i]>=v else P0[k]+ray[k]*v
    return out
def ring(v, kind, lidoff=None):
    p=offp(v) if v>=1.0 else P0+ray*v
    if kind=='ball': y=lidfront(p,lidoff,onglobe=abs(v)<1.0)
    elif kind=='mix': y=(1-lidoff)*lidfront(p,MT)+lidoff*samp(Bm,p)      # (the lower lid off the ball toward the cheek)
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
    if ru[0]=='ball' and ru[2]==MT+FK+0.7*FR: a[:,2]=lidfront(a,MT+tpu*(FK+0.7*FR))
    if ru[0]=='ball' and ru[2]==MT+FK+FR: a[:,2]=lidfront(a,MT+tpu*(FK+FR))
    if ru[0]=='ball' and ru[2]==MT-0.5: a[:,2]=lidfront(a,MT-0.5*tpu)
    a[:,2]=np.where(np.isfinite(a[:,2]),a[:,2],samp(Tm,a)); bq[:,2]=np.where(np.isfinite(bq[:,2]),bq[:,2],samp(Tm,bq))
    net.append(wu[:,None]*a+(1-wu[:,None])*bq); crease.append(len(ru)>3 and ru[3]=='c')
# ---- the lower lid below its tarsus (John 2026-12-10, two lines under each eye). Only the tarsus (its lower border is the
# lower crease, 5-6 mm below the margin: StatPearls "Lower eyelid anatomy") lies on the globe; below it the orbital septum
# holds the orbital fat (medial, central and lateral pads) and the preseptal lid is carried forward over it, and in youth
# the malar fat overlaps the rim, so the surface runs smooth from the margin to the midface without a shadow; two
# convexities with a sulcus between them is the ageing pattern (Collar, Lyford-Pike and Byrne, lower blepharoplasty
# review). The crease and preseptal rings had been held at the globe's depth, which dug a 1 mm trench 4.5 mm under the
# margin. They now lie no deeper than the straight line from the lid's roll (ring 4) to the face 12 mm out (ring 8): the
# crease 0.25 mm under that line (a faint crease) and the preseptal ring 0.2 mm over it (the fat's fullness). Both
# offsets EXPERIMENTAL; the line itself is the shortest smooth surface between the lid and the cheek.
if PRESEPTAL:
    vL=[r[1] for r in Lo]; lowr=(1-wu)
    for j_,dz_ in ((5,-0.25),(6,0.2)):
        t_=(vL[j_]-vL[4])/(vL[8]-vL[4]); zl=net[4][:,2]+t_*(net[8][:,2]-net[4][:,2])+dz_
        net[j_]=net[j_].copy(); net[j_][:,2]=net[j_][:,2]+lowr*np.maximum(zl-net[j_][:,2],0)
for j,(ru,rl) in enumerate(zip(U,Lo)):
    if ru[0]=='lin':
        pa,pb=net[j-1],net[j+1]; va=wu*U[j-1][1]+(1-wu)*Lo[j-1][1]; t_=((8.0-va)/(12.0-va))[:,None]
        net[j]=net[j].copy(); net[j][:,2]=(pa[:,2]+(pb[:,2]-pa[:,2])*t_[:,0])      # (the slope from the lid to the head's skin drawn straight: a ring on the ball there sagged into a groove and the lids read as a rim)
# the rings out on the head's skin are sampled from the old mesh, whose own small features differ spoke to spoke; with the
# spokes crowded at the canthi that put a ridge between each pair (the radiating streaks in LC8). Depths on those rings
# are eased along the ring over about 1.5 spokes so the cage there carries the head's form, not its noise.
for j,(ru,rl) in enumerate(zip(U,Lo)):
    if ru[0] in ('lin','skin'): net[j]=net[j].copy(); net[j][:,2]=g1(net[j][:,2],1.5,mode='wrap')
# ---- Catmull-Clark on the cage (3 levels), with the margin's two rings creased and the two canthi as corner vertices, so
# the corners come to points while everything else smooths (DeRose, Kass and Truong 1998; Blender's edge and vertex creases)
from ccsub import subdivide
NG=np.array(net); nrg=NG.shape[0]; Vc=NG.reshape(-1,3); vid=lambda r,k: r*K+(k%K)
Qc=np.array([[vid(r,k),vid(r,k+1),vid(r+1,k+1),vid(r+1,k)] for r in range(nrg-1) for k in range(K)])
sharp=set()
for r,c in enumerate(crease):
    if not c: continue
    for k in range(K):
        if r==CR_ROW and wu[k]<0.5 and wu[(k+1)%K]<0.5: continue      # (the upper crease only on the upper lid)
        if r==CR_ROW and (tpu[k]<0.15 or tpu[(k+1)%K]<0.15): continue      # (and only where the fold is)
        a_,b_=vid(r,k),vid(r,k+1); sharp.add((min(a_,b_),max(a_,b_)))
corners={vid(r,k) for r in MARGIN_ROWS for k in (ki,ko)}
Vs,Qs,Ss,Cs=Vc,Qc,sharp,corners
for _ in range(3): Vs,Qs,Ss,Cs=subdivide(Vs,Qs,Ss,Cs)
NF=np.r_[Qs[:,[0,1,2]],Qs[:,[0,2,3]]]
# the outer edge: the boundary ring of the subdivided sheet (its last ring of points, in order)
outer_ids=[vid(nrg-1,k) for k in range(K)]
from collections import Counter
ec=Counter(tuple(sorted((int(q[i]),int(q[(i+1)%4])))) for q in Qs for i in range(4)); be=[e for e,c in ec.items() if c==1]
adj={}
for a_,b_ in be: adj.setdefault(a_,[]).append(b_); adj.setdefault(b_,[]).append(a_)
ext=max(adj,key=lambda i: np.hypot(*(Vs[i,:2]-cO)))
loop=[ext]; prv=None
while True:
    nx=[j for j in adj[loop[-1]] if j!=prv][0]; prv=loop[-1]
    if nx==loop[0]: break
    loop.append(nx)
outer=mpath.Path(Vs[loop,:2]); cen=V[F].mean(1); keep=~outer.contains_points(cen[:,:2])
d['skinV']=np.r_[V,Vs].astype(np.float32); d['skinF']=np.r_[F[keep],NF+len(V)].astype(np.int32)
np.savez_compressed(sys.argv[2],**d); np.save(sys.argv[2].replace('.npz','_cage.npy'),np.array(net))
print('cage %d rings x %d spokes -> %d quads; creased edges %d, corners %d; skin under fold %.2f, lower crease %.2f mm'%(len(net),K,len(Qs),len(sharp),len(corners),SHOW,LOC))
