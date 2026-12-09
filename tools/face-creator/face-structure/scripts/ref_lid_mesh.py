# The Reference's lids as a new mesh built from sections (John 2026-12-09 "yes new mesh"): python3 lidmesh.py IN.npz OUT.npz
# One sheet round the opening: the lining on the ball (hidden behind the lid), the margin's back and front edges, then the
# lid's skin in rings out to 16 mm, each ring's depth from the lid's section, easing into the head's large forms and its skin.
import sys, json, numpy as np
sys.path.insert(0,'/tmp/wf/cusp'); from zbuf import raster
from scipy.ndimage import binary_fill_holes, label, gaussian_filter, map_coordinates, gaussian_filter1d
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=dict(np.load(sys.argv[1])); V=d['skinV'].astype(float); F=d['skinF']; C=d['centre'].astype(float); R=float(d['radius'])
IRIS=2*R*np.sin(np.radians(29.2)); M=json.load(open('/mnt/project-files/face-sculpt-study/eye-build/reference_lids_measured.json'))
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
# ---- the opening, where the ball shows
x0,x1,z0,z1,res=-26,26,-18,16,0.1; W=int((x1-x0)/res); H=int((z1-z0)/res)
b=np.full((H,W),-1e9); L=np.zeros((H,W),np.int8); raster(V,F,x0,x1,z0,z1,res,b,1,L); raster(d['ballV'],d['ballF'],x0,x1,z0,z1,res,b,2,L); raster(d['carV'],d['carF'],x0,x1,z0,z1,res,b,2,L)      # (the caruncle counts as inside the opening)
lab,_=label(L==2); O=binary_fill_holes(lab==np.argmax(np.bincount(lab.ravel())[1:])+1)
cs=plt.contour(np.linspace(x0,x1,W),np.linspace(z1,z0,H),gaussian_filter(O.astype(float),3),[0.5]); poly=np.array(max(cs.allsegs[0],key=len)); plt.close()
# resample evenly, N points, counter-clockwise
sl=np.r_[0,np.cumsum(np.hypot(*np.diff(np.r_[poly,poly[:1]],axis=0).T))]; N=240
t=np.linspace(0,sl[-1],N,endpoint=False); P0=np.c_[np.interp(t,sl,np.r_[poly[:,0],poly[0,0]]),np.interp(t,sl,np.r_[poly[:,1],poly[0,1]])]
if np.sum(P0[:,0]*np.roll(P0[:,1],-1)-np.roll(P0[:,0],-1)*P0[:,1])<0: P0=P0[::-1]
tg=np.roll(P0,-1,0)-np.roll(P0,1,0); tg/=np.linalg.norm(tg,axis=1)[:,None]; nrm=np.c_[tg[:,1],-tg[:,0]]      # outward for counter-clockwise
cO=P0.mean(0); rad=P0-cO; rad/=np.linalg.norm(rad,axis=1)[:,None]
nrm=gaussian_filter1d(rad,3,axis=0,mode='wrap'); nrm/=np.linalg.norm(nrm,axis=1)[:,None]      # (rings spread along rays from the opening's centre: the outline's own normals crossed at its sharp corners and the rings folded into gashes)
im,io=np.argmin(P0[:,0]),np.argmax(P0[:,0]); xi,xo=P0[im,0],P0[io,0]; zi,zo=P0[im,1],P0[io,1]
u=np.clip((P0[:,0]-xi)/(xo-xi),0,1); up=P0[:,1]>zi+(zo-zi)*u
# ---- sections, mm (creator ORBIT_LIFE: margin_t 2.0, crease_d 0.5, fold_r 1.2, fold_k 0.6, fold_k_lo 0.8, tarsus_lo 4.0;
# the photo: skin under the fold 0.18 iris widths, the lower lid's faint crease 0.22 under the margin)
MT=2.0; FILM=0.06; SHOW=M['pretarsal_show']*IRIS; LOC=M['lower_crease_below_margin']*IRIS; CD=0.5; FR=1.2; FK=0.6
taper=np.where(up, ss(0.0,0.35,u)*(0.5+0.5*ss(1.0,0.7,u)), 0.4+0.6*ss(0.0,0.2,u)*ss(1.0,0.8,u))
lin=np.array([-3.0,-2.0,-1.2,-0.6,-0.25])      # lining rows, mm out behind the lid (negative: the lining side)
skn=np.r_[0.0,0.25,0.5,0.8,np.arange(1.2,4.0,0.4),np.arange(4.0,9.0,0.6),np.arange(9.0,12.01,0.75)]
def ballfront(x,z,r): q=r*r-x*x-z*z; return np.where(q>0,C[2]+np.sqrt(np.maximum(q,0)),np.nan)
# the head's large forms: its skin's depth outside the opening, smoothed over 3 mm
bs=np.full((H,W),-1e9); Ls=np.zeros((H,W),np.int8); raster(V,F,x0,x1,z0,z1,res,bs,1,Ls)
mk=((Ls==1)&~O).astype(float); Tm=gaussian_filter(np.where(mk>0,bs,0),30)/np.maximum(gaussian_filter(mk,30),1e-6)
Bm=np.where(Ls==1,bs,np.nan)
def samp(A,x,z):
    a=map_coordinates(np.nan_to_num(A,nan=-1e3),[(z1-z)/res-0.5,(x-x0)/res-0.5],order=1,mode='nearest')
    t=map_coordinates(Tm,[(z1-z)/res-0.5,(x-x0)/res-0.5],order=1,mode='nearest'); return np.where(a<-100,t,a)
rows=[]
for v in lin:      # the lining: on the ball, running back toward the fornix behind the lid
    p=P0+nrm*(-v)*0.5; rows.append(np.c_[p, np.nan_to_num(ballfront(p[:,0],p[:,1],R+FILM),nan=C[2]+0.0)-(-v)*0.3])
def sections(UP):
    tp=np.where(UP, ss(0.0,0.35,u)*(0.5+0.5*ss(1.0,0.7,u)), 0.4+0.6*ss(0.0,0.2,u)*ss(1.0,0.8,u))
    PS=[];YS=[];YT=[];YO=[]
    for v in skn:
        p=P0+nrm*(v+0.05); yb=ballfront(p[:,0],p[:,1],R)
        if v==0.0: off=np.full(N,0.35*MT)
        else:
            fold=np.where(v<SHOW,0,np.sqrt(np.clip(1-((SHOW+FR-min(v,SHOW+FR))/FR)**2,0,1)))
            off=np.where(UP, MT + tp*((FR+FK)*fold - CD*np.exp(-((v-SHOW)/0.35)**2)), MT - 0.3*np.exp(-((v-LOC)/0.6)**2))
            off=np.where(v<0.5, MT*(0.35+0.65*ss(0,0.5,v)), off)
        PS.append(p); YS.append(yb+off); YT.append(samp(Tm,p[:,0],p[:,1])); YO.append(samp(Bm,p[:,0],p[:,1]))
    PS=np.array(PS); YS=np.array(YS); YT=np.array(YT); YO=np.array(YO); YN=YT.copy()
    for k in range(N):
        A=SHOW+FR+0.5 if UP[k] else 1.0; B=A+(5.0 if UP[k] else 7.0)
        ys=YS[:,k]; ok=np.isfinite(ys); ia=np.searchsorted(skn,A); ib=min(np.searchsorted(skn,B),len(skn)-2)
        if not ok[:ia+2].all(): continue
        yA=np.interp(A,skn,ys); mA=(ys[ia+1]-ys[ia-1])/(skn[ia+1]-skn[ia-1])
        yB=np.interp(B,skn,YT[:,k]); mB=(YT[ib+1,k]-YT[ib-1,k])/(skn[ib+1]-skn[ib-1])
        for j,v in enumerate(skn):
            if v<=A: YN[j,k]=ys[j]
            elif v<B:
                h=B-A; t_=(v-A)/h; YN[j,k]=(2*t_**3-3*t_**2+1)*yA+(t_**3-2*t_**2+t_)*h*mA+(-2*t_**3+3*t_**2)*yB+(t_**3-t_**2)*h*mB
    return PS,YN,YO
# upper and lower sections both built everywhere and blended across the corner line over 3 mm (a switch between them
# stood as a step at each corner)
PS,YU,YO=sections(np.ones(N,bool)); _,YL,_=sections(np.zeros(N,bool))
wu=ss(-1.5,1.5,P0[:,1]-(zi+(zo-zi)*u)); YN=wu*YU+(1-wu)*YL
js=np.searchsorted(skn,SHOW+FR+0.3); YN[js:]=gaussian_filter1d(YN[js-2:],1.2,axis=0,mode='nearest')[2:]      # (past the fold's roll, the rings' depths eased into each other: kinks between rings showed as terraces)
wo=ss(8.5,12.0,skn)[:,None]; YN=(1-wo)*YN+wo*YO
for j in range(len(skn)): rows.append(np.c_[PS[j],YN[j]])
G=np.stack(rows)      # (rows, N, 3): x, up, forward
nr=G.shape[0]; NV=G.reshape(-1,3); idx=np.arange(nr*N).reshape(nr,N)
a=idx[:-1,:]; bb=np.roll(idx[:-1,:],-1,1); c=idx[1:,:]; e=np.roll(idx[1:,:],-1,1)
NF=np.r_[np.c_[a.ravel(),bb.ravel(),e.ravel()],np.c_[a.ravel(),e.ravel(),c.ravel()]]
# ---- take the old lids out: the head's triangles whose centre lies within 15.5 mm of the outline (or inside it)
from matplotlib import path as mpath
cen=V[F].mean(1); pth=mpath.Path(P0); from scipy.spatial import cKDTree
outer=mpath.Path(G[-1,:,:2]); inside=outer.contains_points(cen[:,:2]); keep=~inside      # (the old skin inside the new mesh's outer ring taken out)
F2=F[keep]
d['skinV']=np.r_[V,NV].astype(np.float32); d['skinF']=np.r_[F2,NF+len(V)].astype(np.int32)
np.savez_compressed(sys.argv[2],**d); np.save(sys.argv[2].replace('.npz','_grid.npy'),G)
print('rows %d x %d points; old triangles dropped %d; skin under fold %.2f mm, lower crease %.2f mm'%(nr,N,(~keep).sum(),SHOW,LOC))
