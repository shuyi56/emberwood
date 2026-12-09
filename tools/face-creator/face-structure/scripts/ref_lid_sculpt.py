# The Reference's lids sculpted from sections on its own eyeball, not warped from the Warden's (John 2026-12-09, "Build these eyes by sculpting no more warping as a reference"). EXPERIMENTAL v1, works on an eye export: python3 ref_lid_sculpt.py IN.npz OUT.npz
import sys, json, numpy as np
sys.path.insert(0,'/tmp/wf/cusp'); from zbuf import raster
from scipy.ndimage import binary_fill_holes, label
from matplotlib import path as mpath
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=dict(np.load(sys.argv[1])); V=d['skinV'].astype(float).copy(); C=d['centre'].astype(float); R=float(d['radius'])
IRIS=2*R*np.sin(np.radians(29.2)); M=json.load(open('/mnt/project-files/face-sculpt-study/eye-build/reference_lids_measured.json'))
# ---- the opening: where the ball shows in the front view
x0,x1,z0,z1,res=-22,22,-14,12,0.1; W=int((x1-x0)/res); H=int((z1-z0)/res)
b=np.full((H,W),-1e9); L=np.zeros((H,W),np.int8)
raster(V,d['skinF'],x0,x1,z0,z1,res,b,1,L); raster(d['ballV'],d['ballF'],x0,x1,z0,z1,res,b,2,L)
lab,n=label(L==2); big=np.argmax(np.bincount(lab.ravel())[1:])+1; O=binary_fill_holes(lab==big)
cs=plt.contour(np.linspace(x0,x1,W),np.linspace(z1,z0,H),O.astype(float),[0.5]); seg=max(cs.allsegs[0],key=len); plt.close()
poly=np.array(seg); pth=mpath.Path(poly)
im=np.argmin(poly[:,0]); io=np.argmax(poly[:,0])      # inner (nose, -x) and outer corners
# ---- per skin point: distance outside the outline in the front view, upper or lower lid, place along the lid (0 inner .. 1 outer)
q=V[:,:2]; ins=pth.contains_points(q)
from scipy.spatial import cKDTree
dense=np.concatenate([poly[k]+(poly[(k+1)%len(poly)]-poly[k])*t for t in np.linspace(0,1,5,endpoint=False) for k in [slice(None)]]) if False else poly
tr=cKDTree(poly); dn,ix=tr.query(q); dn[ins]=0
xi,xo=poly[im,0],poly[io,0]; zi,zo=poly[im,1],poly[io,1]
u=np.clip((q[:,0]-xi)/(xo-xi),0,1); zline=zi+(zo-zi)*u; up=q[:,1]>zline
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
# ---- sections (mm). Sources: lid_t 1.4, fold_r 1.2, fold_k 0.6, fold_k_lo 0.8 the creator's ORBIT_LIFE (Kashkouli 2017, Vaca 2021);
# lid skin showing under the fold and the lower lid's faint crease from the photo, in iris widths
SHOW=M['pretarsal_show']*IRIS; LOC=M['lower_crease_below_margin']*IRIS; FR=1.2; FK=0.6; FKL=0.8; RING=(9.0,14.0)
taper=np.where(up, ss(0.0,0.35,u)*(0.5+0.5*ss(1.0,0.7,u)), ss(0.0,0.2,u)*ss(1.0,0.8,u)*0.6+0.4)      # the fold rises from the nose to peak over the pupil, half height round the outer corner
def ballfront(x,z,r):
    q2=r*r-x*x-z*z; return np.where(q2>0, C[2]+np.sqrt(np.maximum(q2,0)), np.nan)
# the lid's thickness over the ball taken from its own margin (the margin's front edge, kept as built), smoothed along the lid,
# so the lid's skin carries on from the margin instead of stepping off it
yb=ballfront(q[:,0],q[:,1],R); band=(~ins)&(dn>0.2)&(dn<0.8)&np.isfinite(yb)
t0=np.full(len(poly),np.nan)
for k in np.unique(ix[band]): t0[k]=np.median((V[band,2]-yb[band])[ix[band]==k])
ok=np.isfinite(t0); kk=np.arange(len(poly)); t0=np.interp(kk,kk[ok],t0[ok],period=len(poly))
from scipy.ndimage import gaussian_filter1d; t0=gaussian_filter1d(t0,6,mode='wrap'); LT=np.clip(t0[ix],1.0,4.0)
off=np.where(up,
    LT + taper*(FR+FK)*np.where(dn<SHOW, 0.0, np.sqrt(np.clip(1-((SHOW+FR-np.minimum(dn,SHOW+FR))/FR)**2,0,1))),
    LT + FKL*ss(LOC+0.5, 6.0, dn) - 0.3*np.exp(-((dn-LOC)/0.6)**2))
# the lid rides the ball, grown by its own thickness, out to its section's end (upper: past the fold's roll; lower: its
# convexity); then it eases into the head's own large forms (the skin's depth smoothed over 3 mm, so the warped lids'
# small folds are not carried), and those into the head's own skin by 16 mm
yS=ballfront(q[:,0],q[:,1],R+off)
from scipy.ndimage import gaussian_filter, map_coordinates
bs=np.full((H,W),-1e9); Ls=np.zeros((H,W),np.int8); raster(V,d['skinF'],x0,x1,z0,z1,res,bs,1,Ls)
mk=((Ls==1)&~O).astype(float); dep=np.where(mk>0,bs,0); sg=3.0/res
T=gaussian_filter(dep,sg)/np.maximum(gaussian_filter(mk,sg),1e-6)
yT=map_coordinates(T,[(z1-q[:,1])/res-0.5,(q[:,0]-x0)/res-0.5],order=1,mode='nearest')
A=np.where(up,SHOW+FR+0.5,1.0); wl=ss(A+np.where(up,5.0,7.0),A,dn)      # (the lower lid leaves the ball at once and runs convex to the cheek: a young lower lid has no hollow under it); wo=ss(12.0,16.0,dn)
wo=ss(12.0,16.0,dn)
yN=np.where(np.isfinite(yS), wl*np.nan_to_num(yS)+(1-wl)*yT, yT) - np.where(up, 0, 0.3*np.exp(-((dn-LOC)/0.6)**2)); yN=(1-wo)*yN+wo*V[:,2]
w=((~ins)&(dn>0.15)).astype(float)
Vn=V.copy(); Vn[:,2]=np.where(w>0, yN, V[:,2])
d['skinV']=Vn.astype(np.float32); np.savez_compressed(sys.argv[2],**d)
print('iris %.2f mm, show %.2f mm, lower crease %.2f mm; points moved %d, max %.2f mm'%(IRIS,SHOW,LOC,(w>0).sum(),np.nanmax(np.abs(Vn[:,2]-V[:,2]))))
print('outline corners', poly[im].round(2), poly[io].round(2))
