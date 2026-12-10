# The lower lid and the cheek as one form (John 2026-12-10, "what's wrong with how you model where the cheek meets the
# eye hollow, ugly ridge"): the eye join's band stopped on a line 15 mm from the opening, where the creator's own cheek
# top (sculpted for its old, deeper lid crease) took over; the flat new lid wall and the forward-tilted old cheek met in a
# 21 degree turn within 3 mm. In a young face the lid runs about 10.4 mm from its margin to the lid-cheek junction (Fezza
# and Massry) and the cheek's fat laps over the infraorbital rim in one shallow S, lid convex, junction gently concave,
# cheek convex (Collar et al.; the ogee curve). So the whole region under the eye, from the lid's roll (D0) down to the
# cheek's front (D1LOW below the eye, fading to D1 at the nose side and above), is solved here as one surface: the
# tri-Laplacian fill between the lid and the cheek beyond (C2 at both edges, Botsch and Sorkine 2008), applied to every
# point of the composed head there (head and eye patch alike, so they stay on one surface).
#   python3 ref_lidcheek_fill.py COMPOSED.npz EYE_JOINED.npz OUT.npz [D0 D1 D1LOW]
import numpy as np, sys, scipy.sparse as sp, scipy.sparse.linalg as spl
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from zbuf import raster
from scipy.ndimage import distance_transform_edt, map_coordinates
from matplotlib import path as mpath
C=dict(np.load(sys.argv[1])); E=np.load(sys.argv[2]); out=sys.argv[3]
D0=float(sys.argv[4]) if len(sys.argv)>4 else 5.5; D1=float(sys.argv[5]) if len(sys.argv)>5 else 15.0; D1L=float(sys.argv[6]) if len(sys.argv)>6 else 24.0; DMED=float(sys.argv[7]) if len(sys.argv)>7 else D1
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
V=C['V'].astype(float); F=C['F']; o=C['o'].astype(float); L=E['loopxy'].astype(float); cen=L.mean(0)
x0,x1,y0,y1,rs=-40,40,-42,28,0.25; W=int((x1-x0)/rs); H=int((y1-y0)/rs)
gx,gy=np.meshgrid(x0+(np.arange(W)+0.5)*rs, y1-(np.arange(H)+0.5)*rs)
Oc=mpath.Path(L).contains_points(np.c_[gx.ravel(),gy.ravel()]).reshape(H,W); Dc=distance_transform_edt(~Oc)*rs
th=np.arctan2(gy-cen[1],gx-cen[0])      # +x local is the outer corner
D1n=D1+(DMED-D1)*ss(-0.35,-0.8,np.cos(th))*ss(0.5,0.1,np.sin(th))      # (toward the nose the eye's part ends sooner: the side wall is the nose's, see ref_eye_join DMED)
D1f=D1n+(D1L-D1n)*ss(0.0,0.5,-np.sin(th))*ss(-0.7,-0.2,np.cos(th))*ss(0.85,0.45,np.cos(th))      # (the full depth under the eye; the nose side keeps its groove and the outer side, where the face turns away from the front view, keeps D1: a front-view height field overshoots there)
n=H*W; I=np.arange(n).reshape(H,W); r=[];c=[];v=[]
for di,dj in ((0,1),(0,-1),(1,0),(-1,0)):
    a=I[max(0,-di):H-max(0,di), max(0,-dj):W-max(0,dj)].ravel(); b=I[max(0,di):H+min(0,di) or None, max(0,dj):W+min(0,dj) or None].ravel()
    r+=[a,a]; c+=[b,a]; v+=[np.ones(len(a)),-np.ones(len(a))]
Lap=sp.csr_matrix((np.concatenate(v),(np.concatenate(r),np.concatenate(c))),shape=(n,n)); B=(Lap@Lap@Lap).tocsr()
V2=V.copy(); rep={}
for s in (1,-1):
    Q=(V-o*[s,1,1])*[s,1,1]
    zc=np.full((H,W),-1e9); Lz=np.zeros((H,W),np.int8); raster(Q,F if s==1 else F[:,::-1],x0,x1,y0,y1,rs,zc,1,Lz)
    # holes in the skin seen from the front (at the corners, where the caruncle fills the gap) show the back of the
    # head: those cells take the nearest skin's depth and stay fixed, so no far-back value enters the fill
    bad=(Lz==0)|((zc<-25)&(Dc<D1f+2)); _,(iy,ix)=distance_transform_edt(bad,return_indices=True); zc=zc[iy,ix]
    fixed=Oc|bad|(Dc<=D0)|(Dc>=D1f); zf=zc.ravel(); fr=~fixed.ravel()
    zs=zf.copy(); zs[fr]=spl.spsolve(B[fr][:,fr].tocsc(), -B[fr][:,~fr]@zf[~fr]); zs=zs.reshape(H,W)
    samp=lambda A,p,od=1: map_coordinates(A,[(y1-p[:,1])/rs-0.5,(p[:,0]-x0)/rs-0.5],order=od,mode='nearest')
    inb=(Q[:,0]>x0+1)&(Q[:,0]<x1-1)&(Q[:,1]>y0+1)&(Q[:,1]<y1-1)
    d=samp(Dc,Q); d1=samp(D1f,Q); top=samp(np.where(Lz>0,zc,-1e9),Q)
    w=inb*ss(D0-0.5,D0+0.5,d)*(d<d1)*(np.abs(Q[:,2]-top)<1.0)      # (only the visible skin; the socket's lining and the backs stay)
    dz=samp(zs-zc,Q,3)      # (moved by the change of the surface, not set to it: the eye patch lies 0.03 mm under the head where they overlap, and setting both to one depth made them fight and print a line)
    znew=V[:,2]+dz; V2[:,2]=np.where(w>0, V[:,2]+dz*w, V2[:,2])
    rep[s]=float(np.abs(dz*w).max())
C['V']=V2; np.savez_compressed(out,**C); print('moved max', rep)
