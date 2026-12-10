# The eye's surroundings taken from the face: the built eye keeps its lids (out to the upper fold and the lower lid's roll);
# past them the surface is the thin-plate fill (front view) onto the face's own skin, so the
# brow, sulcus, lid-cheek junction, nasal wall and temple come from the face, not from the cage's straight ramp and
# its drifting outer rings.   python3 fitband.py EYE.npz HEAD.npz OUT.npz [D0 D1]
import numpy as np, sys, trimesh
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from zbuf import raster
from scipy.ndimage import map_coordinates, distance_transform_edt
from matplotlib import path as mpath
E=dict(np.load(sys.argv[1])); h=np.load(sys.argv[2]); out=sys.argv[3]
D0=float(sys.argv[4]) if len(sys.argv)>4 else 5.5; D1=float(sys.argv[5]) if len(sys.argv)>5 else 13.0; DMED=float(sys.argv[6]) if len(sys.argv)>6 else D1
# (DMED, 2026-12-10, John: a shadow down the side of the nose from the inner corner. The eye's band reached 15 mm on the
# nose side too, over the medial canthal angle onto the nasal side wall, a separate form that faces 45-60 degrees out;
# the fill bridged the hollow there and stood 1.5 to 3.4 mm in front of the face. Toward the nose the eye's part ends
# at DMED; past it the side wall is the face's.)
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
o=np.array([29.69,115.15,79.26]); SV=E['skinV'].astype(float); SF=E['skinF']
pm=trimesh.Trimesh(SV,SF,process=False)
e=np.sort(pm.edges,axis=1); g=trimesh.grouping.group_rows(e,require_count=1); comps=trimesh.graph.connected_components(e[g],min_len=3)
loop=[c for c in comps if np.abs(SV[c][:,1]).max()<8][0]; L=SV[loop][:,:2]; L=L[np.argsort(np.arctan2(L[:,1]+1,L[:,0]))]
x0,x1,y0,y1,res=-34,34,-26,26,0.1; W=int((x1-x0)/res); H=int((y1-y0)/res)
gx,gy=np.meshgrid(x0+(np.arange(W)+0.5)*res, y1-(np.arange(H)+0.5)*res)
Om=mpath.Path(L).contains_points(np.c_[gx.ravel(),gy.ravel()]).reshape(H,W); Dout=distance_transform_edt(~Om)*res
b=np.full((H,W),-1e9); Lb=np.zeros((H,W),np.int8); raster(h['V'].astype(float)-o,h['F'],x0,x1,y0,y1,res,b,1,Lb)
samp=lambda A,p: map_coordinates(A,[(y1-p[:,1])/res-0.5,(p[:,0]-x0)/res-0.5],order=1,mode='nearest')
# the band between the lids (D0) and the face (D1) is solved, not blended (John 2026-12-10, "fix those shadows": the old
# two-step smoothstep, lids -> the face low-passed -> the raw face, left two rings of changing slope under each eye, read
# as folds and shadows on the cheek's front). The depth in the band is the bi-Laplacian (thin-plate) fill between the eye
# kept inside D0 and the face kept beyond D1: it meets both in value and slope, and has no ring of its own (Botsch and
# Sorkine 2008, "On linear variational surface deformation methods": the bi-Laplacian gives C1 continuity at the
# boundary). The creator's old lid creases inside the band are not used at all.
import scipy.sparse as sp, scipy.sparse.linalg as spl, os
TRI=os.environ.get("EYEJOIN_ORDER","3")=="3"      # tri-Laplacian: also meets the face in curvature (C2; Botsch and Sorkine 2008: the k-harmonic fill is C(k-1) at its boundary). The bi-Laplacian left a curvature step at D1 that read as a ring in the specular clay
rs=0.25; Wc=int((x1-x0)/rs); Hc=int((y1-y0)/rs)
cx,cy=np.meshgrid(x0+(np.arange(Wc)+0.5)*rs, y1-(np.arange(Hc)+0.5)*rs)
be=np.full((Hc,Wc),-1e9); Le=np.zeros((Hc,Wc),np.int8); raster(SV,SF,x0,x1,y0,y1,rs,be,1,Le)
bh=np.full((Hc,Wc),-1e9); Lh=np.zeros((Hc,Wc),np.int8); raster(h['V'].astype(float)-o,h['F'],x0,x1,y0,y1,rs,bh,1,Lh)
Oc=mpath.Path(L).contains_points(np.c_[cx.ravel(),cy.ravel()]).reshape(Hc,Wc); Dc=distance_transform_edt(~Oc)*rs
cen=L.mean(0); thc=np.arctan2(cy-cen[1],cx-cen[0]); D1c=D1+(DMED-D1)*ss(-0.35,-0.8,np.cos(thc))*ss(0.5,0.1,np.sin(thc))
fix_e=(Dc<=D0)&~Oc&(Le>0); fix_h=(Dc>=D1c)&(Lh>0)
z=np.where(fix_e,be,np.where(fix_h,bh,0.0)); fixed=fix_e|fix_h|Oc
n=Hc*Wc; I=np.arange(n).reshape(Hc,Wc); rows=[];cols=[];vals=[]
for di,dj in ((0,1),(0,-1),(1,0),(-1,0)):
    a=I[max(0,-di):Hc-max(0,di), max(0,-dj):Wc-max(0,dj)].ravel(); b_=I[max(0,di):Hc+min(0,di) or None, max(0,dj):Wc+min(0,dj) or None].ravel()
    rows+= [a,a]; cols+=[b_,a]; vals+=[np.ones(len(a)),-np.ones(len(a))]
Lap=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n))
B=(Lap@Lap@Lap).tocsr() if TRI else (Lap@Lap).tocsr(); fr=~fixed.ravel(); zf=z.ravel()
zs=zf.copy(); zs[fr]=spl.spsolve(B[fr][:,fr].tocsc(), -B[fr][:,~fr]@zf[~fr])
zs=zs.reshape(Hc,Wc)
d=samp(Dout,SV); hz=samp(b,SV)
sampc=lambda A,p: map_coordinates(A,[(y1-p[:,1])/rs-0.5,(p[:,0]-x0)/rs-0.5],order=3,mode='nearest')
tgt=sampc(zs,SV); w1=ss(D0-0.5,D0+0.5,d)
# and the raw skin again at the patch's own outer edge (the export oval and its cut above the brow), so it meets the face there
oute=np.unique(e[g][~np.isin(e[g],loop).any(1)]); from scipy.spatial import cKDTree; de,_=cKDTree(SV[oute][:,:2]).query(SV[:,:2])
we=ss(3.0,0.5,de); tgt=tgt*(1-we)+hz*we
w=w1*(SV[:,2]>-12)*(hz>-60)      # (the socket's lining behind the opening stays)
SV2=SV.copy(); SV2[:,2]=SV[:,2]*(1-w)+tgt*w
E['skinV']=SV2.astype(np.float32); E['dopen']=d.astype(np.float32); E['loopxy']=L.astype(np.float32); np.savez_compressed(out,**E)
print('moved max %.2f mm; band %.1f..%.1f mm from the opening'%(np.abs(SV2-SV).max(),D0,D1))
