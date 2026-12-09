# Caruncle and plica rebuilt in the lacus (John 2026-12-09 "read the sculptors guide ... carve the ridge"). Sculptors' order:
# block the caruncle as one soft mass, smooth it, then carve the plica as a crescent ridge on its lateral side with a sharp
# free edge facing the cornea and a valley between the two (Drawing Source "Learn to draw eyes": two forms in the inner
# corner, caruncle and plica, leave room for both; Searle: the caruncle is a triangle where the lids meet; Proko: the tear
# duct sits low, toward the lower lid; polycount #72425: the tear-duct corner sits deeper than the outer corner).
# Built as a depth field over the lacus seen from the front, offset from a smooth floor, so every curve is analytic.
# python3 carve.py IN.npz CAGE.npy OUT.npz [params.json]
import sys, json, numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt, map_coordinates
from matplotlib import path as mpath
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from zbuf import raster
d=dict(np.load(sys.argv[1])); N=np.load(sys.argv[2]); C=d['centre'].astype(float); R=float(d['radius'])
IRIS=2*R*np.sin(np.radians(29.2))
P=dict(car_w=0.31, car_h=0.28, plica_w=0.065, plica_h=0.45, plica_bow=0.35, valley=0.35, car_lift=0.9, under=1.4)
if len(sys.argv)>4: P.update(json.load(open(sys.argv[4])))
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
m=N[2][:,:2]; cA=m[np.argmin(m[:,0])]
# photo (her right eye, x25 crop): caruncle 0.31 iris wide and 0.28 high, plica 0.065 iris wide; the caruncle's highest
# point sits low in the triangle, near the lower lid
CW,CH,PW=P['car_w']*IRIS,P['car_h']*IRIS,P['plica_w']*IRIS
x0,x1,z0,z1,res=cA[0]-1.5,cA[0]+CW+PW+3.0,cA[1]-4.0,cA[1]+7.0,0.05
W=int((x1-x0)/res); H=int((z1-z0)/res); X,Z=np.meshgrid(x0+(np.arange(W)+0.5)*res,z1-(np.arange(H)+0.5)*res)
# the lid sheet's own depth here (front raster of the lid mesh only), and the opening (inside the margin ring)
b=np.full((H,W),-1e9); L=np.zeros((H,W),np.int8); raster(d['skinV'].astype(float),d['skinF'],x0,x1,z0,z1,res,b,1,L)
inside=mpath.Path(m).contains_points(np.c_[X.ravel(),Z.ravel()]).reshape(H,W)
din=distance_transform_edt(inside)*res; dout=distance_transform_edt(~inside)*res; sd=din-dout      # + inside the opening
rho2=(X-C[0])**2+(Z-C[1])**2; ball=C[2]+np.sqrt(np.maximum(R*R-rho2,0))
# the floor of the lacus: the globe where it is in front, eased up to the skin's depth just outside the margin toward the
# apex (the lacus is a shallow basin between the lids, not a hole down to the globe's side)
skin=np.where(L==1,b,np.nan); sk=gaussian_filter(np.nan_to_num(skin,nan=np.nanmedian(skin)),12)
u=(X-cA[0])/(CW+PW)                     # 0 at the apex, 1 at the plica's free edge
floor=np.maximum(ball, sk-3.0)*1.0
floor=gaussian_filter(floor,6)
# caruncle: a soft mound, triangular in front view with its apex at the lacus's apex and its top low in the triangle
cz=cA[1]+0.35*CH; zc=(Z-cz)/(0.55*CH); xc=(X-(cA[0]+0.55*CW))/(0.55*CW)
mound=P['car_lift']*np.exp(-(xc**2+zc**2)**1.5)
# plica: a crescent whose free lateral border is concave (its middle lies further toward the nose than its ends)
xp=cA[0]+CW+PW + P['plica_bow']*(((Z-cz)/(0.9*CH))**2-1)      # the free edge
s=X-xp                                                         # + toward the cornea
plica=P['plica_h']*ss(-PW-0.25,-0.15,s)*(1-ss(-0.05,0.12,s))   # rises gently from the valley, drops sharp at the free edge
valley=P['valley']*np.exp(-((s+PW+0.3)/0.3)**2)
lat=ss(-0.05,0.25,s)                                           # past the free edge: the globe (bulbar conjunctiva)
Y=(1-lat)*(floor+mound+plica-valley)+lat*np.maximum(ball,floor-0.0)
Y=np.where(lat>0.99,ball+0.02,Y)
Y=np.maximum(Y,np.where(ball>C[2]+0.5,ball+0.05,-1e9))      # nothing dips behind the globe's front (the conjunctiva lies on it)
# keep it inside the lacus and under the lids by P['under'] mm (the lids' lining tucks over its edge, so no seam shows)
keep=(sd>-P['under'])&(X<xp+1.0)&(X>cA[0]-1.2)
# triangulate the kept grid cells
idx=-np.ones((H,W),int); kk=np.argwhere(keep); idx[kk[:,0],kk[:,1]]=np.arange(len(kk))
V=np.c_[X[keep],Z[keep],Y[keep]]
a=idx[:-1,:-1]; bq=idx[:-1,1:]; c=idx[1:,1:]; e=idx[1:,:-1]; ok=(a>=0)&(bq>=0)&(c>=0)&(e>=0)
F=np.r_[np.c_[a[ok],e[ok],c[ok]],np.c_[a[ok],c[ok],bq[ok]]]
d['carV']=V.astype(np.float32); d['carF']=F.astype(np.int32); d['carU']=np.clip(u[keep],0,1).astype(np.float32)
np.savez_compressed(sys.argv[3],**d)
print('caruncle %.2f x %.2f mm, plica %.2f mm wide, %.2f high; %d verts'%(CW,CH,PW,P['plica_h'],len(V)))
