"""The base lid line with the re-cut inner corner (canthus.py), for the face creator's eye warp. EXPERIMENTAL, not baked yet.

    python3 canthus_lidline.py OLD_EYE_OPENING.json FRONT.npz SPEC.json OUT.json

FRONT.npz: the base head's skin depth on a front raster (xs, zs, dep in mm), from the no-warp page. SPEC.json: its globe
(cx, cz, cy, r in model units), with cz shifted 0.98 mm so the old line's lateral part is reproduced. From 6 mm inside the
globe's centre to the corner the outline is the skin's own lid margins (steepest drop, more than 1 mm over 0.5 mm); the
corner is where the margins' lines over their first 3 mm meet (41.7 degrees, 15.2 mm inside the globe's centre). Lateral of
that it keeps the old line, eased between 6.0 and 4.5 mm.
"""
import sys,json,numpy as np; sys.path.insert(0,'/home/user/emberwood/tools/face-creator/face-structure/scripts')
from canthus import walls
from scipy.ndimage import gaussian_filter1d
mm=219/8.6
a=json.load(open(sys.argv[1])); F=np.load(sys.argv[2]); s=json.load(open(sys.argv[3])); out=sys.argv[4]
JOIN0,JOIN1=-6.0,-4.5      # mm from the globe centre: the re-cut's reach ends at x 25.5 (rel -5.5)
xs,zs,dep=F['xs'],F['zs'],F['dep']; cx,cz=s['cx']*mm,s['cz']*mm
X=[];U=[];L=[]
for x in np.arange(cx-17,cx+JOIN1+0.01,0.1):
    zu,du,zl,dl,_=walls(xs,zs,dep,x,zc=cz-1.5)
    X.append(x-cx);U.append(zu-cz if du>1.0 and zu>zl else np.nan);L.append(zl-cz if dl>1.0 and zu>zl else np.nan)
X=np.array(X);U=np.array(U);L=np.array(L); ok=~np.isnan(U)&~np.isnan(L)
# the corner: the first column, from the nose, where both margins are walls and every column after it is too
k=np.where(ok)[0]; run=np.split(k,np.where(np.diff(k)>1)[0]+1)[-1]; i0=run[0]
X,U,L=X[i0:],U[i0:],L[i0:]
# (the first wall column is already 0.8 mm open: the corner is where the two margins, each fitted as a line over their
# first 3 mm, meet)
f3=X<X[0]+3; pu=np.polyfit(X[f3],U[f3],1); pl=np.polyfit(X[f3],L[f3],1)
xm=(pl[1]-pu[1])/(pu[0]-pl[0]); zm=pu[0]*xm+pu[1]
print('margin slopes over the first 3 mm: upper %.2f, lower %.2f, angle %.1f deg'%(pu[0],pl[0],np.degrees(np.arctan(pu[0])-np.arctan(pl[0]))))
def splice(lid_c, Z):
    C=np.array(lid_c)*mm      # committed, inner corner to outer, mm from the globe centre
    # committed height at the join, and the measured one: the measured line eased onto the committed one over JOIN0..JOIN1
    zc_=np.interp(X,C[C[:,0].argsort(),0],C[C[:,0].argsort(),1])
    w=np.clip((X-JOIN0)/(JOIN1-JOIN0),0,1); w=w*w*(3-2*w)
    Zb=Z+(zc_-Z)*w
    Q=np.concatenate([[[xm,zm]],np.stack([X,Zb],1),C[C[:,0]>X[-1]]])
    sl=np.concatenate([[0],np.cumsum(np.hypot(*np.diff(Q,axis=0).T))]); t=np.linspace(0,sl[-1],400)
    R=np.stack([np.interp(t,sl,Q[:,0]),np.interp(t,sl,Q[:,1])],1)
    R[1:-1,0]=gaussian_filter1d(R[:,0],6)[1:-1]; R[1:-1,1]=gaussian_filter1d(R[:,1],6)[1:-1]
    sl=np.concatenate([[0],np.cumsum(np.hypot(*np.diff(R,axis=0).T))]); t=np.linspace(0,sl[-1],25)
    return np.stack([np.interp(t,sl,R[:,0]),np.interp(t,sl,R[:,1])],1)
up=splice(a['up'],U); lo=splice(a['lo'],L)
b=dict(a); b['xm']=round(xm/mm,5); b['zm']=round(zm/mm,5); b['up']=np.round(up/mm,5).tolist(); b['lo']=np.round(lo/mm,5).tolist()
# top and bot at 21 places from the new corner line
xl,zl=a['xl']*mm,a['zl']*mm; top=[];bot=[]
for u in np.linspace(-1,1,21):
    x=xm+(u+1)/2*(xl-xm); line=zm+(zl-zm)*(u+1)/2
    top.append(max(0,np.interp(x,up[:,0],up[:,1])-line)); bot.append(max(0,line-np.interp(x,lo[:,0],lo[:,1])))
top[0]=top[-1]=bot[0]=bot[-1]=0
b['top']=[round(v/mm,5) for v in top]; b['bot']=[round(v/mm,5) for v in bot]
b['note']=a['note']+" Inner corner re-cut (canthus.py, retopo stage 5c, 2026-12-08): from 6 mm inside the globe's centre to the corner the outline is the skin's own lid margins (the steepest drop into the opening, more than 1 mm over 0.5 mm), measured on the re-cut head, eased onto the line above between 6.0 and 4.5 mm."
json.dump(b,open(out,'w'))
print('corner: %.2f mm from the globe centre (was %.2f), %.2f up (was %.2f); width %.1f mm'%(xm,a['xm']*mm,zm,a['zm']*mm,xl-xm))
print('upper first pts',np.round(up[:4]-up[0],2).tolist()); print('lower first pts',np.round(lo[:4]-lo[0],2).tolist())
