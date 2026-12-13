import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel, binary_opening, map_coordinates
P='/mnt/project-files/hair-rebuild/curtain-bangs/ref/curtain.jpg'
im=np.asarray(Image.open(P).convert('L')).astype(float)
rgb=np.asarray(Image.open(P).convert('RGB')).astype(float)
mx=rgb.max(-1);mn=rgb.min(-1);hair=binary_opening(((mx-mn)/np.maximum(mx,1)>0.22)&(mx<215),iterations=2)
gx=sobel(im,1);gy=sobel(im,0);s=3
Jxx=gaussian_filter(gx*gx,s);Jyy=gaussian_filter(gy*gy,s);Jxy=gaussian_filter(gx*gy,s)
th=0.5*np.arctan2(2*Jxy,Jxx-Jyy)+np.pi/2
vx=np.cos(th);vy=np.sin(th)
def mm2px(x,z): return 360+x/0.55, 657-(z-7.8)/0.55
res=[]
for sd in (-1,1):
  for x0 in np.arange(40,150,6):
    px,py=mm2px(sd*x0,-110)
    if not hair[int(py),int(px)]: continue
    pts=[(px,py)];d=np.array([0.,1.])
    for _ in range(400):
        x,y=pts[-1]
        a=map_coordinates(th,[[y],[x]],order=0)[0]; v=np.array([np.cos(a),np.sin(a)])
        if v@d<0: v=-v
        d=0.7*d+0.3*v; d/=np.linalg.norm(d)
        nx,ny=x+d[0]*1.0,y+d[1]*1.0
        if not(0<=ny<hair.shape[0]-1 and 0<=nx<hair.shape[1]-1) or not hair[int(ny),int(nx)]: break
        pts.append((nx,ny))
    p=np.array(pts)*0.55
    if len(p)<40: continue
    ang=np.degrees(np.arctan2(np.gradient(p[:,0]),np.gradient(p[:,1])))*(-sd)  # + toward centre
    L=len(p)*0.55
    k=int(30/0.55)
    if len(p)>k+5:
        turn=ang[-3]-ang[-k]
        res.append((sd*x0, 7.8-(pts[-1][1]-657)*0.55, L, ang[-k], ang[-3], turn, (30/np.radians(abs(turn))) if abs(turn)>1 else np.inf))
r=np.array(res); np.set_printoptions(suppress=True,linewidth=140)
print('seed x, end z, traced mm, heading 30mm up, heading at end, turn last 30mm, radius mm')
print(np.round(r,0))
print('median turn', np.median(r[:,5]), 'median radius', np.median(r[np.isfinite(r[:,6]),6]))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,1,figsize=(7,7))
ax.imshow(rgb.astype(np.uint8)); ax.set_xlim(60,660); ax.set_ylim(1150,550)
for sd in (-1,1):
  for x0 in np.arange(40,150,6):
    px,py=mm2px(sd*x0,-110)
    if not hair[int(py),int(px)]: continue
    pts=[(px,py)];d=np.array([0.,1.])
    for _ in range(400):
        x,y=pts[-1]; a=map_coordinates(th,[[y],[x]],order=0)[0]; v=np.array([np.cos(a),np.sin(a)])
        if v@d<0: v=-v
        d=0.7*d+0.3*v; d/=np.linalg.norm(d); nx,ny=x+d[0],y+d[1]
        if not(0<=ny<hair.shape[0]-1 and 0<=nx<hair.shape[1]-1) or not hair[int(ny),int(nx)]: break
        pts.append((nx,ny))
    p=np.array(pts); ax.plot(p[:,0],p[:,1],'c-',lw=1); ax.plot(p[-1,0],p[-1,1],'mo',ms=3)
ax.set_title('curtain.jpg: strands traced along the hair (cyan), ends (magenta)\nlast 30 mm turns ~48 deg inward, radius ~35 mm; ends point in and up (100-120 deg)')
ax.axis('off'); plt.tight_layout(); plt.savefig('/mnt/project-files/hair-rebuild/curtain-bangs/foundations-v/diag-crescent-photo.png',dpi=90)
