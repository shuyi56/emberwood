import numpy as np, sys, json
from PIL import Image
from scipy.ndimage import gaussian_filter, sobel
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
PH='/mnt/project-files/hair-rebuild/curtain-bangs/ref/curtain.jpg'
S_MM=0.56; X0, YCH = 360.0, 657.0          # photo: mm per px, chin (ref-curtain.measure.json)
im=np.asarray(Image.open(PH).convert('L'),float)
gx=sobel(im,1); gy=sobel(im,0); s=6
J11=gaussian_filter(gx*gx,s); J22=gaussian_filter(gy*gy,s); J12=gaussian_filter(gx*gy,s)
th=0.5*np.arctan2(2*J12,J11-J22)+np.pi/2; coh=np.sqrt((J11-J22)**2+4*J12**2)/(J11+J22+1e-9)
dx,dy=np.cos(th),np.sin(th); flip=dy<0; dx[flip]*=-1; dy[flip]*=-1          # point down the image
H,W=im.shape; py,px=np.mgrid[0:H,0:W]
side=np.sign(px-X0); outdeg=np.degrees(np.arctan2(dx*side,dy))              # + = going down and OUTWARD from the midline
xmm=(px-X0)*S_MM; zmm=(YCH-py)*S_MM
hair=(im<200)&(coh>0.3)
# keep hair outside the face oval (|x| > 65 mm above the chin) and below the temple (z < 150)
face=(np.abs(xmm)<65)&(zmm>-10)&(zmm<150)
P=hair&~face&(zmm<150)
def ours(f):
    d=np.load(f); G=d['guides']*1000; A=[];X=[];Z=[]
    for g in G:
        g=g[np.isfinite(g).all(1)]
        if len(g)<3: continue
        seg=np.diff(g,axis=0); mid=0.5*(g[1:]+g[:-1])
        k=(mid[:,2]<150)&(mid[:,1]<40)          # front half of the head: what the front photo sees
        k&=~((np.abs(mid[:,0])<65)&(mid[:,2]>-10))
        sd=np.sign(mid[:,0]); a=np.degrees(np.arctan2(seg[:,0]*sd,-seg[:,2]))
        dn=-seg[:,2]>0.2*np.linalg.norm(seg,axis=1)
        k&=dn
        A.append(a[k]);X.append(mid[k,0]);Z.append(mid[k,2])
    return np.concatenate(A),np.concatenate(X),np.concatenate(Z)
bands=[(150,100),(100,50),(50,0),(0,-50),(-50,-100),(-100,-150),(-150,-200),(-200,-260)]
res={}
pa,pz=outdeg[P],zmm[P]
res['photo']=[round(float(np.median(pa[(pz<=a)&(pz>b)])),1) if ((pz<=a)&(pz>b)).sum()>50 else None for a,b in bands]
sets=[a.split('=') for a in sys.argv[1:-1]]
O={}
for nm,f in sets:
    a,x,z=ours(f); O[nm]=(a,x,z)
    res[nm]=[round(float(np.median(a[(z<=hi)&(z>lo)])),1) if ((z<=hi)&(z>lo)).sum()>30 else None for hi,lo in bands]
res['bands_mm_above_chin']=bands
print(json.dumps(res))
# sheet: angle maps on a common x-z grid
xb=np.arange(-200,201,10); zb=np.arange(-260,151,10)
def grid(a,x,z):
    M=np.full((len(zb)-1,len(xb)-1),np.nan)
    ix=np.digitize(x,xb)-1; iz=np.digitize(z,zb)-1; ok=(ix>=0)&(ix<len(xb)-1)&(iz>=0)&(iz<len(zb)-1)
    for i,j,v in zip(iz[ok],ix[ok],a[ok]): pass
    S=np.zeros_like(M); C=np.zeros_like(M)
    np.add.at(S,(iz[ok],ix[ok]),a[ok]); np.add.at(C,(iz[ok],ix[ok]),1)
    M=np.where(C>3,S/np.maximum(C,1),np.nan); return M
n=1+len(sets)
fig,ax=plt.subplots(1,n+1,figsize=(7*(n+1),9))
Mp=grid(pa,xmm[P],pz)
for a_,(nm,M) in zip(ax,[('photo (curtain.jpg)',Mp)]+[(k,grid(*O[k])) for k,_ in sets]):
    im_=a_.imshow(M,origin='lower',extent=[xb[0],xb[-1],zb[0],zb[-1]],cmap='RdBu_r',vmin=-60,vmax=60)
    a_.set_title(f'{nm}: strand angle from vertical\n(red = down and OUT, blue = down and IN), below the temple'); a_.set_aspect('equal')
    a_.axhline(0,c='k',lw=0.5); a_.text(-195,3,'chin',fontsize=8)
plt.colorbar(im_,ax=ax[n-1],fraction=0.03)
a_=ax[n]
a_.plot(res['photo'],[0.5*(a+b) for a,b in bands],'k-o',lw=2,label='photo')
for nm,_ in sets: a_.plot(res[nm],[0.5*(a+b) for a,b in bands],'-o',label=nm)
a_.axvline(0,c='0.6',lw=0.8); a_.set_xlabel('median angle from vertical, deg (+ out, - in)'); a_.set_ylabel('height above chin, mm'); a_.legend(); a_.set_title('the field by height: photo vs ours')
plt.tight_layout(); plt.savefig(sys.argv[-1],dpi=55)
