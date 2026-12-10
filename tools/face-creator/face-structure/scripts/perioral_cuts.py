import numpy as np, matplotlib, sys; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter, gaussian_filter1d as g1
D=dict(np.load(sys.argv[1])); xs,ys=D['xs'],D['ys']; res=0.25; names=sys.argv[3].split(',')
def curv(z):
    zz=gaussian_filter(np.nan_to_num(z,nan=np.nanmean(z)),3)
    return -(np.gradient(np.gradient(zz,res,axis=0),res,axis=0)+np.gradient(np.gradient(zz,res,axis=1),res,axis=1))
L=np.array([-np.sin(np.radians(25))*np.cos(np.radians(40)),np.sin(np.radians(40)),np.cos(np.radians(40))]); L/=np.linalg.norm(L)
def shade(z):
    gy,gx=np.gradient(z,res); n=np.dstack([-gx,-gy,np.ones_like(z)]); n/=np.linalg.norm(n,axis=2,keepdims=True); return np.clip(n@L,0,1)
H=[68,62,56,50,45,40,35]; ext=[xs[0],xs[-1],ys[0],ys[-1]]
fig=plt.figure(figsize=(6*len(names)+12,22)); g=fig.add_gridspec(3,max(len(names)*2,len(H)))
for k,n in enumerate(names):
    a=fig.add_subplot(g[0,2*k]); a.imshow(shade(D[n]),origin='lower',extent=ext,cmap='gray',vmin=.3,vmax=1); a.set_title(n+': shading, key light upper left'); a.set_ylim(15,100)
    a=fig.add_subplot(g[0,2*k+1]); a.imshow(curv(D[n]),origin='lower',extent=ext,cmap='RdBu',vmin=-.12,vmax=.12); a.set_title(n+': bend, blue = hollow'); a.set_ylim(15,100)
rows=[]
for k,y in enumerate(H):
    r=int(round((y-ys[0])/res)); p=xs>=0
    a1=fig.add_subplot(g[1,k]); a2=fig.add_subplot(g[2,k])
    for j,n in enumerate(names):
        zr=D[n][r][p]; zl=D[n][r][xs<=0][::-1]; m=min(len(zr),len(zl)); xx=xs[p][:m]
        for zz,ls in ((zr[:m],'-'),(zl[:m],'--')):
            sl=np.degrees(np.arctan(np.gradient(g1(zz,3),res))); a1.plot(xx,sl,ls,color='C%d'%j,label=n if ls=='-' else None)
            cv=np.gradient(np.gradient(g1(zz,6),res),res); a2.plot(xx,cv,ls,color='C%d'%j)
        cvr=np.gradient(np.gradient(g1(zr[:m],6),res),res); mm=(xx>26)&(xx<44)
        rows.append((n,y,round(float(np.nanmax(cvr[mm])),3)))
    a1.set_xlim(10,48); a2.set_xlim(10,48); a2.set_ylim(-.08,.08); a1.grid(alpha=.3); a2.grid(alpha=.3); a1.set_title('y=%d slope (deg)'%y); a2.set_title("z'' (>0 hollow)")
fig.axes[len(names)*2].legend()
plt.tight_layout(); plt.savefig(sys.argv[2],dpi=40)
for n in names: print(n,'worst hollow (z\'\' max, x 26-44) by height', [(y,c) for nn,y,c in rows if nn==n])
