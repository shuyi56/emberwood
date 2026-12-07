import numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
def vnorm(V,F):
    n=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); N=np.zeros_like(V)
    for q in range(3): np.add.at(N,F[:,q],n)
    return N/(np.linalg.norm(N,axis=1,keepdims=True)+1e-12)
M={}
for k in ['raw','jaw','taper','ball','round']:
    d=np.load(f'/tmp/wf/ck/o_{k}.npz'); M[k]=(d['V'],vnorm(d['V'],d['F']))
g=json.load(open('/tmp/wf/rt/geoI.json')); P=np.array(g['P']).reshape(-1,3); N=np.array(g['N']).reshape(-1,3)
M['creator now']=(np.stack([P[:,0]*219/8.6,(P[:,1]/8.6-0.31876)*219,P[:,2]*219/8.6-82],1),np.stack([N[:,0],N[:,1],N[:,2]],1))
lab={'raw':'sculpt as given','jaw':'+ jaw-angle narrowing','taper':'+ chin taper 5%','ball':'+ chin ball','round':'+ jaw rounding (last)','creator now':'creator, now'}
col={'raw':'k','jaw':'tab:gray','taper':'tab:blue','ball':'tab:orange','round':'tab:red','creator now':'tab:purple'}
xs=np.arange(0,56,0.5); fig,ax=plt.subplots(1,2,figsize=(16,7)); res={}
for k,(V,Nn) in M.items():
    x,z,y=V[:,0],V[:,1],V[:,2]; nf=Nn[:,2]; nz=Nn[:,1]
    c=(np.abs(nf)<0.12)&(nz<-0.2)&(z<-15)&(z>-75)&(y>-75)&(x>=0)      # the jaw's lower edge as seen from the front: skin turning from facing forward to facing down
    zc=np.array([z[c&(abs(x-q)<0.4)][np.argmax(y[c&(abs(x-q)<0.4)])] if (c&(abs(x-q)<0.4)).any() else np.nan for q in xs])
    ok=~np.isnan(zc); zc=np.interp(xs,xs[ok],zc[ok]); s=gaussian_filter1d(zc,2)
    d1=np.gradient(s,xs); d2=np.gradient(d1,xs); kap=d2/(1+d1**2)**1.5
    ax[0].plot(xs,zc,col[k],label=lab[k]); ax[1].plot(xs,kap,col[k])
    sel=xs<48; res[k]=dict(sign_changes=int(np.sum(np.diff(np.sign(kap[sel]))!=0)),kappa_max=round(float(np.abs(kap[sel]).max()),3),x_at=float(xs[sel][np.abs(kap[sel]).argmax()]),bumpiness=round(float(np.std(zc[sel]-gaussian_filter1d(zc,8)[sel])),2))
ax[0].set_title('Jaw line seen from the front (lower edge of the face against the neck), right half'); ax[0].set_xlabel('x mm'); ax[0].set_ylabel('z mm')
ax[1].set_title('its curvature (1/mm)'); ax[0].legend(fontsize=8); [a.grid(alpha=.3) for a in ax]; ax[1].set_ylim(-0.4,0.4)
plt.tight_layout(); plt.savefig('/mnt/project-files/face-sculpt-study/jaw_diagnosis_sections.png',dpi=62)
for k,v in res.items(): print(lab[k],v)
