import numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HH=8.6; zSn=0.31876
def creator(f):
    P=np.array(json.load(open(f))['P']).reshape(-1,3); return np.stack([P[:,0]*219/HH,(P[:,1]/HH-zSn)*219,P[:,2]*219/HH-82],1)
def npz(f): V=np.load(f)['V']; return V   # x, z, y
M={'sculpt as given':npz('/tmp/wf/ff/s0.npz'),'new clay (v9)':npz('/tmp/wf/ff/v9.npz'),
   'creator, new':creator('/tmp/wf/rt/geoF.json'),'creator, old Warden':creator('/tmp/wf/rt/geo_old.json')}
C={'sculpt as given':'k','new clay (v9)':'tab:blue','creator, new':'tab:red','creator, old Warden':'tab:green'}
def front_w(V,z,ymin=-80):
    m=(abs(V[:,1]-z)<0.8)&(V[:,2]>ymin)&(V[:,1]>-200); return 2*np.abs(V[m,0]).max() if m.any() else np.nan
R={}
zs=np.arange(-62,56,2.0)
fig,ax=plt.subplots(2,3,figsize=(18,12))
for k,V in M.items():
    w=np.array([front_w(V,z) for z in zs]); R[k]={'outline':dict(zip(zs.tolist(),np.round(w,1).tolist()))}
    ax[0,0].plot(w/2,zs,C[k],label=k); ax[0,0].plot(-w/2,zs,C[k])
    # horizontal sections
    for j,(z,a) in enumerate([(35,ax[0,1]),(12,ax[0,2]),(-10,ax[1,0])]):
        m=(abs(V[:,1]-z)<0.5)&(V[:,0]>0)&(V[:,2]>-110); a.plot(V[m,0],V[m,2],'.',ms=1,color=C[k]); a.set_title(f'horizontal cut z={z} mm (right half)'); a.set_aspect('equal')
    # sagittal (vertical) cut through the cheek at x=40 and x=50
    for x0,a in [(40,ax[1,1]),(50,ax[1,2])]:
        m=(abs(V[:,0]-x0)<0.5)&(V[:,2]>-100)&(V[:,1]>-70)&(V[:,1]<60); a.plot(V[m,2],V[m,1],'.',ms=1,color=C[k]); a.set_title(f'vertical cut x={x0} mm (y forward)'); a.set_aspect('equal')
ax[0,0].set_title('front outline (half widths, ears off by y>-80)'); ax[0,0].legend(); ax[0,0].set_aspect('equal')
for a in ax.ravel(): a.grid(alpha=.3)
plt.tight_layout(); plt.savefig('/tmp/wf/ck/cuts.png',dpi=70)
# numbers
for k,V in M.items():
    o=R[k]['outline']; zz=np.array(list(o.keys())); w=np.array(list(o.values()))
    up=(zz>15)&(zz<50); izy=np.nanargmax(np.where(up,w,-1)); zy=w[izy]; zzy=zz[izy]
    go=o.get(-30.0); 
    # bulge of outline between zygion and gonion level (-30): max outward deviation from the straight chord
    sel=(zz<=zzy)&(zz>=-30); t=(zz[sel]-(-30))/(zzy+30); chord=go+(zy-go)*t; dev=(w[sel]-chord)/2
    R[k].update(zy=zy,z_zy=float(zzy),w_m30=go,ratio=round(go/zy,3),bulge_mm=round(float(dev.max()),1),bulge_z=float(zz[sel][dev.argmax()]))
    print(k,{q:R[k][q] for q in ['zy','z_zy','w_m30','ratio','bulge_mm','bulge_z']})
json.dump(R,open('/tmp/wf/ck/cheek.json','w'),indent=1)
