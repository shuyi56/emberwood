import numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HH=8.6; zSn=0.31876
def grid(f):
    P=np.array(json.load(open(f))['P']).reshape(-1,3)[:253*300]
    S=np.stack([P[:,0]*219/HH,(P[:,1]/HH-zSn)*219,P[:,2]*219/HH-82],1); return S.reshape(253,300,3)
G={'new face (= the sculpt)':grid('/tmp/wf/rt/geoF.json'),'with cheekbones':grid('/tmp/wf/rt/geoG.json'),'old Warden':grid('/tmp/wf/rt/geo_old.json')}
col={'new face (= the sculpt)':'tab:red','with cheekbones':'tab:blue','old Warden':'tab:green'}
fig,ax=plt.subplots(1,3,figsize=(18,8)); res={}
for k,S in G.items():
    z=S[:,0,1]; side=S[:,:,0]>0
    # 1) 34 deg oblique outline (the angle the malar eminence reads best at)
    a=np.radians(34); u=np.where(side&(S[:,:,2]>-90),S[:,:,0]*np.cos(a)+S[:,:,2]*np.sin(a),-1e9).max(1)
    m=(z>-60)&(z<50); zz=z[m]; uu=u[m]; ax[0].plot(uu,zz,color=col[k],label=k)
    # chord from the cheekbone height (z 20..40 max) to the jaw (z -35): how far the outline bulges past it (+) or sinks in (-)
    def at(q): return np.interp(q,zz[::-1],uu[::-1]) if zz[0]>zz[-1] else np.interp(q,zz,uu)
    zt=np.arange(-35,41,1.0); ut=at(zt); iz=np.argmax(np.where(zt>10,ut,-1e9)); zm=zt[iz]
    sel=(zt<=zm); ch=ut[0]+(ut[iz]-ut[0])*(zt[sel]-zt[0])/(zm-zt[0]); dev=ut[sel]-ch
    res[k]=dict(oblique_peak_z=float(zm),oblique_bulge_mm=round(float(dev.max()),1),oblique_hollow_mm=round(float(-dev.min()),1),bulge_z=float(zt[sel][dev.argmax()]))
    # 2) vertical cut straight down from the outer eye corner (x=44 mm): forward projection by height
    def y44(r):
        q=side[r]&(S[r,:,2]>-90)
        if not q.any(): return np.nan
        return S[r,q,2][np.argmin(abs(S[r,q,0]-44))]
    yv=np.array([y44(r) for r in range(253)])
    m2=(z>-45)&(z<40); ax[1].plot(yv[m2],z[m2],color=col[k])
    zt2=np.arange(-40,36,1.0); yt=np.interp(zt2,z[::-1],yv[::-1]) if z[0]>z[-1] else np.interp(zt2,z,yv)
    i2=np.argmax(np.where(zt2>5,yt,-1e9)); zm2=zt2[i2]; s2=zt2<=zm2; ch2=yt[0]+(yt[i2]-yt[0])*(zt2[s2]-zt2[0])/(zm2-zt2[0]); d2=yt[s2]-ch2
    res[k].update(cut44_malar_z=float(zm2),cut44_bulge_mm=round(float(d2.max()),1),cut44_hollow_mm=round(float(-d2.min()),1),cut44_bulge_z=float(zt2[s2][d2.argmax()]))
    # 3) front half-outline
    w=np.where(side&(S[:,:,2]>-80),S[:,:,0],-1e9).max(1); ax[2].plot(w[m],zz,color=col[k])
    res[k]['w_z30']=round(2*float(np.interp(30,z[::-1],w[::-1]) if z[0]>z[-1] else np.interp(30,z,w)),1)
ax[0].set_title('34° oblique: near cheek outline'); ax[1].set_title('vertical cut under the outer eye corner (x=44 mm): forward depth'); ax[2].set_title('front half-outline')
ax[0].legend(); [a.grid(alpha=.3) for a in ax]; plt.tight_layout(); plt.savefig('/tmp/wf/ck/ogee2.png',dpi=70)
for k,v in res.items(): print(k,v)
json.dump(res,open('/tmp/wf/ck/ogee2.json','w'),indent=1)
