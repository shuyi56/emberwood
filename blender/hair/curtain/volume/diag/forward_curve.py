import numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
vers=[('v38','/tmp/w/v38cr.npz'),('v39a','/tmp/w/v39r.npz'),('v39','/tmp/w/v39br.npz')]
def rs(g,st=1.0):
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(g,axis=0),axis=1))];t=np.arange(0,s[-1],st);return np.array([np.interp(t,s,g[:,k]) for k in range(3)]).T
fig,ax=plt.subplots(3,4,figsize=(24,17)); out={}
for r,(nm,f) in enumerate(vers):
    d=np.load(f,allow_pickle=True);G=d['guides']*1000;sec=d['section'];R=d['roots']*1000;n=len(G)//3
    H=d['head_v']*1000; t=cKDTree(H)
    idx=[i for i in np.where(sec[:n]==0)[0] if R[i,0]>0]
    dome=[];turn20=[];rmin=[];sfirst=[];leave=[]
    for c,(x0,x1) in enumerate(((0,12),(12,25),(25,45))):
        a=ax[r,c]; sl=H[(H[:,0]>x0)&(H[:,0]<x1)]; a.scatter(sl[:,1],sl[:,2],s=0.3,c='0.7')
        for i in idx:
            if not (x0<=R[i,0]<x1): continue
            g=G[i][~np.isnan(G[i][:,0])]; a.plot(g[:,1],g[:,2],lw=0.6,c='b')
        a.set_xlim(-160,-20);a.set_ylim(90,250);a.set_aspect('equal');a.set_title('%s bangs, roots x %d..%d mm (side cut)'%(nm,x0,x1))
    a=ax[r,3]
    for i in idx:
        g=rs(G[i][~np.isnan(G[i][:,0])])
        if len(g)<30: continue
        v=np.diff(g,axis=0); v/=np.linalg.norm(v,axis=1)[:,None]
        k=np.degrees(np.arccos(np.clip((v[:-1]*v[1:]).sum(1),-1,1)))   # deg per mm
        a.plot(np.arange(len(k)),np.convolve(k,np.ones(5)/5,'same'),lw=0.3,c='k',alpha=0.4)
        dd=t.query(g)[0]; dome.append(dd.max()); turn20.append(k[:20].sum()); 
        kk=np.convolve(k,np.ones(5)/5,'same'); rmin.append(np.degrees(1)/max(kk.max(),1e-6)); sfirst.append(int(np.argmax(kk)))
        # where it leaves the skin (first mm > 6 mm off)
        lv=np.where(dd>6)[0]; leave.append(int(lv[0]) if len(lv) else -1)
    a.set_xlim(0,140);a.set_ylim(0,6);a.set_xlabel('mm from root');a.set_ylabel('turn deg/mm (5 mm mean)');a.set_title('%s bang curvature along the strand'%nm)
    out[nm]=dict(max_standoff_mm_p50_p90=np.percentile(dome,[50,90]).round(1).tolist(),turn_first_20mm_deg_p50=float(np.median(turn20).round()),
                 tightest_radius_mm_p10_p50=np.percentile(rmin,[10,50]).round(0).tolist(),tightest_at_mm_from_root_p50=float(np.median(sfirst)),
                 leaves_skin_at_mm_p50=float(np.median(leave)))
plt.tight_layout(); plt.savefig('/mnt/project-files/hair-rebuild/curtain-bangs/foundations-v/diag-v39-forward-curve.png',dpi=60)
print(json.dumps(out,indent=1))
