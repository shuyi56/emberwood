"""Fan check (top view): each strand's azimuth at the root (about the apex) vs. its azimuth at the hem/tip and at
leave+60 mm (about the body axis). A radial fan keeps them equal (ratio 1); hair that collapses to a curtain has ratio < 1."""
import numpy as np, sys, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
res={}; fig,ax=plt.subplots(1,len(sys.argv)-2,figsize=(6*(len(sys.argv)-2),6)); ax=np.atleast_1d(ax)
for a_,arg in zip(ax,sys.argv[1:-1]):
    nm,f=arg.split('='); G=np.load(f)['guides']*1000
    ap=np.array([0,-20.0]); r=[];m=[];t=[]
    for g in G:
        g=g[np.isfinite(g).all(1)]
        if len(g)<5: continue
        r.append(np.arctan2(g[0,0]-ap[0],-(g[0,1]-ap[1])))
        i=np.argmin(abs(g[:,2]-(g[0,2]-120))); m.append(np.arctan2(g[i,0],-g[i,1]))
        t.append(np.arctan2(g[-1,0],-g[-1,1]))
    r,m,t=map(lambda a:np.degrees(np.unwrap(np.array(a))),(r,m,t))
    k=np.abs(r)<150
    sm=np.polyfit(r[k],m[k],1)[0]; st=np.polyfit(r[k],t[k],1)[0]
    res[nm]={'fan_ratio_120mm_down':round(sm,2),'fan_ratio_tip':round(st,2)}
    a_.scatter(r,m,s=2,label='120 mm below root'); a_.scatter(r,t,s=2,label='tip'); a_.plot([-180,180],[-180,180],'k',lw=0.5)
    a_.set_xlabel('root azimuth about apex (deg, 0 = face)'); a_.set_ylabel('strand azimuth (deg)'); a_.legend(); a_.set_title(nm)
print(json.dumps(res)); plt.tight_layout(); plt.savefig(sys.argv[-1],dpi=60)
