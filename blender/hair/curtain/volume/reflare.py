"""Front view, side strands: after the arch turns down, any turn back outward above the chin is a re-flare (a bend
between arch and descent). Reports per guide the outward re-turn in degrees above the chin, and the median lean."""
import numpy as np, sys, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
CHIN=8.0; res={}
fig,ax=plt.subplots(1,len(sys.argv)-2,figsize=(7*(len(sys.argv)-2),8)); ax=np.atleast_1d(ax)
for a_,arg in zip(ax,sys.argv[1:-1]):
    nm,f=arg.split('='); G=np.load(f)['guides']*1000; re=[]
    for g in G:
        g=g[np.isfinite(g).all(1)]
        if abs(g[0,0])<35: continue
        sx=np.sign(g[0,0]); x=g[:,0]*sx; z=g[:,2]
        d=np.c_[np.diff(x),np.diff(z)]; ln=np.linalg.norm(d,axis=1); ok=ln>0.3; d=d[ok]
        th=np.degrees(np.arctan2(d[:,0],-d[:,1]))         # lean outward from straight down
        th=np.convolve(th,np.ones(5)/5,'valid'); zz=z[1:][ok][2:-2]
        down=np.where((zz<z[0]-20))[0]
        if len(down)<4: continue
        i0=down[0]; seg=(zz>CHIN)&(np.arange(len(zz))>=i0)
        dt=np.diff(th); dt=dt[seg[1:]]
        # running min: any rise of lean after it had fallen is a re-flare
        t=th[seg]; rf=float(np.max(t-np.minimum.accumulate(t))) if len(t) else 0.0
        re.append(rf); c='r' if rf>8 else '0.6'
        a_.plot(g[:,0],g[:,2],lw=0.4 if rf<=8 else 0.7,c=c)
    re=np.array(re); res[nm]={'side_guides':len(re),'reflare_gt8deg':int((re>8).sum()),'reflare_median':round(float(np.median(re)),1),'reflare_p90':round(float(np.percentile(re,90)),1)}
    a_.set_aspect('equal'); a_.set_ylim(-280,260); a_.axhline(CHIN,c='b',lw=0.5); a_.set_title(f'{nm}: red = turns back out by >8° above chin')
print(json.dumps(res)); plt.tight_layout(); plt.savefig(sys.argv[-1],dpi=55)
