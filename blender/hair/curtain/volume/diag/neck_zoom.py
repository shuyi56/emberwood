import numpy as np,sys,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fs=sys.argv[1:-1]; out=sys.argv[-1]; X=(-110,45); Z=(-125,-60)
fig,ax=plt.subplots(len(fs),1,figsize=(14,6*len(fs)))
for a,f in zip(np.atleast_1d(ax),fs):
    d=np.load(f,allow_pickle=True); G=d['guides']*1e3; L=d['depth_layer']
    for lay,col,lw in [(2,'#999',0.5),(1,'#777',0.5),(0,None,0.7)]:
        for i in np.where(L==lay)[0]:
            q=G[i][np.isfinite(G[i][:,0])]
            if len(q)<3 or q[:,1].min()>20: continue
            m=(q[:,0]>X[0]-5)&(q[:,0]<X[1]+5)&(q[:,2]>Z[0]-5)&(q[:,2]<Z[1]+5)
            if m.sum()<2: continue
            a.plot(q[:,0],q[:,2],color=col or plt.cm.viridis((d['roots'][i,0]*1e3+100)/200),lw=lw)
    a.set_xlim(*X); a.set_ylim(*Z); a.set_aspect('equal'); a.set_title(f); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(out,dpi=80)
