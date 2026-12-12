import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys
d=np.load(sys.argv[1]); G=d['guides']; S=d['side']; V=d['head_v']*1000
fig,ax=plt.subplots(1,6,figsize=(24,4.5))
for k,z in enumerate([200,186,165,140,115]):
    a=ax[k]; m=np.abs(V[:,2]-z)<1.2; a.plot(V[m,0],V[m,1],',',c='0.6')
    for i in range(len(G)):
        g=G[i][np.isfinite(G[i][:,0])]*1000; j=np.where(np.diff(np.sign(g[:,2]-z))!=0)[0]
        for jj in j: a.plot(g[jj,0],g[jj,1],'o',ms=3,c='C3' if S[i]>0 else 'C0')
    a.set_title(f'section z={z} mm'); a.set_aspect('equal'); a.set_ylim(-110,-20); a.set_xlim(-130,130)
a=ax[5]
for x0 in (8,20,32):
    m=np.abs(V[:,0]-x0)<1.0; a.plot(V[m,1],V[m,2],',',c='0.6')
for i in np.where(S>0)[0]:
    g=G[i][np.isfinite(G[i][:,0])]*1000; a.plot(g[:,1],g[:,2],lw=.6,c='C3')
a.set_title('side profile, her left (sd +1)'); a.set_aspect('equal'); a.set_xlim(-140,0)
plt.tight_layout(); plt.savefig(sys.argv[2],dpi=70)
