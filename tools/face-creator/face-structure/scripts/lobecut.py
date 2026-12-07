# lobe sections: python3 lobecut.py OUT.png mesh1 mesh2 ...
import sys,numpy as np; sys.path.insert(0,'/tmp/wf/ff/diag'); from cuts import cut
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ms=sys.argv[2:]; ys=(-84,-88,-92,-97); zs=(4,9,14,20)
fig,ax=plt.subplots(len(ms),8,figsize=(32,4.4*len(ms)),squeeze=False)
for r,mf in enumerate(ms):
    d=np.load(mf); V,F=d['V'],d['F']
    for c,y in enumerate(ys):
        S=cut(V,F,2,y,lambda C:(C[:,0]>40)&(C[:,1]>-20)&(C[:,1]<50)); a=ax[r,c]
        for s in S: a.plot(s[:,0],s[:,1],'k',lw=1)
        a.set_aspect('equal'); a.set_xlim(55,100); a.set_ylim(-12,34); a.grid(alpha=.3); a.set_title('%s  seen from the front, cut at depth %d'%(mf.split('/')[-1][:-4],y),fontsize=8)
    for c,z in enumerate(zs):
        S=cut(V,F,1,z,lambda C:(C[:,0]>40)&(C[:,2]>-130)&(C[:,2]<-60)); a=ax[r,4+c]
        for s in S: a.plot(s[:,2],s[:,0],'k',lw=1)
        a.set_aspect('equal'); a.set_xlim(-120,-70); a.set_ylim(55,100); a.grid(alpha=.3); a.set_title('seen from above, cut at height %d (face to the right)'%z,fontsize=8)
plt.tight_layout(); plt.savefig(sys.argv[1],dpi=60)
