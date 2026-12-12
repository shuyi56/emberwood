import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys
E=np.load(sys.argv[2]); d=np.load(sys.argv[1],allow_pickle=True)  # GUIDES.npz EVAL.npz (from export_eval.py); G=d['guides']
def curves(name):
    P=E[name+'__P']; off=E[name+'__off']; return [P[off[i]:off[i+1]] for i in range(len(off)-1)]
R=[]
for nm in ('layers_her_left','layers_her_right'): R+=curves(nm)
print('render curves',len(R))
def front_chest(q):
    j=np.where(q[:,2]<-0.05)[0]
    return len(j) and q[j[0],1]<0.02 and q[-1,2]<-0.085
gl=[g[np.isfinite(g[:,0])] for g in G]
GF=[q for q in gl if len(q)>4 and front_chest(q)]
rng=np.random.default_rng(0); RF=[q for q in R if len(q)>4 and front_chest(q)]
print('front chest guides',len(GF),'render hairs',len(RF))
gt=np.array([q[-1] for q in GF])*1e3; rt=np.array([q[-1] for q in RF])*1e3
fig,ax=plt.subplots(1,2,figsize=(18,7))
ax[0].scatter(gt[:,0],gt[:,2],s=4,c='k'); ax[0].set_title('guide tips (front view, mm)')
ax[1].scatter(rt[:,0],rt[:,2],s=0.3,c='r',alpha=.3); ax[1].set_title('rendered hair tips (front view, mm)')
for a in ax: a.set_xlim(-160,160); a.set_ylim(-260,-60); a.set_aspect('equal'); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig('tips.png',dpi=60)
# tip landing: share of tips within the neck/centre zone |x|<40, z>-125
for nm,t in (('guides',gt),('render',rt)):
    print(nm,'tips |x|<40 & z>-125: %.1f%%'%(100*((abs(t[:,0])<40)&(t[:,2]>-125)).mean()),' median tip z %.0f'%np.median(t[:,2]),' median |x| %.0f'%np.median(abs(t[:,0])))
np.save('rt.npy',rt); np.save('gt.npy',gt)
