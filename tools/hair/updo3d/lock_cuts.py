import numpy as np, glob, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=sys.argv[1]
f=sorted(glob.glob(D+'/cache/eval-locks-*.npz'),key=lambda x:__import__('os').path.getmtime(x))[-1]; d=np.load(f); P=d['P']*1000; off=d['off']
H=[P[off[i]:off[i+1]] for i in range(len(off)-1)]
G=np.load(D+'/guides.npz'); S=G['head_v']*1000
sd=np.array([np.sign(p[-1,0]) for p in H]); ln=np.array([np.linalg.norm(np.diff(p,axis=0),axis=1).sum() for p in H])
tip=np.array([p[-1] for p in H]); print('tips x',np.percentile(tip[:,0],[0,1,50,99,100]).round(),'z',np.percentile(tip[:,2],[0,1,50,99,100]).round(),'len',np.percentile(ln,[0,10,50,90,100]).round())
for s in (-1,1):
    a=[]
    for p,ss in zip(H,sd):
        if ss!=s: continue
        q=p[p[:,2]<135]
        if len(q)>5:
            ch=q[-1]-q[0]; cn=np.linalg.norm(ch)
            if cn>20: a.append((np.degrees(np.arctan2(ch[0],-ch[2])), np.max(np.linalg.norm(np.cross(q-q[0],ch/cn),axis=1))/cn))
    a=np.array(a); print('side',s,'n',(sd==s).sum(),'len pct',np.percentile(ln[sd==s],[10,50,90]).round(),'dir sd %.1f'%a[:,0].std(),'bow %.3f'%np.median(a[:,1]))
from scipy.spatial import cKDTree
t=cKDTree(S); c=S[S[:,2]>100].mean(0)
dd,ii=t.query(P); inside=(np.linalg.norm(P-c,axis=1)<np.linalg.norm(S[ii]-c,axis=1)-1.0)&(P[:,2]>40)
print('points inside skin by >1mm: %d of %d'%(inside.sum(),len(P)))
fig,ax=plt.subplots(1,6,figsize=(26,6))
for j,z in enumerate((150,125,100)):
    a=ax[j]; m=np.abs(S[:,2]-z)<1; a.scatter(S[m,0],S[m,1],s=1,c='0.7')
    pts=[]
    for p in H:
        k=np.where(np.diff(np.sign(p[:,2]-z)))[0]
        if len(k): pts.append(p[k[0],:2])
    pts=np.array(pts); a.scatter(pts[:,0],pts[:,1],s=2,c='k'); a.set_aspect('equal'); a.set_xlim(-95,95); a.set_ylim(-105,10); a.set_title('cut z %d'%z)
for k,s in enumerate((-1,1)):
    a=ax[3+k]
    for p,ss in list(zip(H,sd))[::4]:
        if ss==s: a.plot(p[:,0],p[:,2],lw=.3,c='k')
    a.set_aspect('equal'); a.set_title('front, every 4th hair')
a=ax[5]
for g in G['lock_guides']*1000: a.plot(g[:,0],g[:,2],lw=.8)
a.set_aspect('equal'); a.set_title('guides, front')
plt.tight_layout(); plt.savefig(sys.argv[2],dpi=60)
