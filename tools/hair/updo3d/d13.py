import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=np.load('blr33/guides.npz'); L=d['locks']*1000; S=d['head_v']*1000
H=[p[np.isfinite(p).all(1)&(np.abs(p).sum(1)>0)] for p in L]; H=[p for p in H if len(p)>2]
sd=np.array([np.sign(p[-1,0]) for p in H]); ln=np.array([np.linalg.norm(np.diff(p,axis=0),axis=1).sum() for p in H])
fig,ax=plt.subplots(2,4,figsize=(20,10))
for j,z in enumerate((150,130,110)):
    a=ax[0,j]
    m=np.abs(S[:,2]-z)<1; a.scatter(S[m,0],S[m,1],s=1,c='0.7')
    for s,c in ((-1,'tab:blue'),(1,'tab:red')):
        pts=[]; short=[]
        for p,l,ss in zip(H,ln,sd):
            if ss!=s: continue
            k=np.where(np.diff(np.sign(p[:,2]-z)))[0]
            if len(k): pts.append(p[k[0],[0,1]]); short.append(l<120)
        pts=np.array(pts); short=np.array(short)
        if len(pts): a.scatter(pts[~short,0],pts[~short,1],s=2,c=c); a.scatter(pts[short,0],pts[short,1],s=2,c='orange')
    a.set_title('Horizontal cut z %d mm: blue her right, red her left, orange = hairs under 120 mm'%z,fontsize=8); a.set_aspect('equal'); a.set_xlim(-95,95); a.set_ylim(-100,20)
a=ax[0,3]
for s,c,n in ((-1,'tab:blue','her right'),(1,'tab:red','her left')): a.hist(ln[sd==s],bins=40,alpha=.6,color=c,label=n)
a.set_title('Lock hair length (mm): her left median 71, her right 264'); a.legend()
# front view of lock hairs, sampled
for k,(s,nm) in enumerate(((-1,'her right'),(1,'her left'))):
    a=ax[1,k]; idx=np.where(sd==s)[0][::6]
    for i in idx: p=H[i]; a.plot(p[:,0],p[:,2],lw=.3,c='k' if ln[i]>=120 else 'orange')
    a.set_aspect('equal'); a.set_title('Front view, every 6th lock hair, %s (orange end on the cheek)'%nm,fontsize=8); a.set_ylim(-30,210)
# angle spread
a=ax[1,2]
ang=[]
for p,ss in zip(H,sd):
    q=p[p[:,2]<150]
    if len(q)>8 and np.linalg.norm(q[-1]-q[0])>20: ch=q[-1]-q[0]; ang.append((ss,np.degrees(np.arctan2(ch[0],-ch[2]))))
ang=np.array(ang)
a.hist(ang[ang[:,0]==-1,1]-np.median(ang[ang[:,0]==-1,1]),bins=40,alpha=.6,label='ours, her right: sd 3.7 deg')
a.axvspan(-15.7,15.7,color='g',alpha=.15,label='reference wisps: sd 15.7 deg')
a.set_title('Direction of each hair below the brow, front view'); a.legend()
ax[1,3].axis('off'); ax[1,3].text(0,.5,'Reference (Sketchfab cards in front of the face):\n 18 separate wisps on her right, 9 on her left\n each wisp its own direction: sd 15-16 deg\n each wisp bows 0.14-0.17 of its length\n wisps taper to a point\n\nOurs:\n one centre line per lock, every hair a fixed offset of it\n her right: direction sd 3.7 deg (parallel copies)\n her left: 0-2 gaps across the band, one ribbon\n her left: half the hairs end at the cheekbone (z 107)',fontsize=10,va='center',family='monospace')
plt.tight_layout(); plt.savefig('/mnt/project-files/hair-rebuild/updo-3dref/bangs/d13-b49-lock-diagnosis.png',dpi=70)
