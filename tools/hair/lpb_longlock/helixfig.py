import sys,json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/home/user/emberwood/tools/hair'); import low_pony_bangs as B
MM=B.MM; V,_=B.load_skin(-0.5); V=V/MM
reg=json.load(open('r40d/regrow.json'))['locks']
fig,ax=plt.subplots(1,4,figsize=(20,6.5),dpi=90)
views=[('front',0),('side (left)',90),('3/4',45),('top',None)]
for A,(nm,yaw) in zip(ax,views):
    for f,c in [('r52/lines.npz','#bbbbbb'),('r53/lines.npz','#9467bd')]:
        Z=np.load(f); st=np.r_[0,np.cumsum(Z['n'])]; X=Z['P']/MM
        for i in reg:
            L=X[st[i]:st[i+1]]; L=L[L[:,2]<120]
            if len(L)<2: continue
            if yaw is None: u,v=L[:,0],-L[:,1]
            else:
                t=np.radians(yaw); u=L[:,0]*np.cos(t)-L[:,1]*np.sin(t); v=L[:,2]
                if yaw==90: u=-L[:,1]
            A.plot(u,v,color=c,lw=1.2 if c!='#bbbbbb' else 0.8)
    if yaw is None:
        m=V[:,2]>40; A.scatter(V[m,0][::4],-V[m,1][::4],s=0.05,c='#dddddd')
    else:
        t=np.radians(yaw); uu=V[:,0]*np.cos(t)-V[:,1]*np.sin(t) if yaw!=90 else -V[:,1]
        A.scatter(uu[::4],V[::4,2],s=0.05,c='#dddddd'); A.set_ylim(-70,130)
    A.set_aspect('equal'); A.set_title(nm+'  (grey r52, purple r53 helix)')
fig.tight_layout(); fig.savefig('helix53.png')
