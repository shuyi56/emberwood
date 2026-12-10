import numpy as np, sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sets=[a.split('=') for a in sys.argv[1:-1]]
fig,ax=plt.subplots(len(sets),3,figsize=(21,7*len(sets)))
for r,(nm,f) in enumerate(sets):
    d=np.load(f); G=d['guides']*1000; V=d['head_v']*1000; rows=[]; face=0
    for a,(i,j,t) in zip(ax[r],[(1,2,'side (face to the left)'),(0,1,'top (face down)'),(0,2,'front')]):
        a.scatter(V[::15,i],V[::15,j],s=0.2,c='0.75')
        for g in G[::2]:
            g=g[np.isfinite(g).all(1)]
            if g[0,1]<-30 and g[0,2]>190 and abs(g[0,0])<40:
                a.plot(g[:140,i],g[:140,j],lw=0.6,c='C0'); a.plot(g[0,i],g[0,j],'k.',ms=2)
        a.set_aspect('equal'); a.set_title(f'{nm}: front-top roots, {t}')
    ax[r][0].set_ylim(110,275); ax[r][0].set_xlim(-135,60); ax[r][2].set_ylim(110,275)
    for g in G:
        g=g[np.isfinite(g).all(1)]
        if g[0,1]<-30 and g[0,2]>190 and abs(g[0,0])<40 and len(g)>90:
            hd=[]
            for a_,b_ in ((0,10),(10,30),(30,60),(60,90)):
                t=g[b_]-g[a_]; hd.append(np.degrees(np.arctan2(-t[1],abs(t[0]))))
            rows.append(hd+[g[0,1]-g[:90,1].min()])
        m=(np.abs(g[:,0])<38)&(g[:,1]<-75)&(g[:,2]>60)&(g[:,2]<165)
        face+=int(m.sum()>3)
    o=np.array(rows); print(nm,'plan heading (+ forward) 0-10,10-30,30-60,60-90 mm:',np.round(np.median(o[:,:4],0)),' forward reach mm p50:',round(float(np.median(o[:,4])),1),' guides across the face:',face)
plt.tight_layout(); plt.savefig(sys.argv[-1],dpi=55)
