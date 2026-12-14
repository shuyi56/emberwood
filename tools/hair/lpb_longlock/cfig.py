import os, sys, json, gzip, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'/home/user/emberwood/tools/hair'); import low_pony_bangs as B
MM=B.MM
V,_=B.load_skin(-0.5); H=json.load(gzip.open(B.EAR_HEAD)); E=np.concatenate([np.array(e['p'],float).reshape(-1,3) for e in H['ears']])
g=np.load(sys.argv[1]); out=sys.argv[2]; files=sys.argv[3:]
fig,ax=plt.subplots(2,len(files),figsize=(5.5*len(files),12),dpi=90,squeeze=False)
col={1:'#e08a3c',2:'#e08a3c',4:'#2ca02c',5:'#2ca02c',6:'#9467bd',7:'#9467bd'}
for c,f in enumerate(files):
    Z=np.load(f); X=Z['P']/MM; n=Z['n']; st=np.r_[0,np.cumsum(n)]
    gg=g if len(g)==len(n) else np.load(f.replace('chincut-lines.npz','groups.npy'))
    for r,(a,b) in enumerate([(0,2),(1,2)]):
        A=ax[r,c]; Vm=V/MM; Em=E/MM
        sel=Vm[:,1]<-0 if a==0 else Vm[:,0]>0
        A.scatter(Vm[::3,a]*(1 if a==0 else -1),Vm[::3,2],s=0.05,c='#cccccc'); A.scatter(Em[:,a]*(1 if a==0 else -1),Em[:,2],s=0.1,c='#ff9999')
        HL=json.load(open("r41/pullback.json"))["pulled_back"] if "r41" in f else []; HL=json.load(open(f.rsplit("/",1)[0]+"/locks.json"))["locks"] if os.path.exists(f.rsplit("/",1)[0]+"/locks.json") else json.load(open("r40d/regrow.json"))["locks"] if any(k in f for k in ("r43","r44","r45","r46","r47","r48","r49","r50","r51","r52","r53","r54","r56","r57","r61","r62","r63")) else HL
        for i in sorted(set(np.where(gg>0)[0])|set(HL)):
            L=X[st[i]:st[i+1]]
            if r==1 and L[0,0]<0: continue
            A.plot(L[:,a]*(1 if a==0 else -1),L[:,b],color=('#9467bd' if i in HL else col.get(int(gg[i]),'k')),lw=(1.0 if i in HL else 0.6))
        A.set_aspect('equal'); A.set_ylim(-60,240); A.set_xlim(-120,120)
        A.set_title(f.split('/')[-2]+(' front' if r==0 else ' side (left)'))
fig.tight_layout(); fig.savefig(out)
