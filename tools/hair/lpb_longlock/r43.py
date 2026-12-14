import sys,numpy as np,json,os
sys.path.insert(0,'/home/user/emberwood/tools/hair'); import low_pony_bangs as B
MM=B.MM; R='/mnt/project-files/hair-rebuild/low-ponytail/'
Z=np.load('r40d/lines.npz'); n=Z['n']; st=np.r_[0,np.cumsum(n)]; P=Z['P'].astype(float)
F=np.load(R+'bangs-r36/release-lines.npz'); sf=np.r_[0,np.cumsum(F['n'])]; XF=F['P'].astype(float)
g38=np.load(R+'bangs-r38/blender/groups.npy'); g=np.load(R+'bangs-r37/blender/groups.npy').copy()
reg=json.load(open('r40d/regrow.json'))['locks']
pur=np.where(np.isin(g38,[6,7]))[0]; rng=np.random.default_rng(B.CHIN_SEED); zc=99.5*MM
lines=[P[st[i]:st[i+1]].copy() for i in range(len(n))]
arc=lambda L: np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))]
# 1. purple cut to the outer layer's line (99.5 mm), groups back to their sections
for i in pur:
    L=lines[i]; s=arc(L)
    if (L[:,2]<zc).any():
        j=int(np.argmax(L[:,2]<zc)); e=max(s[j]-rng.uniform(0,B.CHIN_POINT_MM)*MM,s[3]); lines[i]=L[:max(int(np.searchsorted(s,e)),3)+1]
# 2. the bang curve: median side-view y of the side's full-length fringe locks per height (interpolated from the guides)
zb=np.arange(-0.4,0.25,2*MM)
EAR_TOP,EAR_LOBE=130*MM,70*MM; FRONT,BACK=-33*MM,-5*MM   # MEASURED: fringe back edge at z 110, ear front edge (-3) less 2
GATHER=0.25   # DRAFT: below the lobe the spread closes to a quarter, one lock
G={}
for sd in (-1,1):
    S=[i for i in np.where(np.isin(g,[1,2]))[0] if np.sign(XF[sf[i],0])==sd]
    cy=[]
    for z in zb:
        ys=[]
        for i in S:
            L=XF[sf[i]:sf[i+1]]; j=np.where((L[:-1,2]>=z)&(L[1:,2]<z))[0]
            if len(j): ys.append(L[j[0],1])
        cy.append(np.median(ys) if len(ys)>3 else np.nan)
    cy=np.array(cy); ok=np.isfinite(cy); cy=np.interp(zb,zb[ok],cy[ok])
    from scipy.ndimage import gaussian_filter1d
    cy=gaussian_filter1d(cy,5,mode='nearest')
    Rg=[i for i in reg if np.sign(P[st[i],0])==sd]
    yr=[np.interp(-EAR_TOP,-lines[i][:,2],lines[i][:,1]) for i in Rg]; order=[Rg[k] for k in np.argsort(yr)]
    c_ear=np.interp(110*MM,zb,cy)
    for r,i in enumerate(order):
        L=lines[i].copy(); s=arc(L)
        ty=FRONT+(BACK-FRONT)*(r+0.5)/len(order); off=ty-c_ear
        # spread across the ear's front (EAR_TOP..EAR_LOBE), closing to GATHER below the lobe over 40 mm
        u=np.clip((EAR_LOBE-L[:,2])/(40*MM),0,1); a=1-(1-GATHER)*u*u*(3-2*u)
        tgt=np.interp(L[:,2],zb,cy)+off*a
        k=int(np.argmax(L[:,2]<EAR_TOP)) or len(L)-1
        v=np.clip(s/max(s[k],1e-6),0,1); w=v**3*(v*(6*v-15)+10)
        L[:,1]=L[:,1]+w*(tgt-L[:,1])
        seg=max(float(np.median(np.diff(s))),1e-9)
        D=gaussian_filter1d(L-lines[i],8*MM/seg,axis=0,mode='nearest'); D[0]=0
        Q=lines[i]+D; sq=arc(Q)
        lines[i]=np.stack([np.interp(np.minimum(s,sq[-1]),sq,Q[:,c]) for c in range(3)],1)
        g[i]=6 if sd<0 else 7
sdf=B.glob_sdf('/tmp/tuck/cache'); lines=B.keep_out(lines,list(reg)+list(pur),sdf,iters=4)
os.makedirs('r43',exist_ok=True); nn=np.array([len(l) for l in lines])
np.savez_compressed('r43/lines.npz',P=np.concatenate(lines).astype(np.float32),n=nn,front=Z['front'],laid=Z['laid']); np.save('r43/groups.npy',g)
json.dump(dict(base='r40d',purple_cut_mm=99.5,regrown=reg,spread_y_mm=[-33,-5],gather=GATHER,curve='median side-view y of the side fringe guides (r36 full) per 2 mm height, smoothed',groups='regrown in 6/7, purple back to 1/2/4/5'),open('r43/r43.json','w'),indent=1)
print(np.bincount(g))
