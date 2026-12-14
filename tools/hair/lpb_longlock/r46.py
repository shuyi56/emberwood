import sys,numpy as np,json,os
sys.path.insert(0,'/home/user/emberwood/tools/hair'); import low_pony_bangs as B
from scipy.ndimage import gaussian_filter1d
MM=B.MM; R='/mnt/project-files/hair-rebuild/low-ponytail/'
Z=np.load('r44/lines.npz'); n=Z['n']; st=np.r_[0,np.cumsum(n)]; P=Z['P'].astype(float)
F=np.load(R+'bangs-r36/release-lines.npz'); sf=np.r_[0,np.cumsum(F['n'])]; XF=F['P'].astype(float)
g=np.load('r44/groups.npy'); reg=json.load(open('r40d/regrow.json'))['locks']
arc=lambda L: np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))]
LAYER=2*MM   # DRAFT: under the orange by a lock's half-thickness
K=4            # DRAFT: neighbours, as the children's interpolation (Max Neighbors 2) doubled for a smooth flow
Z_FOLLOW=-9; EASE=1*MM   # round 46: follow the orange flow the whole length   # follow the orange flow down to 110 mm, ease into the r44 lower path over 30 mm
orange=[i for i in np.where(np.isin(g,[1,2]))[0] if i not in reg]
lines=[P[st[i]:st[i+1]].copy() for i in range(len(n))]
for i in reg:
    L=lines[i]; s=arc(L); r=L[0]
    O=[j for j in orange if np.sign(XF[sf[j],0])==np.sign(r[0])]
    d=np.array([np.linalg.norm(XF[sf[j]]-r) for j in O]); nb=np.argsort(d)[:K]; w=1/(d[nb]+2*MM)**2; w/=w.sum()
    fol=np.zeros_like(L)
    for wk,k in zip(w,nb):
        j=O[k]; G=XF[sf[j]:sf[j+1]]; sg=arc(G)
        Gi=np.stack([np.interp(np.minimum(s,sg[-1]),sg,G[:,c]) for c in range(3)],1)
        fol+=wk*(Gi-G[0])
    fol+=r
    sa=arc(fol); v=np.clip(sa/(20*MM),0,1); fol[:,0]-=np.sign(r[0])*LAYER*v*v*(3-2*v)   # layered inside the orange (front view)
    u=np.clip((Z_FOLLOW-fol[:,2])/EASE,0,1); b=u*u*(3-2*u)
    Q=(1-b)[:,None]*fol+b[:,None]*L
    seg=max(float(np.median(np.diff(s))),1e-9); D=gaussian_filter1d(Q-L,6*MM/seg,axis=0,mode='nearest'); D[0]=0
    Q=L+D; sq=arc(Q); lines[i]=np.stack([np.interp(np.minimum(s,sq[-1]),sq,Q[:,c]) for c in range(3)],1)
sdf=B.glob_sdf('/tmp/tuck/cache'); lines=B.keep_out(lines,list(reg),sdf,iters=4)
os.makedirs('r46',exist_ok=True); nn=np.array([len(l) for l in lines])
np.savez_compressed('r46/lines.npz',P=np.concatenate(lines).astype(np.float32),n=nn,front=Z['front'],laid=Z['laid']); np.save('r46/groups.npy',g)
json.dump(dict(base='r44',rule='each long lock follows the IDW mean path of its 4 nearest orange bang guides (r36 full length) its whole length, 2 mm inside them in front view, so below the orange cut it continues their contour',K=K),open('r46/r45.json','w'),indent=1)
