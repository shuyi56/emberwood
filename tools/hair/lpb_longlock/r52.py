import sys,numpy as np,json,os
sys.path.insert(0,'/home/user/emberwood/tools/hair'); import low_pony_bangs as B
from scipy.ndimage import gaussian_filter1d
MM=B.MM
Z=np.load('r48/lines.npz'); n=Z['n']; st=np.r_[0,np.cumsum(n)]; P=Z['P'].astype(float)
g=np.load('r48/groups.npy'); reg=json.load(open('r40d/regrow.json'))['locks']
arc=lambda L: np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))]
# the face's front-view outline: max |x| of the skin in front of y -30 mm per 2 mm of height (cheek and jaw)
V,_=B.load_skin(-0.5); zb=np.arange(-0.3,0.25,2*MM); fo=np.full(len(zb),np.nan)
for k,z in enumerate(zb):
    m=(V[:,2]>=z-MM)&(V[:,2]<z+MM)&(V[:,1]<-30*MM)
    if m.any(): fo[k]=np.abs(V[m,0]).max()
CLEAR=3*MM      # DRAFT: a lock's half-thickness plus the keep-out
Z_LEAVE=30*MM   # MEASURED: under 30 mm the jaw turns in faster than 0.6 mm a mm (46 -> 39 -> 28 at 30/20/10), so a hanging lock leaves it there
FLARE=22*MM; FLARE_OVER=30*MM   # round 50 (John: higher amp, higher frequency near the neck): r48's 10 over 50 mm   # DRAFT: below the jaw the lock drifts out onto the neck's side
Z_TOP=140*MM; EASE=40*MM        # above 140 mm the lock keeps the orange flow (r46)
SPREAD=0.5      # DRAFT: the locks' spread about their mean kept at half
kl=np.argmin(np.abs(zb-Z_LEAVE)); T=fo+CLEAR
lo=zb<Z_LEAVE; u=np.clip((Z_LEAVE-zb)/FLARE_OVER,0,1); T[lo]=T[kl]+FLARE*(u*u*(3-2*u))[lo]
ok=np.isfinite(T); T=np.interp(zb,zb[ok],T[ok]); T=gaussian_filter1d(T,3,mode='nearest')
AMP=2.0   # round 48 (John: curve out then in, bigger crests): the curve's swing about its 25 mm Gaussian trend doubled
Tr=gaussian_filter1d(T,12.5,mode='nearest'); T=Tr+AMP*(T-Tr)
# round 51 (John: bend sharply back down after the break at the neck): below the neck crest the lock hangs straight down
kp=int(np.argmax(np.where(zb<Z_LEAVE,T,-1)))
# round 52 (John: twist into the shoulder): below the crest the lock turns back in, onto the shoulder's front, 25 mm over 50 mm
IN=25*MM; IN_OVER=50*MM; q=np.clip((zb[kp]-zb[:kp])/IN_OVER,0,1); T[:kp]=T[kp]-IN*np.sin(q*np.pi/2)
lines=[P[st[i]:st[i+1]].copy() for i in range(len(n))]
for sd in (-1,1):
    Rg=[i for i in reg if np.sign(P[st[i],0])==sd]
    mean=np.array([np.mean([np.interp(-z,-lines[i][:,2],np.abs(lines[i][:,0])) for i in Rg]) for z in zb])
    for i in Rg:
        L=lines[i]; s=arc(L); ax=np.abs(L[:,0])
        tx=np.interp(L[:,2],zb,T)+SPREAD*(ax-np.interp(L[:,2],zb,mean))
        v=np.clip((Z_TOP-L[:,2])/EASE,0,1); b=v*v*(3-2*v)
        Q=L.copy(); Q[:,0]=sd*(ax+b*(tx-ax))
        seg=max(float(np.median(np.diff(s))),1e-9); D=gaussian_filter1d(Q-L,6*MM/seg,axis=0,mode='nearest'); D[0]=0
        Q=L+D; sq=arc(Q); lines[i]=np.stack([np.interp(np.minimum(s,sq[-1]),sq,Q[:,c]) for c in range(3)],1)
sdf=B.glob_sdf('/tmp/tuck/cache'); lines=B.keep_out(lines,list(reg),sdf,iters=4)
os.makedirs('r52',exist_ok=True); nn=np.array([len(l) for l in lines])
np.savez_compressed('r52/lines.npz',P=np.concatenate(lines).astype(np.float32),n=nn,front=Z['front'],laid=Z['laid']); np.save('r52/groups.npy',g)
json.dump(dict(base='r48',rule='r51, turning 25 mm back in over 50 mm below the neck crest (sine ease: a sharp break, then leaning in); r48 with the neck swing 22 mm over 30 mm; r47 with the swing about its trend doubled (AMP 2); front view only: below 140 mm (eased over 40) the long locks follow the face outline (skin max |x| in front of y -30) + 3 mm down to 30 mm, where the jaw turns under; below, they drift out 10 mm over 50 mm; spread about their mean halved',T_mm={int(round(z/MM)):round(t/MM,1) for z,t in zip(zb[::10],T[::10])}),open('r52/r47.json','w'),indent=1)
print(json.load(open('r52/r47.json'))['T_mm'])
