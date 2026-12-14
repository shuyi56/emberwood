import sys,numpy as np,json,os
sys.path.insert(0,'/home/user/emberwood/tools/hair'); import low_pony_bangs as B
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert
MM=B.MM
Z=np.load('r52/lines.npz'); n=Z['n']; st=np.r_[0,np.cumsum(n)]; P=Z['P'].astype(float)
g=np.load('r52/groups.npy'); reg=json.load(open('r40d/regrow.json'))['locks']
arc=lambda L: np.r_[0,np.cumsum(np.linalg.norm(np.diff(L,axis=0),axis=1))]
# A twisted lock's centreline is a helix (Bertails et al. 2005, super-helices): x and y swing a quarter turn apart.
# The front view's swing (|x| about its 25 mm trend, r52) is the helix's x; its quarter-turn companion (Hilbert
# transform) is added to y, so the side view shows the same turns. Only below Z_HELIX, where the S starts.
Z_HELIX=90*MM; EASE=30*MM; HAND=1   # DRAFT: handedness (+1: the lock turns forward as it comes in at the jaw)
zb=np.arange(-0.3,0.25,1*MM)
lines=[P[st[i]:st[i+1]].copy() for i in range(len(n))]
info={}
for sd in (-1,1):
    Rg=[i for i in reg if np.sign(P[st[i],0])==sd]
    mx=np.array([np.mean([np.interp(-z,-lines[i][:,2],np.abs(lines[i][:,0])) for i in Rg]) for z in zb])
    tr=gaussian_filter1d(mx,25,mode='nearest'); dx=mx-tr
    w=np.clip((Z_HELIX-zb)/EASE,0,1); w=w*w*(3-2*w); dx=dx*w
    dy=-np.imag(hilbert(dx))*HAND
    info['R' if sd<0 else 'L']=dict(x_swing_mm=round(float(np.ptp(dx))/MM,1),y_swing_mm=round(float(np.ptp(dy))/MM,1))
    for i in Rg:
        L=lines[i]; s=arc(L)
        Q=L.copy(); Q[:,1]=L[:,1]+np.interp(L[:,2],zb,dy)
        sq=arc(Q); lines[i]=np.stack([np.interp(np.minimum(s,sq[-1]),sq,Q[:,c]) for c in range(3)],1)
sdf=B.glob_sdf('/tmp/tuck/cache'); lines=B.keep_out(lines,list(reg),sdf,iters=4)
os.makedirs('r53',exist_ok=True); nn=np.array([len(l) for l in lines])
np.savez_compressed('r53/lines.npz',P=np.concatenate(lines).astype(np.float32),n=nn,front=Z['front'],laid=Z['laid']); np.save('r53/groups.npy',g)
json.dump(dict(base='r52',rule='helix: the front-view swing of |x| about its 25 mm trend below 90 mm, its Hilbert quarter-turn companion added to y (Bertails 2005 super-helix)',**info),open('r53/r53.json','w'),indent=1)
print(info)
