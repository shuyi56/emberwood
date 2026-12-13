"""Section cut through the inner pieces (roots within 15 mm of the part): per 10 mm past the hairline crossing, the
hair's stretch (its drawn length over the same stretch of node index, against 1 mm a node) and its height off the
skin, against the solved strand on the same root."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import sys, os, json, gzip
sys.path.insert(0, '/home/user/emberwood/tools/hair')
import numpy as np
import part_lift as PL, ponytail_flow as PF, scalp_field as SF, root_solve as RS, loose_hang as LH, stage_cache as SC
from scipy.spatial import cKDTree
MM=SF.MM; L='/tmp/claude-0/-home-user/f494d1aa-4f09-545a-a714-77e6aafe2d25/scratchpad/lift'
head=L+'/warden-head.json.gz'; PF.HEAD=head; PF.CACHE=L+'/field'
import front_locks as FL; FL.install(); PL.install()
B=PF.build(head); body=MQ.body_table()
hsdf=LH.body_sdf(B['surf'], body, L+'/stages', SC.arr_key(B['surf'].u, B['surf'].r))
smp=lambda p: RS.HR._sample(hsdf,p)
base, names = sys.argv[1], sys.argv[2:]
d=dict(np.load(L+'/%s.npz'%base)); X,n,R=d['X'],d['n'],d['roots']
ST=np.arange(0,101,10)
def cut(p):
    k=np.where(p[:,2]<0.83)[0]
    if not len(k): return None
    q=p[k[0]:]; seg=np.linalg.norm(np.diff(q,axis=0),axis=1)/MM; a=np.r_[0,np.cumsum(seg)]
    h=np.full(len(ST),np.nan); st=np.full(len(ST),np.nan)
    for i,m in enumerate(ST):
        if m<=a[-1]:
            pt=np.array([np.interp(m,a,q[:,c]) for c in range(3)]); h[i]=smp(pt[None])[0][0]/MM
            j=np.searchsorted(a,m); st[i]=np.median(seg[max(j-5,0):j+5]) if len(seg) else np.nan
    return h,st,a[-1]
for nm in names:
    P=[np.asarray(p,float) for p in np.load(nm+'-raw.npy',allow_pickle=True)]
    sel=[p for p in P if abs(p[0,0])<15*MM]
    ii=cKDTree(R).query(np.array([p[0] for p in sel]))[1]
    H=[];S=[];Hb=[];Lf=[];Lb=[]
    for p,i in zip(sel,ii):
        c=cut(p); cb=cut(X[i,:n[i]])
        if c is None or cb is None: continue
        H.append(c[0]);S.append(c[1]);Hb.append(cb[0]);Lf.append(c[2])
    H,S,Hb=np.array(H),np.array(S),np.array(Hb)
    print(nm,'inner hairs',len(H),'; length past the hairline mm p50 %.0f'%np.median(Lf))
    print('  mm past hairline   ', ' '.join('%5d'%m for m in ST))
    print('  solve off skin mm  ', ' '.join('%5.1f'%v for v in np.nanmedian(Hb,0)))
    print('  bangs off skin mm  ', ' '.join('%5.1f'%v for v in np.nanmedian(H,0)))
    print('  bangs p10 off skin ', ' '.join('%5.1f'%v for v in np.nanpercentile(H,10,axis=0)))
    print('  stretch (1.0 = none)', ' '.join('%5.2f'%v for v in np.nanmedian(S,0)/ (1.0)))
    print('  stretch p90        ', ' '.join('%5.2f'%v for v in np.nanpercentile(S,90,axis=0)))
