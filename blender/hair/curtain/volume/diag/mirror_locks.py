"""Mirror the left (-x) chest locks onto the right (+x) side (John: 'the left bottom is perfect, mirror on the right').
Each right chest guide (front, ends below -110 mm, not in the neck locks drawn by John) takes the shape of its
mirror partner: the left guide of the same depth layer whose root, mirrored in x, is nearest. The partner's path
below z -50 is mirrored (x -> -x) and laid on at matched path fraction; the guide eases into it over 40 mm and
keeps its own root and scalp run. Displacement smoothed along length as in john_locks."""
import numpy as np, sys, json
src,out,perline=sys.argv[1],sys.argv[2],sys.argv[3]
EASE=0.040; ZC=-0.05
s_=open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'gather_locks.py')).read(); exec(s_[s_.index('def smooth_off'):s_.index('def chest')])
d=dict(np.load(src,allow_pickle=True)); G=d['guides'].copy(); L=d['depth_layer']; SD=d['side']; R=d['roots']
neck=set(sum(json.load(open(perline))[:4],[]))
def chest(i):
    g=G[i]; ok=np.where(np.isfinite(g[:,0]))[0]; q=g[ok]
    if len(q)<5 or q[-1,2]>=-0.11: return None
    j=np.where(q[:,2]<ZC)[0]
    if not len(j) or q[j[0],1]>=0.02: return None
    return ok,q,j[0],np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
C={i:chest(i) for i in range(len(G))}; C={i:c for i,c in C.items() if c is not None and i not in neck}
left=[i for i in C if SD[i]<0]; right=[i for i in C if SD[i]>0]
n=0; dist=[]
for i in right:
    cand=[j for j in left if L[j]==L[i]] or left
    Rm=R[cand]*[-1,1,1]; jb=cand[int(np.linalg.norm(Rm-R[i],axis=1).argmin())]; dist.append(np.linalg.norm(R[jb]*[-1,1,1]-R[i])*1e3)
    okb,qb,j0b,sb=C[jb]; fb=(sb[j0b:]-sb[j0b])/(sb[-1]-sb[j0b]); Qb=qb[j0b:]*[-1,1,1]
    ok,q,j0,s=C[i]; f=np.clip((s-s[j0])/(s[-1]-s[j0]),0,1)
    tgt=np.c_[[np.interp(f,fb,Qb[:,a]) for a in range(3)]].T
    # partner's offset from its own chest start, applied from this guide's chest start (keeps the root run continuous)
    tgt=tgt-tgt[j0]+q[j0]+ (Qb[0]-q[j0])*np.clip(f/0.3,0,1)[:,None]
    e=np.clip((s-s[j0]+EASE)/EASE,0,1); e=e*e*(3-2*e)
    off=tgt-q; off[:j0]=off[j0]
    q2=q+smooth_off(s,e[:,None]*off); g2=G[i].copy(); g2[ok]=q2; G[i]=g2; n+=1
d['guides']=G; np.savez_compressed(out,**d)
print('right guides mirrored',n,'of left pool',len(left),'partner root distance mm p50/p90',np.percentile(dist,[50,90]).round(1))
