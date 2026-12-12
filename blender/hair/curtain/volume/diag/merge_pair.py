"""Merge two neighbouring locks into one bigger lock seated on the lower of the two (John 06:21: 'merge the two
gray into a big one seated at the bottom'). Locks are picked by their tips (box per lock). The lower lock's
centreline (median of its members at matched path fraction) is the new lock's lower edge; the lock rises from it
by the measured gap to the upper lock plus one piece width (13 mm, curtain.jpg median), narrowing over the last
40 mm to the 1.1 mm tip. Members are laid across it in rank order (lime first, lowest), each from its chest
start to its tip, eased in over 40 mm, displacement smoothed along length."""
import numpy as np, sys, json
src,out=sys.argv[1],sys.argv[2]; boxes=json.loads(sys.argv[3])   # [[xmin,xmax,zmin,zmax] mm, ...] lower lock first
PIECE=0.013; TIP=0.0011; TAPER=0.040; EASE=0.040; ZC=-0.05; NF=200
s_=open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'john_locks.py')).read(); exec(s_[s_.index('def smooth_off'):s_.index('def bez')])
d=dict(np.load(src,allow_pickle=True)); G=d['guides'].copy(); Ly=d['depth_layer']; SD=d['side']; side=int(sys.argv[4])
def info(i):
    ok=np.where(np.isfinite(G[i][:,0]))[0]; q=G[i][ok]
    if len(q)<5: return None
    j=np.where(q[:,2]<ZC)[0]
    if not len(j): return None
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; return ok,q,j[0],s
locks=[]
for b in boxes:
    m=[]
    for i in range(len(G)):
        if SD[i]!=side: continue
        q=G[i][np.isfinite(G[i][:,0])]
        if len(q)<5 or q[:,1].min()>0.03: continue
        t=q[-1]*1e3
        if b[0]<t[0]<b[1] and b[2]<t[2]<b[3]: m.append(i)
    locks.append(m)
def centre(m):
    P=[]
    for i in m:
        ok,q,j0,s=info(i); f=(s[j0:]-s[j0])/(s[-1]-s[j0]); F=np.linspace(0,1,NF)
        P.append(np.c_[np.interp(F,f,q[j0:,0]),np.interp(F,f,q[j0:,2])])
    return np.median(P,axis=0)
A=centre(locks[0]); B=centre(locks[1])
CURL=float(sys.argv[5]) if len(sys.argv)>5 else 1.0
def uncurl(P,k):
    # let the lock fall: scale its turning (tangent angle change from its start) by k, keeping its length
    # (less curl = shorter roll, the round-brush set relaxing under gravity)
    D=np.diff(P,axis=0); l=np.linalg.norm(D,axis=1); a=np.unwrap(np.arctan2(D[:,1],D[:,0])); a=a[0]+(a-a[0])*k
    return np.r_[P[:1],P[0]+np.cumsum(np.c_[np.cos(a),np.sin(a)]*l[:,None],axis=0)]
if CURL!=1.0: A=uncurl(A,CURL); B=uncurl(B,CURL)
T=np.gradient(A,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]; N=np.c_[-T[:,1],T[:,0]]
up=np.sign(((B-A)*N).sum(1).mean()) or 1.0
gap=np.abs(((B-A)*N).sum(1))
sA=np.r_[0,np.cumsum(np.linalg.norm(np.diff(A,axis=0),axis=1))]; rem=sA[-1]-sA
w=np.clip(rem/TAPER,0,1); w=w*w*(3-2*w); width=TIP+(gap+PIECE-TIP)*w
Lo=A-up*N*(PIECE/2)*w[:,None]; U=Lo+up*N*width[:,None]          # lower edge half a piece below the lower lock's centre
import os
EX=[i for i in (json.load(open(os.environ['EXTRA'])) if os.environ.get('EXTRA') else []) if info(i) is not None]
mem=locks[0]+locks[1]+[i for i in EX if i not in locks[0]+locks[1]]; mem.sort(key=lambda i:(0 if Ly[i]==0 else 1, info(i)[1][-1,2]))
n=len(mem)
for r,i in enumerate(mem):
    v=r/max(n-1,1); ok,q,j0,s=info(i); f=np.clip((s-s[j0])/(s[-1]-s[j0]),0,1); F=np.linspace(0,1,NF)
    E=Lo*(1-v)+U*v; tgt=np.c_[np.interp(f,F,E[:,0]),np.interp(f,F,E[:,1])]
    e=np.clip((s-s[j0]+EASE)/EASE,0,1); e=e*e*(3-2*e)
    off=np.zeros_like(q); off[:,[0,2]]=tgt-q[:,[0,2]]; off[:j0]=off[j0]
    G[i][ok]=q+smooth_off(s,e[:,None]*off)
d['guides']=G; np.savez_compressed(out,**d)
np.save(out+'.edges.npy',np.stack([Lo,U])); print('curl',CURL,'locks',[len(m) for m in locks],'merged',n,'width mm start/mid/tip',np.round(width[[0,NF//2,-1]]*1e3,1),'tip',np.round(A[-1]*1e3,1))
