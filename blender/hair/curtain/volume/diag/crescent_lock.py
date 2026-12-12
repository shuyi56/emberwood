"""Gather the right neck locks (John's lines 3 and 4) into one crescent lock (John, 06:13: 'gather the right lock
here, don't use my exact shape, just the idea'). The idea from his outline: one lock whose upper edge runs along
line 3 and lower edge along line 4, both closing to a single tip. Edges are the smoothed lines (Schneider Bezier
fit), each with its end moved to the common tip by shifting the last two control points together (keeps the
curve fair). Members (the two lines' guides plus any guide that runs 20 mm or more inside the lock) are laid
across the lock by rank, lime (outer layer) on the convex lower edge, greys above it; each member's hair from the
join to its tip follows the lock to the tip (tip invariant 1.1 mm)."""
import numpy as np, sys, json, os
from matplotlib.path import Path
src,lines_f,out,skipf=sys.argv[1:5]
EASE=0.040; TIP=0.0011; TAPER=0.040; INSIDE=0.020
s_=open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'john_locks.py')).read(); exec(s_[s_.index('def smooth_off'):s_.index('d=dict(')])
d=dict(np.load(src,allow_pickle=True)); G=d['guides'].copy(); Ly=d['depth_layer']; skip=set(np.load(skipf).tolist())
ln=[np.array(l)/1000 for l in json.load(open(lines_f))]
C3,_=fit(ln[0]); C4,_=fit(ln[1])
def move_end(C,p): C=C.copy(); dlt=p-C[3]; C[2]+=dlt*0.6; C[3]=p; return C
def rs(B,n=400):
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(B,axis=0),axis=1))]; t=np.linspace(0,s[-1],n); return np.c_[np.interp(t,s,B[:,0]),np.interp(t,s,B[:,1])]
SEAT=len(sys.argv)>6 and sys.argv[6]=='seat'
if not SEAT:
    tip=0.5*(C3[3]+C4[3])                                      # one tip between the two drawn ends
    U=rs(bez(move_end(C3,tip),np.linspace(0,1,400))); Lo=rs(bez(move_end(C4,tip),np.linspace(0,1,400)))
else:
    # 'seated at the bottom' (John 06:21): the lower line is the lock's lower edge; the upper edge rises from it by
    # the width profile of the right crescent lock (from John's outline), so the two neck locks match in size
    Lo=rs(bez(C4,np.linspace(0,1,400))); tip=Lo[-1]
    wp=np.array(json.load(open(sys.argv[7])))/1000; wv=np.interp(np.linspace(0,1,400),np.linspace(0,1,len(wp)),wp)
    T=np.gradient(Lo,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]; N=np.c_[-T[:,1],T[:,0]]
    up=np.sign(((rs(bez(C3,np.linspace(0,1,400)))-Lo)*N).sum(1).mean()); U=Lo+up*N*wv[:,None]
    U=rs(U)
EDGE_CURL=float(os.environ.get('EDGE_CURL','1'))
if EDGE_CURL!=1.0:
    # 'sharper inward' (John 08:32): both edges turn EDGE_CURL times as much (length kept), then close again on one tip
    def _uc(P,k):
        D=np.diff(P,axis=0); l=np.linalg.norm(D,axis=1); a=np.unwrap(np.arctan2(D[:,1],D[:,0])); a=a[0]+(a-a[0])*k
        return np.r_[P[:1],P[0]+np.cumsum(np.c_[np.cos(a),np.sin(a)]*l[:,None],axis=0)]
    U=_uc(U,EDGE_CURL); Lo=_uc(Lo,EDGE_CURL); tip=0.5*(U[-1]+Lo[-1]); t_=np.linspace(0,1,len(U))[:,None]**2
    U=rs(U+(tip-U[-1])*t_); Lo=rs(Lo+(tip-Lo[-1])*t_)
    wid=np.linalg.norm(U-Lo,axis=1)*1e3
poly=Path(np.r_[U,Lo[::-1]])
# lock width check
wid=np.linalg.norm(U-Lo,axis=1)*1e3
mem=[]; M34=set(json.load(open(sys.argv[5])))
MID=(U+Lo)/2
for i,g in enumerate(G):
    if i in skip: continue
    ok=np.where(np.isfinite(g[:,0]))[0]; q=g[ok]
    if len(q)<5: continue
    j=np.where(q[:,2]<-0.05)[0]
    if not len(j) or q[j[0],1]>=0.02: continue
    ins=poly.contains_points(q[:,[0,2]]); ins[:j[0]]=False
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    if ins.sum()<2 or np.diff(s)[ins[1:]].sum()<INSIDE:
        if i not in M34: continue
        j1=int(j[0]); ins=np.zeros(len(q),bool); ins[j1:j1+1]=True   # a drawn lock's member joins from the shoulder
    else: j1=int(np.where(ins)[0][0])
    if s[-1]-s[j1]<0.01: continue
    # where across the lock the guide sits (0 upper edge, 1 lower edge), averaged inside
    F=q[ins][:,[0,2]]; du=np.linalg.norm(F[:,None]-U[None],axis=2).min(1); dl=np.linalg.norm(F[:,None]-Lo[None],axis=2).min(1)
    mem.append((i,(du/(du+dl+1e-9)).mean(),ok,q,j1,s))
mem.sort(key=lambda m:(0 if Ly[m[0]]==0 else 1,-m[1])); n=len(mem)
for r,(i,v0,ok,q,j1,s) in enumerate(mem):
    v=1-r/max(n-1,1)                                            # lime first, on the lower (convex) edge
    # start where the guide enters: its position along the edges
    F=q[:,[0,2]]; k0=int(np.linalg.norm(F[j1]-(U+Lo)/2,axis=1).argmin()); k0=min(k0,len(U)-2)
    fr=np.clip((s-s[j1])/(s[-1]-s[j1]),0,1); kk=k0+fr*(len(U)-1-k0)
    Ux=np.c_[np.interp(kk,np.arange(len(U)),U[:,0]),np.interp(kk,np.arange(len(U)),U[:,1])]
    Lx=np.c_[np.interp(kk,np.arange(len(U)),Lo[:,0]),np.interp(kk,np.arange(len(U)),Lo[:,1])]
    tgt=Ux*(1-v)+Lx*v
    e=np.clip((s-s[j1]+EASE)/EASE,0,1); e=e*e*(3-2*e)
    off=np.zeros_like(q); off[:,[0,2]]=tgt-F; off[:j1]=off[j1]
    G[i][ok]=q+smooth_off(s,e[:,None]*off)
d['guides']=G; np.savez_compressed(out,**d); json.dump([int(m[0]) for m in mem],open(out+'.members.json','w'))
np.save(out+'.width.npy',wid); print('crescent members',n,'(lime',sum(Ly[m[0]]==0 for m in mem),') width mm at 0/25/50/75/100%',np.round(wid[[0,99,199,299,398]],1),'tip mm',np.round(tip*1e3,1))
