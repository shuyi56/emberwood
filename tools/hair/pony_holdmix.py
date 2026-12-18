"""The tie's hold on two Blender builds and their blend by region (docs/hair/low-ponytail.md, noise by region):
no hair past the cord's inner face over the wraps (fading over 3 mm), then 0.25 mm noise on the head and through the
tie easing (smoothstep) to 0.5 mm from 10 to 40 mm below it.

    python3 tools/hair/pony_holdmix.py NZ025.npz NZ05.npz OUT.npz [TIE.npz]
"""
import numpy as np, sys
from scipy.spatial import cKDTree
T=np.load(sys.argv[4] if len(sys.argv) > 4 else '/tmp/lp/tie1/tie.npz'); C=T['C']; c=T['c']; ax=T['ax']; MM=1/219
R=np.linalg.norm((C-c)-np.outer((C-c)@ax,ax),axis=1).mean(); w_half=4*MM; r_in=R-2.2*MM
def hold(P):
    d=P-c; h=d@ax; rv=d-np.outer(h,ax); r=np.linalg.norm(rv,axis=1)
    ga=np.clip((np.abs(h)-(w_half+2*MM))/(3*MM),0,1); ga=ga*ga*(3-2*ga)
    over=np.maximum(r-r_in,0)*(1-ga)*(r<R+3*MM); return P-rv/np.maximum(r,1e-9)[:,None]*over[:,None]
A=np.load(sys.argv[1]); B=np.load(sys.argv[2])
PB=B['P']; BP=PB
if not np.array_equal(A['n'],B['n']):
    # the two builds can differ in points per child (a child takes its guides' point count, and a build with other guide
    # groups picks other guides: the tail's one-group build, John 2026-12-18): B's child is resampled to A's count by arc length
    na,nb=A['n'],B['n']; oa=np.r_[0,np.cumsum(na)]; ob=np.r_[0,np.cumsum(nb)]; PB=np.empty_like(A['P'])
    for i in range(len(na)):
        q=BP[ob[i]:ob[i+1]]
        if nb[i]==na[i]: PB[oa[i]:oa[i+1]]=q; continue
        s_=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; t=np.linspace(0,s_[-1],na[i])
        PB[oa[i]:oa[i+1]]=np.c_[[np.interp(t,s_,q[:,c]) for c in range(3)]].T
    print('resampled', int((na!=nb).sum()), 'children of', len(na))
P1=hold(A['P']); P2=hold(PB)
h=(P1-c)@ax; t=np.clip((h-10*MM)/(30*MM),0,1); w=t*t*(3-2*t)
P=P1*(1-w)[:,None]+P2*w[:,None]
dd,_=cKDTree(C).query(P); print('inside cord', int((dd<2*MM).sum()))
np.savez_compressed(sys.argv[3],P=P,n=A['n'])
