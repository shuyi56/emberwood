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
A=np.load(sys.argv[1]); B=np.load(sys.argv[2]); P1=hold(A['P']); P2=hold(B['P'])
h=(P1-c)@ax; t=np.clip((h-10*MM)/(30*MM),0,1); w=t*t*(3-2*t)
P=P1*(1-w)[:,None]+P2*w[:,None]
dd,_=cKDTree(C).query(P); print('inside cord', int((dd<2*MM).sum()))
np.savez_compressed(sys.argv[3],P=P,n=A['n'])
