# Carry a creator head-shape change (two dumps of the same face, before and after, same topology) onto the reference
# head, and write the inverse warp that skull_complex applies to its query points, so the bones, muscles and fat that
# were fitted under the old skin move with it (John 2026-12-10, skullWidth -0.08: the zygomatic arch and the masseter
# were set a tissue depth under the old, wider skin, and left in place they would push the narrowed cheeks back out).
#   python3 ref_skull_warp.py OLD.json NEW.json REF_HEAD.npz OUT_HEAD.npz OUT_WARP.npz
import json, sys, numpy as np
from scipy.spatial import cKDTree
MM=219/8.6
def load(f): return np.array(json.load(open(f))['v'],float).reshape(-1,3)*MM
def idw(src, val, q, k=8):
    d,i=cKDTree(src).query(q,k=k); w=1/np.maximum(d,1e-3)**2; return (val[i]*w[...,None]).sum(1)/w.sum(1)[:,None], d[:,0]
if __name__=='__main__':
    A=load(sys.argv[1]); B=load(sys.argv[2]); r=np.load(sys.argv[3]); V=r['V'].astype(float)
    key=np.unique(np.round(A/0.01).astype(np.int64),axis=0,return_index=True)[1]      # (the export repeats points along seams)
    A=A[key]; B=B[key]
    dv,dist=idw(A,B-A,V)
    dv[dist>3]*=0      # (points of the reference head that are not on the creator's skin: none expected; reported)
    V2=V+dv
    out=dict(r); out['V']=V2; np.savez_compressed(sys.argv[4],**out)
    np.savez_compressed(sys.argv[5],P=B,off=A-B)
    print('head moved max %.2f mm, %d points far from the creator skin'%(np.linalg.norm(dv,axis=1).max(),(dist>3).sum()))
