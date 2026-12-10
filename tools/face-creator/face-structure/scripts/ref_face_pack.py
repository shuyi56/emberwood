# Pack a composed head (ref_eye_compose.py: V, F, one eye's ball and caruncle, o) into the whole-face file that
# blender/face/eye_build.py --face reads: skin in the +x eye's frame, both balls and caruncles, the eye's iris data.
#   python3 ref_face_pack.py COMPOSED.npz EYE.npz OUT.npz
import numpy as np, sys
C=np.load(sys.argv[1]); E=np.load(sys.argv[2]); o=C['o'].astype(float)
def both(Vk,Fk):
    V=E[Vk].astype(float); F=E[Fk]; Vm=V*[-1,1,1]+[-2*o[0],0,0]
    return np.vstack([V,Vm]).astype(np.float32), np.vstack([F,F[:,::-1]+len(V)])
bV,bF=both('ballV','ballF'); cV,cF=both('carV','carF')
out=dict(skinV=(C['V']-o).astype(np.float32),skinF=C['F'],ballV=bV,ballF=bF,carV=cV,carF=cF,
         ballAng=np.r_[E['ballAng'],E['ballAng']],skinCol=C['skinCol'] if 'skinCol' in C else None,carU=np.r_[E['carU'],E['carU']] if 'carU' in E else None)
for k in ('limbus','pupil','centre','radius','source'):
    if k in E: out[k]=E[k]
np.savez_compressed(sys.argv[3],**{k:v for k,v in out.items() if v is not None})
