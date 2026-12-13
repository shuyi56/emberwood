import numpy as np, sys, json
sys.path[:0]=['tools/face-creator','blender/face','tools/gauges/face']
import skull_landmarks as SL, tissue_sdf as TS, guide_face as GF
from eye_seat import tri_hits
def fitc(e):
    c=e.mean(0)
    for _ in range(40):
        r=np.linalg.norm(e-c,axis=1); c=c+((e-c)*((r-np.median(r))/r)[:,None]).mean(0)
    return c
def first(T,o):
    t=tri_hits(T,o,np.array([0,0,-1.])); return 200-t.min() if len(t) else -1e9
def measure(name,V,F,eV,eF,c=None):
    e=eV[eV[:,0]>0]; 
    if c is None: c=fitc(e)
    d=e-c; r=np.linalg.norm(d,axis=1); fr=d[:,2]>0
    print('==',name,'centre',np.round(c,2),'eye radius median %.2f min %.2f max %.2f (front half %.2f..%.2f)'%(np.median(r),r.min(),r.max(),r[fr].min(),r[fr].max()))
    # radius along the horizontal meridian
    az=np.degrees(np.arctan2(d[:,0],d[:,2])); el=np.degrees(np.arcsin(d[:,1]/r)); m=np.abs(el)<6
    for a in range(-80,81,20):
        k=m&(np.abs(az-a)<6); print('   az %4d r %.2f'%(a,r[k].mean()) if k.any() else '   az %4d none'%a,end='')
    print()
    near=np.isin(F,np.nonzero(np.linalg.norm(V-c,axis=1)<34)[0]).any(1); T=V[F[near]]
    ef=eF[(eV[eF][:,:,0]>0).all(1)]; E=eV[ef]
    xs=np.arange(-20,20.01,0.25); ys=np.arange(-10,10.01,0.25); M=np.zeros((len(ys),len(xs)),bool); ZS=np.zeros(M.shape); ZE=np.zeros(M.shape)
    for j,y in enumerate(ys):
        for i,x in enumerate(xs):
            o=np.array([c[0]+x,c[1]+y,c[2]+200.-c[2]]); o=np.array([c[0]+x,c[1]+y,200.])
            zs=first(T,o); ze=first(E,o); ZS[j,i]=zs-c[2]; ZE[j,i]=ze-c[2]; M[j,i]=ze>zs
    from scipy.ndimage import label; lab,_=label(M); M=lab==lab[len(ys)//2,len(xs)//2]
    xx=xs[M.any(0)]; yy=ys[M.any(1)]
    print('   eye visible from the front: x %.2f..%.2f (%.2f), y %.2f..%.2f (%.2f), area %.1f mm2'%(xx.min(),xx.max(),xx.max()-xx.min(),yy.min(),yy.max(),yy.max()-yy.min(),M.sum()*0.0625))
    # row through the pupil: where the eye ends each side, the eye's depth there, and the skin's depth just outside
    j=len(ys)//2; row=np.nonzero(M[j])[0]; i0,i1=row.min(),row.max()
    print('   pupil row: nasal end x %.2f eye z %.2f (r there %.2f), temple end x %.2f eye z %.2f'%(xs[i0],ZE[j,i0],np.hypot(xs[i0],ZE[j,i0]),xs[i1],ZE[j,i1]))
    np.savez('/tmp/base/%s.npz'%name,M=M,ZS=ZS,ZE=ZE,xs=xs,ys=ys,c=c)
    return c
g=GF.load_guide()
measure('base',g['V'],g['F'],g['eyeV'],g['eyeF'])
b=np.load('/tmp/wf/gf2/final/guide_face.npz')
L,_=SL.landmarks(); _,ec=TS.eyeballs(L)
measure('ours_npz_eye',b['V'],b['F'],b['eyeV'],b['eyeF'],ec)
import blender_head as BH
eb=BH.blender_eye(b['eyeV']) if hasattr(BH,'blender_eye') else None
if eb is not None: measure('ours_blender_eye',b['V'],b['F'],eb,b['eyeF'],ec)
measure('aligned_only',b['V0'],b['F'],b['eyeV'],b['eyeF'],ec)
