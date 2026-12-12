#!/usr/bin/env python3
"""Lid seating gauge: the gap between the eyeball (24.2 mm globe) and the lining edge behind the lids (the boundary of
the wet lining in the bare skin paint), by position across the eye, and how far the lining stands in front of the
globe. In life the lid margin back edge is applied to the globe (gap 0) from the outer corner to 6 mm short of the
inner corner. Run from blender/face:  python3 ../../tools/gauges/face/lid_junction.py GUIDE_FACE.npz [...]"""
import numpy as np, sys; sys.path.insert(0,'.')
import guide_face as GF, skull_landmarks as SL, tissue_sdf as TS
col=np.load(GF.PAINT)['col'].astype(float)/255; g=col[:,1]
L,_=SL.landmarks(); _,c=TS.eyeballs(L)
def junction(npz):
    b=np.load(npz); V,F=b['V'],b['F']; D=V-c; d=np.linalg.norm(D,axis=1)
    lin=(g<0.6)&(d<30)&(D[:,2]>-6)
    E=np.r_[F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]; m=lin[E[:,0]]&~lin[E[:,1]]&(d[E[:,1]]<30)
    j=np.unique(E[m,0]); return D[j], d[j]-12.1, lin, D, d
for f in sys.argv[1:]:
    J,gap,lin,D,d=junction(f); up=J[:,1]>-1.0+0.0*J[:,0]
    print(f.split('/')[-2],'junction points',len(J),'x %.1f..%.1f'%(J[:,0].min(),J[:,0].max()))
    for a,b in ((-16,-12),(-12,-9),(-9,-6),(-6,0),(0,6),(6,10),(10,14)):
        m=(J[:,0]>=a)&(J[:,0]<b)
        if m.any(): print('   x %3d..%3d  n %3d  gap to globe mm: p50 %5.2f  min %5.2f  max %5.2f'%(a,b,m.sum(),np.median(gap[m]),gap[m].min(),gap[m].max()))
    lg=d[lin]-12.1; print('   lining: n %d, in front of the globe by p50 %.2f p95 %.2f max %.2f; inside the globe: %d (deepest %.2f)'%(lin.sum(),np.median(lg),np.percentile(lg,95),lg.max(),(lg<0).sum(),lg.min()))
