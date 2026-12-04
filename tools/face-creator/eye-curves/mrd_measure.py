# Measures MRD1, MRD2 and the aperture on eye_views.cjs front renders (HALF 0.36): python3 mrd_measure.py NAME... reads shots/ev_NAME/Warden-eye-tex-front.png
import sys, numpy as np
from PIL import Image
mmpx=0.36*63.51/240
for v in sys.argv[1:]:
    a=np.asarray(Image.open('shots/ev_%s/Warden-eye-tex-front.png'%v).convert('RGB')).astype(int); r,g,b=a[...,0],a[...,1],a[...,2]
    pup=(r+g+b)<60
    ys,xs=np.nonzero(pup[100:400,150:550]); cy,cx=int(np.median(ys))+100,int(np.median(xs))+150
    skin=(r-b>35)&(r>110)
    def run(y,x,dy,dx):
        n=0
        while 0<y<a.shape[0]-1 and 0<x<a.shape[1]-1 and not skin[y,x]: y+=dy; x+=dx; n+=1
        return n
    up,dn,lf,rt=run(cy,cx,-1,0),run(cy,cx,1,0),run(cy,cx,0,-1),run(cy,cx,0,1)
    irisv=(b>g+20)|pup
    il=cx
    while irisv[cy,il-1]: il-=1
    irr=cx
    while irisv[cy,irr+1]: irr+=1
    print('%-7s MRD1 %.1f  MRD2 %.1f  aperture %.1f  fissure-ish %.1f  iris d %.1f  iris/aperture %.2f' % (v,up*mmpx,dn*mmpx,(up+dn)*mmpx,(lf+rt)*mmpx,(irr-il)*mmpx,(irr-il)/(up+dn)))
