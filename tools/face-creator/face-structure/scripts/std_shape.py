import sys,json; sys.path.insert(0,'/tmp/wf/s'); import numpy as np
from rast import render
f=sys.argv[1] if len(sys.argv)>1 else '/tmp/wf/ff/std.npz'
d=np.load(f); V=d['V']; F=d['F']
res=700; half=140; c=np.array([0,0,0.]); zb,nb,m=render(V,F,np.eye(3),c,half,res); up=2*half/res
X=(np.arange(res)-res/2+0.5)*up; Zr=(res/2-np.arange(res)-0.5)*up
def width(z,ymin=-200):
    r=np.argmin(abs(Zr-z)); ok=m[r]&(zb[r]>ymin); xs=X[ok]; return (xs.max()-xs.min()) if ok.any() else 0
print('silhouette width by height (ears included where they are):')
for z in (60,45,30,20,10,0,-10,-20,-30,-40,-50,-58): print('  Z %4d  all %6.1f   face only (y>-70) %6.1f'%(z,width(z),width(z,-70)))
# mouth: the parting line's groove along x at the stomion
gz=np.gradient(zb,axis=0)
# cheilion: follow the deepest point within +-6 mm of sto for each x, where the groove depth vs neighbours fades
sto=-18.5
rows=np.where(abs(Zr-sto)<7)[0]
for x in range(0,36,2):
    cidx=np.argmin(abs(X-x)); col=zb[rows,cidx]; k=np.argmin(col); nb_=max(col[:3].mean(),col[-3:].mean())
    print('  x %2d groove at Z %5.1f depth below lips %4.1f'%(x,Zr[rows[k]],max(col)-col[k]))
# ears
ear=m&(np.abs(X)[None,:]>60)&(zb>-125)
zz=np.where(ear.any(1))[0]; print('wide part (|x|>60) spans Z',Zr[zz.max()],Zr[zz.min()])
for z in range(80,-30,-6):
    r=np.argmin(abs(Zr-z)); ok=m[r]; print('  Z %4d half-width %5.1f'%(z,X[ok].max()),end='')
print()
