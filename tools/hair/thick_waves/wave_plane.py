"""How far each back lock's wave plane turns off the lateral (seen from above): the in-step check behind the phase gauge.
    python3 tools/hair/thick_waves/wave_plane.py SETTLE.npz [...]"""
import numpy as np, sys
from scipy.ndimage import uniform_filter1d
for f in sys.argv[1:]:
    d=np.load(f); X=d['X']*219; P=d['P']
    back=np.where((P[:,1]>0.12)&(P[:,2]>0.45))[0]
    zg=np.arange(60,-190,-1.0); angs=[]
    for i in back:
        z=X[i,:,2]; o=np.argsort(-z)
        if z.min()>zg[-1]: continue
        x=np.interp(-zg,-z[o],X[i,o,0]); y=np.interp(-zg,-z[o],X[i,o,1])
        dx=x-uniform_filter1d(x,78,mode='nearest'); dy=y-uniform_filter1d(y,78,mode='nearest')
        w,v=np.linalg.eigh(np.cov(np.vstack([dx,dy]))); angs.append(np.degrees(np.arctan2(v[1,1],v[0,1]))%180)
    a=np.array(angs); off=np.minimum(a,180-a)
    print(f.split('/')[3], 'plane off lateral: median %.0f deg, share within 30 deg %.2f'%(np.median(off),(off<30).mean()))
