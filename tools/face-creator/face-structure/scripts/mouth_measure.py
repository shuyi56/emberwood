# Lip projection to the E-line (Ricketts, women: upper -4, lower -2 mm) and mentolabial sulcus depth (women 4 +- 2 mm).  python3 mouth_measure.py HEAD.npz ...
import numpy as np, sys
from scipy.ndimage import gaussian_filter1d
def prof(V):
    m=(abs(V[:,0])<0.4)&(V[:,2]>40); ys=np.arange(15,95,0.2)
    pr=np.array([V[m&(abs(V[:,1]-y)<0.3),2].max() if (m&(abs(V[:,1]-y)<0.3)).any() else np.nan for y in ys]); ok=~np.isnan(pr)
    return ys, gaussian_filter1d(np.interp(ys,ys[ok],pr[ok]),1)
for f in sys.argv[1:]:
    V=np.load(f)['V'].astype(float); ys,p=prof(V)
    def am(lo,hi,fn=np.argmax): i=np.nonzero((ys>=lo)&(ys<=hi))[0]; j=i[fn(p[i])]; return ys[j],p[j]
    prn=am(75,95); pg=am(15,32); ls=am(53,66); li=am(38,50); sl=am(28,li[0],np.argmin)
    E=lambda y: pg[1]+(prn[1]-pg[1])*(y-pg[0])/(prn[0]-pg[0])
    line=lambda y: pg[1]+(li[1]-pg[1])*(y-pg[0])/(li[0]-pg[0])
    print(f.split('/')[-1],'upper lip to E-line %+.1f (women -4+-2) | lower %+.1f (women -2+-2) | mentolabial sulcus depth %.1f (women 4+-2)'%(ls[1]-E(ls[0]),li[1]-E(li[0]),line(sl[0])-sl[1]))
