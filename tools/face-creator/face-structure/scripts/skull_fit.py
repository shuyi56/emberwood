import numpy as np, sys
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from skull_complex import build, TISSUE
d=np.load(sys.argv[1] if len(sys.argv)>1 else '/tmp/wf/jw/ref_head.npz'); V=d['V']; F=d['F']; T=V[F]
def cut(y):
    s=T[:,:,1]-y; P=[]
    for t in np.nonzero((s.min(1)<0)&(s.max(1)>0))[0]:
        for a,b in ((0,1),(1,2),(2,0)):
            if (s[t,a]<0)!=(s[t,b]<0): u=s[t,a]/(s[t,a]-s[t,b]); P.append(T[t,a]+(T[t,b]-T[t,a])*u)
    return np.array(P)
C={}
def old_x(y,z):
    if y not in C: C[y]=cut(y)
    P=C[y]; k=(np.abs(P[:,2]-z)<0.8)&(P[:,0]>0); return P[k,0].max() if k.any() else np.nan
def new_x(y,z):
    xs=np.linspace(0,100,1001); P=np.c_[xs,np.full_like(xs,y),np.full_like(xs,z)]
    _,s,_,_=build(P,TISSUE); k=np.nonzero(s<0)[0]; return xs[k.max()] if len(k) else np.nan
L=dict(zygion=(100,18),arch_front=(98,35),malar=(94,55),submalar=(76,46),masseter_hi=(80,22),masseter_mid=(60,15),masseter_lo=(42,8),gonion=(26,0),jaw_body=(18,35),jaw_front=(14,60),buccal=(60,45),cheek_mouth=(50,62),temple=(122,50),lat_orbit=(110,62))
for name,(y,z) in L.items():
    print('%-13s y %3d z %3d  old skin x %5.1f   skull-skin x %5.1f'%(name,y,z,old_x(y,z),new_x(y,z)))
