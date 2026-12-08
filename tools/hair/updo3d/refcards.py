import trimesh,numpy as np
s=trimesh.load('/mnt/project-files/hair-rebuild/updo-3dref/refA/model/messy_low_bun.glb')
g=[g for n,g in s.geometry.items() if n=='geo_Hair_M_Hair_0'][0]
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
F=g.faces; e=np.r_[F[:,[0,1]],F[:,[1,2]]]
n,lab=connected_components(coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(g.vertices),)*2),directed=False)
class C: pass
comps=[]
for k in range(n):
    c=C(); c.vertices=g.vertices[lab==k]; comps.append(c)
print('cards',len(comps))
eye=168.2
rows=[]
for c in comps:
    v=c.vertices; lo=v[:,1].min(); hi=v[:,1].max(); L=hi-lo
    # front face-framing: lowest point below eye level, in front (z>2), |x|>3
    bot=v[v[:,1].argmin()]
    if lo<eye-1 and bot[2]>0 and abs(bot[0])>3:
        # centreline by y bins
        ys=np.linspace(lo,hi,8); cl=[];wd=[]
        for a,b in zip(ys[:-1],ys[1:]):
            m=(v[:,1]>=a)&(v[:,1]<=b)
            if m.sum()<2: continue
            cl.append(v[m].mean(0)); wd.append(np.ptp(v[m][:,[0,2]],0).max())
        cl=np.array(cl); ch=cl[-1]-cl[0]; cn=np.linalg.norm(ch)
        dev=np.max(np.linalg.norm(np.cross(cl-cl[0],ch/cn),axis=1))
        ang=np.degrees(np.arctan2(ch[0],ch[1]))
        rows.append((bot[0],lo,hi,len(v),dev/cn,wd[0] if wd else 0,wd[-1] if wd else 0,ang))
rows=np.array(rows); np.set_printoptions(precision=2,suppress=True,linewidth=150)
print('x_bot ylo yhi nv bow/len w_bottom w_top angle')
print(rows[np.argsort(rows[:,0])])
for sd in (-1,1):
    r=rows[np.sign(rows[:,0])==sd]
    print('side',sd,'n',len(r),'bow/len med %.3f'%np.median(r[:,4]),'angle sd %.1f deg'%r[:,7].std(),'taper w_bot/w_top med %.2f'%np.median(r[:,5]/np.maximum(r[:,6],1e-3)))
