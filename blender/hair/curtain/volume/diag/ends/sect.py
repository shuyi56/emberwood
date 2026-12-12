import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
import sys
E=np.load(sys.argv[2]); d=np.load(sys.argv[1],allow_pickle=True)  # GUIDES.npz EVAL.npz (from export_eval.py); G=d['guides']; L=d['depth_layer']
gl=[g[np.isfinite(g[:,0])] for g in G]
def fc(q):
    if len(q)<5: return False
    j=np.where(q[:,2]<-0.05)[0]; return len(j)>0 and q[j[0],1]<0.02 and q[-1,2]<-0.085
gi=[i for i in range(len(gl)) if fc(gl[i])]
T=np.array([gl[i][-1] for i in gi]); R0=np.array([gl[i][0] for i in gi])
# locks = guides whose tips lie within 3 mm of each other (chained)
pr=np.array(list(cKDTree(T).query_pairs(0.003)))
A=coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(len(T),len(T)))
nlock,lab=connected_components(A,directed=False)
sizes=np.bincount(lab); big=sizes>=5
print('front chest guides',len(T),' tip locks (>=5 guides)',big.sum(),' guides in them',sizes[big].sum())
# root purity: of each lock member's 4 nearest roots (other chest guides, other depth layers included), how many share its lock
dd,nn=cKDTree(R0).query(R0,5); nn=nn[:,1:]
inl=big[lab]
pur=(lab[nn[inl]]==lab[inl][:,None]).mean()
print('lock members: share of their 4 nearest-root neighbours in the same lock: %.0f%%'%(100*pur))
same_root=dd[:,1]<1e-4
print('lock members whose root is shared with a guide of another lock: %.0f%%'%(100*((lab[nn[:,0]]!=lab)&same_root)[inl].mean()))
# section cuts, front view: x where curves cross z levels (after z -50), guides vs render
def cross(curves,z):
    xs=[]
    for q in curves:
        j=np.where((q[:-1,2]>=z)&(q[1:,2]<z))[0]
        j=j[q[j,2]<-0.04] if len(j) else j
        if len(j): k=j[0]; t=(q[k,2]-z)/(q[k,2]-q[k+1,2]); xs.append(q[k]+(q[k+1]-q[k])*t)
    return np.array(xs)
Rc=[]
for nm in ('layers_her_left','layers_her_right'):
    P=E[nm+'__P']; off=E[nm+'__off']
    Rc+=[P[off[i]:off[i+1]] for i in range(len(off)-1)]
Rc=[q for q in Rc if fc(q)]
Gc=[gl[i] for i in gi]
Z=[-0.09,-0.105,-0.12,-0.14,-0.165]
fig,ax=plt.subplots(len(Z),2,figsize=(16,3.0*len(Z)))
for r,z in enumerate(Z):
    g=cross(Gc,z); h=cross(Rc,z)
    for c,(X,col,lab_) in enumerate(((g,'k','guides'),(h,'r','rendered hair'))):
        a=ax[r,c]
        if len(X): a.scatter(X[:,0]*1e3,X[:,1]*1e3,s=6 if c==0 else .3,c=col,alpha=1 if c==0 else .3)
        a.set_xlim(-130,130); a.set_ylim(-70,10); a.set_aspect('equal'); a.grid(alpha=.3); a.set_title('%s, section at z %d mm (top view: x across, y depth)'%(lab_,z*1e3),fontsize=9)
    # lock contrast: share of crossings in 2 mm bins holding the densest 30% of the area
    def contrast(X):
        if len(X)<10: return np.nan
        Hh,_=np.histogram(X[:,0],bins=np.arange(-0.13,0.13,0.002)); Hs=np.sort(Hh)[::-1]; return Hs[:int(len(Hs)*0.3)].sum()/Hh.sum()
    print('z %d: crossings guides %d render %d; share in densest 30%% of 2 mm columns: guides %.2f render %.2f'%(z*1e3,len(g),len(h),contrast(g),contrast(h)))
plt.tight_layout(); plt.savefig('sections.png',dpi=55)
