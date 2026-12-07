# Taubin smoothing of the marching-cubes mesh: takes out the clay grain's terraces without shrinking the form
import numpy as np, scipy.sparse as sp
def taubin(V,F,it=12,lam=0.5,mu=-0.53):
    n=len(V); e=np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]); A=sp.coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n,n)).tocsr(); A=((A+A.T)>0).astype(float)
    d=np.asarray(A.sum(1)).ravel(); d[d==0]=1; W=sp.diags(1/d)@A; V=V.copy()
    for _ in range(it):
        V=V+lam*(W@V-V); V=V+mu*(W@V-V)
    return V
if __name__=='__main__':
    import sys; d=np.load(sys.argv[1]); np.savez(sys.argv[2],V=taubin(d['V'],d['F'],int(sys.argv[3]) if len(sys.argv)>3 else 12),F=d['F'])
