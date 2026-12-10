# Lay the skin over the skull complex: along each vertex's normal, the new skin is where smin(old skin moved in by
# python3 skull_skin.py OUT.npz CORE HEAD.npz   (HEAD.npz: V, F of the creator head in mm, x across, y up, z forward; the Reference: dumped from the creator page)
# CORE, the complex's tissue-offset skin) crosses zero, so the skin follows the bones and muscles where they stand out
# and sinks by CORE where nothing holds it out (the sculptor's carving back between the masses).
import numpy as np, sys, json, trimesh
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from skull_complex import build, TISSUE, smin, PUP, carve
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def weight(P):
    x=np.abs(P[:,0]); y=P[:,1]; z=P[:,2]
    w=ss(14,30,x)*ss(-6,14,y)*ss(-40,-12,z)*ss(150,125,y)
    # leave the eyes' lids and the brow's inner part alone: inside the orbit opening scaled 0.85
    qx=(x-PUP[0]-1.5)/19; qy=(y-PUP[1]-1.5)/16.5; r=(np.abs(qx)**2.6+np.abs(qy)**2.6)**(1/2.6)
    w*=ss(1.0,1.7,r)      # (the lids and the skin just round them follow the old surface; the change grows over 0.7 of the opening's radius)
    # the mouth's mound: the lips and the corners stay
    w*=1-ss(1.25,0.6,np.hypot((x)/30.0,(y-48)/18.0))*ss(55,80,z)      # (faded over a wide band: a narrow edge printed a line across the cheek)
    # the midface's front (beside the nose and the mouth: the cheek's front, the nasolabial fold) stays as sculpted
    w*=1-(1-ss(30,44,x))*ss(50,66,z)*ss(22,40,y)*ss(112,96,y)
    return w
def run(V,F,T,CORE,out=None):
    # weld coincident points so normals and smoothing see one surface (the export repeats points along seams)
    key=np.round(V/0.01).astype(np.int64); _,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
    nu=inv.max()+1; Vu=np.zeros((nu,3)); Vu[inv]=V; Fu=inv[F]
    m=trimesh.Trimesh(Vu,Fu,process=False); N=m.vertex_normals[inv]
    w=weight(V); idx=np.nonzero(w>0.01)[0]; V2=V.copy(); disp=np.zeros(len(V))
    ts=np.arange(-14,14.01,0.25)
    for c in range(0,len(idx),4000):
        ii=idx[c:c+4000]; P=V[ii][:,None,:]+N[ii][:,None,:]*ts[None,:,None]
        _,s,_,_=build(P,T)
        # the old skin and the complex joined by the plain minimum: a smooth minimum stands k/4 proud of both where they
        # meet (Quilez), and with the parts set on the creator's skin by their CT depths that put a 1.5 mm ridge along the
        # cheekbone (John 2026-12-10, shadows on the cheek's front). The 30 smoothing passes below round the join instead.
        f=np.minimum(ts[None,:]+CORE*carve(P), s)
        f=np.where(np.isfinite(f),f,ts[None,:])
        # the crossing nearest the old skin (t = 0): with the masseter over the ramus a ray can cross the field twice,
        # and taking the innermost crossing on some points and the outer one on their neighbours made the jaw's lumps
        sg=np.sign(f); cr=(sg[:,:-1]<=0)&(sg[:,1:]>0); tm=0.5*(ts[:-1]+ts[1:])
        dist=np.where(cr,np.abs(tm)[None,:],1e9); j=np.argmin(dist,axis=1); ok=cr[np.arange(len(ii)),j]
        f0=f[np.arange(len(ii)),j]; f1=f[np.arange(len(ii)),j+1]; t0=ts[j]; t1=ts[j+1]
        tt=np.where(ok, t0+(t1-t0)*(-f0)/np.maximum(f1-f0,1e-9), 0.0)
        disp[ii]=w[ii]*tt
    # ease the displacement over the mesh (Laplacian, 30 passes) so no step shows where the weight fades
    import scipy.sparse as sp
    E=np.r_[Fu[:,[0,1]],Fu[:,[1,2]],Fu[:,[2,0]]]; n=nu; du=np.zeros(nu); cu=np.zeros(nu); np.add.at(du,inv,disp); np.add.at(cu,inv,1); disp=du/np.maximum(cu,1)
    A=sp.coo_matrix((np.ones(len(E)*2),(np.r_[E[:,0],E[:,1]],np.r_[E[:,1],E[:,0]])),shape=(n,n)).tocsr(); A.data[:]=1
    deg=np.asarray(A.sum(1)).ravel(); 
    for _ in range(30): disp=0.5*disp+0.5*(A@disp)/np.maximum(deg,1)
    disp=disp[inv]
    V2=V+N*disp[:,None]
    return V2,disp,w
if __name__=='__main__':
    d=np.load(sys.argv[3] if len(sys.argv)>3 else 'ref_head.npz'); V=d['V'].astype(float); F=d['F']
    CORE=float(sys.argv[2]) if len(sys.argv)>2 else 3.0
    V2,disp,w=run(V,F,TISSUE,CORE)
    np.savez_compressed(sys.argv[1],V=V2,F=F,disp=disp,w=w)
    print('moved %d verts; disp %.1f..%.1f mm'%((np.abs(disp)>0.05).sum(),disp.min(),disp.max()))
