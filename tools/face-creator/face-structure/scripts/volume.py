# Stage 2: the warped sculpt as a signed-distance volume (clay), cached on the mesh's hash.
# Distance: to the plane of the nearest surface sample, signed by its normal; kept in a band round the surface.
import sys,hashlib,os,time,numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import binary_dilation,distance_transform_edt
H=0.75; LO=np.array([-108.0,-112.0,-205.0]); HI=np.array([108.0,178.0,42.0])      # x, up, forward (mm)
def build(src='/tmp/wf/ff/vol_in.npz',band=5.0):
    d=np.load(src); V,F=d['V'],d['F']; key=hashlib.sha1(V.tobytes()+F.tobytes()+str((H,band,LO.tolist(),HI.tolist())).encode()).hexdigest()[:12]; out=f'/tmp/wf/ff/cache/vol_{key}.npy'
    if os.path.exists(out): return np.load(out,mmap_mode='r'),key
    t=time.time(); os.makedirs('/tmp/wf/ff/cache',exist_ok=True)
    tri=V[F]; fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); ar=np.linalg.norm(fn,axis=1)+1e-12; fn/=ar[:,None]
    # samples: face centroids and vertices (vertex normals area-weighted); big faces get extra points
    vn=np.zeros_like(V); [np.add.at(vn,F[:,q],fn*ar[:,None]) for q in range(3)]; vn/=np.linalg.norm(vn,axis=1,keepdims=True)+1e-12
    P=[V,tri.mean(1)]; Nn=[vn,fn]; big=ar>0.5
    for wts in ([.6,.2,.2],[.2,.6,.2],[.2,.2,.6]): P.append((tri[big]*np.array(wts)[None,:,None]).sum(1)); Nn.append(fn[big])
    P=np.vstack(P); Nn=np.vstack(Nn); n=np.ceil((HI-LO)/H).astype(int)+1
    occ=np.zeros(n,bool); ijk=np.round((P-LO)/H).astype(int); ok=((ijk>=0)&(ijk<n)).all(1); occ[tuple(ijk[ok].T)]=True
    bandm=distance_transform_edt(~occ)<=band/H+1
    idx=np.argwhere(bandm); pts=LO+idx*H; tree=cKDTree(P); dist,nn=tree.query(pts,k=3,workers=-1)
    w=1/(dist+0.05); sd=(((pts[:,None,:]-P[nn])*Nn[nn]).sum(2)*w).sum(1)/w.sum(1)
    # far from every sample's plane footprint, fall back to the plain distance with the plane's sign
    sd=np.where(dist[:,0]>1.5*H,np.sign(sd)*np.maximum(np.abs(sd),0.7*dist[:,0]),sd)
    vol=np.full(n,np.nan,np.float32); vol[tuple(idx.T)]=np.clip(sd,-band,band)
    # outside the band: the sign of the nearest band voxel
    _,ind=distance_transform_edt(np.isnan(vol),return_indices=True); vol=np.where(np.isnan(vol),np.sign(vol[tuple(ind)])*band,vol).astype(np.float32)
    np.save(out,vol); print('volume',n,'built in %.0f s'%(time.time()-t)); return vol,key
def grid_axes(shape): return [LO[k]+np.arange(shape[k])*H for k in range(3)]
def to_mesh(vol,step=1):
    from skimage.measure import marching_cubes
    v,f,_,_=marching_cubes(np.asarray(vol),0.0,spacing=(H,H,H),step_size=step); return v+LO,f[:,::-1]
if __name__=='__main__':
    vol,key=build(); print(key,vol.shape); t=time.time(); V,F=to_mesh(vol); print('mesh',len(V),len(F),'%.0f s'%(time.time()-t)); np.savez('/tmp/wf/ff/vol_mesh0.npz',V=V,F=F)
