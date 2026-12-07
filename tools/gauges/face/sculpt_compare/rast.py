# Minimal orthographic z-buffer rasterizer (numpy), returns depth and normal maps -> clay shading.
import numpy as np
def rot_y(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def render(V,F,R,center,half,res=800):
    """V (n,3) y up, z toward camera at R=I. half: half-height of view (model units)."""
    P=(V-center)@R.T
    sc=res/(2*half)
    x=(P[:,0]*sc+res/2); y=(res/2-P[:,1]*sc); z=P[:,2]
    T=F
    x0,x1,x2=x[T[:,0]],x[T[:,1]],x[T[:,2]]
    y0,y1,y2=y[T[:,0]],y[T[:,1]],y[T[:,2]]
    z0,z1,z2=z[T[:,0]],z[T[:,1]],z[T[:,2]]
    e1=P[T[:,1]]-P[T[:,0]]; e2=P[T[:,2]]-P[T[:,0]]; N=np.cross(e1,e2); N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-12
    zb=np.full((res,res),-1e9); nb=np.zeros((res,res,3)); ib=np.full((res,res),-1); ba=np.zeros((res,res)); bb=np.zeros((res,res))
    xmin=np.clip(np.floor(np.minimum(np.minimum(x0,x1),x2)),0,res-1).astype(int)
    xmax=np.clip(np.ceil(np.maximum(np.maximum(x0,x1),x2)),0,res-1).astype(int)
    ymin=np.clip(np.floor(np.minimum(np.minimum(y0,y1),y2)),0,res-1).astype(int)
    ymax=np.clip(np.ceil(np.maximum(np.maximum(y0,y1),y2)),0,res-1).astype(int)
    den=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
    ok=(np.abs(den)>1e-12)&(xmax>=xmin)&(ymax>=ymin)
    w=(xmax-xmin+1); h=(ymax-ymin+1)
    # group triangles by bbox size to vectorize
    for bw in range(1,int(w[ok].max())+1 if ok.any() else 1):
        sel=np.where(ok&(np.maximum(w,h)==bw))[0]
        if len(sel)==0: continue
        oy,ox=np.mgrid[0:bw,0:bw]; ox=ox.ravel(); oy=oy.ravel()
        for ch in range(0,len(sel),200000//(bw*bw)+1):
            s=sel[ch:ch+200000//(bw*bw)+1]
            px=xmin[s,None]+ox[None]; py=ymin[s,None]+oy[None]
            cx=px+0.5; cy=py+0.5
            d=den[s,None]
            a=((y1[s,None]-y2[s,None])*(cx-x2[s,None])+(x2[s,None]-x1[s,None])*(cy-y2[s,None]))/d
            b=((y2[s,None]-y0[s,None])*(cx-x2[s,None])+(x0[s,None]-x2[s,None])*(cy-y2[s,None]))/d
            c=1-a-b
            m=(a>=-1e-6)&(b>=-1e-6)&(c>=-1e-6)&(px<res)&(py<res)
            zz=a*z0[s,None]+b*z1[s,None]+c*z2[s,None]
            ti=np.broadcast_to(s[:,None],px.shape)
            px=px[m];py=py[m];zz=zz[m];ti=ti[m];aa=a[m];bbb=b[m]
            o=np.argsort(zz)
            px,py,zz,ti,aa,bbb=px[o],py[o],zz[o],ti[o],aa[o],bbb[o]
            cur=zb[py,px]
            k=zz>cur
            zb[py[k],px[k]]=zz[k]; ib[py[k],px[k]]=ti[k]; ba[py[k],px[k]]=aa[k]; bb[py[k],px[k]]=bbb[k]
    global LAST_IB; LAST_IB=ib
    msk=ib>=0
    # smooth vertex normals interpolated by barycentrics
    VN=np.zeros_like(P); 
    for q in range(3): np.add.at(VN,T[:,q],np.cross(e1,e2))
    VN/=np.linalg.norm(VN,axis=1,keepdims=True)+1e-12
    t=ib[msk]; A=ba[msk][:,None]; B=bb[msk][:,None]
    n=A*VN[T[t,0]]+B*VN[T[t,1]]+(1-A-B)*VN[T[t,2]]; n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-12
    fl=(N[t]*n).sum(1)<0; n[fl]*=-1; fn=N[t].copy(); n[n[:,2]<0]=fn[n[:,2]<0]*np.sign(fn[n[:,2]<0,2:3])
    nb[msk]=n
    return zb,nb,msk
def clay(nb,msk,kind='clay'):
    L=np.array([-0.25,0.35,0.9]) if kind=='clay' else np.array([-0.55,0.6,0.58]); L/=np.linalg.norm(L)
    d=np.clip(nb@L,0,1); nz=np.clip(nb[...,2],0,1)
    v=0.28+0.55*d+0.17*nz**3 if kind=='clay' else 0.1+0.85*d**1.6
    img=np.stack([v*0.86,v*0.8,v*0.74],-1); img[~msk]=0.12
    return (np.clip(img,0,1)*255).astype(np.uint8)
