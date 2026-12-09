import json, numpy as np, sys
MM=219/8.6
def raster(P,I,x0,x1,z0,z1,res,buf,lab,L):
    W=buf.shape[1]; H=buf.shape[0]
    T=P[I]  # (n,3,3)
    xs=(T[:,:,0]-x0)/res; zs=(z1-T[:,:,1])/res; fs=T[:,:,2]
    keep=(xs.max(1)>=0)&(xs.min(1)<W)&(zs.max(1)>=0)&(zs.min(1)<H)
    for t in np.nonzero(keep)[0]:
        ax,bx,cx=xs[t]; az,bz,cz=zs[t]
        mnx=max(int(np.floor(min(ax,bx,cx))),0); mxx=min(int(np.ceil(max(ax,bx,cx))),W-1)
        mnz=max(int(np.floor(min(az,bz,cz))),0); mxz=min(int(np.ceil(max(az,bz,cz))),H-1)
        if mxx<mnx or mxz<mnz: continue
        gx,gz=np.meshgrid(np.arange(mnx,mxx+1)+0.5,np.arange(mnz,mxz+1)+0.5)
        d=(bz-cz)*(ax-cx)+(cx-bx)*(az-cz)
        if abs(d)<1e-12: continue
        l1=((bz-cz)*(gx-cx)+(cx-bx)*(gz-cz))/d; l2=((cz-az)*(gx-cx)+(ax-cx)*(gz-cz))/d; l3=1-l1-l2
        ins=(l1>=-1e-6)&(l2>=-1e-6)&(l3>=-1e-6)
        if not ins.any(): continue
        f=l1*fs[t,0]+l2*fs[t,1]+l3*fs[t,2]
        sub=buf[mnz:mxz+1,mnx:mxx+1]; sl=L[mnz:mxz+1,mnx:mxx+1]
        m=ins&(f>sub); sub[m]=f[m]; sl[m]=lab
def run(name,x0,x1,z0,z1,res=0.05):
    M=json.load(open(name+'.json'))
    W=int((x1-x0)/res); H=int((z1-z0)/res); buf=np.full((H,W),-1e9); L=np.zeros((H,W),np.int8)
    for m in M:
        if not m['vis']: continue
        P=np.array(m['pos']).reshape(-1,3)*MM; I=np.array(m['idx']).reshape(-1,3)
        raster(P,I,x0,x1,z0,z1,res,buf,2 if m['name'].startswith('eye') else 1,L)
    return L,buf
