# The face as anatomical forms (mm). Frame: x across, y forward (from the head's axis), z up from the subnasale.
# skin = the first hit, coming in along the base head's normal, of  smin(core, union of forms);  core = base carved back
# by C inside the face mask, so outside the mask the head is the base head unchanged.
import sys,json,numpy as np
MM=219.0
def smin(a,b,k):
    if k<=0: return np.minimum(a,b)
    h=np.maximum(k-np.abs(a-b),0)/k; return np.minimum(a,b)-h*h*k*0.25
def smax(a,b,k): return -smin(-a,-b,k)
def rotm(r):
    rx,ry,rz=np.radians(r); cx,sx,cy,sy,cz,sz=np.cos(rx),np.sin(rx),np.cos(ry),np.sin(ry),np.cos(rz),np.sin(rz)
    Rx=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]]); Ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]]); Rz=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    return Rz@Ry@Rx
def sd_ell(p,f):
    q=(p-np.array(f['c']))@rotm(f.get('rot',[0,0,0])); r=np.array(f['r'],float)
    k0=np.linalg.norm(q/r,axis=-1); k1=np.linalg.norm(q/(r*r),axis=-1)+1e-9
    return k0*(k0-1)/k1
def sd_chain(p,f):
    pts=np.array(f['pts'],float); d=None
    for a,b in zip(pts[:-1],pts[1:]):
        ab=b[:3]-a[:3]; t=np.clip(((p-a[:3])@ab)/(ab@ab),0,1)
        dd=np.linalg.norm(p-a[:3]-t[...,None]*ab,axis=-1)-(a[3]+t*(b[3]-a[3]))
        d=dd if d is None else np.minimum(d,dd)
    return d
SD={'ell':sd_ell,'chain':sd_chain}
def forms_sd(p,forms):
    S=np.full(p.shape[:-1],1e9); pm=p*np.array([-1,1,1])
    for f in forms:
        if f.get('off'): continue
        d=SD[f['t']](p,f)
        if f.get('pair'): d=smin(d,SD[f['t']](pm,f),f.get('ks',f['k']))
        S=smax(S,-d,f['k']) if f.get('sub') else smin(S,d,f['k'])
    return S
def mask(pb,M):
    sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
    return sm(M['top'][1],M['top'][0],pb[...,2])*sm(M['bot'][1],M['bot'][0],pb[...,2])*sm(M['side'][1],M['side'][0],pb[...,1])
def skin(base,spec,full=False):
    P=base['P']*MM; N=base['N'].copy(); zsn=float(base['zSn'])*MM
    pb=np.stack([P[...,0],-P[...,1],P[...,2]-zsn],-1); n=np.stack([N[...,0],-N[...,1],N[...,2]],-1)
    m=mask(pb,spec['mask']); C=spec['core']['C']; kc=spec['core']['k']; Cs=spec['core'].get('Cs',C)
    fz=np.clip((n[...,1]-0.15)/0.55,0,1); fz=fz*fz*(3-2*fz); Cr=Cs+(C-Cs)*fz
    ts=np.arange(spec['core'].get('tmax',30),-C-1.01,-1.0)
    sel=(pb[...,1]>-5)&(pb[...,2]>-95)&(pb[...,2]<110); pbs=pb[sel]; ns=n[sel]; cs=(Cr*m)[sel]
    def S(t): return smin(t+cs,forms_sd(pbs+ns*t[...,None],spec['forms']),kc)
    d=np.zeros(len(pbs)); prev=S(np.full(len(pbs),ts[0])); done=np.zeros(len(pbs),bool); tp=ts[0]
    for t in ts[1:]:
        cur=S(np.full(len(pbs),t)); hit=(~done)&(prev>0)&(cur<=0)
        d[hit]=t+(tp-t)*(-cur[hit])/(prev[hit]-cur[hit]+1e-12); done|=hit; prev=cur; tp=t
    d[~done]=-cs[~done]
    for _ in range(2):      # secant polish
        e=0.05; s0=S(d); s1=S(d+e); g=(s1-s0)/e; ok=np.abs(g)>0.2; d[ok]-=np.clip(s0[ok]/g[ok],-0.5,0.5)
    D=np.zeros(pb.shape[:-1]); D[sel]=d
    B_=spec.get('blend'); 
    if B_: D=D*mask(pb,B_)
    out=pb+n*D[...,None]
    return (out,D,m,pb,n) if full else out
def mesh(pts):
    NR,NS=pts.shape[:2]; V=np.stack([pts[...,0],pts[...,2],pts[...,1]],-1).reshape(-1,3)   # x, up, forward
    i=np.arange(NR-1)[:,None]*NS+np.arange(NS)[None,:]; j=np.arange(NR-1)[:,None]*NS+(np.arange(NS)[None,:]+1)%NS
    F=np.concatenate([np.stack([i,j,j+NS],-1).reshape(-1,3),np.stack([i,j+NS,i+NS],-1).reshape(-1,3)])
    return V,F
if __name__=='__main__':
    sys.path.insert(0,'/tmp/wf/s'); from rast import render,rot_y,clay; from PIL import Image,ImageDraw
    spec=json.load(open(sys.argv[1])); out=sys.argv[2]; base=np.load('/tmp/wf/ff/base.npz')
    pts,D,m,pb,n=skin(base,spec,True); np.savez(out.replace('.png','.npz'),pts=pts,D=D,m=m)
    V,F=mesh(pts); rx=lambda a:(lambda c,s:np.array([[1,0,0],[0,c,-s],[0,s,c]]))(np.cos(np.radians(a)),np.sin(np.radians(a)))
    c=np.array([0,12,40.]); ims=[]
    VIEWS=[(rot_y(0),'front','key'),(rot_y(-35),'3/4','key'),(rot_y(-90),'side','key'),(rot_y(0),'front flat','clay'),(rot_y(-60),'60','key'),(rx(-55),'below','key'),(rx(40),'above','key')]
    if len(sys.argv)>3: VIEWS=[VIEWS[int(q)] for q in sys.argv[3].split(',')]
    c=np.array([0,8,10.]) if len(sys.argv)>3 else c; HALF=105 if len(sys.argv)>3 else 118; RES=560 if len(sys.argv)>3 else 420
    for R,lab,kind in VIEWS:
        zb,nb,mk=render(V,F,R,c@np.eye(3),HALF,RES); im=Image.fromarray(clay(nb,mk,kind)); ImageDraw.Draw(im).text((5,5),lab,fill=(255,255,90)); ims.append(np.array(im))
    Image.fromarray(np.hstack(ims)).save(out); print('saved',out,'d range',D.min().round(1),D.max().round(1))
