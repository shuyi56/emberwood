# Clay raster views (yaw 0, 35, 80) of a head with the built eyes.  python3 ref_eye_clay.py OUT.png A.npz ...
import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from zbuf import raster
out=sys.argv[1]; fs=sys.argv[2:]
def parts(fn):
    d=np.load(fn); V=d['V'].astype(float); F=d['F']; P=[(V,F,1)]
    if 'ballV' in d.files:
        o=d['o']
        for s in (1,-1):
            for kv,kf,lab in (('ballV','ballF',2),('carV','carF',3)):
                Q=d[kv].astype(float).copy(); Q[:,0]*=s; Q+=o*[s,1,1]; P.append((Q,d[kf] if s==1 else d[kf][:,::-1],lab))
    return P
views=[(0,(-5,60,90,140)),(35,(5,70,90,140)),(80,(30,100,85,145))]
fig,axs=plt.subplots(len(fs),3,figsize=(21,5.2*len(fs))); axs=np.atleast_2d(axs)
for r,fn in enumerate(fs):
    PP=parts(fn)
    for c,(yaw,(x0,x1,y0,y1)) in enumerate(views):
        a=np.radians(yaw); Ry=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]); res=0.1
        b=np.full((int((y1-y0)/res),int((x1-x0)/res)),-1e9); L=np.zeros(b.shape,np.int8)
        for V,F,lab in PP: raster((V-[0,70,0])@Ry.T+[0,70,0],F,x0,x1,y0,y1,res,b,lab,L)
        bb=np.where(L>0,b,np.nan); gy,gx=np.gradient(bb,res); n=np.stack([-gx,gy,np.ones_like(gx)],-1); n/=np.linalg.norm(n,axis=-1,keepdims=True)
        l1=np.array([-0.45,0.55,0.70]); l1/=np.linalg.norm(l1); sh=0.12+0.8*np.clip((n*l1).sum(-1),0,1)
        img=np.dstack([sh]*3); img[L==2]*=[0.92,0.95,1.0]; img[L==3]*=[1.0,0.75,0.75]; img[L==0]=0.18
        axs[r,c].imshow(np.clip(np.nan_to_num(img),0,1),extent=[x0,x1,y0,y1]); axs[r,c].set_title('%s yaw %d'%(fn.split('/')[-1],yaw))
plt.tight_layout(); plt.savefig(out,dpi=int(__import__('os').environ.get('DPI','55')))
