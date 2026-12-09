# clay views of a head (x across, y up, z forward): python3 clay.py OUT.png A.npz [B.npz ...]   (rows: files; cols: front, 3/4, side)
import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from zbuf import raster
out=sys.argv[1]; fs=sys.argv[2:]; YAWS=[0,35,80]
fig,axs=plt.subplots(len(fs),3,figsize=(15,6.2*len(fs))); axs=np.atleast_2d(axs)
for r,fn in enumerate(fs):
    d=np.load(fn); V=d['V'].astype(float); F=d['F']
    for c,yaw in enumerate(YAWS):
        a=np.radians(yaw); Ry=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
        W_=(V-[0,70,0])@Ry.T+[0,70,0]
        x0,x1,y0,y1,res=-95,95,-15,175,0.3
        b=np.full((int((y1-y0)/res),int((x1-x0)/res)),-1e9); L=np.zeros(b.shape,np.int8); raster(W_,F,x0,x1,y0,y1,res,b,1,L)
        bb=np.where(L>0,b,np.nan); gy,gx=np.gradient(bb,res); n=np.stack([-gx,gy,np.ones_like(gx)],-1); n/=np.linalg.norm(n,axis=-1,keepdims=True)
        l1=np.array([-0.45,0.55,0.70]); l1/=np.linalg.norm(l1); l2=np.array([0.6,0.1,0.8]); l2/=np.linalg.norm(l2)
        sh=0.12+0.68*np.clip((n*l1).sum(-1),0,1)+0.2*np.clip((n*l2).sum(-1),0,1)
        img=np.where(L>0,np.nan_to_num(sh),0.18)
        axs[r,c].imshow(img,cmap='gray',vmin=0,vmax=1,extent=[x0,x1,y0,y1]); axs[r,c].set_xlim(-90,90); axs[r,c].set_ylim(-10,165); axs[r,c].axis('off')
        axs[r,c].set_title('%s  yaw %d'%(fn.split('/')[-1],yaw))
plt.tight_layout(); plt.savefig(out,dpi=int(__import__("os").environ.get("DPI","55")))
