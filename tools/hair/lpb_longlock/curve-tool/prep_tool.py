import sys,json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from scipy.ndimage import minimum_filter
sys.path.insert(0,'/home/user/emberwood/tools/hair'); import low_pony_bangs as B
MM=B.MM; V,Fc=B.load_skin(-0.5); V=V/MM
T=V[Fc]; n=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-12
Ld=np.array([0.35,-0.8,0.5]); Ld/=np.linalg.norm(Ld)
def bg(view,out):
    if view=='front': keep=n[:,1]<0; P=T[:,:,[0,2]]; d=T[:,:,1].mean(1); order_desc=True
    else: keep=n[:,0]>0; P=np.stack([-T[:,:,1],T[:,:,2]],2); d=-T[:,:,0].mean(1); order_desc=True
    sh=np.clip(np.clip(n@(Ld if view=='front' else np.array([0.6,-0.3,0.5])/np.linalg.norm([0.6,-0.3,0.5])),0,1)*0.65+0.3,0,1)
    o=np.argsort(d[keep])[::-1]
    fig=plt.figure(figsize=(4.8,6),dpi=150); ax=fig.add_axes([0,0,1,1]); ax.set_facecolor('#8a8a8a')
    ax.add_collection(PolyCollection(P[keep][o],facecolors=np.repeat(sh[keep][o,None],3,1)*np.array([0.93,0.92,0.9]),edgecolors='none',antialiased=False))
    ax.set_xlim(-120,120); ax.set_ylim(-70,230); ax.axis('off'); fig.savefig(out,facecolor='#8a8a8a'); plt.close(fig)
bg('front','/tmp/curvetool/front.png'); bg('side','/tmp/curvetool/side.png')
# head depth (front-most y per 2 mm cell) for occlusion
gx=np.arange(-120,120,2); gz=np.arange(-70,230,2); D=np.full((len(gz),len(gx)),999.0)
ix=np.clip(((V[:,0]+120)/2).astype(int),0,len(gx)-1); iz=np.clip(((V[:,2]+70)/2).astype(int),0,len(gz)-1)
np.minimum.at(D,(iz,ix),V[:,1]); D=minimum_filter(D,3)
Z=np.load('r54/lines.npz'); st=np.r_[0,np.cumsum(Z['n'])]; X=Z['P']/MM
reg=json.load(open('r40d/regrow.json'))['locks']
strands=[]
for i in reg:
    Q=X[st[i]:st[i+1]]; a=np.r_[0,np.cumsum(np.linalg.norm(np.diff(Q,axis=0),axis=1))]
    s=np.linspace(0,a[-1],140); R=np.stack([np.interp(s,a,Q[:,c]) for c in range(3)],1)
    strands.append(np.round(R,1).tolist())
data=dict(strands=strands,depth=dict(x0=-120,z0=-70,step=2,w=len(gx),h=len(gz),d=np.round(np.clip(D,-127,127)).astype(int).ravel().tolist()),
          ring=dict(z=[54.3,28.3,-3.7,-53.7],x=[61.2,43.5,75.1,50.1],seg=[[9,0.6,0.55],[12,0.35,0.45],[8,0.3,0.35]]),
          frame=dict(xmin=-120,xmax=120,zmin=-70,zmax=230))
json.dump(data,open('/tmp/curvetool/data.json','w'),separators=(',',':'))
import os; print({f:os.path.getsize('/tmp/curvetool/'+f) for f in os.listdir('/tmp/curvetool')})
