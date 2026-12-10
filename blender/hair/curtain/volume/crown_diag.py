import sys, json, numpy as np
sys.path.insert(0,'/home/user/emberwood/blender/hair/curtain'); sys.path.insert(0,'/home/user/emberwood/blender/hair/curtain/volume')
import lift_field as LF; GD=LF.GD
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P='/mnt/project-files/hair-rebuild/curtain-bangs/'
V=GD.load_head(P+'headmesh.json.gz')[0][0]*GD.M_PER_HH*1000
HC=np.array(GD.HC)*GD.M_PER_HH*1000
d=dict(np.load(P+'foundations-v/smooth-guides.npz')); G=d['guides']*1000; R=d['roots']*1000; p=d['part']; sd=d['side']
crown=np.array([1.5,72,208.8])
pts=[];own=[]
for i in range(len(G)):
    g=G[i][~np.isnan(G[i][:,0])]; pts.append(g); own.append(np.full(len(g),i))
pts=np.concatenate(pts); own=np.concatenate(own)
# 1. height of hair above the scalp over the top: radial outer hair distance minus scalp radial distance
top=V[V[:,2]>150]
dirs=(top-HC)/np.linalg.norm(top-HC,axis=1)[:,None]
pr=pts-HC; prn=np.linalg.norm(pr,axis=1); pu=pr/prn[:,None]
tr=cKDTree(pu)
H=np.full(len(top),np.nan)
for k,(u,v) in enumerate(zip(dirs,top)):
    idx=tr.query_ball_point(u,0.025)   # ~5 mm cone at 200 mm radius
    if idx: H[k]=prn[idx].max()-np.linalg.norm(v-HC)
fig=plt.figure(figsize=(20,11))
a=fig.add_subplot(2,3,1); sc=a.scatter(top[:,0],top[:,1],c=np.clip(H,0,25),s=6,cmap='viridis'); a.set_aspect('equal'); a.invert_yaxis()
a.scatter(*crown[:2],marker='x',c='r',s=80); plt.colorbar(sc,ax=a,label='hair over scalp, mm')
bare=(H<3)|np.isnan(H); a.scatter(top[bare,0],top[bare,1],s=6,c='m'); a.set_title(f'Top view: hair thickness over scalp (magenta < 3 mm: {bare.sum()} of {len(top)} verts)\nred x = crown point used by the flow rule; face at top')
# 2. top view: the first 20 mm of every top guide, coloured by heading (sideways vs backward)
a=fig.add_subplot(2,3,2); a.scatter(top[::4,0],top[::4,1],s=0.3,c='#ddd')
for i in np.where((p==1)&(R[:,2]>185))[0]:
    g=G[i][~np.isnan(G[i][:,0])][:25]; v=g[-1]-g[0]; hdg=np.degrees(np.arctan2(v[1],abs(v[0])))
    a.plot(g[:,0],g[:,1],c=plt.cm.coolwarm((hdg+90)/180),lw=0.8)
a.scatter(*crown[:2],marker='x',c='k',s=80); a.set_aspect('equal'); a.invert_yaxis()
a.set_title('Top view, first 25 mm of each top guide\nblue = combed forward, grey = sideways, red = back; x = crown')
res={}
# 3. transverse cuts behind the vertex
for j,y in enumerate((20,45,72)):
    a=fig.add_subplot(2,3,4+j); xb=np.arange(-60,61,1.5)
    sl=pts[np.abs(pts[:,1]-y)<2]; hs=V[np.abs(V[:,1]-y)<2.5]
    a.scatter(sl[:,0],sl[:,2],s=0.5,c=np.where(sd[own[np.abs(pts[:,1]-y)<2]]>0,'#b5651d','#3b6ea5'))
    a.scatter(hs[:,0],hs[:,2],s=1,c='k')
    a.set_aspect('equal'); a.set_ylim(hs[:,2].max()-60,hs[:,2].max()+30); a.set_title(f'Cut across the head at y={y} mm (brown/blue = side of part)')
# 4. flow direction of top hair: heading of the first 20 mm
a=fig.add_subplot(2,3,3)
m=(p==1)&(R[:,2]>200)
hd=[]
for i in np.where(m)[0]:
    g=G[i][~np.isnan(G[i][:,0])]; L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(g,axis=0),axis=1))]; k=np.searchsorted(L,20); v=g[min(k,len(g)-1)]-g[0]
    hd.append(np.degrees(np.arctan2(v[1],abs(v[0]))))
hd=np.array(hd); a.scatter(R[m,1],hd,s=4); a.axhline(0,c='k',lw=0.5)
a.set_xlabel('root y mm (face -)'); a.set_ylabel('heading over first 20 mm: 0 = sideways, +90 = backward'); a.set_title('Which way the top hair is combed')
res['heading_by_root_y']={f'{lo}..{lo+40}':round(float(np.median(hd[(R[m,1]>=lo)&(R[m,1]<lo+40)])),0) for lo in (-80,-40,0,40) if ((R[m,1]>=lo)&(R[m,1]<lo+40)).any()}
res['bare_top_verts']=int(bare.sum()); res['top_verts']=len(top)
plt.tight_layout(); plt.savefig(P+'foundations-v/crown-diagnosis.png',dpi=80); print(json.dumps(res))
