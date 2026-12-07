import numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O={k:np.load(f'/tmp/wf/ck/o_{k}.npz')['V'] for k in ['raw','jaw','taper','ball','round']}
V=O['raw']; fr=(V[:,2]>-45)&(V[:,1]<-5)&(V[:,1]>-70)&(V[:,0]>0)
steps=[('jaw','raw','jaw-angle narrowing'),('taper','jaw','chin taper'),('ball','taper','chin ball'),('round','ball','jaw rounding (last)'),('round','raw','all four together')]
fig,ax=plt.subplots(2,5,figsize=(26,10)); out={}
for i,(a,b,t) in enumerate(steps):
    D=O[a]-O[b]; m=np.linalg.norm(D,axis=1)
    P=O[a][fr]; s=ax[0,i].scatter(P[:,0],P[:,1],c=m[fr],s=0.3,cmap='magma',vmin=0,vmax=4); ax[0,i].set_title(t+': how far the skin moved (mm)'); ax[0,i].set_aspect('equal'); plt.colorbar(s,ax=ax[0,i],shrink=.7)
    # the warp's stretch across the face: change of the lateral move per mm of x, on a grid
    xs=np.arange(0,56,1.0); zs=np.arange(-68,-4,1.0); G=np.full((len(zs),len(xs)),np.nan)
    Vb=O[b][fr]; dx=D[fr,0]
    ix=np.clip(((Vb[:,0])/1.0).astype(int),0,len(xs)-1); iz=np.clip(((Vb[:,1]+68)/1.0).astype(int),0,len(zs)-1)
    S=np.zeros_like(G); C=np.zeros_like(G); np.add.at(S,(iz,ix),dx); np.add.at(C,(iz,ix),1); G=np.where(C>0,S/np.maximum(C,1),np.nan)
    st=np.gradient(G,axis=1); im=ax[1,i].imshow(st,origin='lower',extent=[0,56,-68,-4],cmap='coolwarm',vmin=-0.25,vmax=0.25); ax[1,i].set_title(t+': stretch across (+) / squeeze (-)'); plt.colorbar(im,ax=ax[1,i],shrink=.7)
    out[t]=dict(max_move=round(float(m[fr].max()),2),stretch_range=[round(float(np.nanmin(st)),3),round(float(np.nanmax(st)),3)])
for a in ax.ravel(): a.grid(alpha=.3)
plt.tight_layout(); plt.savefig('/mnt/project-files/face-sculpt-study/jaw_warp_footprints.png',dpi=55)
for k,v in out.items(): print(k,v)
