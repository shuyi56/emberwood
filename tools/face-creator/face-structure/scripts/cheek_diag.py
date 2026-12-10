import numpy as np, sys, trimesh, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import skull_complex as sc
A=np.load('/tmp/wf/jw/ref_head.npz'); V0=A['V']; F=A['F']
N10=np.load('/tmp/wf/sk2/new10.npz'); N13=np.load('/tmp/wf/sk2/new13.npz')
m=(V0[:,0]>20)&(V0[:,1]>20)&(V0[:,1]<115)&(V0[:,2]>-15)
P=N10['V'][m]
_,s,parts,_=sc.build(P[None],sc.TISSUE); names=[k for k in parts if k!='orbit']
d=np.stack([parts[k][0] for k in names],-1); own=np.argmin(d,-1); gap=np.sort(d,-1)
fig,ax=plt.subplots(2,3,figsize=(24,15))
a=ax[0,0]; sc_=a.scatter(V0[m,2],V0[m,1],c=N10['disp'][m],cmap='RdBu_r',vmin=-4,vmax=4,s=3); plt.colorbar(sc_,ax=a,label='skin moved, mm (red out, blue in)'); a.set_title('side view (forward to the left is the face): the rendered face, how far the skin moved'); a.invert_xaxis(); a.set_aspect('equal'); a.set_xlabel('forward z'); a.set_ylabel('up y')
a=ax[0,1]; cols=plt.cm.tab10(np.arange(len(names))); a.scatter(V0[m,2],V0[m,1],c=cols[own],s=3)
for i,n in enumerate(names): a.scatter([],[],c=[cols[i]],label=n)
a.legend(); a.set_title('which part holds the skin out'); a.invert_xaxis(); a.set_aspect('equal')
# carve field on the skin
cv=sc.carve(V0[m][None])[0]*1.0
a=ax[0,2]; sc_=a.scatter(V0[m,2],V0[m,1],c=cv,cmap='viridis',s=3); plt.colorbar(sc_,ax=a,label='carve weight (sink where unsupported), as built for the render'); a.set_title('carve field'); a.invert_xaxis(); a.set_aspect('equal')
for j,y in enumerate((52,64,78)):
    a=ax[1,j]
    for M_,c,l in ((A,'0.6','creator original'),(N10,'k','rendered (new10)'),(N13,'tab:red','in progress (new13)')):
        mm=trimesh.Trimesh(np.asarray(M_['V'],float),F,process=False)
        for seg in trimesh.intersections.mesh_plane(mm,[0,1,0],[0,y,0]):
            if seg[:,0].min()>10: a.plot(seg[:,2],seg[:,0],c=c,lw=1.5)
        a.plot([],[],c=c,label=l)
    a.set_xlim(85,-5); a.set_ylim(15,75); a.set_aspect('equal'); a.grid(alpha=.3); a.set_title('horizontal cut at y %d (mouth 48, nose base 76): x out vs z forward'%y); a.set_xlabel('forward z'); a.set_ylabel('out x'); a.legend()
plt.tight_layout(); plt.savefig('/mnt/project-files/face-sculpt-study/cheek_two_hollows_diagnosis.png',dpi=50)
# numbers along a line across the cheek at y 64: skin moved by z
row=m&(np.abs(V0[:,1]-64)<1.0)&(V0[:,0]>40)
q=np.argsort(V0[row,2]); zz=V0[row,2][q]; dd=N10['disp'][row][q]; oo=own[(np.abs(V0[m,1]-64)<1.0)&(V0[m,0]>40)][q]
for z_ in range(0,70,4):
    k=np.argmin(abs(zz-z_)); print('z %d disp %+.2f owner %s'%(z_,dd[k],names[oo[k]]))
