# Quick software draft of the whole Reference head with both built eyes, clay and colour, yaw 0, 35, 85 (not Blender).  python3 ref_face_draft.py OUT.png HEAD_WITH_EYES.npz
import numpy as np, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); from zbuf import raster
from scipy.ndimage import gaussian_filter
d=np.load(sys.argv[2]); E=np.load('/mnt/project-files/face-sculpt-study/eye-build/reference_eye_PL1_approved.npz'); o=d['o']
V=d['V'].astype(float); F=d['F']
B=E['ballV'].astype(float); ang=E['ballAng']; lim=float(E['limbus']); pup=float(E['pupil'])
# ball triangles split by colour: pupil 4, iris 5, sclera 2
fa=ang[E['ballF']].mean(1); bl=np.where(fa<pup,4,np.where(fa<lim,5,2))
parts=[(V,F,1)]
for s in (1,-1):
    Q=B*[s,1,1]+o*[s,1,1]; FF=E['ballF'] if s==1 else E['ballF'][:,::-1]
    for lab in (2,4,5): parts.append((Q,FF[bl==lab],lab))
    C=E['carV'].astype(float)*[s,1,1]+o*[s,1,1]; parts.append((C,E['carF'],3))
views=[(0,(-105,105,-5,205)),(35,(-80,130,-5,205)),(85,(-60,150,-5,205))]
res=0.25; fig,axs=plt.subplots(2,3,figsize=(24,17))
for c,(yaw,(x0,x1,y0,y1)) in enumerate(views):
    a=np.radians(yaw); Ry=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
    b=np.full((int((y1-y0)/res),int((x1-x0)/res)),-1e9); L=np.zeros(b.shape,np.int8)
    for P,FF,lab in parts: raster((P-[0,70,0])@Ry.T+[0,70,0],FF,x0,x1,y0,y1,res,b,lab,L)
    bb=np.where(L>0,b,np.nan); bf=gaussian_filter(np.nan_to_num(bb,nan=-400),0.8)
    gy,gx=np.gradient(bf,res); n=np.stack([-gx,gy,np.ones_like(gx)],-1); n/=np.linalg.norm(n,axis=-1,keepdims=True)
    l1=np.array([-0.45,0.55,0.70]); l1/=np.linalg.norm(l1); l2=np.array([0.6,0.1,0.8]); l2/=np.linalg.norm(l2)
    dif=np.clip((n*l1).sum(-1),0,1); fil=np.clip((n*l2).sum(-1),0,1)
    for r,look in enumerate(['clay','colour']):
        if look=='clay': base={1:(.72,.72,.70),2:(.80,.80,.78),3:(.72,.72,.70),4:(.80,.80,.78),5:(.80,.80,.78)}
        else: base={1:(.80,.60,.50),2:(.86,.84,.80),3:(.80,.48,.46),4:(.04,.04,.04),5:(.42,.38,.14)}
        img=np.zeros(b.shape+(3,))+0.32
        for lab,col in base.items():
            m=L==lab; sh=(0.22+0.70*dif[m]+0.18*fil[m])[:,None]; img[m]=np.array(col)*sh
        axs[r,c].imshow(np.clip(img,0,1),extent=[x0,x1,y0,y1]); axs[r,c].axis('off'); axs[r,c].set_title('%s, yaw %d'%(look,yaw),fontsize=14)
plt.suptitle('Reference face, skull-skin head with both joined eyes (quick software draft, not Blender)',fontsize=16)
plt.tight_layout(); plt.savefig(sys.argv[1],dpi=55)
