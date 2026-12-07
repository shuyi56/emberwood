# preview: the base head's grid moved along its normals onto the face table (the same rule the Face Creator gets)
import sys,json,numpy as np; sys.path.insert(0,'/tmp/wf/ff'); sys.path.insert(0,'/tmp/wf/s')
from forms import mesh
from scipy.ndimage import map_coordinates
def skin(tab,base):
    Y=np.array(tab['y']); x0,z0,g=tab['x0'],tab['z0'],tab['g']
    P=base['P']*219.0; N=base['N']; zsn=float(base['zSn'])*219.0
    pb=np.stack([P[...,0],-P[...,1],P[...,2]-zsn],-1); n=np.stack([N[...,0],-N[...,1],N[...,2]],-1)
    def T(p): return map_coordinates(Y,[(p[...,2]-z0)/g,(np.abs(p[...,0])-x0)/g],order=1,mode='nearest')
    def gfun(d): p=pb+n*d[...,None]; return p[...,1]-T(p)
    f=np.clip(n[...,1],0,1); wf=np.clip((f-0.2)/0.3,0,1); wf=wf*wf*(3-2*wf)
    inb=(pb[...,2]>z0+2)&(pb[...,2]<z0+g*(Y.shape[0]-3))&(np.abs(pb[...,0])<x0+g*(Y.shape[1]-3))
    d0=np.zeros(pb.shape[:-1]); g0=gfun(d0); d1=-g0/np.maximum(f,0.25); 
    for _ in range(8):
        g1=gfun(d1); den=np.where(np.abs(g1-g0)>1e-6,g1-g0,1e-6); d2=d1-g1*(d1-d0)/den; d2=np.clip(d2,d1-6,d1+6); d0,g0,d1=d1,g1,d2
    D=np.where(inb,wf*np.clip(d1,-30,25),0.0)
    return pb+n*D[...,None],D
if __name__=='__main__':
    from rast import render,rot_y,clay; from PIL import Image,ImageDraw
    tab=json.load(open(sys.argv[1])); base=np.load('/tmp/wf/ff/base.npz'); pts,D=skin(tab,base); V,F=mesh(pts)
    rx=lambda a:(lambda c,s:np.array([[1,0,0],[0,c,-s],[0,s,c]]))(np.cos(np.radians(a)),np.sin(np.radians(a)))
    c=np.array([0,8,10.]); ims=[]
    for R,lab in [(rot_y(0),'front'),(rot_y(-35),'3/4'),(rot_y(-90),'side'),(rx(-55),'below')]:
        zb,nb,mk=render(V,F,R,c,105,560); im=Image.fromarray(clay(nb,mk,'key')); ImageDraw.Draw(im).text((5,5),lab,fill=(255,255,90)); ims.append(np.array(im))
    Image.fromarray(np.hstack(ims)).save(sys.argv[2]); print('D range',D.min().round(1),D.max().round(1))
