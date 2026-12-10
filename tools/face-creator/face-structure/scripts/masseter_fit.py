# Masseter fibres by the inverse method: axis = creator skin - (cover + half the ultrasound thickness) along the normal.
import numpy as np, trimesh, sys
sys.path.insert(0,'.'); from skull_complex import build, TISSUE
d=np.load('/tmp/wf/jw/ref_head.npz'); V=d['V'].astype(float); F=d['F']
key=np.round(V/0.01).astype(np.int64); _,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel()
nu=inv.max()+1; Vu=np.zeros((nu,3)); Vu[inv]=V; N=trimesh.Trimesh(Vu,inv[F],process=False).vertex_normals[inv]
COVER=4.0
# Ultrasound, women (Kaya? PMC7463001 pooled minus female offset): upper 14.7, middle 13.7, lower 10.1 mm thick
tops=[(92,40),(93,32),(94,24),(95,16)]; bots=[(31,28),(34,18),(37,8),(39,1)]
TH=[14.7,13.7,10.1]
out=[]
for (yt,zt),(yb,zb) in zip(tops,bots):
    nodes=[];rads=[]
    for f,th in zip([0.12,0.5,1.0],TH):
        y=yt+(yb-yt)*f; z=zt+(zb-zt)*f
        s=np.nonzero((V[:,0]>0)&(abs(V[:,1]-y)<1)&(abs(V[:,2]-z)<1))[0]; i=s[np.argmax(V[s,0])]
        r=th/2; a=V[i]-N[i]*(COVER+r); nodes.append(tuple(np.round(a,1))); rads.append(round(r,2))
    out.append((nodes,rads))
    P=np.array(nodes)[:,None,:]; b,_,_,bone=build(P,TISSUE)
    print(nodes,rads,'bone-gap',[round(float(bone['mandible'][k,0]-rads[k]),1) for k in range(3)],'zyg',[round(float(bone['zygoma'][k,0]-rads[k]),1) for k in range(3)])
