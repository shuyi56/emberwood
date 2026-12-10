import numpy as np, trimesh, sys
from scipy.interpolate import griddata
x0,x1,y0,y1,res=-48,48,15,105,0.25
xs=np.arange(x0,x1+1e-6,res); ys=np.arange(y0,y1+1e-6,res); GX,GY=np.meshgrid(xs,ys); out={}
for a in sys.argv[2:]:
    nm,f=a.split('=')
    d=np.load(f); V=d['V']; F=d['F']; N=trimesh.Trimesh(V,F,process=False).vertex_normals
    sel=(V[:,2]>20)&(V[:,0]>x0-3)&(V[:,0]<x1+3)&(V[:,1]>y0-3)&(V[:,1]<y1+3)&(N[:,2]>0.05)
    out[nm]=griddata(V[sel,:2],V[sel,2],(GX,GY),method='linear')
np.savez(sys.argv[1],xs=xs,ys=ys,**out)
