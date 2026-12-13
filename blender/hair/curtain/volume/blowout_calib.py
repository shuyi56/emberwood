import sys, numpy as np
sys.path.insert(0,'/home/user/emberwood/tools/solvers/hair'); sys.path.insert(0,'/home/user/emberwood/blender/hair/curtain/volume')
import hang_rods as HR
MM=1/219; seg=4*MM; L=300; N=int(L/4)+1
# free space sdf: far
sdf=dict(d=np.full((4,4,4),10.0,np.float32), lo=np.array([-5,-5,-5.0]), voxel=3.0)
def run(bend_tip, gravity, bend=0.6, passes=3000):
    kap=0.6/(25.4*MM)
    t=np.array([0,0,-1.0]); R=[np.zeros(3)]; X=[np.zeros(3)]
    for i in range(1,N):
        a=seg*kap*(i>10); ax=np.array([0,1.0,0])  # bend in the x-z plane
        t=t*np.cos(a)+np.cross(ax,t)*np.sin(a)+ax*np.dot(ax,t)*(1-np.cos(a)); R.append(R[-1]+t*seg); X.append(np.array([0,0,-i*seg]))
    R=np.array(R)[None]; X=np.array(X)[None]
    Y,rep=HR.solve(X, np.array([N]), sdf, seg, rest=R, passes=passes, gravity=gravity, bend=bend, bend_tip=bend_tip, fill_rest=0, mm=MM)
    tt=np.diff(Y[0],axis=0); tt/=np.linalg.norm(tt,axis=1)[:,None]
    ang=lambda u,v: np.degrees(np.arccos(np.clip(np.dot(u,v),-1,1)))
    return ang(tt[-14],tt[-1]), ang(tt[10],tt[-1]), rep['moved_mm']
for bt in (0.1,0.3,0.6,0.9):
    for g in (0.05,0.01,0.002):
        e,tot,mv=run(bt,g); print(f'bend_tip {bt} gravity {g}: last 50 mm turn {e:.0f} deg, total {tot:.0f}, moved {mv}')
