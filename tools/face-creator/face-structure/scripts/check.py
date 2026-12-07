# the diagnosis measurements on a mesh: python3 check.py mesh.npz out.png [before.npz]
import sys; sys.path.insert(0,'/tmp/wf/ff/diag'); import numpy as np
from cuts import cut
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.ndimage import binary_closing,binary_fill_holes
co=np.load('/tmp/wf/ff/ear_co.npy')
def feat(y,z): y=(y+105)/40.0; z=(z-40)/45.0; return np.stack([1+0*y,y,z,y*y,y*z,z*z,y**3,y*y*z,y*z*z,z**3],-1)
L=lambda n:(lambda d:(d['V'],d['F']))(np.load(n))
V,F=L(sys.argv[1]); B=L(sys.argv[3]) if len(sys.argv)>3 else None
x,z,y=V[:,0],V[:,1],V[:,2]; p=x-feat(y,z)@co
m=(x>55)&(y>-145)&(y<-76)&(z>-8)&(z<80)&(p>6)
ta=np.radians(15); u=(y[m]+100)*np.cos(ta)+(z[m]-32)*np.sin(ta); v=-(y[m]+100)*np.sin(ta)+(z[m]-32)*np.cos(ta)
print('ear: z %.1f..%.1f  along axis %.1f, across %.1f, ratio %.2f'%(z[m].min(),z[m].max(),np.ptp(v),np.ptp(u),np.ptp(u)/np.ptp(v)))
z0,z1=z[m].min(),z[m].max(); sel=(x>55)&(y>-140)&(y<-70)
R=lambda q:p[sel&(np.abs(z-q)<0.6)].max()
for nm,f in (('lower third',1/6),('middle third',0.5),('upper third',5/6)): print('  reach %s %.1f'%(nm,R(z0+f*(z1-z0))))
print('  top profile:',' '.join('%.0f:%.1f'%(q,R(q)) for q in np.arange(z1-12,z1+4,1.5)))
fig,ax=plt.subplots(2,3,figsize=(19,12.5))
a=ax[0,0]; zz=np.arange(-4,70,0.75)
if B is not None:
    bx,bz,by=B[0][:,0],B[0][:,1],B[0][:,2]; bp=bx-feat(by,bz)@co; bs=(bx>55)&(by>-140)&(by<-70); a.plot([bp[bs&(np.abs(bz-q)<0.5)].max() for q in zz],zz,color='tab:orange',label='before')
a.plot([p[sel&(np.abs(z-q)<0.5)].max() for q in zz],zz,'k',lw=2.2,label='now')
for (lo,hi),(q0,q1) in (((10,12),(41,60)),((16,18),(21,41)),((20,22),(2,21))): a.fill_betweenx([q0,q1],lo,hi,color='tab:green',alpha=0.4)
a.set_xlim(0,32); a.set_ylim(-4,72); a.grid(alpha=0.3); a.legend(); a.set_title('EAR 1. Reach by height (green: human norm)')
a=ax[0,1]
for (M_,c,lw) in (((B,'tab:orange',1.2),) if B is not None else ())+(((V,F),'k',2),):
    for yy,ls in ((-102,1),(-110,0.5)):
        s=cut(M_[0],M_[1],2,yy,keep=lambda c_:(c_[:,0]>50)&(c_[:,1]>-12)&(c_[:,1]<85)); a.add_collection(LineCollection(s[:,:,[0,1]],colors=c,linewidths=lw*ls))
a.set_xlim(55,108); a.set_ylim(-8,75); a.set_aspect('equal'); a.grid(alpha=0.3); a.set_title('EAR 2. Cut across the ear, seen from the front')
a=ax[0,2]
g=np.zeros((200,180),bool); g[np.clip(((z[m]+10)*2).astype(int),0,199),np.clip(((y[m]+150)*2).astype(int),0,179)]=1
g=binary_fill_holes(binary_closing(g,iterations=3)); a.contour(np.arange(180)/2-150,np.arange(200)/2-10,g,[0.5],colors='k',linewidths=2.2)
th=np.linspace(0,2*np.pi,200); uu=16.2*np.cos(th); vv=29.5*np.sin(th); a.plot(-101+uu*np.cos(ta)-vv*np.sin(ta),32.2+uu*np.sin(ta)+vv*np.cos(ta),'g--',lw=2)
a.set_xlim(-140,-60); a.set_ylim(-6,74); a.set_aspect('equal'); a.grid(alpha=0.3); a.set_title('EAR 3. Side outline against 59 x 32 mm, tilted 15')
for a,(ax_,val,i,j,t,xl,yl) in zip(ax[1],((1,-26,0,2,'JAW 1. Cut from above, 7 mm under the mouth line',(-45,0),(-22,12)),(1,-30,0,2,'JAW 2. Cut from above, 11 mm under the mouth line',(-45,0),(-22,12)),(0,-27,2,1,'JAW 3. Cut from the side, 4 mm outside the mouth corner',(-25,12),(-50,-8)))):
    for M_,c,lw in (((B,'tab:orange',1.4),) if B is not None else ())+(((V,F),'k',2),):
        kp=(lambda c_:(c_[:,0]<2)&(c_[:,0]>-50)&(c_[:,2]>-40)) if ax_==1 else (lambda c_:(c_[:,1]<-5)&(c_[:,1]>-55)&(c_[:,2]>-45))
        s=cut(M_[0],M_[1],ax_,val,keep=kp); a.add_collection(LineCollection(s[:,:,[i,j]],colors=c,linewidths=lw))
    a.set_xlim(*xl); a.set_ylim(*yl); a.set_aspect('equal'); a.set_title(t); a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(sys.argv[2],dpi=70)
