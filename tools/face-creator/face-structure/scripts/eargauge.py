# the ear's angles and reach on a mesh: python3 eargauge.py mesh.npz
import sys,numpy as np
co=np.load('/tmp/wf/ff/ear_co.npy')
def feat(y,z): y=(y+105)/40.0; z=(z-40)/45.0; return np.stack([1+0*y,y,z,y*y,y*z,z*z,y**3,y*y*z,y*z*z,z**3],-1)
V=np.load(sys.argv[1])['V']; x,z,y=V[:,0],V[:,1],V[:,2]; p=x-feat(y,z)@co
m=(x>55)&(y>-135)&(y<-70)&(z>-8)&(z<75)&(p>3.0); P=np.stack([x[m],z[m],y[m]],1); top=P[np.argmax(P[:,1])]; bot=P[np.argmin(P[:,1])]
zz=np.arange(bot[1]+6,top[1]-5,1.0); xo=np.array([x[m&(np.abs(z-q)<0.6)].max() for q in zz]); th=np.radians(35); px=lambda q:q[0]*np.cos(th)-q[2]*np.sin(th)
L=top[1]-bot[1]; R=lambda f:p[m&(np.abs(z-(bot[1]+f*L))<1.0)].max()
print('lean back %.1f | front: outer edge tilts out %.1f | 3/4 slant %.1f | reach lower %.1f mid %.1f upper %.1f | height %.1f'%(np.degrees(np.arctan2(bot[2]-top[2],L)),np.degrees(np.arctan(np.polyfit(zz,xo,1)[0])),np.degrees(np.arctan2(px(top)-px(bot),L)),R(1/6),R(0.5),R(5/6),L))
print(' outer edge:',' '.join('%d:%.0f'%(q,x[m&(np.abs(z-q)<1)].max()) for q in range(4,60,6)))
