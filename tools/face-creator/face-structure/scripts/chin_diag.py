import sys; sys.path.insert(0,'/tmp/wf/s'); import numpy as np
from rast import render
def dm(f):
    d=np.load(f); V,F=d['V'],d['F']; res=560; half=70; zb,nb,m=render(V,F,np.eye(3),np.array([0,-20.,0]),half,res); up=2*half/res
    X=(np.arange(res)-res/2+0.5)*up; Z=-20+(res/2-np.arange(res)-0.5)*up; return X,Z,np.where(m,zb,np.nan)
for nm in sys.argv[1:]:
    X,Z,D=dm(f'/tmp/wf/ff/{nm}.npz'); print('==',nm)
    for z in (-38,-44,-50,-56):
        r=np.argmin(abs(Z-z)); row=D[r]; mx=np.nanmax(row[abs(X)<10]); flat=X[(row>mx-2.0)&(abs(X)<45)]; 
        print('  Z %d: front %.1f  width within 2 mm of front %.1f   depth at x=10,15,20,25,30: %s'%(z,mx,flat.max()-flat.min(),' '.join('%.1f'%(row[np.argmin(abs(X-x))]-mx) for x in (10,15,20,25,30))))
    # lower lip: height of the roll under the parting by x
    for x in (0,8,14,18,21):
        c=np.argmin(abs(X-x)); col=D[:,c]; zz=(Z<-18.5-2*(x/18)**2+0.5)&(Z>-36); k=np.where(zz)[0]; kmax=k[np.nanargmax(col[k])]; below=[q for q in k if Z[q]<Z[kmax] and col[q]<col[kmax]-1.5]
        print('  lip x %2d: most forward %.1f at Z %.1f, falls 1.5 mm by Z %.1f'%(x,col[kmax],Z[kmax],Z[below[0]] if below else np.nan))
