# The reference for the plain face in her frame (mm; x, z from sn, value = y forward, absolute).
# Lower face: the sculpt keyed on the subnasale (sn at Y_SN). Upper face: keyed on the cornea (apex at Y_C), because
# the sculpt's nasion stands 15.8 mm ahead of its cornea against the 10 mm norm (Mowlavi).
import sys,json;sys.path.insert(0,'/tmp/wf/s'); import numpy as np
from scipy.ndimage import map_coordinates
sys.argv=[sys.argv[0],'W0','/tmp/wf/_x.json']
src=open('/tmp/wf/s/midface_fit.py').read().split("Zs,ls_,_=head('sculpt')")[0].replace('MASK_LIPS=False','MASK_LIPS=True')
exec(src)
Y_SN,Y_C=94.0,82.0
Zs,ls_,ss=head('sculpt')
R=json.load(open('/tmp/wf/measure.json'))['sculpt']; apex_rel_sn=-(R['eyes'][0]['apex_behind_n'])+(R['L']['n'][1]-R['L']['sn'][1])*ss
lo=dict(pupil=48.5,sn=0.0,sto=-20.0,me=-66.5,exx=89.1)
ka=['me','sto','sn','pupil']; src_=[ls_[k] for k in ka]; dst=[lo[k] for k in ka]
zsrc=np.interp(ZS,dst,src_); l=ZS<dst[0]; zsrc[l]=src_[0]+(ZS[l]-dst[0]); h=ZS>dst[-1]; zsrc[h]=src_[-1]+(ZS[h]-dst[-1])
xsrc=XS*ls_['exx']/lo['exx']
def holes(Z): X,Zz=np.meshgrid(XS,ZS); return (np.nan_to_num(Z,nan=0)<-40)&(np.abs(X)<50)&(Zz>-25)
feat=mask_features(Zs,ls_)|holes(Zs); Sf=fill(Zs,feat)
GX,GZ=np.meshgrid((xsrc-XS[0])/G,(zsrc-ZS[0])/G)
def warp(A): 
    T=map_coordinates(np.nan_to_num(A,nan=-200),[GZ,GX],order=1); T[map_coordinates(np.isnan(A).astype(float),[GZ,GX],order=1)>0.01]=np.nan; return T
T=warp(Sf); Traw=warp(Zs); Fm=map_coordinates(feat.astype(float),[GZ,GX],order=1)>0.3
X,Zz=np.meshgrid(XS,ZS)
t=np.clip((Zz-8)/(30-8),0,1); t=t*t*(3-2*t); shift=Y_SN+t*((Y_C-apex_rel_sn)-Y_SN)
np.savez('/tmp/wf/ff/target.npz',XS=XS,ZS=ZS,T=T+shift,Traw=Traw+shift,feat=Fm,shift=shift)
print('sculpt cornea apex rel sn',round(apex_rel_sn,1),'upper shift',round(Y_C-apex_rel_sn-Y_SN,1))
r=lambda a:np.round(a,1)
for zz in [70,60,48.5,36,30,20,10,0,-10,-20,-30,-40,-50,-60]:
    j=np.argmin(abs(ZS-zz)); print('Z %5.1f'%zz, r((T+shift)[j,[70,80,90,100,110,120,125,130]]))
