# The Warden's plain face (no nose, lips or eye openings) as an absolute surface: y forward (mm from the head's axis)
# over x and z (mm, z from the nominal subnasale). Nothing of the old face relief is used: only the base head (the
# skull sections) at the rim, and the reference sculpt placed in her landmark frame.
#   upper face keyed on the cornea (apex at Y_C): brow, orbital rims and cheekbone keep their depth to the eye
#   lower face keyed on the subnasale (Y_SN, from the facial convexity norm g-sn-pg 12 deg)
#   chin brought to the nasion's vertical (zero meridian)
import sys,json;sys.path.insert(0,'/tmp/wf/s'); import numpy as np
from scipy.ndimage import map_coordinates,gaussian_filter,distance_transform_edt
from scipy.interpolate import griddata
out=sys.argv[1]; Y_SN=float(sys.argv[2]) if len(sys.argv)>2 else 97.5; Y_C=82.0; CHIN=float(sys.argv[3]) if len(sys.argv)>3 else 3.0
_a=sys.argv; sys.argv=[_a[0],'W0','/tmp/wf/_x.json']
src=open('/tmp/wf/s/midface_fit.py').read().split("Zs,ls_,_=head('sculpt')")[0].replace('MASK_LIPS=False','MASK_LIPS=True')
src=src.replace("(Zz<lm['n']-4)","(Zz<lm['n']+12)").replace("[lm['sn'],lm['sn']+14,lm['sn']+24,lm['n']],[20,20,13,9]","[lm['sn'],lm['sn']+14,lm['sn']+24,lm['n'],lm['n']+12],[20,20,13,10,9]")
exec(src); out=_a[1]
Zs,ls_,ss=head('sculpt')
R=json.load(open('/tmp/wf/measure.json'))['sculpt']; apex_rel_sn=-(R['eyes'][0]['apex_behind_n'])+(R['L']['n'][1]-R['L']['sn'][1])*ss
lo=dict(pupil=48.5,sn=0.0,sto=-20.0,me=-66.5,exx=89.1)
ka=['me','sto','sn','pupil']; s_=[ls_[k] for k in ka]; d_=[lo[k] for k in ka]
zsrc=np.interp(ZS,d_,s_); l=ZS<d_[0]; zsrc[l]=s_[0]+(ZS[l]-d_[0]); h=ZS>d_[-1]; zsrc[h]=s_[-1]+(ZS[h]-d_[-1])
xsrc=XS*ls_['exx']/lo['exx']
def holes(Z): X,Zz=np.meshgrid(XS,ZS); return (np.nan_to_num(Z,nan=0)<-40)&(np.abs(X)<50)&(Zz>-25)
Sf=fill(Zs,mask_features(Zs,ls_)|holes(Zs))
GX,GZ=np.meshgrid((xsrc-XS[0])/G,(zsrc-ZS[0])/G)
T=map_coordinates(np.nan_to_num(Sf,nan=-200),[GZ,GX],order=1); bad=map_coordinates(np.isnan(Sf).astype(float),[GZ,GX],order=1)>0.01
X,Zz=np.meshgrid(XS,ZS)
t=np.clip((Zz-8)/22,0,1); t=t*t*(3-2*t); T=T+Y_SN+t*((Y_C-apex_rel_sn)-Y_SN)
T+=CHIN*np.clip((-36-Zz)/12,0,1)*np.clip((34-np.abs(X))/14,0,1)
bad|=(T<25)
# the base head's front as a height field on the same grid
base=np.load('/tmp/wf/ff/base.npz'); P=base['P']*219.0; zsn=float(base['zSn'])*219.0; fr=P[...,1]<0.02*219
B=griddata((P[...,0][fr],P[...,2][fr]-zsn),-P[...,1][fr],(X,Zz),method='linear')
# weights: 1 inside the face, easing to the base head at the hairline side, the forehead, the jaw's edge and wherever the sculpt ends
wv=np.clip(distance_transform_edt(~bad)/10.0,0,1)
sm=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1))
w=wv*sm(70,54,Zz)*sm(64,50,np.abs(X))*sm(-70,-58,Zz); w=gaussian_filter(w,2.0)
Y=np.where(np.isnan(B),np.nan,w*np.where(bad,0,T)+(1-w)*np.nan_to_num(B,nan=0)); Y=0.5*(Y+Y[:,::-1])
Ys=gaussian_filter(np.nan_to_num(Y,nan=0),1.2); Y=np.where(np.isnan(Y),np.nan,Ys)
xi=XS>=0
json.dump(dict(x0=0.0,z0=float(ZS[0]),g=G,nx=int(xi.sum()),nz=len(ZS),y=np.round(np.nan_to_num(Y[:,xi],nan=0),2).tolist(),w=np.round(w[:,xi],3).tolist(),Y_SN=Y_SN,Y_C=Y_C),open(out,'w'))
np.savez(out.replace('.json','.npz'),XS=XS,ZS=ZS,Y=Y,B=B,w=w,T=np.where(bad,np.nan,T))
r=lambda a:np.round(a,1)
for zz in [70,60,55,48.5,40,30,20,10,0,-10,-20,-30,-40,-50,-60]:
    j=np.argmin(abs(ZS-zz)); print('Z %5.1f'%zz,'face',r(Y[j,[70,80,90,100,110,120,130]]),'base',r(B[j,[70,90,110,130]]))
