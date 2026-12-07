# Fit the forms to the reference plain face (target.npz) as a height field seen from the front.
# python3 fit.py IN.json OUT.json [iters]
import sys,json,copy,numpy as np; sys.path.insert(0,'/tmp/wf/ff')
from forms import forms_sd,MM
from scipy.optimize import least_squares
from scipy.interpolate import griddata
T=np.load('/tmp/wf/ff/target.npz'); base=np.load('/tmp/wf/ff/base.npz')
gx=np.arange(0,64.1,3.0); gz=np.arange(-64,84.1,3.0); X,Z=np.meshgrid(gx,gz)
ix=np.searchsorted(T['XS'],gx); iz=np.searchsorted(T['ZS'],gz); ref=T['T'][np.ix_(iz,ix)]
P=base['P']*MM; zsn=float(base['zSn'])*MM; fr=P[...,1]<0.02*MM
bx,by,bz=np.abs(P[...,0][fr]),-P[...,1][fr],P[...,2][fr]-zsn
B=griddata((bx,bz),by,(X,Z),method='linear')
tz=np.clip((Z-52)/(68-52),0,1); tz=tz*tz*(3-2*tz)
tgt=np.where(np.isnan(ref),B,ref)*(1-tz)+B*tz
chin=np.clip((-38-Z)/12,0,1)*np.clip((30-X)/12,0,1); tgt=tgt+5.0*chin      # (the chin on the norm: pogonion 2 mm behind the nasion's vertical; the sculpt's sits 6 mm further back)
W=np.ones_like(X); W[np.isnan(tgt)|(tgt<15)]=0
EYE=((X-31.75)/17)**2+((Z-48.5)/11)**2<1; W[EYE]=0          # the eye: built to the cornea's norms, not fitted
from scipy.ndimage import binary_erosion
OUTS=np.isnan(ref)&~np.isnan(B)&(Z<52); INS=binary_erosion(~np.isnan(ref),iterations=1,border_value=1); W[~INS&(Z<52)]=0
W[(X<13)&(Z>34)&(Z<64)]=0                          # the nasal root: seated with the nose
W[(Z<-50)&(X>34)]=0; W[Z<-64]=0; W[Z>60]=0
tgt=np.nan_to_num(tgt,nan=0.0); W*=np.clip((tgt-18)/15,0.2,1)                      # the side planes are steep as a height field: less weight
OFF=np.arange(18,-18.01,-1.5)
def height(forms,full=False,V=None):
    V=(np.ones_like(W,bool) if full else W>0) if V is None else V
    x=X[V][:,None]+0*OFF; z=Z[V][:,None]+0*OFF; t=np.where(tgt[V]>20,tgt[V],60.0)[:,None]+OFF
    S=forms_sd(np.stack([x,t,z],-1),forms); neg=S<=0; k=np.argmax(neg,-1); any_=neg.any(-1); first=neg[:,0]; k=np.clip(k,1,len(OFF)-1)
    r=np.arange(len(k)); s1=S[r,k]; s0=S[r,k-1]
    y=t[r,k]+(t[r,k-1]-t[r,k])*(-s1)/(s0-s1+1e-9); y=np.where(any_,y,t[:,-1]-3.0-np.minimum(S[:,-1],20)); y=np.where(first,t[:,0]+3.0-np.maximum(S[:,0],-20),y)
    out=np.zeros_like(W); out[V]=y; return out
BC=7
def pack(spec):
    x=[];lo=[];hi=[];idx=[]
    for i,f in enumerate(spec['forms']):
        if f.get('fix'): continue
        def add(key,j,v,l,h): x.append(v);lo.append(l);hi.append(h);idx.append((i,key,j))
        if f['t']=='ell':
            for j in range(3):
                if not(j==0 and not f.get('pair')): add('c',j,f['c'][j],f['c'][j]-BC,f['c'][j]+BC)
                add('r',j,f['r'][j],f['r'][j]*0.7,f['r'][j]*1.45)
            if f.get('pair'):
                rot=f.setdefault('rot',[0,0,0])
                for j in range(3): add('rot',j,rot[j],rot[j]-20,rot[j]+20)
        else:
            for a,pt in enumerate(f['pts']):
                for j in range(3): add('pts',(a,j),pt[j],pt[j]-4,pt[j]+4)
                add('pts',(a,3),pt[3],pt[3]*0.75,pt[3]*1.35)
        add('k',0,f['k'],2,18)
    return np.array(x,float),np.array(lo),np.array(hi),idx
def unpack(spec,x,idx):
    s=copy.deepcopy(spec)
    for v,(i,key,j) in zip(x,idx):
        f=s['forms'][i]
        if key=='k': f['k']=float(v)
        elif key=='pts': f['pts'][j[0]][j[1]]=float(v)
        else: f[key][j]=float(v)
    return s
if __name__=='__main__':
    spec=json.load(open(sys.argv[1])); it=int(sys.argv[3]) if len(sys.argv)>3 else 12
    x0,lo,hi,idx=pack(spec); sc=np.maximum(1.0,np.abs(hi-lo)/4)
    eyeforms=[f for f in spec['forms'] if f.get('eye')]; V2=EYE|OUTS
    tgt=np.where(OUTS,np.nan_to_num(B,nan=30.0)+1.5,tgt); he=height(eyeforms,V=EYE); tgt=np.where(EYE,np.where(he>30,he,70.0)+0.3,tgt)
    def res(x):
        F=unpack(spec,x,idx)['forms']; h=height(F); h2=height(F,V=V2); return np.concatenate([(W*np.clip(h-tgt,-25,25)).ravel(),(V2*np.clip(h2-tgt,0,25)).ravel(),0.03*(x-x0)/sc*np.sqrt(W.sum()/len(x0))])
    r0=res(x0); n=int((W>0).sum()); print('start rms %.2f mm over %d cells, %d params'%(np.sqrt((r0[:W.size]**2).sum()/W.sum()),n,len(x0)))
    o=least_squares(res,np.clip(x0,lo+1e-6,hi-1e-6),bounds=(lo,hi),max_nfev=it,diff_step=0.02,x_scale=sc,verbose=0)
    out=unpack(spec,o.x,idx); h=height(out['forms']); e=np.where(W>0,h-tgt,np.nan)
    print('end rms %.2f mm, worst %.1f / %.1f, |e|>3 mm in %.1f%% of cells'%(np.sqrt(np.nansum((W*e)**2)/W.sum()),np.nanmin(e),np.nanmax(e),100*np.nanmean(np.abs(e)>3)))
    json.dump(out,open(sys.argv[2],'w'),indent=0); np.savez(sys.argv[2].replace('.json','_fit.npz'),h=h,tgt=tgt,W=W,gx=gx,gz=gz)
