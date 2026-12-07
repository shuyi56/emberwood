# A human ear modelled from anatomy as clay, in the ear's own frame (mm): u across (forward +), v along the long axis (up +), w out from the head's side.
# Sizes: 59 x 32 mm (Farkas, women: 59 +- 4; width 55% of length), long axis leaning back 17 deg (15 to 20), the plate standing off at 27 deg
# (auriculocephalic angle 25 to 35), so the rim is 16 to 18 mm off the head at mid height and about 10 at the top (helix to mastoid norms).
import numpy as np
from scipy.interpolate import splprep,splev
from scipy.spatial import cKDTree
from matplotlib.path import Path
sm=lambda p,q,x:(lambda t:t*t*(3-2*t))(np.clip((x-p)/(q-p),0,1))
EAR=dict(low=3.5, lobe=[5.5,0.12], lobe_att=[-5,2,-29.5,-24.5], tilt=17.0, roll=0.0, top=0.28, lobe_th=2.6, lobe_dome=1.2, angle=0.52, th=3.4, helix=2.6, anti=3.8, concha=0.86,
 outline=[(-1,29.5),(-8,27),(-13.5,19),(-16,8),(-15,-4),(-12.5,-14),(-11.3,-21),(-8.5,-27),(-3,-31),(3.5,-30.8),(8,-27),(10,-21.5),(10.6,-14),(12,-4),(11.5,5),(11,14),(9,22),(5,27.5)],
 helix_on=[13,6], # outline points where the rolled rim starts (front, above the tragus) and ends (back, into the lobe), going over the top
 anti_main=[(3.5,-13.5),(-3.0,-11),(-6.8,-4),(-7.8,4),(-6.8,11)], anti_sup=[(-6.8,11),(-5,17),(-2.5,22)], anti_inf=[(-6.8,11),(-2.5,13.5),(2.5,14.5),(7,13.5)],
 crus=[(10,7),(6.5,4),(2.5,1.5),(-1.5,0.5)], tragus=(10.2,-3.5), antitragus=(3.5,-14), conch_c=(2.5,-2.0), conch_r=(8.0,10.5), canal=(6.8,-3.0))
def _curve(pts,n=400,per=False):
    p=np.array(pts,float)
    if per: p=np.vstack([p,p[:1]])
    tck,_=splprep(p.T,s=0,per=per,k=min(3,len(p)-1)); t=np.linspace(0,1,n,endpoint=not per); return np.stack(splev(t,tck),1),t
def _dist(pts,u,v,n=300):
    c,t=_curve(pts,n); d,i=cKDTree(c).query(np.stack([u.ravel(),v.ravel()],1)); return d.reshape(u.shape),t[i].reshape(u.shape)
def relief(u,v,E=EAR):
    """front and back heights of the ear's clay over (u,v), and the inside distance to its outline"""
    oc,ot=_curve(E['outline'],900,per=True); n=len(E['outline'])
    d,i=cKDTree(oc).query(np.stack([u.ravel(),v.ravel()],1)); d=d.reshape(u.shape); tau=ot[i].reshape(u.shape)*n      # outline parameter in point units
    inside=Path(oc).contains_points(np.stack([u.ravel(),v.ravel()],1)).reshape(u.shape); s=np.where(inside,d,-d)
    t=np.clip(11.0-u,0,30)
    base=1.0+E['angle']*t; base=base*(1-E['top']*sm(12,30,v))                      # the plate flaring back from its front attachment, less at the top
    base=base+E['low']*np.exp(-((v+12)/9.0)**2)*(t/25.0)                          # the lower third standing further off (helix to mastoid 20 to 22 there)
    lobe=sm(-15,-25,v); base=base*(1-lobe)+(E['lobe'][0]+E['lobe'][1]*t)*lobe      # the lobe: a soft pad, still off the head so the front outline is one arc
    cu,cv=E['conch_c']; ru,rv=E['conch_r']; rr=((u-cu)/ru)**2+((v-cv)/rv)**2; bowl=np.exp(-rr**2)
    base=base*(1-E['concha']*bowl)+1.2*bowl                                     # the concha: the bowl down to the head
    f=base.copy()
    h0,h1=E['helix_on']; tt=(tau-h0)%n; span=(h1-h0)%n                           # the helix: a rolled rim from above the tragus, over the top, down the back
    hw=sm(0,1.2,tt)*sm(span,span-1.6,tt)
    f+=E['helix']*hw*np.exp(-((s-2.3)/1.8)**2)
    dc,tc=_dist(E['crus'],u,v); f+=2.2*(1-sm(0.55,1.0,tc))*np.exp(-(dc/2.0)**2)*sm(0.0,0.1,tc+0.05)      # its root running into the bowl
    for key,h in (('anti_main',E['anti']),('anti_sup',0.8*E['anti']),('anti_inf',0.75*E['anti'])):
        da,ta_=_dist(E[key],u,v); fade=sm(1.0,0.6,ta_) if key!='anti_main' else sm(0,0.15,ta_)
        f=np.maximum(f,base+h*fade*np.exp(-(da/2.5)**2)) if key!='anti_main' else f+h*fade*np.exp(-(da/2.5)**2)
    tu,tv=E['tragus']; f+=6.0*np.exp(-(((u-tu)/3.0)**2+((v-tv)/4.4)**2))        # tragus: the flap over the canal
    au,av=E['antitragus']; f+=2.6*np.exp(-(((u-au)/3.0)**2+((v-av)/2.6)**2))
    # the back: free plate of thickness th, joined to the head under the bowl, along the front and at the lobe's front
    foot=np.maximum.reduce([np.exp(-(((u-cu)/(ru+1.5))**2+((v-cv)/(rv+2.0))**2)**1.5), sm(3.0,9.0,u)*sm(-27,-21,v), lobe*sm(E['lobe_att'][0],E['lobe_att'][1],u)*sm(E['lobe_att'][2],E['lobe_att'][3],v)])
    pad=sm(-15,-23,v); th=E['th']+E['lobe_th']*pad; f=f+E['lobe_dome']*pad*np.exp(-((u+0.5)/8.0)**2-((v+22.5)/7.0)**2)      # the lobe: a soft pad about 6 mm thick with a full front, not a thin flap
    b=(f-th)*(1-foot)+(-4.0)*foot
    mid=np.where(foot>0.5,np.minimum(f-th/2,0.0),f-th/2); rr_=2.4+1.2*pad; e=np.sqrt(np.clip(1-(1-np.clip((s+0.6)/rr_,0,1))**2,0,1))      # the free edge rounded
    rl=-np.tan(np.radians(E['roll']))*v*sm(0,10,t)      # the whole ear rolled about a front-to-back axis: further off the head low, closer at the top, its shape unchanged
    return mid+(f-mid)*e+rl, mid-(mid-b)*e+rl*(1-foot), s
def sdf(u,v,w,E=EAR):
    f,b,s=relief(u,v,E); return -np.minimum.reduce([f-w,w-b,s+0.0*w])
if __name__=='__main__':
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    g=np.arange(-20,16,0.25); gv=np.arange(-33,33,0.25); U,Vv=np.meshgrid(g,gv); f,b,s=relief(U,Vv)
    fig,ax=plt.subplots(1,3,figsize=(15,8)); m=np.where(s>0,f,np.nan)
    ax[0].imshow(m,origin='lower',extent=[g[0],g[-1],gv[0],gv[-1]],cmap='viridis'); ax[0].invert_xaxis(); ax[0].set_title('front height, mm (face to the left)')
    ax[1].imshow(np.where(s>0,b,np.nan),origin='lower',extent=[g[0],g[-1],gv[0],gv[-1]]); ax[1].invert_xaxis(); ax[1].set_title('back height')
    for vv,c in ((20,'r'),(8,'g'),(-2,'b'),(-14,'m'),(-24,'k')):
        j=np.argmin(np.abs(gv-vv)); ok=s[j]>0; ax[2].plot(g[ok],f[j][ok],c,label='v %d'%vv); ax[2].plot(g[ok],b[j][ok],c,ls='--')
    ax[2].set_aspect('equal'); ax[2].legend(); ax[2].invert_xaxis(); ax[2].set_title('sections across (front left): solid front, dashed back'); plt.savefig('/tmp/wf/ff/ear_relief.png',dpi=70)
