# The standard face sculpt: the reference sculpt's whole surface (eyes, nose, lips, head) set on the norms' landmarks.
# Frame (mm): x across, y forward with the cornea's apex at 0, z up from the subnasale.
#   vertical: pupil, subnasale, stomion, menton at Farkas's proportions for a 219 mm head
#   across: ex-ex 88 mm
#   depth: radix 13 mm ahead of the cornea (Byrd and Hobar: 9 to 14), chin forward to a 12 to 16 deg facial convexity
import sys,json; sys.path.insert(0,'/tmp/wf/s'); import numpy as np
from rast import render,rot_y,clay; from PIL import Image,ImageDraw
STD=dict(pupil=48.0,sn=0.0,sto=-18.5,me=-62.5,exx=88.0,n_ahead=13.0,chin=3.5,chin_z=[-31,-45],chin_w=1.0,chin_ball=0.0,chin_ball_z=-46.0,mouth=0.08,lip_fill=4.2,lip_relax=40,lip_melt=400,lip_h=9.5,chin_taper=[0.66,0.70,0.84,0.94],ear_tilt=15.0,ear_c=[-99.0,39.0],jaw=0.11,ear_out=17.0,ear_h=30.0,ear_w=18.5,jaw_round=0.0,lower=1,jaw_round_z=-55.0,jaw_round_s=10.0)
import os; STD.update(json.loads(os.environ.get('STD','{}'))); OUTN=os.environ.get('STDOUT','/tmp/wf/ff/std.npz')
R=json.load(open('/tmp/wf/measure.json'))['sculpt']; s=R['mm_per_unit']; L={k:np.array(v) for k,v in R['L'].items()}
d=np.load('/tmp/wf/ff/sculpt_weld.npz'); sn=L['sn']      # (the sculpt's four mesh chunks welded: their duplicate border vertices shaded as seams)
D=np.load('/tmp/wf/front_sculpt.npz'); e=R['eyes'][0]; upx=2*float(D['half'])/int(D['res'])
pupil=((D['c3'][1]+(int(D['res'])/2-e['_px']['apex'][1])*upx)-sn[0])*s
apex=(L['n'][1]-sn[1])*s-e['apex_behind_n']           # the cornea's apex, mm ahead of the sn
src=dict(pupil=pupil,sn=0.0,sto=(L['sto'][0]-sn[0])*s,me=(L['me'][0]-sn[0])*s,n=(L['n'][0]-sn[0])*s,pg=(L['pog'][0]-sn[0])*s,exx=R['ex_ex'])
ka=['me','sto','sn','pupil']; a=[src[k] for k in ka]; b=[STD[k] for k in ka]
from scipy.interpolate import PchipInterpolator
_p=PchipInterpolator([a[0]-60,a[0]]+a[1:]+[a[-1]+60],[b[0]-60,b[0]]+b[1:]+[b[-1]+60])
def zmap(z):
    z=np.asarray(z,float); o=_p(np.clip(z,a[0]-60,a[-1]+60)); o=np.where(z<a[0]-60,b[0]+(z-a[0]),o); return np.where(z>a[-1]+60,b[-1]+(z-a[-1]),o)
sm=lambda p,q,x:(lambda t:t*t*(3-2*t))(np.clip((x-p)/(q-p),0,1))
def warp(V,F=None):
    X=V[:,0]*s*STD['exx']/src['exx']; Z0=(V[:,1]-sn[0])*s; Y=(V[:,2]-sn[1])*s-apex; Z=zmap(Z0)
    n=zmap(src['n']); rad=-(e['apex_behind_n']-STD['n_ahead'])*np.exp(-(X/9.0)**2)*sm(n-24,n-4,Z)*sm(n+32,n+6,Z)*(Y>-12)
    # the chin forward as one pad, starting under the lower lip's roll (the sculpt's profile: lip front to z -30, wall from -36 to -51 with no fold).
    # (The first version started 6 mm under the mouth line, inside the lip's roll, and pushed a ledge out under the lip: the band.)
    ch=STD['chin']*sm(STD['chin_z'][0],STD['chin_z'][1],Z)*sm(52,20,np.abs(X))*sm(-75,-35,Y)
    Y=Y+rad+ch; ax=np.abs(X); sg=np.sign(X)
    # the mouth narrower (John: too big; 50 mm was Farkas's mean, 46 is one SD under), as a wide move: it fades over 49 mm to the side and
    # 18 mm (sd) downward, so no skin is compressed more than about 5%. (The first version faded in 14 mm and 5 mm and puckered the corner: the crease.)
    dz=Z-STD['sto']; wm=np.where(dz>0,np.exp(-np.maximum(0,dz-4)**2/(2*7.0**2)),np.exp(-np.maximum(0,-dz-6)**2/(2*18.0**2)))*sm(-75,-35,Y); k=STD['mouth']
    lat=1-sm(STD.get('mouth_lat',[26,34])[0],STD.get('mouth_lat',[26,34])[1],ax); X=X-sg*k*wm*np.minimum(ax,26)*lat; Z=STD['sto']+dz*(1-k*wm*lat)
    # the lower lip rolled forward under the parting line (John: the line at the bottom of the mouth). The sculpt's lower lip
    # stood 6 mm of flat wall behind the upper lip before its roll began, 9.5 mm below the parting; the wall lit as a band.
    # Now its most forward point sits 4.3 mm under the parting, 2 mm behind the upper lip's (Burstone: ls 3.5, li 2.2 mm ahead of sn-pg)
    ax=np.abs(X); part=STD['sto']-0.5-2.0*(ax/18.0)**2; CH=23.0; H0=STD['lip_h']
    hl=H0*np.clip(1-(ax/CH)**2,0,1)**0.6+0.5      # the lower lip's red height: full at the middle, closing to the corners (not one band)
    zc=part-0.45*hl; wl=np.where(Z>zc,np.exp(-((Z-zc)/(0.6*hl))**2),np.exp(-((Z-zc)/(0.42*hl))**2))
    front=sm(4.5-0.33*ax,9.5-0.33*ax,Y)
    Y=Y+STD['lip_fill']*wl*np.clip(1-(ax/CH)**2,0,1)*front*sm(part+0.6,part-0.2,Z)
    # the jaw narrower across the angles (John: too square; go-go 105 against Farkas's 94.5 for women)
    ax=np.abs(X); X=X-sg*ax*STD['jaw']*np.exp(-((Z+26)/20.0)**2)*sm(18,45,ax)*sm(-70,-90,Y)      # (behind the cheek only: written sm(-110,-85,Y) it acted in front of -85 mm, on the whole lower face, and took 9 to 11 mm off its width)
    # the chin's base tapered (John: square in 3/4). The sculpt's chin is 49 mm wide 4.5 mm above the menton, a flat base; a woman's
    # chin is about as wide as the alar base or the inner canthi (32 to 35 mm), so the outline is drawn in toward the menton
    ax=np.abs(X); sc=1-(1-STD['chin_w'])*sm(-16,-54,Z)*sm(-84,-68,Z)*sm(-75,-40,Y)*sm(54,44,ax)      # one smooth ramp from the mouth's level down to the chin (as a clay resample this left a line across the jaw)
    X=X*sc
    # the chin made a ball, not a block (John: square in 3/4). Its plan section was the same from 22 mm up down to 5 mm over the bottom (an extruded
    # box with a tight bottom edge), so every oblique view showed a vertical edge and a corner. Below its widest height the sections now shrink
    # toward an axis 16 mm behind the chin's front along an ellipse, as the mental protuberance does; the width at its widest stays 33 mm.
    if STD['chin_ball']>0:
        fm=(np.abs(X)<2)&(np.abs(Z-STD['chin_ball_z'])<2)&(Y>-20); yc=Y[fm].max()-16.0 if fm.any() else -6.0
        tt=np.clip((STD['chin_ball_z']-Z)/STD['chin_ball'],0,0.85); sb=np.sqrt(1-tt*tt); wb=sm(30,16,np.abs(X))*sm(yc-16,yc-4,Y)*sm(-78,-66,Z)
        kb=1-wb*(1-sb); X=X*kb; Y=yc+(Y-yc)*kb
    # the jaw's lower border rounded (John: jaw a tad too sharp). Every version of the sculpt's lower face is a straight V in the
    # front view (width falling 2.3 mm per mm from the mouth to the chin, measured), so the jaw line met the chin at a point.
    # The mandible's border is a convex curve from the angle to the chin; the side is swelled most halfway down (z -44) and
    # not at the midline, so the mouth, the jaw angles and the chin's centre stay put (amount set to reach the chin width norm
    # of 32 to 35 mm 4.5 mm over the menton, measured 28: experimental).
    if STD.get('jaw_round',0)>0:
        ax=np.abs(X); X=X+sg*STD['jaw_round']*np.exp(-((Z-STD.get('jaw_round_z',-44.0))/STD.get('jaw_round_s',8.0))**2)*sm(6,22,ax)*sm(-75,-45,Y)
    # the lower face reshaped to one outline (John: the rounding was not smooth). It replaces the chin taper, the chin ball and
    # the jaw rounding, three local warps whose mask edges fell in one band and sheared the skin up to 120% (measured). One
    # smooth scale across x per height, so the stretch is the same at every x of a height (no band): the front outline (skin in
    # front of y -40) is brought to one convex curve from the mouth's level (z -22, kept) to the menton,
    # W(z) = W0 (1 - t^p)^(1/p), t = (-22 - z) / (-22 - me), with p set so the chin is 34 mm wide 4.5 mm over the menton
    # (the woman's chin: 32 to 35, about the alar base or the inner canthi). The scale fades out behind the chin and the jaw.
    if STD.get('lower',0) and ((Y>-40)&(Z<-30)).sum()>100:
        zs_=np.arange(-64.0,-17.0,1.0); fw=(Y>-40)
        Wr=np.array([2*np.abs(X[fw&(np.abs(Z-q)<0.5)]).max() if (fw&(np.abs(Z-q)<0.5)).any() else np.nan for q in zs_])
        ok=~np.isnan(Wr); Wr=np.interp(zs_,zs_[ok],Wr[ok])
        z0,me=-22.0,STD['me']; W0=np.interp(z0,zs_,Wr); tt=np.clip((z0-zs_)/(z0-me),0,1)
        cw=STD.get('chin_w45',34.0); t45=(z0-(me+4.5))/(z0-me); from scipy.optimize import brentq
        p=brentq(lambda q:W0*(1-t45**q)**(1/q)-cw,1.01,4.0)
        Wt=W0*np.clip(1-tt**p,0,1)**(1/p)
        from scipy.ndimage import gaussian_filter1d
        sz=np.clip(Wt/np.maximum(Wr,1e-3),STD.get('lower_min',0.8),STD.get('lower_max',1.12)); sz[zs_>=z0]=1.0
        sz=np.where(zs_<me+1.5,np.interp(me+1.5,zs_,sz),sz)      # (under the menton: held at the chin's bottom value)
        sz=gaussian_filter1d(sz,STD.get('lower_s',2.5)); sz[zs_>=z0+3]=1.0
        k=np.interp(Z,zs_,sz,left=sz[0],right=1.0)
        fade=sm(-82,-58,Y)*sm(-80,-68,Z)      # (behind the jaw's front and down the throat: no change)
        X=X*(1+(k-1)*fade); STD['_lower_p']=float(p)
    # the ears (John: elves, then more rounding): the sculpt's pointed ear is taken off (laid flat on the head's side, read from
    # the skin round it) and the Face Creator's own human ear set in its place, at 59 mm tall (Farkas: 59 +- 4 for women)
    ax=np.abs(X); box=(Y>-142)&(Y<-68)&(Z>2)&(Z<80)
    ring=(ax>40)&(Y>-175)&(Y<-40)&(Z>-12)&(Z<100)&~box
    if ring.sum()<50 or not box.any(): return np.stack([X,Z,Y],1)
    near=ring&(Y>-165)&(Y<-45)&(Z>-20)&(Z<100)
    def feat(y,z): y=(y+105)/40.0; z=(z-40)/45.0; return np.stack([1+0*y,y,z,y*y,y*z,z*z,y**3,y*y*z,y*z*z,z**3],1)
    co=np.linalg.lstsq(feat(Y[near],Z[near]),ax[near],rcond=None)[0]      # the head's side as a smooth cubic patch under the ear
    xh=ax.copy(); xh[box]=feat(Y[box],Z[box])@co; p=ax-xh
    fb=sm(-146,-138,Y)*sm(-68,-76,Y)*sm(2,8,Z)*sm(84,76,Z); we=sm(0.5,4.0,p)*fb      # (p is read off a smooth patch, so the weight is smooth: no tears)
    ta=np.radians(STD['ear_tilt']); cy,cz=STD['ear_c']; dy,dz=Y-cy,Z-cz; u=dy*np.cos(ta)-dz*np.sin(ta); v=dy*np.sin(ta)+dz*np.cos(ta)
    rho=np.sqrt((u/STD['ear_w'])**2+(v/STD['ear_h'])**2)+1e-9; r2=np.where(rho>0.7,0.7+0.3*np.tanh((rho-0.7)/0.3),rho); k_=1+we*(r2/rho-1)
    Y=cy+dy*k_; Z=cz+dz*k_
    p2=STD['ear_out']*np.tanh(np.maximum(p,0)/STD['ear_out']); X=np.where(box,sg*(xh+p+we*(p2-p)),X)
    out=np.stack([X,Z,Y],1)
    if F is not None:
        import scipy.sparse as sp
        n=len(V); i=np.concatenate([F[:,0],F[:,1],F[:,2],F[:,1],F[:,2],F[:,0]]); j=np.concatenate([F[:,1],F[:,2],F[:,0],F[:,0],F[:,1],F[:,2]])
        A=sp.coo_matrix((np.ones(len(i)),(i,j)),shape=(n,n)).tocsr(); A.data[:]=1; deg=np.maximum(np.asarray(A.sum(1)).ravel(),1)
        def relax(P,w,it):
            for _ in range(it): P=P+w[:,None]*0.5*((A@P)/deg[:,None]-P)
            return P
        # the lower lip's surface relaxed under the parting line: the sculpt's crease across it goes, the roll stays
        ax=np.abs(out[:,0]); Zc=out[:,1]; Yc=out[:,2]; fr=sm(3.0-0.33*ax,7.0-0.33*ax,Yc)
        below=sm(part-hl+1.0,part-hl-1.5,Zc)*sm(part-15,part-12,Zc)*sm(30,26,ax)*fr      # under the lip's red border: the sculpt's band-shaped roll melted into the chin's slope
        out=relax(out,below,STD['lip_melt'])
        wlip=sm(part-hl-3,part-hl,Zc)*sm(part-0.4,part-1.6,Zc)*sm(25,21,ax)*fr
        out=relax(out,wlip,STD['lip_relax'])
        # the flattened ear patch relaxed into the head's side
        out=relax(out,we*sm(0.5,0.9,rho),6)      # (the pulled-in rim eased)
    return out
V=warp(d['V'],d['F']); E=warp(d['EV']); F=d['F']; EF=d['EF']
np.savez(OUTN,V=V,F=F,EV=E,EF=EF,src=json.dumps(src),std=json.dumps(STD))
if __name__=='__main__':
    allV=np.vstack([V,E]); allF=np.vstack([F,EF+len(V)])
    rx=lambda q:(lambda c,s_:np.array([[1,0,0],[0,c,-s_],[0,s_,c]]))(np.cos(np.radians(q)),np.sin(np.radians(q)))
    def row(c,half,views,res=640):
        o=[]
        for Rm,lab in views:
            zb,nb,m=render(allV,allF,Rm,c,half,res); im=Image.fromarray(clay(nb,m,'key')); ImageDraw.Draw(im).text((6,6),lab,fill=(255,255,90)); o.append(np.array(im))
        return np.hstack(o)
    c=np.array([0,22.0,-45.0])
    r1=row(c,125,[(rot_y(0),'front'),(rot_y(-35),'3/4'),(rot_y(-90),'side'),(rot_y(-145),'back 3/4')])
    r1b=row(np.array([-78,38.0,-100.0]),45,[(rot_y(-90),'ear side'),(rot_y(-45),'ear 3/4'),(rot_y(0),'ear front'),(rot_y(-180),'ear back')])
    c2=np.array([0,5.0,0.0])
    r2=row(c2,62,[(rot_y(0),'face front'),(rot_y(-35),'face 3/4'),(rot_y(-90),'face side'),(rx(-55),'from below')])
    c3=np.array([0,-20.0,5.0]); r3=row(c3,30,[(rot_y(0),'mouth front'),(rot_y(-35),'mouth 3/4'),(rot_y(-90),'mouth side'),(rx(25),'mouth from above')])
    Image.fromarray(np.vstack([r1,r2,r3,r1b])).save(sys.argv[1] if len(sys.argv)>1 else '/tmp/wf/ff/std.png')
    print(src, 'apex rel sn',apex)
