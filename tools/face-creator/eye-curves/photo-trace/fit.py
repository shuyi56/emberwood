import json, numpy as np
from PIL import Image, ImageDraw, ImageFont
d=json.load(open('trace/raw.json')); X=np.array(d['x'],float); T=np.array(d['top'],float)+0.5; B=np.array(d['bot'],float)+0.5
OUT=np.array([176.0,247.0]); INN=np.array([335.0,262.5])       # corners placed by eye on 8x and 10x crops (outer hidden under the lash shadow)
icx,icy,ir=d['iris']
# hand points near the inner corner, where the caruncle cuts the mask (read off the 10x crop)
hu=[(305,242.5),(312,245),(320,249.5),(328,255.5)]; hl=[(300,259),(305,259.5),(310,260),(318,260.5),(326,261),(331,261.8)]      # (the mask loses the lavender sclera past x 295, where the caruncle starts)
def bs_basis(t,knots,k=3):
    n=len(knots)-k-1; Bm=np.zeros((len(t),n))
    for i in range(n):
        Bm[:,i]=_b(t,knots,i,k)
    return Bm
def _b(t,kn,i,k):
    if k==0:
        r=((kn[i]<=t)&(t<kn[i+1])).astype(float)
        if kn[i+1]==kn[-1]: r[t==kn[-1]]=1.0*(kn[i]<kn[i+1])
        return r
    a=np.zeros_like(t); c=np.zeros_like(t)
    if kn[i+k]>kn[i]: a=(t-kn[i])/(kn[i+k]-kn[i])*_b(t,kn,i,k-1)
    if kn[i+k+1]>kn[i+1]: c=(kn[i+k+1]-t)/(kn[i+k+1]-kn[i+1])*_b(t,kn,i+1,k-1)
    return a+c
def fit(px,py,nint=8,lam=1.0):
    # y(x) from the outer corner to the inner, a cubic B-spline with both corners pinned, Huber-reweighted
    px=np.r_[OUT[0],px,INN[0]]; py=np.r_[OUT[1],py,INN[1]]
    kn=np.r_[[OUT[0]]*4,np.linspace(OUT[0],INN[0],nint+1)[1:-1],[INN[0]]*4]
    A=bs_basis(px,kn); w=np.ones(len(px)); w[0]=w[-1]=1e4
    for it in range(8):
        n=A.shape[1]; Dm=np.diff(np.eye(n),2,axis=0)
        c=np.linalg.solve((A*w[:,None]).T@A+lam*Dm.T@Dm,(A*w[:,None]).T@py); res=py-A@c
        s=1.4826*np.median(np.abs(res[1:-1]))+1e-6; w[1:-1]=np.minimum(1,1.5*s/np.maximum(np.abs(res[1:-1]),1e-9))
    xs=np.linspace(OUT[0],INN[0],400); return xs,bs_basis(xs,kn)@c,res,w
ku=(X>183)&(X<304); kl=(X>183)&(X<295)
xu,yu,ru,wu=fit(np.r_[X[ku],[p[0] for p in hu]],np.r_[T[ku],[p[1] for p in hu]])
xl,yl,rl,wl=fit(np.r_[X[kl],[p[0] for p in hl]],np.r_[B[kl],[p[1] for p in hl]])
ipx=2*ir; mm=11.7/ipx
W=INN-OUT; Lc=np.hypot(*W); ang=np.degrees(np.arctan2(-(INN[1]-OUT[1]),INN[0]-OUT[0]))
# heights perpendicular to the corner line, + up
nvec=np.array([W[1],-W[0]])/Lc
if nvec[1]>0: nvec=-nvec
def perp(x,y): P=np.stack([x,y],1)-OUT; return P@ (W/Lc), P@nvec
su,hu_=perp(xu,yu); sl,hl_=perp(xl,yl); hl_=-hl_
iu=hu_.argmax(); il=hl_.argmax()
M={'iris_px':ipx,'mm_per_px':mm,'slit_px':Lc,'slit_iris':Lc/ipx,'slit_mm':Lc*mm,'tilt_deg_outer_up':-ang if False else float(np.degrees(np.arctan2(INN[1]-OUT[1],INN[0]-OUT[0]))),
   'upper_peak_from_outer':su[iu]/Lc,'upper_peak_h_iris':hu_[iu]/ipx,'lower_low_from_outer':sl[il]/Lc,'lower_low_h_iris':hl_[il]/ipx,
   'opening_h_iris':(hu_[iu]+hl_[il])/ipx,'aspect_h_over_w':(hu_[iu]+hl_[il])/Lc,
   'iris_centre_from_outer':float(((np.array([icx,icy])-OUT)@(W/Lc))/Lc),'upper_cover_of_iris_iris':float((perp(np.array([icx]),np.array([icy-ir]))[1][0]-np.interp(icx,xu,hu_))/ipx),
   'upper_trace_rms_px':float(np.sqrt(np.mean((ru*wu)[1:-1]**2))),'lower_trace_rms_px':float(np.sqrt(np.mean((rl*wl)[1:-1]**2)))}
for k,v in M.items(): print('%-28s %.3f'%(k,v))
json.dump({'outer':OUT.tolist(),'inner':INN.tolist(),'upper':[xu.tolist(),yu.tolist()],'lower':[xl.tolist(),yl.tolist()],'iris':[icx,icy,ir],'measures':M,
           'upper_rel':[ (su/Lc).tolist(),(hu_/Lc*2).tolist()],'lower_rel':[(sl/Lc).tolist(),(hl_/Lc*2).tolist()]},open('/mnt/project-files/eye-shape/ref-smooth/lid-trace.json','w'))
# the sheet: photo with raw trace (small dots), fitted margins, corners, corner line, iris circle, peak marks
im=Image.open('/mnt/project-files/eye-shape/ref-smooth/ref.jpg').convert('RGB')
x0,y0,x1,y1,k=160,195,345,280,7
c=im.crop((x0,y0,x1,y1)).resize(((x1-x0)*k,(y1-y0)*k),Image.LANCZOS); D=ImageDraw.Draw(c)
f=lambda x,y:((x-x0)*k,(y-y0)*k)
for x,y in zip(X,T): D.point(f(x,y),fill=(255,255,255))
for x,y in zip(X,B): D.point(f(x,y),fill=(255,255,255))
D.line([f(*p) for p in zip(xu,yu)],fill=(255,40,40),width=4); D.line([f(*p) for p in zip(xl,yl)],fill=(40,255,80),width=4)
D.line([f(*OUT),f(*INN)],fill=(255,255,0),width=2)
for P in (OUT,INN): D.ellipse([f(*P)[0]-8,f(*P)[1]-8,f(*P)[0]+8,f(*P)[1]+8],outline=(255,255,0),width=3)
D.ellipse([f(icx-ir,icy-ir),f(icx+ir,icy+ir)],outline=(0,220,255),width=2)
for xx,yy in ((xu[iu],yu[iu]),(xl[il],yl[il])): D.line([f(xx,yy-4),f(xx,yy+4)],fill=(255,255,255),width=3)
# legend panel
fnt=ImageFont.load_default()
pan=Image.new('RGB',(c.size[0],210),(24,26,30)); P=ImageDraw.Draw(pan)
L=['Lid margins traced on the photo (unit: iris width, %.0f px = 11.7 mm)'%ipx,
   'red: upper margin   green: lower margin   white dots: raw edge of the opening   yellow: corners and corner line   cyan: iris',
   'slit (corner to corner): %.2f iris = %.1f mm        opening height: %.2f iris        height / width: %.2f'%(M['slit_iris'],M['slit_mm'],M['opening_h_iris'],M['aspect_h_over_w']),
   'corner line: inner corner %.1f deg below the outer'%M['tilt_deg_outer_up'],
   'upper lid: peak %.0f%% of the way from the outer corner, %.2f iris above the corner line'%(100*M['upper_peak_from_outer'],M['upper_peak_h_iris']),
   'lower lid: lowest %.0f%% of the way from the outer corner, %.2f iris below the corner line'%(100*M['lower_low_from_outer'],M['lower_low_h_iris']),
   'iris centre %.0f%% from the outer corner; upper lid covers %.2f iris of it'%(100*M['iris_centre_from_outer'],M['upper_cover_of_iris_iris']),
   'outer corner placed by eye: it sits under the lash shadow (mask ends 7 px short of it)']
for i,s in enumerate(L): P.text((12,10+i*24),s,fill=(230,230,230),font=fnt)
out=Image.new('RGB',(c.size[0],c.size[1]+pan.size[1])); out.paste(c,(0,0)); out.paste(pan,(0,c.size[1])); out.save('/mnt/project-files/eye-shape/ref-smooth/lid-trace.png')
