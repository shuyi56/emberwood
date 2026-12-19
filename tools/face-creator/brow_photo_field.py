#!/usr/bin/env python3
"""Brow field from a photo: hair angles along the brow with a structure tensor (John 2026-12-18, the brushed-up brow).
    python3 brow_photo_field.py   (reads the photo path below; writes orient.png and photo_field.json in the working folder)
The angles are read per station for the upper and lower half of the band, against the photo brow's own spine."""
import numpy as np, json
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, sobel
im=np.asarray(Image.open(''+__import__('sys').argv[1]+'').convert('RGB')).astype(float)
L=im.mean(2); H,W=L.shape
# the brow band: dark hair pixels in the top part of the photo (above the lid crease, y < 430)
dark=(L<np.percentile(L[60:430],30)); dark[430:]=False; dark[:40]=False
# spine: per column, the median y of dark pixels (smoothed); band edges: 15th and 85th percentile
xs=np.arange(W); cy=np.full(W,np.nan); y0=cy.copy(); y1=cy.copy()
for x in xs:
    yy=np.nonzero(dark[:,max(0,x-6):x+7].any(1))[0]
    if len(yy)>40: cy[x]=np.median(yy); y0[x]=np.percentile(yy,12); y1[x]=np.percentile(yy,88)
ok=~np.isnan(cy); xa,xb=xs[ok].min(),xs[ok].max()
from scipy.interpolate import UnivariateSpline
sp=UnivariateSpline(xs[ok],cy[ok],k=3,s=ok.sum()*40); s0=UnivariateSpline(xs[ok],y0[ok],k=3,s=ok.sum()*60); s1=UnivariateSpline(xs[ok],y1[ok],k=3,s=ok.sum()*60)
# structure tensor of the luminance: the hairs' direction is across the gradient
gx=sobel(L,1); gy=sobel(L,0); sig=6
Jxx=gaussian_filter(gx*gx,sig); Jyy=gaussian_filter(gy*gy,sig); Jxy=gaussian_filter(gx*gy,sig)
theta=0.5*np.arctan2(2*Jxy,Jxx-Jyy)+np.pi/2      # (hair direction, image axes, y down)
coh=np.sqrt((Jxx-Jyy)**2+4*Jxy**2)/(Jxx+Jyy+1e-9)
res=dict(f=[],up=[],lo=[],spine=[],height_px=[])
out=Image.fromarray(im.astype(np.uint8)); d=ImageDraw.Draw(out)
for f in np.linspace(0.03,0.97,15):
    x=int(xa+f*(xb-xa)); tang=np.degrees(np.arctan(-sp.derivative()(x)))
    vals={}
    for name,(a,b) in (('up',(s0(x),sp(x))),('lo',(sp(x),s1(x)))):
        ys=np.arange(int(a),int(b)+1); m=np.zeros_like(L,bool); m[ys,max(0,x-12):x+13]=True; m&=dark
        th=theta[m]; w=coh[m]; c=np.sum(w*np.cos(2*th)); s=np.sum(w*np.sin(2*th)); t=0.5*np.arctan2(s,c)
        ang=np.degrees(np.arctan2(-np.sin(t),np.cos(t)))      # (y up)
        if np.cos(t)<0: ang=np.degrees(np.arctan2(np.sin(t),-np.cos(t)))
        ang=(ang+90)%180-90      # (an axis: -90..90, positive up and out toward the tail)
        vals[name]=ang-tang
        ym=0.5*(a+b); L0=30; d.line([(x,ym),(x+L0*np.cos(np.radians(ang)),ym-L0*np.sin(np.radians(ang)))],fill=(0,255,0) if name=='up' else (255,60,0),width=3)
    res['f'].append(round(float(f),3)); res['up'].append(round(float(vals['up']),1)); res['lo'].append(round(float(vals['lo']),1)); res['spine'].append(round(float(tang),1)); res['height_px'].append(round(float(s1(x)-s0(x)),1))
for x in range(xa,xb,4): d.point([(x,float(sp(x)))],fill=(0,200,255)); d.point([(x,float(s0(x)))],fill=(255,255,0)); d.point([(x,float(s1(x)))],fill=(255,255,0))
out.crop((0,0,W,520)).save('orient.png'); json.dump(res,open('photo_field.json','w')); print(json.dumps(res)); print('brow x span px',xa,xb)
