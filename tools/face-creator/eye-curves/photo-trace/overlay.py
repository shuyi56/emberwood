import json,sys,numpy as np
from PIL import Image, ImageDraw
dump,views,out=sys.argv[1:4]
d=json.load(open(dump)); S=d['S']; I=d['info']; nb=I['nb']; R=np.array(d['rings'])
ec=sorted(d['ecs'],key=lambda c:-c[0]); ipd=np.linalg.norm(np.subtract(ec[0],ec[1])); half=0.2*ipd; ec=ec[0]
W,H=640,480
def px(P):  # orbit frame -> three (x, z, -y) -> image
    X=P[:,0]; Y=P[:,2]
    return np.stack([(X-ec[0])/(half*W/H)*W/2+W/2, H/2-(Y-ec[1])/half*H/2],1)
wet=px(R[I['wet']//nb])
T=json.load(open('/mnt/project-files/eye-shape/ref-smooth/lid-trace.json'))
# the photo's curves placed on the model's own corners (the photo's eye is the subject's left seen from the front; the
# model's x>0 eye renders with its outer corner on the right, the photo's on the left, so the photo is mirrored)
io=np.argmax(wet[:,0]); ii=np.argmin(wet[:,0]); O=wet[io]; Iq=wet[ii]
if len(sys.argv)>4:      # anchor on another build's tips (the sharp-cornered one: the traced corners themselves)
    d2=json.load(open(sys.argv[4])); R2=np.array(d2['rings']); w2=px(R2[d2['info']['wet']//nb]); O=w2[np.argmax(w2[:,0])]; Iq=w2[np.argmin(w2[:,0])]
def place(rel,up):
    s,h=map(np.array,rel); Wv=Iq-O; L=np.hypot(*Wv); n=np.array([Wv[1],-Wv[0]])/L
    if n[1]>0: n=-n
    return O+s[:,None]*Wv+((1 if up else -1)*h*L/2)[:,None]*n
U=place(T['upper_rel'],True); Lo=place(T['lower_rel'],False)
# model's own margins: split the wet ring at the corners
wu=wet[:nb//2+1]; wl=np.vstack([wet[nb//2:],wet[:1]])
def gap(A,Bc):  # per point of A, nearest distance to polyline B (px), in iris units below
    return np.array([np.min(np.hypot(*(Bc-a).T)) for a in A])
ipx=2*S.get('iris_r',0) if False else None
mmpx=(W/2)/(half*W/H)*S['mm']      # px per mm on this render
gu=gap(U,wu)/mmpx; gl=gap(Lo,wl)/mmpx
print('model slit %.1f mm, photo upper-lid gap: mean %.2f max %.2f mm; lower: mean %.2f max %.2f mm'%(np.hypot(*(Iq-O))/mmpx,gu.mean(),gu.max(),gl.mean(),gl.max()))
res={}
for v in ['tex-front','clay-front']:
    im=Image.open('%s/Warden-eye-%s.png'%(views,v)).convert('RGB'); D=ImageDraw.Draw(im)
    D.line([tuple(p) for p in U],fill=(255,40,40),width=2); D.line([tuple(p) for p in Lo],fill=(40,255,80),width=2)
    D.line([tuple(O),tuple(Iq)],fill=(255,255,0),width=1)
    D.line([tuple(p) for p in wet],fill=(0,200,255),width=1)
    res[v]=im
o=Image.new('RGB',(1280,480)); o.paste(res['tex-front'],(0,0)); o.paste(res['clay-front'],(640,0)); o.save(out)
json.dump({'upper_gap_mm':[float(gu.mean()),float(gu.max())],'lower_gap_mm':[float(gl.mean()),float(gl.max())]},open(out+'.json','w'))
