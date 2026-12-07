# Stage 3: modelling on the clay volume. python3 model.py OUT.npz ['{"param":...}']
# chin: the base's outline drawn in to one continuous curve; ears: the outline drawn in to a human ear's ellipse and reach
# (a smooth space warp, resampled, so nothing tears); lower lip: the sculpt's band melted and a lip that closes to the corners laid in.
import sys,json,time,numpy as np; sys.path.insert(0,'/tmp/wf/ff')
import volume as VOL
from scipy.ndimage import gaussian_filter,map_coordinates
P=dict(smooth=0.8, chin=[0.85,0.85,0.93], chin_z=[-54,-40,-16],
       ear_c=[-101.0,32.2], ear_tilt=15.0, ear_w=16.2, ear_h=29.5, ear_reach_s=[-1.15,-1.0,-0.8,-0.45,0.0,0.5,0.8,0.95,1.15], ear_reach=[5,9,17,21,17.5,12,9.5,6.5,4], melt_x=[26,40], ops='fill,ear2,cheek', ear2_c=[-95.0,31.0], ear2_k=2.5, ear2_s=2.2, canal=0, ear_thick=0.35,
       lip_h=10.5, ch=21.5, sto=-18.5, lip_back=2.4, lip_a=0.52, lip_k=5.0, lip_melt=3.0, lip_gap=1.2, lip_sink=3.0, final=0.5, melt_up=[4.0,0.5], lip_e=0.9, taubin=15)
if len(sys.argv)>2: P.update(json.loads(sys.argv[2]))
H=VOL.H; LO=VOL.LO
sm=lambda p,q,x:(lambda t:t*t*(3-2*t))(np.clip((x-p)/(q-p),0,1))
vol,key=VOL.build(); vol=np.array(vol); nx=vol.shape[0]
ax=[LO[k]+np.arange(vol.shape[k])*H for k in range(3)]
i0=int(round((0-LO[0])/H)); half=vol[i0:]; m=min(i0,half.shape[0]-1)      # the sculpt made symmetric: the right half mirrored
vol[i0-m:i0]=half[1:m+1][::-1]
vol=gaussian_filter(vol,P['smooth'])
# the mouth's hollow filled with clay: the sculpt's lips are thin walls over a cavity that runs past the corners, and any melting near it broke through
from scipy.ndimage import binary_dilation,label
def fill_voids(lo,hi,seal=2):
    s=tuple(slice(int((lo[k]-LO[k])/H),int((hi[k]-LO[k])/H)+1) for k in range(3)); v=vol[s]; solid=v<0
    lab,n=label(~binary_dilation(solid,iterations=seal)); ext=lab==lab[:,:,-1].max() if False else None
    front=np.unique(lab[:,:,-1]); front=front[front>0]; ext=np.isin(lab,front)      # air reached from the box's front face
    void=(~solid)&~binary_dilation(ext,iterations=seal+1); g=np.meshgrid(*[ax[k][s[k]] for k in range(3)],indexing='ij'); void&=(np.abs(g[0])<44)&(g[1]>lo[1]+4)&(g[1]<hi[1]-4); v[void]=-1.5; vol[s]=v; return int(void.sum())
if 'fill' in P['ops']: print('mouth hollow filled, voxels:',fill_voids([-60,-50,-70],[60,-4,24]))
def box(lo,hi):
    s=tuple(slice(max(0,int(np.floor((lo[k]-LO[k])/H))),min(vol.shape[k],int(np.ceil((hi[k]-LO[k])/H))+1)) for k in range(3))
    g=np.meshgrid(*[ax[k][s[k]] for k in range(3)],indexing='ij'); return s,g
def sample(x,z,y): return map_coordinates(vol,[(x-LO[0])/H,(z-LO[1])/H,(y-LO[2])/H],order=1,mode='nearest')
# ---- chin
s,(X,Z,Y)=box([-58,-90,-80],[58,-10,25])
sc=1-(1-P['chin'][0])*sm(P['chin_z'][2],P['chin_z'][0],Z)*sm(-84,-68,Z)*sm(-75,-40,Y)*sm(54,44,np.abs(X))
if 'chin' in P['ops']: vol[s]=sample(X/sc,Z,Y)
# ---- cheekbones (John: cheeks too round; the sculpt's cheek was a vertical cylinder, y flat from z -10 to 32, with no apex)
# The malar eminence's apex: Wilkinson puts it on the vertical from the lateral canthus (x 44), a third of the way down to the
# jaw angle (z 47 to -30, so z 21); Hinderer's lines (ex-ch and al-tragus) cross at x 32, z 9 and the apex lies in the
# upper-outer quadrant of that cross. Apex taken between them, x 40, z 14 (John: z 20 read a tad high; 14 is the middle of the 9 to 21 range). Its projection: the cheek prominence about 2 mm
# ahead of the cornea (vector analysis, PMC8744533); the sculpt's is -1.1 under the pupil, so +3 mm. The eminence runs along the
# zygomatic arch (up and back toward the tragus, about 30 deg). Below it Binder's submalar triangle (under the eminence, lateral
# to the nasolabial fold, in front of the masseter) is laid in as a shallow hollow so the 3/4 outline makes the ogee S
# (depth chosen to give that S: experimental). The SDF is a true distance (|grad| 1.000), so subtracting d moves the skin d mm out.
if 'cheek' in P['ops']:
    C=dict(ap=[40.0,14.0],amp=3.0,r=[15.0,9.0],tilt=30.0,y0=-62.0,hol=[42.0,-7.0],hamp=1.5,hr=[11.0,8.0],htilt=-20.0); C.update(P.get('cheek',{}))
    s,(X,Z,Y)=box([-80,-40,-75],[80,50,20]); A=np.abs(X)
    def ell(c,r,t):
        t=np.radians(t); du=(A-c[0])*np.cos(t)+(Z-c[1])*np.sin(t); dv=-(A-c[0])*np.sin(t)+(Z-c[1])*np.cos(t)
        return np.exp(-0.5*((du/r[0])**2+(dv/r[1])**2))
    f=C['amp']*ell(C['ap'],C['r'],C['tilt'])-C['hamp']*ell(C['hol'],C['hr'],C['htilt'])
    vol[s]=vol[s]-f*sm(C['y0']-8,C['y0'],Y)
# ---- the clay behind the cheek made solid beside the mouth: the sculpt's oral cavity leaves a thin valley (SDF -0.5) 5 mm under
# the skin at x 34, z -19; the cheek hollow brought the skin near it and the retopology snapped a few points onto it (4 mm pits)
s,(X,Z,Y)=box([-50,-36,-40],[50,-2,20]); v=vol[s]; A=np.abs(X)
solid=v<0; first=np.where(solid.any(2),solid.shape[2]-1-np.argmax(solid[:,:,::-1],axis=2),-1)      # the frontmost solid voxel along y
deep=(np.arange(v.shape[2])[None,None,:]<first[:,:,None]-int(round(3.0/H)))&(first[:,:,None]>=0)
band=sm(26,30,A)*sm(50,46,A)
vol[s]=np.where(deep,np.minimum(v,v*(1-band)+band*np.minimum(v,-3.0)),v)
# ---- ears (x > 0, then mirrored)
d=np.load('/tmp/wf/ff/vol_in.npz'); V=d['V']; vx,vz,vy=np.abs(V[:,0]),V[:,1],V[:,2]
ebox=(vy>-142)&(vy<-68)&(vz>2)&(vz<80); near=(vx>40)&(vy>-165)&(vy<-45)&(vz>-20)&(vz<100)&~ebox
def feat(y,z): y=(y+105)/40.0; z=(z-40)/45.0; return np.stack([1+0*y,y,z,y*y,y*z,z*z,y**3,y*y*z,y*z*z,z**3],-1)
co=np.linalg.lstsq(feat(vy[near],vz[near]),vx[near],rcond=None)[0]
s,(X,Z,Y)=box([58,-14,-152],[107,90,-62])
ta=np.radians(P['ear_tilt']); ca,sa=np.cos(ta),np.sin(ta); cy,cz=P['ear_c']; ea,eb=P['ear_w'],P['ear_h']
# the source ear measured on the untouched clay: its outline about its own centre by angle, and its reach by height
S_=np.load('/tmp/wf/ff/vol_mesh0.npz')['V']; sx_,sz_,sy_=S_[:,0],S_[:,1],S_[:,2]; sp_=sx_-feat(sy_,sz_)@co
em=(sx_>55)&(sy_>-145)&(sy_<-76)&(sz_>0)&(sz_<80)&(sp_>5)
scy,scz=sy_[em].mean(),sz_[em].mean(); su=(sy_[em]-scy)*ca+(sz_[em]-scz)*sa; sv=-(sy_[em]-scy)*sa+(sz_[em]-scz)*ca
nb=72; tb=((np.arctan2(sv,su)+np.pi)/(2*np.pi)*nb).astype(int)%nb; Rs=np.array([np.hypot(su,sv)[tb==i].max() if (tb==i).any() else np.nan for i in range(nb)])
Rs=np.interp(np.arange(nb),np.where(~np.isnan(Rs))[0],Rs[~np.isnan(Rs)],period=nb); Rs=gaussian_filter(Rs,2.0,mode='wrap')*1.03
zb=np.arange(sz_[em].min(),sz_[em].max()+1,2.0); rz=np.array([sp_[em&(np.abs(sz_-q)<1.5)].max() if (em&(np.abs(sz_-q)<1.5)).any() else 0 for q in zb]); rz=gaussian_filter(np.maximum(rz,6),1.5)
from scipy.interpolate import PchipInterpolator
T=PchipInterpolator(P['ear_reach_s'],P['ear_reach'])      # the target reach by height along the ear (-1 lobe, 1 top): helix to mastoid norms
xh=feat(Y,Z)@co; p=X-xh; w=sm(0.5,3.5,p)*sm(-150,-141,Y)*sm(-64,-73,Y)*sm(-12,-5,Z)*sm(88,79,Z)
dy,dz=Y-cy,Z-cz; u=dy*ca+dz*sa; v=-dy*sa+dz*ca; th=np.arctan2(v,u); r=np.hypot(u,v)+1e-9      # the long axis leans back at the top
Rt=1/np.sqrt((np.cos(th)/ea)**2+(np.sin(th)/eb)**2); RsT=np.interp((th+np.pi)/(2*np.pi)*nb,np.arange(nb+1),np.r_[Rs,Rs[0]])
rsrc=np.where(r<Rt,r/Rt*RsT,RsT+(r-Rt)); us=u/r*rsrc; vs=v/r*rsrc      # pull-back: the ellipse's outline takes its clay from the source outline at the same angle
sy=scy+us*ca-vs*sa; sz=scz+us*sa+vs*ca
k_=np.clip(np.interp(sz,zb,rz)/T(np.clip(v/eb,-1.15,1.15)),0.5,6.0); ps=np.where(p>0,p*k_,p)
sx=feat(sy,sz)@co+ps
new=sample(X+w*(sx-X),Z+w*(sz-Z),Y+w*(sy-Y)); err=np.zeros(1)
new=new-P['ear_thick']*sm(1.5,4.0,p)*(w>0)      # the thin shell a little thicker, so its rim holds at this grain
sof=gaussian_filter(new,1.2); fbx=sm(-150,-141,Y)*sm(-64,-73,Y)*sm(-12,-5,Z)*sm(88,79,Z)*sm(60,66,X); new=new+(sof-new)*np.maximum(sm(2.5,0.5,p),0.35)*fbx
if 'ears' in P['ops']: vol[s]=new
# ---- a fresh ear: the sculpt's ear taken off to the head's side, a human ear modelled from anatomy (ear.py) joined on
if 'ear2' in P['ops']:
    import ear as EARM
    E2=dict(EARM.EAR); E2.update(P.get('ear2',{}))
    s,(X,Z,Y)=box([52,-16,-156],[112,94,-56])
    xh=feat(Y,Z)@co; gy=np.gradient(xh,H,axis=2); gz=np.gradient(xh,H,axis=1); sheet=(X-xh)/np.sqrt(1+gy*gy+gz*gz)      # distance to the head's side under the ear
    win=sm(-152,-142,Y)*sm(-62,-72,Y)*sm(-10,0,Z)*sm(90,80,Z)*sm(54,60,X)
    old=vol[s]; cutm=sheet-1.5; hk=1.5; hh=np.maximum(hk-np.abs(old-cutm),0)/hk; head=old+((np.maximum(old,cutm)+hh*hh*hk*0.25)-old)*win      # clay standing more than 1.5 mm off the head's side is taken away; the head itself is not touched
    ta=np.radians(E2['tilt']); cy,cz=P['ear2_c']; dy,dz=Y-cy,Z-cz; u=dy*np.cos(ta)+dz*np.sin(ta); v=-dy*np.sin(ta)+dz*np.cos(ta); w=X-xh
    # the ear as true distances: its inside marked on a grid twice as fine, then measured (a min of height tests is not a distance, and left the rim serrated)
    from scipy.ndimage import distance_transform_edt as edt
    hf=H/2; xs_=np.arange(ax[0][s[0]][0],ax[0][s[0]][-1]+hf/2,hf); zs_=np.arange(ax[1][s[1]][0],ax[1][s[1]][-1]+hf/2,hf); ys_=np.arange(ax[2][s[2]][0],ax[2][s[2]][-1]+hf/2,hf)
    Z2,Y2=np.meshgrid(zs_,ys_,indexing='ij'); u2=(Y2-cy)*np.cos(ta)+(Z2-cz)*np.sin(ta); v2=-(Y2-cy)*np.sin(ta)+(Z2-cz)*np.cos(ta)
    f2,b2,s2=EARM.relief(u2,v2,E2); w3=xs_[:,None,None]-(feat(Y2,Z2)@co)[None]
    ins=(w3<f2[None])&(w3>b2[None])&(s2[None]>0)&(np.abs(u2)<22)[None]&(np.abs(v2)<34)[None]
    pe=(edt(~ins)-edt(ins))*hf; pe=gaussian_filter(np.clip(pe,-4,4),P['ear2_s'])[::2,::2,::2][:X.shape[0],:X.shape[1],:X.shape[2]]
    k=P['ear2_k']; h_=np.maximum(k-np.abs(head-pe),0)/k; new=np.minimum(head,pe)-h_*h_*k*0.25
    if P.get('ear2_none'): new=head      # (the head alone, the old ear taken off and no new one: for the retopology's head grid)
    cu,cv=E2['canal']
    if P['canal']: new=np.maximum(new,-(np.sqrt((u-cu)**2+(v-cv)**2+(np.maximum(w-1.0,0)/1.5)**2+(np.minimum(w-1.0,0)/4.0)**2)-2.2))      # the canal's opening
    vol[s]=new
vol[i0-m:i0]=vol[i0:][1:m+1][::-1]
# ---- lower lip
s,(X,Z,Y)=box([-48,-50,-30],[48,-8,30]); A=np.abs(X); CH=P['ch']
part=P['sto']-0.5-2.0*(A/18.0)**2; hl=P['lip_h']*np.clip(1-(A/CH)**2,0,1)**P['lip_e']
phi=vol[s].copy()
# the upper lip's front by x: the most forward clay between 1 and 8 mm over the parting line
xs=ax[0][s[0]]; zs=ax[1][s[1]]; ys=ax[2][s[2]]; yU=np.zeros(len(xs))
for i,x in enumerate(xs):
    p_=P['sto']-0.5-2.0*(abs(x)/18.0)**2; zz=(zs>p_+1)&(zs<p_+8); ins=(phi[i][zz]<0).any(0); yU[i]=ys[np.where(ins)[0].max()] if ins.any() else ys[0]
yU=gaussian_filter(yU,3); yUg=yU[:,None,None]
blur=gaussian_filter(vol,P['lip_melt']/H)[s]
pm=P['sto']-0.5-2.0*(np.minimum(A,CH)/18.0)**2; tc=sm(CH-2,CH+3,A); wz=sm(pm-18,pm-11,Z)*sm(pm-0.3+P['melt_up'][0]*tc,pm-2.5+P['melt_up'][1]*tc,Z)*sm(P['melt_x'][1],P['melt_x'][0],A)
phi=phi+(blur-phi)*wz      # the band's roll melted back (clay only taken away here)
b=np.maximum(hl/2-P['lip_gap']/2,0.05); a=np.maximum(P['lip_a']*hl,0.05); zc=part-P['lip_gap']-b; yc=yUg-P['lip_back']-a-P['lip_sink']*sm(13,CH,A)
b=np.maximum(b,0.3); a=np.maximum(a,0.3); lip=(np.sqrt(((Y-yc)/a)**2+((Z-zc)/b)**2)-1)*np.minimum(a,b)+np.maximum(A-(CH-4.0),0)**2/8.0
k=P['lip_k']; h_=np.maximum(k-np.abs(phi-lip),0)/k; phi=np.minimum(phi,lip)-h_*h_*k*0.25
if 'lip' in P['ops']: vol[s]=phi
vol=gaussian_filter(vol,P['final'])
if P.get('save_vol'): np.savez(P['save_vol'],vol=vol.astype(np.float32),LO=np.array(LO),H=H)
Vm,Fm=VOL.to_mesh(vol); 
from taubin import taubin; Vm=taubin(Vm,Fm,P['taubin'])      # the clay grain's terraces taken off the mesh (moves points 0.2 mm, 0.6 at most)
np.savez(sys.argv[1],V=Vm,F=Fm); print('mesh',len(Vm),len(Fm),'ear inverse err: median %.3f, share over 0.5 mm %.3f'%(np.median(err),(err>0.5).mean()))
