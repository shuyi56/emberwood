# Retopology of the standard sculpt onto the Face Creator's own layouts:
#  head: the creator's ring grid (rings z x segments th, base.npz) moved along its normals onto the sculpt's head (ears off),
#        its nose, lips and eye openings taken out and filled, so the creator's own nose, mouth and eyes sit on it;
#  ears: the creator's ear layout (rows round the outline, columns from the bowl's centre to the rim and back under the flap)
#        laid on the sculpt's ear (ear.py) and snapped to its clay.
# python3 retopo.py OUT_DIR      (stages cached in OUT_DIR, keyed on their inputs)
import sys,json,hashlib,os,time,numpy as np; sys.path.insert(0,'/tmp/wf/ff')
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.interpolate import RegularGridInterpolator
OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True)
FULL=int(os.environ.get('FULL','1')); HU=219.0; YC=82.0      # mm per head height; the cornea apex's depth ahead of the creator's axis (the face table's frame, build_table.py)
def key(*a): h=hashlib.sha1();[h.update(open(x,'rb').read() if isinstance(x,str) and os.path.exists(x) else repr(x).encode()) for x in a]; return h.hexdigest()[:12]
def cached(name,k,fn):
    f=f'{OUT}/{name}_{k}.npz'
    if os.path.exists(f): return dict(np.load(f,allow_pickle=True)),True
    t=time.time(); r=fn(); np.savez(f,**r); print(f'  {name}: built in {time.time()-t:.1f} s'); return r,False
b=np.load('/tmp/wf/ff/base.npz'); zSn=float(b['zSn'])
def to_s(P): return np.stack([P[...,0]*HU,(P[...,2]-zSn)*HU,-P[...,1]*HU-YC],-1)      # creator (x, y front -, z) -> sculpt mm (x, up, forward)
def to_c(S): return np.stack([S[...,0]/HU,-(S[...,2]+YC)/HU,S[...,1]/HU+zSn],-1)
def vol_sampler(f):
    v=np.load(f); A=v['vol'].astype(np.float64); LO=v['LO']; H=float(v['H'])
    from scipy.ndimage import spline_filter; A=spline_filter(A,3)      # (cubic: a linear lookup's kinks at every voxel showed as ripples on the grid)
    return lambda S: map_coordinates(A,[(S[...,k]-LO[k])/H for k in range(3)],order=3,mode='nearest',prefilter=False)
def snap(fs,P0,n,lo,hi,step=0.25,prefer=0.0,outward=True,outer=False):
    """the clay's surface along the line P0 + t n: the crossing (inside to outside going along n if outward) nearest t=prefer"""
    T=np.arange(lo,hi+step/2,step); S=P0[...,None,:]+T[:,None]*n[...,None,:]; d=fs(S)
    a,c=d[...,:-1],d[...,1:]; cr=(a<0)&(c>=0) if outward else (a>=0)&(c<0)
    tt=T[:-1]+step*a/np.where(a-c==0,-1e-9,a-c)
    tt=np.where(cr,tt,np.inf); j=np.argmin(np.abs(tt-prefer),-1) if not outer else np.argmax(np.where(cr,tt,-np.inf),-1); t=np.take_along_axis(tt,j[...,None],-1)[...,0]
    ok=np.isfinite(t); return np.where(ok,t,0.0),ok
# ---- stage 1: the head grid on the sculpt's head (no ears)
def head():
    fs=vol_sampler('/tmp/wf/ff/vol_head.npz'); P=to_s(b['P']); N=b['N']; n=np.stack([N[...,0],N[...,2],-N[...,1]],-1)
    t,ok=snap(fs,P,n,-45,45)      # (the nearest surface: the nose and the eyes, where a ray meets the surface more than once, are patches of their own, stage 5)
    # rays that found no surface (the neck's cut end, the crown's pole): the nearest ring's move carried over
    for j in list(range(t.shape[0]//2,t.shape[0]))+list(range(t.shape[0]//2,-1,-1)):
        bad=~ok[j]
        if bad.any():
            jj=j-1 if j>=t.shape[0]//2 else j+1
            t[j][bad]=t[jj][bad] if ok[jj].all() or True else 0; ok[j][bad]=False
    # the neck below the sculpt's cut (86 mm under the subnasale) runs straight down as the last whole ring moved; the crown's pole is the ring under it closed
    zr=P[...,1].mean(1); jr=int(np.where(zr>-86)[0][0])
    # (each lower ring is moved so its outline is the cut ring's, straight down: the move along its own normal that reaches the cut
    # ring's x and depth. The old rule scaled the cut ring's move down by how much the normal tilts, which left a 6 mm step at the
    # cut that rendered as a line round the neck, John 2026-12-07.)
    Sc=P[jr]+n[jr]*t[jr][:,None]
    for j in range(2,jr):      # (row 1 is the neck's bottom cap, facing down: left where it is)
        tgt=P[j].copy(); tgt[:,0]=Sc[:,0]; tgt[:,2]=Sc[:,2]; hz=n[j].copy(); hz[:,1]=0
        t[j]=((tgt-P[j])*hz).sum(1)/np.maximum((hz*hz).sum(1),0.2)
    t[-1]=t[-2].mean()
    # folds: under the chin and at the nape the rays of neighbouring rows cross (the base's normals there point down past the
    # jaw's underside), and the folded quads, facing inward, rendered as dark lines across the neck (John, Blender render
    # 2026-12-07). Moving the rows along their own normals cannot untangle them without lifting the skin off the sculpt
    # (a least-squares try: 1,300 points off by up to 5 mm). So there the grid slides along the surface instead: umbrella
    # (Laplacian) smoothing of the folded area and three rows round it, each step projected back onto the clay along the
    # distance field's gradient (|grad f| = 1, so S - f grad f is the nearest surface point; Taubin 1995 / Desbrun 1999
    # surface fairing, the projection as in Botsch et al., Polygon Mesh Processing, ch. 6, tangential relaxation).
    # The slide is kept as a vector per vertex (V) on top of the move along the normal.
    def grad(S,e=0.25):
        g=np.zeros_like(S)
        for k in range(3):
            d=np.zeros(3); d[k]=e; g[...,k]=(fs(S+d)-fs(S-d))/(2*e)
        return g
    def inverted(S):
        q=np.cross(S[1:,:-1]-S[:-1,:-1],S[:-1,1:]-S[:-1,:-1]); Q=(S[1:,:-1]+S[:-1,1:])/2; g=grad(Q)
        d=(q*g).sum(-1)/(np.linalg.norm(q,axis=-1)*np.linalg.norm(g,axis=-1)+1e-12); return d
    from scipy.ndimage import binary_dilation
    S0=P+n*t[...,None]; S=S0.copy(); R,C=t.shape; sg_=np.sign(np.median(inverted(S0))); M=np.zeros((R,C),bool)
    def fl_(S): f=(inverted(S)*sg_<0.05); f[:jr+1]=False; f[-3:]=False; return f
    nf0=int(fl_(S).sum())
    for it in range(40):
        f=fl_(S)
        if not f.any(): break
        m=np.zeros((R,C),bool); m[:-1,:-1]|=f; m[1:,:-1]|=f; m[:-1,1:]|=f; m[1:,1:]|=f
        M|=binary_dilation(m,iterations=3,structure=np.ones((3,3),bool)); M[:jr+1]=False; M[-3:]=False
        for _ in range(5):
            Pd=np.pad(S,((1,1),(0,0),(0,0)),mode='edge'); L=0.25*(np.roll(S,1,1)+np.roll(S,-1,1)+Pd[:-2]+Pd[2:])-S
            Sm=S[M]+0.5*L[M]
            for _p in range(2):
                g=grad(Sm[None])[0]; Sm=Sm-fs(Sm[None])[0][:,None]*g/np.maximum((g*g).sum(-1),0.5)[:,None]
            S[M]=Sm
    print('  folded quads: %d before, %d after %d rounds; %d vertices slid, at most %.1f mm, off the clay at most %.2f mm'%(nf0,int(fl_(S).sum()),it,int(M.sum()),np.linalg.norm(S-S0,axis=-1).max(),np.abs(fs(S[M][None])).max() if M.any() else 0))
    # the neck's bottom: row 1 is the cap's rim (its normal points down, so a move along it cannot follow the sculpt's neck
    # in or out) and row 0 the cap's centre. The rim is set 3 mm under row 2 on row 2's outline and the centre under the
    # rim's middle, both through the slide vector, so the cap closes the neck flat instead of folding up inside it (the
    # jagged neck end in the Blender render 2026-12-07).
    t[:2]=0; S0[:2]=P[:2]; S[1]=S[2]; S[1,:,1]=S[2,:,1].min()-3.0; S[0]=S[1].mean(0)
    print('  neck cap: rim at z %.1f, centre at %s'%(S[1,0,1],np.round(S[0,0],1)))
    # the crown's pole (the last row: 300 copies of one point in the creator) set on the clay straight above the last whole
    # ring's middle. Moved along its rays it scattered (94 rays found no surface) and opened a notch in the crown.
    c_=S[-2].mean(0); zz_=np.arange(c_[1],c_[1]+60,0.1); d_=fs(np.stack([np.full_like(zz_,c_[0]),zz_,np.full_like(zz_,c_[2])],-1)[None])[0]
    kk_=np.where((d_[:-1]<0)&(d_[1:]>=0))[0]; top_=zz_[kk_[0]] if len(kk_) else S[-2,:,1].max()
    t[-1]=0; S0[-1]=P[-1]; S[-1]=[c_[0],top_,c_[2]]; M[-1]=True
    print('  crown pole at z %.1f (last ring %.1f to %.1f)'%(top_,S[-2,:,1].min(),S[-2,:,1].max()))
    return dict(D=t,ok=ok,S=S,V=S-S0,M=M|(np.arange(R)<2)[:,None],n=n,P=P)
kh=key('/tmp/wf/ff/vol_head.npz','/tmp/wf/ff/base.npz',HU,YC,FULL,'v16')
H_,hit=cached('head',kh,head); print('head grid', 'cached' if hit else 'built', '| rays without a surface:', int((~H_['ok']).sum()),'| move mm: %.1f to %.1f'%(H_['D'].min(),H_['D'].max()))
# ---- stage 2: the features taken out (the creator lays its own nose, lips and eye openings on the plain face) and filled
LM=dict(pupil=48.5,sn=0.0,sto=-20.0,n=40.0,exx=89.1,enh=19.5); KEEP_LIPS=int(os.environ.get('KEEP_LIPS','1')); EYE_AX=json.loads(os.environ.get('EYE_AX','[1,6]')); KEEP_NOSE=int(os.environ.get('KEEP_NOSE','1'))
def plain():
    S=H_['S']; x,z,y=S[...,0],S[...,1],S[...,2]; ax=np.abs(x); front=H_['n'][...,2]>0.2
    nose=(z>LM['sn']-4)&(z<LM['n']+12)&(ax<np.interp(z,[LM['sn'],LM['sn']+14,LM['sn']+24,LM['n'],LM['n']+12],[21,21,14,10,9]))
    lips=(z>LM['sto']-15)&(z<LM['sn']-4)&(ax<28)
    cx=0.5*(LM['exx']/2+LM['enh']); eyes=((ax-cx)/(LM['exx']/4-LM['enh']/2+EYE_AX[0]))**2+((z-LM['pupil'])/EYE_AX[1])**2<1      # (only the eye's opening: the sculpt's orbit and lids' skin kept)
    hole=((nose&(not KEEP_NOSE))|(lips&(not KEEP_LIPS))|eyes)&front
    if FULL: hole[:]=False      # (full import: nothing filled, the sculpt's own nose, lips and eyes)      # (the sculpt's own nose kept: John 2026-12-07, the creator's nose read as the old one)
    D=H_['D'].copy()
    A=D.copy(); A[hole]=np.mean(D[front&~hole])
    for _ in range(6000):      # harmonic fill on the grid (rows wrap round the head)
        Pd=np.pad(A,((1,1),(0,0)),mode='edge'); B=0.25*(Pd[:-2]+Pd[2:]+np.roll(A,1,1)+np.roll(A,-1,1)); A[hole]=B[hole]
    # the seam eased: a narrow blend across the hole's edge
    from scipy.ndimage import distance_transform_edt
    dd=distance_transform_edt(~hole) if hole.any() else np.full(hole.shape,99.0);      # (no hole: nothing eased; an all-ones input read as distance 0 everywhere and blurred the whole head)
    w=np.clip(1-dd/4,0,1)*(~hole); As=gaussian_filter(A,1.2,mode=['nearest','wrap']); A=A+(As-A)*np.maximum(w,hole*1.0)
    lipw=gaussian_filter(lips.astype(float),3,mode=['nearest','wrap'])
    return dict(D=A,hole=hole,lipw=np.clip(lipw*1.6,0,1)*(0.0 if KEEP_LIPS else 1.0))      # (the sculpt's own lips kept: the creator's lips relief off)
kp=key(kh,LM,KEEP_LIPS,KEEP_NOSE,EYE_AX,FULL,'p10')
PL,hit=cached('plain',kp,plain); print('plain face', 'cached' if hit else 'built', '| filled vertices:', int(PL['hole'].sum()))
# ---- stage 3: the ears on the creator's ear layout
import ear as EARM
def ears(NT=200,NF=44,NB=16):
    E=EARM.EAR; ta=np.radians(E['tilt']); cy,cz=-95.0,31.0; co=np.load('/tmp/wf/ff/ear_co.npy')
    def feat(y,z): y=(y+105)/40.0; z=(z-40)/45.0; return np.stack([1+0*y,y,z,y*y,y*z,z*z,y**3,y*y*z,y*z*z,z**3],-1)
    oc,_=EARM._curve(E['outline'],NT,per=True); C=np.array(E['conch_c'],float)
    # the rim lies 0.6 mm out of the outline (the free edge's rounding, ear.py): rays from the bowl's centre run that far
    R=oc-C; L=np.linalg.norm(R,axis=1); Ofar=C+R*((L+0.6)/L)[:,None]
    sf=(np.arange(NF)/(NF-1))**0.8; sb=1-np.arange(1,NB+1)/NB
    uF=C[0]+sf[None]*(Ofar[:,0:1]-C[0]); vF=C[1]+sf[None]*(Ofar[:,1:2]-C[1]); uB=C[0]+sb[None]*(Ofar[:,0:1]-C[0]); vB=C[1]+sb[None]*(Ofar[:,1:2]-C[1])
    fF,_,_=EARM.relief(uF,vF); _,bB,_=EARM.relief(uB,vB)
    u=np.concatenate([uF,uB],1); v=np.concatenate([vF,vB],1); w=np.concatenate([fF,bB],1)
    Y=cy+u*np.cos(ta)-v*np.sin(ta); Z=cz+u*np.sin(ta)+v*np.cos(ta); X=feat(Y,Z)@co+w
    S=np.stack([X,Z,Y],-1); fs=vol_sampler('/tmp/wf/ff/vol_v8.npz'); n=np.zeros_like(S); n[...,0]=1
    # the front sheet snapped along +x (inside to outside), the back sheet along -x; a point whose crossing is over 2.5 mm off keeps its place
    tF,okF=snap(fs,S[:,:NF],n[:,:NF],-2.5,2.5,0.1,outward=True); tB,okB=snap(fs,S[:,NF:],-n[:,NF:],-2.5,2.5,0.1,outward=True)
    t=np.concatenate([tF,-tB],1); ok=np.concatenate([okF,okB],1); S2=S.copy(); S2[...,0]+=np.where(ok,t,0)
    # the flush and shade the creator colours the ear with: the rim and lobe flushed, the bowl shaded
    sall=np.concatenate([np.repeat(sf[None],NT,0),np.repeat(sb[None],NT,0)],1); edge=(1-sall)*(L+0.6)[:,None]; back=np.concatenate([np.zeros((NT,NF)),np.repeat((1-sb)[None],NT,0)],1)
    lobe=np.clip((-15-v)/10,0,1); rim=np.exp(-(edge/4.5)**2)*(1-back)
    cu,cv_=E['conch_c']; ru,rv=E['conch_r']; bowl=np.exp(-((((u-cu)/ru)**2+((v-cv_)/rv)**2))**2)*(1-back)
    FL=np.clip(0.18+0.35*rim+0.25*lobe,0,1)*(1-np.clip((back-0.4)/0.6,0,1)); SH=np.clip(bowl*0.9+0.2*np.clip((back-0.6)/0.4,0,1),0,1)
    return dict(S=S2,ok=ok,moved=np.where(ok,t,0),FL=FL,SH=SH,NT=NT,NC=NF+NB)
ke=key('/tmp/wf/ff/vol_v8.npz','/tmp/wf/ff/ear.py','/tmp/wf/ff/ear_co.npy','e4')
EA,hit=cached('ears',ke,ears); m=EA['moved']; print('ear grid', 'cached' if hit else 'built', '| snapped %.0f%%, move median %.2f mm, max %.2f'%(100*EA['ok'].mean(),np.median(np.abs(m[EA['ok']])),np.abs(m).max()))
# ---- stage 4: the tables for the creator, and a preview mesh
S=H_['P']+H_['n']*PL['D'][...,None]+H_['V']      # (plus the slide along the surface that untangles the folds under the jaw)
# ---- stage 5: the nose and the eyes as patches cut from the sculpt's surface (patches.py), full import only
import patches as PA
def patch():
    d=np.load('/tmp/wf/ff/v8.npz'); fs=vol_sampler('/tmp/wf/ff/vol_v8.npz'); e=0.3
    def grad(Q): return np.stack([(fs(Q+np.eye(3)[k]*e)-fs(Q-np.eye(3)[k]*e)) for k in range(3)],-1)
    cells,PP,PT,info=PA.build(S,H_['n'],d['V'],d['F'],grad); print('  patches:',info); CL,TL=PA.build.labels; return dict(cells=cells,PP=PP,PT=PT,CL=CL,TL=TL)
if FULL:
    if int(os.environ.get('CANTHUS','0'))>=2: os.environ.setdefault('EYE_CORNER','16,44.5,7.5')
    if int(os.environ.get('CANTHUS','0'))>=2: os.environ.setdefault('EYE_AXES','16,13')
    kq=key(kp,'/tmp/wf/rt/patches.py','/tmp/wf/ff/v8.npz','q4',*([os.environ['EYE_CORNER']] if os.environ.get('EYE_CORNER') else []),os.environ.get('EYE_AXES','10,10')); PQ,hit=cached('patch',kq,patch); print('patches', 'cached' if hit else 'built', '| points', len(PQ['PP']), 'triangles', len(PQ['PT']), 'cells replaced', int(PQ['cells'].sum()))
# ---- stage 5c: the sculpt's inner eye corner re-cut (canthus.py; John 2026-12-08): its lid margins carried on along their
# own tangents to meet in a point at the normal intercanthal distance, square walls right to the corner
if FULL and int(os.environ.get('CANTHUS','0')):
    import canthus as CA
    def recut():
        ea=float(os.environ.get('EYE_APEX','-1.5')); PPc,PTc,info,keepT,newside=CA.canthus(PQ['PP'],PQ['PT'],S.reshape(-1,3),globe=(31.0,47.2,ea-12.0,12.0)); print('  canthus:',info); TLc=np.concatenate([PQ['TL'][keepT],np.where(newside>0,2,3).astype(np.uint8)]); return dict(PP=PPc,PT=PTc,TL=TLc,info=json.dumps(info))      # (the globe as below: axis x 31, z 47.2, apex EYE_APEX, radius 12 mm)
    kc=key(kq,os.path.abspath(CA.__file__),os.environ.get('EYE_APEX','-1.5'),'c4')
    if int(os.environ.get('CANTHUS','0'))>=2:
        # CANTHUS=2: the corner seated on the creator's lid bed and modelled as a cage (canthus_model.py), which Blender
        # subdivides (blender/face/canthus_model.py through the render queue); its patch, once back in
        # face-structure/canthus/patch.json, is set into the eye piece here. Without it the cage itself stands in.
        import canthus_model as CM
        CD=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','canthus'); os.makedirs(CD,exist_ok=True); BEDF=os.path.join(CD,'..','warden-lid-bed.json'); PATCHF=os.path.join(CD,'patch.json'); CARF=os.path.join(CD,'caruncle-patch.json')
        def recut():
            ea=float(os.environ.get('EYE_APEX','-1.5')); flat=S.reshape(-1,3)
            PPc,PTc,info,keepT,newside,ex=CA.canthus(PQ['PP'],PQ['PT'],flat,globe=(31.0,47.2,ea-12.0,12.0),model=dict(bed=BEDF,apex=ea,patch=PATCHF if os.path.exists(PATCHF) else None,car_patch=CARF if os.path.exists(CARF) else None)); print('  canthus:',info)
            TLc=np.concatenate([PQ['TL'][keepT],np.where(newside>0,2,3).astype(np.uint8)])
            return dict(PP=PPc,PT=PTc,TL=TLc,info=json.dumps(info),dgrid=ex['dgrid'],cage=json.dumps(ex['cage']),G=json.dumps(ex['G']),ispatch=ex['ispatch'],car=json.dumps(ex['car']),carV=ex['cartab']['V'],carT=ex['cartab']['T'],carU=ex['cartab']['U'],carB=ex['cartab']['B'])
        kc=key(kc,os.path.abspath(CM.__file__),BEDF,PATCHF if os.path.exists(PATCHF) else 'nopatch',CARF if os.path.exists(CARF) else 'nocar','m2')
    CP,hit=cached('canthus',kc,recut); print('canthus', 'cached' if hit else 'built', '|', str(CP['info']))
    PQ=dict(PQ); PQ['PP']=CP['PP']; PQ['PT']=CP['PT']; PQ['TL']=CP['TL']
    if 'dgrid' in CP:
        # (the grid goes back with the seat: each point along its own ray, by the forward change over the ray's forward part)
        nf=H_['n'][...,2]; dg=CP['dgrid'].reshape(S.shape[:2]); dD=np.where(nf>0.3,dg/np.maximum(nf,0.3),0.0)
        PL=dict(PL); PL['D']=PL['D']+dD; S=S+H_['n']*dD[...,None]; kq=key(kq,kc)
        if os.environ.get('CANTHUS_DEBUG'): np.savez('/tmp/wf/lid/dd.npz',S=S,dD=dD,dg=dg,nf=nf,PP=PQ['PP'],cells=PQ['cells'])
        # the corner's surroundings for the Blender script (+x eye): the eye piece without the modelled patch, and the grid round it
        Pa=np.vstack([PQ['PP'],S.reshape(-1,3)]); Ta=np.where(PQ['PT']<0,len(PQ['PP'])+(-1-PQ['PT']),PQ['PT'])[~CP['ispatch']]
        NRg,NSg=S.shape[:2]; gi=np.arange(NRg*NSg).reshape(NRg,NSg)+len(PQ['PP']); cm=~PQ['cells'].astype(bool)
        qa,qb,qc,qd=gi[:-1],np.roll(gi,-1,1)[:-1],gi[1:],np.roll(gi,-1,1)[1:]; Tg=np.concatenate([np.stack([qa[cm],qb[cm],qd[cm]],1),np.stack([qa[cm],qd[cm],qc[cm]],1)])
        Tr=np.vstack([Ta,Tg]); Cn=Pa[Tr].mean(1); Tr=Tr[(Cn[:,0]>2)&(Cn[:,0]<44)&(Cn[:,1]>30)&(Cn[:,1]<64)&(Cn[:,2]>-22)]
        uq,inv=np.unique(Tr,return_inverse=True); np.savez_compressed(os.path.join(CD,'surround.npz'),V=Pa[uq].astype(np.float32),F=inv.reshape(-1,3).astype(np.int32),globe=np.array([31.0,47.2,float(os.environ.get('EYE_APEX','-1.5'))-12.0,12.0]))
        open(os.path.join(CD,'caruncle-cage.json'),'w').write(str(CP['car']))
        open(os.path.join(CD,'cage.json'),'w').write(str(CP['cage'])); print('  grid points seated',int((np.abs(dD)>0.01).sum()),'| cage written to face-structure/canthus/cage.json')
# ---- stage 5b: the eyes' pieces' grid filled, for faces whose sockets the creator carves from their own lids (John 2026-12-08:
# "Creator's carved sockets"): under each eye piece the grid (rays into the opening and the lids' folds) is replaced by a
# harmonic fill from the cells round it, the orbit's skin with no opening, which the creator's socket builder then cuts.
def eyefill():
    CL=PQ['CL']; R_,C_=PL['D'].shape; e=(CL==2)|(CL==3)
    # interior vertices only: every cell round the vertex is an eye cell (the border ring stays the grid's own)
    q=np.zeros((R_,C_),int); ee=e.astype(int)
    q[:-1]+=ee; q[1:]+=ee; q[:-1]+=np.roll(ee,1,1); q[1:]+=np.roll(ee,1,1)
    hole=q==4
    A=PL['D'].copy()
    for _ in range(4000):
        Pd=np.pad(A,((1,1),(0,0)),mode='edge'); B=0.25*(Pd[:-2]+Pd[2:]+np.roll(A,1,1)+np.roll(A,-1,1)); A[hole]=B[hole]
    idx=np.where(hole.ravel())[0]
    return dict(i=idx.astype(np.int32),v=A.ravel()[idx])
kef=key(kq,'ef1'); EF,hit=cached('eyefill',kef,eyefill); print('eye fill', 'cached' if hit else 'built', '| vertices filled', len(EF['i']))
np.savez(f'{OUT}/retopo_mesh.npz',head=S,ear=EA['S'],D=PL['D'],lipw=PL['lipw'],**({'cells':PQ['cells'],'PP':PQ['PP'],'PT':PQ['PT']} if FULL else {}))
zs=b['zs']; ths=b['ths']; thw=np.concatenate([ths,[ths[0]+2*np.pi]])
Dw=np.concatenate([PL['D'],PL['D'][:,:1]],1)/HU; Lw=np.concatenate([PL['lipw'],PL['lipw'][:,:1]],1)
NZ,NA=400,720; zu=np.linspace(zs[0],zs[-1],NZ); tu=np.linspace(-np.pi,np.pi,NA,endpoint=False)
G=np.stack(np.meshgrid(zu,tu,indexing='ij'),-1)
Du=RegularGridInterpolator((zs,thw),Dw)(G); Lu=RegularGridInterpolator((zs,thw),Lw)(G)
ear=[]
for side in (-1,1):
    Sc=to_c(EA['S'].reshape(-1,3)*np.array([side,1,1])); ear.append(dict(side=side,P=[round(float(q),5) for q in Sc.ravel()],FL=[round(float(q),3) for q in EA['FL'].ravel()],SH=[round(float(q),3) for q in EA['SH'].ravel()],NT=int(EA['NT']),NC=int(EA['NC'])))
import base64
# the sculpt's eye opening, traced slice by slice (x 28 to 37 mm: the opening runs z 41 to 51; medial corner near x 15, lateral near 45):
# the globe's axis at x 31 (the creator's own eye spacing, 0.14 head heights, is 30.7), z 47.2 (the opening's middle 46.5 plus 0.7,
# the pupil sitting that far above it for MRD1 4.0 against MRD2 5.4, Rana 2023)
ex,ez=31.0,47.2
EYE_APEX=float(os.environ.get('EYE_APEX','-1.5'))      # (the cornea's apex just behind the lids' margins, which stand at 0 to 1 mm)
eyes_c=dict(x=ex/HU*8.6,z=(ez/HU+zSn)*8.6,apex_y=-(EYE_APEX+YC)/HU*8.6)
b64=lambda a:base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
ear=[]
for side in (-1,1):
    Sc=to_c(EA['S'].reshape(-1,3)*np.array([side,1,1])); ear.append(dict(side=side,P=b64(Sc.astype(np.float32).ravel()),FL=b64((EA['FL'].ravel()*255).round().astype(np.uint8)),SH=b64((EA['SH'].ravel()*255).round().astype(np.uint8)),NT=int(EA['NT']),NC=int(EA['NC'])))
# each patch point's place round the head (the grid's own th, which is a parameter, not the angle): from its nearest grid points
if FULL:
    from scipy.spatial import cKDTree
    gl=S.reshape(-1,3); thg=np.tile(b['ths'],S.shape[0]); keep=~np.repeat(np.concatenate([PQ['cells'],np.zeros((1,S.shape[1]),bool)]).ravel()[:,None],1,1)[:,0]
    dq,iq=cKDTree(gl).query(PQ['PP'],k=6); wq=1/(dq+0.3); THP=(thg[iq]*wq).sum(1)/wq.sum(1)
PATCH=dict(th=b64(THP.astype(np.float32)),cells=b64(PQ['CL'].astype(np.uint8).ravel()),tl=b64(PQ['TL'].astype(np.uint8)),P=b64(to_c(PQ['PP']).astype(np.float32).ravel()),T=b64(PQ['PT'].astype(np.int32).ravel())) if FULL else None
# the brows laid on the sculpt's brow ridge (John: the brows must follow the ridge; the creator paints them a fixed 25 mm over its
# own eye centre). The ridge per x: the most forward skin above the eye (z 54 to 100). The brow's lower edge, after the PMC5587258
# review: 0.5 to 1 mm over the rim (0.75 here) at the head, the apex about 3 mm over it between the lateral limbus and the lateral
# canthus (x 41), the tail 1 to 2 mm (1.5) over the head's lowest point. Its centre is that edge plus the creator's own
# half-thickness; written as the creator's zc (head heights over its eye line 0.525 HH) against ub (its brow coordinate).
def brow_table():
    V=np.load('/tmp/wf/ff/v8.npz')['V']; ax_,z_,y_=np.abs(V[:,0]),V[:,1],V[:,2]
    xs=np.arange(10.0,66.0,2.0); rim=[]
    for xx in xs:
        m=(np.abs(ax_-xx)<0.6)&(z_>54)&(z_<100)&(y_>-60); zq=np.arange(54.0,100.0,1.0)
        yq=np.array([y_[m&(np.abs(z_-q)<0.5)].max() if (m&(np.abs(z_-q)<0.5)).any() else -1e9 for q in zq]); rim.append(zq[yq.argmax()])
    from scipy.ndimage import gaussian_filter1d; rim=gaussian_filter1d(np.array(rim),1.5); R=lambda x:np.interp(x,xs,rim)
    MMU=HU/8.6; EX=0.145*8.6*MMU; Kb=0.76/1.1; ubs=np.linspace(-0.6,1.1,35); xb=EX+ubs/Kb*0.76*MMU
    lo_in=R(xb[0])+0.75; xa=41.0
    from scipy.interpolate import PchipInterpolator
    # (John: more curved. The arch now after Yalcinkaya et al. 2016 (PubMed 25348339): the apex over the lateral limbus (x 37,
    # here 39, toward the canthus), the two ends at about one level, a woman's brow several mm over the rim; the apex 6 mm over
    # the ends, the creator's own arch (0.24 head units): that amount is a choice. One sine arch, not three points joined.)
    A_=float(os.environ.get('BROW_ARCH','6.0')); xa=39.0; sp=(xa-xb[0])/(xb[-1]-xb[0]); kq=np.log(0.5)/np.log(sp)
    L=lo_in+A_*np.sin(np.pi*np.clip((xb-xb[0])/(xb[-1]-xb[0]),0,1)**kq)
    t=np.clip((ubs+0.6)/1.7,0,1); rise=np.sin(0.5*np.pi*np.minimum(1,t/0.28)); r=(0.016+0.17*(1-t)**0.65*(0.62+0.38*rise))*MMU
    zc=(L+r)/HU+zSn-0.525      # (head heights over the creator's eye line, as its browCentre's zc)
    return dict(ub0=float(ubs[0]),ub1=float(ubs[-1]),zc=[round(float(q)*8.6,5) for q in zc],lower_mm=[round(float(q),2) for q in L],x_mm=[round(float(q),2) for q in xb],rim_mm=[round(float(R(q)),2) for q in xb])
BROW=brow_table(); print('brow: lower edge z', BROW['lower_mm'][0], max(BROW['lower_mm']), BROW['lower_mm'][-1], '| rim', BROW['rim_mm'][0], BROW['rim_mm'][-1])
Mi=np.where(H_['M'].ravel())[0]; Vs=H_['V'].reshape(-1,3)[Mi]
DQ=0.002      # mm a step of the int16 tables: at 0.05 mm the grid's depth came in steps that shaded as a mottle (a step over a 1.3 mm cell tilts the normal 2 degrees); 0.002 mm keeps +-65 mm, past the largest move (30 mm)
CAR=None
if FULL and int(os.environ.get('CANTHUS','0'))>=2 and 'carV' in CP:
    # (the modelled caruncle, for the +x eye: creator frame as the patch's points; u its tint parameter; b the lining's forward depth under each point, head heights)
    CAR=dict(P=b64(to_c(CP['carV']).astype(np.float32).ravel()),T=b64(CP['carT'].astype(np.int32).ravel()),U=b64(CP['carU'].astype(np.float32)),B=b64(((CP['carB']+YC)/HU).astype(np.float32)))
T=dict(car=CAR,dge=dict(i=b64(EF['i'].astype(np.int32)),v=b64(np.round(EF['v']/DQ).astype(np.int16))),sv=dict(i=b64(Mi.astype(np.int32)),v=b64(np.round(np.stack([Vs[:,0],-Vs[:,2],Vs[:,1]],-1)/DQ).astype(np.int16).ravel())),dg=b64(np.round(PL['D']/DQ).astype(np.int16).ravel()),grid=[int(S.shape[0]),int(S.shape[1])],patch=PATCH,full=FULL,eyes=eyes_c,nose=KEEP_NOSE or FULL,z0=float(zu[0]),z1=float(zu[-1]),nz=NZ,na=NA,dq=DQ,d=b64(np.round(Du*HU/DQ).astype(np.int16).ravel()),lw=b64((Lu*255).round().astype(np.uint8).ravel()),ears=ear,brow=BROW,
       note='The standard sculpt (version 8) retopologized onto the Face Creator: d = each head point\'s move along the plain head\'s normal (int16, dq mm a step, rows z from z0 to z1, columns th from -pi), lw = the lips\' weight (uint8 /255), ears = the creator ear layout (float32 head heights, rows round the outline, columns bowl to rim and back). Built by face-structure/scripts/retopo.py.')
json.dump(T,open(f'{OUT}/warden-head.json','w'),separators=(',',':')); print('table written', os.path.getsize(f'{OUT}/warden-head.json')//1024,'KB')
