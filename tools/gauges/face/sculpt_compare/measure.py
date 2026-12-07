import sys,json;import os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); WF=os.environ.get('FACE_WF','/tmp/wf'); import numpy as np
from lm import front_profile, dense
from geo import slice_plane
from rast import render, rot_y, clay
HEAD_MM=219.0
HEADS={
 'sculpt':dict(f=WF+'/sculpt_w.npz',eyes=lambda d:[(d['EV'],d['EF'])],
   win=dict(g=(161.5,164),n=(160,162.5),prn=(156.5,159),sn=(155.8,156.7),ls=(154.6,155.8),sto=(154.2,154.9),li=(153.5,154.4),pog=(151,153))),
 'ours':dict(f=WF+'/ours.npz',eyes=lambda d:[(d['E0V'],d['E0F']),(d['E1V'],d['E1F'])],
   win=dict(g=(5.2,6),n=(4.4,5.2),prn=(2.8,3.4),sn=(2.4,2.85),ls=(2.0,2.4),sto=(1.85,2.1),li=(1.5,1.95),pog=(0.3,1.2))),
}
def pick(y,z,w,mode):
    m=(y>=w[0])&(y<=w[1]); i=np.where(m)[0]
    j=i[np.argmax(z[i])] if mode=='max' else i[np.argmin(z[i])]
    return np.array([y[j],z[j]])
def ang(a,b,c):  # angle at b
    u=a-b; v=c-b; return np.degrees(np.arccos(np.dot(u,v)/np.linalg.norm(u)/np.linalg.norm(v)))
def measure(name):
    H=HEADS[name]; d=np.load(H['f']); V,F=d['V'],d['F']
    y,z=front_profile(V,F); W=H['win']
    L={k:pick(y,z,W[k],'max' if k in('g','prn','ls','li','pog') else 'min') for k in W}
    zc=L['pog'][1]; m=(z>zc-0.07*(V[:,1].max()-y.min()))&(y<L['pog'][0]); L['me']=np.array([y[m].min(),z[m][np.argmin(y[m])]])
    L['v']=np.array([V[:,1].max(),0])
    Hh=L['v'][0]-L['me'][0]; s=HEAD_MM/Hh   # model units -> mm (normalized head)
    R={'native_head_height':Hh,'mm_per_unit':s}
    mm=lambda a,b: abs(a-b)*s
    R['n_sn']=mm(L['n'][0],L['sn'][0]); R['sn_me']=mm(L['sn'][0],L['me'][0]); R['n_me']=mm(L['n'][0],L['me'][0])
    R['sn_prn_depth']=(L['prn'][1]-L['sn'][1])*s
    R['n_prn']=np.linalg.norm(L['prn']-L['n'])*s
    R['nasofrontal']=ang(L['g'],L['n'],L['prn'])
    R['radix_depth_below_g']=(L['g'][1]-L['n'][1])*s
    # columella tangent: profile from prn down to sn, lowest 45% of the drop
    seg=(y<=L['prn'][0])&(y>=L['sn'][0])
    ys,zs=y[seg],z[seg]
    # columella: points nearest the sn with z within first 50% from sn->prn depth
    cm=(zs<=L['sn'][1]+0.6*(L['prn'][1]-L['sn'][1]))
    A=np.polyfit(zs[cm],ys[cm],1) if cm.sum()>3 else [0,0]
    col_dir=np.array([A[0],1.0]); col_dir/=np.linalg.norm(col_dir)   # (dy,dz) toward front
    lip_dir=(L['ls']-L['sn']); lip_dir/=np.linalg.norm(lip_dir)
    R['nasolabial']=np.degrees(np.arccos(np.dot(col_dir,lip_dir)))
    # eyes
    eyes=H['eyes'](d)
    EV=np.vstack([e[0] for e in eyes]); 
    cen=[];apex=[];rad=[]
    for ev,ef in eyes:
        if len(eyes)==1:   # two balls in one mesh: split by x
            for sgn in (-1,1):
                q=ev[np.sign(ev[:,0])==sgn]; c=(q.min(0)+q.max(0))/2; cen.append(c); apex.append(q[np.argmax(q[:,2])]); rad.append((q.max(0)-q.min(0))[0]/2)
        else:
            c=(ev.min(0)+ev.max(0))/2; cen.append(c); apex.append(ev[np.argmax(ev[:,2])]); rad.append((ev.max(0)-ev.min(0))[0]/2)
    cen=np.array(cen); apex=np.array(apex)
    R['ipd']=abs(cen[0,0]-cen[1,0])*s; R['globe_d']=2*np.mean(rad)*s
    # front render with ids: face vs eyes
    allV=np.vstack([V]+[e[0] for e in eyes]); off=len(V); Fs=[F]; lab=[np.zeros(len(F))]
    for ev,ef in eyes: Fs.append(ef+off); lab.append(np.ones(len(ef))); off+=len(ev)
    allF=np.vstack(Fs); lab=np.concatenate(lab)
    res=1400; half=0.33*Hh; c3=np.array([0,(L['n'][0]+L['sn'][0])/2,0])
    zb,nb,msk,ib=render_ids(allV,allF,np.eye(3),c3,half,res)
    eye_px=msk&(lab[np.maximum(ib,0)]==1)
    px=lambda X,Y:((X-c3[0])*res/(2*half)+res/2,res/2-(Y-c3[1])*res/(2*half))
    upx=(2*half)/res  # units per px
    per=[]
    for k in range(2):
        cx,cy=px(cen[k,0],apex[k,1]); ax,ay=px(apex[k,0],apex[k,1])
        reg=np.zeros_like(eye_px); xs=int(cx)
        ys_,xs_=np.where(eye_px); sel=(np.abs(xs_-cx)<R['globe_d']/s/upx*0.9)
        ys_,xs_=ys_[sel],xs_[sel]
        i0=np.argmin(xs_); i1=np.argmax(xs_)
        P0=np.array([xs_[i0],ys_[i0]]); P1=np.array([xs_[i1],ys_[i1]])
        med,lat=(P0,P1) if abs(P0[0]-res/2)<abs(P1[0]-res/2) else (P1,P0)
        col=ys_[np.abs(xs_-ax)<1.0]
        top,bot=col.min(),col.max()
        # lid extremes
        xu=np.unique(xs_); tops=np.array([ys_[xs_==q].min() for q in xu]); bots=np.array([ys_[xs_==q].max() for q in xu])
        sgn=np.sign(lat[0]-med[0])
        e=dict(fissure_w=np.hypot(*(lat-med))*upx*s, aperture_h=(bot-top)*upx*s,
               mrd1=(ay-top)*upx*s, mrd2=(bot-ay)*upx*s,
               canthal_tilt=np.degrees(np.arctan2(med[1]-lat[1],abs(lat[0]-med[0]))),
               canthal_rise=(med[1]-lat[1])*upx*s,
               upper_peak_x=(xu[np.argmin(tops)]-ax)*sgn*upx*s, lower_low_x=(xu[np.argmax(bots)]-ax)*sgn*upx*s,
               peak_frac=(xu[np.argmin(tops)]-med[0])/(lat[0]-med[0]), low_frac=(xu[np.argmax(bots)]-med[0])/(lat[0]-med[0]),
               en=med.tolist(), ex=lat.tolist())
        e['aspect']=e['aperture_h']/e['fissure_w']
        # depths: canthi on the face (zbuffer at the corner pixels just outside), apex
        def zat(p,dx): 
            q=(int(p[1]),int(np.clip(p[0]+dx,0,res-1))); return zb[q]
        e['en_behind_apex']=(apex[k,2]-zat(med,-2*sgn))*s; e['ex_behind_apex']=(apex[k,2]-zat(lat,2*sgn))*s
        e['apex_behind_n']=(L['n'][1]-apex[k,2])*s; e['apex_behind_g']=(L['g'][1]-apex[k,2])*s
        e['n_level_above_pupil']=(L['n'][0]-apex[k,1])*s
        per.append(e)
        e['_px']=dict(med=med.tolist(),lat=lat.tolist(),apex=[ax,ay])
    R['eyes']=per
    R['en_en']=abs(per[0]['en'][0]-per[1]['en'][0])*upx*s; R['ex_ex']=abs(per[0]['ex'][0]-per[1]['ex'][0])*upx*s
    # alar width: row scan of zbuffer below prn
    nose={}
    best=None
    rows=[]
    for Y in np.linspace(L['sn'][0],L['prn'][0]+0.3*(L['n'][0]-L['prn'][0]),60):
        _,ry=px(0,Y); ry=int(ry); prof=zb[ry]; xc=res//2
        g=[]
        for sg in (-1,1):
            xsq=xc+sg*np.arange(3,int(0.09*Hh/upx)); zz=prof[xsq]
            # alar-facial groove: first local minimum followed by a rise > 0.3 mm
            k=None
            for i in range(2,len(zz)-6):
                if zz[i]<=zz[i-1] and zz[i]<=zz[i+1] and zz[i+1:i+15].max()-zz[i]>0.3/s: k=i;break
            g.append(None if k is None else (xsq[k],zz[k]))
        if g[0] and g[1]: rows.append((Y,abs(g[1][0]-g[0][0])*upx*s,(g[0][1]+g[1][1])/2,g))
    rows=np.array([(r[0],r[1],r[2]) for r in rows])
    if len(rows):
        i=np.argmax(rows[:,1]); nose['al_al']=rows[i,1]; nose['al_y_above_sn']=(rows[i,0]-L['sn'][0])*s
        j=np.argmin(rows[:,2]); ac_z=rows[j,2]; nose['ac_y_above_sn']=(rows[j,0]-L['sn'][0])*s
        nose['tip_proj_ac']=(L['prn'][1]-ac_z)*s
        nose['goode']=nose['tip_proj_ac']/R['n_prn']
    R['nose']=nose
    R['L']={k:v.tolist() for k,v in L.items()}
    np.savez(f'{WF}/front_{name}.npz',zb=zb,nb=nb,msk=msk,eye=eye_px,half=half,c3=c3,res=res)
    return R
def render_ids(V,F,R,c,half,res):
    import rast
    zb,nb,msk=rast.render(V,F,R,c,half,res)
    # recompute ids cheaply: rerun with id capture
    return zb,nb,msk,rast.LAST_IB
if __name__=='__main__':
    out={n:measure(n) for n in HEADS}
    json.dump(out,open(WF+'/measure.json','w'),indent=1,default=float)
    for n,r in out.items():
        print(n,{k:round(v,2) for k,v in r.items() if isinstance(v,float)})
        print(' nose',{k:round(v,2) for k,v in r['nose'].items()})
        for e in r['eyes']: print(' eye',{k:round(v,2) for k,v in e.items() if isinstance(v,float)})
