# Nose tip in profile: the midline envelope, aligned at the pronasale, in mm. python3 tipgauge.py out.png names...
import sys,json;import os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); WF=os.environ.get('FACE_WF','/tmp/wf'); import numpy as np
import measure as MS
from lm import front_profile
from scipy.ndimage import gaussian_filter1d
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OURS_WIN=MS.HEADS['ours']['win']
def prof(name):
    if name!='sculpt': MS.HEADS[name]=dict(f=f'{WF}/runs/{name}/npz.npz',eyes=MS.HEADS['ours']['eyes'],win=OURS_WIN)
    R=MS.measure(name); s=R['mm_per_unit']; L={k:np.array(v)*s for k,v in R['L'].items()}
    d=np.load(MS.HEADS[name]['f']); y,z=front_profile(d['V'],d['F']); y=y*s; z=z*s
    return y,z,L
def arc(y,z,L,lo,hi):
    m=(y>L['sn'][0]+lo)&(y<L['n'][0]-hi); return y[m],z[m]
def metrics(name):
    y,z,L=prof(name); prn=L['prn']; sn=L['sn']
    m=(y>sn[0]-1)&(y<L['n'][0]); Y=y[m]-prn[0]; Zp=z[m]-prn[1]
    # resample by arc length, smooth 0.4 mm
    P=np.c_[Y,Zp]; dl=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
    t=np.arange(0,dl[-1],0.1); Py=np.interp(t,dl,P[:,0]); Pz=np.interp(t,dl,P[:,1])
    Py=gaussian_filter1d(Py,4); Pz=gaussian_filter1d(Pz,4)
    th=np.unwrap(np.arctan2(np.gradient(Pz),np.gradient(Py))); k=np.gradient(th)/0.1
    i0=np.argmin(Py**2+Pz**2)   # the pronasale
    w=slice(max(0,i0-15),i0+16); kmax=np.abs(k[w]).max()
    # dorsum direction: 8-18 mm above prn; columella: from sn forward to 40% of sn-prn depth
    dm=(Py>8)&(Py<18); dors=np.polyfit(Py[dm],Pz[dm],1)[0]
    depth=prn[1]-sn[1]; cm=(Py<-2)&(Pz<-0.55*depth)&(Pz>-0.95*depth); 
    cA=np.degrees(np.arctan2(*np.polyfit(Pz[cm],Py[cm],1)[::-1][::-1])) if cm.sum()>3 else np.nan
    # turning: total angle from dorsum to columella and how much arc it takes (central 80 %)
    turn=th[i0-200:i0+200] if i0>200 else th[:i0+200]
    tt=np.abs(turn-turn[0]); tot=tt.max(); a=np.searchsorted(tt,0.1*tot); b=np.searchsorted(tt,0.9*tot)
    # infratip lobule: from prn down to the columella break (max curvature below prn)
    below=np.arange(max(0,i0-120),i0-10); ib=below[np.argmax(k[below]*np.sign(k[i0]))] if len(below) else i0
    lob=np.degrees(np.arctan2(Pz[i0]-Pz[ib],Py[i0]-Py[ib]))
    col=np.degrees(np.arctan2(Pz[ib]-(sn[1]-prn[1]),Py[ib]-(sn[0]-prn[0])))
    return dict(tip_radius=1/kmax, turn_deg=np.degrees(tot), turn_arc_mm=(b-a)*0.1, dorsum_deg=np.degrees(np.arctan(1/dors)) if dors else 90,
                columella_lobule=abs(lob-col), break_below_prn=-Py[ib], break_behind_prn=-Pz[ib]), (Py,Pz)
if __name__=='__main__':
    out=sys.argv[1]; names=sys.argv[2:]; fig,ax=plt.subplots(figsize=(6,7)); res={}
    for nm,c in zip(names,['k','tab:gray','tab:red','tab:blue','tab:green','tab:orange']):
        r,(Py,Pz)=metrics(nm); res[nm]=r; ax.plot(Pz,Py,c,label=nm,lw=1.4)
    ax.set_aspect('equal'); ax.grid(alpha=.3); ax.set_xlim(-25,4); ax.set_ylim(-25,25); ax.legend(); ax.set_xlabel('mm (forward)'); ax.set_ylabel('mm (up) from the pronasale')
    fig.savefig(out,dpi=130,bbox_inches='tight')
    keys=list(next(iter(res.values())).keys()); print('%-18s'%''+''.join('%11s'%n for n in names))
    for k in keys: print('%-18s'%k+''.join('%11.2f'%res[n][k] for n in names))
