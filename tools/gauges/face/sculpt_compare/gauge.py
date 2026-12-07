# compact gauge for a run: python3 gauge.py name [name...]   (names under /tmp/wf/runs, or 'sculpt')
import sys,json;import os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); WF=os.environ.get('FACE_WF','/tmp/wf'); import numpy as np
import measure as MS
from scipy.ndimage import gaussian_filter
from geo import slice_plane; from lm import dense, front_profile
OURS_WIN=MS.HEADS['ours']['win']
def gauge(name):
    if name!='sculpt':
        MS.HEADS[name]=dict(f=f'{WF}/runs/{name}/npz.npz',eyes=MS.HEADS['ours']['eyes'],win=OURS_WIN)
    R=MS.measure(name); s=R['mm_per_unit']; L={k:np.array(v) for k,v in R['L'].items()}
    D=np.load(f'{WF}/front_{name}.npz'); zb,msk=D['zb'],D['msk']; half=float(D['half']); c3=D['c3']; res=int(D['res'])
    mmpp=2*half/res*s; Z=gaussian_filter(zb,0.6/mmpp)*s; xs=(np.arange(res)-res/2+0.5)*mmpp
    rows=[]
    for ymm in np.arange(3,13,0.5):
        r=int(res/2-(L['sn'][0]+ymm/s-c3[1])/(2*half)*res); z=Z[r]; k2=np.gradient(np.gradient(z,xs),xs); g=[]
        for sg in (-1,1):
            m=(sg*xs>=8)&(sg*xs<=22); i=np.where(m)[0][np.argmax(k2[m])]; g.append((xs[i],z[i]))
        rows.append((ymm,g[1][0]-g[0][0],(g[0][1]+g[1][1])/2))
    rows=np.array(rows); j=np.argmin(rows[:,2]); ac=rows[j,2]
    out=dict(n_sn=R['n_sn'],sn_me=R['sn_me'],n_prn=R['n_prn'],sn_prn=R['sn_prn_depth'],nasolabial=R['nasolabial'],nasofrontal=R['nasofrontal'],
             al_al=rows[:,1].max(),ac_behind_sn=L['sn'][1]*s-ac,goode=(L['prn'][1]*s-ac)/R['n_prn'])
    rr=int(res/2-(L['sn'][0]+5/s-c3[1])/(2*half)*res); out['face30_behind_sn']=L['sn'][1]*s-np.interp(30,xs,zb[rr]*s); out['face20_behind_sn']=L['sn'][1]*s-np.interp(20,xs,zb[rr]*s)
    e=R['eyes'][0]
    out.update(aperture=e['aperture_h'],mrd1=e['mrd1'],mrd2=e['mrd2'],canthal_rise=e['canthal_rise'],n_ahead_apex=e['apex_behind_n'],g_ahead_apex=e['apex_behind_g'],
               n_ahead_en=e['apex_behind_n']+e['en_behind_apex'])
    d=np.load(MS.HEADS[name]['f']) if name!='sculpt' else None
    V,F=(d['V'],d['F']) if d is not None else (np.load(WF+'/sculpt_w.npz')['V'],np.load(WF+'/sculpt_w.npz')['F'])
    y,zz=front_profile(V,F); n,prn=L['n'],L['prn']; m=(y<n[0])&(y>prn[0]); t=(y[m]-prn[0])/(n[0]-prn[0]); line=prn[1]+t*(n[1]-prn[1])
    out['dorsum_behind_line']=((line-zz[m])*s).max()
    out['sn_sto']=(L['sn'][0]-L['sto'][0])*s
    # cheek 20 mm under the pupil vs apex (positive vector check), at pupil x
    ev=d['E1V'] if d is not None and d['E1V'][:,0].mean()>0 else (d['E0V'] if d is not None else None)
    if ev is not None:
        q=ev; ap=q[np.argmax(q[:,2])]; S=dense(slice_plane(V,F,0,ap[0]),6); P2=S[np.abs(S[:,1]-(ap[1]-20/s))<0.6/s]
        out['cheek20_ahead_apex']=(P2[:,2].max()-ap[2])*s
    return {k:round(float(v),2) for k,v in out.items()}
if __name__=='__main__':
    res={n:gauge(n) for n in sys.argv[1:]}
    keys=list(next(iter(res.values())).keys())
    print('%-20s'%'measure'+''.join('%12s'%n[:11] for n in res))
    for k in keys: print('%-20s'%k+''.join('%12s'%res[n].get(k,'') for n in res))
    json.dump(res,open(WF+'/gauge_last.json','w'),indent=1)
