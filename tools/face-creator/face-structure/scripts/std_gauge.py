import sys,json; sys.path.insert(0,'/tmp/wf/s'); import numpy as np, measure as MS
from rast import render
d=np.load('/tmp/wf/ff/std.npz'); V=d['V']; F=d['F']; E=d['EV']
y,z=MS.front_profile(V,F); 
np.savez('/tmp/wf/ff/std_m.npz',V=V,F=F,EV=E,EF=d['EF'])
MS.HEADS['std']=dict(f='/tmp/wf/ff/std_m.npz',eyes=lambda q:[(q['EV'],q['EF'])],win=dict(g=(58,74),n=(42,58),prn=(8,24),sn=(-2.5,4),ls=(-13,-3),sto=(-21,-15.5),li=(-30,-21),pog=(-56,-34)))
L0={k:MS.pick(y,z,w,'max' if k in('g','prn','ls','li','pog') else 'min') for k,w in MS.HEADS['std']['win'].items()}
MS.HEAD_MM=1.0; 
import types
R=None
# head height so that s=1
top=V[:,1].max(); 
orig=MS.measure
MS.HEAD_MM=219.0
R=MS.measure('std'); s=R['mm_per_unit']; 
L={k:np.array(v) for k,v in R['L'].items()}; e=R['eyes'][0]
ap=L['n'][1]-e['apex_behind_n']/s
def dep(x,zz):
    zb,nb,m=render(V,F,np.eye(3),np.array([x,zz,0]),3,7); return zb[3,3]
pz=L['n'][0]-e['n_level_above_pupil']/s; ex=R['ipd']/2/s
out=dict(scale=s,n_sn=R['n_sn'],sn_sto=(L['sn'][0]-L['sto'][0])*s,sn_me=R['sn_me'],ipd=R['ipd'],ex_ex=R['ex_ex'],en_en=R['en_en'],al_al=R['nose'].get('al_al'),
 n_ahead=e['apex_behind_n'],g_ahead=e['apex_behind_g'],sn_ahead=(L['sn'][1]-ap)*s,prn_ahead_sn=R['sn_prn_depth'],ls_ahead_sn=(L['ls'][1]-L['sn'][1])*s,li_ahead_sn=(L['li'][1]-L['sn'][1])*s,pg_ahead_sn=(L['pog'][1]-L['sn'][1])*s,
 pg_behind_n=(L['n'][1]-L['pog'][1])*s,nasofrontal=R['nasofrontal'],nasolabial=R['nasolabial'],
 convexity=180-MS.ang(L['g'],L['sn'],L['pog']),
 brow=(max(dep(ex,pz+q/s) for q in range(13,32,2))-ap)*s, infraorb=(dep(ex,pz-18/s)-ap)*s, malar=(max(dep(xx/s,pz-q/s) for q in range(20,36,3) for xx in (18,24,30,36))-ap)*s,
 fissure=e['fissure_w'],aperture=e['aperture_h'],canthal_tilt=e['canthal_tilt'],globe_d=R['globe_d'])
for k,v in out.items(): print('%-14s %7.1f'%(k,v))
json.dump(out,open('/tmp/wf/ff/std_gauge.json','w'),default=float)
