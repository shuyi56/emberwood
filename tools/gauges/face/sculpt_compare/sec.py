import sys,json;import os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); WF=os.environ.get('FACE_WF','/tmp/wf'); import numpy as np
from geo import slice_plane
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
M=json.load(open(WF+'/measure.json'))['ours']; s=M['mm_per_unit']; L=M['L']
out=sys.argv[1]; names=sys.argv[2:]; cols=['k','r','b','g','m']
fig,axs=plt.subplots(2,4,figsize=(22,9)); axs=axs.ravel()
for nm,c in zip(names,cols):
    d=np.load(f'{WF}/runs/{nm}/npz.npz'); V,F=d['V'],d['F']
    for a,dy in zip(axs,[-4,-2,0,2,4,7,10,14]):
        for seg in slice_plane(V,F,1,L['sn'][0]+dy/s):
            if np.abs(seg[:,0]).max()*s<35 and (seg[:,2].max()-L['sn'][1])*s>-25: a.plot(seg[:,0]*s,(seg[:,2]-L['sn'][1])*s,c=c,lw=.7)
        a.set_title(f'sn{dy:+d} mm  ({" ".join(names)})'); a.set_aspect('equal'); a.set_xlim(0,35); a.set_ylim(-20,24); a.grid(True)
plt.tight_layout(); plt.savefig(out,dpi=65)
