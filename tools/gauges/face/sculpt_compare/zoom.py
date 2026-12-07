import sys;import os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); WF=os.environ.get('FACE_WF','/tmp/wf'); import numpy as np, json
from rast import render, rot_y, clay; from PIL import Image
M=json.load(open(WF+'/measure.json'))['ours']; s=M['mm_per_unit']; L=M['L']
out=sys.argv[1]; x,dy,hw,ang=map(float,sys.argv[2:6]); names=sys.argv[6:]
ims=[]
for nm in names:
    d=np.load(f'{WF}/runs/{nm}/npz.npz')
    c=np.array([x/s,L['sn'][0]+dy/s,L['sn'][1]])
    zb,nb,m=render(d['V'],d['F'],rot_y(ang),c,hw/s,500); ims.append(clay(nb,m,'key'))
Image.fromarray(np.hstack(ims)).save(out)
