# clay sheet rows per run: python3 sheet.py out.png name1 name2 ...  (fixed cameras normalised to the head)
import sys,json;import os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); WF=os.environ.get('FACE_WF','/tmp/wf'); import numpy as np
from rast import render, rot_y, clay; from PIL import Image, ImageDraw
import measure as MS
def rot_x(deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
G=json.load(open(WF+'/gauge_last.json')) if len(sys.argv)>2 else {}
out=sys.argv[1]; names=sys.argv[2:]
# fixed cameras from the BASE head's landmarks so before/after share them
B=np.load(WF+'/runs/base/npz.npz'); s=MS.json.load(open(WF+'/measure.json'))['ours']['mm_per_unit']; L=MS.json.load(open(WF+'/measure.json'))['ours']['L']
ev=B['E1V'] if B['E1V'][:,0].mean()>0 else B['E0V']; ec=(ev.min(0)+ev.max(0))/2
nc=np.array([0,L['prn'][0]+6/s,L['prn'][1]]); hc=np.array([0,(L['v'][0]+L['me'][0])/2,(B['V'][:,2].min()+B['V'][:,2].max())/2])
views=[(rot_y(0),nc,32,'nose front'),(rot_y(-35),nc,32,'nose 3/4'),(rot_y(-90),nc,32,'nose side'),(rot_x(-70),nc,32,'nose below'),
       (rot_y(0),ec,22,'eye front'),(rot_y(-35),ec,22,'eye 3/4'),(rot_y(-90),ec,22,'eye side'),
       (rot_y(0),hc,120,'head front'),(rot_y(-35),hc,120,'head 3/4'),(rot_y(-90),hc,120,'head side')]
rows=[]
for nm in names:
    d=np.load(f'{WF}/runs/{nm}/npz.npz'); off=len(d['V'])
    V=np.vstack([d['V'],d['E0V'],d['E1V']]); F=np.vstack([d['F'],d['E0F']+off,d['E1F']+off+len(d['E0V'])])
    row=[]
    for R,c,hm,lab in views:
        zb,nb,m=render(V,F,R,c,hm/s,360); im=Image.fromarray(clay(nb,m,'key')); ImageDraw.Draw(im).text((5,5),f'{nm}: {lab}',fill=(255,255,90)); row.append(np.array(im))
    rows.append(np.vstack([np.hstack(row[:5]),np.hstack(row[5:])]))
Image.fromarray(np.vstack(rows)).save(out)
