# patch -> dump (cached by page hash) -> npz -> measure. usage: run.py NAME 'PARAMS_JSON'
import sys,os,json,hashlib,subprocess; import os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); WF=os.environ.get('FACE_WF','/tmp/wf'); import numpy as np
REPO=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../../..')); name=sys.argv[1]; params=sys.argv[2] if len(sys.argv)>2 else '{}'
src=open(f'{REPO}/tools/face-creator/face-creator.html').read()
import importlib.util
sp=importlib.util.spec_from_file_location('ap',f'{REPO}/tools/face-creator/apply-sculpt-study.py'); ap=importlib.util.module_from_spec(sp); sp.loader.exec_module(ap)
P=dict(ap.DEFAULTS); P.update(json.loads(params)); page=ap.patch(src,P)
h=hashlib.sha1(page.encode()).hexdigest()[:12]; d=f'{WF}/run/{h}'; os.makedirs(d,exist_ok=True)
open(f'{d}/fc.html','w').write(page); json.dump(P,open(f'{d}/params.json','w'))
if not os.path.exists(f'{d}/npz.npz'):
    if not os.path.exists(f'{d}/dump/face.json'):
        subprocess.run(['node',f'{REPO}/tools/face-creator/dump-face.cjs',f'{d}/fc.html',f'{d}/dump','Warden'],check=True,capture_output=True)
    from load_ours import load_ours
    (V,F),eyes,ears,_=load_ours(f'{d}/dump/face.json')
    np.savez(f'{d}/npz.npz',V=V,F=F,E0V=eyes[0][0],E0F=eyes[0][1],E1V=eyes[1][0],E1F=eyes[1][1])
os.makedirs(WF+'/runs',exist_ok=True)
if os.path.lexists(f'{WF}/runs/{name}'): os.remove(f'{WF}/runs/{name}')
os.symlink(d,f'{WF}/runs/{name}')
print(name,h)
