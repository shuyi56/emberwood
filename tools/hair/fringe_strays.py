import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import sys, json, gzip
sys.path.insert(0, '/home/user/emberwood/tools/hair')
import numpy as np
import part_lift as PL, ponytail_flow as PF, scalp_field as SF, root_solve as RS, loose_hang as LH, stage_cache as SC
MM=SF.MM; L = __import__('os').environ.get('FRINGE_SCRATCH', '/tmp/claude-0/-home-user/f494d1aa-4f09-545a-a714-77e6aafe2d25/scratchpad') + '/lift'
head=L+'/warden-head.json.gz'; PF.HEAD=head; PF.CACHE=L+'/field'
import front_locks as FL; FL.install(); PL.install()
B=PF.build(head); body=MQ.body_table()
hsdf=LH.body_sdf(B['surf'], body, L+'/stages', SC.arr_key(B['surf'].u, B['surf'].r))
for nm in sys.argv[1:]:
    P=[np.asarray(p,float) for p in np.load(nm+'-raw.npy',allow_pickle=True)]
    mx=[]; turn=[]
    for p in P:
        h=RS.HR._sample(hsdf,p)[0]/MM; mx.append(h.max())
        e=np.diff(p,axis=0); c=(e[1:]*e[:-1]).sum(1)/np.maximum(np.linalg.norm(e[1:],axis=1)*np.linalg.norm(e[:-1],axis=1),1e-18)
        turn.append(np.degrees(np.arccos(np.clip(c,-1,1))).max() if len(c) else 0)
    mx=np.array(mx); turn=np.array(turn)
    bad=np.where(mx>30)[0]
    print(nm,'hairs',len(P),'over 30 mm off skin',len(bad),'max %.0f'%mx.max(),'; kinks over 20 deg a node:',(turn>20).sum(),'max %.0f'%turn.max())
    if len(bad): 
        r=np.array([P[i][0] for i in bad]); t=np.array([P[i][-1] for i in bad])
        print('  stray roots x mm',np.round(np.percentile(r[:,0]/MM,[5,50,95]),0),'tips x/z',np.round(np.median(t,0),3))
    kb=np.where(turn>20)[0]
    if len(kb):
        r=np.array([P[i][0] for i in kb]); print('  kinked roots |x| mm p50',np.round(np.median(np.abs(r[:,0]))/MM),' z',np.round(np.median(r[:,2]),3))
