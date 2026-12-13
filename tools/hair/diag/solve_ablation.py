import sys,glob,pickle,os,numpy as np
sys.path.insert(0,'tools/hair')
import scalp_field as SF, loose_hang as LH, ponytail_flow as PF, stack_field as SFD
HR=LH.RS.HR; MM=SF.MM
f=max(glob.glob('/tmp/spb/cache/solve-*.pkl'),key=os.path.getmtime)
G,M,rep=pickle.load(open(f,'rb'))
sdf=pickle.load(open(max(glob.glob('/tmp/spb/cache/sdf-*.pkl'),key=os.path.getmtime),'rb'))
X0f=[m['course'] for m in M]
top=[k for k,x in enumerate(X0f) if x[0,2]>0.85][::4][:120]
N=max(len(X0f[k]) for k in top); S=len(top)
X0=np.zeros((S,N,3)); n=np.array([len(X0f[k]) for k in top])
for i,k in enumerate(top): X0[i,:n[i]]=X0f[k]; X0[i,n[i]:]=X0f[k][-1]
sg=2.5*MM; arc=np.arange(N)[None]*sg*np.ones((S,1))
wset=1-PF.sm(20*MM,45*MM,arc); d0=HR._sample(sdf,X0.reshape(-1,3))[0].reshape(S,N); wset*=(d0>0)
def kinkturn(X):
    d01=X[:,1]-X[:,0]; d12=X[:,2]-X[:,1]
    c=(d01*d12).sum(1)/np.linalg.norm(d01,axis=1)/np.linalg.norm(d12,axis=1); return np.degrees(np.arccos(np.clip(c,-1,1)))
def off(X,s): j=int(s/2.5); return np.median(HR._sample(sdf,X[:,j])[0]/MM)
print('X0 turn med',np.median(kinkturn(X0)).round(1),'off20/40',off(X0,20).round(1),off(X0,40).round(1))
L=LH.LOOSE
base=dict(hairs=np.full(S,45.),rest=X0,passes=400,gravity=L['gravity'],bend=L['bend'],bend_tip=L['bend_tip'],clear=1*MM,friction=L['friction'],fill_rest=SFD.PACKING*HR.HAIR_AREA_MM2/SFD.A_HAIR_MM2,fill_voxel=5*MM,mm=MM,styled=(X0,wset*0.3),floor=(np.maximum(d0,0)*wset,1.0),final_lengths=3)
for nm,ch in [('as run',{}),('no gravity',dict(gravity=0)),('no floor',dict(floor=None)),('no set',dict(styled=None)),('no final_lengths',dict(final_lengths=0)),('floor everywhere',dict(floor=(np.maximum(d0,0),1.0)))]:
    kw=dict(base); kw.update(ch)
    X,r=HR.solve(X0,n,sdf,sg,**kw)
    t=kinkturn(X); print(f'{nm:18s} turn@node1 med {np.median(t):5.1f} p90 {np.percentile(t,90):5.1f}  off20 {off(X,20):5.1f} off40 {off(X,40):5.1f} stretch {r["stretch_worst"]:.2f}')
