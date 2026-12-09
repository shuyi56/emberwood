# Warp on the globe: the thin-plate spline acts on each point's direction from the globe's centre (longitude, latitude)
# and keeps its distance from the centre, so a lid that lies on the globe stays on it however far it moves.
# python3 swarp.py IN.npz CAGE.npy OUTDIR t1,t2,... LANDMARKS.json (warp.json written by ref_eye_warp_test.py)
import sys, json, numpy as np, os
from scipy.interpolate import RBFInterpolator
d0=dict(np.load(sys.argv[1])); N=np.load(sys.argv[2]); out=sys.argv[3]; TS=[float(v) for v in sys.argv[4].split(',')]
os.makedirs(out,exist_ok=True); C=d0['centre'].astype(float); R=float(d0['radius']); IRIS=2*R*np.sin(np.radians(29.2))
J=json.load(open(sys.argv[5])); src=np.array(J['src']); dst=np.array(J['dst'])
def toang(P):      # P (n,3) x, up, forward -> longitude, latitude (rad), radius
    q=P-C; r=np.linalg.norm(q,axis=1); return np.c_[np.arctan2(q[:,0],q[:,2]),np.arcsin(np.clip(q[:,1]/r,-1,1))],r
def fromang(A,r):
    return C+np.c_[r*np.cos(A[:,1])*np.sin(A[:,0]),r*np.sin(A[:,1]),r*np.cos(A[:,1])*np.cos(A[:,0])]
def onball(xz,r): q=np.maximum(r*r-(xz[:,0]-C[0])**2-(xz[:,1]-C[1])**2,0.01); return np.c_[xz[:,0],xz[:,1],C[2]+np.sqrt(q)]
r0=R+0.06; As,_=toang(onball(src,r0)); Ad,_=toang(onball(dst,r0))
ang=np.linspace(0,2*np.pi,16,endpoint=False); ring=np.c_[1.15*np.cos(ang),0.95*np.sin(ang)]     # fixed ring ~66/54 deg out
rows=[]
for t in TS:
    f=RBFInterpolator(np.r_[As,ring],np.r_[(Ad-As)*t,ring*0],kernel='thin_plate_spline')
    d=dict(d0)
    for k in ('skinV','carV'):
        V=d0[k].astype(float); A,r=toang(V); A2=A+f(A); d[k]=fromang(A2,r).astype(np.float32)
    res={}
    for k,F in (('skin',d0['skinF']),('car',d0['carF'])):
        Aa=d0[k+'V'].astype(float)[F]; B=d[k+'V'].astype(float)[F]
        e1=Aa[:,1]-Aa[:,0]; e2=Aa[:,2]-Aa[:,0]; n=np.cross(e1,e2); ar=np.linalg.norm(n,axis=1); ok=ar>1e-9
        u1=e1/np.maximum(np.linalg.norm(e1,axis=1),1e-12)[:,None]; u2=np.cross(n/np.maximum(ar,1e-12)[:,None],u1)
        Pm=np.stack([np.c_[(e1*u1).sum(1),(e1*u2).sum(1)],np.c_[(e2*u1).sum(1),(e2*u2).sum(1)]],1); Qm=np.stack([B[:,1]-B[:,0],B[:,2]-B[:,0]],1)
        cen=Aa.mean(1); near=(np.hypot(cen[:,0]/1.25,cen[:,1])<16)&ok; sv=np.linalg.svd(np.linalg.solve(Pm[near],Qm[near]),compute_uv=False); a_=ar[near]
        bad=(sv[:,0]>1.15)|(sv[:,1]<0.9); res[k]=(np.percentile(sv[:,1],0.5),np.percentile(sv[:,0],99.5),100*(a_*bad).sum()/a_.sum())
    np.savez_compressed(os.path.join(out,'S%03d.npz'%int(round(t*100))),**d)
    print('t %.2f  skin stretch %.3f..%.3f out-of-band %.1f%% | caruncle %.3f..%.3f out %.1f%%'%((t,)+res['skin']+res['car']))
