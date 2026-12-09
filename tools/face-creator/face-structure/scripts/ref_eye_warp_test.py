# Warp test (John 2026-12-09 "see how far you can warp this new shape without deformation"): bend the finished eye (lids,
# caruncle, plica) toward the photo's opening with a thin-plate spline in the front view, the creator's own warp (tps6),
# keeping each point's height over the globe, and gauge how much the surface stretches at each step.
# python3 warp.py IN.npz CAGE.npy OUTDIR t1,t2,...
import sys, json, numpy as np, os
from scipy.interpolate import RBFInterpolator
d0=dict(np.load(sys.argv[1])); N=np.load(sys.argv[2]); out=sys.argv[3]; TS=[float(v) for v in sys.argv[4].split(',')]; MODE=sys.argv[5] if len(sys.argv)>5 else 'globe'
os.makedirs(out,exist_ok=True); C=d0['centre'].astype(float); R=float(d0['radius']); IRIS=2*R*np.sin(np.radians(29.2))
m=N[2][:,:2]; iA,iB=np.argmin(m[:,0]),np.argmax(m[:,0]); up=m[m[:,1]>np.interp(m[:,0],[m[iA,0],m[iB,0]],[m[iA,1],m[iB,1]])]
lo=m[m[:,1]<np.interp(m[:,0],[m[iA,0],m[iB,0]],[m[iA,1],m[iB,1]])]
# landmarks now and in the photo (reference_lids_measured.png, iris units from the pupil, her right eye mirrored to our
# left-is-nose frame): inner corner (-1.16,-0.45), outer corner (1.39,0.08), upper margin at the pupil 0.35, lower -0.51
src=np.array([m[iA],m[iB],[0,np.interp(0,np.sort(up[:,0]),up[np.argsort(up[:,0]),1])],[0,np.interp(0,np.sort(lo[:,0]),lo[np.argsort(lo[:,0]),1])]])
dst=np.array([[-1.16,-0.45],[1.39,0.08],[0,0.35],[0,-0.51]])*IRIS
# fixed ring 24 mm out (the head beyond the orbit does not move) and the globe's centre
ang=np.linspace(0,2*np.pi,16,endpoint=False); ring=np.c_[1.25*24*np.cos(ang),24*np.sin(ang)]
def clampball(x,z):
    rho=np.minimum(np.hypot(x-C[0],z-C[1]),R-0.3); return C[2]+np.sqrt(R*R-rho*rho)
rows=[]
for t in TS:
    S=np.r_[src,ring]; D=np.r_[src+(dst-src)*t,ring]
    f=RBFInterpolator(S,D-S,kernel='thin_plate_spline')
    d=dict(d0)
    for k in ('skinV','carV'):
        V=d0[k].astype(float); dv=f(V[:,:2]); V2=V.copy(); V2[:,:2]+=dv
        # height over the globe kept near the opening, eased out by 12 mm from it
        rr=np.hypot(V[:,0]/1.25,V[:,1]); w=np.clip((20-rr)/8,0,1)
        if MODE=='globe': V2[:,2]+=w*(clampball(V2[:,0],V2[:,1])-clampball(V[:,0],V[:,1]))
        elif MODE=='front':      # only over the globe's front (its slope under 45 degrees), plain front-view move elsewhere
            g=np.clip((R*0.707-np.hypot(V[:,0]-C[0],V[:,1]-C[1]))/2.0,0,1); V2[:,2]+=w*g*(clampball(V2[:,0],V2[:,1])-clampball(V[:,0],V[:,1]))
        d[k]=V2.astype(np.float32)
    # stretch per triangle: singular values of the map from each rest triangle to its warped one, in the triangle's plane
    res={}
    for k,F in (('skin',d0['skinF']),('car',d0['carF'])):
        A=d0[k+'V'].astype(float)[F]; B=d[k+'V'].astype(float)[F]
        e1=A[:,1]-A[:,0]; e2=A[:,2]-A[:,0]; n=np.cross(e1,e2); ar=np.linalg.norm(n,axis=1); ok=ar>1e-9
        u1=e1/np.linalg.norm(e1,axis=1)[:,None]; u2=np.cross(n/np.maximum(ar,1e-12)[:,None],u1)
        Pm=np.stack([np.c_[(e1*u1).sum(1),(e1*u2).sum(1)],np.c_[(e2*u1).sum(1),(e2*u2).sum(1)]],1)   # rest edges in 2D
        Qm=np.stack([B[:,1]-B[:,0],B[:,2]-B[:,0]],1)                                                 # warped edges, 3D
        cen=A.mean(1); near=(np.hypot(cen[:,0]/1.25,cen[:,1])<16)&ok
        Pm,Qm,ar=Pm[near],Qm[near],ar[near]
        J=np.linalg.solve(Pm,Qm)            # 2x3: maps rest 2D coords to warped 3D
        sv=np.linalg.svd(J,compute_uv=False)
        bad=(sv[:,0]>1.15)|(sv[:,1]<0.9); an=sv[:,0]/sv[:,1]
        res[k]=dict(smax=float(np.percentile(sv[:,0],99.5)),smin=float(np.percentile(sv[:,1],0.5)),aniso=float(np.percentile(an,99.5)),bad=float((ar*bad).sum()/ar.sum()))
    fn=os.path.join(out,'W%03d.npz'%int(round(t*100))); np.savez_compressed(fn,**d)
    rows.append(dict(t=t,file=fn,**{k+'_'+a:v for k,r in res.items() for a,v in r.items()}))
    print('t %.2f  skin: stretch %.3f..%.3f aniso %.3f out-of-band %.1f%%  | caruncle: %.3f..%.3f aniso %.3f out %.1f%%'%(t,res['skin']['smin'],res['skin']['smax'],res['skin']['aniso'],100*res['skin']['bad'],res['car']['smin'],res['car']['smax'],res['car']['aniso'],100*res['car']['bad']))
json.dump(dict(src=src.tolist(),dst=dst.tolist(),rows=rows),open(os.path.join(out,'warp.json'),'w'),indent=1)
