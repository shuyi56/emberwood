"""Back hem: V to a soft U (John 09:13: 'the triangle at the back'). Measured: 1693 of 2687 back guides end within
15 mm of the centre line; the back hair sweeps in to the middle below the shoulders, so the hem is a V whatever the
lengths. A U-shaped back is cut on hair that hangs straight (the hair falls from the crown, the hem line is cut across
it; hairfinder / Sam Villa U-shaped layers). So: (1) below Z0 the back guides keep their x from Z0, the inward sweep
cut to KEEP of itself over a 40 mm ease; (2) the hem is cut to a U: z_hem(x) = Z_C + (Z_S - Z_C)(|x|/W)^P, Z_C the
current centre p10 hem, Z_S at |x| = W the current side hem; a guide past the hem is trimmed (cut, never lengthened)."""
import numpy as np, sys
src,out=sys.argv[1],sys.argv[2]; KEEP=float(sys.argv[3]); P=float(sys.argv[4])
Z0=-0.070; EASE=0.040; W=0.110
d=dict(np.load(src,allow_pickle=True)); G=d['guides'].copy()
back=[]
for i,g in enumerate(G):
    ok=np.where(np.isfinite(g[:,0]))[0]; q=g[ok]
    if len(q)<5: continue
    j=np.where(q[:,2]<-0.05)[0]
    if not len(j) or q[j[0],1]<0.02: continue
    back.append(i)
tips=np.array([G[i][np.isfinite(G[i][:,0])][-1] for i in back])
Z_C=np.percentile(tips[np.abs(tips[:,0])<0.015,2],10); Z_S=np.percentile(tips[(np.abs(tips[:,0])>0.09)&(np.abs(tips[:,0])<0.12),2],10)
n_tr=0; cutmm=[]
for i in back:
    ok=np.where(np.isfinite(G[i][:,0]))[0]; q=G[i][ok].copy()
    k=np.where(q[:,2]<Z0)[0]
    if len(k):
        k0=k[0]; s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
        e=np.clip((s-s[k0])/EASE,0,1); e=e*e*(3-2*e); e[:k0]=0
        q[:,0]=q[:,0]-e*(1-KEEP)*(q[:,0]-q[k0,0])
    zh=Z_C+(Z_S-Z_C)*np.clip(abs(q[-1,0])/W,0,1)**P
    G[i][ok]=q
    below=np.where(q[:,2]<zh)[0]
    if len(below) and below[0]>3:
        b=below[0]; cutmm.append((q[-1,2]-zh)*-1e3)
        q2=q.copy(); t=(q[b-1,2]-zh)/(q[b-1,2]-q[b,2]); q2[b]=q[b-1]+(q[b]-q[b-1])*t
        G[i][ok]=q2; G[i][ok[b+1:]]=np.nan; n_tr+=1
d['guides']=G; np.savez_compressed(out,**d)
print('back guides',len(back),'hem centre %.0f side %.0f mm'%(Z_C*1e3,Z_S*1e3),'trimmed',n_tr,'cut mm p50/p90',np.percentile(cutmm,[50,90]).round(0) if cutmm else '-')
