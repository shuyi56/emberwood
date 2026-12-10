# Tissue-depth audit: bone-to-skin depth along the skin normal at the 27 De Greef et al. 2006 landmarks (women 18-29, BMI 20-25), against the skull complex.  python3 tissue_audit.py SKIN.npz OUT.json
import numpy as np, sys, trimesh, json
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__))); import skull_complex as sc
d=np.load(sys.argv[1]); V=d['V'].astype(float); F=d['F']
key=np.round(V/0.01).astype(np.int64); _,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel(); nu=inv.max()+1
Vu=np.zeros((nu,3)); Vu[inv]=V; m=trimesh.Trimesh(Vu,inv[F],process=False); N=m.vertex_normals
# De Greef et al. 2006, women 18-29, BMI 20-25 (Table 2a): mean, SD. Landmark located on this head: (how, x, y[, z])
DG=[('Supraglabella',4.1,0.6,('front',0,140)),('Glabella',5.1,0.8,('front',0,128)),('Nasion',6.3,1.2,('front',0,117)),
('Mid-philtrum',9.8,1.6,('front',0,60)),('Mental eminence',9.6,1.7,('front',0,16)),('Beneath chin',5.6,1.3,('under',0,8)),
('Frontal eminence',3.9,0.6,('front',29.7,150)),('Supraorbital',5.4,1.0,('front',29.7,130)),('Lateral glabella',5.7,1.1,('front',14,118)),
('Lateral nasal',3.7,0.6,('front',12,104)),('Suborbital',9.4,2.1,('front',29.7,97)),('Inferior malar',17.9,2.7,('front',29.7,82)),
('Lateral nostril',9.5,1.3,('front',20,76)),('Naso-labial ridge',9.5,1.6,('front',9,60)),('Supra canina',9.5,1.9,('front',25,60)),
('Sub canina',10.3,1.5,('front',25,30)),('Mental tubercle ant.',9.6,1.6,('front',14,18)),('Mid lateral orbit',5.0,1.1,('side',112,60)),
('Supraglenoid',9.6,2.2,('side',100,0)),('Zygomatic arch',6.9,1.5,('side',100,20)),('Lateral orbit',10.0,1.7,('front',44,100)),
('Supra-M2',26.6,3.8,('front',41.7,76)),('Mid-masseter',17.2,3.5,('side',62,15)),('Occlusal line',19.4,2.0,('front',44,48)),
('Sub-M2',19.0,3.1,('front',41.7,32)),('Gonion',14.4,2.6,('side',30,0)),('Mid mandibular',11.4,2.4,('under',41.7,18))]
def locate(how,a,b):
    if how=='front':
        q=np.nonzero((np.abs(Vu[:,0]-a)<1.0)&(np.abs(Vu[:,1]-b)<1.0))[0]; return q[np.argmax(Vu[q,2])]
    if how=='side':
        q=np.nonzero((np.abs(Vu[:,1]-a)<1.0)&(np.abs(Vu[:,2]-b)<1.5)&(Vu[:,0]>0))[0]; return q[np.argmax(Vu[q,0])]
    if how=='under':
        q=np.nonzero((np.abs(Vu[:,0]-a)<1.5)&(Vu[:,2]>-10)&(Vu[:,1]<40))[0]; q=q[np.abs(Vu[q,2]-np.median(Vu[q,2]))<30]
        q=q[(Vu[q,2]>Vu[q,2].max()-25)]; return q[np.argmin(Vu[q,1])]
ts=np.arange(0,45,0.1); rows=[]
for name,mu,sd,(how,a,b) in DG:
    i=locate(how,a,b); p=Vu[i]; n=N[i]; P=p[None,:]-ts[:,None]*n[None,:]
    bone,_,parts,_=sc.build(P[None],sc.TISSUE); bone=bone[0]
    hit=np.nonzero(bone<0)[0]; dep=ts[hit[0]] if len(hit) else np.nan
    who=None
    if len(hit):
        pass
    rows.append((name,mu,sd,dep,p.round(1).tolist()))
    flag='NOT MODELLED (creator skin kept)' if np.isnan(dep) else ('OK' if abs(dep-mu)<=sd else ('TOO THIN' if dep<mu else 'TOO THICK'))
    print('%-22s DeGreef %5.1f +- %3.1f   model %5s   %s   at %s'%(name,mu,sd,'%.1f'%dep if np.isfinite(dep) else '-',flag,p.round(1)))
json.dump(rows,open(sys.argv[2],'w'))
