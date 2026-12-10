# Section sheet for the eye join: vertical cuts at the pupil and 8 mm either side, a horizontal cut, research targets dotted.  python3 ref_eye_join_sections.py OUT.png A.npz B.npz C.npz
import numpy as np, trimesh, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
o=np.array([29.69,115.15,79.26])
def mesh(fn):
    d=np.load(fn); V=d['V'] if 'V' in d.files else d['skinV']+o; F=d['F'] if 'F' in d.files else d['skinF']
    ms=[trimesh.Trimesh(np.asarray(V,float),F,process=False)]
    if 'ballV' in d.files: ms.append(trimesh.Trimesh(d['ballV'].astype(float)+o,d['ballF'],process=False))
    return ms
sets=[(sys.argv[i],c) for i,c in zip(range(2,len(sys.argv)),['0.6','tab:blue','k','tab:red'])]
cuts=[('x',o[0]-8),('x',o[0]),('x',o[0]+8),('y',o[1]-0.2)]
fig,axs=plt.subplots(1,4,figsize=(22,7))
for ax,(ax_,v) in zip(axs,cuts):
    for fn,c in sets:
        for k,m in enumerate(mesh(fn)):
            n=[1,0,0] if ax_=='x' else [0,1,0]; segs=trimesh.intersections.mesh_plane(m,n,[v,v,0])
            for seg in segs:
                if ax_=='x': ax.plot(seg[:,2]-o[2],seg[:,1]-o[1],c=c,lw=1.6 if k==0 else 0.8,label=(fn.split('/')[-1] if (k==0 and seg is segs[0]) else None))
                else: ax.plot(seg[:,0],seg[:,2]-o[2],c=c,lw=1.6 if k==0 else 0.8)
    if ax_=='x':
        ax.set_xlim(-18,16); ax.set_ylim(-25,25); ax.set_xlabel('forward of the cornea, mm'); ax.set_ylabel('up from the pupil, mm'); ax.set_title('vertical cut x = %+.0f from the pupil'%(v-o[0]))
        ax.axvline(0,c='0.85',lw=0.6); ax.axvline(10,c='g',lw=0.6,ls=':'); ax.axvline(-2.5,c='g',lw=0.6,ls=':'); ax.axhline(-6.3-10.4,c='g',lw=0.6,ls=':')
    else:
        ax.set_xlim(0,60); ax.set_ylim(-25,15); ax.set_title('horizontal cut through the pupil'); ax.set_xlabel('x from the midline'); ax.axhline(0,c='0.85',lw=0.6); ax.axhline(-16,c='g',lw=0.6,ls=':')
    ax.set_aspect('equal'); ax.grid(alpha=0.3)
axs[0].legend(loc='lower left',fontsize=8)
fig.suptitle('green dotted: brow 10 mm ahead of the cornea, infraorbital skin 2.5 mm behind (Yaremchuk), lid-cheek junction 10.4 mm below the lower margin (Fezza and Massry), lateral rim bone 16 mm behind (Hertel)')
plt.tight_layout(); plt.savefig(sys.argv[1],dpi=60)
