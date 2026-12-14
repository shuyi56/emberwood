"""The low ponytail with bangs: the Blender inputs for the zigzag lines and a local density map (John 2026-12-13:
"Localize hair growth increase density of strands only there"). The thin patch is read off the scalp cover gauge
(low_pony_bangs.scalp_cover): guide cover under 40 hairs/mm (the rest of the head is 49 at its thinnest tenth) at 0.25
to 1.0 rad round the head from the front and 30 to 110 mm inside the hairline (the centre part left out). The map is
4x there (bangs_creator_asset.JOIN_DENSITY, DRAFT there), falling to 1x over 20 mm.

    python3 tools/hair/lpb_density_map.py [LINES.npz OUT_DIR [SDF.pkl [ZIG-LINE.npz]]]

LINES is a stage's lines (zig, relift or rehang: P, n, grp); SDF, if given, is the front stage's skin field, copied to
OUT_DIR/sdf.pkl for the children's keep-out in lpb_blender_render.py."""
import sys, os, numpy as np, json
sys.path.insert(0,'/home/user/emberwood/tools/hair')
import scalp_field as SF
from scipy.spatial import cKDTree
import low_pony_bangs as LPB
MM=SF.MM
A=sys.argv[1:]
D=A[1] if len(A)>1 else '/mnt/project-files/hair-rebuild/low-ponytail/bangs-r8/blender'
import os, shutil; os.makedirs(D, exist_ok=True)
Z=np.load(A[0] if A else '/tmp/rb/out/zig/zig-lines.npz'); P=Z['P'].astype(float); n=Z['n']; grp=Z['grp']; st=np.r_[0,np.cumsum(n)]
lines=[P[st[i]:st[i+1]] for i in range(len(n))]
# hold: arc length to the node nearest the tie's centre (tail guides); 0 for front locks
TIE=os.environ.get('LPB_TIE','/tmp/rb/hang/tie/tie.npz'); tie=np.load(TIE); c=tie['c']
hold=np.zeros(len(n))
for i,l in enumerate(lines):
    if grp[i]==2:
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(l,axis=0),axis=1))]; hold[i]=s[np.argmin(np.linalg.norm(l-c,axis=1))]
lab=np.where(grp==2,0,grp+1).astype(np.int32)
np.savez_compressed(D+'/guides.npz',X=P.astype(np.float32),n=n); np.savez_compressed(D+'/lines.npz',hold=hold); np.save(D+'/groups.npy',lab)
shutil.copy(TIE,D+'/tie.npz')
if len(A)>2: shutil.copy(A[2],D+'/sdf.pkl')
if len(A)>3: shutil.copy(A[3],D+'/part.npz')   # the section's tooth line (zig-line.npz) for pony_blender_interp PONY_PART
# the local density map
surf=SF.Surface(SF.load_head('/mnt/project-files/mannequin/head.json.gz')); F=SF.build(surf)
sp,cov=LPB.scalp_cover(lines,90826/2014,surf,F)
th=F['theta'][sp]; ins=F['inside'][sp]/MM
patch=(cov<40)&(np.abs(th)>0.25)&(np.abs(th)<1.0)&(ins>30)&(ins<110)
Q=F['P'][sp]
d=cKDTree(Q[patch]).query(Q)[0]/MM
t=np.clip(d/20,0,1); m=1-t*t*(3-2*t)
w=1+3*m
# Round 23 (John 2026-12-13, "Yes"): the pullback's front edge. A brushed-back hair covers skin only behind its own
# root, so behind the fringe's edge the layer starts at nothing: one layer of 80 um hair (12.5 per mm) builds over
# 12.5 / density mm, 8 mm at the measured 1.5 hairs per mm2 (Leerunyakul 2020: 90,826) and 26 mm at r13's 0.48. Hair
# transplants pack the front zone densest for the same reason (55 to 65 units per cm2 against 40 to 50 mid-scalp,
# Charles Medical Group). So the pulled-back roots next to the fringe's edge are grown at the measured density
# (EDGE_W x the render's base), easing to the base over EDGE_MM. Off with LPB_EDGE=0.
EDGE_MM=30.0                                     # the band measured thin on r21 (3 to 7 guides against 12 to 18 further back)
BASE=float(os.environ.get('LPB_BASE_HAIRS',20000)); EDGE_W=90826.0/BASE if os.environ.get('LPB_EDGE','1')!='0' else 1.0
r0=np.array([l[0] for l in lines]); fr_=grp!=2
if EDGE_W>1 and fr_.any():
    dF=cKDTree(r0[fr_]).query(Q)[0]/MM; dB=cKDTree(r0[~fr_]).query(Q)[0]/MM
    t=np.clip(dF/EDGE_MM,0,1); band=(1-t*t*(3-2*t))*(dB<dF+2.0)          # the pulled-back side of the edge only
    w=np.maximum(w,1+(EDGE_W-1)*band)
    print(json.dumps(dict(edge_band_w=round(EDGE_W,2),edge_points_w_gt_1p5=int((band*(EDGE_W-1)>0.5).sum()),hairs_added_at_base=int(round(BASE*float(((w-1)).sum())/len(Q))))))
np.savez_compressed(D+'/density.npz',P=Q.astype(np.float32),w=w.astype(np.float32))
print(json.dumps(dict(patch_points=int(patch.sum()),patch_area_cm2=round(float(patch.sum()/len(sp))*1.0,3),w_gt1=int((w>1.01).sum()),scalp=len(sp),
  patch_theta=np.round(np.percentile(th[patch],[0,50,100]),2).tolist(),patch_inside_mm=np.round(np.percentile(ins[patch],[0,50,100])).tolist(),
  cover_patch_p50=round(float(np.median(cov[patch])),1))))
