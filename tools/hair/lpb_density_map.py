"""The low ponytail with bangs: the Blender inputs for the zigzag lines and a local density map (John 2026-12-13:
"Localize hair growth increase density of strands only there"). The thin patch is read off the scalp cover gauge
(low_pony_bangs.scalp_cover): guide cover under 40 hairs/mm (the rest of the head is 49 at its thinnest tenth) at 0.25
to 1.0 rad round the head from the front and 30 to 110 mm inside the hairline (the centre part left out). The map is
4x there (bangs_creator_asset.JOIN_DENSITY, DRAFT there), falling to 1x over 20 mm.

    python3 tools/hair/lpb_density_map.py [LINES.npz OUT_DIR [SDF.pkl [ZIG-LINE.npz [STREAK.npz]]]]

LINES is a stage's lines (zig, relift or rehang: P, n, grp); SDF, if given, is the front stage's skin field, copied to
OUT_DIR/sdf.pkl for the children's keep-out in lpb_blender_render.py."""
import sys, numpy as np, json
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
tie=np.load('/tmp/rb/hang/tie/tie.npz'); c=tie['c']
hold=np.zeros(len(n))
for i,l in enumerate(lines):
    if grp[i]==2:
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(l,axis=0),axis=1))]; hold[i]=s[np.argmin(np.linalg.norm(l-c,axis=1))]
lab=np.where(grp==2,0,grp+1).astype(np.int32)
np.savez_compressed(D+'/guides.npz',X=P.astype(np.float32),n=n); np.savez_compressed(D+'/lines.npz',hold=hold); np.save(D+'/groups.npy',lab)
shutil.copy('/tmp/rb/hang/tie/tie.npz',D+'/tie.npz')
if len(A)>2: shutil.copy(A[2],D+'/sdf.pkl')
if len(A)>3: shutil.copy(A[3],D+'/part.npz')   # the section's tooth line (zig-line.npz) for pony_blender_interp PONY_PART
# the local density map
surf=SF.Surface(SF.load_head('/mnt/project-files/mannequin/head.json.gz')); F=SF.build(surf)
sp,cov=LPB.scalp_cover(lines,90826/2014,surf,F)
th=F['theta'][sp]; ins=F['inside'][sp]/MM
patch=(cov<40)&(np.abs(th)>0.25)&(np.abs(th)<1.0)&(ins>30)&(ins<110)
Q=F['P'][sp]
# the side streak (John 2026-12-13, on #508: "density patch here as well", then "Why was it gone at high hair
# counts"). Where the fringe's section line runs down the side of the top to the temple, hair leaves both ways, so the
# cover over it is its own roots' hair. Measured on the children (strands within 1.5 mm, under 20 mm off the skin):
# #508 (20,000 base + the 4x patch) 15 there against 66 beside it, and it reads pale; #506 (90,826 base + the 4x patch)
# 74 there, and it reads covered. So the streak reads covered once its cover passes what the rest of the head shows,
# and that took #506's root density there: 4 x 90,826 / 20,000 = 18x the base of a 20,000-hair render. STREAK.npz
# (Q, cnt: #508's children) gives the place: under 20, on the sides (29 to 69 deg round from the front), 8 mm and more
# inside the hairline, mirrored so both sides match (standard-profile.md section 5). STREAK_W only holds for --nc 20000.
STREAK_W=4.0*90826/20000
side=np.zeros(len(Q),bool)
if len(A)>4:
    S_=np.load(A[4]); ks=cKDTree(S_['Q']).query(Q); cs=S_['cnt'][ks[1]]
    side=(cs<20)&(ks[0]<2*MM)&(np.abs(th)>0.5)&(np.abs(th)<1.2)&(ins>8)&(Q[:,2]>0.75)
    km=cKDTree(Q).query(Q*np.array([-1,1,1.0]))[1]
    side=side|side[km]
d=cKDTree(Q[patch]).query(Q)[0]/MM
t=np.clip(d/20,0,1); m=1-t*t*(3-2*t)
w=1+3*m
if side.any():                       # the streak: STREAK_W, falling to the patch's level over 6 mm (one guide spacing)
    ds=cKDTree(Q[side]).query(Q)[0]/MM; ts=np.clip(ds/6,0,1); ms=1-ts*ts*(3-2*ts)
    w=np.maximum(w,1+(STREAK_W-1)*ms)
np.savez_compressed(D+'/density.npz',P=Q.astype(np.float32),w=w.astype(np.float32))
print(json.dumps(dict(streak_points=int(side.sum()),streak_x_pos_neg=[int((Q[side,0]>0).sum()),int((Q[side,0]<0).sum())],streak_w=round(STREAK_W,1),patch_points=int(patch.sum()),patch_area_cm2=round(float(patch.sum()/len(sp))*1.0,3),w_gt1=int((w>1.01).sum()),scalp=len(sp),
  patch_theta=np.round(np.percentile(th[patch],[0,50,100]),2).tolist(),patch_inside_mm=np.round(np.percentile(ins[patch],[0,50,100])).tolist(),
  cover_patch_p50=round(float(np.median(cov[patch])),1))))
