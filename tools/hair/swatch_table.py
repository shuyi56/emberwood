"""Reads swatch_bake.py's table (blender/hair/swatch_bake.py) and checks it: the held-out error of the baked table
against full Cycles renders (the curly blonde's own dyes at off-grid angles), the Monte Carlo noise floor (the same
renders with a second seed), and the "neutral x tint" shortcut (dyed = undyed response x one tint per dye).

    python3 tools/hair/swatch_table.py BAKE_DIR OUT_DIR [--logt]

Linear interpolation over (log sigma_a, light theta, light phi, view theta); --logt interpolates log radiance instead
(worse on the 10 deg grid: median 5.7% against 2.9%). Writes OUT_DIR/swatch_report.json and swatch_sheet.png.
"""
import numpy as np, json, sys
from scipy.interpolate import RegularGridInterpolator
D=sys.argv[1]; OUT=sys.argv[2]
Z=np.load(D+'/swatch_table.npz'); T=Z['T']; sig=Z['sigma']; th=Z['theta']; ph=Z['phi_l']
ls=np.log(sig+0.01)
LOGT='--logt' in sys.argv
fl=RegularGridInterpolator((ls,th,ph,th),np.log(np.maximum(T,1e-7)) if LOGT else T)
f=(lambda x: np.exp(fl(x))) if LOGT else fl
X=np.load(D+'/swatch_test.npz'); names=X['names']; S=X['sigma']; A=X['ang']; V=X['val']
rows=[];err=[]
for n,s3,a,v in zip(names,S,A,V):
    p=np.array([f([np.log(s+0.01),a[0],a[1],a[2]])[0] for s in s3])
    e=np.abs(p-v)/np.maximum(v,1e-6); err.append(e); rows.append(dict(dye=str(n),angles=a.tolist(),traced=v.round(4).tolist(),baked=p.round(4).tolist(),rel_err=e.round(3).tolist()))
err=np.array(err)
V2=X['val_seed2'] if 'val_seed2' in X.files else None
noise=np.abs(V2-V)/np.maximum(V,1e-6) if V2 is not None else None
# the shortcut: response = neutral (sigma 0) x tint(sigma) read at one reference angle
ref=(th.tolist().index(0),0,th.tolist().index(0))
tint=T[:,ref[0],ref[1],ref[2]]/T[0,ref[0],ref[1],ref[2]]
sep=T[0][None]*tint[:,None,None,None]
rel=np.abs(sep-T)/np.maximum(T,1e-6)
by_sig={float(s):[round(float(np.median(rel[i])),3),round(float(np.percentile(rel[i],90)),3)] for i,s in enumerate(sig)}
rep=dict(table_shape=list(T.shape),response_range=[float(T.min()),float(T.max())],
 noise_floor_rel=None if noise is None else dict(median=round(float(np.median(noise)),3),p90=round(float(np.percentile(noise,90)),3)),
 heldout_rel_err=dict(median=round(float(np.median(err)),3),p90=round(float(np.percentile(err,90)),3),max=round(float(err.max()),3)),
 shortcut_neutral_x_tint_rel_err_by_sigma_median_p90=by_sig, rows=rows)
json.dump(rep,open(OUT+'/swatch_report.json','w'),indent=1)
print(json.dumps({k:v for k,v in rep.items() if k!='rows'},indent=1))
for r in rows: print(r['dye'],r['angles'],r['rel_err'])
# sheet: the swatch response vs sigma at a few angles, and heldout scatter
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(1,3,figsize=(16,4.6))
for (i,j,k),lab in [((3,0,3),'light 0/0, view 0'),((1,0,5),'light -40/0, view +40 (glint)'),((5,1,3),'light +40/40, view 0'),((3,2,3),'light 0/80 grazing, view 0')]:
    ax[0].plot(sig+0.01,T[:,i,j,k],'o-',label=lab)
ax[0].set_xscale('log');ax[0].set_xlabel('absorption sigma_a (per mm) + 0.01');ax[0].set_ylabel('lock radiance (sun 1)');ax[0].legend(fontsize=7);ax[0].set_title('the baked swatch: one curve per angle')
for s_i in (0,4,7,9):
    ax[1].plot(th,T[s_i,:,0,3],'o-',label='sigma %.2g'%sig[s_i])
ax[1].set_xlabel('light theta (deg), view 0');ax[1].legend(fontsize=7);ax[1].set_title('angle response at four absorptions')
ax[2].loglog(V.ravel(),np.array([[f([np.log(s+0.01),a[0],a[1],a[2]])[0] for s in s3] for s3,a in zip(S,A)]).ravel(),'o')
lo,hi=V.min()*0.8,V.max()*1.2;ax[2].plot([lo,hi],[lo,hi],'k--');ax[2].set_xlabel('full ray trace');ax[2].set_ylabel('baked table');ax[2].set_title('held out: curly blonde dyes, off-grid angles')
fig.tight_layout();fig.savefig(OUT+'/swatch_sheet.png',dpi=90)
