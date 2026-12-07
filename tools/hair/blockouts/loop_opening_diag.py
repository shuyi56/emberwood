"""Section cuts through the step 4/5 roll loops: how big is the opening behind each loop, against what has to pass through it.
usage: loop_opening_diag.py INPUTS.npz ASSET.json BLOCKOUT.json OUT.png"""
import sys, os, json, inspect
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import updo_blockout as U
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator as RGI
inp, asset, bfile, out = sys.argv[1:5]; MM = U.MM
S = np.load(inp, allow_pickle=True); tie = np.asarray(S['tie'], float); head, cache = str(S['head']), str(S['cache'])
B = U.size_tubes(json.load(open(bfile)))
import root_solve as RS
from scipy.spatial import cKDTree
HR = RS.HR; sdf = U.HU.body_sdf(head, cache)
roots = U.SC.cached(cache, 'bo-roots', (os.path.getsize(asset), os.path.basename(asset)), lambda: np.array([s[0] for s in U.HU.load_asset(asset)[0]]))
ys = np.linspace(-0.8, 0.9, 400); dd, _ = HR._sample(sdf, np.stack([np.zeros(400), ys, np.full(400, tie[2] - 40 * MM)], 1)); yc = float(ys[dd < 0].mean())
rb = U.SC.cached(cache, 'bo-radial', (U.SC.arr_key(tie), head, round(yc, 4), U.RZ, U.SC.src_key(inspect.getsource(U.radial_body))), lambda: U.radial_body(sdf, HR, tie, yc), keep=4)
zr = (rb['z'] - tie[2]) / MM; band = (zr > 0) & (zr < 60); Rb = np.nanmean(rb['R'][band], axis=0) / MM + B['sheet']['over_hair_mm']
i0 = np.argmin(np.abs(rb['ph'])); U.BACK_R = (np.abs(rb['ph'][i0:]), 0.5 * (Rb[i0:] + Rb[i0::-1][:len(rb['ph']) - i0]))
SH = U.sheet_surface(rb, B, tie, cKDTree(roots)); F = U.forms(B, tie, sdf, HR, SH)
zf = SH['zf']; o = np.argsort(zf); hair = RGI((zf[o], SH['phf']), SH['Rhair'][o], bounds_error=False, fill_value=None); skin = RGI((zf[o], SH['phf']), SH['Rskin'][o], bounds_error=False, fill_value=None)
fig, ax = plt.subplots(1, 3, figsize=(17, 5.6)); res = {}
col = dict(roll_left='#e04038', roll_right='#f59426', roll_left_drop='#e04038', roll_right_drop='#f59426')
for nm in col:
    C = F[nm]['C']; R = np.asarray(F[nm]['R']); q = C - np.array([0, yc, 0]); ph = np.arctan2(q[:, 0], q[:, 1]); rc = np.hypot(q[:, 0], q[:, 1])
    zq = np.maximum(C[:, 2], zf.min()); g_h = (rc - R - hair(np.stack([zq, ph], 1))) / MM; g_s = (rc - R - skin(np.stack([zq, ph], 1))) / MM
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))] / MM
    ax[0].plot(s, g_h, color=col[nm], ls='--' if 'drop' in nm else '-', label=nm + ' (max %.0f mm)' % g_h.max())
    res[nm] = dict(max_gap_over_hair_mm=round(float(g_h.max()), 1), max_gap_over_skin_mm=round(float(g_s.max()), 1), length_mm=round(float(s[-1]), 0))
tw, td = B.get('_sizes', {}).get('tail', [54.0, 18.8]) if isinstance(B.get('_sizes'), dict) else (54.0, 18.8)
ax[0].axhline(18.8, color='g', lw=2); ax[0].text(2, 19.5, 'whole tail is 54 x 19 mm: needs 19 mm', color='g')
ax[0].axhline(10.0, color='purple', lw=1.5); ax[0].text(2, 10.6, 'pulled sides alone, 24 x 10 mm band: needs 10 mm', color='purple')
ax[0].set_xlabel('mm along the loop, from its outer end'); ax[0].set_ylabel('open gap between loop and hair under it, mm'); ax[0].legend(fontsize=8); ax[0].set_title('Opening behind each loop'); ax[0].grid(alpha=.3)
# horizontal cuts
kz = tie[2] - B['paths']['knot_below_mm'] * MM
for a_, dz, ttl in ((ax[1], 10.0, 'cut 10 mm over the knot (through the level rolls)'), (ax[2], -30.0, 'cut 30 mm under the knot (through the dropping legs)')):
    z0 = kz + dz * MM; ph = np.radians(np.linspace(-110, 110, 441)); zz = np.full_like(ph, max(z0, zf.min()))
    for f_, c_, l_ in ((skin, '0.4', 'scalp or neck'), (hair, '#c8a030', 'hair lying on the head')):
        r_ = f_(np.stack([zz, ph], 1)) / MM; a_.plot(r_ * np.sin(ph), r_ * np.cos(ph), color=c_, label=l_, lw=2)
    for nm in list(col) + ['tail2']:
        C = F[nm]['C']; R = np.asarray(F[nm]['R']); k = int(np.argmin(np.abs(C[:, 2] - z0)))
        if abs(C[k, 2] - z0) > 6 * MM: continue
        x_, y_ = C[k, 0] / MM, (C[k, 1] - yc) / MM; t = np.linspace(0, 2 * np.pi, 60)
        if R.ndim == 2: a_.plot(x_ + R[k, 0] / MM * np.cos(t), y_ + R[k, 1] / MM * np.sin(t), color='#2fb659', lw=2)
        else: a_.plot(x_ + R[k] / MM * np.cos(t), y_ + R[k] / MM * np.sin(t), color=col[nm], lw=2)
    a_.set_aspect('equal'); a_.set_ylim(20, 150); a_.set_xlim(-110, 110); a_.set_title(ttl, fontsize=10); a_.set_xlabel('mm across (seen from above, back of head up)'); a_.legend(fontsize=8, loc='lower center'); a_.grid(alpha=.3)
fig.tight_layout(); fig.savefig(out, dpi=110); json.dump(res, open(out[:-4] + '.json', 'w'), indent=1); print(json.dumps(res))
