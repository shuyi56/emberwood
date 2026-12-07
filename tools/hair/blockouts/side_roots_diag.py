import sys, json, numpy as np
sys.path.insert(0, 'tools/hair')
import updo_blockout as UB, half_up as HU
MM = UB.MM
inp, asset, bfile, forms, out = sys.argv[1:6]
S = np.load(inp, allow_pickle=True); tie = np.asarray(S['tie'], float)
B = UB.size_tubes(json.load(open(bfile)))
strands, per_c, ids = HU.load_asset(asset)
roots = np.array([s[0] for s in strands]); L = np.array([HU.arclen(s)[-1] / MM for s in strands])
yc = -16 * MM
ph = np.arctan2(roots[:, 0], roots[:, 1] - yc); z = (roots[:, 2] - tie[2]) / MM; r = np.hypot(roots[:, 0], roots[:, 1] - yc) / MM
bang = L < HU.BANG_LEN_MM
UB.BACK_R = None
zl = UB.roll_z_mm(ph, dict(B['rolls']))
part = (HU.SECTION_Z - tie[2]) / MM
side = (~bang) & (z < np.minimum(zl - B['rolls']['radius_outer_mm'], part)) & (np.abs(ph) < np.radians(150))
arc = r * ph                                                     # mm round the head from straight behind
F = np.load(forms)
print('side roots', side.sum(), 'of', len(roots), ' share %.2f' % (side.sum() / (~bang).sum()))
res = {}
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(17, 5.6))
for a_, sg, nm in ((ax[0], -1, 'left'), (ax[1], 1, 'right')):
    m = side & (np.sign(ph) == sg)
    C = F['pull_%s_C' % nm]; R = F['pull_%s_R' % nm]
    cph = np.arctan2(C[:, 0], C[:, 1] - yc); cz = (C[:, 2] - tie[2]) / MM; cr = np.hypot(C[:, 0], C[:, 1] - yc) / MM
    ca = cr * cph; hw = R[:, 0] / MM
    # distance of each side root to the sheet's centre line, on the unrolled head
    pts = np.stack([arc[m], z[m]], 1); cl = np.stack([ca[:200], cz[:200]], 1)
    d = np.linalg.norm(pts[:, None] - cl[None], axis=2); j = d.argmin(1); dm = d.min(1)
    under = dm <= hw[j]
    reach = np.hypot(arc[m], z[m])                                # straight pull over the head to the join
    res[nm] = dict(roots=int(m.sum()), under_sheet_share=round(float(under.mean()), 2), az_deg=[round(float(np.degrees(np.abs(ph[m]).min()))), round(float(np.degrees(np.abs(ph[m]).max())))],
                   up_mm=[round(float(z[m].min())), round(float(z[m].max()))], root_area_cm2=None,
                   path_to_join_mm=[round(float(np.percentile(reach, q))) for q in (10, 50, 90)], hair_len_mm=[round(float(np.percentile(L[m], q))) for q in (10, 50, 90)])
    a_.scatter(arc[m][~under], z[m][~under], s=3, c='#d62728', label='side roots the sheet does not cover')
    a_.scatter(arc[m][under], z[m][under], s=3, c='#2ca02c', label='side roots under the sheet')
    nrm = np.gradient(cl, axis=0); nrm = np.stack([-nrm[:, 1], nrm[:, 0]], 1); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    a_.fill(np.r_[cl[:, 0] + nrm[:, 0] * hw[:200], (cl[:, 0] - nrm[:, 0] * hw[:200])[::-1]], np.r_[cl[:, 1] + nrm[:, 1] * hw[:200], (cl[:, 1] - nrm[:, 1] * hw[:200])[::-1]], color='#1f77b4', alpha=0.25, label='the sheet I built')
    pg = np.radians(np.linspace(0, sg * 110, 80)); a_.plot(np.interp(np.abs(pg), np.abs(ph[m][np.argsort(np.abs(ph[m]))]), r[m][np.argsort(np.abs(ph[m]))]) * pg, UB.roll_z_mm(pg, dict(B['rolls'])), 'k-', lw=2, label='roll line')
    a_.plot([0], [0], 'k*', ms=14); a_.set_aspect('equal'); a_.set_title('%s side, head unrolled (mm round from behind, mm over the join)\n%d%% of side roots lie under the sheet' % (nm, 100 * under.mean()))
    a_.legend(fontsize=7, loc='lower ' + ('left' if sg < 0 else 'right')); a_.grid(alpha=0.3)
# section cut at 20 mm over the join: skin, roll, sheet
a_ = ax[2]; m = side
a_.hist(np.degrees(np.abs(ph[m])), bins=30, color='#888'); a_.set_title('where the side hair grows: roots by angle round the head\n(0 = straight behind, 90 = over the ear)'); a_.set_xlabel('deg'); a_.axvspan(70, 100, color='#1f77b4', alpha=0.2, label='my root band (70 to 100 deg)'); a_.legend()
fig.tight_layout(); fig.savefig(out, dpi=95)
print(json.dumps(res, indent=1))
