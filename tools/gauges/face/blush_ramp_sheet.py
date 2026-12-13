# Before and after sheet for the blush blend: the shots side by side with the measured lines drawn on them, and the
# L* and a* profiles along each line (CIE Lab, D65), old against new, default and maximum blush.
# usage: ramp_sheet.py DIR OUT.png   (DIR holds old/new/oldmax/newmax-{front,q34}.png from blush_shots.cjs)
import sys, os, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from blush_ramp import profile
D, out = sys.argv[1], sys.argv[2]
LINES = {'front': {'up (apple to lower lid)': ((109, 278), (165, 180)), 'in (apple to nose wing)': ((109, 278), (225, 268))},
         'q34': {'up (apple to lower lid)': ((256, 285), (220, 185)), 'in (apple to nose side)': ((256, 285), (130, 268))}}
VAR = [('old', 'before, default', '#999', '-'), ('new', 'after, default', '#c0392b', '-'), ('oldmax', 'before, blush 1.4', '#999', '--'), ('newmax', 'after, blush 1.4', '#c0392b', '--')]
fig = plt.figure(figsize=(16, 15)); gs = fig.add_gridspec(4, 4, height_ratios=[1.25, 1.25, 1, 1])
num = {}
for vi, v in enumerate(['front', 'q34']):
    for ci, (k, lab_, _, _) in enumerate(VAR):
        ax = fig.add_subplot(gs[vi, ci]); im = Image.open(os.path.join(D, f'{k}-{v}.png')).convert('RGB')
        ax.imshow(im.crop((20, 130, 470, 400)), extent=(20, 470, 400, 130)); ax.set_title(f'{lab_} ({v})', fontsize=10); ax.axis('off')
        for nm, (p0, p1) in LINES[v].items(): ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color='#2a6fdb' if nm.startswith('up') else '#1a9e55', lw=1)
    for li, (nm, (p0, p1)) in enumerate(LINES[v].items()):
        axL = fig.add_subplot(gs[2 + vi, li * 2]); axA = fig.add_subplot(gs[2 + vi, li * 2 + 1])
        for k, lab_, c, ls in VAR:
            P = profile(os.path.join(D, f'{k}-{v}.png'), p0, p1); x = np.arange(len(P))
            axL.plot(x, P[:, 0], color=c, ls=ls, label=lab_); axA.plot(x, P[:, 1], color=c, ls=ls, label=lab_)
            dL = np.diff(P[:, 0]); num[f'{v} {nm} {k}'] = dict(L_range=[float(P[:, 0].min()), float(P[:, 0].max())], a_range=[float(P[:, 1].min()), float(P[:, 1].max())],
                max_dL_px=float(np.abs(dL).max()), max_da_px=float(np.abs(np.diff(P[:, 1])).max()), max_d2L=float(np.abs(np.diff(P[:, 0], 2)).max()))
        axL.set_title(f'{v}: L* {nm}', fontsize=10); axA.set_title(f'{v}: a* {nm}', fontsize=10)
        for a_ in (axL, axA): a_.set_xlabel('px along the line'); a_.grid(alpha=0.3)
        axA.legend(fontsize=7)
fig.suptitle('Warden: cheek colour, before and after (fixed camera, creator light). Lines: blue up to the lid, green in to the nose', fontsize=12)
fig.tight_layout(); fig.savefig(out, dpi=80)
json.dump(num, open(os.path.splitext(out)[0] + '.json', 'w'), indent=1)
for k, v in num.items(): print('%-48s L* %5.1f..%5.1f  a* %5.1f..%5.1f  max|dL*|/px %.2f  max|da*|/px %.2f  max|d2L*| %.2f' % ((k,) + tuple(v['L_range']) + tuple(v['a_range']) + (v['max_dL_px'], v['max_da_px'], v['max_d2L'])))
