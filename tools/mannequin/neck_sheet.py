"""The neck seam's contour sheet: the creator head, the Blender body's own head and the body's skin and neck, after
the fit (mannequin.py), in the head frame (HH; mm on the axes). Midline profile (|x| < 0.02), front outline (|y| from
the neck's centre), and section cuts at the seam heights. Reads the stage caches of a mannequin build.

    python3 tools/mannequin/neck_sheet.py OUT_DIR   ->  OUT_DIR/neck-sheet.png
"""
import glob, os, pickle, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = sys.argv[1]
ld = lambda n: pickle.load(open(sorted(glob.glob(os.path.join(out, 'cache', n + '-*.pkl')), key=os.path.getmtime)[-1], 'rb'))
head, B, F = ld('head'), ld('body_export'), ld('fit')
to = lambda X: (X - F['t']) / F['s'] + F['c']
MM = 219.0
cr = head[0][0]; hs = to(B['Head shape/v']); body = to(np.r_[B['Skin body/v'], B['Neck/v']])
fig, ax = plt.subplots(1, 4, figsize=(20, 6.5))
sets = [('creator head', cr, 'tab:red'), ('Blender head', hs, 'tab:gray'), ('Blender body + neck', body, 'tab:blue')]
a = ax[0]
for nm, P, c in sets:
    m = P[np.abs(P[:, 0]) < 0.02]
    a.scatter(m[:, 1] * MM, m[:, 2] * MM, s=0.4, c=c, label=nm)
a.axhline(0, c='k', lw=0.4); a.set_xlim(-130, 130); a.set_ylim(-160, 140); a.set_aspect('equal')
a.set_title('midline profile (face left), mm from the chin'); a.set_xlabel('y back (mm)'); a.legend(markerscale=10, loc='lower left')
a = ax[1]
for nm, P, c in sets:
    m = P[np.abs(P[:, 1] - 0.12) < 0.02]
    a.scatter(m[:, 0] * MM, m[:, 2] * MM, s=0.4, c=c)
a.set_xlim(-130, 130); a.set_ylim(-160, 140); a.set_aspect('equal'); a.set_title('coronal cut at y +26 mm (behind the ears)')
for k, z in enumerate((0.1, -0.1)):
    a = ax[2 + k]
    for nm, P, c in sets:
        m = P[np.abs(P[:, 2] - z) < 0.004]
        if nm != 'Blender body + neck' or True:
            m = m[np.abs(m[:, 0]) < 0.4]
        a.scatter(m[:, 0] * MM, m[:, 1] * MM, s=0.6, c=c)
    a.set_xlim(-90, 90); a.set_ylim(110, -110); a.set_aspect('equal'); a.set_title('section at z %+d mm (face up)' % round(z * MM))
    a.set_xlabel('x (mm)'); a.set_ylabel('y back (mm)')
fig.suptitle('Creator head on the Blender body: s = %.3f units/HH, %.1f mm per design unit' % (F['s'], 219 / F['s']))
fig.tight_layout(); fig.savefig(os.path.join(out, 'neck-sheet.png'), dpi=90)
print('wrote', os.path.join(out, 'neck-sheet.png'))
