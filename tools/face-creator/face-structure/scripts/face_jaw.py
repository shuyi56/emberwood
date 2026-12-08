"""The base head's jaw rebuilt to a measured front outline: a field that widens the head toward the jaw corner and
lowers the chin.

    python3 face_jaw.py BASE.f32 OUT.json [--plot OUT.png]

BASE.f32: the Warden's head points (x, up, forward; creator units, float32) from a page built with the jaw step off:
apply-sculpt-study.py face-creator.html --out P.html --params '{"JAW": 0}', then
`__fc.head.geometry.attributes.position.array` (tools: /tmp dump helper in the README's method).

Why (John 2026-12-08: "rebuild the facial shape from scratch, a shape more like this than our oval", with a photo).
Measured with a 10 px grid on the photo and on our front render, both scaled to pupils 62 mm apart and set on one
pupil line (face-sculpt-study/photo_vs_warden_lower_face.png):
    width across the cheeks      photo 126   ours 124 mm
    width at mouth level         photo 117   ours  94
    width 18 mm under the mouth  photo 102   ours  72
    mouth to chin                photo  47   ours  42   (Farkas sto-gn for women: about 44)
Cause in 3D (sections by depth): the base head is a wedge. At mouth level it is widest 55 mm out only 30 to 40 mm
behind the cheek's front and is back to the neck's 43 by the ear. A real jaw keeps widening to its corner (gonion)
under the ear. So the field works by height AND depth:
  - G(L): the outline's half width at level L (mm above the old chin): the cheek's own width at L 72 run almost
    straight down to 64 at L 30 (photo 117 * 0.96 for her longer lens, * 1.15 our render-to-real factor at that depth).
  - arch(f): how the width holds toward the front: full from the corner (f 20 and behind) and falling to the chin.
    The base keeps its own width wherever it is already wider (the front of the cheeks and the chin do not move).
  - border(f): the jaw's lower edge, read off the photo's outline through the arch: chin -2, (f 72, L 0),
    (49, 13), (30, 21), corner (10, 25), then the ramus's back edge rising to the ear. Below it the neck is kept.
  - the chin drops DROP = 2 mm (42 to 44 mm, Farkas's figure; the photo's 47 is a smile's), from under the lower
    lip (L 34) down, at the front of the head only. (A first reading of 36 mm was the render's frame cutting the chin.)
  - the lower cheek swells forward between the mouth corner (30 mm out) and the new outline, by BULGE of the row's
    widening at its middle. Without it the widened side was a flat plane from 40 mm out to the jaw that met the front
    of the face at a crease (John 2026-12-08: "this region is sculpted wrong", circling both lower cheeks): the
    section's rise over its chord had halved, 10 to 5 mm. A young cheek is one convex sweep from the lid to the jaw
    (the ogee curve, Little 2000, Plast Reconstr Surg 105:252).
CORRECTION (John 2026-12-08, the same day: "her face looks fat now because of the sagging near the jaw"; chose "widen
the bone only, at the back"). Matching the full outline of a smiling photo on a resting face put the mass low and
forward: section area +14 to 18 % from mouth to chin against +2 % at the cheekbone, +6 to 10 mm beside the chin and
nothing by the ear at that level, and 45 mm out the surface hung straight down to the jaw's edge (a jowl). A smile
lifts and bunches the cheek, so her 117 mm is not jaw. Now: the half width at L 30 is 59.5 (about 105 mm in our
render; Farkas go-go 94.5 mm between the bone's corners plus about 5 mm of soft tissue a side), arch() falls off
faster so nothing in front of f 45 moves, the swell is off (BULGE 0) and the edge eases over 8 mm, not 18.
EXPERIMENTAL: arch()'s exponent and the border's ease (18 mm) are fitted to the photo, not from a table.
"""
import sys, json, numpy as np
MM = 219 / 8.6
ME = 7.826
DROP, HS = 2.0, 34.0
MID = 3.4       # mm a side taken off at mouth level (John 2026-12-08: the cheeks look too full from the front)
GO30 = 59.5      # the outline's half width at L 30 (see the correction in the notes above)
H0, DH, NH = -14.0, 3.0, 34
F0, DF, NF = -50.0, 5.0, 30
BORDER = [(-60, 110), (-30, 80), (-10, 52), (10, 25), (30, 21), (49, 13), (72, 0), (90, -2), (120, -2)]

def sm(t):
    t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)

def drop(h, f):
    return DROP * sm((HS - h) / (HS - 4.0)) * sm((f - 0.0) / 40.0) * sm((h + 45.0) / 40.0)

def arch(f):
    return np.where(f <= 20, 1.0, 1 - np.clip((f - 20) / 75.0, 0, 1) ** 1.6)

def border(f):
    return np.interp(f, [b[0] for b in BORDER], [b[1] for b in BORDER])

def field(P, G72):
    hs = H0 + DH * np.arange(NH); fs = F0 + DF * np.arange(NF)
    Wb = np.zeros((NH, NF))
    h = P[:, 1] - ME
    for i, hh in enumerate(hs):
        k = np.abs(h - hh) < 2.5
        for j, ff in enumerate(fs):
            kk = k & (np.abs(P[:, 2] - ff) < 4)
            Wb[i, j] = np.abs(P[kk, 0]).max() if kk.any() else 0
    Hh, Ff = np.meshgrid(hs, fs, indexing='ij')
    L = Hh - drop(Hh, Ff)
    G = np.where(L >= 72, 0, G72 + (L - 72) * (G72 - GO30) / (72 - 30.0))
    G = G - MID * np.exp(-((L - 44.0) / 9.0) ** 2)      # eased at mouth level, the corner kept
    Wt = G * arch(Ff)
    D = np.clip(Wt - Wb, 0, 24) * (Wb > 5)
    D *= sm((L - border(Ff) + 3) / 8.0)          # nothing under the jaw's edge
    D *= sm((Ff + 48) / 52.0)                     # the back of the neck is left
    D *= sm((72 - L) / 24.0)                      # in to nothing at the cheekbone
    for _ in range(2):                            # a light smoothing of the table
        D = (D + np.roll(D, 1, 0) + np.roll(D, -1, 0) + np.roll(D, 1, 1) + np.roll(D, -1, 1)) / 5
    return hs, fs, Wb, D

BULGE = 0.0      # the lower cheek's forward swell, as a share of the row's widening (EXPERIMENTAL)

if __name__ == '__main__':
    P = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, 3) * MM
    k = (np.abs(P[:, 1] - ME - 72) < 2) & (P[:, 2] > 22)
    G72 = float(np.abs(P[k, 0]).max())
    hs, fs, Wb, D = field(P, G72)
    amp = BULGE * D.max(1); wn = (Wb + D).max(1)      # per row: the swell's height, and the new outline's half width
    out = {'amp': [round(float(v), 2) for v in amp], 'wn': [round(float(v), 1) for v in wn], 'me': ME, 'drop': DROP, 'hs': HS, 'h0': H0, 'dh': DH, 'nh': NH, 'f0': F0, 'df': DF, 'nf': NF,
           'wb': [round(float(v), 1) for v in Wb.ravel()], 'd': [round(float(v), 2) for v in D.ravel()],
           'note': 'mm; rows by height above the base chin, columns by depth (forward); wb the base half width, d how far the side moves out. face_jaw.py'}
    json.dump(out, open(sys.argv[2], 'w'))
    print('cheek width kept at L 72: %.1f' % G72)
    for hh in (0, 9, 18, 27, 36, 48, 60): i = int(round((hh - H0) / DH)); print('h %3d  out by (f -10..70 step 10): ' % hh + ' '.join('%4.1f' % D[i, int(round((f - F0) / DF))] for f in range(-10, 80, 10)))
