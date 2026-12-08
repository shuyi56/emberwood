"""The base head's front outline by height, and how far its sides move in to reach published face widths.

    python3 face_width.py BASE.f32 OUT.json [--plot OUT.png]

BASE.f32: the base face's head points (x, up, forward; creator units, float32), dumped from a page built with the
width field off and no preset fix:  apply-sculpt-study.py face-creator.html --out P.html --params
'{"PRESET_FIX": {}, "WIDTH": 0}', then the Warden's `__fc.head.geometry.attributes.position.array`.

Why (John 2026-12-08: "faces look too oval, what is wrong with the facial structure"): the base was 142 to 146 mm wide
at the cheekbones on a face 112 mm tall (nasion to chin), and its outline turned in at a steadily growing angle, an
ellipse, with no straight cheek and no jaw corner.

Target outline (half widths, mm above the chin's lowest point):
  - cheekbones (zygion) 65.0 at h 88: zy-zy 130.0 mm, Farkas's mean for North American white women (as tabled in the
    Kenyan norms paper, springermedizin 16501568); the level is the arch, about 15 mm under the pupil.
  - jaw corner (gonion) 47.25 at h 30: go-go 94.5 mm, same table. Its height is from the mandibular plane, about 25
    degrees to the Frankfort plane (Tweed's FMA) over a 75 mm body: 75 sin 25 = 32 mm above the chin, under the
    lower lip. EXPERIMENTAL to +-5 mm: no soft-tissue norm for the corner's height was found.
  - a straight cheek from the one to the other, a straight run from the corner to the chin's own width at h 8
    (kept: 30 mm), the corner eased (soft minimum, 1.5 mm).
  - above the cheekbones the side moves in 7 mm: the skull 79 to 72 (head breadth 144 mm, Farkas eu-eu for women),
    the temples just inside the cheekbones.
The field moves only the sides: nothing nearer the midline than 0.62 of the outline moves, so the eyes (outer corners
44 mm out, biocular width 88 mm against Farkas's 87.8), nose and mouth keep their place and size.
"""
import sys, json, numpy as np
MM = 219 / 8.6
ZY, HZY, GO, HGO, CH, HCH, UP = 65.0, 88.0, 47.25, 30.0, 30.0, 8.0, 7.0
KEEP_TOP = False      # True: the cheekbones and everything above keep the base's own width (only the jaw line moves)

def outline(P):
    me = P[(np.abs(P[:, 0]) < 3) & (P[:, 2] > 40), 1].min()
    hs = np.arange(-6, 226, 2.0); w = []
    for h in hs:
        k = (np.abs(P[:, 1] - me - h) < 1.5) & (P[:, 2] > 22)
        w.append(np.abs(P[k, 0]).max() if k.any() else 0.0)
    w = np.array(w); k = np.ones(5) / 5
    return me, hs, np.convolve(np.pad(w, 2, mode='edge'), k, 'valid')

def target(h, w):
    a = GO + (h - HGO) * (ZY - GO) / (HZY - HGO)            # cheek line
    b = CH + (h - HCH) * (GO - CH) / (HGO - HCH)            # corner to chin
    e = 1.5; lo = -e * np.log(np.exp(-a / e) + np.exp(-b / e))      # the lower of the two, eased
    return lo

if __name__ == '__main__':
    P = np.fromfile(sys.argv[1], dtype=np.float32).reshape(-1, 3) * MM
    me, hs, w = outline(P)
    for o in sys.argv[3:]:
        if o.startswith('--go='): GO = float(o[5:])
        if o.startswith('--hgo='): HGO = float(o[6:])
        if o.startswith('--ch='): CH = float(o[5:])
        if o == '--keep-top': KEEP_TOP = True
    if KEEP_TOP: ZY = float(w[np.argmin(np.abs(hs - HZY))]); UP = 0.0
    d = np.zeros_like(w)
    for i, h in enumerate(hs):
        if h < 2 or w[i] < 5: continue
        if h <= HZY: d[i] = w[i] - target(h, w[i])
        else: d[i] = None
    # above the cheekbones: from the cheekbone's own shift to UP by h 105, then in proportion as the crown closes
    izy = np.argmin(np.abs(hs - HZY)); wmax = w[(hs > 100) & (hs < 160)].mean()
    for i, h in enumerate(hs):
        if h > HZY:
            t = min(1, (h - HZY) / (105 - HZY)); t = t * t * (3 - 2 * t)
            d[i] = (d[izy] + (UP - d[izy]) * t) * min(1, w[i] / wmax)
    d = np.clip(d, -14, 9); d *= np.clip((hs - 2) / 6, 0, 1)
    out = {'me': round(float(me), 3), 'h0': float(hs[0]), 'dh': 2.0, 'wf': [round(float(v), 2) for v in w], 'd': [round(float(v), 2) for v in d],
           'note': 'mm; h above the base chin; wf the base outline half width (points more than 22 mm forward), d how far the side moves in. face_width.py'}
    json.dump(out, open(sys.argv[2], 'w'))
    for h in (8, 20, 30, 42, 60, 88, 105, 140): i = np.argmin(np.abs(hs - h)); print('h %3d  base %.1f  moves in %.1f  -> %.1f' % (h, w[i], d[i], w[i] - d[i]))
