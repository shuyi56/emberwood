"""Flow diagram of the hair ON THE HEAD only: head_flow.py HEAD CACHE OUT.png [--every 6] [--blue-only] [--solid [--whole]] [--test-strands N [--whole-scalp] [--no-fringe-lines] [--hide 1,2]] ['PW.NAME = value' ...].
Every line from its root to where it leaves the head (the bangs to their ends), nothing below. Four panels: front, side
(face left), above (face down the page), back. Only the half of the head facing the viewer is drawn. Skull grey; the dot
is the root; fringe orange, face framing magenta, front fall blue, back fall green."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import sys, os, json, gzip, hashlib, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import scalp_field as SF, photo_waves as PW, wavy_flow as WF
from PIL import Image, ImageDraw
head, cache, out = sys.argv[1:4]
every = int(sys.argv[sys.argv.index('--every') + 1]) if '--every' in sys.argv else 6
md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()[:12]
hk = md5(head)
for a_ in sys.argv:
    if a_.startswith('PW.'):
        exec(a_)
BLUE_ONLY = '--blue-only' in sys.argv; SOLID = '--solid' in sys.argv; FRINGE_BLUE = PW.FRINGE_FROM_BLUE
pts = SF.load_head(head)
surf, F = PW._cached(cache, 'head', (hk, md5(SF.__file__)), lambda: (lambda sf: (sf, SF.build(sf)))(SF.Surface(pts)))
coll, depth = WF.colliders(surf, MQ.body_table())
Fd = PW.field2(F, surf, depth, 16000, cache=cache, head_key=hk, log=lambda *a: print(*[str(v)[:400] for v in a]) if '_flow' in str(a[0]) else None)
L, B, H = Fd['line'], Fd['basin'], Fd['release']
col = {0: (235, 130, 20), 1: (215, 50, 160), 2: (40, 110, 230), 3: (30, 160, 80), -1: (120, 120, 120)}
R = []
for i in range(0, len(L), every):
    l = L[i] if int(B[i]) == 0 or H[i] < 0 or SOLID else L[i][:H[i] + 1]   # (--solid: the whole line, down past the neck)
    if len(l) > 2 and (not BLUE_ONLY or int(B[i]) == 2 or (int(B[i]) == 0 and FRINGE_BLUE)):
        R.append((l, col[2] if BLUE_ONLY else col[int(B[i])]))
# --test-strands N [--stages layers,noise]: N single strands grown by photo_render.strands, drawn thick and black over
# the flow lines (drawn pale), each with its root as a red dot (John 2026-11-29: "use the flow diagram as reference then
# overlay the hair growth on top; grow a few single test strands and make sure they have the rising arch shape from the
# roots"). Prints each test strand's lift off the scalp over its first 60 mm and its angle off the flow at the root.
TEST = []; STATS = []
if '--test-strands' in sys.argv:
    import photo_render as PR
    nt = int(sys.argv[sys.argv.index('--test-strands') + 1])
    stg = tuple(sys.argv[sys.argv.index('--stages') + 1].split(',')) if '--stages' in sys.argv else ()
    Fl, _ = PW.lock_fall(dict(Fd), log=lambda *a: None)
    sp, _, sb = PR.strands(Fl, F, 20000, 1.0, stages=stg, surf=surf)
    r0 = sp[:, 0]
    pick = []
    WHOLE_SCALP = '--whole-scalp' in sys.argv                          # (--whole-scalp: roots spread evenly over all of it)
    if WHOLE_SCALP:
        m = np.where(sb >= 0)[0]
        q = [m[np.argmin(r0[m, 1])]]
        dmin = np.linalg.norm(r0[m] - r0[q[0]], axis=1)
        for _ in range(nt - 1):
            j = m[np.argmax(dmin)]; q.append(j)
            dmin = np.minimum(dmin, np.linalg.norm(r0[m] - r0[j], axis=1))
        pick = q
    for b in (() if WHOLE_SCALP else (0, 1, 2, 3)):                                              # (spread over each fall's roots, the character's left side)
        m = np.where((sb == b) & (r0[:, 0] > 0.01))[0]
        if not len(m):
            continue
        q = [m[np.argmin(r0[m, 1])]]
        for _ in range(max(1, nt // 4) - 1):                            # (farthest point: roots well apart)
            dmin = np.min([np.linalg.norm(r0[m] - r0[j], axis=1) for j in q], axis=0)
            q.append(m[np.argmax(dmin)])
        pick += q
    if '--hide' in sys.argv:                                           # (--hide 1,2: leave out those falls, lines and strands)
        hid = [int(v) for v in sys.argv[sys.argv.index('--hide') + 1].split(',')]
        R = [(l, c) for l, c in R if c not in [col[h] for h in hid]]
        pick = [j for j in pick if int(sb[j]) not in hid]
    if '--no-fringe-lines' in sys.argv:                                # (John 2026-11-29: "get rid of the orange flow lines")
        R = [(l, c) for l, c in R if c != col[0]]
    R = [(l, tuple(int(0.45 * v + 0.55 * 250) for v in c)) for l, c in R]
    names = {0: 'fringe', 1: 'face frame', 2: 'front fall', 3: 'back fall'}
    for n_, i in enumerate(pick):
        l = sp[i][~np.isnan(sp[i, :, 0])]
        u = l - np.array(SF.CENTRE); rr = np.linalg.norm(u, axis=1)
        lift = (rr - surf.radius(u / rr[:, None])) / PW.MM
        s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))] / PW.MM
        nrm = u[0] / rr[0]; t0 = l[min(2, len(l) - 1)] - l[0]; t0 /= max(np.linalg.norm(t0), 1e-12)
        STATS.append((int(sb[i]), np.degrees(np.arcsin(np.clip(t0 @ nrm, -1, 1))), np.interp(10, s_, lift), np.interp(20, s_, lift)))
        if not WHOLE_SCALP:
          print('test %d %-10s root %s: leaves the scalp at %.0f deg; lift mm at 10/20/40/60 mm along: %s; length %.0f mm'
              % (n_ + 1, names[int(sb[i])], np.round(l[0], 2), np.degrees(np.arcsin(np.clip(t0 @ nrm, -1, 1))),
                 ' '.join('%.1f' % np.interp(x, s_, lift) for x in (10, 20, 40, 60)), s_[-1]))
        TEST.append((l, n_ + 1))
    if WHOLE_SCALP:
        St = np.array(STATS)
        for b in (0, 1, 2, 3):
            k_ = St[:, 0] == b
            if k_.any():
                print('whole scalp %-10s %3d strands: leave the scalp at %.0f deg (p10 %.0f), lift at 10 mm %.1f mm (p10 %.1f), at 20 mm %.1f'
                      % (names[b], k_.sum(), np.median(St[k_, 1]), np.percentile(St[k_, 1], 10), np.median(St[k_, 2]),
                         np.percentile(St[k_, 2], 10), np.median(St[k_, 3])))
W, Hh = 900, 900; C = SF.CENTRE
im = Image.new('RGB', (2 * W, 2 * Hh), (250, 250, 248))
# view: (title, screen x axis and sign, screen y axis and sign, facing test on a point)
views = [('FRONT', (0, 1), (2, 1), lambda q: q[:, 1] < C[1] + 0.02, (0.0, 0.70)),
         ('SIDE (face left)', (1, 1), (2, 1), lambda q: q[:, 0] > 0.0, (0.08, 0.70)),
         ('ABOVE (face down the page)', (0, 1), (1, 1), lambda q: q[:, 2] > 0.70, (0.0, 0.08)),
         ('BACK', (0, -1), (2, 1), lambda q: q[:, 1] > C[1] - 0.02, (0.0, 0.70))]
k = 950
if SOLID:                                                             # (the head AND NECK as a shaded solid under the lines)
    WHOLE = '--whole' in sys.argv                                      # (--whole: out to the tips of the long hair)
    k = 420 if WHOLE else 700
    views = [(t_, ax_, ay_, f_, (c_[0], (0.12 if WHOLE else 0.50) if ay_[0] == 2 else c_[1])) for t_, ax_, ay_, f_, c_ in views]


def solid(pim, P, face, dax, dsg):
    """The skin points facing the viewer splatted into a depth image, shaded by its slope (light from upper left)."""
    from scipy.ndimage import grey_dilation, gaussian_filter
    th = np.linspace(-np.pi, np.pi, 900); ph = np.linspace(-0.45 * np.pi, 0.5 * np.pi, 450)
    T_, P_ = np.meshgrid(th, ph); U = np.c_[(np.cos(P_) * np.sin(T_)).ravel(), (-np.cos(P_) * np.cos(T_)).ravel(), np.sin(P_).ravel()]
    dense = SF.CENTRE + U * surf.radius(U)[:, None]                      # (the skin itself, sampled finely; the cloud for the neck)
    allp = np.r_[dense, pts]
    q = allp[face(allp)]
    X = np.array([P(v) for v in q]); dep = dsg * q[:, dax]
    D = np.full((Hh, W), -1e9)
    xi = np.clip(X[:, 0].astype(int), 0, W - 1); yi = np.clip(X[:, 1].astype(int), 0, Hh - 1)
    np.maximum.at(D, (yi, xi), dep)
    from scipy.ndimage import grey_closing
    D = grey_closing(grey_dilation(D, size=(5, 5)), size=(45, 45)); m = D > -1e8
    Ds = gaussian_filter(np.where(m, D, D[m].min()), 3.0) * k
    gy, gx = np.gradient(Ds)
    nrm = np.dstack([-gx, -gy, np.ones_like(gx)]); nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    lit = np.clip(nrm @ (np.array([-0.35, -0.45, 0.82])), 0, 1)
    g = (150 + 85 * lit)[..., None] * np.array([1.0, 0.97, 0.93])
    a = np.asarray(pim).copy(); a[m] = np.clip(g[m], 0, 255).astype(np.uint8)
    return Image.fromarray(a)


for n, (title, ax, ay, face, (cx, cy)) in enumerate(views):
    pim = Image.new('RGB', (W, Hh), (250, 250, 248)); d = ImageDraw.Draw(pim)
    P = lambda q: (W / 2 + ax[1] * (q[ax[0]] - cx) * k, Hh / 2 - (q[ay[0]] - cy) * k)
    if SOLID:
        dax = [a_ for a_ in (0, 1, 2) if a_ not in (ax[0], ay[0])][0]
        dsg = {'FRONT': -1, 'BACK': 1, 'ABOVE (face down the page)': 1}.get(title, 1)
        # (the hair on the far side first, then the head over it: seen from the front the back hair shows behind the
        # neck and fills the space between it and the sides. John 2026-11-29: "these gaps need to be filled from the back")
        for l, c in R:
            m = ~face(l)
            if m.sum() > 2:
                far = tuple(int(0.55 * v + 0.45 * 150) for v in c)
                j = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
                for a_, b_ in zip(j[::2], j[1::2]):
                    if b_ - a_ > 2:
                        d.line([P(q) for q in l[a_:b_]], fill=far, width=1)
        pim = solid(pim, P, face, dax, dsg); d = ImageDraw.Draw(pim)
    else:
        sk = pts[face(pts)][::4]
        for q in sk:
            d.point(P(q), fill=(185, 185, 185))
    if SOLID:
        # (drawn by depth, nearest last: pieces of every line in view, sorted by how near the camera they are. Drawn line
        # by line, a line drawn later lay over one in front of it, and the back section read as over the sides when it
        # lay under them in 3D. John 2026-11-29: "this layering is wrong, green inside pink")
        segs = []
        for l, c in R:
            m = face(l)
            if m.sum() < 3:
                continue
            j = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
            for a_, b_ in zip(j[::2], j[1::2]):
                for k0 in range(a_, b_ - 1, 4):
                    pc = l[k0:min(k0 + 5, b_)]
                    if len(pc) >= 2:
                        segs.append((float(np.mean(dsg * pc[:, dax])), pc, c))
        segs.sort(key=lambda t: t[0])
        for _, pc, c in segs:
            d.line([P(q) for q in pc], fill=c, width=1)
        for l, c in R:
            if face(l[:1])[0]:
                x_, y_ = P(l[0]); d.ellipse((x_ - 1.5, y_ - 1.5, x_ + 1.5, y_ + 1.5), fill=(20, 20, 20))
    for l, c in R:
        m = face(l)
        if SOLID or m.sum() < 3 or not m[0]:
            continue
        # (from the root until it passes out of view; --solid: every stretch in view, so hair that comes round from the
        # far side shows where it arrives)
        j = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
        runs = list(zip(j[::2], j[1::2])) if SOLID else [(0, int(np.argmin(m)) if not m.all() else len(l))]
        for a_, b_ in runs:
            if b_ - a_ > 2:
                d.line([P(q) for q in l[a_:b_]], fill=c, width=1)
        if m[0]:
            x_, y_ = P(l[0]); d.ellipse((x_ - 1.5, y_ - 1.5, x_ + 1.5, y_ + 1.5), fill=(20, 20, 20))
    for l, n_ in TEST:
        m = face(l)
        j = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
        for a_, b_ in zip(j[::2], j[1::2]):
            if b_ - a_ > 1:
                if len(TEST) <= 40:
                    d.line([P(q) for q in l[a_:b_]], fill=(255, 255, 255), width=5)
                d.line([P(q) for q in l[a_:b_]], fill=(0, 0, 0) if len(TEST) <= 600 else (40, 25, 15), width=2 if len(TEST) <= 40 else 1)
        if m[0]:
            rr_ = 4 if len(TEST) <= 40 else (2.5 if len(TEST) <= 600 else 1.6)
            x_, y_ = P(l[0]); d.ellipse((x_ - rr_, y_ - rr_, x_ + rr_, y_ + rr_), fill=(220, 20, 20))
            if len(TEST) <= 40:
                d.text((x_ + 6, y_ - 12), str(n_), fill=(0, 0, 0))
    d.text((14, 10), title, fill=(0, 0, 0)); d.rectangle((0, 0, W - 1, Hh - 1), outline=(120, 120, 120))
    im.paste(pim, ((n % 2) * W, (n // 2) * Hh))
im.save(out)
