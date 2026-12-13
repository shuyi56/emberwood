"""The wavy photo field (photo_waves.field2), rendered as hair: every root's field line becomes fibres, drawn by
render.py's fibre renderer (clay and shaded turnarounds and close-ups). No groom and no solve: this is the ponytail
recipe's step 3, the field as it stands seen as hair, so its faults show before any locks are built.

    python3 tools/hair/photo_render.py HEAD.json.gz OUT_DIR [--lines 16000] [--per-root 2] [--size 750]
        [--strands 40000 [--stages layers,noise]] [--tone 7e4c34] [--photo reference.jpg] [--no-locks] [--quick] [--draft] [--crown] [--cache DIR | --no-cache]

Each line is drawn --per-root times; the copies sit a little apart across the hair (square to it, COPY_MM) and are
cut a little apart at the tip, and share the line's hairs, so the coverage on screen is the field's own hair count.
With --photo the front close-up is saved beside the reference.

Cached under --cache (default OUT/../photo-cache): the head's scalp field, the comb over the head, the body's radius
table. (The clay backdrops are not cached: 3 s each to build, 20 MB each to keep. First timing, 2026-11-28: the
field, locks and fibres take 44 s; the 18 hair renders take 610 s, 30 to 40 s each, so --quick is the saving.) Each is rebuilt only when the head file or the code and constants it depends on
change, so a change to the falls, the cut or the locks skips them. --quick draws only the front, side and back
close-ups in colour (quick.png). render.json's 'seconds' gives the time per stage.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import gzip
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF  # noqa: E402
import photo_waves as PW  # noqa: E402
import wavy_flow as WF  # noqa: E402
import render as RD  # noqa: E402

NODES = 160                 # nodes per drawn fibre, even by length
COPY_MM = 1.5               # DRAFT: a copy's offset from its line, square to it (a field line stands for a few hundred hairs)
CROWN_SIGN = 1.0            # which way the crown views tip (up toward the camera)
CUT_JIT = (0.08, 0.04)      # tips end within the last 8% of the length (falls), 4% (fringe)


def resample(p, n=NODES, keep=1.0):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1] * keep, n)
    return np.c_[[np.interp(t, s, p[:, k]) for k in range(3)]].T


def fibres(Fd, per_root=2, seed=7):
    rng = np.random.default_rng(seed)
    paths, hairs, basin = [], [], []
    for i, l in enumerate(Fd['line']):
        if len(l) < 4:
            continue
        b = int(Fd['basin'][i])
        for c in range(per_root):
            p = resample(l, keep=1 - CUT_JIT[b == 0] * rng.random())
            if c:
                t = np.gradient(p, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
                o = rng.normal(0, 1, 3); o = o - (t @ o)[:, None] * t
                o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9)
                grow = np.clip(np.arange(NODES) / 12.0, 0, 1)[:, None]          # (all copies share the root)
                p = p + o * COPY_MM * PW.MM * grow
            paths.append(p); hairs.append(Fd['hairs'][i] / per_root); basin.append(b)
    return np.array(paths), np.array(hairs), np.array(basin)


STRAND_STEP_MM = 4.0         # the guides are resampled at this step, so strands blend their guides at equal lengths along the hair
FRINGE_JOIN_MM = 80.0        # DRAFT: a fringe strand's offset across the scalp from the flow line it takes up is given up over this length
FRINGE_RISE_MM = 10.0        # DRAFT: and its offset off the scalp over this
ROOT_ARCH_MM = (6.0, 5.0, 30.0, 70.0)   # DRAFT: the root arch: this high off the scalp, reached over this length (e-fold), dying away between these
FRINGE_CLEAR = (4.0, 0.45)   # DRAFT: a bang strand ends where it comes within this many mm of the side hair, past this share of its length
FRINGE_CUT_REPORT = {}
FRONT_BACK = None   # (was (0.12, -0.2, 0.80): my reading of "section this back" as combing the front section back; John meant sectioning the back hair)
_FRONT_BACK_TRIED = (0.12, -0.2, 0.80)   # John 2026-11-29: "section this back": the front section combed back to a line heading back (tangent y over this) this far (HH) behind the root and above this height
NO_BANGS = True             # John 2026-11-29: "remove the middle bangs entirely"
FACE_FRAME_CUT_Z = (0.53, 0.05)   # John 2026-11-29: the face-framing pieces cut at the line he drew (about eye level, HH), ragged by up to this
FRINGE_KEEP = 0.5            # DRAFT: and this share of it is kept to the end, so strands that take up one line do not lie in one another
STRAND_FRIZZ_MM = (0.5, 3.0)  # DRAFT: each strand wanders off its blended course by this much at the root end and at the tip, slowly
                             # along its length (two or three swings): no two strands run parallel
STRAND_STRAY = (0.03, 9.0)   # DRAFT: this share of the strands are flyaways, wandering up to this many mm


def strands(Fd, F, n, total, seed=9, stages=(), surf=None):
    """THE HAIR STEP: n thin strands regrown from the scalp along the flow (--strands N). The flow's lines are the guides.
    Roots are spread over the scalp by its density (render.grow_children), each strand is the blend of its three nearest
    guides of its own lock, gathered toward the nearest at the tip (clumping) and cut within 10% of its guide's length;
    then the recipe's stages named in `stages` (layers: hair_layers.mid_layer; noise: noise_round.apply). Drawing the
    flow's lines themselves (fibres) gives 32,000 parallel ribbons each standing for several hairs: a thick, solid look
    (John 2026-11-29: "did you not regrow strands from the flow map")."""
    from scipy.ndimage import gaussian_filter1d
    rng = np.random.default_rng(seed)
    L = Fd['line']; B = np.asarray(Fd['basin']).astype(int)
    use = np.array([i for i, l in enumerate(L) if len(l) >= 4 and B[i] >= 0])
    step = STRAND_STEP_MM * PW.MM
    G = []
    for i in use:
        l = L[i]; s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]
        t = np.arange(0, s_[-1], step)
        G.append(np.c_[[np.interp(t, s_, l[:, k]) for k in range(3)]].T)
    S1 = max(len(g) for g in G)
    X = np.full((len(G), S1, 3), np.nan)
    for k, g in enumerate(G):
        X[k, :len(g)] = g
    # (the fringe's lines start at the front fall's roots along the part, but the fringe GROWS from the whole section in
    # front of them: each fringe guide is carried back to its own root on the scalp and joins its line over the first
    # half of its length, so a strand on the hairline finds a fringe guide beside it and not a side piece to hang from)
    for k, i in enumerate(use):                 # (so a root in the fringe's section is given to the fringe; its strand's
        if B[i] == 0 and 'root' in Fd:          # course is then taken from the flow's own line, below)
            X[k, 0] = np.asarray(Fd['root'][i])
    R = X[:, 0].copy()
    side = (R[:, 0] > 0).astype(int)
    fwd = np.array([L[i][-1, 1] < SF.CENTRE[1] - 0.1 for i in use]).astype(int)      # (the back fall's inner locks: their own)
    lock = 1 + B[use] * 4 + side * 2 + fwd * (B[use] == 3)
    if 'lock' in Fd:                                                    # (lock_fall's locks: a strand blends within its own)
        lock = lock * 1000 + np.asarray(Fd['lock'])[use].astype(int) % 1000
    paths, share = RD.grow_children(F, dict(roots=R, X=X, lock=lock), n)
    from scipy.spatial import cKDTree
    near = cKDTree(R).query(paths[:, 0])[1]
    near_b = B[use][near]
    # the fringe grows ALONG the flow from its own root (John 2026-11-29: "look at hair growth algo, why is it not growing
    # like the flow lines, for the roots"). Its flow lines start at the part and lie over the whole section in front of
    # it, so a root in that section is under a line part-way along it. The strand starts at its root, takes up the
    # line's course from the line's nearest point, and runs with it to the line's end: at the root it already points
    # with the flow. (Before, the strand was its guide's whole line carried to the root and eased back over half its
    # length: it left the scalp 57 degrees off the flow, median, gauged with tools/gauges/hair/growth_follow.py.)
    fr = np.where(near_b == 0)[0]
    if len(fr):
        # (NO_BANGS, John 2026-11-29: "remove the middle bangs entirely": the fringe's section is combed into the side hair.
        # Its roots take up the face frame's and the front fall's lines from where they pass nearest, so the hairline in
        # front of the part stays covered and the hair there sweeps to the sides from the part.)
        fl = [k for k, i in enumerate(use) if (B[i] in ((1, 2, 3) if FRONT_BACK else (1, 2)) if NO_BANGS else B[i] == 0)]
        fb = np.array([B[use[k]] for k in fl])
        Lp = [np.asarray(L[use[k]], float) for k in fl]
        Lr = []
        for l in Lp:                                                     # (resampled at the strands' step)
            s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))]
            t = np.arange(0, s_[-1], step)
            Lr.append(np.c_[[np.interp(t, s_, l[:, k]) for k in range(3)]].T)
        pts_ = np.vstack(Lr); lid = np.concatenate([np.full(len(l), a) for a, l in enumerate(Lr)])
        lix = np.concatenate([np.arange(len(l)) for l in Lr])
        sx = np.sign(pts_[:, 0])
        tr = {sd: (np.where(sx * sd >= 0)[0], cKDTree(pts_[sx * sd >= 0])) for sd in (1.0, -1.0)}
        join = np.arange(S1) * STRAND_STEP_MM
        # (across the scalp a strand keeps beside the line it takes up, closing slowly: closed over 25 mm, a root 8 mm to
        # the side of its line jogged sideways at the root. Off the scalp it rises to the line at once.)
        ease = FRINGE_KEEP + (1 - FRINGE_KEEP) * (1 - SF.sm(0.0, FRINGE_JOIN_MM, join))
        ease_n = 1 - SF.sm(0.0, FRINGE_RISE_MM, join)
        # the root arch (John 2026-11-29: "make sure they have the rising arch shape from the roots"): a hair stands out of
        # its follicle and bends over under the hair above it. The falls' strands do (they leave the scalp at 60 to 70
        # degrees and stand 8 mm off it 10 mm along); the fringe's lay along the skin (9 to 16 degrees, 1 to 3 mm). Each
        # fringe strand is lifted to at least this arch over its first stretch, and the arch dies away where the fringe
        # comes down the forehead.
        arch = ROOT_ARCH_MM[0] * (1 - np.exp(-join / ROOT_ARCH_MM[1])) * (1 - SF.sm(ROOT_ARCH_MM[2], ROOT_ARCH_MM[3], join))
        dj = []
        if FRONT_BACK and surf is not None:
            # the front section combed back (John 2026-11-29: "section this back", on the drawing of the bangs' section): a
            # strand from the section runs back over the top of the head, on the scalp under the root arch, to a line that
            # is heading back at least FRONT_BACK[0] behind its root, and goes on with that line down the back
            tg = np.vstack([np.gradient(l, axis=0) for l in Lr]); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-12)
            okq = (tg[:, 1] > FRONT_BACK[1]) & (pts_[:, 2] > FRONT_BACK[2])
            Cc = np.array(SF.CENTRE)
            for c in fr:
                r = paths[c, 0].copy()
                cand = np.where(okq & (pts_[:, 1] > r[1] + FRONT_BACK[0]) & (np.sign(pts_[:, 0]) * np.sign(r[0] + 1e-9) >= 0))[0]
                if not len(cand):
                    continue
                j = cand[np.argmin(np.linalg.norm(pts_[cand] - r, axis=1))]
                q = pts_[j]; near_b[c] = fb[lid[j]]
                ur = (r - Cc) / np.linalg.norm(r - Cc); uq = (q - Cc) / np.linalg.norm(q - Cc)
                lq = np.linalg.norm(q - Cc) - surf.radius(uq[None])[0]
                ang = np.arccos(np.clip(ur @ uq, -1, 1)); arc = ang * np.linalg.norm(q - Cc)
                m_ = max(int(arc / step), 2); t = np.linspace(0, 1, m_ + 1)[:-1]
                U = ur[None] * (1 - t)[:, None] + uq[None] * t[:, None]; U /= np.linalg.norm(U, axis=1, keepdims=True)
                sm_ = t * arc / PW.MM
                lift = ROOT_ARCH_MM[0] * PW.MM * (1 - np.exp(-sm_ / ROOT_ARCH_MM[1]))
                lift = lift + (lq - lift) * SF.sm(0.6, 1.0, t)
                head_ = Cc + U * (surf.radius(U) + lift)[:, None]
                p_ = np.vstack([head_, Lr[lid[j]][lix[j]:]])[:S1]
                p_[0] = r
                paths[c] = np.nan; paths[c, :len(p_)] = p_
                dj.append(float(arc))
            fr = np.array([], int)
        for c in fr:
            r = paths[c, 0].copy()
            ii, T_ = tr[1.0 if r[0] >= 0 else -1.0]
            # (the nearest point of a line that still has most of a fringe's length to run is not wanted for a root
            # at the hairline's edge beside a line's end: of the four nearest, take the one earliest along its line)
            dd, jj = T_.query(r, k=4)
            j = ii[jj[np.argmin(dd + 0.15 * lix[ii[jj]] * step)]]
            dj.append(float(dd.min()))
            if NO_BANGS:
                near_b[c] = fb[lid[j]]
            l = Lr[lid[j]][lix[j]:]
            n_ = min(len(l), S1)
            paths[c] = np.nan
            if n_ >= 3:
                nr = r - np.array(SF.CENTRE); nr /= max(np.linalg.norm(nr), 1e-12)
                off = r - l[0]; on = (off @ nr) * nr
                p_ = l[:n_] + (off - on)[None] * ease[:n_, None] + on[None] * ease_n[:n_, None]
                if surf is not None:
                    u = p_ - np.array(SF.CENTRE); rr = np.linalg.norm(u, axis=1, keepdims=True); u = u / np.maximum(rr, 1e-12)
                    lift = rr[:, 0] - surf.radius(u)
                    p_ = p_ + u * np.maximum(arch[:n_] * PW.MM - lift, 0.0)[:, None]
                    p_[0] = r
                paths[c, :n_] = p_
        # the bangs stop short of the side hair (John 2026-11-29: "cut off the bangs so they don't merge with the sides").
        # A bang strand is cut at the first node, past FRINGE_CLEAR[1] of its length, that comes within FRINGE_CLEAR[0] of
        # the side hair (face frame and front fall, below the head's top), and its last FRINGE_CLEAR[2] is drawn in to a
        # soft point cut so the ends do not stop in a hard line.
        FRINGE_CUT_REPORT['root_to_line_mm'] = [round(float(v), 1) for v in np.percentile(np.array(dj) / PW.MM, [50, 95])] if dj else None
        side_ = np.where((near_b == 1) | (near_b == 2))[0]
        if len(side_) and not NO_BANGS:
            Q = paths[side_].reshape(-1, 3); Q = Q[~np.isnan(Q[:, 0]) & (Q[:, 2] < 0.80)]
            Ts = cKDTree(Q)
            cut_ = 0
            for c in fr:
                ok = np.where(~np.isnan(paths[c, :, 0]))[0]
                if len(ok) < 6:
                    continue
                d_, _ = Ts.query(paths[c, ok])
                start = int(FRINGE_CLEAR[1] * len(ok))
                hit = np.where(d_[start:] < FRINGE_CLEAR[0] * PW.MM)[0]
                if len(hit):
                    e = ok[start + hit[0]]
                    paths[c, e:] = np.nan
                    cut_ += 1
            FRINGE_CUT_REPORT['cut'] = '%d of %d' % (cut_, len(fr))
    # the face-framing pieces end at the line John drew (2026-11-29, on the front view: across the temples at about eye
    # level, "cut off the fringes"): every face-frame strand ends at FACE_FRAME_CUT_Z, point cut (ragged by up to
    # FACE_FRAME_CUT_Z[1]) so the ends taper and do not stop in one line
    if FACE_FRAME_CUT_Z is not None:
        ff = np.where(near_b == 1)[0]
        rng_c = np.random.default_rng(seed + 7)
        zc = FACE_FRAME_CUT_Z[0] - FACE_FRAME_CUT_Z[1] * rng_c.random(len(ff)) ** 2
        for c, z_ in zip(ff, zc):
            ok = np.where(~np.isnan(paths[c, :, 0]))[0]
            below = ok[(paths[c, ok, 2] < z_) & (ok > 3)]
            if len(below):
                paths[c, below[0]:] = np.nan
        FRINGE_CUT_REPORT['face_frame_cut'] = int(len(ff))
    # the recipe's hair stages (docs/hair/ponytail-recipe.md, step 5), each a tool of its own, in a stylist's order;
    # --stages names the ones to run, so each can be seen for what it adds
    rep = {}
    if 'layers' in stages:                                               # (coverage, mid, top: 40% gathered into clumps)
        import hair_layers as HL
        paths, tier, rep['layers'] = HL.mid_layer(paths)
    if 'noise' in stages:                                                # (lock noise, strand noise, a few flyaways)
        import noise_round as NR
        paths, rep['noise'] = NR.apply(paths, surf=None, seed=11)
    print('strands %s' % dict(n=int(n), stages=list(stages), fringe=FRINGE_CUT_REPORT, **rep))
    return paths, share * total, near_b


def _md5(path):
    import hashlib
    return hashlib.md5(open(path, 'rb').read()).hexdigest()[:12]


def main():
    import time
    from PIL import Image
    a = sys.argv[1:]
    head, out = a[0], a[1]
    opt = lambda k, d: type(d)(a[a.index(k) + 1]) if k in a else d
    n, per, size = opt('--lines', 16000), opt('--per-root', 2), opt('--size', 750)
    if '--draft' in a:                                                    # (a look, not a picture: half the fibres, smaller)
        per, size = 1, 560
    cache = None if '--no-cache' in a else opt('--cache', os.path.join(os.path.dirname(os.path.abspath(out)), 'photo-cache'))
    quick = '--quick' in a
    os.makedirs(out, exist_ok=True)
    T = [time.time()]; times = {}

    def lap(name):
        T.append(time.time()); times[name] = round(T[-1] - T[-2], 1)
    if '--tone' in a:
        h = a[a.index('--tone') + 1].lstrip('#')
        RD.FILL_SRGB = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    hk = _md5(head)
    src = lambda m: _md5(m.__file__)
    pts = SF.load_head(head)
    surf, F = PW._cached(cache, 'head', (hk, src(SF)), lambda: (lambda sf: (sf, SF.build(sf)))(SF.Surface(pts)))
    body = MQ.body_table()
    coll, depth = WF.colliders(surf, body)
    lap('head')
    nstr = opt('--strands', 0)

    def hair():
        Fd = PW.field2(F, surf, depth, n, cache=cache, head_key=hk)
        return PW.lock_fall(Fd) if '--no-locks' not in a else (Fd, None)
    # the finished hair, cached as one stage (John 2026-11-30: "why does a render take so long if you are just shading
    # over"): a change to the shading only must not re-run the field's assembly, the locks or the fibres. Keyed on the
    # head, the counts, every setting in the loaded tools modules (as set in this process) and the code of every solver
    # file under tools/ (those imported later, inside the solves, too), less the shading's own render.py
    tools = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mods = sorted((m.__name__, m) for m in list(sys.modules.values())
                  if os.path.abspath(getattr(m, '__file__', None) or '/').startswith(tools) and m is not RD)
    import re
    knobs = re.sub(r' at 0x[0-9a-f]+', '', repr([(nm, sorted((k, repr(v)) for k, v in vars(m).items() if k.isupper()))
                                                 for nm, m in mods]))      # (a function's repr carries its address)
    import glob
    code = [(os.path.relpath(f, tools), PW._src_key(open(f).read())) for f in sorted(glob.glob(tools + '/**/*.py', recursive=True))
            if os.path.abspath(f) != os.path.abspath(RD.__file__)]
    hkey = (hk, n, per, nstr, '--no-locks' in a, opt('--stages', ''), knobs, code)
    Fd, lrep = PW._cached(cache, 'hair', hkey, hair, keep=4)
    lap('field')
    lap('locks')
    paths, hairs, basin = strands(Fd, F, nstr, total=float(np.sum(Fd['hairs'])), stages=tuple(opt('--stages', '').split(',')), surf=surf) if nstr else fibres(Fd, per)
    lap('fibres')
    RD.HEAD_CLOUD = pts
    RD.SCALP_F = F
    RD.TOP_LAYER = np.asarray(basin) == 0                               # (the bangs: they lie over the side hair)

    def backdrop(cv, key, mode):
        # (not cached: it builds in 3 s and is 20 MB a view; the time is in the hair, see render.json 'seconds')
        return RD.clay_backdrop(cv, surf, body, mode)
    rep = dict(locks=lrep, lines=n, fibres=len(paths), hairs=round(float(hairs.sum())), per_root=per, gauges=Fd['gauges'])
    if not quick:
        for mode in ('clay', 'full'):
            row = []
            for az in (0, 45, 90, 135, 180):
                cv = RD.Canvas(size, az)
                bg, zb = backdrop(cv, ('turn', az), mode)
                row.append((RD.to_srgb(RD.render_hair(cv, paths, mode, bg, zb, hairs)) * 255).astype(np.uint8))
            Image.fromarray(np.concatenate(row, 1)).save(os.path.join(out, 'turn-%s.png' % mode))
        lap('turnarounds')
    BOX = (-0.8, 0.8, -0.95, 1.15)                                         # (one box for all: the strip needs equal heights)
    views = (('closeup-front', 0, BOX), ('closeup-side', 90, BOX), ('closeup-34', 40, BOX), ('closeup-back', 180, BOX))
    full = {}
    for name, az, box in views:
        if quick and name == 'closeup-34':
            continue
        imgs = []
        for mode in (('full',) if quick else ('clay', 'full')):
            cv = RD.Canvas(size, az, box)
            bg, zb = backdrop(cv, (az, box), mode)
            imgs.append((RD.to_srgb(RD.render_hair(cv, paths, mode, bg, zb, hairs)) * 255).astype(np.uint8))
        full[name] = imgs[-1]
        if quick:
            Image.fromarray(imgs[-1]).save(os.path.join(out, name + '.png'))
        if not quick:
            Image.fromarray(np.concatenate(imgs, 1)).save(os.path.join(out, name + '.png'))
    if quick:                                                             # (front, side and back in one strip)
        Image.fromarray(np.concatenate([full[k] for k in ('closeup-front', 'closeup-side', 'closeup-back')], 1)).save(
            os.path.join(out, 'quick.png'))
    if '--crown' in a:
        # (the crown from above, in clay and colour: ridges and seams between sections do not show from the front)
        import math
        row = []
        for az, el in ((0, 60), (40, 45)):
            for mode in ('clay', 'full'):
                cv = RD.Canvas(size, az, (-0.75, 0.75, -0.75, 0.75))
                e = math.radians(el); up, fw = cv.up.copy(), cv.fwd.copy()
                cv.up = up * math.cos(e) + fw * math.sin(e) * CROWN_SIGN; cv.fwd = fw * math.cos(e) - up * math.sin(e) * CROWN_SIGN
                c0 = np.array([0.0, 0.06, 0.95]); o = (c0 @ cv.right, c0 @ cv.up)      # (centred on the top of the head)
                cv.box = (o[0] - 0.75, o[0] + 0.75, o[1] - 0.75, o[1] + 0.75)
                bg, zb = backdrop(cv, ('crown', az, el), mode)
                row.append((RD.to_srgb(RD.render_hair(cv, paths, mode, bg, zb, hairs)) * 255).astype(np.uint8))
        Image.fromarray(np.concatenate(row, 1)).save(os.path.join(out, 'crown.png'))
        lap('crown')
    if '--photo' in a:
        fr = full['closeup-front']
        ph = Image.open(a[a.index('--photo') + 1]).convert('RGB')
        ph = ph.resize((int(ph.width * fr.shape[0] / ph.height), fr.shape[0]))
        Image.fromarray(np.concatenate([np.asarray(ph), fr], 1)).save(os.path.join(out, 'beside-photo.png'))
    lap('closeups')
    rep['seconds'] = dict(times, total=round(T[-1] - T[0], 1))
    json.dump(rep, open(os.path.join(out, 'render.json'), 'w'), indent=1, default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != 'gauges'}))


if __name__ == '__main__':
    main()
