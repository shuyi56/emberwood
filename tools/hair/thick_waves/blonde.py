"""The lived-in blonde on the thick-waves groom, with highlights painted along the waves (the swatch stage).

    python3 tools/hair/thick_waves/blonde.py GROOM.npz SECTIONS.npy OUT [--cache DIR] [--no-crest]

GROOM.npz is render.py's groom (roots, X (locks, nodes, 3) in HH, lock: 0 back, 1/2 the sides by the face, 3 top; clump: the
1 in section). SECTIONS.npy is the settle's section id per lock (barrel_set.py). Writes OUT/swatches.png (hair_blonde's
ladder, gloss, root-to-tip strips and the colour-map check), OUT/locks.png (real locks from the back, before and after
the crest paint, colour and grayscale, and the placement map), OUT/colour.npz (per lock node: fill colour and sigma_a,
for the render) and OUT/report.json.

The recipe is hair_blonde.py's (docs/hair/blonde-dye.md): level 3 lifted to L9 mid-lengths and L10 ends, a 6N shadow root
melted 51-76 mm, golden L7 lowlights, a violet-neutral gloss solved to the photo's hue 68 and chroma 17, filled two levels
before going darker. What this script adds is the placement for waves:

1. Highlights follow the flow field. Pieces and lowlights are chosen per 1 in section (the barrel set's section, every
   lock in it), so a highlight is a ribbon that runs root to tip along the section's locks, as a colourist takes a
   vertical section and strokes the lightener down it (Wella, "How to do balayage for curly hair": vertical sections,
   lightener stroked downward, away from the root). Chosen per lock (hair_blonde's default for the creator's strands),
   they would read as salt and pepper across the lock's 72 hairs.
2. Highlights sit on the outer arc of each wave. Colourists paint curly and wavy hair dry, in its own pattern, "onto the
   outside of each curl ... where light would hit, with minimal overlap onto the inner curl", working curl by curl
   (Ilonar Style, highlights on curly hair; Pintura: colour "where the light falls" without stretching the curl,
   therighthairstyles.com), the "outer arc ... so light hits their high points" (Hera Beauty, curve mapping). Each lock
   node's offset from the lock's own centreline (a running mean over one wavelength, 103 mm) is projected on the outward
   normal of the hair mass: + is the outer arc, - the inner arc, tucked under. The inner arc keeps CREST_GAP levels less
   lift than the painted outer arc: balayage is placed about two shades brighter than its base (Wella). So the light
   and the shade of the colour run in step with the waves, as they do on a painted head.
3. The ends are painted through: Pintura is applied heaviest at the tips and worked upward (therighthairstyles.com), so
   the crest modulation hands over to full paint over the last END_PAINT of the length.

Stages cached on disk (stage_cache): pigment fit, tables, lock info, crest field, recipe. A placement change re-runs only
the recipe.
"""
import argparse, json, os, sys, time
import numpy as np
from scipy.ndimage import uniform_filter1d
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import scalp_field as SF, stage_cache as SC, hair_blonde as HB   # noqa: E402

NATURAL_TONE = '#28261e'  # MEASURED: dark brown virgin hair, CIELAB L* 15.15, a* -0.48, b* 5.39 (Braz. J. Pharm. Sci. 2018, 54(1):e17218,
                          # table III, VH): hue 95, chroma 5.4. The Warden's creator tone #36251c (hair_blonde.TONE) is L* 16.5, a* 6.6,
                          # b* 9.2, hue 54, chroma 11: twice the chroma and 41 degrees redder, and the fit carried it into the shadow
                          # root and every lift (John 2026-12-19 "reddish brown at the part, real brown is not that red")
LAMBDA_MM = 103.0       # MEASURED (round 16 settle, gauges.py): the back's wavelength; the crest field's window
CREST_GAP = 1.0         # Round 17 had 2.0, after balayage's "about two shades brighter than its base" (Wella). At level 7 the inner arc
                        # showed its orange underlying pigment as copper bands (rejection 784), so one level, keeping it golden (L8)
CREST_ON = 'pieces'     # which sections are painted along their arcs: 'pieces' (the highlight ribbons) or 'all'. Round 17 painted
                        # all, and because the crests run level round the head (barrel_set RHYTHM) the inner arcs lined up into
                        # horizontal bands; on the ribbons only, the paint runs down each ribbon with the flow
CREST_SOFT = (-0.5, 0.5)     # STYLE: the paint's edge across the section, in units of its spread (a brush, not a line)
SECTION_MM = 25.0       # SOURCED: the 1 in section wound on the barrel at once (barrel_set.py, Dyson)
WAVE_AMP_MM = 5.8       # MEASURED (round 16): the back's mid half-amplitude
END_PAINT = 0.15        # STYLE: the last share of the length painted through (Pintura: heaviest at the tips)
PIECE_SHARE = 0.35      # STYLE: the share of 1 in sections taken as balayage ribbons (hair_blonde's pieces are the creator's)
LOW_SHARE = 0.15        # hair_blonde.LOW_SHARE: the share of sections woven back with the golden lowlight
LOW_SHARE_UNDER = 0.35  # hair_blonde.LOW_SHARE_UNDER, for sections in the under layer
UNDER_SHARE = 0.35      # hair_blonde.strand_info: the under layer is the 35% of strands lowest in ambient light; here the
                        # 35% of locks nearest the head's axis in their slice round the head


def lock_info(X, lock, sec):
    """hair_blonde.strand_info's dict from the groom's locks (all locks have the same node count)."""
    nL, nN, _ = X.shape
    seg = np.linalg.norm(np.diff(X, axis=1), axis=2) / SF.MM
    arc = np.concatenate([np.zeros((nL, 1)), np.cumsum(seg, 1)], 1)
    t = arc / arc[:, -1:]
    th = np.degrees(SF.theta(X[:, 0]))
    mid = X[:, nN // 2]
    rad = np.hypot(mid[:, 0] - SF.AXIS[0], mid[:, 1] - SF.AXIS[1])
    sl = np.floor((th + 180) / 20).astype(int)                  # (20 degree slices round the head)
    under = np.zeros(nL, bool)
    for k in np.unique(sl):
        m = sl == k
        under[m] = rad[m] < np.percentile(rad[m], 100 * UNDER_SHARE)
    frame = np.isin(lock, (1, 2)) & (np.abs(th) < HB.FRAME_DEG)
    g = np.random.default_rng(11)
    us = np.unique(sec); pick = dict(zip(us, g.random(len(us)))); low_pick = dict(zip(us, g.random(len(us))))
    ps = np.array([pick[s] for s in sec]); ls = np.array([low_pick[s] for s in sec])
    piece = (ps < PIECE_SHARE) & ~frame
    lowpiece = (ls < np.where(under, LOW_SHARE_UNDER, LOW_SHARE)) & ~piece & ~frame
    return dict(sid=np.repeat(np.arange(nL), nN), arc=arc.ravel(), t=t.ravel(), th=th, frame=frame, under=under,
                piece=piece, lowpiece=lowpiece, inner=np.zeros(nL, bool), n=nL)


def crest_field(X, roots):
    """Per node: which side of its 1 in section's bend a lock lies on (+ the convex, outer arc; - the inner arc).

    A section of hair waves as one ribbon (every hair in it took the same barrel). At each bend its hairs on the convex
    side run the outer arc, those on the concave side the inner arc. Each lock's section is the locks rooted within half
    an inch of it (SECTION_MM / 2); the section's centreline is their mean, node by node; its bend direction k is the
    centreline's curvature (toward the centre of the bend). The lock's offset from the centreline along -k, over the
    section's spread, is the crest coordinate c. This holds for a wave in the plane of the hair sheet (the back's, out of
    plane only 1 mm) as for one that bulges out of it: the outer arc is the convex side either way."""
    from scipy.spatial import cKDTree
    seg = np.linalg.norm(np.diff(X, axis=1), axis=2).mean() / SF.MM
    nb = cKDTree(roots).query_ball_point(roots, 0.5 * SECTION_MM * SF.MM)
    C = np.stack([X[ix].mean(0) for ix in nb])
    C = uniform_filter1d(C, max(3, int(round(LAMBDA_MM / 6 / seg))), axis=1, mode='nearest')
    d1 = np.gradient(C, axis=1); sp = np.linalg.norm(d1, axis=2, keepdims=True); Tn = d1 / sp
    K = np.gradient(Tn, axis=1) / sp                                 # (curvature vector, per HH)
    kap = np.linalg.norm(K, axis=2) * SF.MM                         # per mm
    kh = K / np.maximum(np.linalg.norm(K, axis=2, keepdims=True), 1e-12)
    O = X - C
    O -= (O * Tn).sum(2, keepdims=True) * Tn
    spread = np.sqrt(np.stack([(np.linalg.norm(O[ix], axis=2) ** 2).mean(0) for ix in nb])) + 0.5 * SF.MM
    c = -(O * kh).sum(2) / spread
    kw = WAVE_AMP_MM * (2 * np.pi / LAMBDA_MM) ** 2                  # (a sine wave's peak curvature)
    live = SF.sm(0.25, 0.5, kap / kw)                              # (no bend, no outer arc: straight runs keep the base)
    return dict(c=c, kap=kap, live=live, spread=spread / SF.MM)


def crest_add(cf, t, on=None, gap=None):
    """Levels added per node: 0 on the painted outer arc, -gap on the inner arc, painted through at the ends; on (per lock,
    optional): only these locks are painted along their arcs, the rest keep their even lift."""
    gap = CREST_GAP if gap is None else gap
    w = SF.sm(*CREST_SOFT, cf['c'])
    if on is not None:
        w = np.where(on[:, None], w, 1.0)
    w = 1 - cf['live'] * (1 - w)
    w = np.maximum(w, SF.sm(1 - END_PAINT, 1.0, t))
    return -gap * (1 - w), w


def banding(X, col, lo=0.35, hi=0.95, bins=60):
    """Horizontal banding of the colour: the lightness of every node binned by height across the whole head, its row-mean
    profile in the wave zone detrended over 3 bins; the std of that profile in L* (0: no level bands)."""
    from scipy.ndimage import uniform_filter1d as uf
    L = HB.lab(col)[:, 0].reshape(X.shape[:2]); z = X[..., 2]
    nN = X.shape[1]; sl = slice(int(lo * nN), int(hi * nN))
    zz, LL = z[:, sl].ravel(), L[:, sl].ravel()
    e = np.linspace(zz.min(), zz.max(), bins + 1); k = np.clip(np.digitize(zz, e) - 1, 0, bins - 1)
    prof = np.bincount(k, LL, bins) / np.maximum(np.bincount(k, None, bins), 1)
    return round(float(np.std(prof - uf(prof, 9, mode='nearest'))), 2)


def lock_sheet(X, cols, titles, path, maps=None):
    """Real locks from the back (camera behind, +y), drawn far to near, each panel one colouring; grayscale under each."""
    from PIL import Image, ImageDraw
    th = np.degrees(SF.theta(X[:, 0]))
    sel = np.where(np.abs(np.abs(th) - 180) < 14)[0]              # (the back's middle)
    sel = sel[np.argsort(X[sel, 0, 0])][::3]                      # (every third lock across, so each one reads)
    zt = X[sel, int(0.35 * X.shape[1]), 2].mean()                 # (the wave zone: the lower 65% of the length)
    x0, x1 = -0.12, 0.12; z0, z1 = X[sel, :, 2].min() - 0.01, zt
    pw = 420; sc = pw / (x1 - x0); ph = int((z1 - z0) * sc)
    panels = list(cols) + (list(maps) if maps else [])
    im = Image.new('RGB', (pw * len(panels) + 10 * (len(panels) - 1), 2 * ph + 60), (37, 42, 40)); d = ImageDraw.Draw(im)
    # the strands' shading: the node's facing toward the camera (outward normal on +y), so the form reads in each panel
    order = sel[np.argsort(X[sel, X.shape[1] // 2, 1])]
    for p, C in enumerate(panels):
        ox = p * (pw + 10)
        d.text((ox + 4, 4), titles[p], fill=(230, 230, 230))
        for k in order:
            Q = X[k]; px = ox + (Q[:, 0] - x0) * sc; py = 20 + (z1 - Q[:, 2]) * sc
            T = np.gradient(Q, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
            lit = 0.72 + 0.28 * np.clip(-T[:, 0] * 0.3 + T[:, 2] * 0.0 + 0.5, 0, 1)
            for j in range(len(Q) - 1):
                if not (ox <= px[j] < ox + pw) or Q[j, 2] > z1:
                    continue
                c = np.asarray(C[k, j])
                rgb = c if c.max() > 1.5 else HB.l2s(np.clip(c * lit[j], 0, 1))
                rgb = tuple(int(u) for u in np.clip(rgb, 0, 255))
                d.line([px[j], py[j], px[j + 1], py[j + 1]], fill=rgb, width=5)
                if p < len(cols):
                    gy = int(np.clip(HB.lab(np.clip(c * lit[j], 0, 1))[0] * 2.55, 0, 255))
                    d.line([px[j], ph + 40 + py[j], px[j + 1], ph + 40 + py[j + 1]], fill=(gy, gy, gy), width=5)
    im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('groom'); ap.add_argument('sections'); ap.add_argument('out')
    ap.add_argument('--cache', default=None); ap.add_argument('--no-crest', action='store_true')
    ap.add_argument('--tone', default='creator')   # the natural level 3 the lift starts from: 'creator' (hair_blonde.TONE, the Warden's
    # creator tone; a character's hair colour comes from the Face Creator, CLAUDE.md) or a hex such as NATURAL_TONE. EXPERIMENTAL:
    # with NATURAL_TONE the pigment fit fails (3.8 s, the chart's lift ladder out of reach: mid-lengths L* 48 for level 9), so the
    # lift model needs refitting before a measured base can be used
    ap.add_argument('--sweep', action='store_true')   # the banding for each arc share and level gap
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'stages')
    if a.tone != 'creator':
        HB.TONE = a.tone
    G = np.load(a.groom); X = G['X']; lock = G['lock']; sec = np.load(a.sections)
    if len(sec) != len(X):
        sec = G['clump']
    import inspect
    hcode = SC.file_key(HB.__file__); code = SC.file_key(os.path.abspath(__file__))
    pkey = [SC.src_key(inspect.getsource(f)) for f in (HB.fit_pigment, HB.Pigment, HB.albedo, HB.D, HB.lab, HB.hexlin)]
    par, _ = SC.cached(cache, 'pigment', (pkey, HB.BLEACH_LAB, HB.TONE, HB.L10_STAR, HB.BETA_N, list(HB.EU), list(HB.PH), sorted(HB.UP_HUE.items())), lambda: HB.fit_pigment(HB.TONE), keep=4)
    P = HB.Pigment(par, HB.TONE)     # (the tone passed: Pigment's default is the creator tone, bound when hair_blonde loads)
    T = SC.cached(cache, 'tables', (hcode, list(np.round(par, 6)), HB.TONE), lambda: HB.Tables(P), keep=4); T.P = P
    gk = SC.arr_key(X[:, ::4], lock, sec)
    info = SC.cached(cache, 'locks', (gk, code), lambda: lock_info(X, lock, sec), keep=4)
    cf = SC.cached(cache, 'crest', (gk, code), lambda: crest_field(X, G['roots']), keep=4)
    HB.LOW_SHARE = 0.0; HB.LOW_SHARE_UNDER = 0.0                 # (the lowlights are chosen per section in lock_info)
    tt = info['t'].reshape(X.shape[:2])
    add, w = crest_add(cf, tt, info['piece'] if CREST_ON == 'pieces' else None)
    # the foil's edge (hair_blonde.DROP_MM off the scalp) is a line, covered by the shadow root's smudge. Sampled at this groom's
    # 3.4 mm nodes, hair_blonde's 3-6 mm ramp put one node at a first dose of lightener, its L4 red underlying pigment (L* 23,
    # chroma 34, hue 34), and the render spread it over the first 7 mm round the part as a rust band ("hot roots", the
    # fault a shadow root is there to hide). Inside 2 DROP_MM the hair stays the natural level the root formula sits on.
    add = np.where(info['arc'].reshape(add.shape) < 2 * HB.DROP_MM, -10.0, add)
    plain = SC.cached(cache, 'recipe', (gk, code, hcode, list(np.round(par, 6)), None), lambda: HB.recipe(info, T), keep=4)
    crest = SC.cached(cache, 'recipe', (gk, code, hcode, list(np.round(par, 6)), 'crest', CREST_ON, CREST_GAP), lambda: HB.recipe(info, T, lv_add=add.ravel()), keep=4)
    col, por, rep, sig = plain if a.no_crest else crest
    sweep = {}
    if a.sweep:
        sweep['none'] = banding(X, plain[0])
        for on in ('all', 'pieces'):
            for gp in (2.0, 1.5, 1.0, 0.5):
                ad, _ = crest_add(cf, tt, info['piece'] if on == 'pieces' else None, gp)
                sweep['%s gap %.1f' % (on, gp)] = banding(X, HB.recipe(info, T, lv_add=ad.ravel())[0])
    sh = X.shape[:2] + (3,)
    np.savez_compressed(os.path.join(a.out, 'colour.npz'), fill=col.reshape(sh).astype(np.float32), sigma=sig.reshape(sh).astype(np.float32),
                        crest_w=w.astype(np.float32))
    # swatches: hair_blonde's sheet with this groom's strips and the colour-map check
    nN = X.shape[1]
    def strip(mask, C):
        ii = np.where(mask)[0]; k = ii[np.argmax(np.linalg.norm(X[ii, -1] - X[ii, 0], axis=1))]
        return C[k * nN:(k + 1) * nN]
    plain_c = plain[0]
    kinds = [('highlight ribbon, crest-painted', info['piece'] & ~info['under'], col), ('highlight ribbon, unpainted', info['piece'] & ~info['under'], plain_c),
             ('base section, crest-painted', ~info['piece'] & ~info['lowpiece'] & ~info['under'], col), ('lowlight section', info['lowpiece'], col),
             ('under layer', info['under'] & ~info['piece'], col), ('side by the face', info['frame'], col)]
    strips = [(nm, strip(m, C)) for nm, m, C in kinds if m.any()]
    sel = lambda m: col[m].mean(0)
    t, s = info['t'], info['arc']
    hair = {'root (0-15 mm)': sel(s < 15), 'mid-length': sel((t > 0.4) & (t < 0.6)), 'ends': sel(t > 0.9),
            'inner arc (mid)': sel((w.ravel() < 0.05) & (t > 0.4) & (t < 0.85)), 'outer arc (mid)': sel((w.ravel() > 0.95) & (t > 0.4) & (t < 0.85))}
    check = HB.colour_check(hair)
    HB.swatches(P, T, strips, check, os.path.join(a.out, 'swatches.png'))
    # the locks themselves: placement map, unpainted, crest-painted
    pal = np.array([[60, 110, 220], [240, 200, 60]], float)       # (design pass: inner arc blue, painted arc yellow)
    pmap = (pal[0] + (pal[1] - pal[0]) * w[..., None])
    lock_sheet(X, [plain_c.reshape(sh), col.reshape(sh)], ['before: recipe, no crest paint', 'after: painted on the outer arc',
               'placement: yellow painted, blue inner arc'], os.path.join(a.out, 'locks.png'), maps=[pmap])
    Lw = lambda C, m: round(float(HB.lab(C[m]).mean(0)[0]), 1)
    mid = (t > 0.4) & (t < 0.85)
    out = dict(report=rep, banding=banding(X, col), sweep=sweep, crest_on=CREST_ON, gap=CREST_GAP, check=check, flags=[c for c in check if not c['ok']],
               crest=dict(painted_share_mid=round(float((w.ravel()[mid] > 0.5).mean()), 3),
                          L_outer_arc=Lw(col, mid & (w.ravel() > 0.95)), L_inner_arc=Lw(col, mid & (w.ravel() < 0.05)),
                          L_mid_before=Lw(plain_c, mid), L_mid_after=Lw(col, mid),
                          live_mid=round(float(cf['live'][:, 60:150].mean()), 3)),
               shares=dict(pieces=int(info['piece'].sum()), lowlights=int(info['lowpiece'].sum()), under=int(info['under'].sum()),
                           frame=int(info['frame'].sum()), locks=int(info['n'])),
               stages=SC.report())
    json.dump(out, open(os.path.join(a.out, 'report.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
