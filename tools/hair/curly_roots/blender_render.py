"""Blender clay render of a curly-roots study groom (curtain.py's fibres.npz, or any lines file of the same shape) on
the creator head and mannequin the curtain-bangs threads use (blender/hair/curtain/build.py: its scene, lights and
orthographic cameras). Cycles, no denoise (the denoiser fuses sub-pixel hairs into ribbons).

    python3 tools/hair/curly_roots/blender_render.py FIBRES.npz [FIBRES.npz ...] --out OUT
    python3 tools/hair/curly_roots/blender_render.py --prep HEAD FIBRES.npz CHILDREN.npz [N] [LOCK_CLUMP]   (scalp-rooted children)
    [--labels 'a;b'] [--views front,front34L,sideL,back,top]
            [--size 640] [--samples 16] [--children 40]

FIBRES.npz: paths (lines, nodes, 3) in HH, nan-padded past each line's end, and hairs (real hairs per line).
Each line is drawn as CHILDREN fibres spread across it and gathered toward it at the tip:
  - spread: Gaussian, sigma SPREAD_MM square to the line. The full solve's lines stand for patches of scalp about
    7.5 mm across (1066 lines over about 60,000 mm^2 of scalp), so sigma is a third of that (DRAFT).
  - grown in from nothing over the first 10 mm, so the roots stay on the scalp (groom_full_render.py's rule).
  - clump: children gather to CLUMP of the way to their line at the tip (render.py CLUMP, the creator's clump
    profile, hair-building-guide.md "Drape" 5).
  - width: the drawn children carry the line's real hairs, so the radius is 40 um (an 80 um hair, Robbins ch. 1)
    times the hairs each child stands for (coverage is count times width): the coverage comes from the hair count, not a slider.
Stages: the children (cached npz, keyed on the lines and these settings) and each view's image (keyed on the children,
the view, size, samples and this file), so a new view or size rebuilds nothing else.
"""
import hashlib, json, math, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'blender', 'hair', 'curtain'))
import build as CB
M = 0.219                                   # metres per HH
MM = 1 / 219.0
BASE = '/mnt/project-files/hair-rebuild/curtain-bangs/foundations-v/guides-v46m.npz'
SPREAD_MM = 2.5                             # DRAFT, see above
CLUMP = 0.55                                # render.py CLUMP (EXPERIMENTAL there)
HAIR_R_M = 0.00004                          # 80 um hair (Robbins), radius in metres
NODES = 48
TOP_SCALE = 0.24                            # metres across the top view: the whole crown


def children(paths, hairs, k, seed=7):
    rng = np.random.default_rng(seed); P = []; R = []
    for p, h in zip(paths, hairs):
        p = p[~np.isnan(p).any(1)]
        if len(p) < 3:
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        t = np.linspace(0, s[-1], NODES)
        q = np.c_[[np.interp(t, s, p[:, j]) for j in range(3)]].T
        T = np.gradient(q, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
        grow = np.clip(t / (10 * MM), 0, 1)[:, None]
        clump = 1 - CLUMP * (t / s[-1])[:, None]
        for c in range(k):
            r = rng.normal(size=3) * SPREAD_MM * MM
            off = r - (T @ r)[:, None] * T                     # square to the line at every node
            P.append(q + off * grow * clump)
        R += [HAIR_R_M * max(1.0, h / k)] * k                  
    return np.array(P, np.float32), np.array(R, np.float32)


def place(sc, v, frame, size):
    """The curtain build's orthographic views, plus 'top': straight down on the crown, the face at the top of the
    image, TOP_SCALE metres across (the part and the whorls)."""
    if v == 'top':
        co = sc.camera; co.location = (0.0, 0.0, 1.0); co.rotation_euler = (0.0, 0.0, math.pi)
        co.data.ortho_scale = TOP_SCALE
        sc.render.resolution_x = sc.render.resolution_y = size
        return
    CB.place_camera(sc, CB.VIEWS[v], frame)
    sc.render.resolution_x = int(size * 0.8); sc.render.resolution_y = size; sc.camera.data.sensor_fit = 'VERTICAL'


BANG_TAPER, BANG_GATHER = 0.35, 0.8         # EXPERIMENTAL: the bang's point-cut depth (under the half Kenra names), its gather
TIP_MM, TIP_R = 15.0, 0.25                  # tips thin over their last 15 mm to a quarter (pony_render TAPER_MM, TAPER_TIP)
if os.environ.get('CURLY_TIP'):            # a finish's own tip (blender_declump --finish soft_blunt: 'mm,r')
    TIP_MM, TIP_R = (float(v) for v in os.environ['CURLY_TIP'].split(','))
LOCK_FROM_MM, LOCK_FULL_MM = 15.0, 45.0   # EXPERIMENTAL: where the lock gathering starts and is complete (mm along)
WAVE_WINDOW_MM = 140.0      # the creator wave's mean wavelength (curly_study WAVES): the running mean over it is a
                            # rod's axis, and the rod minus its axis is its wave


def _axis(X, step_mm):
    """Each rod's axis: the running mean of its nodes over one wavelength (shrinking at the ends), nan kept."""
    k = max(1, int(round(WAVE_WINDOW_MM / step_mm / 2)))
    A = np.full_like(X, np.nan)
    for g, q in enumerate(X):
        n = int((~np.isnan(q[:, 0])).sum())
        c = np.r_[np.zeros((1, 3)), np.cumsum(q[:n], 0)]
        i = np.arange(n); lo = np.maximum(0, i - k); hi = np.minimum(n, i + k + 1)
        A[g, :n] = (c[hi] - c[lo]) / (hi - lo)[:, None]
    return A


def scalp_children(head, fibres, n, seed=5, lock_clump=0.0):
    """Children rooted over the whole scalp (John 2026-12-18, "Yes" to rooting them across the scalp), in locks that
    wave together (John: "Form is perfect but is not curled anymore why").
      - ROOTS: drawn by the scalp's density times area (render.py grow_children's sampling), so the scalp between the
        rods' roots has hair rooted in it and a part or a whorl reads as a line or a small eye.
      - WHERE A HAIR GOES: the inverse-square blend of its three nearest rods' AXES (the running mean over one
        wavelength), in root space, never across the part (the part runs down the midline from the front hairline to
        root_patterns PART_END_Y). Blending the rods themselves averaged waves of different phase and flattened them.
      - ITS WAVE: its nearest rod's wave (rod minus axis), whole. A wisp's strands share the wisp's master strand's
        shape (Plante, Cani & Poulin 2001, A layered wisp model; Choe & Ko 2005, A statistical wisp model), so each
        rod's patch of scalp waves as one lock, which is how wavy hair reads.
      - Clumped toward the nearest rod at the tip (render.py CLUMP, t^1.5); its length the nearest rod's within a 10%
        cut jitter. Resampled to NODES by arc length; the radius carries its share of the hairs (coverage = count x
        width)."""
    from scipy.spatial import cKDTree
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'root_patterns'))
    import scalp_field as SF, render as RD, study as RP
    rng = np.random.default_rng(seed)
    F = SF.build(SF.Surface(SF.load_head(head)))
    D = np.load(fibres); X = D['paths'].astype(float); R = X[:, 0]
    G, S1 = X.shape[:2]
    last = np.array([np.max(np.where(~np.isnan(X[g, :, 0]))[0]) for g in range(G)])
    Xf = X.copy()
    for g in range(G):
        Xf[g, last[g] + 1:] = X[g, last[g]]
    step_mm = float(np.linalg.norm(X[0, 1] - X[0, 0]) / MM)
    A = _axis(X, step_mm)
    for g in range(G):
        A[g, last[g] + 1:] = A[g, last[g]]
    W = Xf - A                                                       # each rod's wave
    p = F['density'] * SF.point_area(F); p = p / p.sum()
    idx = rng.choice(len(p), size=n, p=p)
    share = np.full(n, 1.0 / n)
    root = F['P'][idx] + (rng.random((n, 3)) - 0.5) * 0.004
    lock = lambda Q: (lambda x, y: np.where(y < RP.PART_END_Y, np.where(x >= 0, 1, 2), 0))(*RP.chart(Q))
    gl, cl = lock(R), lock(root)
    d = np.zeros((n, 3)); nb = np.zeros((n, 3), int)
    for g in np.unique(gl):
        gi = np.where(gl == g)[0]; ci = np.where(cl == g)[0]
        if len(ci):
            dd, kk = cKDTree(R[gi]).query(root[ci], k=3)
            d[ci], nb[ci] = dd, gi[kk]
    w = 1.0 / np.maximum(d, 1e-4) ** 2; w /= w.sum(1, keepdims=True)
    near = nb[:, 0]
    axis = root[:, None] + ((A - R[:, None])[nb] * w[:, :, None, None]).sum(1)
    t = np.linspace(0, 1, S1)[None, :, None]
    axis = axis + (A[near] - R[near][:, None] + root[:, None] - axis) * RD.CLUMP * t ** 1.5
    if lock_clump > 0:
        # LOCKS (John 2026-12-18, "Last pic as baseline", then the lock gathering tried against it): from LOCK_FROM_MM
        # out the hair is drawn toward its rod's own axis (not carried to its root), lock_clump of the way by
        # LOCK_FULL_MM, so the evenly rooted hair parts into locks that wave as one with shadow between them
        # (EXPERIMENTAL: the creator gathers 55% only toward the tips)
        sm = np.arange(S1) * step_mm
        c = lock_clump * np.clip((sm - LOCK_FROM_MM) / (LOCK_FULL_MM - LOCK_FROM_MM), 0, 1)
        axis = axis + (A[near] - axis) * c[None, :, None]
    path = axis + W[near]
    if 'bang' in D.files and D['bang'].any():
        bw0 = D['bang'][near].astype(float)
        u = np.clip((np.arange(S1)[None] - 0.55 * last[near][:, None]) / (0.45 * last[near][:, None]), 0, 1) ** 2
        g = (bw0[:, None] * BANG_GATHER * u)[:, :, None]                # onto the rod in the last 45% of the bang
        path = path + (Xf[near] - path) * g
    L = last[near] * (0.9 + 0.1 * rng.random(n))
    bw = D['bang'][near].astype(float) if 'bang' in D.files else np.zeros(n)
    if bw.any():
        # TAPERED BANG FINISH (John 2026-12-18: "Tapered finish respecting the flow of the bangs"): the curtain is
        # slide-cut down the hair's own direction and point-cut (Kenra, Fringe 101: the slide follows the hair and leaves
        # the sides longer; the deeper the point cut the more piecey; a razor starts at least halfway down the fringe).
        # So within a bang lock the hairs end over its last BANG_TAPER of length, most near the full length, and the
        # lock gathers onto its rod toward the end, so the taper closes along the rod's own sweep, not across it.
        # Weighted by the curtain's field weight, so it fades into the side hair with the cut (EXPERIMENTAL amounts).
        L = L * (1 - bw * BANG_TAPER * rng.random(n) ** 1.5)
    # the eye cut (curtain.eye_cut): a drawn hair blended into the window in front of the eyes is cut where it enters
    import curtain as CT
    ez = CT.eye_zone(F['landmarks'])
    ins = (np.abs(path[..., 0]) < ez['x']) & (path[..., 2] < ez['z_hi']) & (path[..., 2] > ez['z_lo']) & (path[..., 1] < ez['y'])
    ins[:, :3] = False
    hitc = ins.any(1)
    L[hitc] = np.minimum(L[hitc], np.argmax(ins[hitc], 1) - 1)
    P = np.zeros((n, NODES, 3), np.float32)
    for i in range(n):
        q = path[i, :max(2, int(L[i]) + 1)]
        Ls = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        tt = np.linspace(0, Ls[-1], NODES)
        P[i] = np.stack([np.interp(tt, Ls, q[:, k]) for k in range(3)], 1)
    Rr = (HAIR_R_M * share * float(D['hairs'].sum())).astype(np.float32)
    return P, Rr


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('fibres', nargs='+'); ap.add_argument('--out', required=True)
    ap.add_argument('--labels', default=None, help="one per fibres file, ';' between")
    ap.add_argument('--views', default='front,front34L,sideL,back'); ap.add_argument('--size', type=int, default=640)
    ap.add_argument('--samples', type=int, default=16); ap.add_argument('--children', type=int, default=40)
    ap.add_argument('--frame', default='0.245,-0.235')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); times = {}
    labels = a.labels.split(';') if a.labels else [os.path.basename(os.path.dirname(f)) or f for f in a.fibres]
    views = a.views.split(','); frame = tuple(float(v) for v in a.frame.split(','))
    rows = []; sc = None
    for fi, fpath in enumerate(a.fibres):
        t0 = time.time()
        ck = hashlib.md5(open(fpath, 'rb').read() + repr((a.children, SPREAD_MM, CLUMP, HAIR_R_M, NODES)).encode()).hexdigest()[:12]
        cpath = os.path.join(a.out, 'children-%s.npz' % ck)
        if os.path.exists(cpath):
            C = np.load(cpath); P, R = C['P'], C['R']; times['children%d' % fi] = 'cached'
        elif 'P' in np.load(fpath).files:                # prepared children (scalp_children, --prep)
            C = np.load(fpath); P, R = C['P'], C['R']; times['children%d' % fi] = 'prepared'
        else:
            F = np.load(fpath); P, R = children(F['paths'], F['hairs'], a.children)
            np.savez_compressed(cpath, P=P, R=R); times['children%d' % fi] = round(time.time() - t0, 1)
        key = hashlib.md5((ck + a.frame + repr(TOP_SCALE) + repr((TIP_MM, TIP_R))).encode() + open(__file__, 'rb').read()).hexdigest()[:12]
        pngs = [os.path.join(a.out, 'r-%s-%s-%d-%d.png' % (key, v, a.size, a.samples)) for v in views]
        rows.append(pngs)
        if all(os.path.exists(p) for p in pngs):
            continue
        import bpy
        if sc is None:                                   # the head, body, lights and camera: built once for all rows
            t = time.time(); d = dict(np.load(BASE)); sc = CB.scene(bpy, d, 'none')
            hm = CB.material(bpy, 'hairclay', (0.36, 0.24, 0.17), 0.5)
            sc.cycles.samples = a.samples; times['scene'] = round(time.time() - t, 1)
        for ob in [o for o in bpy.data.objects if o.name.startswith('study')]:
            bpy.data.objects.remove(ob)
        cu = bpy.data.hair_curves.new('study'); cu.add_curves([NODES] * len(P))
        cu.position_data.foreach_set('vector', (P.reshape(-1, 3) * M).astype(np.float32).ravel())
        seg = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1) / (NODES - 1)        # each child's node spacing (HH)
        back = (NODES - 1 - np.arange(NODES))[None] * seg[:, None] / MM               # mm from the tip
        rad = (R[:, None] * (TIP_R + (1 - TIP_R) * np.clip(back / TIP_MM, 0, 1))).astype(np.float32).ravel()
        if 'radius' in cu.attributes:
            cu.attributes['radius'].data.foreach_set('value', rad)
        else:
            cu.attributes.new('radius', 'FLOAT', 'POINT').data.foreach_set('value', rad)
        ob = bpy.data.objects.new('study', cu); bpy.context.collection.objects.link(ob); cu.materials.append(hm)
        for v, png in zip(views, pngs):
            if os.path.exists(png):
                times['%s%d' % (v, fi)] = 'cached'; continue
            t = time.time(); place(sc, v, frame, a.size)
            sc.render.filepath = png; bpy.ops.render.render(write_still=True); times['%s%d' % (v, fi)] = round(time.time() - t, 1)
    from PIL import Image, ImageDraw
    grid = [[Image.open(p).convert('RGB') for p in r] for r in rows]
    W = sum(i.width for i in grid[0]); Hr = max(i.height for i in grid[0]) + 28
    sheet = Image.new('RGB', (W, Hr * len(grid)), (255, 255, 255))
    for ri, (ims, lab) in enumerate(zip(grid, labels)):
        x = 0
        for v, im in zip(views, ims):
            sheet.paste(im, (x, ri * Hr + 28)); ImageDraw.Draw(sheet).text((x + 8, ri * Hr + 8), '%s: %s' % (lab, v), fill=(0, 0, 0)); x += im.width
    sheet.save(os.path.join(a.out, 'sheet.png')); print(json.dumps(times))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--prep':       # --prep HEAD FIBRES.npz OUT.npz [N]: scalp-rooted children
        P, R = scalp_children(sys.argv[2], sys.argv[3], int(sys.argv[5]) if len(sys.argv) > 5 else 60000,
                              lock_clump=float(sys.argv[6]) if len(sys.argv) > 6 else 0.0)
        np.savez_compressed(sys.argv[4], P=P, R=R); print(P.shape, float(R.min()), float(R.max()))
    else:
        main()
