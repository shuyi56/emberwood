"""The full groom render: the wave set (wave_set_with_bangs.py's lines) and the swept bangs (swept_fringe.py's
paths) drawn as fibres at full coverage, shaded, from all 8 facings and in close-ups, with the front beside the photo.

    python3 tools/hair/groom_full_render.py WAVES.npz BANGS-paths.npy OUT_DIR [--copies 6] [--bang-copies 8]
            [--size 750] [--photo reference.jpg] [--head HEAD.json.gz] [--lift-dir DIR]

Each line is drawn as COPIES fibres a little apart across it (COPY_MM, grown in from nothing over the first 10 mm so
the roots stay on the scalp) and cut a little apart at the tip (CUT_JIT); the copies share the line's hairs
(RENDER_HAIRS), so the coverage is the groom's own. A bang line is one of --bang-children children of its
guide (swept_fringe.py CHILDREN) and carries that share of the guide's hairs: drawn at a full line's share the bangs
came out five times too full (John 2026-12-02: "Bangs are too full with the full groom thin it out"). The bangs are the top layer (render.TOP_LAYER).

Stages cached on disk (stage_cache): the fibres (keyed on the lines and the copy settings), and each view's image
(keyed on the fibres, the view and the render code), so a change to one view or to the layout rebuilds nothing else.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import argparse, gzip, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import part_lift as PL, ponytail_flow as PF, scalp_field as SF, stage_cache as SC
MM = SF.MM
COPY_MM = 1.5               # DRAFT: a copy's offset from its line, square to it (photo_render's)
CUT_JIT = (0.06, 0.03)      # tips end within the last 6% of the length (waves), 3% (bangs)
NODES = 160


def fibres(lines, k, cut, seed):
    rng = np.random.default_rng(seed); out = []
    for p in lines:
        p = np.asarray(p, float)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        if s[-1] <= 0: continue
        T = np.gradient(p, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
        for c in range(k):
            keep = 1 - cut * rng.random()
            t = np.linspace(0, s[-1] * keep, NODES)
            q = np.c_[[np.interp(t, s, p[:, j]) for j in range(3)]].T
            Tq = np.c_[[np.interp(t, s, T[:, j]) for j in range(3)]].T
            r = rng.normal(size=3); a = np.cross(Tq, r); a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
            grow = SF.sm(0.0, 10 * MM, t)[:, None]
            out.append(q + a * grow * COPY_MM * MM * (0 if c == 0 else rng.random()))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('waves'); ap.add_argument('bangs'); ap.add_argument('out')
    ap.add_argument('--copies', type=int, default=6); ap.add_argument('--bang-copies', type=int, default=8)
    ap.add_argument('--bang-children', type=int, default=5); ap.add_argument('--key', default='-0.12,-0.65,0.75'); ap.add_argument('--fill', type=float, default=0.28); ap.add_argument('--views', default='all'); ap.add_argument('--size', type=int, default=750); ap.add_argument('--photo', default=None)
    ap.add_argument('--lift-dir', required=True); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); cache = os.path.join(a.out, 'stages')
    head = os.path.join(a.lift_dir, 'warden-head.json.gz'); PF.HEAD = head; PF.CACHE = os.path.join(a.lift_dir, 'field')
    import front_locks as FL; FL.install(); PL.install()
    B = PF.build(head); body = MQ.body_table()
    import render as RD
    from PIL import Image, ImageDraw
    RD.HEAD_CLOUD = SF.load_head(head); RD.SCALP_F = B['F']
    # the light (John 2026-12-02: "also fix that bad lighting"): render.py's key comes from the character's right at 45
    # degrees, so one side of the face and the hair beside it fell into deep shadow and read as a different shape. Here
    # the key is near the camera and high, and the fill that does not turn with the hair is raised
    RD.LIGHT0 = np.array([float(v) for v in a.key.split(',')]); RD.DIFF_FLOOR = a.fill
    W = np.load(a.waves, allow_pickle=True)['lines']; Bg = np.load(a.bangs)
    t0 = time.time()
    key = (SC.arr_key(np.concatenate([np.asarray(p) for p in W]), Bg), a.copies, a.bang_copies, a.bang_children, COPY_MM, CUT_JIT, NODES)
    allp, top, H = SC.cached(cache, 'fibres', key, lambda: (
        lambda fw, fb: (np.r_[fw, fb], np.r_[np.zeros(len(fw), bool), np.ones(len(fb), bool)],
                        np.r_[np.full(len(fw), PL.RENDER_HAIRS / a.copies), np.full(len(fb), PL.RENDER_HAIRS / (a.bang_children * a.bang_copies))]))(
        fibres(W, a.copies, CUT_JIT[0], 1), fibres(Bg, a.bang_copies, CUT_JIT[1], 2)))
    print('fibres %d (waves %d lines x %d, bangs %d x %d), %.0f s' % (len(allp), len(W), a.copies, len(Bg), a.bang_copies, time.time() - t0))
    RD.TOP_LAYER = top
    fk = SC.arr_key(allp[:, ::20], H); rk = (SC.src_key(open(RD.__file__).read()), a.key, a.fill)
    def view(az, box, mode='full'):
        def make():
            cv = RD.Canvas(a.size, az, box); bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
            return (RD.to_srgb(RD.render_hair(cv, allp, mode, bg, zb, H)) * 255).astype(np.uint8)
        t = time.time(); im = SC.cached(cache, 'view', (fk, rk, az, box, mode, a.size), make); print('view az %d %.0f s' % (az, time.time() - t))
        return im
    full = (-1.0, 1.0, -0.9, 1.2); close = (-0.55, 0.55, 0.2, 1.12)
    if a.views == 'front':
        Image.fromarray(view(0, close)).save(os.path.join(a.out, 'front.png')); return
    eight = [view(az, full) for az in (0, 45, 90, 135, 180, 225, 270, 315)]
    ring = np.concatenate([np.concatenate(eight[:4], 1), np.concatenate(eight[4:], 1)], 0)
    Image.fromarray(ring).save(os.path.join(a.out, 'eight-facings.png'))
    cl = [view(az, close) for az in (0, -35, 35, 90, 180)]
    Image.fromarray(np.concatenate(cl[:4], 1)).save(os.path.join(a.out, 'closeups.png'))
    Image.fromarray(cl[4]).save(os.path.join(a.out, 'closeup-back.png'))
    if a.photo:
        f = Image.fromarray(view(0, (-0.7, 0.7, -0.5, 1.15))); ph = Image.open(a.photo).convert('RGB')
        ph = ph.resize((int(ph.size[0] * f.size[1] / ph.size[1]), f.size[1]))
        c = Image.new('RGB', (ph.size[0] + f.size[0] + 10, f.size[1]), 'white'); c.paste(ph, (0, 0)); c.paste(f, (ph.size[0] + 10, 0))
        c.save(os.path.join(a.out, 'beside-photo.png'))
    json.dump(dict(fibres=int(len(allp)), wave_lines=int(len(W)), bang_lines=int(len(Bg)), copies=a.copies, bang_copies=a.bang_copies,
                   seconds=round(time.time() - t0)), open(os.path.join(a.out, 'render.json'), 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
