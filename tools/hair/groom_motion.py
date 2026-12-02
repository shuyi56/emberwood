"""The full groom in motion: the wave set and the swept bangs run through the hair stress test (rq_hair.py, the
game's fabric solver with hair's stiffness) at rest and in its five motions, then drawn as animations.

    python3 tools/hair/groom_motion.py WAVES.npz BANGS-paths.npy OUT_DIR --lift-dir DIR
            [--wave-every 3] [--bang-every 5] [--poses rest,walk,run,turn,startstop,spin] [--anim walk,run,turn]
            [--size 420] [--every 3] [--body mannequin|warden]

1. The input, in rq_hair_export.cjs's shape (OUT/in/wavyFull.json.gz, OUT/in/head.json.gz): every --wave-every-th
   wave line and every --bang-every-th bang path as one strand each (a lock's centre line: the solver moves locks,
   the copies follow), the wave sections and the bang pieces as its locks, the bangs as the top layer, and the
   groom's own scalp cap (cards.scalp_cap) as the cap, so the roots are not pushed out by the creator's sculpted
   shell. The body is the mannequin the groom was hung on (--body warden for her collar and cape).
2. rq_hair.analyse: the drawn checks, the settle, each motion (OUT/report/wavyFull/hair.json, hair-heat.png,
   hair-contours.png).
3. For each --anim pose: every --every-th frame (of 30 fps), the solved locks carried back onto the full wave lines
   (rq_hair.drape_strands keeps each line's own waves), drawn by render.py in the head's frame from the front and
   the side, written as OUT/<pose>.gif and a strip OUT/<pose>-strip.png.

Stages cached on disk: the solver's settles and motions in OUT/stages (rq_hair's own cache, RQ_HAIR_CACHE), and
every drawn frame (stage_cache, keyed on the frame's points and the view).
"""
import argparse, gzip, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'render-queue'))
# (rq_hair.py was built on the hair stress branch's fabric.py, which has the held chains (Fabric.chain) that
# blender/shared/fabric.py on this branch does not: load that one first, so rq_hair's own import finds it)
sys.path.insert(0, os.path.join(HERE, '..', 'render-queue', 'hair_fabric')); import fabric  # noqa: E402,F401
sys.path.pop(0)
import scalp_field as SF, stage_cache as SC
MM = SF.MM


def build_input(a, d_in):
    import cards as CD, creator_asset as CA, wavy_flow as WF
    Wz = np.load(a.waves, allow_pickle=True); W, sec = Wz['lines'], Wz['sec']
    Bg = np.load(a.bangs); pid = np.load(a.bangs.replace('-paths.npy', '-pid.npy'))
    head = os.path.join(a.lift_dir, 'warden-head.json.gz')
    wi = np.arange(0, len(W), a.wave_every); bi = np.arange(0, len(Bg), a.bang_every)
    strands = []
    for i in wi:
        p = WF.resample(np.asarray(W[i], float), 2.5 * MM)
        strands.append(dict(p=np.round(p, 4).ravel().tolist(), w=[0.012] * len(p), t=[0.006] * len(p), lock=int(sec[i]), layer=0))
    for i in bi:
        p = WF.resample(np.asarray(Bg[i], float), 2.5 * MM)
        strands.append(dict(p=np.round(p, 4).ravel().tolist(), w=[0.008] * len(p), t=[0.004] * len(p), lock=1000 + int(pid[i]), layer=1))
    cap_dir = os.path.join(d_in, 'cap'); os.makedirs(cap_dir, exist_ok=True)
    CD.scalp_cap(head, cap_dir, lift_mm=WF.CAP_LIFT_MM)
    V, _, _ = CA.read_obj(os.path.join(cap_dir, 'scalp-cap.obj'))
    json.dump(dict(style='wavyFull', name='Warden groom (waves + swept bangs)', strands=strands,
                   cap=dict(cols=0, rows=0, p=np.round(V, 4).ravel().tolist(), a=[1.0] * len(V))),
              gzip.open(os.path.join(d_in, 'wavyFull.json.gz'), 'wt'))
    hd = json.load(gzip.open(head))
    hd['bodies']['styles'] = {'wavyFull': a.body}
    json.dump(hd, gzip.open(os.path.join(d_in, 'head.json.gz'), 'wt'))
    return len(wi), len(bi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('waves'); ap.add_argument('bangs'); ap.add_argument('out'); ap.add_argument('--lift-dir', required=True)
    ap.add_argument('--wave-every', type=int, default=3); ap.add_argument('--bang-every', type=int, default=5)
    ap.add_argument('--poses', default='rest,walk,run,turn,startstop,spin'); ap.add_argument('--anim', default='walk,run,turn')
    ap.add_argument('--size', type=int, default=420); ap.add_argument('--every', type=int, default=3)
    ap.add_argument('--copies', type=int, default=4); ap.add_argument('--body', default='mannequin')
    # --shape: how hard a strand keeps its drawn shape per step (rq_hair.SHAPE). 0.99, not rq_hair's 0.712: on the cheap
    # 221-lock walk the 99th-percentile shiver by SHAPE was 0.1 0.6 mm, 0.2 1.0, 0.3 2.1, 0.4 5.3, 0.712 18.4, 0.95 6.7,
    # 0.98 3.0 and 0.99 2.5 (near 0.7 the tips jump 50 to 90 mm a frame). The creator's own wavyFull shivered the same at
    # 0.712, so it is the setting, not the groom. More damping and more solver passes did not help; body contact is a third.
    ap.add_argument('--shape', type=float, default=0.99)
    a = ap.parse_args()
    d_in = os.path.join(a.out, 'in'); os.makedirs(d_in, exist_ok=True)
    cache = os.path.join(a.out, 'stages'); os.makedirs(cache, exist_ok=True)
    os.environ['RQ_HAIR_CACHE'] = cache
    nw, nb = build_input(a, d_in)
    print('input: %d wave locks, %d bang locks' % (nw, nb), flush=True)
    import rq_hair as RH
    if a.shape is not None:
        RH.SHAPE = a.shape
    world = RH.load_world(os.path.join(d_in, 'head.json.gz'))
    st = RH.load_style(os.path.join(d_in, 'wavyFull.json.gz'))
    poses = tuple(a.poses.split(','))
    rep = RH.analyse(st, world, poses=poses, out=os.path.join(a.out, 'report', 'wavyFull'), cache=cache)
    print(RH.line(rep), flush=True)
    print(json.dumps({k: rep[k] for k in ('settle', 'poses') if k in rep}), flush=True)
    if not a.anim:
        return
    anim(a, st, world, cache, rep)


def anim(a, st, world, cache, rep):
    import rq_hair as RH, render as RD, groom_full_render as GF, part_lift as PL, ponytail_flow as PF
    from PIL import Image, ImageDraw
    head = os.path.join(a.lift_dir, 'warden-head.json.gz'); PF.HEAD = head; PF.CACHE = os.path.join(a.lift_dir, 'field')
    import front_locks as FL; FL.install(); PL.install()
    B = PF.build(head); body = json.load(gzip.open(head))['bodies']['mannequin']
    RD.HEAD_CLOUD = SF.load_head(head); RD.SCALP_F = B['F']
    RD.LIGHT0 = np.array([-0.12, -0.65, 0.75]); RD.DIFF_FLOOR = 0.28
    W = RH.World(world, st, cache)
    settled = RH.settle(st['strands'], W, cache)
    X0, X, runs, roots, thick, steps, _ = settled
    P0 = [s['p'] for s in st['strands']]
    layer = np.array([s['layer'] for s in st['strands']])
    walk = RH.walk_keys()
    box = (-0.75, 0.75, -0.75, 1.2)
    rk = SC.src_key(open(RD.__file__).read())
    for pose in a.anim.split(','):
        S, Fp, _ = RH.check_pose(pose, st['strands'], W, settled[:5], walk, cache)
        frames = Fp['frames'][::a.every]
        tiles = []
        for fi, Y in enumerate(frames):
            def make(Y=Y):
                lines = RH.drape_strands(P0, X0, Y, runs)
                fw = GF.fibres([l for l, ly in zip(lines, layer) if ly == 0], a.copies, GF.CUT_JIT[0], 1)
                fb = GF.fibres([l for l, ly in zip(lines, layer) if ly == 1], 2, GF.CUT_JIT[1], 2)
                allp = np.r_[fw, fb]
                RD.TOP_LAYER = np.r_[np.zeros(len(fw), bool), np.ones(len(fb), bool)]
                # (the hairs each drawn fibre stands for: the full groom's, shared over the locks drawn here)
                H = np.r_[np.full(len(fw), PL.RENDER_HAIRS * a.wave_every / a.copies),
                          np.full(len(fb), PL.RENDER_HAIRS / 5 * a.bang_every / 2)]
                out = []
                for az in (0, 90):
                    cv = RD.Canvas(a.size, az, box); bg, zb = RD.clay_backdrop(cv, B['surf'], body, 'clay')
                    out.append((RD.to_srgb(RD.render_hair(cv, allp, 'full', bg, zb, H)) * 255).astype(np.uint8))
                return np.concatenate(out, 1)
            im = SC.cached(cache, 'frame', (SC.arr_key(np.round(Y, 4)), a.copies, a.size, box, rk, a.wave_every, a.bang_every), make, keep=100000)
            tiles.append(Image.fromarray(im))
            print('%s frame %d/%d' % (pose, fi + 1, len(frames)), flush=True)
        for t, im in enumerate(tiles):
            ImageDraw.Draw(im).text((8, 8), '%s  %.2f s' % (pose, t * a.every / RH.FPS), fill=(255, 255, 255))
        tiles[0].save(os.path.join(a.out, pose + '.gif'), save_all=True, append_images=tiles[1:],
                      duration=int(1000 * a.every / RH.FPS), loop=0)
        pick = tiles[::max(1, len(tiles) // 6)][:6]
        w, h = pick[0].size; strip = Image.new('RGB', (3 * (w // 2), 2 * (h // 2)))
        for k, im in enumerate(pick):
            strip.paste(im.resize((w // 2, h // 2)), ((k % 3) * (w // 2), (k // 3) * (h // 2)))
        strip.save(os.path.join(a.out, pose + '-strip.png'))
        print('wrote', pose, json.dumps(S), flush=True)


if __name__ == '__main__':
    main()
