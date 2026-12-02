"""The full groom (wave_set_with_bangs.py's wave lines and swept_fringe.py's bang paths) as the Face Creator's
wavyFull strands asset, so the creator shows the groom that groom_full_render.py draws.

    python3 tools/hair/groom_creator_asset.py WAVES.npz BANGS-paths.npy OUT_DIR --lift-dir DIR
            [--look OLD_ASSET.json] [--wave-copies 2] [--seg 3] [--bang-children 5]

Writes OUT_DIR/asset-wavyFull.json for tools/face-creator/apply-hair-fidelity.py (wavyFull=OUT_DIR/asset-wavyFull.json).
Every strand stands for the same number of hairs (the page has one hairs_per_strand): a wave line carries
part_lift.RENDER_HAIRS and is drawn as --wave-copies strands; a bang path is one of --bang-children children of its
guide and carries a fifth of that, so a share of the bang paths (picked at random) is drawn, one strand each.
The bake is wavy_flow.py's: the depth shade (hair_depth.py), the baked light (hair_light.py), loose-hair iso
(strand_iso.py), dye (hair_dye.py), the scalp cap and the parting line (part_line.py). The look comes from --look
(the asset this one replaces), so the strands change and the shading settings John approved do not.

Stages cached on disk (stage_cache): the strands, then the bake; a change to the look rebuilds neither.
"""
import argparse, json, os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF, stage_cache as SC, part_lift as PL
import creator_asset as CA
import groom_full_render as GF
import wavy_flow as WF
MM = SF.MM


def strands(W, sec, Bg, wave_copies, bang_children, seg):
    """The strands: wave lines as wave_copies copies, bang paths at their share. Returns the paths (resampled to
    seg mm), the lock id of each, whether it is a bang, and the hairs each stands for."""
    fw = GF.fibres(W, wave_copies, GF.CUT_JIT[0], 1)
    per = PL.RENDER_HAIRS / wave_copies                  # the hairs each strand stands for
    nb = max(1, int(round(PL.RENDER_HAIRS / bang_children / per)))
    keep_b = np.random.default_rng(3).random(len(Bg)) < (PL.RENDER_HAIRS / bang_children) / (per * nb)
    fb = GF.fibres([p for p, k in zip(Bg, keep_b) if k], nb, GF.CUT_JIT[1], 2)
    ps = [WF.resample(p, seg * MM) for p in np.r_[fw, fb]]
    lock = np.r_[np.repeat(np.asarray(sec), wave_copies), np.full(len(fb), -1)]
    bang = np.r_[np.zeros(len(fw), bool), np.ones(len(fb), bool)]
    return ps, lock, bang, per


def lock_out(ps, lock):
    """Each strand's place out from its lock's middle (wavy_flow's lock_out), unit, weighted in below the release."""
    lo = [np.zeros_like(p) for p in ps]
    for k in np.unique(lock[lock >= 0]):
        ii = np.where(lock == k)[0]
        L = min(len(ps[i]) for i in ii)
        mean = np.mean([ps[i][:L] for i in ii], axis=0)
        for i in ii:
            d = ps[i].copy(); d[:L] -= mean; d[L:] -= mean[-1]
            n = np.linalg.norm(d, axis=1, keepdims=True)
            w = SF.sm(0.55, 0.45, ps[i][:, 2])[:, None]
            lo[i] = d / np.maximum(n, 1e-9) * w
    return lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('waves'); ap.add_argument('bangs'); ap.add_argument('out')
    ap.add_argument('--lift-dir', required=True); ap.add_argument('--look', default=None)
    ap.add_argument('--wave-copies', type=int, default=2); ap.add_argument('--bang-children', type=int, default=5)
    ap.add_argument('--seg', type=float, default=3.0)   # mm between points: the published page must stay under 16 MB
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); cache = os.path.join(a.out, 'stages')
    head = os.path.join(a.lift_dir, 'warden-head.json.gz')
    import ponytail_flow as PF, front_locks as FL
    PF.HEAD = head; PF.CACHE = os.path.join(a.lift_dir, 'field'); FL.install(); PL.install()
    Wz = np.load(a.waves, allow_pickle=True); W, sec = Wz['lines'], Wz['sec']; Bg = np.load(a.bangs)
    skey = (SC.arr_key(np.concatenate([np.asarray(p) for p in W]), sec, Bg), a.wave_copies, a.bang_children,
            GF.COPY_MM, GF.CUT_JIT, GF.NODES, a.seg, PL.RENDER_HAIRS)
    ps, lock, bang, per = SC.cached(cache, 'strands', skey, lambda: strands(W, sec, Bg, a.wave_copies, a.bang_children, a.seg))
    counts = np.array([len(p) for p in ps]); Pc = np.concatenate(ps)
    print('strands %d (waves %d, bangs %d), %d hairs each, %d points' % (len(ps), (~bang).sum(), bang.sum(), per, len(Pc)))
    import cards as CD, hair_depth as HDp, hair_light as HL, strand_iso as SI, hair_dye as HD, part_line as PLn

    def bake():
        rep = {}
        cap_dir = os.path.join(a.out, 'cap'); os.makedirs(cap_dir, exist_ok=True)
        CD.scalp_cap(head, cap_dir, lift_mm=WF.CAP_LIFT_MM)
        V, _, Fc = CA.read_obj(os.path.join(cap_dir, 'scalp-cap.obj'))
        centre = V.mean(0) - np.array([0, 0, 0.15])
        outS = Pc - np.where(Pc[:, 2:3] < centre[2], np.array([centre[0], centre[1], 0]) + np.array([0, 0, 1]) * Pc[:, 2:3], centre)
        outS /= np.maximum(np.linalg.norm(outS, axis=1, keepdims=True), 1e-6)
        sao, rep['depth'] = HDp.shade(Pc, counts, outS, per)
        lt = HL.light(ps, np.full(len(ps), per))
        occ = np.stack([lt['key'], lt['rim'], lt['fill'], lt['ambient']], 1)
        occ, rep['light_smooth'] = WF.smooth_light(Pc, counts, occ)
        LOc = np.concatenate(lock_out(ps, lock))
        oh = Pc - np.c_[np.full(len(Pc), centre[0]), np.minimum(Pc[:, 1], centre[1]), np.full(len(Pc), centre[2])]
        oh /= np.maximum(np.linalg.norm(oh, axis=1, keepdims=True), 1e-9)
        wl = np.linalg.norm(LOc, axis=1); lo_u = LOc / np.maximum(wl[:, None], 1e-9)
        lo_u = lo_u - 2 * np.minimum((lo_u * oh).sum(1, keepdims=True), 0.0) * oh
        ol = WF.LOCK_ROUND * lo_u + (1 - WF.LOCK_ROUND) * oh
        outv = oh * (1 - wl)[:, None] + ol * wl[:, None]
        outv /= np.maximum(np.linalg.norm(outv, axis=1, keepdims=True), 1e-9)
        iso = SI.iso(Pc / MM, counts)[0]
        # (the face-framing pieces take the heavier dye: the bangs, and the wave lines that hang in front)
        dye, rep['dye'] = HD.paint(ps, np.ones(len(ps), bool), bang, np.where(bang, 999999, lock))
        cap_part, rep['part'] = PLn.cap_part(V, Pc, counts)
        return V, Fc, sao, occ, outv, iso, dye, cap_part, rep
    bkey = (skey, SC.src_key(''.join(open(m.__file__).read() for m in (HDp, HL, SI, HD, PLn, CD))))
    V, Fc, sao, occ, outv, iso, dye, cap_part, rep = SC.cached(cache, 'bake', bkey, bake)
    hsh = lambda v: ((v.astype(np.int64) * 2654435761 + 12345) >> 7) % 251
    idx = np.arange(len(ps))
    lid = np.where(lock >= 0, 104729 + lock, 7 * idx // 5)
    ids = np.stack([hsh(lid), hsh(HD.pieces(ps, np.where(bang, idx // 3, lock)))], 1).astype('u1')
    q = 2.5 / 32767
    look = json.load(open(a.look))['look'] if a.look else dict(depth_dark=True)
    asset = dict(lods=[], guides=0, cap=dict(pos=CA.b64(V, '<f4'), idx=CA.b64(Fc, '<u4'), part=cap_part),
                 strands=dict(n=int(len(ps)), counts=CA.b64(counts, '<u2'), pos=CA.b64(np.round(Pc / q), '<i2'), q=q,
                              hairs_per_strand=round(float(per), 2), ao=CA.b64(np.round(sao * 255), 'u1'), ids=CA.b64(ids, 'u1'),
                              light=CA.b64(np.round(np.clip(occ, 0, 1) * 255), 'u1'), light_order='key,rim,fill,ambient',
                              out=CA.b64(np.round(outv * 127), 'i1'), iso=CA.b64(np.round(iso * 255), 'u1'),
                              nocover=CA.b64(bang.astype('u1'), 'u1'), dye=CA.b64(np.round(128 + 127 * dye), 'u1')),
                 look=look, source=dict(waves=os.path.abspath(a.waves), bangs=os.path.abspath(a.bangs),
                                        builder='tools/hair/groom_creator_asset.py'))
    path = os.path.join(a.out, 'asset-wavyFull.json')
    json.dump(asset, open(path, 'w'))
    rep['strands'] = dict(n=int(len(ps)), waves=int((~bang).sum()), bangs=int(bang.sum()), hairs_each=round(float(per), 1))
    json.dump(rep, open(os.path.join(a.out, 'asset.json'), 'w'), indent=1, default=str)
    print(path, os.path.getsize(path) // 1024, 'KB', rep['strands'])


if __name__ == '__main__':
    main()
