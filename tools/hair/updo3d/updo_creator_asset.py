"""The messy low bun groom (blender/hair/updo/guides.py's guides.npz) as a Face Creator strands asset, so the wavy
hair's strand renderer (hair-fidelity.js, the "strands" fidelity) draws the updo with the shading John approved on
the wavy groom.

    python3 tools/hair/updo3d/updo_creator_asset.py GUIDES.npz HEAD.json.gz OUT_DIR --look WAVY_ASSET.json
            [--hairs 8] [--under-share 0.33] [--seg 3]

Writes OUT_DIR/asset-messyLowBun.json for tools/face-creator/apply-hair-fidelity.py (messyLowBun=OUT/asset-...json).

The page has one hairs_per_strand (--hairs). Each Blender layer stands for a different number of hairs per curve,
taken from build.py's REF: a cap curve is one 80 um hair; a bun or free curve is drawn at radius 0.09 mm, the area
of (0.09/0.04)^2 = 5 hairs; an under curve is duplicated 5 times, 6 hairs. So each layer keeps the share of its
curves that gives the same hair count at --hairs per strand. The under layer is mostly hidden by the cap, so it keeps
only --under-share of that (its job in the creator is the dark fill seen through gaps).
The bake is groom_creator_asset.py's (wavy_flow.py's): depth shade, baked light, iso, dye, scalp cap, part line.
Locks for the per-lock tone come from k-means on each strand's root and middle (about 12 strands a lock).
Stages cached on disk (stage_cache): the strands, then the bake.
"""
import argparse, json, os, sys
import numpy as np
from scipy.cluster.vq import kmeans2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import scalp_field as SF, stage_cache as SC
import creator_asset as CA
import wavy_flow as WF
MM = SF.MM
M_PER_HH = SF.HH_MM / 1000.0
HAIRS_PER_CURVE = dict(cap=1.0, bun=(0.09 / 0.04) ** 2, free=(0.09 / 0.04) ** 2, under=6.0)   # build.py REF
LOCK_STRANDS = 12
MIN_POINTS = 18          # hair_depth smooths over 17 points (3 sigma of 8 mm at 3 mm): a shorter strand is resampled finer


def bytes_key(path):
    import hashlib
    return hashlib.sha1(open(path, 'rb').read()).hexdigest()[:16]


def strands(G, hairs, under_share, seg):
    rng = np.random.default_rng(5)
    ps, layer, lock = [], [], []
    lid0 = 0
    for li, name in enumerate(('cap', 'under', 'bun', 'free')):
        A = G[name] / M_PER_HH
        share = min(1.0, HAIRS_PER_CURVE[name] / hairs) * (under_share if name == 'under' else 1.0)
        keep = np.where(rng.random(len(A)) < share)[0]
        L = []; short = 0
        for i in keep:
            p = A[i][np.isfinite(A[i]).all(1)]
            if len(p) < 2:
                continue
            q = WF.resample(p, seg * MM)
            if len(q) < MIN_POINTS:
                Ln = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
                if Ln < 4 * MM:
                    continue
                q = WF.resample(p, Ln / (MIN_POINTS - 0.5)); short += 1
            if len(q) >= MIN_POINTS:
                L.append(q)
        F = np.array([np.r_[p[0], p[len(p) // 2]] for p in L])
        k = max(1, len(L) // LOCK_STRANDS)
        _, lab = kmeans2(F, k, minit='++', seed=7)
        ps += L; layer += [li] * len(L); lock += list(lab + lid0); lid0 += k
        print('%-5s %6d of %6d curves (share %.3f, %d short, resampled finer)' % (name, len(L), len(A), share, short))
    return ps, np.array(layer), np.array(lock)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('guides'); ap.add_argument('head'); ap.add_argument('out')
    ap.add_argument('--look', required=True); ap.add_argument('--hairs', type=float, default=8.0)
    ap.add_argument('--under-share', type=float, default=0.33); ap.add_argument('--seg', type=float, default=3.0)
    ap.add_argument('--style', default='messyLowBun')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); cache = os.path.join(a.out, 'stages')
    G = np.load(a.guides)
    skey = (bytes_key(a.guides), a.hairs, a.under_share, a.seg, HAIRS_PER_CURVE, LOCK_STRANDS, MIN_POINTS, SC.fn_key(strands))
    ps, layer, lock = SC.cached(cache, 'strands', skey, lambda: strands(G, a.hairs, a.under_share, a.seg))
    counts = np.array([len(p) for p in ps]); Pc = np.concatenate(ps)
    per = a.hairs
    print('strands %d, %d hairs each, %d points' % (len(ps), per, len(Pc)))
    import cards as CD, hair_depth as HDp, hair_light as HL, strand_iso as SI, hair_dye as HD, part_line as PLn

    def bake():
        rep = {}
        cap_dir = os.path.join(a.out, 'cap'); os.makedirs(cap_dir, exist_ok=True)
        CD.scalp_cap(a.head, cap_dir, lift_mm=WF.CAP_LIFT_MM)
        V, _, Fc = CA.read_obj(os.path.join(cap_dir, 'scalp-cap.obj'))
        centre = V.mean(0) - np.array([0, 0, 0.15])
        outS = Pc - np.where(Pc[:, 2:3] < centre[2], np.array([centre[0], centre[1], 0]) + np.array([0, 0, 1]) * Pc[:, 2:3], centre)
        outS /= np.maximum(np.linalg.norm(outS, axis=1, keepdims=True), 1e-6)
        sao, rep['depth'] = HDp.shade(Pc, counts, outS, per)
        lt = HL.light(ps, np.full(len(ps), per))
        occ = np.stack([lt['key'], lt['rim'], lt['fill'], lt['ambient']], 1)
        occ, rep['light_smooth'] = WF.smooth_light(Pc, counts, occ)
        # "out" for the strand normals: from the head's centre line (the bun's own strands from the bun's centre)
        oh = Pc - np.c_[np.full(len(Pc), centre[0]), np.minimum(Pc[:, 1], centre[1]), np.full(len(Pc), centre[2])]
        bun_pt = np.repeat(layer == 2, counts)
        bc = G['bun_centre'] / M_PER_HH
        oh[bun_pt] = Pc[bun_pt] - bc
        oh /= np.maximum(np.linalg.norm(oh, axis=1, keepdims=True), 1e-9)
        iso = SI.iso(Pc / MM, counts)[0]
        surface = layer != 1
        dye, rep['dye'] = HD.paint(ps, surface, np.zeros(len(ps), bool), lock)
        cap_part, rep['part'] = PLn.cap_part(V, Pc, counts)
        return V, Fc, sao, occ, oh, iso, dye, cap_part, rep
    bkey = (skey, bytes_key(a.head), SC.src_key(''.join(open(m.__file__).read() for m in (HDp, HL, SI, HD, PLn, CD, WF))))
    V, Fc, sao, occ, outv, iso, dye, cap_part, rep = SC.cached(cache, 'bake', bkey, bake)
    hsh = lambda v: ((v.astype(np.int64) * 2654435761 + 12345) >> 7) % 251
    ids = np.stack([hsh(104729 + lock), hsh(HD.pieces(ps, lock))], 1).astype('u1')
    q = 2.5 / 32767
    look = json.load(open(a.look))['look']
    asset = dict(lods=[], guides=0, cap=dict(pos=CA.b64(V, '<f4'), idx=CA.b64(Fc, '<u4'), part=cap_part),
                 strands=dict(n=int(len(ps)), counts=CA.b64(counts, '<u2'), pos=CA.b64(np.round(Pc / q), '<i2'), q=q,
                              hairs_per_strand=round(float(per), 2), ao=CA.b64(np.round(sao * 255), 'u1'), ids=CA.b64(ids, 'u1'),
                              light=CA.b64(np.round(np.clip(occ, 0, 1) * 255), 'u1'), light_order='key,rim,fill,ambient',
                              out=CA.b64(np.round(outv * 127), 'i1'), iso=CA.b64(np.round(iso * 255), 'u1'),
                              nocover=CA.b64(np.zeros(len(ps), 'u1'), 'u1'), dye=CA.b64(np.round(128 + 127 * dye), 'u1')),
                 look=look, source=dict(guides=os.path.abspath(a.guides), builder='tools/hair/updo3d/updo_creator_asset.py'))
    path = os.path.join(a.out, 'asset-%s.json' % a.style)
    json.dump(asset, open(path, 'w'))
    rep['strands'] = dict(n=int(len(ps)), by_layer={n: int((layer == i).sum()) for i, n in enumerate(('cap', 'under', 'bun', 'free'))},
                          hairs_each=per, points=int(len(Pc)))
    json.dump(rep, open(os.path.join(a.out, 'asset.json'), 'w'), indent=1, default=str)
    print(path, os.path.getsize(path) // 1024, 'KB', rep['strands'])
    SC.report()


if __name__ == '__main__':
    main()
