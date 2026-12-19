"""The accepted curly look (#573: grown bevel, Blender declump 0.5, teased needle ends, mirrored side) as the Face
Creator's hair fidelity asset, so it shows on the creator's own face (John 2026-12-19: "show in face creator").

    python3 tools/hair/curly_roots/curly_creator_asset.py CHILDREN.npz FIBRES.npz SRC_ASSET.json OUT.json [--strands 16000]
        [--cache DIR]
    python3 tools/face-creator/apply-hair-fidelity.py PAGE.html OUT.html wavyFull=OUT.json --open wavyFull=strands
    node tools/hair/creator_shots.cjs OUT.html PREFIX wavyFull - strands front,three,profile,back3q,back

CHILDREN.npz: blender_declump's drawn hair (P (n, 48, 3) in head heights, the creator's hair frame: x across, y back,
z up from the chin, as head-blender.json.gz). FIBRES.npz: the solved rods after the curtain (each child's lock is its
nearest rod). SRC_ASSET.json: the wavy-photo creator asset for wavyFull, whose scalp cap and look this one reuses (the
curly study has no cards.py cap; the curl came from that style's wave).

Strand fields as pony_creator_asset.py gives them, Blender-like (no mid tier, no coverage layer: the accepted look is
the Blender render): out (from the skull's centre, level from the neck's axis below it), depth (hair_depth.shade), light
per creator lamp (hair_light.light), iso (strand_iso.iso), ids (the lock: nearest rod; the clump: 4.5 mm root cell,
Blender's second Clump pass). Each stage is cached on its own inputs (stage_cache).
"""
import base64, json, os, sys
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import stage_cache as SC  # noqa: E402

MM = 1 / 219.0
SUB_CLUMP_MM = 4.5          # blender_declump CLUMPS: the second clump's guide distance
BAKE_HAIRS = 0.08 / 0.07    # pony_creator_asset --bake-hairs default


def b64(a, dt):
    return base64.b64encode(np.ascontiguousarray(a).astype(dt).tobytes()).decode()


def main():
    a = sys.argv[1:]
    cpath, fpath, spath, out = a[:4]
    ns = int(a[a.index('--strands') + 1]) if '--strands' in a else 16000
    cache = a[a.index('--cache') + 1] if '--cache' in a else os.path.join(os.path.dirname(os.path.abspath(out)), 'cache')
    C = np.load(cpath); Pc = C['P'].astype(float)
    rng = np.random.default_rng(3)
    pick = np.sort(rng.choice(len(Pc), size=min(ns, len(Pc)), replace=False))
    keep = [Pc[i] for i in pick]; counts = np.array([len(p) for p in keep]); P = np.concatenate(keep)
    total_hairs = float(np.load(fpath)['hairs'].sum())
    hps = total_hairs / len(keep)
    src = json.load(open(spath))
    centre = np.array([0.0, 0.06, 0.56])                                     # scalp_field.CENTRE
    oh = P - np.c_[np.full(len(P), centre[0]), np.full(len(P), centre[1]), np.minimum(P[:, 2], centre[2])]
    outv = oh / np.maximum(np.linalg.norm(oh, axis=1, keepdims=True), 1e-9)
    import hair_depth as HD, hair_light as HL, strand_iso as SI
    dsh, drep = SC.cached(cache, 'depth', (SC.arr_key(P, counts, outv), BAKE_HAIRS, SC.module_key(HD)),
                          lambda: HD.shade(P, counts, outv, BAKE_HAIRS))
    print('depth', drep)
    lt = SC.cached(cache, 'light', (SC.arr_key(P, counts), BAKE_HAIRS, SC.module_key(HL)), lambda: HL.light(keep, BAKE_HAIRS))
    occ = np.stack([lt['key'], lt['rim'], lt['fill'], lt['ambient']], 1)
    iso = SC.cached(cache, 'iso', (SC.arr_key(P, counts), SC.module_key(SI)), lambda: SI.iso(P / MM, counts)[0])
    F = np.load(fpath)['paths']; R0 = F[:, 0].astype(float)
    roots = np.array([p[0] for p in keep])
    lock = cKDTree(R0).query(roots)[1].astype(np.int64)
    cell = np.floor(roots / (SUB_CLUMP_MM * MM)).astype(np.int64)
    clump = lock * 1000003 + cell[:, 0] * 7919 + cell[:, 1] * 104729 + cell[:, 2]
    hsh = lambda v: ((v.astype(np.int64) * 2654435761 + 12345) >> 7) % 251
    ids = np.stack([hsh(lock), hsh(clump)], 1).astype('u1')
    q = 2.5 / 32767
    st = dict(n=int(len(keep)), counts=b64(counts, '<u2'), pos=b64(np.round(P / q), '<i2'), q=q,
              hairs_per_strand=round(hps, 2), ao=b64(np.round(np.clip(dsh, 0, 1) * 255), 'u1'), ids=b64(ids, 'u1'),
              light=b64(np.round(np.clip(occ, 0, 1) * 255), 'u1'), light_order='key,rim,fill,ambient',
              out=b64(np.round(outv * 127), 'i1'), iso=b64(np.round(np.clip(iso, 0, 1) * 255), 'u1'),
              tier=b64(np.zeros(len(keep), 'u1'), 'u1'))
    if '--cover' not in a:              # Blender-like: no coverage layer (--cover keeps the page's fill under the strands)
        st['nocover'] = b64(np.ones(len(keep), 'u1'), 'u1')
    look = {k: v for k, v in (src.get('look') or {}).items() if k not in ('dye', 'shell_hair', 'cap_streak', 'cap_band')}
    look.update(cast_shadow=True, depth_dark=True)
    # The render's ropes (John 2026-12-19 on the first page: "fix the ropy locks", "its a render problem"). The wavy
    # asset's look tones whole locks and clumps strongly (lock_tone 0.3, clump_tone 0.12, strand_tone 0.18) and draws
    # each strand as a full-width ribbon, so every rod's lock reads as a separate cord. The low ponytail measured the
    # same fault against its Blender render (lock-scale contrast 4.5x Blender's) and settled on lock 0.12, clump 0.06,
    # strand 0.1 with true-width (subpixel) hairs (pony_creator_asset.py defaults; docs/hair/low-ponytail.md). The
    # accepted look here is a Blender clay render with no tone per lock at all, so those calibrated values are used.
    look.update(lock_tone=0.12, clump_tone=0.06, strand_tone=0.1, subpixel=True)
    if '--look' in a:
        look.update(json.loads(a[a.index('--look') + 1]))
    rep = dict(lods=[], guides=int(len(R0)), cap=src['cap'], strands=st, look=look,
               source=dict(children=os.path.abspath(cpath), fibres=os.path.abspath(fpath), cap_and_look=os.path.abspath(spath)))
    json.dump(rep, open(out, 'w'))
    print(out, os.path.getsize(out) // 1024, 'KB,', len(keep), 'strands,', round(hps, 1), 'hairs each,',
          len(np.unique(lock)), 'locks')


if __name__ == '__main__':
    main()
