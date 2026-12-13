"""The standard profile's hair split into layers by lambda (stack_field.py), and one layer rendered alone as hair on
the clay head (render.py's hair pass, as part_lift.render).

    python3 tools/hair/render_layers.py HEAD.json.gz PROFILE_OUT --layer inner [--level half_off_base] [--size 600]

lambda at a node: the share of the hair there rooted between this guide's root and that node (it lies under this
guide). A guide's layer is its median lambda over its course on the head (z > 0.35): under LAMBDA_SPLIT, inner
(most of the hair around it lies on top of it), else outer. Cached: the lambdas (keyed on the guides).
The bare clay is drawn (no root-coloured scalp cap), so skin the layer leaves uncovered shows as skin.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../mannequin')); import mannequin as MQ  # noqa: E402  (the one mannequin: the creator head on the Blender body)
import argparse, gzip, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF, stage_cache as SC, stack_field as SFD  # noqa
MM = SF.MM
LAMBDA_SPLIT = 0.5


def lambdas(G, surf):
    from scipy.spatial import cKDTree
    C, gid, arc = [], [], []
    for k, g in enumerate(G):
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))] / MM
        q = surf.point(SF.unit(g - SF.CENTRE))
        C.append(q); gid.append(np.full(len(g), k)); arc.append(sl)
    C, gid, arc = np.concatenate(C), np.concatenate(gid), np.concatenate(arc)
    t = cKDTree(C)
    lam = np.full(len(C), np.nan)
    on = C[:, 2] > 0.35
    for i in np.where(on)[0]:
        j = np.array(t.query_ball_point(C[i], SFD.R_MM * MM))
        k = gid[i]
        o = j[gid[j] != k]
        if not len(o):
            continue
        first = {}
        for gg, aa in zip(gid[o], arc[o]):
            first[gg] = min(first.get(gg, 1e9), aa)
        lam[i] = np.mean(np.array(list(first.values())) < arc[i])
    per = np.array([np.nanmedian(lam[gid == k]) if np.isfinite(lam[gid == k]).any() else np.nan for k in range(len(G))])
    return lam, per


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('head'); ap.add_argument('out')
    ap.add_argument('--layer', default='inner', choices=('inner', 'outer', 'all'))
    ap.add_argument('--level', default='half_off_base'); ap.add_argument('--size', type=int, default=600)
    a = ap.parse_args()
    F, R, G, M, hpg = SFD.load(a.out, a.level)
    surf = SF.Surface(SF.load_head(a.head))
    lam, per = SC.cached(os.path.join(a.out, 'cache'), 'lambda-' + a.level, (SC.arr_key(*G), SFD.R_MM, SC.src_key(open(__file__).read())),
                         lambda: lambdas(G, surf))
    inner = per < LAMBDA_SPLIT
    sel = np.where(inner if a.layer == 'inner' else (np.ones(len(G), bool) if a.layer == 'all' else ~inner & np.isfinite(per)))[0]
    from PIL import Image
    import render as RD
    import ponytail_render as PR
    RD.HEAD_CLOUD = SF.load_head(a.head)
    RD.SCALP_F = None
    body = MQ.body_table()
    paths = np.array([PR.resample(G[i]) for i in sel])
    H = np.full(len(paths), hpg)
    row = []
    for az in (0, 45, 90, 180):
        cv = RD.Canvas(a.size, az, (-0.75, 0.75, -0.6, 1.2))
        bg, zb = RD.clay_backdrop(cv, surf, body, 'clay')
        row.append((RD.to_srgb(RD.render_hair(cv, paths, 'full', bg, zb, H)) * 255).astype(np.uint8))
    name = 'layer-%s-%s' % (a.layer, a.level)
    Image.fromarray(np.concatenate(row, 1)).save(os.path.join(a.out, name + '.png'))
    nz = R['N'][:, 2]
    rep = dict(layer=a.layer, guides=int(len(sel)), of=len(G), hairs=int(len(sel) * hpg),
               share=round(len(sel) / len(G), 2),
               roots_in_layer_by_region=dict(top=int((inner & (nz > 0.5)).sum()) if a.layer == 'inner' else None,
                                             below_top=int((inner & (nz <= 0.5)).sum()) if a.layer == 'inner' else None),
               root_z_median=round(float(np.median(R['P'][sel, 2])), 3), stages=SC.report())
    json.dump(rep, open(os.path.join(a.out, name + '.json'), 'w'), indent=1); print(json.dumps(rep))


if __name__ == '__main__':
    main()
