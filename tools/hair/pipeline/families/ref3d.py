"""Family 'ref3d': hair grown from a 3D reference model's hair cards (the messy low bun, CliffUnderside, CC BY 4.0;
tools/hair/updo3d). The cards are read as strands, fitted onto our head, and become the outer layer, the bun and
the loose wisps; the inner layer grows from our own scalp roots along the cards' flow. The order is the recipe's:

    provenance    gauge  every number flagged
    measure       stage  the reference's measured ratios (measure_ref.py's sheet) against the style's  -> reference
    field         stage  refguides.py: the cards as strands, fitted to our head (whole-skin fit)    -> ref_field
    field_gauges  gauge  the fit: ICP median and scale, the guides by part, the bun's size against the reference
    field_review  gate   John sees the fitted guides before any hair
    hair          stage  blender/hair/updo/guides.py --ref: the inner layer from our roots, every hair the cards stand
                         for (from their ink), the bun settled, wisps brushed onto the neck, kinks relaxed, no strand
                         over the eyes                                                              -> ref_hair
    hair_gauges   gauge  the strands themselves: kinks, eyes, nape stand-off, inner layer under the outer layer
    look          stage  blender/hair/updo/build.py: clay and colour-coded layer renders, side and back  -> figure
    look_gauges   gauge  which layer is in front in the layer render (tools/hair/updo3d/layer_front.py)

Each stage runs its tool in a fresh process with the style's constants bound onto refguides, reflayers and build
(VOCAB): the style file is the only place this style's numbers live."""
import json
import os

import numpy as np

from graph import Node, check, TYPES, _dir_has, _npz_has
from families import common as C

TYPES.setdefault('ref_field', _dir_has('refguides.npz', 'refguides.json', 'field.npz'))
TYPES.setdefault('ref_hair', _dir_has('guides.npz'))
TYPES.setdefault('ref_sheet', lambda p: None if p.endswith('.json') and os.path.exists(p) else 'not a ratios sheet (.json)')
TYPES.setdefault('look_dir', _dir_has('all-clay.png', 'all-layers.png'))
TYPES.setdefault('mesh', lambda p: None if p.endswith('.json.gz') and os.path.exists(p) else 'not a mesh export (.json.gz)')
TYPES.setdefault('model', lambda p: None if p.endswith('.glb') and os.path.exists(p) else 'not a .glb')
TYPES.setdefault('folder', lambda p: None if os.path.isdir(p) else 'not a folder')

MODS = ['scalp_field', 'refguides', 'reflayers', 'build']

VOCAB = [
    # reading the cards (refguides)
    ('cards.alpha_min', 'refguides', 'ALPHA_MIN', 'set', None),
    ('cards.loose_cover', 'refguides', 'LOOSE_COVER', 'set', None),
    ('cards.solid_cover', 'refguides', 'SOLID_COVER', 'set', None),
    ('cards.along_mm', 'refguides', 'ALONG_MM', 'set', None),
    ('cards.min_run_mm', 'refguides', 'MIN_RUN_MM', 'set', None),
    ('cards.wisp.ridge', 'refguides', 'WISP_RIDGE', 'set', None),
    ('cards.wisp.sep_mm', 'refguides', 'WISP_SEP_MM', 'set', None),
    ('cards.wisp.reach_mm', 'refguides', 'WISP_REACH_MM', 'set', None),
    ('cards.wisp.gap_mm', 'refguides', 'WISP_GAP_MM', 'set', None),
    ('cards.wisp.smooth_mm', 'refguides', 'WISP_SMOOTH_MM', 'set', None),
    ('cards.bun_wisp_min_mm', 'refguides', 'BUN_WISP_MIN_MM', 'set', None),
    # the fit onto our head
    ('fit.icp_iters', 'refguides', 'ICP_ITERS', 'set', None),
    ('fit.skin_sigma_mm', 'refguides', 'SKIN_SIGMA_MM', 'set', None),
    ('fit.skin_reach_mm', 'refguides', 'SKIN_REACH_MM', 'set', None),
    ('fit.skin_max_mm', 'refguides', 'SKIN_MAX_MM', 'set', None),
    ('fit.warp_sigma_rad', 'refguides', 'WARP_SIGMA', 'set', None),
    ('fit.warp_max_mm', 'refguides', 'WARP_MAX_MM', 'set', None),
    # the inner layer grown from our roots (reflayers.rooted)
    ('inner.step_mm', 'reflayers', 'STEP_MM', 'set', None),
    ('inner.max_mm', 'reflayers', 'MAX_MM', 'set', None),
    ('inner.flow_k', 'reflayers', 'K', 'set', None),
    ('inner.far_mm', 'reflayers', 'FAR_MM', 'set', None),
    ('inner.rise_mm', 'reflayers', 'RISE_MM', 'set', None),
    ('inner.layer_min', 'reflayers', 'LAYER_MIN', 'set', None),
    ('inner.smooth_mm', 'reflayers', 'SMOOTH_MM', 'set', None),
    ('inner.nape.line_z', 'reflayers', 'NAPE_LINE_Z', 'set', None),
    ('inner.nape.line', 'reflayers', 'NAPE_LINE', 'set', None),
    ('inner.nape.from_th', 'reflayers', 'NAPE_FROM_TH', 'set', None),
    ('inner.nape.full_th', 'reflayers', 'NAPE_FULL_TH', 'set', None),
    ('inner.nape.lift_mm', 'reflayers', 'NAPE_LIFT_MM', 'set', None),
    ('inner.bun_stop', 'reflayers', 'BUN_STOP', 'set', None),
    ('inner.bun_stop_under', 'reflayers', 'BUN_STOP_UNDER', 'set', None),
    ('inner.to_bun_reach', 'reflayers', 'TO_BUN_REACH', 'set', None),
    # every hair a card stands for
    ('hairs.drawn_mm', 'reflayers', 'HAIR_DRAWN_MM', 'set', None),
    ('hairs.shaft_mm', 'reflayers', 'SHAFT_MM', 'set', None),
    ('hairs.cap_cover', 'reflayers', 'CAP_COVER', 'set', None),
    ('hairs.end_stagger_mm', 'reflayers', 'END_STAGGER_MM', 'set', None),
    ('hairs.end_max_share', 'reflayers', 'END_MAX_SHARE', 'set', None),
    ('hairs.root_on_skin_mm', 'reflayers', 'ROOT_ON_SKIN_MM', 'set', None),
    ('bun.shells', 'reflayers', 'BUN_SHELLS', 'set', None),
    ('bun.settle_clear_mm', 'reflayers', 'SETTLE_CLEAR_MM', 'set', None),
    ('bun.settle_max_deg', 'reflayers', 'SETTLE_MAX_DEG', 'set', None),
    # the finish
    ('finish.brush.clear_mm', 'reflayers', 'BRUSH_CLEAR_MM', 'set', None),
    ('finish.brush.reach_mm', 'reflayers', 'BRUSH_REACH_MM', 'set', None),
    ('finish.brush.top_z', 'reflayers', 'BRUSH_TOP_Z', 'set', None),
    ('finish.brush.ramp_mm', 'reflayers', 'BRUSH_RAMP_MM', 'set', None),
    ('finish.brush.bun_fade', 'reflayers', 'BRUSH_BUN_FADE', 'set', None),
    ('finish.min_bend_mm', 'reflayers', 'MIN_BEND_MM', 'set', None),
    ('finish.eye_margin_mm', 'reflayers', 'EYE_MARGIN_MM', 'set', None),
    # how Blender draws each layer (build.REF, key by key)
    ('render.layers', 'build', 'REF', 'set', lambda v, st: dict(v, __merge__=True)),
]


def validate(style):
    errs = []
    for k in ('inputs.model', 'inputs.head', 'inputs.skin'):
        if not style.get(k, None):
            errs.append('%s: ref3d needs it' % k)
    return errs


def binder(style, code_root):
    sets, after, order = C.bindings(style, VOCAB)
    mods = [m for m in MODS if m in order] + [m for m in order if m not in MODS]
    paths = [os.path.join(code_root, 'tools', 'hair'), os.path.join(code_root, 'tools', 'hair', 'updo3d'),
             os.path.join(code_root, 'blender', 'hair', 'updo')]
    return lambda: dict(paths=paths, set=[[m, sets[m]] for m in mods if m in sets], derive=[],
                        after=[[m, after[m]] for m in mods if m in after])


HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRIVERS = os.path.join(HERE, 'drivers.py')


def _measure(ctx, ins, d):
    """measure_ref.py's sheet (ratios in head heights) against the style's reference.ratios."""
    sheet = json.load(open(ins['ref_sheet']))
    st = ctx.style
    tol = st.get('reference.tolerance', 0.005)
    checks, rows = [], {}
    for k, v in (st.get('reference.ratios', {}) or {}).items():
        sv = sheet.get(k)
        rows[k] = dict(style=v, sheet=sv)
        if isinstance(sv, (int, float)):
            checks.append(check('ratio %s' % k, dict(style=v, sheet=sv), abs(float(v) - float(sv)) <= tol, tol))
    p = os.path.join(d, 'reference.json')
    json.dump(dict(ratios=rows, checks=checks), open(p, 'w'), indent=1)
    return dict(outputs={'reference': p}, result=dict(checks=checks))


def _field(ctx, ins, d):
    out = os.path.join(d, 'out')
    rep = ctx.tool(d, DRIVERS + ':ref3d_field', kwargs=dict(model=ins['model'], head=ins['head'], skin=ins['skin'], out=out,
                   spacing_mm=ctx.style.get('cards.spacing_mm'), chin_y=ctx.style.get('fit.model_chin_y'),
                   cache=os.path.join(ctx.out, 'cache')), name='refguides')
    return dict(outputs={'ref_field': out}, result=dict(changed_from_default=rep['changed_from_default']))


def _field_gauges(ctx, ins, d):
    R = json.load(open(os.path.join(ins['ref_field'], 'refguides.json')))
    st = ctx.style
    f = R['skull_fit']; b = st.get('gauges.fit', {})
    ref = st.get('reference.ratios', {})
    bc = R['bun_centre_hh']
    checks = [
        check('fit: ICP median distance, mm', round(f.get('icp_median_mm', 99), 2), f.get('icp_median_mm', 99) <= b['icp_median_mm'], b['icp_median_mm']),
        check('fit: head pitch, deg', round(f.get('pitch_deg', 0), 1), abs(f.get('pitch_deg', 0)) <= b['pitch_abs_deg'], b['pitch_abs_deg']),
        check('guides by part', R['by_part'], min(R['by_part'].values()) > 0),
        check('bun centre above chin, HH', bc[2], abs(bc[2] - ref['bun_centre_above_chin']) <= b['bun_centre_tol_hh'],
              dict(ref=ref['bun_centre_above_chin'], tol=b['bun_centre_tol_hh'])),
    ]
    return dict(result=dict(checks=checks, fit=f, by_part=R['by_part'], bun_size_mm=R['bun_size_mm']))


def _hair(ctx, ins, d):
    out = os.path.join(d, 'out')
    rep = ctx.tool(d, DRIVERS + ':ref3d_hair', kwargs=dict(
        head=ins['head'], ratios=ins['ref_sheet'], refviews=ins['refviews'], out=out, ref=os.path.join(ins['ref_field'], 'refguides.npz'),
        skin=ins['skin'], roots=ctx.style.get('inner.roots'), cache=os.path.join(ctx.out, 'cache')), name='guides')
    return dict(outputs={'ref_hair': out}, result=dict(changed_from_default=rep['changed_from_default']))


def _turns(g):
    d = np.diff(g, axis=0); t = d / np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
    return np.degrees(np.arccos(np.clip((t[1:] * t[:-1]).sum(1), -1, 1)))


def _hair_gauges(ctx, ins, d):
    """On the strands, not a render: the worst turn per step, strands over an eye, the nape stand-off of the loose
    wisps (John 2026-12-07 'not brushing the neck'), and the inner layer under the outer one (John 'lying over')."""
    import json as _j, gzip
    from scipy.spatial import cKDTree
    st = ctx.style; b = st.get('gauges.hair', {})
    G = np.load(os.path.join(ins['ref_hair'], 'guides.npz'))
    L = {k: G[k] / 0.219 for k in ('cap', 'bun', 'free', 'under')}
    worst = {}
    for k in ('cap', 'free'):
        w = [float(_turns(g[np.isfinite(g[:, 0])]).max()) for g in L[k] if np.isfinite(g[:, 0]).sum() > 4]
        worst[k] = round(max(w), 1)
    import reflayers as RL
    over = {k: int(len(L[k]) - len(RL.clear_eyes(L[k])[0])) for k in ('cap', 'free')}
    # skin samples from the head mesh, normals from its faces
    import trimesh
    parts = _j.load(gzip.open(ins['skin']))['parts']
    m = trimesh.util.concatenate([trimesh.Trimesh(np.array(q['p']).reshape(-1, 3), np.array(q['f']).reshape(-1, 3), process=False) for q in parts])
    S, fi = trimesh.sample.sample_surface(m, 200000, seed=1); S = np.asarray(S); N = m.face_normals[fi]; ts = cKDTree(S)
    bc = G['bun_centre'] / 0.219; br = float(G['bun_radius']) / 0.219

    def height(P):
        P = P.reshape(-1, 3); P = P[np.isfinite(P[:, 0])]
        _, i = ts.query(P); return P, ((P - S[i]) * N[i]).sum(1) * 219
    P, h = height(L['free'])
    nape = (P[:, 2] < st.get('finish.brush.top_z')) & (P[:, 1] > 0.10) & (np.linalg.norm(P - bc, axis=1) > br)
    p90 = float(np.percentile(h[nape], 90)) if nape.any() else 0.0
    # inner under outer: in 6 mm skin cells both layers cross, the inner's median height below the outer's
    def cells(P, h):
        _, i = ts.query(P); c = np.floor(S[i] * 219 / 6).astype(np.int64); k = (c[:, 0] * 1000003 + c[:, 1] * 1009 + c[:, 2])
        o = np.argsort(k); k = k[o]; hh = h[o]; u, s0 = np.unique(k, return_index=True); e = np.r_[s0[1:], len(k)]
        return {int(a): float(np.median(hh[x:y])) for a, x, y in zip(u, s0, e) if y - x >= 3}
    Pc, hc = height(L['cap']); Pu, hu = height(L['under'])
    A, B = cells(Pu, hu), cells(Pc, hc); ks = [k for k in A if k in B]
    under_below = float(np.mean([A[k] < B[k] for k in ks])) if ks else 0.0
    checks = [
        check('worst turn per step, deg (outer, loose)', worst, max(worst.values()) <= b['worst_turn_deg'], b['worst_turn_deg']),
        check('strands over an eye', over, sum(over.values()) == 0, 0),
        check('loose wisps off the nape skin, p90 mm', round(p90, 2), p90 <= b['nape_p90_mm'], b['nape_p90_mm']),
        check('inner layer under the outer, share of cells', round(under_below, 3), under_below >= b['inner_under_share'], b['inner_under_share']),
    ]
    return dict(result=dict(checks=checks))


def _look(ctx, ins, d):
    out = os.path.join(d, 'out')
    rep = ctx.tool(d, DRIVERS + ':ref3d_look', kwargs=dict(guides=os.path.join(ins['ref_hair'], 'guides.npz'), out=out,
                   refviews=ins['refviews'], anchor=ins['anchor'], views=ctx.style.get('look.views'),
                   size=ctx.style.get('look.size'), samples=ctx.style.get('look.samples')), name='build')
    return dict(outputs={'look_dir': out}, result=dict(changed_from_default=rep['changed_from_default']))


def _look_gauges(ctx, ins, d):
    import glob
    b = ctx.style.get('gauges.look', {})
    rows, checks = {}, []
    from PIL import Image
    for v in ctx.style.get('look.views').split(','):
        f = sorted(glob.glob(os.path.join(ins['look_dir'], 'cache', 'all-%s-layers-*.png' % v)), key=os.path.getmtime)
        if not f:
            continue
        I = np.asarray(Image.open(f[-1]).convert('RGB')).astype(float)
        hair = (I.max(2) - I.min(2)) > 60; r, g, bb = I[..., 0], I[..., 1], I[..., 2]
        inner = hair & (bb > r) & (bb > g); outer = hair & (r > bb) & (r > g) & ~(g > 0.72 * r)
        sh = float(inner.sum() / max(1, inner.sum() + outer.sum()))
        rows[v] = round(sh, 3)
        checks.append(check('inner layer in front, %s' % v, round(sh, 3), sh <= b['inner_front_max'], b['inner_front_max']))
    return dict(result=dict(checks=checks, inner_front=rows))


def graph(style, code_root, roots):
    errs = validate(style)
    if errs:
        raise ValueError('the ref3d family cannot build this style:\n  ' + '\n  '.join(errs))
    R = lambda k: style.resolve_path(style.get(k, None), roots)      # noqa: E731
    inputs = {'model': R('inputs.model'), 'head': R('inputs.head'), 'skin': R('inputs.skin'),
              'ref_sheet': R('inputs.reference'), 'refviews': R('inputs.refviews'), 'anchor': R('inputs.anchor')}
    nodes = [C.provenance_node(),
             Node('measure', 'stage', _measure, inputs=['ref_sheet'], outputs={'reference': 'reference'}, params=['reference'],
                  doc='the reference\'s measured ratios against the style\'s'),
             Node('field', 'stage', _field, inputs=['model', 'head', 'skin'], outputs={'ref_field': 'ref_field'},
                  params=['cards', 'fit', 'tools'], doc='refguides.py: the cards as strands, fitted to our head'),
             Node('field_gauges', 'gauge', _field_gauges, inputs=['ref_field'], params=['gauges', 'reference']),
             C.gate_node('field', 'ref_field', ['field.png']),
             Node('hair', 'stage', _hair, inputs=['head', 'ref_sheet', 'refviews', 'ref_field', 'skin'], outputs={'ref_hair': 'ref_hair'},
                  params=['inner', 'hairs', 'bun', 'finish', 'tools'], doc='guides.py --ref: every hair, settled, brushed, relaxed'),
             Node('hair_gauges', 'gauge', _hair_gauges, inputs=['ref_hair', 'skin'], params=['gauges', 'finish']),
             Node('look', 'stage', _look, inputs=['ref_hair', 'refviews', 'anchor'], outputs={'look_dir': 'look_dir'},
                  params=['render', 'look', 'tools'], doc='build.py: clay and colour-coded layer renders'),
             Node('look_gauges', 'gauge', _look_gauges, inputs=['look_dir'], params=['gauges', 'look'])]
    return inputs, nodes
