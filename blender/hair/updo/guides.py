"""Guides for Blender's hair tools, from the updo's cached build stages (no strands grown here).

    UPDO_ROOTS=16000 python3 blender/hair/updo/guides.py HEAD.json.gz RATIOS.json REF_VIEWS OUT_DIR --cache DIR

Writes OUT/guides.npz, in metres (1 head height = 0.219 m), z up, face toward -y:
  cap       (n, m, 3)   the combed cap lines, scalp root to the tie (every root; Blender duplicates and clumps them)
  bun       (g, k, 3)   BUN_GUIDES guides spread evenly THROUGH the rope's section (a sunflower, not a skin of locks),
                        from the tie, up the tied column, over on to the rope, wound to its end
  free      (f, k, 3)   fringe, face locks and nape wisps, NaN padded
  head_v/head_f, body_v/body_f   the head and the mannequin as meshes (the cloud's radius-by-direction surface)
  tie, bun_centre, bun_radius
The whole export is one cached stage keyed on the build's arrays and this code.
"""
import json, math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, 'tools', 'hair', 'updo3d')); sys.path.insert(0, os.path.join(ROOT, 'tools', 'hair'))
import updo3d as U            # noqa: E402
import strands as ST          # noqa: E402
import stage_cache as SC      # noqa: E402
import scalp_field as SF      # noqa: E402
import render as RD           # noqa: E402

M_PER_HH = SF.HH_MM / 1000.0
BUN_GUIDES = 91               # hexagonal number: an even sunflower through the section
STEP_MM = 2.0
GUIDE_REACH = 0.85            # the outermost guides at 0.85 of the section: Blender's duplicates (3.6 mm round each guide)
                              # then end on the measured ball; at 0.97 the bun rendered 113 mm across against 98


def bun_guides(bun, pl, n=BUN_GUIDES):
    X, T, rdir, mdir, s = ST.coil_frame(bun)
    r_rope = math.sqrt(bun['info']['a'] * bun['info']['b'])
    twist = math.tan(math.radians(ST.TWIST_DEG)) / (2 * math.pi * r_rope)
    G, axis, e1, e2 = pl['G'], bun['axis'], bun['e1'], bun['e2']
    q = np.arange(0, s[-1], STEP_MM)
    at = lambda A: np.stack([np.interp(q, s, A[:, k]) for k in range(3)], 1)
    Xc, Rd, Md = at(X), U.unit(at(rdir)), U.unit(at(mdir))
    aa, bb = np.interp(q, s, bun['a']), np.interp(q, s, bun['b'])
    Rmm = np.linalg.norm(Xc - bun['Cb'], axis=1) * U.HH_MM
    r_tie = bun['info']['r_tie']; Dc = ST.COLUMN * 2 * bun['info']['b']
    zc = np.arange(0, Dc, STEP_MM)
    out = []
    for i in range(n):
        rho = math.sqrt((i + 0.5) / n) * GUIDE_REACH
        psi = i * math.pi * (3 - math.sqrt(5))
        ph = psi + 2 * math.pi * twist * q
        coil = U.wrap_section(Xc, Rd, Md, Rmm, aa, bb, rho * np.cos(ph), rho * np.sin(ph))
        phc = psi - 2 * math.pi * twist * (Dc - zc)
        col = G[None] + axis[None] * zc[:, None] * U.MM + (np.outer(np.cos(phc), e1) + np.outer(np.sin(phc), e2)) * (rho * r_tie * U.MM)
        t = np.linspace(0, 1, 10)[1:-1, None]
        p0, p2 = col[-1], coil[0]; p1 = p0 + (p2 - p0) * 0.5 + axis * 0.004
        br = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
        out.append(np.r_[col, br, coil])
    return np.array(out)


def head_mesh(surf, nlat=140, nlon=280):
    """The head as a lat-long mesh of the radius-by-direction surface, down to 35 deg below the skull's centre."""
    lat = np.linspace(math.pi / 2, -0.62, nlat); lon = np.linspace(-math.pi, math.pi, nlon, endpoint=False)
    la, lo = np.meshgrid(lat, lon, indexing='ij')
    Ud = np.c_[(np.cos(la) * np.cos(lo)).ravel(), (np.cos(la) * np.sin(lo)).ravel(), np.sin(la).ravel()]
    V = surf.point(Ud)
    i, j = np.meshgrid(np.arange(nlat - 1), np.arange(nlon), indexing='ij')
    a = (i * nlon + j).ravel(); b = (i * nlon + (j + 1) % nlon).ravel(); c = ((i + 1) * nlon + (j + 1) % nlon).ravel(); d = ((i + 1) * nlon + j).ravel()
    Fq = np.c_[a, b, c, d]
    return V, Fq[(V[Fq][:, :, 2] > 0.2).all(1)]      # below the jaw the radius-by-direction surface is not the skin


def body_mesh(body):
    P, _ = RD.body_points(body, da=2, dzs=2)
    nth = body['na'] * 2; nz = len(P) // nth
    i, j = np.meshgrid(np.arange(nz - 1), np.arange(nth), indexing='ij')
    a = (i * nth + j).ravel(); b = (i * nth + (j + 1) % nth).ravel(); c = ((i + 1) * nth + (j + 1) % nth).ravel(); d = ((i + 1) * nth + j).ravel()
    return P, np.c_[a, d, c, b]


def pad(lists):
    n = max(len(p) for p in lists)
    A = np.full((len(lists), n, 3), np.nan)
    for i, p in enumerate(lists):
        A[i, :len(p)] = p
    return A


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('ratios'); ap.add_argument('refviews'); ap.add_argument('out'); ap.add_argument('--cache', required=True)
    ap.add_argument('--ref', default=None, help='refguides.npz: take the hair guides from the reference model\'s cards')
    ap.add_argument('--front', default=None, help="'guides': the front regroomed from guide curves, grown by Blender's Interpolate Hair Curves (front_guides.py); 'bangs': the earlier per-hair build (front_style.py, rejected); 'lift': the existing front hair lifted in place, no hair added")
    ap.add_argument('--head-mesh', default=None, help='the creator\'s skin as a mesh (tools/hair/updo3d/head_mesh_export.cjs): the head drawn under the hair')
    a = ap.parse_args()
    os.environ['UPDO_STAGES_ONLY'] = '1'
    sys.argv = [sys.argv[0], a.head, a.ratios, a.refviews, a.out, '--cache', a.cache]
    U.main(); S = U.LAST
    def build():
        hv, hf = head_mesh(S['surf']); bv, bf = body_mesh(S['body'])
        free = [np.asarray(p) for p in list(S['fringe']) + list(S['locks']) + list(S['wisps'])]
        return dict(cap=S['cap']['lines'] * M_PER_HH, bun=bun_guides(S['bun'], S['pl']) * M_PER_HH, free=pad(free) * M_PER_HH,
                    head_v=hv * M_PER_HH, head_f=hf, low_pts=S['cloud'][S['cloud'][:, 2] <= 0.22] * M_PER_HH, body_v=bv * M_PER_HH, body_f=bf, tie=S['pl']['G'] * M_PER_HH,
                    bun_centre=S['bun']['Cb'] * M_PER_HH, bun_radius=S['bun']['info']['Rs'] / 1000.0)
    key = ['low_pts', SC.fn_key(bun_guides), SC.fn_key(head_mesh), SC.fn_key(body_mesh), BUN_GUIDES, STEP_MM, GUIDE_REACH, ST.TWIST_DEG, ST.COLUMN,
           SC.arr_key(S['cap']['lines'], S['bun']['X'], S['bun']['a'], S['bun']['b'])]
    d = SC.cached(a.cache, 'blender_guides', key, build)
    os.makedirs(a.out, exist_ok=True)
    d = dict(d); d['preset'] = 'invented'
    if a.ref:
        # the hair from the reference model's own cards (tools/hair/updo3d/refguides.py): cap, bun and loose strands
        # replace the invented ones; the head and body meshes stay ours
        import reflayers as RL
        Rg = np.load(a.ref); g = Rg['guides']; part = Rg['part']; bc = Rg['bun_centre']; br = float(Rg['bun_radius'])
        def layers():
            # the flow from the SOLID cards only: wisps lie across the main flow (baby hairs, face strands)
            Q, T, Hh = RL.flow_samples(g[(part == 0) & Rg['solid']], bc, S['surf'])
            hl = SF.make_hairline(SF.landmarks(S['surf']))[0]
            nape = RL.nape_roots(S['cap']['roots'], S['surf'], hl)
            roots = np.r_[S['cap']['roots'], nape]; tb = np.r_[np.zeros(len(S['cap']['roots']), bool), np.ones(len(nape), bool)]
            under, lam = RL.rooted(roots, S['surf'], Q, T, Hh, bc, br, to_bun=tb)
            return dict(under=under, lam=lam, n_nape=len(nape))
        Ly = SC.cached(a.cache, 'blender_ref_layers', [SC.arr_key(g, part, Rg['solid'].astype(float), S['cap']['roots']), RL.STEP_MM, RL.MAX_MM, RL.K, RL.FAR_MM, RL.RISE_MM,
                                                      RL.LAYER_MIN, RL.SMOOTH_MM, RL.NAPE_LINE_Z, RL.NAPE_LINE, RL.NAPE_FROM_TH, RL.NAPE_FULL_TH, RL.BUN_STOP, RL.BUN_STOP_UNDER, RL.TO_BUN_REACH, RL.NAPE_LIFT_MM,
                                                      SC.fn_key(RL.flow_samples), SC.fn_key(RL.rooted), SC.fn_key(RL.nape_roots), SC.fn_key(SF.make_hairline)], layers)
        # every hair a card stands for, counted from the card's own ink (refguides card_ink), ends staggered as the
        # cards' are; Blender then only clumps, adds noise and gives the profile (build.py REF dup 0)
        ink = Rg['card_ink_mm2']
        skin_pts = skin_nrm = None; skin_key = None
        if a.head_mesh:
            import gzip, hashlib, trimesh
            Ps, Fs, n0 = [], [], 0
            for o0 in json.load(gzip.open(a.head_mesh))['parts']:
                v_ = np.array(o0['p']).reshape(-1, 3); Ps.append(v_); Fs.append(np.array(o0['f']).reshape(-1, 3) + n0); n0 += len(v_)
            mm_ = trimesh.Trimesh(np.concatenate(Ps), np.concatenate(Fs), process=False)
            rs = np.random.RandomState(4); np.random.seed(4)
            skin_pts, fi = trimesh.sample.sample_surface(mm_, 200000, seed=4)   # seeded (b55, d16): trimesh draws from its own generator, not np.random, so every rebuild moved the locks up to 23 mm; skin_pts = np.asarray(skin_pts); skin_nrm = mm_.face_normals[fi]
            skin_key = hashlib.sha1(open(a.head_mesh, 'rb').read()).hexdigest()
        def hairs():
            out = {}
            for nm, p_ in (('cap', 0), ('bun', 1), ('free', 2)):
                m = part == p_; kw = dict(width_mm=RL.SHAFT_MM, cover=RL.CAP_COVER) if nm == 'cap' else {}
                out[nm] = RL.card_hairs(g[m], Rg['card'][m], ink, S['surf'], seed=11 + p_, **kw)[0]
            out['bun'] = RL.bun_shells(out['bun'], bc)
            if skin_pts is not None:
                out['bun'], out['settle'] = RL.settle_bun(out['bun'], skin_pts, skin_nrm, bc)
                out['free'], nm_ = RL.brush_neck(out['free'], skin_pts, skin_nrm); out['settle'] = dict(out['settle'], free_brushed=nm_)
                out['bun'], nb_ = RL.brush_neck(out['bun'], skin_pts, skin_nrm, bun=(bc, br), down_only=True); out['settle'] = dict(out['settle'], bun_brushed=nb_)
                out['under'], nu_ = RL.brush_neck(Ly['under'], skin_pts, skin_nrm, bun=(bc, br), down_only=True); out['settle'] = dict(out['settle'], under_brushed=nu_)
            for nm in ('cap', 'free'):
                out[nm], nk_, wk_ = RL.relax_kinks(out[nm]); out.setdefault('settle', {})['kinks_' + nm] = dict(strands=nk_, worst_deg=wk_)
            for nm in ('cap', 'free'):
                out[nm], ne_ = RL.clear_eyes(out[nm]); out.setdefault('settle', {})['over_eye_' + nm] = ne_
            return out
        Hc = SC.cached(a.cache, 'blender_ref_hairs', [SC.arr_key(g, part, ink, Rg['card'].astype(float)), RL.HAIR_DRAWN_MM, RL.SHAFT_MM, RL.CAP_COVER, RL.END_STAGGER_MM, RL.END_MAX_SHARE,
                                                      RL.ROOT_ON_SKIN_MM, RL.BUN_SHELLS, SC.fn_key(RL.card_hairs), SC.fn_key(RL.bun_shells), SC.fn_key(RL.settle_bun), RL.SETTLE_CLEAR_MM, RL.SETTLE_MAX_DEG, SC.fn_key(RL.brush_neck), 'free-no-bun-bun-spokes', SC.fn_key(RL.relax_kinks), RL.MIN_BEND_MM, SC.fn_key(RL.clear_eyes), RL.EYE_MARGIN_MM, RL.BRUSH_CLEAR_MM, RL.BRUSH_REACH_MM, RL.BRUSH_TOP_Z, RL.BRUSH_RAMP_MM, RL.BRUSH_BUN_FADE, SC.arr_key(Ly['under']), skin_key], hairs)
        Hc = dict(Hc)
        Hc['free'], nl_ = RL.clear_crown_loops(Hc['free'])        # (cheap, after the cached stage: it rebuilds nothing before it)
        print('crown loops removed from free:', nl_)
        Hc['free'], nk_, nc_ = RL.thin_cheek_wisps(Hc['free'])
        print('cheek wisps: %d kept long, %d cut above the eye' % (nk_, nc_))
        if a.front == 'bangs':
            # the messy bun with bangs (John 2026-12-07, the hairstyle sheet's panel 10): curtain bangs from a fringe
            # section at the part, framing locks from the temples (tools/hair/updo3d/front_style.py, measured ratios)
            import front_style as FS
            Hc['under'] = Hc.get('under', Ly['under'])
            fk = [SC.fn_key(FS.restyle), SC.fn_key(FS.bangs), SC.fn_key(FS.locks), SC.fn_key(FS.fringe_section),
                  SC.src_key(open(FS.__file__).read()), SC.arr_key(Hc['cap'][:, 0], Hc['under'][:, 0], Hc['free']), skin_key]
            Hf, rep_ = SC.cached(a.cache, 'blender_front_bangs', fk,
                                 lambda: FS.restyle({k: Hc[k] for k in ('cap', 'under', 'free')}, Hc['cap'][:, 0], S['surf'], skin_pts))
            Hc.update(Hf); print('front restyle:', rep_)
            d.update(bangs=Hf['bangs'] * M_PER_HH, locks=Hf['locks'] * M_PER_HH)
        d.update(cap=Hc['cap'] * M_PER_HH, under=Hc.get('under', Ly['under']) * M_PER_HH, bun=Hc['bun'] * M_PER_HH, free=Hc['free'] * M_PER_HH,
                 bun_centre=bc * M_PER_HH, bun_radius=br * M_PER_HH, preset='ref')
        print('bun settle:', Hc.get('settle'))
        print('rooted under-layer hairs:', len(Ly['under']), 'of', len(S['cap']['roots']), '+', Ly.get('n_nape'), 'nape roots;', {k: len(v) for k, v in Hc.items() if k != 'settle'}, 'card hairs')
    if a.ref and a.front == 'guides':
        # the front regroomed the way a Blender groom is (John 2026-12-07, "read how to lift hair in blender"): guide
        # curves with the lift in their shape, combed away from the part; build.py grows the hair from them with
        # Interpolate Hair Curves, parted by the patch's islands (tools/hair/updo3d/front_guides.py)
        import front_guides as FG, front_style as FS
        Hc['under'] = Hc.get('under', Ly['under'])
        fk = [SC.src_key(open(FG.__file__).read()), SC.src_key(open(FS.__file__).read()), SC.arr_key(Hc['cap'][:, 0], Hc['under'][:, 0], Hc['free']), skin_key]
        Hf, rep_ = SC.cached(a.cache, 'blender_front_guides', fk, lambda: FG.restyle({k: Hc[k] for k in ('cap', 'under', 'free')}, S['surf'], skin_pts))
        print('front guides:', rep_)
        for k in ('cap', 'under', 'free', 'locks', 'front_guides', 'front_v'):
            d[k] = Hf[k] * M_PER_HH
        d.update(front_island=Hf['front_island'], front_vi=Hf['front_vi'], front_f=Hf['front_f'], front_density=Hf['front_count'] / (Hf['front_area'] * M_PER_HH ** 2))
    if a.ref and a.front == 'lift':
        # no new hair (John 2026-12-07 on b34, "Don't add new hair lift up the existing hair"): the cap's own front
        # hairs keep their roots, lines and lengths and are lifted onto one smooth sheet (front_guides.sheet_lift; the
        # per-hair lift_existing of b35 was ragged, d08), the fringe's hairs combed into bangs that run into the locks
        import front_guides as FG, front_style as FS
        Hc['under'] = Hc.get('under', Ly['under'])
        fk = ['lift', SC.src_key(open(FG.__file__).read()), SC.src_key(open(FS.__file__).read()), SC.arr_key(Hc['cap'], Hc['under'][:, 0], Hc['free']), skin_key]
        Hf, rep_ = SC.cached(a.cache, 'blender_front_smooth18', fk, lambda: FG.lift_existing_smooth({k: Hc[k] for k in ('cap', 'under', 'free')}, S['surf'], skin_pts))
        print('front lift:', rep_)
        for k in ('cap', 'under', 'free', 'locks', 'capfront'):
            if k in Hf:
                d[k] = Hf[k] * M_PER_HH
        for k in ('lock_guides', 'lock_roots'):
            if k in Hf:
                d[k] = Hf[k] * M_PER_HH
        for k in ('lock_guide_side', 'lock_root_side', 'lock_fly'):
            if k in Hf:
                d[k] = Hf[k]
    if a.head_mesh:
        # the head drawn under the hair is the creator's own skin, ears and eyes, triangle for triangle. The
        # radius-by-direction mesh stops at the jaw and the rest was the export's every-5th points drawn as beads:
        # John on b07, "fix the model, what's going on with the face".
        import gzip
        V, F, n0 = [], [], 0
        for o in json.load(gzip.open(a.head_mesh))['parts']:
            v = np.array(o['p'], float).reshape(-1, 3); V.append(v); F.append(np.array(o['f'], int).reshape(-1, 3) + n0); n0 += len(v)
        d['head_v'] = np.concatenate(V) * M_PER_HH; d['head_f'] = np.concatenate(F); d.pop('low_pts', None)
    np.savez_compressed(os.path.join(a.out, 'guides.npz'), **d)
    print({k: np.shape(v) for k, v in d.items()})


if __name__ == '__main__':
    main()
