"""Strand guides from a reference hairstyle's hair cards, fitted to our head.

    python3 tools/hair/updo3d/refguides.py MODEL.glb HEAD.json.gz OUT_DIR --hair geo_Hair --head geo_Head_M_Head
                                           [--chin-y 1.567] [--spacing-mm 2.5] [--cache DIR]

A hair card is a strip textured from a strand atlas: in UV the strands run along v, root at low v, and the texture's
alpha says where there is hair. So the artist's own strand paths are the card's iso-u lines, cut where alpha is empty:

  1. parse     the model's hair mesh (positions, faces, UVs, the atlas's alpha) and its head mesh, node transforms
               applied; pieces = connected cards (vertices welded by position);
  2. guides    per card, lines of constant u every --spacing-mm across the card, sampled every 2 mm along v, each
               sample placed in 3D through the UV triangle that holds it, kept where alpha > ALPHA_MIN (runs >= 18 mm);
  3. fit       model frame (y up, face +z, metres) to ours (z up, face -y, head heights): scale by crown to chin, the
               front-back shift that best matches the two skulls' radius by direction; then every point is moved
               along its direction from the skull's centre by (our skull radius - the model's), so cards that lie on
               the model's scalp lie on ours. A card standing off the head (the bun) moves as a rigid body by the
               shift at its own middle, so its shape is untouched;
  4. parts     bun = cards whose middle lies in the ball round the bun (found as the hair far behind the skull);
               loose = cards whose atlas region is wispy (alpha cover < LOOSE_COVER); cap = the rest.

Writes OUT/refguides.npz: guides (n, m, 3) in head heights, NaN padded, root first; card (n,) the card each came from;
part (n,) 0 cap, 1 bun, 2 loose; bun_centre, bun_radius; fit numbers. OUT/refguides.json has counts and the fit's
residuals. Each stage is cached on the files' bytes and its own code.
"""
import gzip
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import stage_cache as SC      # noqa: E402
import scalp_field as SF      # noqa: E402

ALPHA_MIN = 0.35
LOOSE_COVER = 0.45
ALONG_MM = 2.0
MIN_RUN_MM = 18.0        # shorter runs are an iso-u line crossing curved wisps in the atlas, not a strand (they drew as zigzags)


def parse(path, hair, head):
    import trimesh
    sc = trimesh.load(path, process=False)
    out = {}
    for node in sc.graph.nodes_geometry:
        T, gname = sc.graph[node]
        g = sc.geometry[gname]
        v = np.asarray(g.vertices, float) @ T[:3, :3].T + T[:3, 3]
        if hair in gname and 'hair' not in out:
            tex = np.asarray(g.visual.material.baseColorTexture.convert('RGBA'), float)[..., 3] / 255.0
            out['hair'] = dict(V=v, F=np.asarray(g.faces, int), UV=np.asarray(g.visual.uv, float), alpha=tex)
        if head in gname:
            m = trimesh.Trimesh(v, np.asarray(g.faces, int), process=False)
            out['head'] = np.asarray(m.sample(120000, seed=1) if 'seed' in m.sample.__code__.co_varnames else m.sample(120000))
            out['head_top'] = float(v[:, 1].max())
    return out


def card_guides(H, spacing_mm):
    V, F, UV, alpha = H['V'], H['F'], H['UV'], H['alpha']
    size = float(np.linalg.norm(V.max(0) - V.min(0)))
    q = np.round(V / (1e-5 * size)).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True); inv = inv.reshape(-1)
    E = np.r_[inv[F[:, [0, 1]]], inv[F[:, [1, 2]]], inv[F[:, [2, 0]]]]
    n = inv.max() + 1
    A = sparse.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    k, lab = csgraph.connected_components(A + A.T, directed=False)
    flab = lab[inv[F[:, 0]]]
    Ht, Wt = alpha.shape
    def alpha_at(u, v):
        return alpha[np.clip(((1 - v) * Ht).astype(int), 0, Ht - 1), np.clip((u * Wt).astype(int), 0, Wt - 1)]
    guides, card, cover = [], [], []
    for c in range(k):
        f = F[flab == c]
        if len(f) < 2:
            continue
        a, b, d = UV[f[:, 0]], UV[f[:, 1]], UV[f[:, 2]]
        pa, pb, pd = V[f[:, 0]], V[f[:, 1]], V[f[:, 2]]
        e1, e2 = b - a, d - a
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        ok = np.abs(det) > 1e-12
        if ok.sum() < 2:
            continue
        a, e1, e2, det, pa, pb, pd = a[ok], e1[ok], e2[ok], det[ok], pa[ok], pb[ok], pd[ok]
        # metres per unit of u and of v on this card (area weighted)
        dPdu = ((pb - pa) * e2[:, 1:2] - (pd - pa) * e1[:, 1:2]) / det[:, None]
        dPdv = (-(pb - pa) * e2[:, 0:1] + (pd - pa) * e1[:, 0:1]) / det[:, None]
        w = np.abs(det)
        mu = float((np.linalg.norm(dPdu, axis=1) * w).sum() / w.sum()); mv = float((np.linalg.norm(dPdv, axis=1) * w).sum() / w.sum())
        uv = np.r_[a, a + e1, a + e2]
        u0, u1, v0, v1 = uv[:, 0].min(), uv[:, 0].max(), uv[:, 1].min(), uv[:, 1].max()
        nu = max(1, int(round((u1 - u0) * mu * 1000 / spacing_mm))); nv = max(4, int((v1 - v0) * mv * 1000 / ALONG_MM))
        us = u0 + (np.arange(nu) + 0.5) / nu * (u1 - u0); vs = np.linspace(v0 + 1e-4, v1 - 1e-4, nv)
        uu, vv = np.meshgrid(us, vs, indexing='ij'); pts = np.c_[uu.ravel(), vv.ravel()]
        # the triangle holding each sample (barycentric, all pairs: cards are small)
        P = np.full((len(pts), 3), np.nan)
        for s0 in range(0, len(pts), 4000):
            p = pts[s0:s0 + 4000]
            r = p[:, None, :] - a[None]
            l1 = (r[..., 0] * e2[None, :, 1] - r[..., 1] * e2[None, :, 0]) / det[None]
            l2 = (-r[..., 0] * e1[None, :, 1] + r[..., 1] * e1[None, :, 0]) / det[None]
            inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l1 + l2 <= 1 + 1e-6)
            hit = inside.any(1); t = inside.argmax(1)
            i = np.flatnonzero(hit); ti = t[i]
            P[s0 + i] = pa[ti] + (pb[ti] - pa[ti]) * l1[i, ti][:, None] + (pd[ti] - pa[ti]) * l2[i, ti][:, None]
        P = P.reshape(nu, nv, 3); al = alpha_at(uu, vv)
        cover.append(float((al > ALPHA_MIN).mean()))
        keep = (al > ALPHA_MIN) & np.isfinite(P[..., 0])
        step = (v1 - v0) * mv * 1000 / nv
        for j in range(nu):
            kk = keep[j]; edges = np.flatnonzero(np.diff(np.r_[0, kk.astype(int), 0]))
            for s_, e_ in zip(edges[::2], edges[1::2]):
                if (e_ - s_) * step >= MIN_RUN_MM and e_ - s_ >= 3:
                    guides.append(P[j, s_:e_]); card.append(len(cover) - 1)
    return guides, np.array(card), np.array(cover)


def to_ours(P, chin_y, scale, dy):
    return np.c_[P[:, 0] * scale, -P[:, 2] * scale + dy, (P[:, 1] - chin_y) * scale]


def fit(head_pts, head_top, chin_y, our_cloud):
    """Scale by crown to chin; the front-back shift that makes the two skulls' radius by direction agree best."""
    scale = 1.0 / (head_top - chin_y)
    ours = SF.Surface(our_cloud)
    k = np.arange(4000) + 0.5; z = 1 - 2 * k / 4000; aa = np.pi * (1 + 5 ** 0.5) * k
    Ud = np.c_[np.sqrt(1 - z * z) * np.cos(aa), np.sqrt(1 - z * z) * np.sin(aa), z]
    Ud = Ud[(Ud[:, 2] > -0.1) & (Ud[:, 1] > -0.3)]                  # the hair-bearing skull: top, sides, back
    ro = ours.radius(Ud)
    best = None
    for dy in np.arange(-0.15, 0.2501, 0.005):
        R = SF.Surface(to_ours(head_pts, chin_y, scale, dy))
        dr = ro - R.radius(Ud)
        if best is None or dr.std() < best[1]:
            best = (float(dy), float(dr.std()), float(dr.mean()), R)
    return scale, best[0], dict(rms_mm=best[1] * SF.HH_MM, mean_mm=best[2] * SF.HH_MM), ours, best[3]


def warp(guides, card, ours, ref, bun_cards):
    """Move every point along its direction from the skull's centre by the two skulls' difference there; the bun's
    cards move together, by the difference at the bun's own direction."""
    out = []
    allp = np.concatenate([g for g, c in zip(guides, card) if c in bun_cards]) if len(bun_cards) else None
    rigid = None
    if allp is not None:
        ub = SF.unit((allp.mean(0) - SF.CENTRE)[None])
        rigid = ub[0] * float(ours.radius(ub)[0] - ref.radius(ub)[0])
    for g, c in zip(guides, card):
        if c in bun_cards:
            out.append(g + rigid); continue
        q = g - SF.CENTRE; u = SF.unit(q)
        ue = u.copy(); ue[:, 2] = np.maximum(ue[:, 2], -0.45); ue = SF.unit(ue)
        out.append(g + u * (ours.radius(ue) - ref.radius(ue))[:, None])
    return out, rigid


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('model'); ap.add_argument('our_head'); ap.add_argument('out')
    ap.add_argument('--hair', default='geo_Hair'); ap.add_argument('--head', default='geo_Head_M_Head')
    ap.add_argument('--chin-y', type=float, default=1.567); ap.add_argument('--spacing-mm', type=float, default=2.5)
    ap.add_argument('--cache', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'cache'); os.makedirs(cache, exist_ok=True)
    fkey = hashlib.sha1(open(a.model, 'rb').read()).hexdigest(); hkey = hashlib.sha1(open(a.our_head, 'rb').read()).hexdigest()
    t0 = time.time()
    M = SC.cached(cache, 'refg_parse', [fkey, a.hair, a.head, SC.fn_key(parse)], lambda: parse(a.model, a.hair, a.head))
    guides, card, cover = SC.cached(cache, 'refg_guides', [fkey, a.hair, a.spacing_mm, ALPHA_MIN, ALONG_MM, MIN_RUN_MM, SC.fn_key(card_guides)],
                                    lambda: card_guides(M['hair'], a.spacing_mm))
    cloud = SF.load_head(a.our_head)
    def do_fit():
        scale, dy, res, ours, ref = fit(M['head'], M['head_top'], a.chin_y, cloud)
        g0 = [to_ours(g, a.chin_y, scale, dy) for g in guides]
        # the bun: the hair standing more than 25 mm off the model's skull, behind and below the skull's centre
        mid = np.array([g.mean(0) for g in g0]); q = mid - SF.CENTRE; u = SF.unit(q)
        off = (np.linalg.norm(q, axis=1) - ref.radius(u)) * SF.HH_MM
        far = (off > 25) & (mid[:, 1] > 0.2) & (mid[:, 2] < 0.45)
        cards_far = {int(c) for c in np.unique(card[far]) if (far[card == c]).mean() > 0.5}
        gw, rigid = warp(g0, card, ours, ref, cards_far)
        return dict(scale=scale, dy=dy, res=res, guides=gw, bun_cards=sorted(cards_far), rigid=rigid)
    Ft = SC.cached(cache, 'refg_fit', [fkey, hkey, a.chin_y, a.spacing_mm, SC.fn_key(fit), SC.fn_key(warp), SC.fn_key(to_ours), SC.fn_key(card_guides)], do_fit)
    gw = Ft['guides']; bun_cards = set(Ft['bun_cards'])
    part = np.array([1 if c in bun_cards else (2 if cover[c] < LOOSE_COVER else 0) for c in card])
    bp = np.concatenate([g for g, p in zip(gw, part) if p == 1])
    bc = 0.5 * (bp.min(0) + bp.max(0)); br = float(np.percentile(np.linalg.norm(bp - bc, axis=1), 98))
    n = max(len(g) for g in gw); Gd = np.full((len(gw), n, 3), np.nan)
    for i, g in enumerate(gw):
        Gd[i, :len(g)] = g
    np.savez_compressed(os.path.join(a.out, 'refguides.npz'), guides=Gd, card=card, part=part, bun_centre=bc, bun_radius=br)
    ext = (bp.max(0) - bp.min(0)) * SF.HH_MM
    rep = dict(cards=int(len(cover)), guides=len(gw), by_part=dict(cap=int((part == 0).sum()), bun=int((part == 1).sum()), loose=int((part == 2).sum())),
               bun_cards=sorted(bun_cards), model_head_height_mm=round(1000 / Ft['scale'], 1), scale_to_ours=round(Ft['scale'] * SF.HH_MM / 1000, 4),
               shift_back_hh=Ft['dy'], skull_fit=Ft['res'], bun_rigid_shift_mm=(np.array(Ft['rigid']) * SF.HH_MM).round(1).tolist(),
               bun_centre_hh=bc.round(4).tolist(), bun_size_mm=dict(across=round(float(ext[0]), 1), deep=round(float(ext[1]), 1), high=round(float(ext[2]), 1)),
               seconds=round(time.time() - t0, 2), stages=SC.report())
    json.dump(rep, open(os.path.join(a.out, 'refguides.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
