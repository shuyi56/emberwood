"""Strand guides from a reference hairstyle's hair cards, fitted to our head.

    python3 tools/hair/updo3d/refguides.py MODEL.glb HEAD.json.gz OUT_DIR --hair geo_Hair --head geo_Head_M_Head
                                           [--chin-y 1.567] [--spacing-mm 2.5] [--cache DIR]

A hair card is a strip textured from a strand atlas: in UV the strands run along v, root at low v, and the texture's
alpha says where there is hair. So the artist's own strand paths are the card's iso-u lines, cut where alpha is empty:

  1. parse     the model's hair mesh (positions, faces, UVs, the atlas's alpha) and its head mesh, node transforms
               applied; pieces = connected cards (vertices welded by position);
  2. guides    per card (a UV island), the atlas is walked row by row from root to tip; the alpha's runs along a row
               are the strands' cross-sections and are chained to the run they overlap in the next row, so curved
               wisps are followed; a wide run (a solid lock) carries one guide per --spacing-mm; every sample is
               placed in 3D through the UV triangle that holds it; chains shorter than MIN_RUN_MM are dropped;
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
MIN_RUN_MM = 12.0
WISP_RIDGE = 0.3          # a column of the atlas at least this full along the card is a strand's ridge
WISP_SEP_MM = 1.2         # ridges nearer than this are one strand
BUN_WISP_MIN_MM = 80.0    # a wisp card inside the bun's ball with strands shorter than this is a nape baby hair, not the bun
WISP_REACH_MM = 1.2        # a ridge's track may move this far across the card from one row (2 mm) to the next
WISP_GAP_MM = 14.0         # breaks in a strand's alpha bridged up to this length
WISP_SMOOTH_MM = 16.0      # the track's sideways position is smoothed over this length
SOLID_COVER = 0.6         # islands at least this full of hair are solid locks (lines of constant u); the rest are wisps (chained runs)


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
    """Strands read off the atlas, card by card. A card here is a UV ISLAND (faces joined through shared vertex
    indices): pieces joined by position stack several strips on the same atlas area, and a UV sample then lands in
    only one of them (b01: the bun's two biggest pieces, 1,452 faces, gave 2 guides each).

    Per island the atlas is walked row by row from root (low v) to tip: along each row the alpha's runs are the
    strands' cross-sections; a run is linked to the run it overlaps most in the next row, which follows a strand
    even where it curves (the wisp rows of the atlas, where a line of constant u crosses several hairs). A chain
    of wide runs (a solid lock) carries one guide per spacing_mm of its width."""
    V, F, UV, alpha = H['V'], H['F'], H['UV'], H['alpha']
    n = len(V)
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    A = sparse.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    k, lab = csgraph.connected_components(A + A.T, directed=False)
    flab = lab[F[:, 0]]
    Ht, Wt = alpha.shape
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
        dPdu = ((pb - pa) * e2[:, 1:2] - (pd - pa) * e1[:, 1:2]) / det[:, None]
        dPdv = (-(pb - pa) * e2[:, 0:1] + (pd - pa) * e1[:, 0:1]) / det[:, None]
        w = np.abs(det)
        mu = float((np.linalg.norm(dPdu, axis=1) * w).sum() / w.sum()); mv = float((np.linalg.norm(dPdv, axis=1) * w).sum() / w.sum())
        uv = np.r_[a, a + e1, a + e2]
        u0, u1, v0, v1 = uv[:, 0].min(), uv[:, 0].max(), uv[:, 1].min(), uv[:, 1].max()
        c0, c1 = int(np.floor(u0 * Wt)), int(np.ceil(u1 * Wt))
        cols = np.arange(c0, c1 + 1); us = (cols + 0.5) / Wt
        nv = max(4, int((v1 - v0) * mv * 1000 / ALONG_MM)); vs = np.linspace(v0 + 1e-4, v1 - 1e-4, nv)
        uu, vv = np.meshgrid(us, vs, indexing='xy'); pts = np.c_[uu.ravel(), vv.ravel()]      # (nv, ncols)
        P = np.full((len(pts), 3), np.nan)
        for s0 in range(0, len(pts), 3000):
            p = pts[s0:s0 + 3000]
            r = p[:, None, :] - a[None]
            l1 = (r[..., 0] * e2[None, :, 1] - r[..., 1] * e2[None, :, 0]) / det[None]
            l2 = (-r[..., 0] * e1[None, :, 1] + r[..., 1] * e1[None, :, 0]) / det[None]
            inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l1 + l2 <= 1 + 1e-6)
            hit = inside.any(1); t = inside.argmax(1)
            i = np.flatnonzero(hit); ti = t[i]
            P[s0 + i] = pa[ti] + (pb[ti] - pa[ti]) * l1[i, ti][:, None] + (pd[ti] - pa[ti]) * l2[i, ti][:, None]
        P = P.reshape(nv, len(cols), 3)
        al = alpha[np.clip(((1 - vv) * Ht).astype(int), 0, Ht - 1) % Ht, np.clip(cols, 0, Wt - 1)[None, :].repeat(nv, 0) % Wt]
        has = np.isfinite(P[..., 0])
        keep = (al > ALPHA_MIN) & has
        cover.append(float(keep.sum() / max(has.sum(), 1)))
        ci = len(cover) - 1
        px_mm = mu * 1000 / Wt; step = (v1 - v0) * mv * 1000 / nv
        if cover[-1] >= SOLID_COVER:
            # a solid lock: its strands are the lines of constant u, one per spacing_mm, cut where the alpha is empty
            ng = max(1, int(round((u1 - u0) * mu * 1000 / spacing_mm)))
            for j in range(ng):
                x = int(np.clip(round((j + 0.5) / ng * len(cols) - 0.5), 0, len(cols) - 1))
                kk = keep[:, x]; ed = np.flatnonzero(np.diff(np.r_[0, kk.astype(int), 0]))
                for s_, e_ in zip(ed[::2], ed[1::2]):
                    g = P[s_:e_, x]
                    if len(g) >= 4 and np.linalg.norm(np.diff(g, axis=0), axis=1).sum() * 1000 >= MIN_RUN_MM:
                        guides.append(g); card.append(ci)
            continue
        # a wisp card. Its strands run the card's length; where they are near upright in the atlas (the thin-strand
        # columns) each strand is a ridge of the alpha along u: one guide per ridge, from the strand's first hair to
        # its last, bridging the alpha's breaks. (Chaining runs row to row broke every strand at each break: the
        # wisps came out 35 mm long at the median on cards 100-250 mm long, and drew as lace at the temple, b04.)
        colcov = np.where(has.any(0), keep.sum(0) / np.maximum(has.sum(0), 1), 0.0)
        if len(cols) >= 3:
            sm_ = np.convolve(colcov, np.ones(3) / 3, mode='same')
            pk = [x for x in range(len(cols)) if sm_[x] >= WISP_RIDGE and sm_[x] == sm_[max(0, x - 2):x + 3].max()]
            minsep = max(1, int(round(WISP_SEP_MM / max(px_mm, 1e-6)))); chosen = []
            for x in sorted(pk, key=lambda x: -sm_[x]):
                if all(abs(x - y) >= minsep for y in chosen):
                    chosen.append(x)
            if not chosen:
                # an island of curved baby hairs (no column is a ridge): its three fullest columns stand for it.
                # Chaining the alpha's runs row to row here drew braids and lace along the hairline (b04-b06).
                chosen = [x for x in np.argsort(-sm_)[:3] if sm_[x] > 0.08]
            if chosen:
                # a strand leans across the atlas's columns, so a single column holds only part of it (measured:
                # the longest guide of a wisp card 99 mm at the median, the cards 123 mm). Each ridge is FOLLOWED
                # from its middle row both ways: row by row the alpha's run nearest the track within WISP_REACH_MM,
                # breaks bridged up to WISP_GAP_MM; the track's column is then smoothed over WISP_SMOOTH_MM (a hair
                # is smooth at that scale; pixel steps drew as braids, b04) and tracks that merge are kept once.
                reach = max(1, int(round(WISP_REACH_MM / max(px_mm, 1e-6)))); gap = max(1, int(round(WISP_GAP_MM / max(step, 1e-6))))
                tracks = []
                for x in chosen:
                    rows_ = np.flatnonzero(keep[:, x]); r0 = int(rows_[len(rows_) // 2])
                    xf = np.full(nv, np.nan); xf[r0] = x
                    for dirn in (1, -1):
                        xc, miss, r = float(x), 0, r0 + dirn
                        while 0 <= r < nv and miss <= gap:
                            lo = max(0, int(round(xc)) - reach); hi = min(len(cols), int(round(xc)) + reach + 1)
                            kk = np.flatnonzero(keep[r, lo:hi]) + lo
                            if len(kk):
                                br_ = np.flatnonzero(np.diff(kk) > 1); st = np.r_[0, br_ + 1]; en = np.r_[br_, len(kk) - 1]
                                cen = 0.5 * (kk[st] + kk[en]); xc = float(cen[np.argmin(np.abs(cen - xc))]); xf[r] = xc; miss = 0
                            else:
                                miss += 1
                            r += dirn
                    ok_ = np.flatnonzero(np.isfinite(xf)); ra, rb = ok_.min(), ok_.max()
                    rr = np.arange(ra, rb + 1); xs = np.interp(rr, ok_, xf[ok_])
                    w_ = max(1, int(round(WISP_SMOOTH_MM / max(step, 1e-6) / 2)))
                    for _ in range(2):
                        cs = np.cumsum(np.r_[0.0, xs]); i_ = np.arange(len(xs)); kq = np.minimum(np.minimum(i_, len(xs) - 1 - i_), w_)
                        xs = (cs[i_ + kq + 1] - cs[i_ - kq]) / (2 * kq + 1)
                    tracks.append((rr, xs))
                tracks.sort(key=lambda t: -len(t[0])); kept = []
                for rr, xs in tracks:
                    dup_ = False
                    for r2, x2 in kept:
                        a_, b_ = max(rr[0], r2[0]), min(rr[-1], r2[-1])
                        if b_ - a_ + 1 >= 0.6 * len(rr) and np.abs(xs[a_ - rr[0]:b_ - rr[0] + 1] - x2[a_ - r2[0]:b_ - r2[0] + 1]).mean() < minsep:
                            dup_ = True; break
                    if not dup_:
                        kept.append((rr, xs))
                for rr, xs in kept:
                    x0 = np.clip(np.floor(xs).astype(int), 0, len(cols) - 1); x1 = np.clip(x0 + 1, 0, len(cols) - 1); t = (xs - x0)[:, None]
                    pa_, pb_ = P[rr, x0], P[rr, x1]
                    g = np.where(np.isfinite(pa_) & np.isfinite(pb_), pa_ * (1 - t) + pb_ * t, np.where(np.isfinite(pa_), pa_, pb_))
                    g = g[np.isfinite(g[:, 0])]
                    if len(g) >= 4 and np.linalg.norm(np.diff(g, axis=0), axis=1).sum() * 1000 >= MIN_RUN_MM:
                        guides.append(g); card.append(ci)
            continue
        active = []          # chains: list of (row, a, b)
        done = []
        for rrow in range(nv):
            kk = keep[rrow]; ed = np.flatnonzero(np.diff(np.r_[0, kk.astype(int), 0]))
            runs = list(zip(ed[::2], ed[1::2] - 1)); used = set(); nxt = []
            for ch in active:
                _, ca, cb = ch[-1]
                best, bo = None, 0
                for j, (ra, rb) in enumerate(runs):
                    o = min(cb, rb) - max(ca, ra) + 1
                    if j not in used and o > bo:
                        best, bo = j, o
                if best is None:
                    done.append(ch)
                else:
                    used.add(best); ch.append((rrow, runs[best][0], runs[best][1])); nxt.append(ch)
            for j, (ra, rb) in enumerate(runs):
                if j not in used:
                    nxt.append([(rrow, ra, rb)])
            active = nxt
        for ch in done + active:
            if len(ch) < 4 or len(ch) * step < MIN_RUN_MM:
                continue
            rr = np.array([x[0] for x in ch]); ra = np.array([x[1] for x in ch], float); rb = np.array([x[2] for x in ch], float)
            wmm = float(np.median(rb - ra + 1)) * px_mm
            ng = max(1, int(round(wmm / spacing_mm)))
            for j in range(ng):
                x = ra + (j + 0.5) / ng * (rb - ra + 1) - 0.5
                xi = np.clip(np.round(x).astype(int), 0, len(cols) - 1)
                g = P[rr, xi]
                g = g[np.isfinite(g[:, 0])]
                if len(g) >= 4 and np.linalg.norm(np.diff(g, axis=0), axis=1).sum() * 1000 >= MIN_RUN_MM:
                    if len(g) >= 7:          # take the pixel steps out (a strand is smooth over 6 mm)
                        gs = g.copy(); gs[1:-1] = (g[:-2] + g[1:-1] + g[2:]) / 3; g = gs
                    guides.append(g); card.append(ci)
    return guides, np.array(card), np.array(cover)


def card_ink(H, per_face=40, seed=0):
    """The hair a card carries: its area where the atlas alpha is over ALPHA_MIN, in the model's m^2, per UV island in
    card_guides' order. Divided by a hair's drawn width and a strand's length it is the number of hairs side by side
    the card stands for (b08: 13 per strand at the median; the build gave 90 and drew rods)."""
    V, F, UV, alpha = H['V'], H['F'], H['UV'], H['alpha']
    n = len(V); E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    A = sparse.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    k, lab = csgraph.connected_components(A + A.T, directed=False); flab = lab[F[:, 0]]
    Ht, Wt = alpha.shape; rng = np.random.default_rng(seed); ink = []
    for c in range(k):
        f = F[flab == c]
        if len(f) < 2:
            continue
        a, b, d = UV[f[:, 0]], UV[f[:, 1]], UV[f[:, 2]]
        e1, e2 = b - a, d - a
        if (np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 1e-12).sum() < 2:
            continue
        pa, pb, pd = V[f[:, 0]], V[f[:, 1]], V[f[:, 2]]
        ar = 0.5 * np.linalg.norm(np.cross(pb - pa, pd - pa), axis=1)
        r1 = rng.random((len(f), per_face)); r2 = rng.random((len(f), per_face)); fl = r1 + r2 > 1; r1[fl] = 1 - r1[fl]; r2[fl] = 1 - r2[fl]
        uv = a[:, None] + e1[:, None] * r1[..., None] + e2[:, None] * r2[..., None]
        al = alpha[np.clip(((1 - uv[..., 1]) * Ht).astype(int), 0, Ht - 1), np.clip((uv[..., 0] * Wt).astype(int), 0, Wt - 1)]
        ink.append(float((ar * (al > ALPHA_MIN).mean(1)).sum()))
    return np.array(ink)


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


WARP_SIGMA = 0.14         # rad: the skull difference is taken as a smooth field (about 15 mm on the scalp)
WARP_MAX_MM = 12.0


def warp(guides, card, ours, ref, bun_cards):
    """Move every point along its direction from the skull's centre by the two skulls' difference there; the bun's
    cards move together, by the difference at the bun's own direction. The difference is a SMOOTH field of the
    direction: point by point it carries both surfaces' roughness (each is nearest points weighted by angle), and a
    strand moved by that came out zigzag wherever the surfaces are rough, along the hairline and over the face
    (the braids at the temple, b01-b06)."""
    k = np.arange(3000) + 0.5; z = 1 - 2 * k / 3000; aa = np.pi * (1 + 5 ** 0.5) * k
    Ud = np.c_[np.sqrt(1 - z * z) * np.cos(aa), np.sqrt(1 - z * z) * np.sin(aa), z]
    Ue = Ud.copy(); Ue[:, 2] = np.maximum(Ue[:, 2], -0.45); Ue = SF.unit(Ue)
    raw = np.clip(ours.radius(Ue) - ref.radius(Ue), -WARP_MAX_MM * SF.MM, WARP_MAX_MM * SF.MM)
    tree = cKDTree(Ud)
    def delta(u):
        d, j = tree.query(u, k=48)
        w = np.exp(-0.5 * (d / WARP_SIGMA) ** 2)
        return (raw[j] * w).sum(1) / w.sum(1)
    out = []
    allp = np.concatenate([g for g, c in zip(guides, card) if c in bun_cards]) if len(bun_cards) else None
    rigid = None
    if allp is not None:
        ub = SF.unit((allp.mean(0) - SF.CENTRE)[None])
        rigid = ub[0] * float(delta(ub)[0])
    for g, c in zip(guides, card):
        if c in bun_cards:
            out.append(g + rigid); continue
        u = SF.unit(g - SF.CENTRE)
        out.append(g + u * delta(u)[:, None])
    return out, rigid


ICP_ITERS = 50
SKIN_SIGMA_MM = 12.0      # the skin-to-skin difference is smoothed over this (a hair lying on skin follows it, not its triangles)
SKIN_REACH_MM = 15.0      # a hair point takes the field of the reference skin within about this distance
SKIN_MAX_MM = 40.0


def skin_fit(ref_skin, our_skin, guides, card, bun_cards):
    """Fit the reference's head to ours as a whole: scale, rotation and shift (ICP, trimmed to the nearest 90%), so
    the head's angle is matched, not only the skull's size and place; then move the hair by the remaining skin to
    skin difference, read where the hair lies (nape, behind the ears, the neck), not by direction from the skull's
    centre, which cannot describe the neck. John on b10: "the head angle is different", "the neck is different":
    the reference's neck leans back at 50 deg (ours 30), is 100 mm deep (ours 80-89), and below the chin line its
    nape is 12-28 mm behind ours; the nape hair and the bun's base rested on that neck."""
    from scipy.spatial.transform import Rotation as Rot
    tb = cKDTree(our_skin)
    A = ref_skin[ref_skin[:, 2] > our_skin[:, 2].min()]
    s_, R, t = 1.0, np.eye(3), np.zeros(3)
    ap = lambda X: s_ * (X - SF.CENTRE) @ R.T + SF.CENTRE + t
    for _ in range(ICP_ITERS):
        dd, j = tb.query(ap(A)); k = dd < np.percentile(dd, 90)
        P = A[k] - SF.CENTRE; Q = our_skin[j[k]] - SF.CENTRE
        mp, mq = P.mean(0), Q.mean(0); P0, Q0 = P - mp, Q - mq
        U_, S_, Vt = np.linalg.svd(P0.T @ Q0); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U_.T))]); R = Vt.T @ D @ U_.T
        s_ = (S_ * np.diag(D)).sum() / (P0 ** 2).sum(); t = mq - s_ * mp @ R.T
    As = ap(A); d0, j = tb.query(As)
    disp = our_skin[j] - As; nd = np.linalg.norm(disp, axis=1); disp *= (np.minimum(nd, SKIN_MAX_MM * SF.MM) / np.maximum(nd, 1e-12))[:, None]
    ta = cKDTree(As); sig = SKIN_SIGMA_MM * SF.MM
    dk, jk = ta.query(As, k=64); w = np.exp(-0.5 * (dk / sig) ** 2); disp = (disp[jk] * w[..., None]).sum(1) / w.sum(1)[:, None]
    def field(X):
        dk, jk = ta.query(X, k=32); w = np.exp(-0.5 * (dk / (SKIN_REACH_MM * SF.MM)) ** 2) + 1e-12
        return (disp[jk] * w[..., None]).sum(1) / w.sum(1)[:, None]
    out = []; gs = [ap(g) for g in guides]
    bun_pts = np.concatenate([g for g, c in zip(gs, card) if c in bun_cards]) if len(bun_cards) else None
    rigid = np.zeros(3)
    if bun_pts is not None:
        # the bun moves as one, by the field where it meets the head (its points nearest the skin)
        dsk, _ = tb.query(bun_pts); contact = bun_pts[dsk < np.percentile(dsk, 10)]
        rigid = field(contact).mean(0)
    for g, c in zip(gs, card):
        out.append(g + rigid if c in bun_cards else g + field(g))
    e = Rot.from_matrix(R).as_euler('xyz', degrees=True)
    res = dict(icp_rms_mm=float(np.sqrt((d0 ** 2).mean()) * SF.HH_MM), icp_median_mm=float(np.median(d0) * SF.HH_MM),
               pitch_deg=float(e[0]), roll_deg=float(e[1]), yaw_deg=float(e[2]), scale=float(s_), shift_mm=(t * SF.HH_MM).round(1).tolist(),
               bun_shift_mm=(rigid * SF.HH_MM).round(1).tolist())
    return out, res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('model'); ap.add_argument('our_head'); ap.add_argument('out')
    ap.add_argument('--hair', default='geo_Hair'); ap.add_argument('--head', default='geo_Head_M_Head')
    ap.add_argument('--chin-y', type=float, default=1.567); ap.add_argument('--spacing-mm', type=float, default=2.5)
    ap.add_argument('--cache', default=None)
    ap.add_argument('--skin', default=None, help='our skin as a mesh (head_mesh_export.cjs): fit the whole head, angle and neck included')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'cache'); os.makedirs(cache, exist_ok=True)
    fkey = hashlib.sha1(open(a.model, 'rb').read()).hexdigest(); hkey = hashlib.sha1(open(a.our_head, 'rb').read()).hexdigest()
    t0 = time.time()
    M = SC.cached(cache, 'refg_parse', [fkey, a.hair, a.head, SC.fn_key(parse)], lambda: parse(a.model, a.hair, a.head))
    guides, card, cover = SC.cached(cache, 'refg_guides', [fkey, a.hair, a.spacing_mm, SOLID_COVER, WISP_RIDGE, WISP_SEP_MM, WISP_REACH_MM, WISP_GAP_MM, WISP_SMOOTH_MM, ALPHA_MIN, ALONG_MM, MIN_RUN_MM, SC.fn_key(card_guides)],
                                    lambda: card_guides(M['hair'], a.spacing_mm))
    ink = SC.cached(cache, 'refg_ink', [fkey, a.hair, ALPHA_MIN, SC.fn_key(card_ink)], lambda: card_ink(M['hair']))
    cloud = SF.load_head(a.our_head)
    skin, skey = None, None
    if a.skin:
        import gzip, trimesh
        Ps, Fs, n0 = [], [], 0
        for o_ in json.load(gzip.open(a.skin))['parts']:                 # the head, and the body's neck when given
            v_ = np.array(o_['p']).reshape(-1, 3); Ps.append(v_); Fs.append(np.array(o_['f']).reshape(-1, 3) + n0); n0 += len(v_)
        o = dict(p=np.concatenate(Ps).ravel(), f=np.concatenate(Fs).ravel())
        skin = np.asarray(trimesh.sample.sample_surface(trimesh.Trimesh(np.array(o['p']).reshape(-1, 3), np.array(o['f']).reshape(-1, 3), process=False), 200000, seed=2)[0]) \
            if 'seed' in trimesh.sample.sample_surface.__code__.co_varnames else np.asarray(trimesh.sample.sample_surface(trimesh.Trimesh(np.array(o['p']).reshape(-1, 3), np.array(o['f']).reshape(-1, 3), process=False), 200000)[0])
        skey = hashlib.sha1(open(a.skin, 'rb').read()).hexdigest()
    def do_fit():
        scale, dy, res, ours, ref = fit(M['head'], M['head_top'], a.chin_y, cloud)
        g0 = [to_ours(g, a.chin_y, scale, dy) for g in guides]
        # the bun: the hair standing more than 25 mm off the model's skull, behind and below the skull's centre
        mid = np.array([g.mean(0) for g in g0]); q = mid - SF.CENTRE; u = SF.unit(q)
        off = (np.linalg.norm(q, axis=1) - ref.radius(u)) * SF.HH_MM
        far = (off > 25) & (mid[:, 1] > 0.2) & (mid[:, 2] < 0.45)
        seed = np.concatenate([g for g, f_ in zip(g0, far) if f_])
        bc0 = 0.5 * (seed.min(0) + seed.max(0)); br0 = float(np.percentile(np.linalg.norm(seed - bc0, axis=1), 95))
        # a card belongs to the bun when most of its strands' points lie in the ball round those far strands (the
        # bun's widest card wraps the whole ball, so its own middle is not far from the skull: b01 left it in the cap)
        cards_far = set()
        for c in np.unique(card):
            pts = np.concatenate([g for g, cc in zip(g0, card) if cc == c])
            if (np.linalg.norm(pts - bc0, axis=1) < 1.08 * br0).mean() > 0.6:
                cards_far.add(int(c))
        if skin is not None:
            gw, sres = skin_fit(to_ours(M['head'], a.chin_y, scale, dy), skin, g0, card, cards_far)
            res = dict(res, **sres); rigid = np.array(sres['bun_shift_mm']) * SF.MM
        else:
            gw, rigid = warp(g0, card, ours, ref, cards_far)
        return dict(scale=scale, dy=dy, res=res, guides=gw, bun_cards=sorted(cards_far), rigid=rigid)
    Ft = SC.cached(cache, 'refg_fit', [fkey, hkey, skey, ICP_ITERS, SKIN_SIGMA_MM, SKIN_REACH_MM, SKIN_MAX_MM, SC.fn_key(skin_fit), a.chin_y, a.spacing_mm, WARP_SIGMA, WARP_MAX_MM, SC.fn_key(fit), SC.fn_key(warp), SC.fn_key(to_ours), SC.fn_key(card_guides)], do_fit)
    gw = Ft['guides']; bun_cards = set(Ft['bun_cards'])
    # the baby hairs hanging at the nape lie inside the bun's ball but are not the bun: wisp cards whose strands are
    # short (seven cards, 24-45 mm at the median; the bun's own wisp cards wrap it and run 119-276 mm). As bun they got
    # the bun's 70 duplicates and its shrunken inner shells, which drew a herringbone under the bun (b08).
    glen = np.array([np.linalg.norm(np.diff(g, axis=0), axis=1).sum() * SF.HH_MM for g in gw])
    nape = {c for c in bun_cards if cover[c] < LOOSE_COVER and np.median(glen[card == c]) < BUN_WISP_MIN_MM}
    bun_cards = bun_cards - nape
    part = np.array([1 if c in bun_cards else (2 if cover[c] < LOOSE_COVER else 0) for c in card])
    bp = np.concatenate([g for g, p in zip(gw, part) if p == 1])
    bc = 0.5 * (bp.min(0) + bp.max(0)); br = float(np.percentile(np.linalg.norm(bp - bc, axis=1), 98))
    n = max(len(g) for g in gw); Gd = np.full((len(gw), n, 3), np.nan)
    for i, g in enumerate(gw):
        Gd[i, :len(g)] = g
    np.savez_compressed(os.path.join(a.out, 'refguides.npz'), guides=Gd, card=card, part=part, solid=np.array([cover[c] >= SOLID_COVER for c in card]), bun_centre=bc, bun_radius=br,
                        card_ink_mm2=ink * (Ft['scale'] * SF.HH_MM) ** 2)
    ext = (bp.max(0) - bp.min(0)) * SF.HH_MM
    rep = dict(cards=int(len(cover)), guides=len(gw), by_part=dict(cap=int((part == 0).sum()), bun=int((part == 1).sum()), loose=int((part == 2).sum())),
               bun_cards=sorted(bun_cards), nape_wisp_cards=sorted(int(c) for c in nape), model_head_height_mm=round(1000 / Ft['scale'], 1), scale_to_ours=round(Ft['scale'] * SF.HH_MM / 1000, 4),
               shift_back_hh=Ft['dy'], skull_fit=Ft['res'], bun_rigid_shift_mm=(np.array(Ft['rigid']) * SF.HH_MM).round(1).tolist(),
               bun_centre_hh=bc.round(4).tolist(), bun_size_mm=dict(across=round(float(ext[0]), 1), deep=round(float(ext[1]), 1), high=round(float(ext[2]), 1)),
               seconds=round(time.time() - t0, 2), stages=SC.report())
    json.dump(rep, open(os.path.join(a.out, 'refguides.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
