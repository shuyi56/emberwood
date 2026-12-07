"""The reference hairstyle's own mesh as ground truth: its hair cards traced as strand paths.

    python3 tools/hair/updo3d/refmesh.py MODEL.(glb|gltf|obj|ply) OUT_DIR [--geom NAME] [--cache DIR] [--min-verts 6]

A game hairstyle is built from hair cards: strips of quads, each one a lock, textured with strands running along the
strip. The strip's own middle line is therefore the lock's path, drawn by the artist. This reads the model, splits it
into its connected pieces, and for each strip-like piece takes the middle line by walking the strip's rows:

  1. connected pieces of the mesh (shared vertices, after welding duplicates within 1e-5 of the model's size);
  2. per piece, hop distance from one end (double sweep: the vertex farthest from any start is an end) groups the
     vertices into rows across the strip; the row means, in order, are the middle line; the row spreads are the width;
  3. pieces that are not strips (the head, the bust: one piece with thousands of rows' worth of vertices and a width
     close to its length) are kept apart as 'solid'.

Writes OUT/cards.npz (lines, padded with NaN; widths; piece sizes), OUT/refmesh.json (counts, bounds, timings) and
OUT/cards-<view>.png (the middle lines from four sides, tinted along each line from root-end blue to tip-end red;
which end is the root is not known from the mesh alone).

Stages are cached on disk (parse, pieces, lines) keyed on the file's bytes and this code.
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
from scipy import sparse
from scipy.sparse import csgraph

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import stage_cache as SC

SOLID_ASPECT = 2.5        # a piece shorter than 2.5 x its own width is not a strip


def parse(path, geom=None):
    """The model's vertices and faces in its own scene units (node transforms applied). geom: keep only the meshes
    whose name contains it (a hairstyle file usually carries a head as well)."""
    import trimesh
    sc = trimesh.load(path, process=False)
    if isinstance(sc, trimesh.Trimesh):
        V, F = np.asarray(sc.vertices, float), np.asarray(sc.faces, int)
    else:
        Vs, Fs, n = [], [], 0
        for node in sc.graph.nodes_geometry:
            T, gname = sc.graph[node]
            if geom and geom not in gname:
                continue
            g = sc.geometry[gname]
            v = np.asarray(g.vertices, float) @ T[:3, :3].T + T[:3, 3]
            Vs.append(v); Fs.append(np.asarray(g.faces, int) + n); n += len(v)
        V, F = np.concatenate(Vs), np.concatenate(Fs)
    # weld duplicate vertices (cards are usually exported with split UV seams)
    size = float(np.linalg.norm(V.max(0) - V.min(0)))
    q = np.round(V / (1e-5 * size)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return V[first], inv.reshape(-1)[F]


def pieces(V, F):
    E = np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    n = len(V)
    A = sparse.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    A = A + A.T
    k, lab = csgraph.connected_components(A, directed=False)
    return A, lab, k


def middle_line(A, V, idx):
    """Rows across a strip by hop distance from one of its ends."""
    sub = A[idx][:, idx]
    d0 = csgraph.shortest_path(sub, unweighted=True, indices=0)
    a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
    d = csgraph.shortest_path(sub, unweighted=True, indices=a)
    rows = int(d.max()) + 1
    P = V[idx]
    line = np.array([P[d == r].mean(0) for r in range(rows)])
    wid = np.array([np.linalg.norm(P[d == r] - line[r], axis=1).max() * 2 if (d == r).sum() > 1 else 0.0 for r in range(rows)])
    return line, wid


def trace(V, F, min_verts=6):
    A, lab, k = pieces(V, F)
    order = np.argsort(lab, kind='stable'); bounds = np.searchsorted(lab[order], np.arange(k + 1))
    lines, widths, solid = [], [], []
    for c in range(k):
        idx = order[bounds[c]:bounds[c + 1]]
        if len(idx) < min_verts:
            continue
        line, wid = middle_line(A, V, idx)
        length = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        if length < SOLID_ASPECT * float(np.median(wid)) or len(line) < 3:
            solid.append(idx)
            continue
        lines.append(line); widths.append(wid)
    return lines, widths, solid, k


def sheet(lines, V, out, size=520):
    lo, hi = V.min(0), V.max(0); c = 0.5 * (lo + hi); half = 0.52 * float((hi - lo).max())
    # the model's up axis: glTF is +Y up; drawn as given, four turns round it
    for name, az in (('front', 0), ('side', 90), ('back', 180), ('side2', 270)):
        a = math.radians(az)
        right = np.array([math.cos(a), 0, -math.sin(a)]); up = np.array([0, 1.0, 0]); fwd = np.cross(right, up)
        im = Image.new('RGB', (size, size), (245, 245, 245)); dr = ImageDraw.Draw(im)
        depth = [float((ln.mean(0) - c) @ fwd) for ln in lines]
        for j in np.argsort(depth)[::-1]:
            ln = lines[j]
            x = size / 2 + (ln - c) @ right / half * size / 2; y = size / 2 - (ln - c) @ up / half * size / 2
            n = len(ln)
            for i in range(n - 1):
                f = i / max(n - 2, 1)
                dr.line((x[i], y[i], x[i + 1], y[i + 1]), fill=(int(60 + 190 * f), 70, int(250 - 190 * f)), width=1)
        dr.text((6, 4), name, fill=(120, 20, 20))
        im.save(os.path.join(out, 'cards-%s.png' % name))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('model'); ap.add_argument('out'); ap.add_argument('--cache', default=None)
    ap.add_argument('--min-verts', type=int, default=6); ap.add_argument('--geom', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = a.cache or os.path.join(a.out, 'cache'); os.makedirs(cache, exist_ok=True)
    fkey = hashlib.sha1(open(a.model, 'rb').read()).hexdigest()
    t0 = time.time()
    V, F = SC.cached(cache, 'refmesh_parse', [fkey, a.geom, SC.fn_key(parse)], lambda: parse(a.model, a.geom))
    lines, widths, solid, k = SC.cached(cache, 'refmesh_lines', [fkey, a.geom, a.min_verts, SC.fn_key(trace), SC.fn_key(middle_line), SC.fn_key(pieces)],
                                        lambda: trace(V, F, a.min_verts))
    n = max(len(l) for l in lines) if lines else 1
    L = np.full((len(lines), n, 3), np.nan); W = np.full((len(lines), n), np.nan)
    for i, (l, w) in enumerate(zip(lines, widths)):
        L[i, :len(l)] = l; W[i, :len(w)] = w
    np.savez_compressed(os.path.join(a.out, 'cards.npz'), lines=L, widths=W)
    sheet(lines, V, a.out)
    lens = [float(np.linalg.norm(np.diff(l, axis=0), axis=1).sum()) for l in lines]
    rep = dict(vertices=len(V), faces=len(F), pieces=int(k), cards=len(lines), solid_pieces=len(solid),
               bounds=[V.min(0).round(4).tolist(), V.max(0).round(4).tolist()],
               card_length=[round(float(np.percentile(lens, p)), 4) for p in (5, 50, 95)] if lens else None,
               card_width_median=round(float(np.nanmedian(W)), 4) if lens else None,
               seconds=round(time.time() - t0, 2), stages=SC.report())
    json.dump(rep, open(os.path.join(a.out, 'refmesh.json'), 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
