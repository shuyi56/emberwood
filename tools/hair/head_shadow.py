"""The head's shadow on the hair, per lamp, for the Face Creator's strands (hair-fidelity.js, strands.head_vis).

    python3 tools/hair/head_shadow.py ASSET.json HEAD.json.gz OUT.json [--rig RIG.json] [--cache DIR]

ASSET.json: a strands asset (pony_creator_asset.py, or mannequin_light.py bake's output for the mannequin's light).
HEAD.json.gz: the creator's head, as tools/render-queue/rq_hair_export.cjs writes it (skin points and normals in the
hair's frame: x across, y back, z up from the chin, head heights).
--rig: the mannequin's rig (mannequin_light.py rig); without it the creator's own lamps (hair_light.LIGHTS_PAGE).

Why (John 2026-12-13, "fix the shading", after the Marschner lobes went in): from behind, the back of the head went
pale, at twice the Blender render's luminance (0.55 against 0.28 at the same scale and under the same rig; the tail
matched at 0.34 against 0.29). With the lobes turned off one at a time, the TT lobe alone gave the head 0.46: the
key and fill, in front of the face, were lighting the hair on the back of the head through the skull. The baked
light (hair_light.py) is the hair's own transmittance only; it left the head's shadow to the creator's shadow map
("the head itself is the creator's own shadow"), but the strands do not receive the shadow map, and the old shading
had Lambert's N.L to stand in for it. The Marschner lobes have no N.L (a fibre is lit from all round its axis;
Marschner et al. 2003), so in Karis 2016 the light each lobe gets is the deep shadow that holds the head as an opaque
occluder as well as the hair. This is that occluder.

How: a signed distance to the skin (nearest skin point, sign by its normal) on a SDF_MM grid, and per hair point and
lamp a march toward the lamp with Quilez's soft shadow (vis = min over the march of k d / t, "penumbra" soft shadows
from a distance field, Quilez 2010), k = 1 / tan of the lamp's half angle as seen from the head: an area light of
size s at distance D gives half angle atan(s / 2D) (blender/base/views.py: key 24 at about 100, fill 30 at about 75,
rim 18 at about 80, so k about 8.3, 5.0 and 8.9). The creator's own lamps are points; they take the key's k.
The ambient channel is left alone: hair_light.py already weights it by how far each direction faces out from the head.
Cached on disk (stage_cache): the distance grid on the head, the visibility on the hair, the lamps and this file.
"""
import base64
import gzip
import json
import math
import os
import sys

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_cache as SC
import hair_light as HL

HH_MM = 219.0
MM = 1 / HH_MM
SDF_MM = 3.0             # DRAFT: the distance grid's cell (the shadow edge is soft over 10 mm and more at the hair)
START_MM = 3.0           # DRAFT: the march starts this far toward the lamp (the hair lies on the skin at the roots)
MARCH_MM = 260.0         # the march's length: past the head's far side from any hair point
STEPS = 48
# blender/base/views.py look_3d: area(name, loc (cm), energy, size (cm)), aimed at (0, 0, 40); the head's centre at
# about (0, 0, 160 - 1/2 head) is not the aim, so the distance is taken to the aim, which sets the half angle
VIEWS_AREAS = dict(key=((-40, -48, 80), 24), fill=((46, -36, 50), 30), rim=((20, 60, 70), 18))
AIM = (0, 0, 40)


def k_of(name):
    loc, size = VIEWS_AREAS[name]
    d = math.dist(loc, AIM)
    return 1.0 / math.tan(math.atan(size / (2 * d)))


def sdf_grid(hp, hn, lo, hi):
    """signed distance (head heights) to the skin point cloud on a grid over [lo, hi]"""
    h = SDF_MM * MM
    ax = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    d, i = cKDTree(hp).query(G, workers=-1)
    s = np.sign(((G - hp[i]) * hn[i]).sum(1)); s[s == 0] = 1
    return (d * s).reshape(len(ax[0]), len(ax[1]), len(ax[2])).astype(np.float32), np.array(lo), h


def visibility(P, grid, origin, h, L, k):
    L = np.asarray(L, float) / np.linalg.norm(L)
    vis = np.ones(len(P), np.float32)
    ts = START_MM * MM + (MARCH_MM - START_MM) * MM * (np.arange(STEPS) / (STEPS - 1)) ** 1.5   # denser near the hair
    for t in ts:
        Q = (P + t * L - origin) / h
        d = map_coordinates(grid, Q.T, order=1, mode='nearest')
        vis = np.minimum(vis, np.clip(k * d / t, 0, 1))
    # (smoothstep on the result, as Quilez's improved form, so the penumbra has no hard start)
    return vis * vis * (3 - 2 * vis)


def lamps_of(rig=None):
    """per lamp (key, rim, fill): its direction in the hair's frame and its k; the mannequin's rig or the creator's lamps"""
    if rig:
        dirs = {L['name'].lower(): L['dir_page'] for L in rig['lights']}
        return {n: (HL.page_to_hair(dirs[n]), k_of(n)) for n in ('key', 'rim', 'fill')}
    return {n: (HL.page_to_hair(HL.LIGHTS_PAGE[n]), k_of('key')) for n in ('key', 'rim', 'fill')}


def head_vis(P, hp, hn, lamps, cache):
    """(points, 3) visibility of key, rim and fill past the head, cached on the head, the points and the lamps"""
    m = 0.3
    lo, hi = np.minimum(P.min(0), hp.min(0)) - m, np.maximum(P.max(0), hp.max(0)) + m
    me = sys.modules[__name__]
    grid, origin, h = SC.cached(cache, 'head-sdf', (SC.arr_key(hp, hn), [float(x) for x in lo], [float(x) for x in hi], SDF_MM, SC.module_key(me)),
                                lambda: sdf_grid(hp, hn, lo, hi))
    V = SC.cached(cache, 'head-vis', (SC.arr_key(P, grid), sorted((n, [float(x) for x in v[0]], v[1]) for n, v in lamps.items()), STEPS, START_MM, MARCH_MM, SC.module_key(me)),
                  lambda: np.stack([visibility(P, grid, origin, h, lamps[n][0], lamps[n][1]) for n in ('key', 'rim', 'fill')], 1))
    for j, n in enumerate(('key', 'rim', 'fill')):
        print('head shadow, %s: k %.1f, %.0f%% of points in it (vis < 0.5)' % (n, lamps[n][1], 100 * (V[:, j] < 0.5).mean()))
    return V


def load_head(path):
    H = json.load(gzip.open(path))['head']
    return np.array(H['p'], float).reshape(-1, 3), np.array(H['n'], float).reshape(-1, 3)


def main():
    a = sys.argv[1:]
    src, headp, out = a[:3]
    opt = lambda key, d: a[a.index(key) + 1] if key in a else d
    cache = opt('--cache', '/tmp/head_shadow_cache')
    rigp = opt('--rig', None)
    A = json.load(open(src)); S = A['strands']
    cnt = np.frombuffer(base64.b64decode(S['counts']), np.uint16).astype(int)
    P = (np.frombuffer(base64.b64decode(S['pos']), np.int16).reshape(-1, 3) * S['q']).astype(np.float64)
    hp, hn = load_head(headp)
    V = head_vis(P, hp, hn, lamps_of(json.load(open(rigp)) if rigp else None), cache)
    S['head_vis'] = base64.b64encode(np.round(V * 255).astype('u1').tobytes()).decode()
    S['head_vis_order'] = 'key,rim,fill'
    json.dump(A, open(out, 'w'), separators=(',', ':'))
    print(out, SC.report())


if __name__ == '__main__':
    main()
