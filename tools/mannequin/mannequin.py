"""The one mannequin: the Face Creator's head on the Blender body. Every hair tool takes its head and body from here.

    python3 tools/mannequin/mannequin.py build OUT_DIR [--quick] [--head HEADMESH.json.gz] [--blend BODY.blend]

The two sources, each named once (swap the head here, or with --head / EMBERWOOD_HEAD_MESH, and everything follows):
  HEAD_MESH   the Face Creator's head as a mesh (tools/hair/updo3d/head_mesh_export.cjs; parts skin, eye, eye, ear,
              ear; head heights, HH: x across, y back, z up, the chin near 0). The game's face and hair come only from
              the creator (CLAUDE.md), so its head is the head.
  BODY_BLEND  the Blender body (John 2026-12-13: "The blender body"): mannequin-v14.blend, the bare figure that
              blender/sorceress_pendant (anatomy.py on gown.py and female.py) builds, 'Skin body' with its 'Neck' and
              hands. Its proportions are derived from its head, H = 9.39 units chin to crown (anatomy.py's canon).

The fit (fit()) scales the creator head so its height, menton to vertex, equals the body's head height H, and seats it
where the body's own head sat: chin on the body's chin, centred across, and its mid-depth at mid-height on the body
head's (as female.neck_joints measures a head). The whole set is then expressed in the creator head's frame (HH), the
frame every hair tool works in, so the head is untouched and the body is moved onto it.

Stages, each cached on its own inputs (tools/hair/stage_cache.py) under OUT_DIR/cache:
  body_export   the .blend's meshes at the idle frame (bpy, blend_export.py)      key: the .blend's bytes, the exporter
  head          the creator head's parts                                           key: the head file's bytes
  fit           the measured landmarks and the transform                           key: both of the above, fit's code
  body          the body (skin, neck, hands) in the head's frame, cut under the creator's neck   key: fit, body's code
  table         the radius table {z0, dz, na, r} the loose-hair tools read          key: body
Outputs in OUT_DIR:
  head.json.gz  {head: {p, n}, bodies: {mannequin: table}, ears: [...], fit: {...}}  (in place of head-blender.json.gz
                and the creator export's MANNEQUIN table)
  body.npz      body_v (metres, M_PER_HH), body_f (quads): the body as rings round its axis (ring_mesh), the layout
                the curtain tools' body_map needs                               (in place of curtain-bangs/body.npz)
  skin.npz      V (metres), F, lab: the one skin, head and body (when SKIN_MESH is set)
  body-mesh.npz the body's own skin, neck and hands as triangles, metres, for renders that want the true shape
  fit.json      the landmarks and the transform, and the neck section numbers
Python callers import it: mannequin.load(OUT_DIR) or mannequin.head_json() / mannequin.body_npz() for the paths.
"""
import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'hair'))
import stage_cache as SC  # noqa: E402

PF = '/mnt/project-files'
HEAD_MESH = os.environ.get('EMBERWOOD_HEAD_MESH', PF + '/hair-rebuild/curtain-bangs/headmesh.json.gz')
BODY_BLEND = os.environ.get('EMBERWOOD_BODY_BLEND', PF + '/anatomy/mannequin-v14.blend')
# The one skin (John 2026-12-13: "One mesh: wrap onto whole MakeHuman", then "Merge and send to mannequin"): the
# retopology thread's wrap of MakeHuman's whole body group (blender/face/wrap_head.py --body, PR #124), the creator's
# head above the occiput cut and MakeHuman's own skull base, neck and body below it, one surface with no join
# (lab 0-6 head skin, creases and tucks; lab 7 skull base, neck and body). In the retopology frame (Blender mm),
# taken to the hair frame by B2PAGE as nape.py does. When set, the body is this mesh's lab 7 part, not the .blend's.
SKIN_MESH = os.environ.get('EMBERWOOD_SKIN_MESH', PF + '/face-sculpt-study/wrap/whole-body/subdivided_b2.npz')
B2PAGE = PF + '/face-sculpt-study/blend-shapes/b2page.npz'
PAGE_HH = 8.6
OUT = os.environ.get('EMBERWOOD_MANNEQUIN', PF + '/mannequin')        # the built set every tool reads
M_PER_HH = 0.219      # SOURCED: the creator's NOSE_LIFE.head_h, 219 mm (scalp_field.HH_MM): the head's real size
AXIS = (0.0, 0.04)    # the body's axis in the head frame, as the creator's MANNEQUIN table and scalp_field.AXIS
Z0, DZ, NA, ROWS = 0.075, 0.025, 96, 100     # the radius table's layout, as the creator's MANNEQUIN table
BODY_PARTS = ('Skin body', 'Neck', 'Hand.L', 'Hand.R')
# The chin (menton): the lowest point at the front of the head near the middle, the criterion female.neck_joints and
# sorceress_pendant.seat_head use (|x| < 0.5 and y < -1.9 on a head 9.39 tall), as fractions of the head.
CHIN_X, CHIN_Y = 0.5 / 9.39, -1.9 / 9.39


def file_hash(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- stages
def export_body(blend, cache):
    def make():
        tmp = os.path.join(cache, 'body_export.tmp.npz')
        subprocess.run([sys.executable, os.path.join(HERE, 'blend_export.py'), blend, tmp], check=True)
        d = dict(np.load(tmp)); os.remove(tmp); return d
    return SC.cached(cache, 'body_export', [file_hash(blend), SC.file_key(os.path.join(HERE, 'blend_export.py'))], make)


def load_head(path, cache):
    def make():
        d = json.load(gzip.open(path))
        return [(np.array(o['p'], float).reshape(-1, 3), np.array(o['f'], int).reshape(-1, 3)) for o in d['parts']]
    return SC.cached(cache, 'head', [file_hash(path)], make)


def landmarks(P, scale):
    """Chin (menton), crown (vertex), H, and the head's mid-depth at mid-height, for a head's skin P (scale: its size,
    for the chin's criterion)."""
    front = P[(np.abs(P[:, 0] - np.median(P[:, 0])) < CHIN_X * scale) & (P[:, 1] < CHIN_Y * scale)]
    chin = float(front[:, 2].min()); crown = float(P[:, 2].max()); H = crown - chin
    band = P[np.abs(P[:, 2] - (chin + 0.5 * H)) < 0.05 * H]
    ymid = 0.5 * float(band[:, 1].min() + band[:, 1].max())
    xmid = 0.5 * float(band[:, 0].min() + band[:, 0].max())
    return dict(chin=chin, crown=crown, H=H, ymid=ymid, xmid=xmid,
                width=float(band[:, 0].max() - band[:, 0].min()), depth=float(band[:, 1].max() - band[:, 1].min()))


def fit(head, B):
    """The transform from the body's world (design units) into the head frame (HH): X_head = (X_body - t) / s + c."""
    hk = landmarks(head[0][0], 1.0)
    bk = landmarks(B['Head shape/v'], 9.39)
    s = bk['H'] / hk['H']                      # body units per HH
    # body point at the body head's (xmid, ymid, chin) goes to the creator head's (xmid, ymid, chin)
    t = np.array([bk['xmid'], bk['ymid'], bk['chin']]); c = np.array([hk['xmid'], hk['ymid'], hk['chin']])
    return dict(s=s, t=t.tolist(), c=c.tolist(), head=hk, body_head=bk,
                mm_per_unit=M_PER_HH * 1000 / s,
                # the body head's width and depth against the creator's, once scaled: how alike the two heads are
                width_ratio=bk['width'] / s / hk['width'], depth_ratio=bk['depth'] / s / hk['depth'])


def to_head(X, F):
    return (np.asarray(X) - F['t']) / F['s'] + F['c']


def sections(head, body, zs):
    """Section cuts across the neck: at each height z (HH), the creator neck's and the body's width (x) and depth (y),
    from the points within a thin slab, and the gap between the two outlines round the neck (body radius minus head
    radius, along 24 directions from the neck's centre; + the body stands outside the creator's neck)."""
    out = []
    for z in zs:
        h = head[np.abs(head[:, 2] - z) < 0.006]; b = body[np.abs(body[:, 2] - z) < 0.006]
        b = b[np.abs(b[:, 0]) < 0.35]                      # (the neck and trapezius, not the shoulders' far sides)
        row = dict(z=round(float(z), 3))
        for nm, q in (('head', h), ('body', b)):
            if len(q) >= 8:
                row[nm] = dict(w=round(float(np.ptp(q[:, 0])), 4), d=round(float(np.ptp(q[:, 1])), 4),
                               y0=round(float(q[:, 1].min()), 4), y1=round(float(q[:, 1].max()), 4))
        if 'head' in row and 'body' in row:
            cx, cy = 0.0, 0.5 * (h[:, 1].min() + h[:, 1].max())
            def rad(q):
                a = np.arctan2(q[:, 0] - cx, q[:, 1] - cy); r = np.hypot(q[:, 0] - cx, q[:, 1] - cy)
                k = np.floor((a + np.pi) / (2 * np.pi) * 24).astype(int) % 24
                R = np.full(24, np.nan); [R.__setitem__(i, r[k == i].max()) for i in range(24) if (k == i).any()]
                return R
            g = rad(b) - rad(h)
            row['gap_mm'] = dict(min=round(float(np.nanmin(g)) * M_PER_HH * 1000, 1),
                                 max=round(float(np.nanmax(g)) * M_PER_HH * 1000, 1),
                                 mean=round(float(np.nanmean(g)) * M_PER_HH * 1000, 1))
        out.append(row)
    return out


def body_mesh(B, F, cut):
    """The body's skin, neck and hands in the head frame, the faces wholly above `cut` (HH) dropped: the creator's
    neck carries on from there, so the body's own neck does not run up inside the creator's jaw."""
    V, Fs, o = [], [], 0
    for nm in BODY_PARTS:
        if nm + '/v' not in B:
            continue
        v = to_head(B[nm + '/v'], F); f = B[nm + '/f']
        f = f[(v[f][:, :, 2] < cut).any(1)]
        V.append(v); Fs.append(f + o); o += len(v)
    V = np.concatenate(V); Fa = np.concatenate(Fs)
    used = np.unique(Fa); remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
    return V[used], remap[Fa]


def radius_table(V, F):
    """The loose-hair tools' radius table (loose_hang.body_radius): rows from Z0 down by DZ, NA angles from -pi (the
    back) round, each cell the furthest surface in it, sampled over the faces (as blender_head.radius_table)."""
    g = [(a, b) for a in np.linspace(0, 1, 6) for b in np.linspace(0, 1, 6) if a + b <= 1]
    S = np.concatenate([V[F[:, 0]] * (1 - a - b) + V[F[:, 1]] * a + V[F[:, 2]] * b for a, b in g])
    th = np.arctan2(S[:, 0] - AXIS[0], -(S[:, 1] - AXIS[1]))
    rho = np.hypot(S[:, 0] - AXIS[0], S[:, 1] - AXIS[1])
    ia = np.floor((th + np.pi) / (2 * np.pi) * NA).astype(int) % NA
    ir = np.round((Z0 - S[:, 2]) / DZ).astype(int)
    ok = (ir >= 0) & (ir < ROWS)
    R = np.zeros((ROWS, NA))
    np.maximum.at(R, (ir[ok], ia[ok]), rho[ok])
    for i in range(ROWS):
        row = R[i]
        if (row > 0).sum() >= 3 and (row == 0).any():
            k = np.where(row > 0)[0]
            R[i] = np.interp(np.arange(NA), np.r_[k - NA, k, k + NA], np.r_[row[k], row[k], row[k]])
    for i in range(1, ROWS):
        if (R[i] == 0).all():
            R[i] = R[i - 1]
    return dict(z0=Z0, dz=DZ, na=NA, r=np.round(R.ravel() * 1000).astype(int).tolist())


RING_DZ, RING_NA, RING_TOP, RING_BOTTOM = 0.0125, 192, 0.2, -1.9   # the ring mesh: rows (HH) and angles, as the old body.npz


def ring_mesh(V, F):
    """The body as rings round its axis (RING_NA angles a row, rows every RING_DZ from RING_TOP down to RING_BOTTOM),
    each point the furthest surface in its direction, as the radius table: the curtain tools' body_map reads the body
    row by row and needs every row's points at one height. Rows over the cut carry the first row up under the head (as
    render.body_points did); quads between rows."""
    zs = np.arange(RING_TOP, RING_BOTTOM - 1e-9, -RING_DZ)
    g = [(a, b) for a in np.linspace(0, 1, 6) for b in np.linspace(0, 1, 6) if a + b <= 1]
    S = np.concatenate([V[F[:, 0]] * (1 - a - b) + V[F[:, 1]] * a + V[F[:, 2]] * b for a, b in g])
    th = np.arctan2(S[:, 0] - AXIS[0], -(S[:, 1] - AXIS[1])); rho = np.hypot(S[:, 0] - AXIS[0], S[:, 1] - AXIS[1])
    ia = np.floor((th + np.pi) / (2 * np.pi) * RING_NA).astype(int) % RING_NA
    ir = np.round((RING_TOP - S[:, 2]) / RING_DZ).astype(int); ok = (ir >= 0) & (ir < len(zs))
    R = np.zeros((len(zs), RING_NA)); np.maximum.at(R, (ir[ok], ia[ok]), rho[ok])
    for i in range(len(zs)):
        row = R[i]
        if (row > 0).sum() >= 3 and (row == 0).any():
            k = np.where(row > 0)[0]
            R[i] = np.interp(np.arange(RING_NA), np.r_[k - RING_NA, k, k + RING_NA], np.r_[row[k], row[k], row[k]])
    first = next(i for i in range(len(zs)) if (R[i] > 0).sum() > 0.9 * RING_NA)
    R[:first] = R[first]
    for i in range(1, len(zs)):
        if (R[i] == 0).all():
            R[i] = R[i - 1]
    t = -np.pi + (np.arange(RING_NA) + 0.5) * 2 * np.pi / RING_NA
    P = np.stack([AXIS[0] + R * np.sin(t), AXIS[1] - R * np.cos(t), np.repeat(zs[:, None], RING_NA, 1)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(len(zs) - 1), np.arange(RING_NA), indexing='ij')
    a = i * RING_NA + j; b = i * RING_NA + (j + 1) % RING_NA
    Q = np.stack([a, a + RING_NA, b + RING_NA, b], -1).reshape(-1, 4)
    return P, Q


def vnormals(P, F):
    N = np.zeros_like(P)
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def load_skin(path, b2page):
    """The one skin in the hair frame (HH): V, triangles F, and lab per point."""
    z = np.load(path); b = np.load(b2page)
    P = float(b['s']) * (z['V'] - b['mb']) @ b['R'] + b['mw']
    V = np.c_[P[:, 0], -P[:, 2], P[:, 1]] / PAGE_HH
    Q = z['Q']; F = np.r_[Q[:, [0, 1, 2]], Q[:, [0, 2, 3]], z['Tr']] if len(z['Tr']) else np.r_[Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]
    return dict(V=V, F=F, lab=z['lab'])


def skin_body(S):
    """The skin's body: its faces wholly on lab 7 (skull base, neck and body), re-indexed."""
    f = S['F'][(S['lab'][S['F']] == 7).all(1)]
    used = np.unique(f); remap = -np.ones(len(S['V']), int); remap[used] = np.arange(len(used))
    return S['V'][used], remap[f]


def seam_height(head, body_all, F):
    """Where the body's neck takes over from the creator's: the highest section cut, from the creator neck's lowest
    ring up toward the chin, at which the body's neck is no narrower than the creator's (the sorceress build cuts the
    creator's neck the same way, "where the two necks are the same width"). Falls back to the creator neck's bottom."""
    lo = float(head[:, 2].min()); zs = np.arange(lo + 0.01, 0.0, 0.01)
    S = sections(head, body_all, zs)
    best = lo + 0.01
    for r in S:
        if 'head' in r and 'body' in r and r['body']['w'] >= r['head']['w']:
            best = r['z']
    return best, S


def build(out, head_path=HEAD_MESH, blend=BODY_BLEND, quick=False, log=print, skin_path=SKIN_MESH):
    cache = os.path.join(out, 'cache'); os.makedirs(cache, exist_ok=True)
    B = export_body(blend, cache)
    head = load_head(head_path, cache)
    hk = [file_hash(head_path), file_hash(blend)]
    F = SC.cached(cache, 'fit', hk + [SC.fn_key(fit), SC.fn_key(landmarks)], lambda: fit(head, B))
    allv = np.concatenate([to_head(B[n + '/v'], F) for n in BODY_PARTS if n + '/v' in B])
    cut, neck_sec = seam_height(head[0][0], allv, F)
    if skin_path and os.path.exists(skin_path):
        S = SC.cached(cache, 'skin', [file_hash(skin_path), file_hash(B2PAGE), SC.fn_key(load_skin)], lambda: load_skin(skin_path, B2PAGE))
        bv, bf = SC.cached(cache, 'body', [SC.arr_key(S['V'], S['F']), SC.fn_key(skin_body)], lambda: skin_body(S))
        np.savez_compressed(os.path.join(out, 'skin.npz'), V=S['V'] * M_PER_HH, F=S['F'], lab=S['lab'])
    else:
        bv, bf = SC.cached(cache, 'body', hk + [cut, SC.fn_key(body_mesh), SC.fn_key(to_head)], lambda: body_mesh(B, F, cut))
    table = SC.cached(cache, 'table', [SC.arr_key(bv, bf), SC.fn_key(radius_table)], lambda: radius_table(bv, bf))
    skin = head[0]
    fitj = dict(source=dict(head=head_path, head_md5=hk[0], blend=blend, blend_md5=hk[1], skin=skin_path),
                s_units_per_HH=F['s'], t_body=F['t'], c_head=F['c'], mm_per_unit=F['mm_per_unit'],
                creator_head=F['head'], body_head=F['body_head'], width_ratio=F['width_ratio'],
                depth_ratio=F['depth_ratio'], seam_z=cut, neck_sections=neck_sec)
    os.makedirs(out, exist_ok=True)
    json.dump(fitj, open(os.path.join(out, 'fit.json'), 'w'), indent=1)
    rv, rf = SC.cached(cache, 'rings', [SC.arr_key(bv, bf), SC.fn_key(ring_mesh)], lambda: ring_mesh(bv, bf))
    np.savez_compressed(os.path.join(out, 'body.npz'), body_v=rv * M_PER_HH, body_f=rf)
    np.savez_compressed(os.path.join(out, 'body-mesh.npz'), body_v=bv * M_PER_HH, body_f=bf)
    res = dict(head=dict(p=np.round(skin[0], 6).ravel().tolist(), n=np.round(vnormals(*skin), 5).ravel().tolist()),
               bodies=dict(mannequin=table),
               ears=[dict(p=np.round(P, 6).ravel().tolist(), n=np.round(vnormals(P, Fc), 5).ravel().tolist())
                     for P, Fc in head[3:5]],
               fit=dict(s=F['s'], t=F['t'], c=F['c'], seam_z=cut),
               source=dict(headmesh=head_path, blend=blend, skin=skin_path))
    with gzip.open(os.path.join(out, 'head.json.gz'), 'wt') as f:
        json.dump(res, f)
    log('mannequin: %s' % SC.report())
    return fitj


# ---------------------------------------------------------------- what the tools import
def head_mesh():
    """The creator head mesh path (HEADMESH arguments)."""
    return HEAD_MESH


def head_json(out=OUT):
    """The creator-format head with the body's radius table (in place of head-blender.json.gz / head.json.gz)."""
    return os.path.join(out, 'head.json.gz')


def body_npz(out=OUT):
    """The body mesh in metres in the head frame (in place of curtain-bangs/body.npz)."""
    return os.path.join(out, 'body.npz')


def body_table(out=OUT):
    return json.load(gzip.open(head_json(out)))['bodies']['mannequin']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build']); ap.add_argument('out', nargs='?', default=OUT)
    ap.add_argument('--head', default=HEAD_MESH); ap.add_argument('--blend', default=BODY_BLEND)
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    r = build(a.out, a.head, a.blend, a.quick)
    print(json.dumps({k: r[k] for k in ('s_units_per_HH', 'mm_per_unit', 'width_ratio', 'depth_ratio', 'seam_z')}, indent=1))
    print(json.dumps(r['creator_head'])); print(json.dumps(r['body_head']))


def bodies(head_path=None, out=OUT):
    """A head file's bodies (the creator export's character drapes, 'styles' and so on), with 'mannequin' the one
    mannequin's table. The hair tools' replacement for json.load(gzip.open(head))['bodies']."""
    b = dict(json.load(gzip.open(head_path))['bodies']) if head_path and os.path.exists(head_path) else {}
    b.setdefault('styles', {})
    b['mannequin'] = body_table(out)
    return b


def ring_body(out=OUT):
    """The body as the ring mesh (head heights, quads): what the hair tools' own table-to-mesh builders made, read
    from the one source instead."""
    d = np.load(body_npz(out))
    return (d['body_v'] / M_PER_HH).astype(np.float32), d['body_f'].astype(np.int32)
