"""Root lift: every hair leaves the scalp at its region's measured exit angle, and the hair lying over those roots is
pushed out over them, so the layer has the thickness real roots give it.

    python3 tools/hair/root_lift.py GROOM.npz OUT.npz [--bend-mm 4] [--report REP.json] [--sections OUT.png]
    import root_lift as RL; P2, rep = RL.lift(P, n)

GROOM.npz holds P (points in head heights, hair frame: x across, y back, z up from the chin) and n (points per strand),
as pony_joint.py writes it. The output has the same layout, the same strands and the same segment lengths.

John 2026-12-13, "fix the problems with how you shade how roots rise ... give depth proper information so they don't
look flat". MEASURED on the low pony (joint.npz, 400 front strands, height over a plane fitted to the 16 nearest roots):
the roots left the scalp at a median 3.9 degrees (p10 -2, p90 10) and stood 0.14 mm off it 2 mm along, 0.42 mm at 8 mm;
the front layer was 0.9 mm thick at the median, 2.2 mm at p90. Real exit angles to the skin, by region:
  - frontal hairline 10-20 degrees, measured mean 17.4 (Ramesh et al., "Comparison of hair shafts angles using a curved
    blade", PMC5939005: 14.3-23.1 at the anterior hairline);
  - frontotemporal angle 10-15, temporal hairline 5-10, mid-scalp 30-45 (hairline design tables used in restoration
    surgery, Charles Medical Group, "temporal points hairline design");
  - occipital 6.4 to 35 (Rose et al., as cited by Ramesh et al.).
So the roots lay 4 to 10 times flatter than real hair, and with no hair under the top layer the depth bake had nothing
to darken.

What is done, per strand:
  1. its exit angle theta: the hairline value for its place round the head (THETA_FRONT ahead, THETA_FT at the
     frontotemporal angle, THETA_SIDE at the temples and the nape), eased to THETA_MID over the TRANSITION_MM behind the
     hairline (the transition zone of a natural hairline, 0.5-1 cm, same restoration sources);
  2. its own rise: height h(s) = (s1 sin theta / 2) (1 - (1 - s / s1)^2) over the bend length s1 (BEND_MM), so it leaves
     at exactly theta and lies over into the style by s1;
  3. the layer: past s1 every point is lifted by the rise of the roots under it (the mean of s1 sin theta / 2 over the
     roots within FIELD_MM of it), so the hair from ahead passes over the risen roots instead of through them. The lift
     fades out over points already more than FADE_MM off the scalp (the tail, the gathered hair at the band);
  4. the strand is walked again keeping every segment's own length.
EXPERIMENTAL: BEND_MM (no measured value for how soon slicked-back hair lies down; 4 mm keeps the hump under 1.3 mm at
mid-scalp) and the fade.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

HH_MM = 219.0
MM = 1.0 / HH_MM
CENTRE = np.array([0.0, 0.06, 0.56])     # the skull's centre (scalp_field.CENTRE)
THETA_FRONT = 17.4                       # SOURCED: anterior hairline, mean (Ramesh et al.)
THETA_FT = 12.5                          # SOURCED: frontotemporal angle, 10-15
THETA_SIDE = 7.5                         # SOURCED: temporal hairline 5-10 (the nape's low hairline taken the same)
THETA_MID = 37.5                         # SOURCED: mid-scalp 30-45
AZ_FRONT, AZ_FT, AZ_SIDE = 25.0, 45.0, 65.0   # degrees round from straight ahead: front, frontotemporal, temple
TRANSITION_MM = 10.0                     # SOURCED: a natural hairline's transition zone, 0.5-1 cm
EDGE_MM = 1.0                            # a root whose neighbours' centre sits this far to one side is on the hairline
BEND_MM = 4.0                            # EXPERIMENTAL: where the risen root has laid over into the style
FIELD_MM = 3.0                           # the roots counted under a point
FADE_MM = 4.0                            # EXPERIMENTAL: the lift fades over points FADE_MM to 2 FADE_MM off the scalp
VERSION = 'root_lift-1'


def sstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def scalp_frame(R, k=16):
    """Per root: the scalp's outward normal (a plane through its k nearest roots) and whether it is on the hairline."""
    tree = cKDTree(R)
    _, ii = tree.query(R, k=k)
    X = R[ii] - R[ii].mean(1, keepdims=True)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    N = vt[:, 2, :]
    N *= np.sign(np.einsum('ij,ij->i', N, R - CENTRE))[:, None]
    off = R[ii].mean(1) - R
    off -= np.einsum('ij,ij->i', off, N)[:, None] * N
    edge = np.linalg.norm(off, axis=1) > EDGE_MM * MM
    return tree, N, edge


def exit_angle(R, edge):
    """Each root's exit angle, degrees: the hairline's value for its place round the head, eased to mid-scalp."""
    az = np.degrees(np.arctan2(np.abs(R[:, 0]), -(R[:, 1] - CENTRE[1])))
    hl = np.interp(az, [AZ_FRONT, AZ_FT, AZ_SIDE], [THETA_FRONT, THETA_FT, THETA_SIDE])
    if edge.any():
        d_e, _ = cKDTree(R[edge]).query(R)
    else:
        d_e = np.full(len(R), np.inf)
    return hl + (THETA_MID - hl) * sstep(d_e / (TRANSITION_MM * MM)), d_e / MM


def heights(P, tree, R, N, k=16):
    """Height off the scalp (mm) of each point, over the plane of its nearest roots, and that plane's normal."""
    dd, ii = tree.query(P, k=k, workers=-1)          # (all cores: the same neighbours, 4x faster on 11.6M points)
    c = R[ii].mean(1)
    nrm = N[ii].mean(1)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    return np.einsum('ij,ij->i', P - c, nrm) / MM, nrm, dd[:, 0] / MM


def lift(P, n, bend_mm=BEND_MM):
    n = np.asarray(n, int)
    st = np.r_[0, np.cumsum(n)[:-1]]
    R = P[st]
    tree, N, edge = scalp_frame(R)
    theta, d_edge = exit_angle(R, edge)
    hump = 0.5 * bend_mm * np.sin(np.radians(theta))                       # mm, each root's own rise at the bend
    sid = np.repeat(np.arange(len(n)), n)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    seg[st[1:] - 1] = 0.0
    s = np.cumsum(np.r_[0.0, seg]) / MM
    s -= s[st][sid]                                                          # mm along each strand
    h_old, nrm, d_root = heights(P, tree, R, N)
    # the roots' rise under each point
    dd, ii = tree.query(P, k=12, workers=-1)
    wf = (dd < FIELD_MM * MM).astype(float)
    field = (hump[ii] * wf).sum(1) / np.maximum(wf.sum(1), 1.0)
    u = np.clip(s / bend_mm, 0.0, 1.0)
    own = hump[sid] * (1 - (1 - u) ** 2)
    up = (1 - u) * own + u * field
    up *= 1 - sstep((h_old - FADE_MM) / FADE_MM)
    up *= 1 - sstep((d_root - 2 * FIELD_MM) / (2 * FIELD_MM))               # no scalp under it: no lift
    Q = P + nrm * (up * MM)[:, None]
    # walk each strand again with its own segment lengths
    out = Q.copy()
    for a, c in zip(st, n):
        if c < 2:
            continue
        d = np.diff(Q[a:a + c], axis=0)
        L = np.linalg.norm(np.diff(P[a:a + c], axis=0), axis=1)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        out[a + 1:a + c] = P[a] + np.cumsum(d * L[:, None], axis=0)
    h_new, _, _ = heights(out, tree, R, N)
    rep = dict(version=VERSION, strands=int(len(n)), bend_mm=bend_mm,
               theta_deg=dict(p10=round(float(np.percentile(theta, 10)), 1), p50=round(float(np.median(theta)), 1),
                              p90=round(float(np.percentile(theta, 90)), 1)),
               hairline_roots=int(edge.sum()),
               lift_mm=dict(p50=round(float(np.median(up)), 2), p90=round(float(np.percentile(up, 90)), 2),
                            max=round(float(up.max()), 2)))
    return out, dict(rep, theta=theta, d_edge=d_edge, h_old=h_old, h_new=h_new, s=s, sid=sid, st=st)


def gauge(P, n, st, tree, R, N, front, xs=(1, 2, 3, 5, 8, 12, 20)):
    """Exit angle over the first 2 mm and height off the scalp at xs mm along, for the given strands."""
    rows = []
    for i in front:
        p = P[st[i]:st[i] + n[i]]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))] / MM
        q = np.array([np.interp((0,) + tuple(xs), s, p[:, k]) for k in range(3)]).T
        h, _, _ = heights(q, tree, R, N)
        rows.append(h - h[0])
    H = np.array(rows)
    ang = np.degrees(np.arcsin(np.clip(H[:, 2] / 2.0, -1, 1)))
    return dict(exit_deg=[round(float(v), 1) for v in np.percentile(ang, [10, 50, 90])],
                **{'h_%gmm' % x: [round(float(v), 2) for v in np.percentile(H[:, k + 1], [10, 50, 90])]
                   for k, x in enumerate(xs)})


def sections(P0, P1, path, cuts=(0.0, 0.12, 0.22)):
    """Section cuts across the head at x = cuts (head heights): the hair points within 0.6 mm of each plane, before
    (grey) and after (orange), as a side view of the front half of the head."""
    from PIL import Image, ImageDraw
    W, Hh = 900, 520
    im = Image.new('RGB', (W, Hh * len(cuts)), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    y0, y1, z0, z1 = -0.42, 0.25, 0.55, 1.08
    for r, x in enumerate(cuts):
        for Pp, col in ((P0, (150, 150, 150)), (P1, (220, 110, 30))):
            m = (np.abs(Pp[:, 0] - x) < 0.6 * MM) & (Pp[:, 1] < y1) & (Pp[:, 2] > z0)
            q = Pp[m]
            px = (q[:, 1] - y0) / (y1 - y0) * W
            py = r * Hh + (z1 - q[:, 2]) / (z1 - z0) * Hh
            for a, b in zip(px, py):
                dr.point((a, b), fill=col)
        dr.text((8, r * Hh + 6), 'section x = %.0f mm: grey before, orange after (front at left)' % (x / MM), fill=(0, 0, 0))
    im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('groom'); ap.add_argument('out')
    ap.add_argument('--bend-mm', type=float, default=BEND_MM)
    ap.add_argument('--report'); ap.add_argument('--sections')
    a = ap.parse_args()
    d = np.load(a.groom)
    P, n = d['P'].astype(np.float64), d['n'].astype(int)
    key = hashlib.sha1(P.tobytes() + n.tobytes() + repr((a.bend_mm, VERSION, open(__file__).read())).encode()).hexdigest()[:16]
    if os.path.exists(a.out) and os.path.exists(a.out + '.key') and open(a.out + '.key').read() == key:
        print('cached', a.out); Q = np.load(a.out)['P']
    else:
        Q, rep = lift(P, n, a.bend_mm)
        np.savez(a.out, P=Q.astype(np.float32), n=n)
        open(a.out + '.key', 'w').write(key)
    st = np.r_[0, np.cumsum(n)[:-1]]
    R = P[st]
    tree, N, edge = scalp_frame(R)
    front = np.where((R[:, 1] < CENTRE[1] - 0.05) & (R[:, 2] > CENTRE[2]))[0]
    front = np.random.default_rng(1).choice(front, min(400, len(front)), replace=False)
    g = dict(before=gauge(P, n, st, tree, R, N, front), after=gauge(Q, n, st, tree, R, N, front))
    th, de = exit_angle(R, edge)
    g['theta_front_strands'] = [round(float(v), 1) for v in np.percentile(th[front], [10, 50, 90])]
    print(json.dumps(g, indent=1))
    if a.report:
        json.dump(g, open(a.report, 'w'), indent=1)
    if a.sections:
        sections(P, Q, a.sections)


if __name__ == '__main__':
    main()
