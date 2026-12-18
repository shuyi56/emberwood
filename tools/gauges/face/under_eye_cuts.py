#!/usr/bin/env python3
"""Under-eye cuts: vertical sections from the lower lid down the cheek, read as the lid-cheek S.

    python3 tools/gauges/face/under_eye_cuts.py OUT_DIR HEAD.json [HEAD.json ...] [--ref REF.json] [--x 14,18,22,30,38]

Each head is cut vertically (front depth map, 0.5 mm) at the given distances off the midline, both sides averaged,
from 2 to 40 mm below the eyes' centre. A young face reads as an S down each cut: the lid fat's roll (convex), the seam
along the rim where the tear trough ligament and the orbicularis retaining ligament tie the skin down (concave), then
the cheek's mound (convex) (Rohrich and Pessa 2007; Wong et al. 2012). The gauge reports for each cut:

  segments   the convex (v) and concave (c) runs, mm below the eyes' centre, top to bottom
  s_profile  pass when a seam (concave, 3 mm or longer, centred 8 to 24 mm below) has a convex run above it and the
             cheek's mound (convex, 5 mm or longer, within 6 mm) below it; cuts inside the canthus (x < 17) are not checked
  dz         (with --ref) the depth against the reference head at 8, 11, ... 32 mm below: + is forward
  dz_pass    every |dz| within DZ_TOL

Writes OUT_DIR/cuts.png (each cut with its straight trend taken off, so the S shows) and OUT_DIR/report.json.
Built for the constrained midface (docs/clothing-solvers/face-midface-constraints-retrospective.md): these cuts showed
the missing S, the over-deep outer seam and the proud inner corner when the renders did not.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import face_flows as FF

XS = (14, 18, 22, 30, 38)      # mm off the midline: beside the nose, the inner corner, the inner iris, the pupil line, the outer iris
TOP, BOTTOM, STEP = 2.0, 40.0, 0.5      # mm below the eyes' centre
DZ_AT = tuple(range(8, 34, 3))      # mm below the eyes' centre
DZ_TOL = 1.5      # mm (E: about the depth of the seam itself in the original, 1 to 2 mm)
SEAM = (8.0, 24.0)      # mm below: where the lid-cheek seam may lie (the rim is about 14 to 18 mm below the pupil; eye_hollow)
SEAM_LEN, MOUND_LEN, MOUND_GAP = 3.0, 5.0, 6.0      # mm (E): a seam and a mound long enough to read, not a ripple
S_FROM = 17.0      # mm off the midline: the S is checked only from the canthus out (half the intercanthal width, 31.4 mm in women, PMC6714104); beside the nose there is no lid
CURV_MIN = 0.02      # 1/mm: smaller bends count as flat


def _grid(head, cache):
    from scipy.interpolate import RegularGridInterpolator as RGI
    V, F, _, cs = FF.load(head); xs, ys, Z = FF.heightmap(V, F, cs, step=0.5, cache=cache)
    return RGI((ys, xs), Z, bounds_error=False), float(cs[:, 1].mean())


def cut(g, cy, x):
    yy = np.arange(cy - BOTTOM, cy - TOP + 1e-6, STEP); z = (g(np.c_[yy, -np.full_like(yy, x)]) + g(np.c_[yy, np.full_like(yy, x)])) / 2
    return cy - yy, z      # (mm below the centre, depth)


def segments(below, z):
    """convex and concave runs down the cut, top first"""
    o = np.argsort(below); b, z = below[o], z[o]; ok = np.isfinite(z)
    if ok.sum() < 8: return []
    zf = np.interp(b, b[ok], z[ok]); c2 = np.convolve(np.gradient(np.gradient(zf, STEP), STEP), np.ones(5) / 5, 'same')
    sg = np.where(np.abs(c2) > CURV_MIN, -np.sign(c2), 0)      # (+1 convex: bulging forward)
    out, st = [], 0
    for i in range(1, len(sg) + 1):
        if i == len(sg) or sg[i] != sg[st]:
            if i - st >= 3 and sg[st] != 0: out.append(('v' if sg[st] > 0 else 'c', round(float(b[st]), 1), round(float(b[i - 1]), 1)))
            st = i
    return out


def s_profile(segs):
    """a seam (concave, at least SEAM_LEN long, centred in SEAM) with a convex run above it and the cheek's mound
    (convex, at least MOUND_LEN long, starting within MOUND_GAP of the seam's end) below it"""
    for k, s in enumerate(segs):
        if s[0] != 'c' or s[2] - s[1] < SEAM_LEN or not SEAM[0] <= (s[1] + s[2]) / 2 <= SEAM[1]: continue
        if any(t[0] == 'v' for t in segs[:k]) and any(t[0] == 'v' and t[2] - t[1] >= MOUND_LEN and t[1] - s[2] <= MOUND_GAP for t in segs[k + 1:]): return True
    return False


def main(a):
    ref = None; xs = XS
    if '--ref' in a: i = a.index('--ref'); ref = a[i + 1]; a = a[:i] + a[i + 2:]
    if '--x' in a: i = a.index('--x'); xs = tuple(float(v) for v in a[i + 1].split(',')); a = a[:i] + a[i + 2:]
    out, heads = a[0], a[1:]; os.makedirs(out, exist_ok=True); cache = os.path.join(out, 'cache')
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(xs), figsize=(4 * len(xs), 6), squeeze=False); ax = ax[0]
    gr = _grid(ref, cache) if ref else None; rep = {}
    for hi, h in enumerate(([ref] if ref else []) + heads):
        g, cy = _grid(h, cache); name = os.path.basename(os.path.dirname(os.path.abspath(h))) + '/' + os.path.basename(h); r = {}
        for k, x in enumerate(xs):
            b, z = cut(g, cy, x); ok = np.isfinite(z) & (z > np.nanmedian(z) - 15)
            if ok.sum() > 8:
                A = np.polyfit(b[ok], z[ok], 1); ax[k].plot(np.where(ok, z - np.polyval(A, b), np.nan), -b, label=name, color='#888' if (ref and hi == 0) else None, lw=2 if (ref and hi == 0) else 1.3)
            sg = segments(b, np.where(ok, z, np.nan)); e = dict(segments=sg, s_profile=s_profile(sg) if x >= S_FROM else None)
            if gr and h != ref:
                dz = [float(g([[cy - d, x]])[0] - gr[0]([[cy - d, x]])[0]) for d in DZ_AT]; e['dz'] = {str(d): round(v, 2) for d, v in zip(DZ_AT, dz)}; e['dz_pass'] = bool(np.all(np.abs(dz) <= DZ_TOL))
            r['x%g' % x] = e
        rep[name] = dict(cuts=r, s_profile_all=all(e['s_profile'] for e in r.values() if e['s_profile'] is not None), dz_pass_all=all(e.get('dz_pass', True) for e in r.values()))
    for k, x in enumerate(xs):
        ax[k].set_title('x = %g mm' % x); ax[k].grid(alpha=.3); ax[k].axhspan(-SEAM[1], -SEAM[0], color='#c80', alpha=.06)
        ax[k].set_xlabel('depth minus straight trend (mm), forward ->'); ax[k].set_ylabel('mm below the eyes\' centre')
    ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(out, 'cuts.png'), dpi=60)
    json.dump(dict(ref=ref, x=list(xs), dz_tol=DZ_TOL, seam=SEAM, heads=rep), open(os.path.join(out, 'report.json'), 'w'), indent=1)
    for n, v in rep.items():
        print(n, 'S:', 'pass' if v['s_profile_all'] else 'FAIL', ' dz:', 'pass' if v['dz_pass_all'] else 'FAIL')
        for c, e in v['cuts'].items(): print('  %-4s %s%s' % (c, ' '.join('%s[%g..%g]' % s for s in e['segments']), ('  dz ' + ' '.join('%s:%+.1f' % kv for kv in e['dz'].items())) if 'dz' in e else ''))


if __name__ == '__main__':
    main(sys.argv[1:])
