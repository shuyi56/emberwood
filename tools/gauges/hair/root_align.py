"""Root alignment gauge: does every lock leave the scalp along the growth field, and how hard does it bend near the root?

    python3 tools/gauges/hair/root_align.py HEAD.json.gz GROOM.npz [--json OUT.json] [--pattern straight]

GROOM.npz holds roots (n, 3) and X (n, nodes, 3) in head heights, and optionally lock (a group id per lock; render.py's
groom format). Per lock it reads:
  off_field   the angle (deg) in the scalp's tangent plane between the lock's first segment and the growth field's comb
              direction at its root (root_patterns/study.py growth and comb, the same field curly_study.root_frames uses)
  turn_25/50  the angle (deg) between the lock's direction at the root and 25 / 50 mm down it
Reported per group as median / 90th percentile. The hair rule (CLAUDE.md, John 2026-12-19 "every operator must align
with the roots"): a lock leaves along the field, off_field median under 10 deg, and any comb, route, tuck, clump, wave or
cut leaves it there. Trouble looks like an off_field of tens of degrees, or a turn_25 well above the field's own curve:
the hair is pulled against its follicles (thick waves round 19: 18-54 deg off the field, 29-35 deg turned by 25 mm)."""
import argparse, json, os, sys
import numpy as np
_T = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
sys.path.insert(0, os.path.join(_T, 'hair')); sys.path.insert(0, os.path.join(_T, 'hair', 'root_patterns'))
import scalp_field as SF   # noqa: E402
import study as RP         # noqa: E402


def gauge(head, G, pattern='straight'):
    surf = SF.Surface(SF.load_head(head))
    R = np.asarray(G['roots'], float); X = np.asarray(G['X'], float)
    U = R - np.array(SF.CENTRE); U /= np.linalg.norm(U, axis=1, keepdims=True)
    N = surf.normals(U)
    pat = RP.PATTERNS[pattern]
    h, _ = RP.comb(R, N, pat, RP.growth(R, N, pat))
    tp = lambda v: v - (v * N).sum(1, keepdims=True) * N
    h = tp(h); h /= np.linalg.norm(h, axis=1, keepdims=True)
    T = np.diff(X, axis=1); seg = np.nanmedian(np.linalg.norm(T, axis=2)) / SF.MM
    T /= np.linalg.norm(T, axis=2, keepdims=True)
    t0 = tp(T[:, 0]); t0 /= np.linalg.norm(t0, axis=1, keepdims=True)
    off = np.degrees(np.arccos(np.clip((t0 * h).sum(1), -1, 1)))
    turn = lambda mm: np.degrees(np.arccos(np.clip((T[:, 0] * T[:, min(int(round(mm / seg)), T.shape[1] - 1)]).sum(1), -1, 1)))
    t25, t50 = turn(25), turn(50)
    grp = np.asarray(G['lock']) if 'lock' in G else np.zeros(len(R), int)
    out = {}
    for g in np.unique(grp):
        m = grp == g
        q = lambda a: [round(float(np.median(a[m])), 1), round(float(np.percentile(a[m], 90)), 1)]
        out[str(int(g))] = dict(locks=int(m.sum()), off_field=q(off), turn_25=q(t25), turn_50=q(t50))
    out['all'] = dict(locks=len(R), off_field=[round(float(np.median(off)), 1), round(float(np.percentile(off, 90)), 1)],
                      turn_25=[round(float(np.median(t25)), 1), round(float(np.percentile(t25, 90)), 1)])
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('head'); ap.add_argument('groom')
    ap.add_argument('--json'); ap.add_argument('--pattern', default='straight')
    a = ap.parse_args()
    r = gauge(a.head, dict(np.load(a.groom)), a.pattern)
    print(json.dumps(r, indent=1))
    if a.json:
        json.dump(r, open(a.json, 'w'), indent=1)
