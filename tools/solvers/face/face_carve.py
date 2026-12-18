#!/usr/bin/env python3
"""Face carve: the whole face reshaped in a carver's order, one cut a stage, each cut cached.

    python3 tools/solvers/face/face_carve.py GEO.json OUTDIR [--cache DIR] [--upto N]

GEO.json is a solved head (`nt` {v, f} in page units, `eyes`). A carver works from the big planes to the small forms and
never adds a feature: the saddle between the eyes and the sockets first, the face's front-to-side edge, then the face
cut away from the nose, the mouth's barrel, and the wing and nostrils last (Enlow, Carving a Nose, Woodcarving
Illustrated; Geisler-Moroder, Carving the Head in the Classic European Tradition). Each cut here is a smooth move of the
skin in one region, sized from a measured gap in `tools/gauges/face/face_flows.py`, and written to OUTDIR/cutN.json so
the gauge and sections can be run after each. The eyeballs never move.

Cuts (CUTS below; every size is flagged with its source):
  1 saddle     the forehead-to-nose angle. On a digital face the saddle is deepened by bringing the glabella forward,
               not by sinking the root: the root is already close to the corneal plane.
"""
import os, sys, json, argparse
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'hair'))
import stage_cache as sc

MM = 25.07      # mm per page unit

CUTS = dict(
    saddle=dict(
        lift=3.2,        # (2.5, the sum below, measured 136.7; 3.0 measured 135.1; 3.2 clears the norm) mm the glabella comes forward. From the profile: root (y 122, z 92.3), glabella 10 mm above and 0.6 mm
                         # ahead, tip 37 mm below and 19.6 ahead give 148 deg; 3.1 mm ahead gives 132 (norm 115 to 135, Powell
                         # and Humphreys as quoted in face_flows.py). The root stays: it is 8.8 mm ahead of the corneal apex and
                         # the commonly quoted floor is 9 (Byrd and Hobar 1993, not re-read)
        sx=20.0,         # PROVISIONAL: mm, the lift's half-width: over the brows' inner halves (inner corners 30.7 mm apart)
        up=24.0, down=4.0,     # PROVISIONAL: mm, its reach up the forehead and down toward the root (0.1 mm left at the root).
                         # Round 1 (14 wide, 9 up) read as a knob between the brows: the lift is carried up and out so the
                         # forehead's plane comes forward with it
    ),
)


def load(geo):
    d = json.load(open(geo)); V = np.array(d['nt']['v'], float).reshape(-1, 3) * MM
    return d, V


def midline(V, y0, y1, step=0.5):
    ys = np.arange(y0, y1, step); z = np.full(len(ys), np.nan)
    for i, y in enumerate(ys):
        s = (np.abs(V[:, 0]) < 1.5) & (np.abs(V[:, 1] - y) < 0.8) & (V[:, 2] > 40)
        if s.any(): z[i] = V[s, 2].max()
    return ys, z


def landmarks(V, eye_y):
    """tip, root (deepest point over the tip) and glabella (most forward in the 30 mm over the root), as face_flows reads them"""
    ys, z = midline(V, eye_y - 60, eye_y + 50); it = int(np.nanargmax(np.where(ys < eye_y - 15, z, np.nan)))
    ir = it + int(np.nanargmin(z[it:it + 120])); ig = ir + int(np.nanargmax(z[ir:ir + 60]))
    return dict(tip=[float(ys[it]), float(z[it])], root=[float(ys[ir]), float(z[ir])], glabella=[float(ys[ig]), float(z[ig])])


def saddle(V, lm, C):
    gy = lm['glabella'][0]; dy = V[:, 1] - gy
    w = np.exp(-0.5 * (V[:, 0] / C['sx']) ** 2) * np.exp(-0.5 * (dy / np.where(dy > 0, C['up'], C['down'])) ** 2)
    front = V[:, 2] > lm['root'][1] - 40
    s = np.where(front, C['lift'] * w, 0.0); V2 = V.copy(); V2[:, 2] += s
    return dict(V=V2, moved=int((s > 0.05).sum()), max=float(s.max()))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('geo'); ap.add_argument('out'); ap.add_argument('--cache', default=None); ap.add_argument('--upto', type=int, default=99)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); cache = a.cache or os.path.join(a.out, 'cache')
    d, V = load(a.geo); eye_y = float(np.mean([np.array(e['v'], float).reshape(-1, 3)[:, 1].mean() * MM for e in d['eyes']]))
    key = [str(V.shape), float(V.sum())]; rep = {}
    lm = sc.cached(cache, 'landmarks', [key, sc.fn_key(landmarks), sc.fn_key(midline)], lambda: landmarks(V, eye_y)); rep['landmarks'] = lm
    stages = [('saddle', saddle)]
    for n, (name, fn) in enumerate(stages, 1):
        if n > a.upto: break
        R = sc.cached(cache, name, [key, sc.fn_key(fn), lm, CUTS[name]], lambda: fn(V, lm, CUTS[name]))
        V = R['V']; key = [key, name, CUTS[name]]; rep[name] = {k: v for k, v in R.items() if k != 'V'}
        d['nt']['v'] = (V / MM).ravel().round(7).tolist(); json.dump(d, open(os.path.join(a.out, 'cut%d.json' % n), 'w'))
    rep['seconds'] = sc.report(); json.dump(rep, open(os.path.join(a.out, 'carve.json'), 'w'), indent=1, default=float); print(json.dumps(rep, indent=1, default=float))


if __name__ == '__main__':
    main()
