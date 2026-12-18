#!/usr/bin/env python3
"""Face outline: the front outline from the cheekbone to the chin filled out to an egg, as one smooth sideways warp.

    python3 tools/solvers/face/face_outline.py GEO.json OUT.json [fill=1.0]

John 2026-12-14 (marking the cheek-to-jaw line): "more bad lines here"; "my sliders should not take precedent over
correctness". The ideal outline is "egg-shaped", with "no subzygomatic depression" and a "smooth and continuous"
mandible line; "almost straight lines from the zygoma arch down to a narrow chin" is the V face (expert consensus on
face shape, PMC7605391). Her outline had a 41 mm straight run and lay up to 2.3 mm inside the egg through her own
widest point and chin (tools/gauges/face/face_flows.py). The warp moves each point sideways by the egg's shortfall at
its height (none where she is already on or outside the egg), in full at the outline, fading to none by 0.35 of the
half width (the nose, mouth and eyes do not move) and over the back of the head. One closed-form stage, under 2 s:
nothing to cache. EXPERIMENTAL: the fill's reach toward the midline (0.35) has no source.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'gauges', 'face'))
import face_flows as FF
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast  # noqa: E402      (face_rs when installed; fast.dump writes JSON with the C encoder)

REACH = 0.35


def main(a):
    geo, out = a[0], a[1]; pr = dict(fill=1.0); pr.update({k: float(v) for k, v in (x.split('=') for x in a[2:])})
    d = json.load(open(geo)); V, F, used, cs = FF.load(geo); ys_, zs_, L = FF.landmarks(V, F, cs); r0, (ys, w, ell) = FF.outline(V, used, L, cs)
    short = FF.smooth(np.maximum(ell - w, 0.0), 9) * pr['fill']; short[ys > ys[-1] - 6] *= np.clip((ys[-1] - ys[ys > ys[-1] - 6]) / 6, 0, 1)
    lo = ys[0]; fade_lo = np.clip((ys - lo) / 8.0, 0, 1); short *= fade_lo      # (none at the chin's own point: its width is the chin's, not the cheek's)
    y = V[:, 1]; dv = np.interp(y, ys, short, left=0, right=0); wv = np.interp(y, ys, w, left=w[0], right=w[-1]); t = np.clip((np.abs(V[:, 0]) / wv - REACH) / (1 - REACH), 0, 1.2); g = np.minimum(t, 1) ** 2 * (3 - 2 * np.minimum(t, 1))
    zf = V[:, 2].max(); back = np.clip((V[:, 2] - (zf - 135.0)) / 25.0, 0, 1); V2 = V.copy(); V2[:, 0] += np.sign(V[:, 0]) * dv * g * back
    d['nt']['v'] = (V2 / FF.K).ravel().tolist(); d.setdefault('info', {})['outline_fill'] = dict(max_mm=float(short.max()), fill=pr['fill']); fast.dump(d, out)
    r1, _ = FF.outline(V2, used, L, cs); print(json.dumps(dict(before=r0, after=r1, most_filled_mm=round(float(short.max()), 2))))


if __name__ == '__main__':
    main(sys.argv[1:])
