"""How far the top band stands off the skull: the height of each top-band hair above the head over its first 120 mm,
median and 90th percentile of each hair's highest point (mm), from the body field of barrel_set's cache.

    python3 tools/hair/thick_waves/top_lift.py HEAD.json.gz CACHE SECTIONS.npy SETTLE.npz [...]"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import barrel_set as BS  # noqa: E402


def main():
    head, cache, secf = sys.argv[1:4]
    g = np.load(secf)
    SC, SF, HR = BS.SC, BS.SF, BS.HR
    hk = SC.arr_key(SF.load_head(head))
    sdf = SC.cached(cache, 'sdf_long', (hk, SC.fn_key(BS.stage_sdf)), lambda: BS.stage_sdf(head))
    for f in sys.argv[4:]:
        d = np.load(f)
        X = d['X']
        gi = g if len(X) == len(g) else None
        if gi is None:
            continue
        m = gi == 2
        k = int(120 / 4.0) + 1
        Q = X[m, :k].reshape(-1, 3)
        h = HR._sample(sdf, Q)[0].reshape(m.sum(), k) / BS.MM
        top = h.max(1)
        print('%s: top band off the head, highest point per hair: median %.1f mm, p90 %.1f mm' %
              (os.path.basename(os.path.dirname(f)) + '/' + os.path.basename(f), np.median(top), np.percentile(top, 90)))


if __name__ == '__main__':
    main()
