"""Solve the shadow root and lowlight dye shares (N, gold-copper W, violet V) over the filler (FILL_LEVELS) for a target hue
and chroma at levels 6 and 7: python3 tools/hair/dye_fill_solve.py STAGES_DIR (a blonde_render stages dir with tables,
pigment). Prints the three best shares per target. Round 3h took its ROOT_DYE and LOW_DYE from it."""
import sys, glob, os, pickle, numpy as np
sys.path.insert(0, '/home/user/emberwood/tools/hair'); import hair_blonde as HB
from scipy.optimize import brentq
st = sys.argv[1]
pk = lambda p: pickle.load(open(sorted(glob.glob(st + '/' + p + '-*'), key=os.path.getmtime)[-1], 'rb'))
T = pk('tables'); par, _ = pk('pigment'); P = HB.Pigment(par)
xo = lambda lv: np.interp(lv, T.lv, T.x_of_lv)
def lch(s):
    L = HB.lab(P.show(s[None]))[0]; return np.array([L[0], np.hypot(L[1], L[2]), np.degrees(np.arctan2(L[2], L[1]))])
xh = xo(9.5); best = []
for tgt, fl, H, C in [(6, 2, 59, 17), (7, 2, 61, 17.5), (7, None, 61, 17.5)]:
    s = P.sigma(np.array([xh if fl is None else min(xh, xo(tgt + fl))]))[0]; tl = P.level_L(tgt); res = []
    for w in np.linspace(0, 0.8, 17):
        for v in np.linspace(0, 0.5, 21):
            if w + v > 1: continue
            dye = (1 - w - v) * HB._n(HB.EU) + w * HB.TONER_W + v * HB._n(HB.VIOLET)
            a = brentq(lambda a: HB.lab(P.show((s + a * dye)[None]))[0][0] - tl, 0, 80)
            q = lch(s + a * dye); res.append((abs(q[2] - H) + 2 * abs(q[1] - C), w, v, *q))
    res.sort(); print('target', tgt, 'fill', fl, ['err %.1f W %.2f V %.3f -> L %.1f C %.1f h %.0f' % r for r in res[:3]])
