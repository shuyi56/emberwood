#!/usr/bin/env python3
"""The eye hollow as curves built from parameters: the orbit's rim, its depth, the brow's line and the fat under it.

    python3 tools/solvers/face/eye_hollow.py OUT.png [key=value ...]      draws the curves (the builder's own check)

eye_region.py takes every rim and brow value from here. The frame is the eyeball's: mm from the pupil's centre, x
toward the ear, y up, depth along the eye's axis from the cornea's apex (behind is negative). theta is the angle
round the pupil, 0 toward the ear, 90 up.

Four curves:
  rim_rho(theta)    the bony rim seen from the front: a rounded rectangle (superellipse), wider than tall, its outer
                    end tipped down, the eyeball nearer its roof and its outer wall than its middle
  rim_back(theta)   how far the rim's edge lies behind the cornea, through four measured sides
  rim_tissue(theta) the soft tissue's depth over the rim, through four measured places
  brow_up(x)        the height of the brow's most forward line above the pupil: level at its two ends, peaked over
                    the outer third
and one volume: fat_pad(theta), how far the fat under the brow stands forward of the straight line from the lid's
crease to the rim's skin (the fold over the lid is skin draped on it): least by the nose, most at the outer third.

PARAMS: name: (default, low, high, source). E marks a value with no measurement behind it.
"""
import sys

import numpy as np

PARAMS = {
    # the rim's outline
    'orbW': (38.8, 35.0, 43.0, "orbit breadth, dacryon to ectoconchion: Howells' women (OBB); range: Botwe 2017 CT widths 40.0 to 48.2 are a wider chord, so the low and high are E"),
    'orbIndex': (0.84, 0.72, 0.94, "height over breadth: Howells' women 32.7 / 38.8; range Botwe et al. 2017 (PMC5505022), women 71.9 to 93.7 percent"),
    'orbSquare': (2.6, 2.0, 4.0, "superellipse exponent, 2 an ellipse, higher squarer: E (the repo's skull uses 2.3)"),
    'orbTilt': (8.0, 0.0, 15.0, "degrees the outer end is tipped down: E"),
    'globeOut': (1.5, 0.0, 3.0, "mm the eyeball sits toward the ear from the opening's middle: Eckstein 2011 (rim 4.6 mm from the globe at the ear side, 7.6 at the nose); Stephan and Davidson 2008, 1 to 2 mm"),
    'globeUp': (1.45, 0.0, 3.0, "mm the eyeball sits above the opening's middle: Eckstein 2011 (3.7 above, 6.6 below)"),
    # the rim's depth behind the cornea: Kim et al. 2017 (PMC5386925), 71 women aged 20 to 30; low and high are 2 SD
    'backEar': (17.9, 14.3, 21.5, "Kim 2017, 17.9 +/- 1.8"),
    'backUp': (6.3, 2.5, 10.1, "Kim 2017, 6.3 +/- 1.9"),
    'backNose': (5.8, 1.8, 9.8, "Kim 2017, 5.8 +/- 2.0; tied to the nose's profile, so move it with the nose"),
    'backDown': (12.4, 7.8, 17.0, "Kim 2017, 12.4 +/- 2.3"),
    # tissue over the rim: De Greef et al. 2006, women 18 to 29; low and high are 2 SD
    'tisEar': (5.0, 2.8, 7.2, "De Greef 2006, mid lateral orbit 5.0 +/- 1.1"),
    'tisUp': (5.4, 3.4, 7.4, "De Greef 2006, supraorbital 5.4 +/- 1.0"),
    'tisNose': (3.7, 2.5, 4.9, "De Greef 2006, lateral nasal 3.7 +/- 0.6"),
    'tisDown': (9.4, 5.2, 13.6, "De Greef 2006, suborbital 9.4 +/- 2.1"),
    # the brow's most forward line
    'browEnds': (16.5, 14.0, 20.0, "mm above the pupil at the brow's two ends, level with each other (Yalcinkaya et al. 2016, PubMed 25348339): this head's own ridge height, kept (E)"),
    'browPeak': (20.5, 16.5, 24.0, "mm above the pupil at the peak: E (the brow hair's peak is 24.2 +/- 2.6 above the outer corner, Vaca et al. 2021, PMC8830303; the ridge under it is lower)"),
    'browPeakX': (8.9, 5.9, 11.5, "mm toward the ear from the pupil: 2.6 +/- 2.3 mm inside the outer corner (Vaca 2021); low: over the iris's outer edge (Yalcinkaya 2016)"),
    'browAhead': (10.0, 8.0, 12.0, "mm the brow's skin stands ahead of the cornea: Yaremchuk"),
    'noseFollow': (1.0, 0.0, 1.0, "how far the hollow's nose side is the nose's own wall as it stands (1) or bone plus tissue (0). At 1 the nose's profile is not moved, and the bone depth it implies is reported against backNose's range"),
    # the fat under the brow
    'padFull': (1.5, 0.0, 4.0, "mm the fat pad stands forward of the line from the crease to the rim's skin, at its fullest: E (no depth measured; full, not hollow, rated attractive: Vaca 2021)"),
    'padNose': (0.57, 0.0, 1.0, "the pad by the nose as a share of its fullest: the fold is 1.21 times the visible lid at the inner iris edge and 2.13 times at the outer corner (Vaca 2021)"),
}


def defaults():
    return {k: v[0] for k, v in PARAMS.items()}


def harm(v, t):
    """a smooth closed curve through four values at theta 0, 90, 180, 270 (degrees)"""
    t = np.radians(t); return sum(v) / 4 + (v[0] - v[2]) / 2 * np.cos(t) + (v[1] - v[3]) / 2 * np.sin(t) + (v[0] + v[2] - v[1] - v[3]) / 4 * np.cos(2 * t)


def rim_xy(pr, n=720):
    """the rim's outline as points (x toward the ear, y up) about the pupil"""
    a, b, e = pr['orbW'] / 2, pr['orbW'] * pr['orbIndex'] / 2, pr['orbSquare']; t = np.linspace(0, 2 * np.pi, n, endpoint=False); c, s = np.cos(t), np.sin(t)
    x = a * np.sign(c) * np.abs(c) ** (2 / e); y = b * np.sign(s) * np.abs(s) ** (2 / e); k = np.radians(-pr['orbTilt'])
    return np.c_[x * np.cos(k) - y * np.sin(k) - pr['globeOut'], x * np.sin(k) + y * np.cos(k) - pr['globeUp']]


def rim_rho(theta, pr):
    """the rim's distance from the pupil's axis at theta (degrees)"""
    p = rim_xy(pr); a = np.degrees(np.arctan2(p[:, 1], p[:, 0])) % 360; o = np.argsort(a); a, rho = a[o], np.hypot(p[:, 0], p[:, 1])[o]
    return np.interp(np.asarray(theta, float) % 360, np.r_[a[-1] - 360, a, a[0] + 360], np.r_[rho[-1], rho, rho[0]])


def rim_back(theta, pr):
    return harm([pr['backEar'], pr['backUp'], pr['backNose'], pr['backDown']], theta)


def rim_tissue(theta, pr):
    return harm([pr['tisEar'], pr['tisUp'], pr['tisNose'], pr['tisDown']], theta)


def _s(e0, e1, x):
    t = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)


def brow_up(x, pr, x_in=-15.2, x_out=20.0):
    """the brow's most forward line, mm above the pupil, at x mm toward the ear: level ends, one peak"""
    x = np.asarray(x, float); px = pr['browPeakX']; w = np.where(x < px, _s(x_in, px, x), 1 - _s(px, x_out, x))
    return pr['browEnds'] + (pr['browPeak'] - pr['browEnds']) * w


def fat_pad(theta, pr):
    """mm the fat under the brow stands forward of the crease-to-rim line: none below the eye, most at the outer third"""
    th = np.asarray(theta, float) % 360; up = np.maximum(np.sin(np.radians(th)), 0.0)
    share = pr['padNose'] + (1 - pr['padNose']) * _s(150.0, 50.0, th)      # (from the nose side round over the top to the outer third)
    return pr['padFull'] * share * _s(0.0, 0.5, up) * np.where(th < 180, 1.0, 0.0)


def draw(out, pr):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(21, 7)); th = np.arange(0, 361, 1.0)
    a = ax[0]; p = rim_xy(pr); p = np.r_[p, p[:1]]; a.plot(p[:, 0], p[:, 1], color='#6b5b3a', lw=3, label='bony rim (orbW %.1f, index %.2f, square %.1f, tilt %.0f)' % (pr['orbW'], pr['orbIndex'], pr['orbSquare'], pr['orbTilt']))
    q = dict(pr, orbW=36.4, orbIndex=34.5 / 36.4, orbSquare=2.0, orbTilt=0.0); p = rim_xy(q); p = np.r_[p, p[:1]]; a.plot(p[:, 0], p[:, 1], color='#b9ad92', ls='--', label='the round rim it replaces')
    a.plot(12.1 * np.cos(np.radians(th)), 12.1 * np.sin(np.radians(th)), color='#2a5db0', label='eyeball 24.2 mm')
    x = np.linspace(-15.2, 20, 200); a.plot(x, brow_up(x, pr), color='#333', lw=2.5, label="brow's most forward line"); a.plot(x, 0 * x + 20.5, color='#999', ls=':', label='the even lift it replaces')
    a.set_aspect('equal'); a.grid(alpha=.3); a.legend(fontsize=8, loc='lower center'); a.set_title('From the front, about the pupil (ear to the right), mm'); a.set_xlim(-26, 26); a.set_ylim(-30, 26)
    a = ax[1]; a.plot(th, -rim_back(th, pr), color='#6b5b3a', lw=2.5, label='bone edge'); a.plot(th, -rim_back(th, pr) + rim_tissue(th, pr), color='#1b7a3a', lw=2.5, label='skin on the rim (bone plus tissue)')
    lo = {k: v[1] for k, v in PARAMS.items()}; hi = {k: v[2] for k, v in PARAMS.items()}; a.fill_between(th, -rim_back(th, hi), -rim_back(th, lo), color='#6b5b3a', alpha=.15, label='bone, 2 SD either way (Kim 2017)')
    a.axhline(0, color='#2a5db0', lw=1); a.set_xticks([0, 90, 180, 270, 360]); a.set_xticklabels(['ear', 'up', 'nose', 'down', 'ear']); a.set_ylabel('mm from the cornea apex (behind is negative)'); a.grid(alpha=.3); a.legend(fontsize=8); a.set_title('Depth of the rim round the eye')
    a = ax[2]; a.plot(th[:181], fat_pad(th[:181], pr), color='#b5533c', lw=2.5); a.set_xticks([0, 50, 90, 150, 180]); a.set_xticklabels(['ear', 'outer third', 'up', 'inner third', 'nose']); a.set_ylabel('mm forward of the crease-to-rim line'); a.grid(alpha=.3); a.set_title('Fat pad under the brow (the fold drapes on it)')
    fig.tight_layout(); fig.savefig(out, dpi=70)


if __name__ == '__main__':
    pr = defaults()
    for kv in sys.argv[2:]:
        k, v = kv.split('='); pr[k] = float(v)
    draw(sys.argv[1], pr)
