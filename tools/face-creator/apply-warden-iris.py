"""The Warden's iris: green-hazel instead of violet. python3 apply-warden-iris.py FILE [FILE ...]

The violet ramp failed against her own plum lid shadow (dL 1.7, grey gap 0.9). The green-hazel ramp is the complement
of her plum family (hue 319): base LCh 50/24/139 = sRGB [97, 127, 92], collarette and pupillary zone a warm amber
LCh 58/34/82 = [166, 135, 80], limbal ring and furrows [55, 64, 47], crypts [70, 101, 81]; colorcheck passes against
skin, lid shadow, robe, cape and lining (exhibition thread, /mnt/project-files/exhibition/iris-hair/check.json).
The ramp runs dark to light, limbal ring to pupil, as the other ramps do; its fourth step is the mean of base and amber.
"""
import re, sys

NEW = "IRIS_RAMPS.warden = [[55, 64, 47], [70, 101, 81], [97, 127, 92], [131, 131, 86], [166, 135, 80]];      // (green-hazel: limbal ring, crypts, base, between, amber collarette; was violet)"
for f in sys.argv[1:]:
    s = open(f).read(); s2, n = re.subn(r"IRIS_RAMPS\.warden = \[\[.*?\]\];[^\n]*", NEW, s, count=1)
    if n != 1: sys.exit('%s: the Warden ramp was not found' % f)
    open(f, 'w').write(s2); print(f, 'Warden iris set to green-hazel')
