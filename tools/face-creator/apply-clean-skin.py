#!/usr/bin/env python3
"""Skin without dirt or oil by default (John 2026-12-11: "No more dirt and oil, setting default 0 dirt so nose depth
is easier to see"). 'blotch' is the patchy red and sallow mottling (the grey-brown patches that read as dirt), 'oil' the
oily sheen. Sunspots and moles (the dark spots) default to 0 too. All go to 0 in the defaults and in every face's preset; the sliders stay for anyone who wants them.
Run last: python3 apply-clean-skin.py face-creator.html"""
import re, sys
p = sys.argv[1]; s = open(p).read(); n = 0
def fix(m):
    global n; n += 1; return m.group(1) + '0'
out = []
for line in s.split('\n'):
    if re.search(r"skinTone: '#", line) and re.search(r'\b(blotch|oil): [0-9.]+', line):
        line = re.sub(r'(\bblotch: )[0-9.]+', fix, line); line = re.sub(r'(\boil: )[0-9.]+', fix, line)
    out.append(line)
s = '\n'.join(out)
a = 'veins: 1, sunspots: 1, moles: 1 });'
assert a in s
s = s.replace(a, 'veins: 1, sunspots: 0, moles: 0 });')      # (the spots: sunspots and moles read as dirt on the nose)
open(p, 'w').write(s); print('zeroed', n)
