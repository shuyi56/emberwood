#!/usr/bin/env python3
"""The lashes off for now (John 2026-12-14: "Remove the lashes for now and improve the edge shading so the folds and
creases read as 3d"). While LASHES_OFF is true the lash strands (kind 0) are dropped from the strand list after they are
grown. growLashStrands itself still runs: it also lays the liner and the lower lid margin's coordinates on the head
(aLiner, aMarg), and without them the skin shader mixes the whole face toward its default black liner (the first
version returned early and turned the face dark red). The painted lashes already stay off under strands. The liner and the lid margins stay. Set LASHES_OFF to false (or drop this step from
build_page.sh) to bring them back as they were.

    python3 apply-lashes-off.py face-creator.html
"""
import re, sys
f = sys.argv[1]; s = open(f).read(); MARK = '/* lashes off (apply-lashes-off.py) */'
if MARK in s: print('already applied'); sys.exit(0)
a = "  growLashStrands(geo, S, EF, list); growBrowStrands(S, list);\n"
assert s.count(a) == 1, 'buildStrands anchor not found once'
s = s.replace(a, a + "  if (LASHES_OFF) list = list.filter(function (h) { return h.kind; });      %s\n" % MARK)
b = 'function buildStrands() {\n'; assert s.count(b) == 1
s = s.replace(b, 'var LASHES_OFF = true;      %s\n%s' % (MARK, b))
open(f, 'w').write(s); print('applied')
