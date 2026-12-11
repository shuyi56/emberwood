#!/usr/bin/env python3
# The eye's surround solved as one surface on the creator's baseline (John 2026-12-11, "you need better connection
# between the face"; "what features are you not adjusting like the blender work does").
# The Blender sculpt (face-structure/scripts/ref_periorbital_fuse.py) does not smooth the join between the lids and the
# face: it re-solves the whole surround, from the lids' roll out to an edge set by anatomy, as the tri-Laplacian fill of
# the positions (Botsch and Sorkine 2008: the k-harmonic fill is C(k-1) at its boundary). This patch brings that to the
# creator: face-structure/scripts/creator_surround_solve.py solves the fill offline on the baseline head (the lids
# carved once, before any face's shape keys), and the result rides in the page as a table of offsets on the baseline's
# own vertices. Every face then blend-shapes from that one solved surround.
#   python3 apply-surround-solve.py face-creator.html [face-structure/surround_bl.json]
# Applies on top of apply-undereye-carry.py. Without a table it only adds the dump hook (window.__BL_DUMP).
import sys, json
page = sys.argv[1]; table = sys.argv[2] if len(sys.argv) > 2 else None
s = open(page).read()
MARK = '/* surround solve (apply-surround-solve.py) */'
if MARK in s: raise SystemExit('already applied')
A = '/* under-eye carry (apply-undereye-carry.py) */'
i = s.index(A); j = s.index('\n', i) + 1
T = json.load(open(table)) if table else None
line = ("  %s if (SCULPT_CARVE && SOCK) { if (window.__BL_DUMP) window.__BL_POST = { n: n, pos: Array.from(pos.subarray(0, n * 3)), S: { cx: SOCK.S.cx, cz: SOCK.S.cz, cy: SOCK.S.cy, r: SOCK.S.r, med: SOCK.S.med, lat: SOCK.S.lat } }; "
        "var BSS = builtFaceOffsets('surround'); if (BSS && BSS.n === n) { var bss = BSS.dq * HH / 219; for (var bq = 0; bq < BSS.I.length; bq++) { var bw = BSS.I[bq] * 3; pos[bw] += BSS.D[bq * 3] * bss; pos[bw + 1] += BSS.D[bq * 3 + 1] * bss; pos[bw + 2] += BSS.D[bq * 3 + 2] * bss; } } "
        "else if (BSS) console.warn('surround solve: the baseline has ' + n + ' vertices, the table ' + BSS.n + '; not applied'); }"
        "      // (the surround from the lids' roll to the brow, temple, nose wall and cheek, solved as one surface on the baseline: creator_surround_solve.py)\n" % MARK)
s = s[:j] + line + s[j:]
if T:
    B = '/* built face (apply-built-face.py) */ var BUILT_FACES = '
    k = s.index(B); k2 = s.index('\n', k) + 1
    s = s[:k2] + "%s BUILT_FACES.surround = %s;\n" % (MARK, json.dumps(T)) + s[k2:]
open(page, 'w').write(s); print('ok', 'table' if T else 'hook only')
