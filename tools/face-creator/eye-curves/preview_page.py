"""Make a preview copy of face-creator.html that draws lid tables given from outside (window.__LIDTAB, set by
eye_views.cjs from a settings key "__lidtab"), and rebuilds the head when they change (the mesh cache key carries
window.__LIDTAB_ID; without it the creator reuses the cached head and the preview silently shows the plain lids).

    python3 tools/face-creator/eye-curves/preview_page.py tools/face-creator/face-creator.html OUT.html"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
A = 'function lidCurve(top) {\n'
B = 'var t0 = performance.now(), mk = keyFor(MESH_KEYS);'
assert s.count(A) == 1 and s.count(B) == 1, 'anchors moved'
s = s.replace(A, A + '  if (window.__LIDTAB) return window.__LIDTAB[top ? 0 : 1];      // (a preview of curves drawn outside the creator)\n')
s = s.replace(B, "var t0 = performance.now(), mk = keyFor(MESH_KEYS) + (window.__LIDTAB ? '|lt' + (window.__LIDTAB_ID || 0) : '');")
open(out, 'w').write(s)
print('wrote', out)
