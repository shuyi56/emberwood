"""The GPU test page: a Face Creator page with a groom (apply-hair-fidelity.py, usually with --files) plus
tools/hair/gpu_bench.js, which times the strand renderers on whatever device opens it and shows the numbers to copy.

    python3 tools/hair/gpu_bench.py PAGE.html OUT.html
"""
import os
import sys

src, out = sys.argv[1], sys.argv[2]
html = open(src, encoding='utf-8').read()
js = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gpu_bench.js'), encoding='utf-8').read()
html = html.replace('<title>Face Creator</title>', '<title>Hair GPU test</title>', 1)
i = html.rfind('</body>')
i = len(html) if i < 0 else i      # (the creator's page has no closing body tag: append)
open(out, 'w', encoding='utf-8').write(html[:i] + '<script>\n' + js + '\n</script>\n' + html[i:])
print(out, os.path.getsize(out) // 1024, 'KB')
