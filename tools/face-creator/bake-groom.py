"""apply-hair-fidelity.py, run only when its inputs changed: the page, the assets baked into it, the hair fidelity
script and the bake script itself, by content. A repeat run with the same inputs takes no time (the bake writes a
45 MB page); a new look, a new cut or a new groom bakes again.

    python3 tools/face-creator/bake-groom.py IN.html OUT.html STYLE=ASSET.json [STYLE=ASSET.json ...]

The key sits beside the page, OUT.html.key.
"""
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def digest(paths):
    h = hashlib.md5()
    for p in paths:
        with open(p, 'rb') as f:
            for blk in iter(lambda: f.read(1 << 20), b''):
                h.update(blk)
        h.update(b'|')
    return h.hexdigest()


def main():
    src, out, assets = sys.argv[1], sys.argv[2], sys.argv[3:]
    files = [src, os.path.join(HERE, 'hair-fidelity.js'), os.path.join(HERE, 'apply-hair-fidelity.py')] + [a.split('=', 1)[1] for a in assets]
    key = digest(files) + ' ' + ' '.join(a.split('=', 1)[0] for a in assets)
    kf = out + '.key'
    if os.path.exists(out) and os.path.exists(kf) and open(kf).read() == key:
        print('bake: cached (inputs unchanged)', file=sys.stderr)
        return
    subprocess.check_call([sys.executable, os.path.join(HERE, 'apply-hair-fidelity.py'), src, out] + assets)
    open(kf, 'w').write(key)


if __name__ == '__main__':
    main()
