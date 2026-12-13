"""The eye white's red map from Blender's build (blender/face/sclera_tex.py) on the creator's eyeball, as a targeted edit of
face-creator.html (John 2026-12-12: "show in face creator"; Blender is the single source of truth, the creator maps it).

    python3 tools/face-creator/apply-sclera-map.py face-creator.html [CACHE]

The map's own chart (azimuthal about the gaze axis, nose to +X) is written into the page at 1024 px as a PNG, without its
limbal ring (the creator draws its own at the iris). paintEye, for an eyeball in a socket, takes each texel back to its
point on the globe (the texel's front-projected place: the uv is linear in x and z), finds that point's direction from the
globe's centre and reads the chart there. The creator's own procedural vessels, flush and corner pink are skipped for
that eyeball, as Blender has none of them. P.scleraGain (default 1) makes every departure from the plain white stronger
in sRGB, a check view like skull_build.py --sclera-gain. Idempotent; anchored; writes nothing if an anchor is missing.
"""
import base64, io, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..', 'blender', 'face'))
import sclera_tex as ST

MARK = '/* @@SCLERA_MAP@@ */'
CACHE = '/mnt/project-files/face-sculpt-study/cache/skull-build' if os.path.isdir('/mnt/project-files') else '/tmp/sclera-cache'


def chart_png(cache, n=1024):
    from PIL import Image
    tex = ST.cached(cache)[0]; A = tex['albedo'].astype(float); X, Y, th, ph = ST.chart()
    lim = math.degrees(math.asin(ST.LIMBUS_R / ST.R)); ring = np.exp(-((np.degrees(th) - lim) / 1.2) ** 2)[..., None]
    k = ST.srgb2lin(np.array([0.30, 0.26, 0.30]))[None, None]; A = (A - k * 0.6 * ring) / (1 - 0.6 * ring)      # (the ring taken back out)
    s = np.where(A <= 0.0031308, A * 12.92, 1.055 * np.clip(A, 0, None) ** (1 / 2.4) - 0.055)
    im = Image.fromarray((np.clip(s[::-1], 0, 1) * 255 + 0.5).astype(np.uint8)).resize((n, n), Image.LANCZOS)      # (row 0 = +Y, up)
    b = io.BytesIO(); im.save(b, 'PNG', optimize=True); return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


EDITS = [
    ("function paintEye(s, canvas, E) {\n",
     "%s var SCLERA_MAP = null; (function () { var im = new Image(); im.onload = function () { var c = document.createElement('canvas'); c.width = im.width; c.height = im.height; var g = c.getContext('2d'); g.drawImage(im, 0, 0); SCLERA_MAP = { n: im.width, d: g.getImageData(0, 0, im.width, im.height).data }; if (typeof state !== 'undefined' && state) { state.eyeKey = null; if (typeof update === 'function' && typeof FIELDS !== 'undefined' && FIELDS) update(); }      /* (before the first build, that build paints it) */ }; im.src = SCLERA_MAP_URI; })();\n"
     "function scleraMapAt(E, u, dz) {      // (the red map at a texel of a socket eyeball: its point on the globe, its direction, the chart)\n"
     "  var S = E.S, s = E.s, x = E.ox + u * RX * E.k / s, z = E.oz + (dz + u * RX * P.tilt) * E.k, lx = (x - s * S.cx) / S.r, lz = (z - S.cz) / S.r, q = Math.hypot(lx, lz);\n"
     "  var th = Math.asin(Math.min(1, q)), r = th / (Math.PI / 2), cX = q > 1e-9 ? -s * lx / q : 0, cY = q > 1e-9 ? lz / q : 0, n = SCLERA_MAP.n;\n"
     "  var px = Math.min(n - 1, Math.max(0, Math.floor((0.5 + 0.5 * r * cX) * n))), py = Math.min(n - 1, Math.max(0, Math.floor((0.5 - 0.5 * r * cY) * n))), o = (py * n + px) * 4, d = SCLERA_MAP.d, g = P.scleraGain == null ? 2 : P.scleraGain;      /* (John 2026-12-12: 2 times the photo by default, down from 3) */\n"
     "  var B = [204, 196, 184]; return [clamp(B[0] + g * (d[o] - B[0]), 0, 255), clamp(B[1] + g * (d[o + 1] - B[1]), 0, 255), clamp(B[2] + g * (d[o + 2] - B[2]), 0, 255)];\n"
     "}\n"
     "function paintEye(s, canvas, E) {\n" % MARK),
    ("    var SOCK = !!(E && E.S); ao = 1;",
     "    var SOCK = !!(E && E.S); ao = 1; var SMAP = SOCK && SCLERA_MAP; if (SMAP) sc = scleraMapAt(E, u, dz);      /* (Blender's red map: @@SCLERA_MAP@@) */"),
    ("    if (SOCK) blendTo(sc, [197, 156, 148], 0.6 * sm(0.68, 0.84, ru));",
     "    if (SOCK && !SMAP) blendTo(sc, [197, 156, 148], 0.6 * sm(0.68, 0.84, ru));"),
    ("    blendTo(sc, [214, 140, 128], P.flush * clamp(T.soft[i] * 2, 0, 1)); blendTo(sc, [180, 62, 60], 0.68 * P.redness * T.mask[i]);",
     "    if (!SMAP) { blendTo(sc, [214, 140, 128], P.flush * clamp(T.soft[i] * 2, 0, 1)); blendTo(sc, [180, 62, 60], 0.68 * P.redness * T.mask[i]); }"),
    ("  var pk = keyFor(['irisSize', 'gazeX', 'lift', 'glint', 'flush', 'redness'], cache.iris.k + cache.sclera.k);",
     "  var pk = keyFor(['irisSize', 'gazeX', 'lift', 'glint', 'flush', 'redness', 'scleraGain'], cache.iris.k + cache.sclera.k + (SCLERA_MAP ? 'map' : ''));"),
]


def main(html, cache=CACHE):
    s = open(html).read()
    if MARK in s: print('already applied'); return
    for a, b in EDITS:
        if s.count(a) != 1: print('anchor not unique or missing:', a[:80]); sys.exit(1)
    for a, b in EDITS: s = s.replace(a, b)
    uri = chart_png(cache); s = s.replace("%s var SCLERA_MAP = null;" % MARK, "%s var SCLERA_MAP_URI = %s; var SCLERA_MAP = null;" % (MARK, '"' + uri + '"'), 1)
    open(html, 'w').write(s); print('ok, map %d kB' % (len(uri) // 1024))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else CACHE)
