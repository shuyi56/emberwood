#!/usr/bin/env python3
"""Blender's skin density correction in the creator (John 2026-12-12: "work more on the skin shader fix some density maps
for reds and blues"; "show in face creator before and after").

Blender is the source: blender/face/skin_density.py moves the bare paint's regional reds and blues to the measured
differences against the cheek (sources in that file). Here that correction is taken per skin vertex as a ratio of the
corrected paint to the paint (sRGB, per channel), laid into the creator's front-projected face texture at each vertex's
own uv (the creator's head is the Blender head vertex for vertex), and embedded as a small ratio grid. paintFace multiplies
its finished face paint by the grid (bilinear, P.skinDensity 0..1, 1 by default). The correction is smooth (Gaussian
regions, sigma 3.5 mm and up), so a 320-pixel grid holds it.

    python3 apply-skin-density.py face-creator.html [SKIN.npz] [SKIN_UV.json]
SKIN.npz: skull_build's skin stage cache (V and col; its first vertices are the creator's skin). SKIN_UV.json: from
export-skin-paint.cjs. Idempotent; anchored; writes nothing if an anchor is missing.
"""
import base64, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..', 'blender', 'face'))
import skin_density as SKD

MARK = '/* @@SKIN_DENSITY@@ */'; END = '/* @@SKIN_DENSITY end@@ */'
SKIN = '/mnt/project-files/face-sculpt-study/cache/skull-build/skin_4a2f02d8a788.npz'      # (skull_build's skin stage: its V; the guide head's shape at that build)
UV = '/tmp/wf/fc/paint/skin_uv.json'
GW = 320      # grid width; height from the texture's aspect (TH = 1.13 TW)


def ratio_grid(skin, uvf):
    from scipy.interpolate import griddata
    import tissue_sdf as TS, skull_landmarks as SL
    s = np.load(skin); u = json.load(open(uvf)); n = u['n']; uv = np.array(u['uv'], float).reshape(-1, 2)
    V = np.asarray(s['V'], float)[:n]; col = np.asarray(s['col'], float)[:n]; col = col / 255.0 if col.max() > 1.5 else col
    ec = TS.eyeballs(SL.landmarks()[0])[1]; Fs = np.asarray(s['F']); Fs = Fs[(Fs < n).all(1)]; new, _ = SKD.correct(V, col, ec, F=Fs)
    r = np.clip(np.clip(new, 1e-3, 1) / np.clip(col, 1e-3, 1), 0.6, 1.4)
    front = SKD.frame(V, ec)[:, 2] > -40.0      # (the projection is from the front: the back of the head lands on the same pixels)
    GH = round(GW * 1.13); x = uv[:, 0] * GW; y = ((1 - uv[:, 1]) if u['flipY'] else uv[:, 1]) * GH
    gx, gy = np.meshgrid(np.arange(GW) + 0.5, np.arange(GH) + 0.5)
    g = np.stack([griddata(np.c_[x[front], y[front]], r[front, c], (gx, gy), method='linear', fill_value=1.0) for c in range(3)], -1)
    return g, GH


def main(page, skin=SKIN, uvf=UV):
    g, GH = ratio_grid(skin, uvf); q = np.clip(np.round(g * 127.5), 0, 255).astype(np.uint8)      # (ratio = byte / 127.5)
    print('ratio grid', GW, 'x', GH, 'range', g.reshape(-1, 3).min(0).round(3), g.reshape(-1, 3).max(0).round(3))
    s = open(page).read()
    if MARK in s and END in s: s = s[:s.index(MARK)] + s[s.index(END) + len(END) + 1:]      # (an older grid out first)
    a1 = "function paintFace(eyes, geoVersion) {\n"
    a2 = "  fctx.putImageData(faceImg, 0, 0); LM.x.putImageData(LM.img, 0, 0);\n"
    a3 = "var pfk = 'face|' + JSON.stringify(P)"
    for a in (a1, a2, a3):
        if s.count(a) != 1 and not (a == a3 and "var pfk = 'face|sd1|'" in s): print('anchor missing:', a[:60]); return 1
    js = ("%s var SKIN_DENSITY = (function () { var b = atob('%s'), a = new Uint8Array(b.length); for (var i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return { w: %d, h: %d, d: a }; })();\n"
          "function skinDensityApply(d) {      // (Blender's regional reds and blues, skin_density.py: the paint times the ratio grid, bilinear)\n"
          "  var k = P.skinDensity == null ? 1 : P.skinDensity; if (!(k > 0)) return; var S = SKIN_DENSITY, G = S.d, w = S.w, h = S.h;\n"
          "  for (var yy = 0; yy < TH; yy++) { var fy = Math.min(h - 1.001, Math.max(0, (yy + 0.5) * h / TH - 0.5)), y0 = fy | 0, ty = fy - y0;\n"
          "    for (var xx = 0; xx < TW; xx++) { var fx = Math.min(w - 1.001, Math.max(0, (xx + 0.5) * w / TW - 0.5)), x0 = fx | 0, tx = fx - x0, o = (yy * TW + xx) * 4;\n"
          "      var i00 = (y0 * w + x0) * 3, i01 = i00 + 3, i10 = i00 + w * 3, i11 = i10 + 3;\n"
          "      for (var c = 0; c < 3; c++) { var r = ((G[i00 + c] * (1 - tx) + G[i01 + c] * tx) * (1 - ty) + (G[i10 + c] * (1 - tx) + G[i11 + c] * tx) * ty) / 127.5; d[o + c] = Math.min(255, d[o + c] * (1 + k * (r - 1))); } } }\n"
          "}\n%s\n") % (MARK, base64.b64encode(q.tobytes()).decode(), GW, GH, END)
    if a1 in s and MARK not in s: s = s.replace(a1, js + a1, 1)
    s = s.replace(a2, "  skinDensityApply(faceImg.data);\n" + a2, 1) if "skinDensityApply(faceImg.data);" not in s else s
    s = s.replace(a3, "var pfk = 'face|sd1|' + JSON.stringify(P)", 1)      # (a face kept from before the correction is painted again)
    open(page, 'w').write(s); print('skin density in', page); return 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
