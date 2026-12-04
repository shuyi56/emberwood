r"""The eye's white as a pure albedo map, a soft limbus, vessels at their real width and a wet coat of the right
strength, as targeted edits of the Face Creator, and the rebuild of face-creator.html.

    python3 tools/face-creator/apply-sclera-albedo.py /mnt/project-files/face-creator/main.js /mnt/project-files/face-creator/face-creator.html

John, 2026-12-01: "Try some fixes" (the plan in the sclera research doc of the same day). Every number is from that doc;
EXPERIMENT marks a magnitude chosen here, with a sourced direction. Measured with tools/gauges/face/sclera_gauge.py.

  1. No light in the map (socket eyes). The turn of the ball, the lids' shade, the contact shadow, the painted meniscus
     and the corner shade come off: the globe in its socket, the lids and the shadows do them (Unity HDRP keeps lighting
     out of the sclera map; the creator's white fell 18 to 53 L* toward the corners where the photos fall 1 to 6).
  2. Albedo: young Lab 81, 1.5, 4 (sRGB 207,199,193, linear about 0.62, 0.58, 0.54) from Hammer et al. 1995 (sclera
     reflectance 0.53 to 0.59; round 1 at Lab 79 sat 8.5 L* over the skin, the photos 11.5 to 14); the Yellowing slider runs to Lab 74, 5, 13 (darker, redder, yellower with age: Russell
     et al. 2014; magnitude EXPERIMENT). Cream patches at half strength, nasal 1.5x temporal (pinguecula, nasal more than
     temporal: EyeWiki; ratio EXPERIMENT), only in the open fissure. Corner pink only in the last tenth of the fissure.
  3. Limbus: the iris ends crisply at the cornea's edge (over 0.06 R) and a grey-blue rim (Lab 64, -1, -4 at the edge, so the rise matches the photos' L* about 60 to 75 just
     outside the iris: EXPERIMENT)
     fades from it into the white over 0.15 R at the sides and 0.25 R top and bottom (photos 0.14 to 0.18 R; the 1.2 mm
     blue-grey surgical limbus, narrower horizontally; vertical EXPERIMENT). Round 2 faded the iris itself over the whole
     band and read out of focus. Limbal ring default 0.5 -> 0.1 (photos 1 L*, Peshek 2011 keeps a
     soft ring; round 1 at 0.15 measured 12.5 L*; EXPERIMENT). The painted lid shade on the iris comes off too.
  4. Vessels: the map 2048 wide (about 70 px per mm, measured on Ranger's iris at 17.6 px per mm at 512); widths in mm
     (tips 16 um across: Shi et al. 2019; trunks capped at 100 um: EXPERIMENT), drawn coverage-weighted (a vessel under
     a pixel wide keeps its integrated darkness, spread over 0.7 px), at 0.55 of full red (round 1 at 0.85: high-pass std
     6.0 L* and 4.9 % red streaks against the photos' 3.9 to 4.0 and 1.6 to 4.7 %).
  5. Material: coat 0.62 on the cornea and 0.55 on the white (three.js's coat F0 is 0.04; tear film n 1.337 gives
     0.021, cornea n 1.376 gives 0.025); coat roughness 0.03 on the cornea, 0.07 on the white (King-Smith 2014: SD
     0.13 um, optically smooth; the white's value EXPERIMENT); base specular 0.005 (tear film on epithelium, F0 0.0002);
     the emissive glow (which glowed in shadow) replaced by wrap lighting on the white only, wrap 0.25 (Green 2004,
     GPU Gems ch. 16; EXPERIMENT), which follows the light and its shadows.
  6. Occlusion: the lids' and corners' shade, taken out of the colour in 1, comes back as an ambient-occlusion map, which
     three.js applies to ambient and environment light only, so direct light and its shadows stay the renderer's: upper
     lid down to 0.6, lower lid 0.8, corners 0.7 (EXPERIMENT; three.js casts no occlusion of its own there).
Idempotent; anchored; writes nothing if an anchor is missing.
"""
import sys

MARK = '/* @@SCLERA_ALBEDO@@ */'

HTML_EDITS = [
    ("var SW = 512, SH = Math.round(512 * RZ * K / RX);",
     "var SW = 2048, SH = Math.round(2048 * RZ * K / RX), SPXMM = 17.6 * SW / 512;      // " + MARK + " (px per mm of the eye, measured on Ranger's iris)"),
    ("c0 = [lerp(246, 240, tint), lerp(240, 226, tint), lerp(228, 186, tint)];      // (a cream white, not a grey one)",
     "c0 = [lerp(207, 201, tint), lerp(199, 178, tint), lerp(193, 158, tint)];      // (albedo: young Lab 81,1.5,4 (Hammer 1995 reflectance 0.53-0.59) to older Lab 74,5,13 (Russell 2014))"),
    ("    blend(c, [218, 176, 154], 1.0 * Math.pow(1 - lam, 1.0)); blend(c, [180, 132, 112], 0.4 * Math.pow(1 - lam, 2.2));      // (the turn of the ball: ivory and pink-tan, the light scattered under the surface; never grey)\n"
     "    blend(c, [206, 172, 158], 0.5 * sm(0.75, 1.0, ru));\n"
     "    blend(c, [214, 150, 138], 0.85 * sm(0.8, 0.97, -uu));\n",
     "    // (no turn of the ball and no corner shade painted in: the globe in its socket is lit for real)\n"),
    ("    blend(c, [234, 212, 178], 0.2 * clamp(m, 0, 1)); blend(c, [222, 214, 204], 0.18 * clamp(-m, 0, 1));",
     "    blend(c, [206, 194, 181], 0.2 * clamp(m, 0, 1)); blend(c, [199, 198, 196], 0.18 * clamp(-m, 0, 1));"),
    ("    blend(c, [248, 226, 178], 0.55 * milk * clamp(bm * 1.8 + 0.2, 0, 1) * (0.25 + 0.75 * sm(0.3, 0.9, ru)));\n"
     "    blend(c, [226, 235, 248], 0.55 * milk * clamp(-bm * 1.8, 0, 1) * (1 - sm(0.3, 0.85, ru)));",
     "    var nas = uu < 0 ? 1.5 : 1, open = sm(0.86, 0.74, ru);      // (pinguecula: nasal more than temporal, in the open fissure)\n"
     "    blend(c, [206, 191, 173], Math.min(1, 0.275 * nas * milk * clamp(bm * 1.8 + 0.2, 0, 1) * (0.25 + 0.75 * sm(0.3, 0.9, ru)) * open));\n"
     "    blend(c, [196, 199, 202], 0.275 * milk * clamp(-bm * 1.8, 0, 1) * (1 - sm(0.3, 0.85, ru)));"),
    ("  for (i = 0; i < nN; i++) rad[i] = Math.min(rad[i], 2.6);",
     "  for (i = 0; i < nN; i++) rad[i] = Math.min(rad[i], 2.6);\n"
     "  // (widths in mm: a tip (rad 0.3) is a 16 um venule, sigma 8 um; Murray's law thickens toward the roots, capped at a\n"
     "  // 100 um trunk. Under 0.7 px a vessel keeps its integrated darkness, spread over 0.7 px)\n"
     "  function vsig(rr) { return Math.min(0.008 * rr / 0.3, 0.05) * SPXMM; }"),
    ("    var x0 = Math.max(0, Math.floor(Math.min(A[0], B[0]) - 4)), x1 = Math.min(W, Math.floor(Math.max(A[0], B[0]) + 5));\n"
     "    var y0 = Math.max(0, Math.floor(Math.min(A[1], B[1]) - 4)), y1 = Math.min(H, Math.floor(Math.max(A[1], B[1]) + 5));",
     "    var x0 = Math.max(0, Math.floor(Math.min(A[0], B[0]) - 12)), x1 = Math.min(W, Math.floor(Math.max(A[0], B[0]) + 13));\n"
     "    var y0 = Math.max(0, Math.floor(Math.min(A[1], B[1]) - 12)), y1 = Math.min(H, Math.floor(Math.max(A[1], B[1]) + 13));"),
    ("sig = Math.max(0.55, Math.min(rr, 1.2)), amp = 0.75 * (0.3 + 0.7 * Math.min(1, rr / 1.4));",
     "sp = vsig(rr), sig = Math.max(0.7, sp), amp = 0.55 * Math.min(1, sp / 0.7);"),
    ("  for (var pass = 0; pass < 3; pass++) {",
     "  for (var pass = 0; pass < 3 * SW / 512; pass++) {"),
]

MAIN_EDITS = [
    ("limbal: 0.5, warm: 0.45,", "limbal: 0.1, warm: 0.45,"),
    ("    var e = dz > 0 ? dz / Math.max(Tp, 0.02) : -dz / Math.max(Bt, 0.02), up = dz > 0 ? e : 0, lo = dz < 0 ? e : 0, ru = Math.abs(u);\n",
     "    var e = dz > 0 ? dz / Math.max(Tp, 0.02) : -dz / Math.max(Bt, 0.02), up = dz > 0 ? e : 0, lo = dz < 0 ? e : 0, ru = Math.abs(u);\n"
     "    var SOCK = !!(E && E.S); ao = 1;      // " + MARK + " (a globe in a socket: no light painted in, the renderer shades it)\n"
     "    if (!SOCK) {\n"),
    ("    blendTo(sc, [250, 236, 230], 0.5 * Math.exp(-Math.pow((lo - 0.93) / 0.025, 2)) * sm(0.97, 0.7, ru));      // (the tear meniscus: a wet bright line along the lower lid)\n",
     "    blendTo(sc, [250, 236, 230], 0.5 * Math.exp(-Math.pow((lo - 0.93) / 0.025, 2)) * sm(0.97, 0.7, ru));      // (the tear meniscus: a wet bright line along the lower lid)\n    }\n"),
    ("    blendTo(sc, [212, 146, 134], cs * Math.pow(sm(0.42, 0.88, ru), 0.8)); blendTo(sc, [214, 126, 120],",
     "    if (SOCK) blendTo(sc, [197, 156, 148], 0.6 * sm(0.68, 0.84, ru));      // (pink only in the last tenth of the open white, by the caruncle and the canthus)\n"
     "    else blendTo(sc, [212, 146, 134], cs * Math.pow(sm(0.42, 0.88, ru), 0.8)), blendTo(sc, [214, 126, 120],"),
    ("    blendTo(sc, [140, 70, 64], cs * 0.55 * sm(0.42, 0.76, ru)); blendTo(sc, [44, 18, 17], cs * 0.8 * sm(0.6, 0.87, ru));\n"
     "    var wx = s * u * RX, wz = dz + u * RX * P.tilt, rr = Math.hypot(wx - icx * s, wz - icz), ai = clamp((IR - rr) * 520 + 0.5, 0, 1);\n",
     "    if (!SOCK) { blendTo(sc, [140, 70, 64], cs * 0.55 * sm(0.42, 0.76, ru)); blendTo(sc, [44, 18, 17], cs * 0.8 * sm(0.6, 0.87, ru)); }\n"
     "    var wx = s * u * RX, wz = dz + u * RX * P.tilt, rr = Math.hypot(wx - icx * s, wz - icz), ai = clamp((IR - rr) * 520 + 0.5, 0, 1);\n"
     "    if (SOCK) {      // (the limbus: the iris ends crisply at the cornea's edge; a grey-blue rim outside it fades into the white over\n"
     "      // 0.15 R at the sides and 0.25 R top and bottom, so the whole rise spans about 0.15 R as in the photos)\n"
     "      var s2 = rr > 1e-6 ? Math.pow((wz - icz) / rr, 2) : 0, lw = 0.15 + 0.1 * s2, lq = rr / IR;\n"
     "      blendTo(sc, [150, 155, 162], 0.8 * (1 - sm(0.99, 1.0 + lw, lq)));\n"
     "      ai = 1 - sm(0.965, 1.025, lq);\n"
     "      if (ad) ao = (1 - 0.4 * sm(0.5, 1.0, up)) * (1 - 0.2 * sm(0.7, 1.0, lo)) * (1 - 0.3 * sm(0.62, 0.84, ru));      // (occlusion by the lids and the corners, for ambient light only)\n"
     "    }\n"),
    ("sh = 1 - 0.22 * sm(0.55, 1.0, up) - 0.08 * sm(0.7, 1.0, lo);",
     "sh = SOCK ? 1 : 1 - 0.22 * sm(0.55, 1.0, up) - 0.08 * sm(0.7, 1.0, lo);"),
    ("    var o = i * 4; d[o] = sc[0]; d[o + 1] = sc[1]; d[o + 2] = sc[2]; d[o + 3] = 255;\n  }\n  c2.putImageData(im, 0, 0);\n}",
     "    var o = i * 4; d[o] = sc[0]; d[o + 1] = sc[1]; d[o + 2] = sc[2]; d[o + 3] = 255;\n"
     "    if (cd) { cd[o] = 255 * lerp(0.55, 0.62, ai); cd[o + 1] = 255 * lerp(0.07, 0.03, ai); cd[o + 2] = 0; cd[o + 3] = 255; }      // (coat: strength in R, roughness in G)\n"
     "    if (ad) { ad[o] = ad[o + 1] = ad[o + 2] = 255 * ao; ad[o + 3] = 255; }\n"
     "  }\n  c2.putImageData(im, 0, 0);\n  if (cd) { ccv.getContext('2d').putImageData(cim, 0, 0); eyeCcTexs[ck].needsUpdate = true; }\n"
     "  if (ad) { eyeAoCanvases[ck].getContext('2d').putImageData(aim, 0, 0); eyeAoTexs[ck].needsUpdate = true; }\n}"),
    ("  var T = cache.sclera, I = cache.iris, c2 = canvas.getContext('2d'), im = c2.createImageData(EW, EH), d = im.data;",
     "  var T = cache.sclera, I = cache.iris, c2 = canvas.getContext('2d'), im = c2.createImageData(EW, EH), d = im.data;\n"
     "  var ck = typeof eyeCanvases !== 'undefined' ? eyeCanvases.indexOf(canvas) : -1, ccv = ck >= 0 ? eyeCcCanvases[ck] : null, cim = ccv ? ccv.getContext('2d').createImageData(EW, EH) : null, cd = cim ? cim.data : null;\n"
     "  var aim = ccv ? eyeAoCanvases[ck].getContext('2d').createImageData(EW, EH) : null, ad = aim ? aim.data : null, ao = 1;"),
    ("var eyeMats = eyeTexs.map(function (t) { return new THREE.MeshPhysicalMaterial({ map: t, roughness: 0.22, clearcoat: 1, clearcoatRoughness: 0.04, ior: 1.38, specularIntensity: 0.6, envMapIntensity: 1.0 }); });",
     "/* " + MARK.strip('/* ') + " the wet coat: strength and roughness from a per-eye map (cornea 0.62 and 0.03, white 0.55 and 0.07), base specular\n"
     "   near zero (tear film on epithelium), see apply-sclera-albedo.py */\n"
     "var eyeCcCanvases = [document.createElement('canvas'), document.createElement('canvas')];\n"
     "var eyeCcTexs = eyeCcCanvases.map(function (c) { c.width = EW; c.height = EH; var t = new THREE.CanvasTexture(c); t.anisotropy = 8; return t; });\n"
     "var eyeAoCanvases = [document.createElement('canvas'), document.createElement('canvas')];\n"
     "var eyeAoTexs = eyeAoCanvases.map(function (c) { c.width = EW; c.height = EH; return new THREE.CanvasTexture(c); });\n"
     "var eyeMats = eyeTexs.map(function (t, k) { return new THREE.MeshPhysicalMaterial({ map: t, roughness: 0.22, clearcoat: 1, clearcoatMap: eyeCcTexs[k], clearcoatRoughness: 1, clearcoatRoughnessMap: eyeCcTexs[k], aoMap: eyeAoTexs[k], aoMapIntensity: 1, ior: 1.38, specularIntensity: 0.005, envMapIntensity: 1.0 }); });"),
    (r"""    sh.fragmentShader = 'uniform float eyeGlow;\n' + sh.fragmentShader.replace('#include <emissivemap_fragment>', '#include <emissivemap_fragment>\n  float egl = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));\n  totalEmissiveRadiance += diffuseColor.rgb * vec3(0.2, 0.15, 0.1) * smoothstep(0.22, 0.6, egl) * eyeGlow;');""",
     r"""    // (no emissive glow: wrap lighting on the white only (Green 2004), so the scatter follows the light and its shadows)
    var lp = THREE.ShaderChunk.lights_physical_pars_fragment, la = 'reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );\n}\nvoid RE_IndirectDiffuse_Physical';
    if (lp.indexOf(la) < 0) return;
    lp = lp.replace(la, 'float eL = dot(material.diffuseColor, vec3(0.2126, 0.7152, 0.0722)), eW = eyeWrap * smoothstep(0.2, 0.4, eL);\n  reflectedLight.directDiffuse += saturate((dot(geometryNormal, directLight.direction) + eW) / (1.0 + eW)) * directLight.color * BRDF_Lambert( material.diffuseColor );\n}\nvoid RE_IndirectDiffuse_Physical');
    sh.fragmentShader = 'uniform float eyeGlow;\nconst float eyeWrap = 0.25;\n' + sh.fragmentShader.replace('#include <lights_physical_pars_fragment>', lp);"""),
]


def edit(src, edits, what):
    for old, new in edits:
        n = src.count(old)
        if n != 1:
            raise SystemExit('%s: anchor found %d times, nothing written:\n%s' % (what, n, old[:300]))
        src = src.replace(old, new)
    return src


def main(main_path, html_path):
    old_main = open(main_path, encoding='utf-8').read()
    html = open(html_path, encoding='utf-8').read()
    if MARK in old_main and MARK in html:
        print('already has the albedo whites')
        return
    new_main = edit(old_main, MAIN_EDITS, 'main.js')
    i = html.index('<script type="module">') + len('<script type="module">')
    j = html.index('</script>', i)
    body = html[i:j]
    if not body.rstrip().endswith(old_main.strip()):
        raise SystemExit('the html does not end its module with the current main.js; rebuild it by hand')
    k = len(body.rstrip()) - len(old_main.strip())
    prefix = edit(body[:k], HTML_EDITS, 'face-creator.html prefix')
    open(main_path, 'w', encoding='utf-8').write(new_main)
    open(html_path, 'w', encoding='utf-8').write(html[:i] + prefix + new_main.strip() + '\n' + html[j:])
    print('albedo whites written into', main_path, 'and', html_path)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
