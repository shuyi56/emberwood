#!/usr/bin/env python3
"""The lashes' shadow on the eye (John 2026-12-14: "Proper fixes now to eyelash shading as well";
docs/faces/brow-study.md, "Lashes").

Measured before: the lash strands (apply-strands.py) cast no shadow at all. The strand mesh is a ShaderMaterial with
castShadow off, so the key light reached the eyeball straight through the lashes: on the Warden the sclera just under
the upper lid's lateral half was as bright as the middle of the eye (184 against 190, front view), where a real eye
shows a soft dark band from the lid and lashes (the "eye occlusion" that every real-time digital human adds: Epic's
Digital Humans sheet over the eye, "to simulate the shadow cast from the eyelids", Reallusion's eye occlusion shader).

Here the lashes cast their own shadow from the key light, so the band is where the lashes put it, not painted:
- The strands write the key's shadow map through their own depth material, with the same ribbon vertex shader, so a
  lash is turned to the light and widened to at least one shadow texel (0.17 mm), its coverage (its true width over
  the texel's) carried as vCov, the rule the colour pass already uses for sub-pixel strands.
- A lash thinner than a texel cannot fill it, so each fragment is kept with probability vCov (stochastic transparency,
  Enderton et al. 2010; opacity shadow maps, Kim and Neumann 2001): the key's PCF filter (radius 4 texels) then
  averages the kept texels into the lashes' fractional opacity. No strength constant: the shade is the lashes'
  geometric cover of the light. Lashes are opaque fibres (melanin), so a covered texel blocks the light.
- Brows cast none (they lie on the skin, 0.06 to 0.5 mm off it: their shadow is under them and only adds acne).

The strands receive the same shadow. Measured before: the strand shader had no shadow lookup, so every lash took the
full key light wherever it was. The lashes under the brow ridge and the lid's fold at the outer corner, which the key
cannot reach, showed the key's white highlight along their whole length and read as grey ribbons (neutral 95 to 115
grey on the Warden's outer lashes, front view), and the back rows were as lit as the front. Hair is shaded by its own
and its neighbours' shadow first of all (Lokovic and Veach 2000, deep shadow maps; Kim and Neumann 2001, opacity
shadow maps; Yuksel and Keyser 2008): the key's term (light 0) is now multiplied by the shadow map's PCF lookup at the
strand, so the lid, the ridge and the other lashes (through their coverage, above) shade it. The lookup point is moved
2 shadow texels (0.35 mm) toward the light so a lash does not shadow itself. The fill and rim lights cast no shadows in
the page, as before.

    python3 apply-lash-shading.py face-creator.html
"""
import sys

MARK = '/* lash shading (apply-lash-shading.py) */'
f = sys.argv[1]; s = open(f).read()
if MARK in s: print('already applied'); sys.exit(0)

A0 = "function buildStrands() {\n"
A1 = (MARK + " var STRAND_DEPTH_U = { uResY: { value: 2048 }, uMinPx: { value: 1.0 } };\n"
      "var STRAND_DEPTH = new THREE.ShaderMaterial({ uniforms: STRAND_DEPTH_U, side: THREE.DoubleSide, vertexShader: STRAND_MAT.vertexShader,\n"
      "  fragmentShader: ['#include <packing>', 'varying float vSide, vT, vCov, vKind;',\n"
      "    'float lHash(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }',\n"
      "    'void main() {', '  if (vKind > 0.5 || lHash(gl_FragCoord.xy) > vCov) discard;', '  gl_FragColor = packDepthToRGBA(gl_FragCoord.z);', '}'].join('\\n') });\n"
      # the colour pass reads the key's shadow map (three.js's own chunks, lights: true)
      "Object.assign(STRAND_U, THREE.UniformsUtils.clone(THREE.UniformsLib.lights)); STRAND_U.uShBias = { value: 0.0137 }; STRAND_MAT.lights = true;\n"
      "STRAND_MAT.vertexShader = '#include <common>\\n#include <shadowmap_pars_vertex>\\nuniform vec3 uLd[3]; uniform float uShBias;\\n' + STRAND_MAT.vertexShader.replace(/\\n}\\s*$/, "
      "'\\n  #if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0\\n  vDirectionalShadowCoord[0] = directionalShadowMatrix[0] * vec4(p + uLd[0] * uShBias, 1.0);\\n  #endif\\n}');\n"
      "STRAND_MAT.fragmentShader = '#include <common>\\n#include <packing>\\n#include <lights_pars_begin>\\n#include <shadowmap_pars_fragment>\\n' + STRAND_MAT.fragmentShader"
      ".replace('  for (int i = 0; i < 3; i++) {', '  float shK = 1.0;\\n  #if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0\\n  shK = getShadow(directionalShadowMap[0], directionalLightShadows[0].shadowMapSize, directionalLightShadows[0].shadowBias, directionalLightShadows[0].shadowRadius, vDirectionalShadowCoord[0]);\\n  #endif\\n  for (int i = 0; i < 3; i++) {')"
      ".replace('* uLc[i] * ao;', '* uLc[i] * ao * (i == 0 ? shK : 1.0);'); STRAND_MAT.needsUpdate = true;\n"
      + A0)
B0 = "  var m = new THREE.Mesh(g, STRAND_MAT); m.renderOrder = 5; m.frustumCulled = false;\n"
B1 = ("  var m = new THREE.Mesh(g, STRAND_MAT); m.renderOrder = 5; m.frustumCulled = false;\n"
      "  m.castShadow = true; m.receiveShadow = true; m.customDepthMaterial = STRAND_DEPTH; STRAND_DEPTH_U.uResY.value = key.shadow.mapSize.y;      " + MARK + "\n")
for a, b in ((A0, A1), (B0, B1)):
    assert s.count(a) == 1, 'anchor not found once: ' + a[:40]
    s = s.replace(a, b)
open(f, 'w').write(s); print('applied')
