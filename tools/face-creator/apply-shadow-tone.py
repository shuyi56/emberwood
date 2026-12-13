#!/usr/bin/env python3
"""A warm shadow tone on the creator's skin (John 2026-12-12: "hide some of the awkward lines on the face creator mesh with
a good shadow tone").

The skin's shadow side is lit only by the indirect light (the hemisphere fill and Blender's bounce), which three.js
colours with the plain albedo, so a shadowed fold or a flat in the mesh shows as a neutral grey-brown line. In skin the
light that reaches the shadow side has travelled through more tissue and comes back redder and more saturated: the
shadow edge of skin turns red-orange (Penner and Borshukov 2011, GPU Pro 2, "Pre-integrated skin shading": the
diffusion profile's falloff is red; d'Eon and Luebke 2007, GPU Gems 3 ch. 14: red bleeds furthest, about 1 : 0.36 :
0.18 in radius, the ratio the creator's wrapped light already uses). Each pass back through the skin multiplies the
light by the albedo again, so the indirect light is tinted by the albedo once more, (albedo / its luminance)^k: the
same brightness, a warmer and deeper hue. k = 0.35 (EXPERIMENTAL: 0.6 warmed the whole face visibly in the first check; 1 would be one full extra pass).

The lines are drawn by brightness steps in a neutral shadow; in a warm saturated shadow the step is carried partly by
hue, which the eye weighs less, so the lines soften without moving the mesh. P.shadowTone scales it (1 default).

    python3 apply-shadow-tone.py face-creator.html
"""
import sys
p = sys.argv[1]; s = open(p).read(); MARK = '/* shadow tone (apply-shadow-tone.py) */'
if MARK in s: print('already'); sys.exit(0)
E = [
  ("skinPores: { value: 1 }, skinBlem: { value: 1 }, skinOil: { value: 1 },",
   "skinPores: { value: 1 }, skinBlem: { value: 1 }, skinOil: { value: 1 }, skinShadowTone: { value: 1 }, " + MARK),
  ("'uniform vec3 skinWrapRGB, skinBounceDir, skinBounceCol;\\n",
   "'uniform float skinShadowTone;\\nuniform vec3 skinWrapRGB, skinBounceDir, skinBounceCol;\\n"),
  ("  reflectedLight.indirectDiffuse *= vec3( 1.0 ) - skCav * SK_AO * SK_DW;",
   "  reflectedLight.indirectDiffuse *= vec3( 1.0 ) - skCav * SK_AO * SK_DW;\\n"
   "  { vec3 skA = max( material.diffuseColor, vec3( 1e-3 ) ); vec3 skT = pow( skA / max( dot( skA, vec3( 0.2126, 0.7152, 0.0722 ) ), 1e-3 ), vec3( 0.35 * skinShadowTone * skLay ) );\\n"
   "    reflectedLight.indirectDiffuse *= skT / max( dot( skT, vec3( 0.2126, 0.7152, 0.0722 ) ), 1e-3 ); }      // (the shadow tone: apply-shadow-tone.py)"),
  ("skinU.skinOil.value = P.oil;", "skinU.skinOil.value = P.oil; skinU.skinShadowTone.value = P.shadowTone == null ? 1 : P.shadowTone;"),
]
for a, b in E:
    if s.count(a) != 1: print('anchor missing:', a[:70], s.count(a)); sys.exit(1)
    s = s.replace(a, b)
open(p, 'w').write(s); print('shadow tone on')
