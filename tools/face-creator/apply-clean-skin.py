#!/usr/bin/env python3
"""Skin without dirt or oil by default (John 2026-12-11: "No more dirt and oil, setting default 0 dirt so nose depth
is easier to see"). 'blotch' is the patchy red and sallow mottling (the grey-brown patches that read as dirt), 'oil' the
oily sheen. Sunspots and moles (the dark spots) default to 0 too. All go to 0 in the defaults and in every face's preset; the sliders stay for anyone who wants them.
Also 'texture' (Pores and creases): it is what makes the skin patchy (cloudy mottling from the pore field), 0 by default. Run last: python3 apply-clean-skin.py face-creator.html"""
import re, sys
p = sys.argv[1]; s = open(p).read(); n = 0
def fix(m):
    global n; n += 1; return m.group(1) + '0'
out = []
for line in s.split('\n'):
    if re.search(r"skinTone: '#", line) and re.search(r'\b(blotch|oil): [0-9.]+', line):
        line = re.sub(r'(\bblotch: )[0-9.]+', fix, line); line = re.sub(r'(\boil: )[0-9.]+', fix, line)
        line = re.sub(r'(\btexture: )[0-9.]+', fix, line)      # (John 2026-12-11: the patchy mottling is 'Pores and creases': smooth by default)
    out.append(line)
s = '\n'.join(out)
s = re.sub(r'(\bfreckles: )[0-9.]+', r'\g<1>0', s)      # (John 2026-12-12: "no more freckles for now": the default and every face; the slider stays)
a = 'veins: 1, sunspots: 1, moles: 1 });'
assert a in s
s = s.replace(a, 'veins: 1, sunspots: 0, moles: 0 });')      # (the spots: sunspots and moles read as dirt on the nose)
open(p, 'w').write(s); print('zeroed', n)

# ---- the layered skin's own oil and dirt (John 2026-12-11: "skin is still oily and dirt in the render, why") ----
# The oil and blotch sliders only fed the creator's older skin shader. With the layered skin on (skinLayers 1, the default) the
# roughness comes from its own patchy map (0.52 to 0.7), with a clearcoat, a sheen and a specular of their own, and the colour
# gets its blemishes (t2.b) and the red and yellow tone drift: none of them read oil, blotch, sunspots or moles. Now: oil scales
# the layered skin's coat, sheen and specular, and flattens its patchy roughness to dry (0.78) at 0; blotch scales its
# blemishes and tone drift (at 1 they are as before). Both are 0 by default.
s = open(p).read()
def rep1(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep1("skinPores: { value: 1 },", "skinPores: { value: 1 }, skinBlem: { value: 1 }, skinOil: { value: 1 },")
rep1("skinMoles, skinPores;", "skinMoles, skinPores, skinBlem, skinOil;")
rep1("blem = t2.b,", "blem = t2.b * skinBlem,")
rep1("t1.b * SL_TONE_DRIFT);", "t1.b * SL_TONE_DRIFT * skinBlem);")
rep1("t1.a * SL_TONE_DRIFT * 0.7);", "t1.a * SL_TONE_DRIFT * 0.7 * skinBlem);")
rep1("skRough = mix(SL_ROUGH_0, SL_ROUGH_1, t2.a);", "skRough = mix(0.78, mix(SL_ROUGH_0, SL_ROUGH_1, t2.a), clamp(skinOil, 0.0, 1.0));")
rep1("skinU.skinPores.value = Math.min(1, P.texture);", "skinU.skinPores.value = Math.min(1, P.texture); skinU.skinBlem.value = P.blotch; skinU.skinOil.value = P.oil;")
rep1("skinMat.specularIntensity = lerp(0.55, 2 * SL.SPECULAR, lay);", "skinMat.specularIntensity = lerp(0.55, 2 * SL.SPECULAR, lay) * (0.6 + 0.4 * Math.min(1, P.oil));")
rep1("skinMat.clearcoat = Math.max(SL.COAT[0] * lay, 1e-3);", "skinMat.clearcoat = Math.max(SL.COAT[0] * lay * Math.min(1, P.oil), 1e-3);")
rep1("skinMat.sheen = lerp(skinMat.sheen, SL.SHEEN[0], lay);", "skinMat.sheen = lerp(skinMat.sheen, SL.SHEEN[0], lay) * Math.min(1.5, P.oil);")
open(p, 'w').write(s); print('layered skin follows oil and blotch')
