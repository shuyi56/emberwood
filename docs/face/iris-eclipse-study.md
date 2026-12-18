# Iris shading as an eclipse: the lid's and lashes' shadow field solved in 3D (2026-12-18)

John: "a new study on iris shading generation: it must solve a 3D eclipse field and then give the proper
parameterization". Read, after his correction, as a solar eclipse: a light of finite size and an occluder make a 3D
field of full shadow, partial shadow and annular shadow behind the occluder, and the iris's shading is that field
sampled on the iris. Tool: `tools/solvers/face/iris_eclipse.py` (numpy; every stage cached). Builds on the traced eye
of `docs/face/eye-catchlight-study.md` (its cornea, aqueous, recessed iris and solved lids). Images:
`/mnt/project-files/iris-eclipse/r1b/`, the crypt test in `/mnt/project-files/iris-eclipse/crypts/`, the reference
sheet in `/mnt/project-files/iris-eclipse/ref/`.

## 1. The model

| Eclipse | Eye |
| --- | --- |
| the sun's disc, its limb darker than its centre | the key light: a disc of angular radius a, optionally limb darkened (`SOURCES`) |
| the moon | the upper lid's margin and its lashes (the lower lid barely matters under a high key) |
| the observer on the ground | a point of the iris, 3.6 mm behind the cornea's apex, seeing the light through the cornea |
| umbra: the moon covers the whole disc | V = 0: under the lid |
| penumbra: part of the disc covered | 0 < V < 1: the soft band below the lid |
| antumbra: the moon looks smaller than the sun, a ring of sun round it | a lash (0.06 mm) seen against a studio light: it dims, never blacks out |

The field: V(p) = (integral over the disc of I(w) vis(p, w) dw) / (integral of I(w) dw). Inside the eye the ray to w is
the refracted one. V is the share of the light a point sees. It is solved without noise: the disc is cut into K
stratified directions (a sunflower, equal solid angle each, weighted by the limb law), and for each direction a regular
beam of parallel rays (0.05 mm apart) is traced through the lids, the lashes and the cornea onto the iris. Each ray
carries the same flux, so V in a bin is the lit flux over the unobstructed flux: the cornea's focusing (the caustic
of the catchlight study) cancels out of V and is kept apart as E. The light reaching the iris is then E x V for the key,
plus the room's light, which V does not touch. The 3D field is read where the rays cross 25 sagittal planes.

## 2. Numbers and sources

| Number | Value | Source |
| --- | --- | --- |
| Eclipse geometry: penumbra width behind an edge | 2 a D (D: edge to receiver) | similar triangles (Meeus 1989, Elements of Solar Eclipses); the same as Fernando 2005, Percentage-Closer Soft Shadows (NVIDIA): w = (d_receiver - d_blocker) w_light / d_blocker, "blocker, receiver and light parallel" |
| Umbra or antumbra | umbra while the body's angular width b / D > 2 a | the same geometry |
| The sun | a = 15.99 arcmin; linear limb darkening u = 0.6 | Meeus; Wikipedia, Limb darkening (the limb near 30 % of the centre, the disc's mean 80.5 %: u 0.6 gives 40 % and 80 %) |
| The lamp | a = 3.43 degrees (120 mm at 1 m) | eye_trace.py's lamp |
| The softbox | a = 25 degrees, PROVISIONAL | the reference photo's catchlight: 0.37 iris diameters (4.3 mm) wide, so 32 degrees each side in the cornea's mirror (2 asin(4.3 / 15.6)); its height is cut by the lid |
| Upper / lower lashes | 150 / 75 | Patel et al., StatPearls (90 to 160 upper, 75 to 80 lower); Na et al. 2006 |
| Lash length, upper / lower | 7.5 / 5.5 mm at the centre | Thibaut et al. 2009 (typically 7 to 8 mm); Amador et al. 2015 (a third of the eye's 24.2 mm width); the Japanese normal-eyelash study (lower 5 to 6) |
| Lash diameter | 0.061 mm | Na et al. 2006 (Caucasian 61.0 um, Asian 71.7) |
| Longest at the lid's centre | taper to 0.55 at the corners (PROVISIONAL share) | Na et al. 2006 |
| Rows; lift; curl; tip | 3 rows; -15 degrees; 75 degrees; 0.3 of the root | PROVISIONAL (Wikipedia: "up to six layers"; Na 2006 measured lift-up and curl-up but the abstract gives no values) |
| Lid, cornea, chamber, indices | as the catchlight study | eye_trace.py `EYE`, eye_lids.py `LID` |

## 3. The reference, measured first

`ref/eye-photo.jpg` (the brow study's eye photo), measured with refmeasure (PR #89) against the iris's diameter (108 px,
11.7 mm), sheet `ref/eye-photo.measure.json`, overlay `ref/eye-photo.measure.png`.

| Ratio (iris diameters) | Photo | Solve (lids of the catchlight study) | Gap |
| --- | --- | --- | --- |
| Upper lid over the iris | 0.181 (2.1 mm) | 0.158 (1.85 mm) | the photo's lid 0.3 mm lower |
| Lid edge to the end of the deep shadow | 0.157 (1.84 mm) | 0.162 (1.9 mm: lid at 4.0, the hard edge at 2.1 above the pupil) | 0.06 mm |
| The ramp out of the shadow | 0.102 (1.19 mm) | lamp: 0.11 (the lash band, 0.7 to 2.0 mm); softbox 0.29 | the photo matches a compact key |
| Depth of the shadow (top over bottom at the same radius) | about 0.2 | V 0 for the key; 0.21 to 0.24 with the fill the fit asks for | the room's fill, not the key |

Fitting each solved profile to the photo's (top over bottom, so the iris's pattern cancels; fill and a small shift
free): lamp rms 0.13 (fill 0.24), sun 0.14, point 0.14, softbox 0.18. The photo's shadow says its key is a few degrees
across, not the 25 degrees the catchlight suggested: the catchlight is either another light (a window behind the
camera) or its spread is not the key's. The geometry (where the shadow ends) agrees to 0.06 mm.

## 4. Findings

1. **The edge is where the lid's lip meets the light, and the cornea moves it.** With the key at the creator's place
   (45 degrees off the axis, up and to the viewer's left) the hard shadow line crosses the pupil's column 2.1 mm above
   its centre, 1.9 mm below the lid's edge: the lid stands 2.6 mm in front of the iris, and the refracted key comes in
   about 30 degrees off the axis. Across the iris it slopes: 2.3 mm on the temple side (x -2.5), 1.5 mm on the nose side.
2. **At the pupil's column the lid rests on the cornea**, so the occluding edge is 0.04 mm from the cornea and the whole
   penumbra grows in the aqueous (1.63 mm). Off the centre the edge stands 1.6 to 2.0 mm off the cornea.
3. **The size of the light only spreads the shadow; it does not change the total.** The mean V over the iris ring is
   0.66 for every light (point 0.662, sun 0.664, lamp 0.662, softbox 0.670). A big light makes a wide, shallow
   gradient; a small one a step.
4. **Penumbra width against the eclipse law** (column fits of V to the obscuration law F, below):

   | Light | Column | Fitted half-width | a (D_air + D_ch) / cos (no refraction) | a (D_air + D_ch / n) / cos | D_eff |
   | --- | --- | --- | --- | --- | --- |
   | lamp, 3.4 deg | temple, x -2.5 | 0.240 mm | 0.332 | 0.281 | 2.91 mm |
   | lamp | centre | 0.103 | 0.108 | 0.082 | 1.59 |
   | lamp | nose, x +2.5 | 0.306 | 0.402 | 0.339 | 4.07 |
   | softbox, 25 deg | centre | 1.47 | 0.79 | 0.60 | 3.10 |
   | sun, 0.27 deg | all | 0.01 to 0.04 | | | below the 0.08 mm bin |

   For a compact light the closed form with refraction is within 10 to 15 % off the centre and 20 % low at it, where
   the cornea's power bends the penumbra open again. For the softbox the single-edge law fails outright (twice the
   width at the centre): a 50 degree disc sees the curved lid and the lid's thickness, not a straight edge.
5. **Lashes are antumbral under any studio light.** Their angular width over the disc's: softbox 0.006, lamp 0.041,
   sun 0.5 (to about 1.3 for the near half of each lash: borderline umbra). Below the lid's penumbra the lash band lets
   through 0.93 of the light under the softbox, with almost no ripple (0.01: a smooth veil); 0.72 to 0.84 under the
   lamp with a ripple of 0.14 (soft streaks); 0.68 to 0.84 under the sun with 0.19 to 0.25 (sharp strands). The
   eclipse sheet (`eclipse-sky.png`) shows it: under the lamp single lashes cross the disc as bars; under the softbox
   the whole fringe is a comb across a wide disc.
6. **The creator's lid shade is painted, not lit.** `paintEye` darkens the iris by `1 - 0.22 sm(0.55, 1, up)` whatever
   the light, and `makeIris` bakes a top darkening (`-0.42 sm(0, 0.8, Z + 0.15 X^2)`) and a lower glow into the albedo.
   Against the solve the ramp is too shallow (0.78 at the lid where the key gives 0) and in the wrong place (it starts
   at 0.55 of the way to the lid, where the solve is already in full shadow).

## 5. The parameterization

The shading of the iris under the lid, for a key of direction k and angular radius a:

    L_iris = albedo x [ E(p) x V(p) + fill ]
    V(p)   = F_u( (y_e(x) - y) / w(x) ) x T_lash(p)

- `E(p)`: the cornea's caustic for k (catchlight study), unshadowed.
- `F_u`: the eclipse obscuration law for a straight edge, the share of a limb-darkened disc (law 1 - u(1 - mu)) on the
  lit side of an edge at offset s disc radii (`F_disc`: F(-1) 0, F(0) 0.5, F(1) 1; for u 0.6, F(0.5) 0.82).
- `y_e(x)`: the hard shadow line on the iris, from the point-light solve for k (3 s per direction): a curve across the
  iris, here 2.32 / 2.12 / 1.54 mm above the pupil at x -2.5 / 0 / +2.5.
- `w(x) = a x D_eff(x) / cos`: the half-width; D_eff 2.9 / 1.6 / 4.1 mm across the iris from the lamp's fits. Valid while
  a is a few degrees; past about 10 degrees use the solved V directly (below).
- `T_lash`: below the lid's penumbra, a band of mean transmittance tau and ripple c: tau 0.72 to 0.93 and
  c = 0.01 (softbox) to 0.25 (sun). In closed form c follows the lashes' angular width over the disc,
  min(1, b / (2 a D)).
- `fill`: the room's light, which the lid hardly blocks; the photo wants it at 0.21 to 0.24 of the key.

For the creator this means a few numbers per eye and light, not paint: the edge curve (three values across the iris),
D_eff (three values), a and u from the light, tau and c for the lashes. For a large light (a softbox, a window) the
single edge breaks down, so the right form there is a small table of V over the iris solved offline for a few light
sizes (0, 1, 3, 8, 25 degrees) and blended by the key's size. Either way the painted ramp and the baked top darkening
come out of the albedo.

## 6. Checks on the solve

- The point light's V is a step at the lid's shadow line (`eclipse-iris-maps.png`, top left) and the 3D cuts' shadow
  starts at the lid's lip (`eclipse-field-cuts.png`).
- The binned lash test agrees with a brute-force ray-capsule test on 20 000 rays exactly (1184 hits each, depths equal
  to 1e-14 mm).
- Fits: rms 0.003 to 0.06 per column (0.085 for the sun at the centre, where its 0.01 mm penumbra is under a bin).
- Contour sheet (`eclipse-field-cuts.png`, side view): the umbra wedge runs from the lid's lip through the cornea to the
  iris, narrowing to a line for the sun and fanning out for the softbox; the lashes' antumbra trails up and out from the
  lip; no steps or holes after the 3 x 3 pooling (the sun's 24 near-parallel beams land on one lattice, which aliased
  against the bins before it).

## 7. Crypts as small eclipses (John's question; `crypt_eclipse.py`, EXPERIMENTAL)

A crypt is the eclipse turned inside out: its floor is the observer and its rim the moon, and the floor sees the key
only through the opening. Its wall's shadow is depth x tan(theta) long (theta about 33 degrees inside the aqueous:
0.064 mm per 0.1 mm of depth) with a penumbra of 2 a' x depth (0.065 mm per 0.1 mm under the softbox, nothing under
the sun). Tested by making the iris texture's crypt layer a depth map and running a horizon-map shadow over the same
disc (Max 1988), on the key only. The iris is 0.40 to 0.42 mm thick (Lee et al. 2013, J Glaucoma 22(9), IT750 and
IT2000, Caucasian); no crypt depth is published, so 0.1 and 0.2 mm were tried.

| Depth | Floor's mean V | Look |
| --- | --- | --- |
| 0.1 mm | 0.96 | not visible |
| 0.2 mm | 0.82 | thin grey crescents on the side away from the light: read as scratches, not pits |

Not kept. A crypt reads dark because its floor shows darker deeper tissue (albedo); the walls' eclipse only adds a
crescent that moves with the light.

## 8. Not in this round, and next

1. The mirror's rays (the tear film's reflection) see the lids but not the lashes; the white's shadow takes one
   direction of the light (eye_trace's shading). Only the iris is solved with the whole disc.
2. Lash lift and curl are PROVISIONAL; a profile photo measured with refmeasure would set them, and they move the lash
   band's place.
3. The key's direction is fixed (the creator's). The edge curve and D_eff should be tabled over a few directions.
4. Then the creator: take the painted ramp and the baked top darkening out of `paintEye` and `makeIris`, and light the
   iris with the parameters of section 5 (or the V table for large lights).

## 9. The iris generator (`tools/solvers/face/iris_gen.py`)

John: "New eye still wip, create an iris gen". It makes the lit iris from the parameters of section 5 on its own:
`L = albedo x (E x V + fill)`, with the albedo from `iris_tex.py` (its seeded noise layers, untouched) and V either in
closed form or from the solved table. Two parameters were refined against the solve on the way:

- **The edge.** Three points on a parabola missed the shadow line near the limbus; the line is now the point light's
  own, read every 0.25 mm across the iris (2.4 mm above the pupil at x -3.5, 2.1 at the centre, 0.9 at x +5).
- **The lash streaks run along the lashes' shadows, not the light.** A thin occluder's shadow is its own projection
  along the light, so the streaks follow the lashes; their direction is measured from the sun's solved field with a
  structure tensor: 123, 135, 151, 154 and 161 degrees from x at x -4 to +4 mm (they fan with the lashes).

Generated against solved, over the iris where the solve has light:

| Light | rms of V | mean V generated / solved |
| --- | --- | --- |
| sun, 0.27 deg | 0.116 | 0.698 / 0.703 (the rms is the streaks' random places; their statistics match) |
| lamp, 3.4 deg | 0.073 | 0.703 / 0.704 |
| softbox, 25 deg | 0.087 | 0.717 / 0.732 |
| 10 deg (closed form against the table) | 0.064 | |

So the closed form holds to about 0.07 for compact lights and drifts for large ones, where the table is the truth.
Next: port the closed form to the creator's `paintEye` (four numbers for the edge's offset and width, two for the
lashes, the fill) once the new eye settles, and solve the table on that eye.

## 10. Iris shading: the layers (2026-12-18)

The iris is shaded as three layers, after the ILIT light-transport model (Lam and Baranoski 2006, "A predictive light
transport model for the human iris", Eurographics; layer data as tabulated in Kravchenko 2016, U. Waterloo MMath):

| layer | thickness | what it does |
|---|---|---|
| anterior border layer (ABL) | 57 um | holds 10 % of the melanin in a light iris, 50 % moderate, 90 % dark |
| stroma | 286 um | collagen fibrils (radius 30 nm, volume fraction 0.91) scatter short wavelengths: the blue |
| pigment epithelium | 2 cells | black-brown in every iris, near constant (Sturm and Larsson 2009, Eye 23) |

Rules taken into the generator page (`layered()`):
- colour = (stroma scatter x stroma melanin transmission^2 + melanin reflectance) seen through the ABL's melanin twice;
  eumelanin absorption (l/500)^-3.33 (Jacques 2013), pheomelanin (l/500)^-4.75 (PROVISIONAL).
- the stroma's scatter grows with its thickness, 1 - exp(-2 K h) with K = 0.6 (PROVISIONAL): trabeculae (thicker) read
  lighter, crypt floors and furrows (thinner) darker, because more of the black epithelium shows.
- a crypt lacks the ABL (Remington), so a crypt loses the ABL's share of the melanin; the share removed is 0.5
  (PROVISIONAL: the crypt walls and floor still hold some).
- the texture's own luminance keeps the fine fibre detail (to the power 0.8) and its ring ramp (limbal darkening).

The texture rebuild of the same day (iris_tex): white trabeculae only in the ciliary zone (the pupillary zone lies
under the thick ABL), the collarette a 0.6 mm ridge 1.5 mm from the pupil (Remington), crypts per Edwards et al. 2016
grade 3, strands parting round crypts, and an even pale veil in the pupillary zone (inner_veil 0.12, matched to the
previous texture's ring means so the Warden's violet ramp is kept).

## 11. The colour zones of one iris (2026-12-18)

From the pupil out (Remington; Larsson et al. 2011 Hum Mol Genet 20, PMC3155193; Liu et al. 2010 PLoS Genet;
Edwards et al. 2016; Wikipedia, Limbal ring):
1. pupillary ruff: the black-brown pigment epithelium rolling over the margin, scalloped.
2. pupillary zone, out to the collarette: the thickest border layer, so the most pigment. Often a separate pigmented
   ring (amber or brown in blue and green eyes: central heterochromia), even (over 348 deg) or uneven (18 to 348 deg);
   91 % of green and hazel eyes have it. Built as `ring_dark` 0.6 (PROVISIONAL, set by John's "inner section should
   feel darker": the cornea's caustic lights the centre 1.3x the mid zone, so a weaker ring read as lighter).
3. collarette: a lighter ridge, the iris's thickest part.
4. ciliary zone: the base colour; pale trabeculae, darker crypts and furrows.
5. root: darker again (the border layer thickens).
6. limbal ring: a dark band where the iris meets the sclera, narrower when the pupil is large; more prominent in youth.
7. pigment spots: naevi and freckles on the border layer (about half of Europeans have some).

## 12. Colour as a function of the field and light transport (2026-12-18, generator page)

Light reaching the iris per colour channel c: L_c = box(E x V_c, sigma_c) + fill x tint_c; colour = albedo_c x L_c.
- V_c: the eclipse law per channel with the sun's measured, wavelength-dependent limb darkening (Pierce and Slaughter
  1977, Solar Phys 51: a1/a0, a2/a0 = 0.413, 0.071 at 610 nm; 0.478, 0.089 at 534; 0.525, 0.094 at 468), scaled by
  u / 0.6. The penumbra sees only the limb, which is redder: a slightly warm penumbra under the sun. Lamps and
  softboxes (u = 0) have none.
- sigma_c: light spreads sideways in the stroma before it leaves, red furthest, blue least: 0.12 / 0.07 / 0.04 mm
  (PROVISIONAL, bounded by the stroma's 0.29 mm, Kravchenko 2016). A shadow edge gets a warm fringe on its dark side;
  under the sun this spread is wider than the penumbra itself (0.01 mm), so it sets the edge's look.
- tint_c: the fill is the room plus light off the lower lid and cheek, skin coloured (eye_lids skin albedo, linear
  0.52 / 0.34 / 0.27, PROVISIONAL), kept at the fill's brightness. The shadowed band under the lid takes this colour.

## 13. Where the pigment lies (2026-12-18, John: "wrong shading for the radial part, why is all yellow")

Cause: the page laid the melanin as one even tint over the whole iris, and the ring round the pupil as a flat disc
of mostly pheomelanin inside a fixed 3.3 mm circle. So every fibre turned yellow and the pupillary zone was a flat
yellow disc. Fix, from the research:
- the ring is the texture's own ring layer (iris_tex `layers['ring']`): pigment along Schwalbe's radial folds, densest
  at the pupil (0.6 at the collarette), ragged out to the collarette's zigzag, with gaps; its pigment is brown-amber
  (eumelanin + 0.7 x ring, pheomelanin + 0.5 x ring), after Liu et al. 2010's "inner brown ring".
- an iris's melanin sits in patches: Wollstein et al. 2017 (Sci Rep 7:43359) measure iris colour as the shares of
  area that are unpigmented, pheomelanin and eumelanin. The page multiplies the melanin by a patch field (value noise,
  1.1 and 0.55 mm cells, PROVISIONAL), so green and hazel are pigment over blue stroma, not a yellow filter.
- the melanocytes sit in the border layer between the collagen trabeculae (Remington), so the pale trabeculae carry
  a quarter of the melanin and stay pale.

## 14. Pigment populations (2026-12-18, John: "it's one flat color, that's wrong")

Diagnosis (measured, `diag/colour-spread-diagnosis.png`): hue spread (IQR) 5 to 12 deg against 29 on John's photo; chroma
19 to 27 against 8.9; 30 L of darkening to the edge against 4. Cause: one pigment recipe per eye, with every later
layer only changing its amount, so all pixels lay on one line in a*b*.
Rebuild (generator page): eumelanin and pheomelanin each get their own map (Wollstein et al. 2017's three area
classes): eumelanin in border-layer patches, heavier at the pupillary zone and root (Remington) and at crypt rims;
pheomelanin in the ring round the pupil, 14 flecks along the collarette and sparse patches; both off the trabeculae.
Melanin reflectances and presets fitted to brown a* 22 b* 16 (Research Square rs-5379311), blue a*, b* < 0 (Edwards
2016), light intermediate hue 78, C/L 0.14 (photo). The texture's dark root compressed (z^0.35), limbal ring kept.
After, under the lamp, lower half: hazel hue 51 (IQR 117 deg: blue-grey and orange areas both present), chroma 10.1;
blue chroma 10.8, IQR 15; brown hue 51 (target 35 not reached), chroma 23.
Known gaps: blue keeps a slight violet (a* about +2); brown stays more yellow than the measured 35 deg.

## 15. Reading: how the iris is coloured and shaded elsewhere (2026-12-18)

- Ocularists (Lefohn, Budge, Shirley, Caruso and Reinhard 2003, IEEE CG&A 23(6)): an opaque base holding the dominant
  colour (white added for grey and blue eyes, darker for brown) on a black button, then 30 to 70 semi-transparent
  layers with clear coat between (green eye 30 layers, brown 12, blue 50). Each layer is one tint times an opacity map,
  of one or two components: stroma (dots, smeared dots, radial smears over the whole iris), collarette (radial spokes
  or dots, inner half), sphincter (a coloured ring by the pupil), limbus (a fuzzy dark border). Fewer than 10 base
  paints; each layer's colour an HSL mix of two. Depth comes from alternating sharp, fairly opaque layers with cloudy,
  more transparent ones.
- François, Gautron, Breton and Bouatouch 2009 (Image-based modeling of the human eye, IEEE TVCG): the photo's grey
  level read as stroma thickness (lighter = thicker; total 372 to 645 um from ultrasound); melanin fraction and the
  eu/pheo ratio set per layer (ABL and stroma); power-law absorption; Rayleigh/Mie scatter; the epithelium absorbs all;
  single-scattering ray marching through the layers; corneal refraction "a key aspect" (it makes the outer edge dark);
  a thicker front layer reads bluer.
- Game and film shaders (Unity HDRP Eye, Reallusion CC4): the iris has its own normal map apart from the cornea's,
  a plane offset and depth for refraction parallax, a caustic term, a subsurface diffusion profile, an inner-colour
  mask and scale (the ring), and an aqueous tint.
Gaps against ours, ranked: (1) the iris relief is not lit: its height feeds the colour, but no normal map takes the
key's direction, so ridges, crypt walls and the collarette get no light side and dark side and no self-shadow;
(2) all pigment is one layer: no sharp surface layer over a blurred deep one, which is the ocularists' source of depth;
(3) no parallax between depths as the view turns; (4) brown's hue (needs full spectral sampling).

## 16. Lit relief and two depth layers (2026-12-18)

- Relief (`iris_colour.relief`, used by `iris_eclipse.py --relief` and the page): the height map (0 to 1) as 0.25 mm of
  relief (PROVISIONAL; stroma 0.29 mm, crypts lack the 57 um ABL and some stroma), its normal lit by the key refracted
  into the aqueous ([-0.338, 0.413, 0.846] for the window key), as n.L over the flat iris's n0.L (eye shaders' separate
  iris normal map), times a horizon self-shadow toward the light over 0.8 mm (Max 1988), softened by the light's
  angular radius inside the eye (alpha / 1.336). It multiplies the key's irradiance only, not the fill.
- Two depths (`iris_colour.mel(..., me_d, mp_d)`): the border layer takes the sharp pigment maps and the stroma takes
  the same maps blurred by 0.08 mm (PROVISIONAL, bounded by the stroma's thickness): sharp, fairly opaque layers over
  cloudy ones, the ocularists' depth (Lefohn et al. 2003).
- Clay check (`--clay`, flat grey iris): the trabeculae show a lit and a shadowed side under the key, crypts read as
  recessed; the softbox softens the self-shadow, the sun keeps it crisp.
