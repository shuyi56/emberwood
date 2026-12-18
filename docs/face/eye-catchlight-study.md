# Eye catchlight study: the eye as optics, ray traced (2026-12-18)

Goal: a real catchlight, got by tracing light through the eye, in place of the painted dot. Round 1 is the bare
eyeball: the creator's opaque shell beside the same eye built as optics, same light, same exposure.
Tool: `tools/solvers/face/eye_trace.py` (numpy; every stage cached). Images: `/mnt/project-files/eye-catchlight/`.

## 1. What the creator's eye is today (`tools/face-creator/main.js`)

| Part | Today | Real eye |
| --- | --- | --- |
| Cornea | an opaque sphere cap (R 7.8 mm) on the 12 mm globe, the iris painted on it | a clear shell; the iris 3.6 mm behind its apex |
| Catchlight | a painted white dot at (-0.38, +0.42) iris radii, plus a clearcoat (F0 0.04) over a room map and three lights with no size | the light's own image in the tear film, 2.1 % at the centre |
| Iris light | Lambert on the dome, with a painted glow on the far side | light refracted through the cornea: a shadow under the limbus on the light's side, a bright pool on the far side |
| Limbus | a hard painted edge | the white lapping over the clear cornea, soft |
| Tear film | a 0.06 mm offset; the meniscus a painted line | a film about 4 um thick; a concave meniscus 0.27 mm high along each lid margin |
| Caruncle, plica | a mound and a crescent in the eyeball's material | their own wet, pink, bumpy tissue, joined to the ball by the tear lake |
| Lids, lashes | not in the reflection; the lid's shadow painted | reflected in the cornea; they cut the catchlight's top |

## 2. Numbers and sources

| Number | Value | Source |
| --- | --- | --- |
| Cornea apex radius, shape | 7.8 mm, eccentricity 0.5 (conic constant -0.25) | Nishino and Nayar 2006, IJCV 70:23 |
| The same, schematic eye | 7.72 mm, Q -0.26; back radius 6.5; thickness 0.55 | Escudero-Sanz and Navarro 1999 (via visisipy's eye model docs) |
| Anterior chamber depth | 3.05 mm | Navarro |
| Indices | cornea 1.376, aqueous 1.336 | Navarro; Berard et al. 2014 measured 1.362 to 1.381 per eye |
| Limbus radius, cornea height | 5.5 mm, 2.18 mm | Nishino and Nayar 2006 (ours 5.85 and 2.49: the creator's 11.7 mm cornea) |
| "Two spheres is inaccurate"; cornea to white "smoothly" | rule | Berard, Bradley, Nitti, Beeler, Gross 2014, High-Quality Capture of Eyes |
| Tear film thickness | 3.4 to 6.0 um | Wang 2006, Werkmeister 2013, Hosaka 2011 (table in PMC6583345) |
| Tear meniscus height / depth / radius | 0.22 to 0.32 / 0.19 to 0.22 / 0.29 to 0.55 mm | Uchida 2007, Fukuda 2013, Bandlitz 2014, Mainstone 1996 (same table) |
| Caruncle | skin with hair follicles, sebaceous and sweat glands, non-keratinised | Wikipedia, Lacrimal caruncle (no size found: the creator's 5 mm stays unverified) |

PROVISIONAL in the tool (no source found yet): the limbus band's width (1.0 mm), the white's albedo, the chamber wall's tone.

## 3. Checks on the tracer

- Paraxial: a ray 0.2 mm off the axis crosses it 31.068 mm behind the cornea; the thick-lens formula gives 31.071 (42.2 D).
- The lamp's catchlight sits at (-1.96, 2.40) mm against the spherical mirror's (-1.91, 2.33), and is 0.51 mm across
  against 0.47 (one pixel is 0.043 mm).
- 94.5 % of the light entering the clear cornea reaches the iris plane (the rest is the two surfaces' reflection and the rim).

## 4. Findings

1. **How bright a catchlight is depends only on the light's size.** The mirror returns 2.1 % of the source's radiance;
   the white returns its albedo times the light's solid angle over pi. A window of 0.21 sr gives a catchlight at 0.6 of
   the white's brightness and 1.8 times the iris's: a soft pale shape. A lamp of 0.011 sr giving the same light on the
   eye gives one 10 times the white: the hard sparkle. One painted dot cannot be both.
2. **The creator's coat is twice too strong** (F0 0.04 against 0.021), and its base layer adds a second, broad lobe.
3. **The catchlight's place was right.** Traced: 0.52 iris radii out at 10:40 on the clock. Painted: 0.57 at 10:35.
   Its size and shape are the light's: 2.3 by 2.5 mm for the window (a fifth of the iris), 0.5 mm for the lamp.
4. **The iris is lit unevenly by the cornea.** On the light's side the outer iris gets 0.15 of the bare light (the
   limbus shades it); on the far side 0.70, peaking at 1.6 in a pool past the pupil. That shadow is the dark limbal
   ring's upper half, and it comes from depth, not paint.
5. **Refraction moves and enlarges the iris.** The pupil shows 11 % larger from the front (4.46 against 4.0 mm). At 35
   degrees its centre shows 1.65 mm from where the painted one sits; at 75 degrees 2.36 mm, and it is twice as wide as
   an unrefracted pupil (2.1 against 1.04 mm). In profile the painted iris is a sticker on the dome's side.
6. **The sphere cap is close.** It stands 0.15 mm ahead of the conicoid at the apex. Shape is not the fault; the
   opaque shell is.

## 5. Round 2: the lids, solved on the ball (`tools/solvers/face/eye_lids.py`)

John: "Proper eyelids solved in 3d with upward curves and downward curves." Read as: the margins are 3D curves on the
ball, the upper arching up and the lower down, not an outline drawn in the front view.

**The solve.** The lids' bed is the ball and, past it, the tight surface from the ball to each corner. Each margin is
the bed cut by a plane through both corners: the tarsal plate is a band slung between the canthal tendons over the
ball, and a tight band over a ball lies in a plane. One unknown per lid, the plane's tilt, solved from MRD1 and MRD2.
The lid stands off the bed along the ball's normal, so the margin is a 2 mm strip square to the ball.

**Three beds, two rejected on the contour sheet** (`lid-sections.png`), before any render:

| Bed and margin | Wrong-way bend, upper / lower | Read |
| --- | --- | --- |
| Arcs drawn in the eye's angles; the socket's tissue a radial swell toward the corners | 8 % / 12 % | a kink where the swell starts; the peak 0.95 mm off its target |
| Plane cuts; the same swell | 14 % / 14 % | worse: the swell leaves a valley between ball and corner, and the plane cut follows it |
| Plane cuts; the tight cone from each corner (convex bed) | 2 % / 2 % | clean; kept |

The cause was upstream both times: the bed, not the curve.

| Gauge | Solved | Norm |
| --- | --- | --- |
| Fissure width / height at the pupil | 27.5 / 9.4 mm | 27.5 +/- 2.5 / 9.5 +/- 1.3 |
| MRD1 / MRD2 | 4.0 / 5.4 mm | set |
| Outer corner above inner | 2.0 mm | set |
| Upper lid over the cornea / lower | 1.85 / 0.45 mm | the creator's 1.5 / 0.3 |
| Upper margin's peak | 1.67 mm lateral of the pupil | 0.25 +/- 0.73 lateral (Vaca 2021): 1.9 sd off |
| Lower margin's lowest point | 0.39 mm lateral | none read |
| Planes apart | 78.8 degrees | |
| Depth of the upper margin, corner to peak | 3.6 to 11.9 mm ahead of the centre | |
| Light reaching the iris with the lids on | 81 % (window and lamp) | |

**In the trace** (`catchlight-lids.png`, skin as clay): the lids shade the top of the ball, they show in the tear
film's mirror along the upper cornea, and from the temple the window's image runs off the cornea onto the white.

**Open, and not tuned further in this round:**
1. The corners are points and the nasal third of each margin is straight: the tight-band limit. The medial corner
   should be a U about 1 mm in radius round the caruncle (the creator's `canthus_r_med`), which takes the tarsus'
   bending stiffness or the creator's corner blend.
2. The caruncle is a placeholder wedge.
3. The upper peak sits 1.4 mm lateral of the norm. It follows from the corners' depths (inner 8.0 mm PROVISIONAL, outer
   3.6 mm): a measured inner corner depth would move it.
4. Speckle along the margins on the white: the lids' mirror image stepped at 0.3 mm.
5. No lashes, no meniscus, no scatter in the skin.

### Corners rounded (same day)

The two lids' depths are joined by a fillet (a smooth maximum of reach k), k solved per corner to the creator's corner
radii, and the planes' hinge points moved out until the rounded tips sit on the measured corners. The margin thins to
a fifth within 3 mm of a corner (`docs/faces/eye-shape.md`, section 4). The mirror and shadow rays step 0.15 mm.

| Gauge | Tight band | With the fillet | Target |
| --- | --- | --- | --- |
| Outer corner's radius | 0 (a point) | 0.40 mm | 0.4 |
| Inner corner's radius | 0 (a point) | 0.65 mm at the reach's cap (7 mm) | 1.0 |
| Fissure width | 27.5 | 27.49 | 27.5 |
| Upper peak, lateral of the pupil | 1.67 mm | 1.33 mm | 0.25 +/- 0.73 |
| Wrong-way bend, upper / lower | 2 % / 2 % | 2 % / 2 % | 0 |

Read: the outer corner is solved. The inner corner cannot reach 1 mm by a fillet alone: the wedge between the lids is
too narrow there, and a longer reach starts to move the margins over the pupil (at 9 mm the solve ran away). The U has
to come from what the lids wrap, the caruncle, and from the margin's stiffness. Faults seen in the render: past the
inner corner the lids flare out into a snout (the hinge point now sits 9 mm beyond the corner, at x 23.6 mm), a dimple at the outer
corner, and the nose-side margin reads as a flat shelf. `lid-support-before-after.png` shows the two beds side by side.

## 6. Next rounds


1. The corners rounded and the caruncle built; the lashes across the catchlight.
2. The tear meniscus as a concave fillet on both margins and the tear lake at the caruncle, from the measured numbers.
3. The limbus groove under a smooth film, and the bumpy conjunctiva under it (a broken highlight on the white).
4. Caruncle and plica as their own material.
5. Then the creator: a clear cornea shell over a recessed iris, with the refraction done in the shader, the caustic
   baked from this tool, and the coat set to 1.336.
