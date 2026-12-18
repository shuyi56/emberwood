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

### The lids re-solved round the caruncle (same day, John: "resolve the lid with caruncle in mind")

Grounding, all from the repo's own notes: the caruncle is 3 mm broad and 5 mm high (Levy 2009) and with the plica
fills the tear lake between the lids; the inner corner's tip is a U of 1.0 mm; the inner corner lies 5 mm behind the
cornea's apex (Mowlavi 2003 with Rohrich 2020), so `inner_z` 8.0 is now sourced.

**The solve.** The tear lake is a body the two lids wrap: a 1 mm ball at the corner's tip and, 1.5 mm further in, a
2 mm ball (the caruncle's half-height less the 0.5 mm each lid lies over, PROVISIONAL), joined as a round cone. Each
lid's plane no longer passes through the inner corner. It passes through the outer hinge point and the pupil's point
and is tangent to the caruncle's ball, so the margin comes to the caruncle in tangent, runs along it and closes round
the tip. The inner fillet and its runaway hinge are gone. The caruncle itself is an ellipsoid 3 by 5 mm in the lake.

| Gauge | Fillet | Round the caruncle | Target |
| --- | --- | --- | --- |
| Inner hinge point beyond the corner | 9 mm (the snout) | none | none |
| Angle between the lids 1.5 mm from the inner tip | not read | 79 degrees | photo 95 (a wide eye); creator 110 to 119 |
| Inner corner's tightest radius | 0.65 mm | 0.56 mm | 1.0 |
| Outer corner's radius | 0.40 | 0.40 | 0.4 |
| Upper peak, lateral of the pupil | 1.33 mm | 1.32 mm | 0.25 +/- 0.73 |
| Wrong-way bend, upper / lower | 2 % / 2 % | 2 % / 1.5 % | 0 |

**Read.** The corner's form is now right in kind: a blunt U holding a lake, no snout, the lids meeting at 79 degrees.
The tightest radius is still short: the tip's ball is 1.0 mm, but the plane and the ball are tangent in space and
not on the bed, so they meet on the bed at a slight angle. The join must be made on the bed's surface.

**Faults in the render** (`catchlight-lids.png`): the caruncle reads as a drum with a flat face and a gap round it
(it is cut by the opening's outline, and has no plica or tear film joining it to the ball); the lower margin's strip
is speckled; the upper peak is unchanged. A lid render round now takes 8 minutes (the finer mirror step).

Stopped here after two rounds on the inner corner, for John to see.

### Research on the inner corner, and what the caruncle build got wrong (same day)

| Fact | Number | Source |
| --- | --- | --- |
| Caruncle: transverse / vertical / height | 1.1 to 2.5 / 2.3 to 5.0 / 1.5 to 3.0 mm | Valencia 2019, in ScienceDirect Topics, Lacrimal Punctum |
| It lies in the lacus, medial to the plica; its lateral margin runs on into the lower lid margin | rule | the same |
| Plica semilunaris: a loose fold of the ball's conjunctiva between the caruncle and the lacrimal papilla | rule | Messiha 2017, Valencia 2019 (same page); Wikipedia, Plica semilunaris |
| Puncta from the inner corner, upper / lower | 6.0 / 6.5 mm | Messiha 2017 |
| The puncta split each lid into a ciliary part (lashes) and a lacrimal part; each sits on a papilla and faces the ball | rule | Messiha 2017, Remington 2012 |
| Inner corner further forward than the outer | rule | Proko, How to Sculpt the Eye (instructor note) |
| Production eyes use separate pieces round the ball: a tear duct mesh, a caruncle blend mesh "blending the head into the eyeball", lacrimal fluid geometry under the lid, and an occlusion and blur mesh to seat the eye | rule | Epic Games, Digital Humans (Unreal Engine docs) |
| The eyeball there has a bulge on the nasal side, from scans; soft shadow where eye meets lid and tear duct comes from scatter | rule | the same |

**What is wrong in the build, by cause.**

1. **The caruncle was built as an object in a hole. It is part of one continuous lining.** In the eye the surface runs
   without a break: the white's conjunctiva, the plica's fold, the caruncle's mound, the lid margin. Ours is an
   ellipsoid cut by the opening's outline, with bare gaps to the ball and to the lids. That is the drum with a flat
   face. Epic's rig says the same thing from the other side: its caruncle piece is a blend mesh joining head to ball.
2. **It is too big.** 3 by 5 mm (Levy 2009) is the top of Valencia's range, and we showed all of it. The middle of
   the range is 1.8 by 3.7 mm, standing about 2 mm.
3. **The tear lake is too short and too tall.** Ours is 4.5 mm long and 4 mm high at the caruncle. The lids' lacrimal
   parts run 6 and 6.5 mm from the corner to the puncta, so the lake is a long narrow triangle.
4. **No plica.** The crescent fold that covers the join between the caruncle and the white is missing, so the ball
   shows bare beside the caruncle.
5. **No fluid.** The tear lake's water and the meniscus join these parts visually; production rigs carry a mesh for
   it. Ours has none, so every join shows as a hard step.
6. **The lid has no lacrimal part.** The margin is the same lashed strip all the way to the corner. Past the punctum
   it should be a smooth rounded edge with the papilla's small rise at 6 mm.

Upstream cause for 1, 3, 4 and 5: the floor of the opening is undefined between the ball and the lids. It must be one
surface (ball, plica, caruncle, margin), and the caruncle a swell of it.

### The floor as one surface (same day, John: "Yes")

Built as proposed: inside the opening the surface is now one height over the ball, `ball + (bed - ball) * fold -
dip + swell`. It runs from the white, up the plica's fold at 4.2 mm from the corner (plica 3 to 4 mm wide, PMC3566239),
across the tear lake's floor and over the caruncle as a swell of the same surface (seen size 1.8 by 3.7 mm standing
1.5 mm, the middle of Valencia 2019's range). The tear lake runs 6.0 mm to the puncta (Messiha 2017), and the lids
stay on the ball up to there, then leave it over 7.5 mm (PROVISIONAL blend, no source for its length).

| Gauge | round the caruncle | one floor |
|---|---|---|
| Gaps between ball, caruncle and lids | open on three sides | none |
| Inner corner tightest radius (target 1.0) | 0.56 | 0.56 |
| Angle between the lids 1.5 mm from the tip | 79 deg | 79 deg |
| Upper peak, lateral of pupil (norm 0.25 +- 0.73) | 1.32 | 1.26 |
| Margin bending the wrong way, upper / lower | 2% / 1.5% | 13.8% / 14.9% |
| Render, lid views | 8 min 1 s | 7 min 47 s |

**Read of the render (`catchlight-lids.png`).** The drum and the gaps are gone and the caruncle now grows from the
floor. Three faults remain or are new:

1. The plica reads as a square pink pad with a straight vertical step. The fold is a ramp at a fixed distance from
   the corner and the colour switches at the same line; a plica is a crescent, concave to the cornea, with the white's
   own colour fading to pink.
2. The margins have a knee near the puncta, where the bed changes from ball to bridge. That knee is the 14% wrong-way
   bend. A sharper blend gave 9% and a visible notch.
3. The inner tip still closes at 0.56 mm with a notch, and the lower margin still speckles.

**Stopped here, by the iteration rule.** This is the fourth round on the inner corner (fillet, caruncle embedded,
lids round the caruncle, one floor). Each round fixed the fault it aimed at and left a seam somewhere else, and this
one made the bend number worse. The cause is the modelling, not tuning: the corner is assembled from analytic pieces
(cone, ball, ramps, a swell) joined by blends in a height field, and the lid margin is whatever a plane cuts out of
that assembly. Every blend is a seam, and any change to the floor moves the margin.

Proposed next build, not started: draw the corner the way an anatomical model is made. (a) The lid margin is a curve
through measured landmarks (tip, punctum at 6.0 and 6.5 mm, peak, outer corner), held on the bed, so the floor can
change without moving it. (b) The corner's floor is lofted through cross-sections at measured stations (plica edge,
caruncle middle, tip), each a smooth profile, with the plica's edge a crescent. The plane cut and the stack of blends
go.

### Round 3: the eye seated in the Face Creator's own head (`tools/solvers/face/eye_face.py`)

John asked why the inner corner bulged. Cause: the corner is 14.8 mm toward the nose, past the 12 mm ball, and the shell
of lids had no nose wall to carry it, so the lids tented off the ball to reach it. Fix at the source: the skin round the
eye is now the creator's own head (`dump-geo.cjs`), turned into a signed distance grid in the eye's frame and traced with
the same calls as the lids. All views render in 37 s (the shell took 8 min).

The creator's opening, measured from the eyeball's centre (`face-opening.json`):

| | creator | reference |
|---|---|---|
| Corner to corner | 21.0 mm | 25.1 +- 1.9 (women, n = 215, PMC10371930) |
| Upper edge above the pupil / lower below | 4.1 / 5.9 mm | 3.6 +- 0.8 / 5.0 +- 1.0 (same) |
| Outer corner against the inner | 2.2 mm below | 2 mm above (eye_lids.LID) |
| Lid edge off the eye, upper / lower (median) | 2.6 / 1.4 mm | 0: the edge lies on the eye |
| Inner corner anatomy in the skin | none | tear lake, plica, caruncle |

**Lids through the landmarks, lofted into the face (`eye_face.Loft`, EXPERIMENTAL).** The lid edge is a curve through
the corners, the upper peak and the lower low (two cubic spans per lid, corners rounded to 1.0 and 0.4 mm), on the eye;
the bed lifts to the inner corner as a smooth hill (no knee: the edge bends the right way along 98% of its length, from
86% in the plane-cut build); the corner's floor has the plica as an arc round the caruncle. Three ways of joining this
to the creator's skin were tried, each a 90 s round:

1. Cut the creator's skin away along rays from the centre and put the loft in: shards wherever the skin is not a single
   sheet along a ray (the brow's overhang, the nose wall).
2. Draw space in along each ray until the creator's first skin lies on its target (smoothed first-skin map): no tears,
   the temple side and lower lid clean, but a ridge from the inner corner to the brow, a crease on the nose wall and
   streaks on the brow (`loft-ripples.png`).
3. The same with each ray's own unsmoothed skin: fins at every jump of the skin's radius. Rejected, back to 2.

Stopped there. Cause: a move along rays from the eyeball's centre is wrong wherever the face overhangs those rays, and
moving the corner 3.5 mm and the lid 3 to 11 mm drags the nose wall and brow with it. Proposed: keep the creator's own
opening, change only a 2 mm band at the lid edge and the corner's floor, and treat the opening's width and tilt as a
change for the Face Creator.

### Correction: the wrong face, and a gauge that misread the inner corner (same day)

John: "Your model looks wrong on face creator ... look at the retrospective". Two faults in round 3 above.

1. **Wrong face.** The head traced was the plain Warden from `face-creator.html` (`dump-geo.cjs`, the `nt` mesh). The
   accepted face is the head after the whole-face solve (docs/clothing-solvers/face-midface-constraints-retrospective.md):
   `/mnt/project-files/eye-seating/bake/mould_geo_final.json`. Before tracing a face, read the latest retrospective and
   use the head it names; main's page is not it.
2. **The gauge.** From the eyeball's centre the lid edge was followed only while it lay near the ball, so the "corner"
   was where the lids leave the ball, 3.5 mm short of the true inner corner. "21.0 mm wide" and "outer corner 2.2 mm
   low" for the plain Warden were misreadings and are withdrawn; so is "lid edge 1.4 to 2.6 mm off the eye", which
   mixed the margin's own thickness with a gap. `Face.gauges` now reports the front view (`front`) and names the
   radial points for what they are.

The accepted head, measured:

| | accepted head | norm |
|---|---|---|
| Corner to corner (the head's build: `openW`, `en`, `ex`) | 26.7 mm | 26.7 +- 1.8 (van den Bosch 1999); 25.1 +- 1.9 (PMC10371930) |
| Outer corner above the inner | 1.9 mm | 1.9 +- 1.4 (van den Bosch 1999) |
| Eyeball seen from the front (`front`) | 11.5 mm temple side to 11.7 nose side; the pocket runs on to 15.2 | |
| Upper edge above the pupil / lower below (`front`) | 4.2 / 5.6 mm | 4.0 +- 0.8 / 5.4 +- 1.0 |
| Margin thickness on the eye (`lid_standoff.py`) | 2.0 to 2.8, median 2.4 mm | about 2 mm; pass line 2.5 |
| Same gauge on the plain Warden | 3.4 to 6.5, median 4.5 mm | |

Read: the accepted head's opening needs no change. What it lacks is the inner corner's contents: the pocket is empty
(no caruncle, plica or tear lake) and shows a few folded ribs (`catchlight-accepted-face.png`). The loft of round 3
was built on the wrong face and is not to be used; what carries over is the corner's floor (plica as an arc, the
caruncle as a swell), added into the pocket without moving any skin.

### The corner's contents set into the accepted head (`eye_face.Corner`, same day, John: "Yes")

Material is only added; no skin moves. The pocket is read off the head (front depth map, 0.1 mm): a triangle of 13 mm2
whose tip is 14.2 mm to the nose side and 3.2 mm below the pupil, with a slit of 2.4 mm2 beside the eyeball that was
open to the socket (the dark notch in the render). Set in: the pocket's floor carried across the slit as conjunctiva;
the caruncle as a mound on the floor, sized to the pocket (seen 1.8 by 2.6 mm standing 1.1, against Valencia 2019's
1.8 by 3.7 by 1.5: the pocket is smaller than the lake the norm sits in); the plica's rolled edge as an arc on the
eye 1.3 mm to the cornea's side of the caruncle (PROVISIONAL: gap, radius, span). A round is one minute.

Plica, second form (John: "Yes"): a tube laid on the eye read as a horn, so it is now a fold of the eye's own surface:
the white raised 0.35 mm on the caruncle's side of the arc, with a rounded free edge, its height dying out toward the
arc's ends, solid down into the eyeball (a thin skin over the socket's air took wrong normals from the grid and shaded
dark). The floor is lifted 0.35 mm to cover the head's own folded ribs (PROVISIONAL, both).

Open: the plica reads as a short lobe beside the caruncle, not yet a crescent the lake's full height; one rib still
shows above the caruncle; the caruncle is smooth clay; no tear fluid.

### How modellers build the caruncle, and what that says about ours (same day, John: "Read the modelers")

Read after three plica forms in a row came out wrong (a tube that read as a rib, a raised skin that shaded dark, a solid
lobe). What production modellers do:

| source | what they do |
|---|---|
| Chris Jones, Human Progress #1096 (blenderartists.org/t/human-progress/1143224/1096) and the Eyelids and Caruncle thread (blenderartists.org/t/eyelids-and-caruncle/1468750) | The caruncle is the face mesh, joined to the eyelid. The plica is "this little triangle of mesh": the face extruded along the caruncle's inner edge into a flap that runs behind the lids, with edge loops so it follows the eyeball; thin enough to lie between eyeball and lids without touching; less subsurface depth where it is thinnest; a transparency gradient with a glossy coat on its leading edge. The tear line is reshaped to cover the caruncle and ends there as a still bump. |
| Epic, Digital Humans (dev.epicgames.com/documentation/en-us/unreal-engine/digital-humans) and the MetaHuman meshes | Separate helper meshes round the eye: a "caruncle blend mesh" (eyeEdge) "to soften the transition of the head geometry to the eyeball geometry", a lacrimal fluid mesh for "the wetness that gathers underneath the eye and the lower eyelid", and an occlusion sheet. The scanned eyeball has a bulge on the nose side. |
| Reallusion, CC Face Topology Guide and the tearline shader pages | The caruncle is checked on the face mesh ("properly positioned and sized"); the tear line is its own mesh that "should hug the eyeball as closely as possible", under an occlusion mesh. Do not bend the eyeball to fit: change the lids' depth at the corners. |
| US patent application 20140210815, procedural CG eye meniscus | A ribbon round the whole lid loop: 20 to 40 stations where the lid meets the tear film, an outer line offset along the lid, lofted inward onto the eyeball; thicker below; the shader curves it concave and fades its inner edge into the eyeball. |
| Anatomy (Nature Eye 2009, eye2008316; Gray's via the Iowa atlas) | The caruncle is "about 5 mm high and 3 mm broad", a soft ovoid or conical body in the lake, nasal to the plica; embryologically a piece of the lower lid cut off by the canaliculus. It stands out on outward gaze and draws back on inward gaze. The plica's concave edge faces the cornea. |

What ours got wrong, by that standard:

1. **The caruncle was an added body.** `Corner._car` unions an ellipsoid onto the pocket. Modellers and the embryology
   agree it is lid skin: a swelling of the corner's own surface. (This project deleted a "loose caruncle" once already,
   see `blender/face/guide_face.py`'s header.) It should be a smooth swell of the pocket's floor, marked by colour.
2. **The plica was built as relief.** Every form raised it 0.3 mm or more with its own edge. The modellers' plica is a
   thin sheet lying on the eyeball whose leading edge is hidden by shading (transparency and gloss), not by shape.
3. **Nothing joins skin to eye.** Every production eye hides that seam with a tear ribbon round the whole opening, which
   also covers the caruncle. Ours has none, which is why a rib of the head's mesh and the plica's edge both show.

Next form (not built; shown to John first under the repeat-correction rule): caruncle as a smooth swell of the
accepted head's own corner floor; plica as a crescent sheet about 0.1 mm proud of the eyeball, concave to the cornea,
its edge faded in albedo and gloss; one tear ribbon round the opening (patent's construction), ending as a still
wet bump on the caruncle.

### The corner rebuilt the modellers' way (same day, John: "Yes")

`eye_face.Corner` now follows the table above. Two passes, 115 s for the full set (grid 1 s, a view 3 to 15 s; the
head's grid and opening stay cached).

- **Caruncle:** the ellipsoid joins the pocket's floor and the lids by a smooth union (`swell_k` 0.6 mm, PROVISIONAL),
  so it is a swell of the corner's own surface. Its red is blended in (`Corner.albedo`), with no edge.
- **Plica:** the floor runs onto the eyeball in one curve (`plica_k` 1.0 mm, PROVISIONAL) and pales to the white as it
  nears it; on the white itself a tinted sheet 0.1 mm thick runs 4.0 mm from the caruncle (3 to 4 mm, PMC3566239), its
  leading edge an arc about the gaze axis (concave to the cornea, Gray's) faded over 0.6 mm.
- **Tear ribbon:** a concave fillet between skin and eye, traced as a clear mirror (n 1.336): 0.267 mm high on the
  upper lid and 0.339 mm on the lower (Wang, Palakuru and Aquavella 2008, Am J Ophthalmol 145:795, 36 eyes), 0.6 mm in
  the lake (PROVISIONAL).

Read of the result (`corner-modellers-before-after.png`): the added bean, the lobe and the pocket's square pink patch
are gone and nothing in the corner has an edge. Still wrong: the caruncle now reads as a blush more than a body
(the union flattens a mound already cut to 1.1 mm by the pocket); the plica's leading edge shows as a faint arc on the
white; the upper lid's edge is toothed against the eyeball in the 4.5 mm close-up (the 0.15 mm grid); the tear ribbon
is two or three pixels at these sizes and hardly catches the window. Stopped after two passes for John's eye.

### Eyelashes and brows grown as hairs (`tools/solvers/face/eye_lashes.py`, same day, John: "proper hair gen proper curl")

Each hair is a rod with its follicle's own curvature, rooted on the accepted head's skin and drawn as a fibre of its
real width over the traced views (`eye_trace.py --face GEO --corner --lashes`; strands build in under 1 s, a view's
hairs draw in about 1 s, all cached).

**Why an arc, not a solve.** A lash's curl is made in the follicle (curved "in all individuals", the bulb's sheaths
thicker on the concave side: Thibaut 2010 via Aumond and Bitton 2018, J Optom 11:211). A hair of this width holds its
shape over about 45 mm, five times a lash's length, so gravity does not reshape it. The lash is its natural shape: a
circular arc fixed by the two angles lashes are measured by (Na 2006, Br J Dermatol 155:1170): lift-up (root against
the lid edge) and curl-up (root against tip).

| lashes | value | source |
|---|---|---|
| count | 125 upper, 78 lower | 90 to 160 and 75 to 80 (Aumond and Bitton 2018) |
| rows | 5 to 6 upper, 3 to 4 lower | same |
| longest upper | 8.9 mm | a third of the opening's 26.7 mm (Amador 2015); range 8 to 12 mm |
| longest lower | 6.5 mm | 6 to 8 mm (keratin.com review) |
| width | 61 um | Na 2006 via Wikipedia |
| none nasal of the puncta | 6.0 and 6.5 mm from the inner corner | Messiha 2017 |
| lift 25 and 10 deg, curl 75 and 35 deg, fan -20 to 38 deg, strip 1.0 and 0.7 mm, taper | PROVISIONAL | Na 2006 measures lift and curl but its values were not readable (paywall) |

Built: upper lashes 4.1 to 10.0 mm (median 7.1), lower 2.5 to 7.3 (median 5.3); upper tips rise 49 deg and stand
4.9 mm ahead of their roots.

**Brows.** The outline is the Face Creator's own painted brow (338 brow-coloured vertices of the guide head's paint),
posed onto this head (0.8 mm off its skin, median) and dropped onto the skin; 27 % of it lies outside the trace's grid
(the tail past x -26 and the top past y 26). Direction by place (Thai J Surg 25(2), "Anatomical Restoration Surgery of
the Eyebrow in Asian"): the first 5 mm point up, then turn up and out; in the body the upper hairs run down and out and
the lower hairs up and out, meeting along a line; the tail's hairs run along it; hairs leave the skin at an acute
angle. Count (420), angles, lift (16 deg), lengths and widths are PROVISIONAL: no measured values read.

Read of the first sheet (`lashes-brows.png`): the lashes' curl reads right from the side and three-quarter; a few
outer upper lashes cross over the white at the outer corner. The brow's head hairs stand as separate spikes and the
brow is thin against a real one. Not done: the hairs' shadow on the eye and lid, their image in the cornea, the
creator's port (its lashes today are `apply-lash-strands.py`, with a guessed curl).

**Rejected (John, same day): "This is worse than our old shaders", "Read the old eye brow work", "keep it".** The brow
generator is removed. The brow is PR 132's (`docs/faces/brow-study.md`, `brow-solver-params.md`): placed on the
orbital margin (Kashkouli 2017), 638 strands at 5.3 / 8.7 / 7.1 mm, a 12 deg exit, the field read from the photo as two
smooth tables, drawn by the creator's strand shader. This file's brow redid all of that from a painted outline with
guessed angles and a flat line draw. Lesson: search the open pull requests for the part before building it. The lash
draft has the same fault in its drawing: flat lines against the creator's Kajiya-Kay and Marschner strand shader with
the lashes' own shadow (`apply-lash-shading.py`, shelved in PR 132 until the eye's anatomy was fixed). What the lash
draft adds is geometry only: roots on the accepted head's lid edge and no lashes nasal of the puncta.

## 6. Next rounds


1. The corners rounded and the caruncle built; the lashes across the catchlight.
2. The tear meniscus as a concave fillet on both margins and the tear lake at the caruncle, from the measured numbers.
3. The limbus groove under a smooth film, and the bumpy conjunctiva under it (a broken highlight on the white).
4. Caruncle and plica as their own material.
5. Then the creator: a clear cornea shell over a recessed iris, with the refraction done in the shader, the caustic
   baked from this tool, and the coat set to 1.336.
