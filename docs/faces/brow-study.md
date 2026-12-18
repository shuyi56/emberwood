# Brows on the orbital bone (and the eyeshadow study)

Thread "Study proper eyeshadow shading placement", 2026-12-14. John: "Brow is the main problem", "Get the proper
locations and anchors correct I want the beautiful plane breaks as brows trace the eye ridge", "Model the orbital bone
and how does that deform the brow". He said the eyeshadow was good, so it is unchanged; its gauge stays for later use.

## What was wrong (measured, not guessed)

`brow_shots.cjs` and `brow_bone.py` on the Warden, before the change:

| measure | before | source / target |
|---|---|---|
| brow hairs, face's left | 965 | |
| hair length, median head / body / tail | 2.1 / 2.7 / 3.0 mm | 5 / 8 / 6.5 mm (growth, below) |
| hair height off the skin, max | 0.28 mm, every hair the same | flush (PMC8719974) |
| brow's lower edge over the orbital margin, x 20 to 41 mm | 5.1 to 9.1 mm | 0.5 to 1 at the head, about 3 at the apex (Kashkouli 2017) |
| the skin's crest over the ridge inside the brow | only at x 14 to 17 | the brow straddles it (John's plane break) |
| turn of the skin's facing across the brow band (up-down) | 1 to 15 deg | |
| tail end against the head's lowest point | -0.33 mm | +1 to 2 mm (Kashkouli 2017) |

The cause was upstream of the brow: the page's brow table (`BROWT`, used because the faces have `sculpt: 1`) was solved
for the earlier sculpt head (`retopo.py brow_table`, "0.75 mm over the rim at the head, 3 mm at the apex"). The head
under every face is now the Blender head built on the measured skull, and on it the same table left the whole brow on
the forehead's up-facing plane above the ridge. With no change in the surface's facing under it, the brow could only
read flat, whatever the hairs did.

## The bone model

- The skull: `blender/face/skull_sdf.py` (the mean of Howells' 153 European women, `skull_landmarks.py`).
- The head on it: `blender/face/guide_face.py` warps the guide head (vertex for vertex the creator's skin) onto the skull
  through tissue-depth pegs (De Greef et al. 2006). `brow_bone.py` sets the page's head on that guide with one
  similarity (Umeyama 1991): 25.54 mm a model unit, residual median 0.32 mm, p95 3.0 mm.
- The orbital margin is traced radially: rays from the pupil, 150 deg (medial, up) round to 5 deg (lateral); along each
  the bone climbs the orbit's wall and turns over its edge, and the margin is the sharpest convex turn within 6 mm past
  the steepest climb. A column scan cannot see the margin where it wraps down the lateral wall; the rays meet it square.
- Measured: the superior margin runs level at y 37 to 37.8 mm from x 26 to 36, falls to 36.3 at 40 and wraps down the
  lateral wall past 43. The bone's most forward point (the ridge) is 1.5 to 2 mm above the margin, the skin's crest 3 to
  3.5 mm above it. Tissue over the ridge 5.5 to 6 mm (De Greef: supraorbital 5.4 +- 1.0). The ridge turns from the
  front plane to the temple at x 46 to 48 (frontomalare 47.4).

## The anchors (Kashkouli et al. 2017, J Curr Ophthalmol 29(3):154-168, PMC5587258, women)

- The brow 0.5 to 1 mm above the orbital rim; the apex about 3 mm above it, between the lateral limbus and the lateral
  canthus, at the junction of the middle and lateral thirds.
- The head begins at the supraorbital rim, on the vertical through the alar base. The tail ends on the line from the
  alar base through the lateral canthus, 1 to 2 mm above the head's lowest point.
- Iris 11.7 mm across (Rufer et al. 2005) for the lateral limbus.

`tools/solvers/face/brow_place.py` turns these into the brow's lower edge on this bone: 0.75 mm over the margin at the
head, rising on a quarter sine to the apex at x 42 mm (2/3 of the way from the limbus at 36.5 to the canthus at 44.2),
then falling on a quarter cosine to a tail end 1.5 mm over the head. The margin is held level past x 20 and x 40: past
them the traced margin turns down the nose's side and down the lateral wall, and the brow follows neither. Each table
node moves by the change its lower edge needs, carried into the page's own (ub, dz) through the brow frame's grid on
the skin (`brow_shots.cjs` dumps it); the change is faired over 1.5 nodes. Two passes (the second corrects the first's
measured miss).

Conflict, flagged: this rim falls 1.5 mm from mid-pupil to the apex, so rim + 3 at the apex would put the peak at
mid-pupil. The apex is held 0.5 mm above the highest point medial to it instead: 4.1 mm over the rim there, not 3.
Second conflict: Evans, Shaheen, Clark and Shriver 2021 (Plast Reconstr Surg Glob Open; lid norms, women MRD1 3.3, TPS 3.9, TPS:BFS 0.31) put the brow's lower
edge about 19.8 mm over the pupil; the rim rule puts it about 17 mm over it on this head. The bone rule was followed,
because it is what makes the brow trace the ridge; if the eyes read crowded, the eye's seat in the orbit is the place
to look, not the brow.

## The hairs

- Length: a brow hair's anagen is 2 to 3 months (Nguyen, Hu and Tosti 2022, PMC9870835) at about 0.15 mm a day, so
  grown-out hairs reach 8 to 14 mm; an ungroomed brow shows about 5 mm at the head, 8 in the body and 6.5 at the tail
  (as `brow_locks.py`; PMC5561712, Gupta et al. 2017: the head's hairs in a 5 to 7 mm zone). Per-region factors carry
  the page's lengths there (`BROW_REAL`).
- Lie: "eyebrows placed at the slightest elevated angle grow out like canopies and look unacceptable" (PMC8719974);
  "almost as flat as possible" (PMC5561712). Each strand leaves the skin at 8 deg and bends back to it on one circular
  arc over its own length (EXPERIMENTAL: no source gives a number).
- Direction is the page's own (head upright, herringbone body, tail out), which already matched PMC5561712, with two
  changes after John's "Fix the line in the middle" (a dark line along the brow's middle). Measured: hair cover across
  the brow peaked 2 to 4 times its edges at the rows' meeting line, and every tip ended at 0.4 to 0.6 of the brow's
  height. (1) Each hair keeps its root's row (rows as locks, as `brow_locks.py`): the field had turned hairs crossing
  the meeting line into it. That alone did not move the tips, and neither did curling the hairs along the brow (tried,
  dropped). (2) The cause was the length against the width: the row angles (+24 / -16 deg off the brow's line) were set
  for 2.7 mm hairs that cross 1.0 and 0.6 mm of a 6.8 mm brow; at 8.7 mm they cross 2.5 and 1.9 mm and all end on the
  middle. A real body is about 1.3 cm high and takes those angles; this brow (the creator's width, kept) is half that.
  So the angles are scaled to keep the page's measured travel: sin a' = sin a x 2.7 / 8 (`BROW_REAL.row`). Cover is
  flat again (peak to plateau about 1.1 to 1.3, as before the lengths changed).
- Count: EXPERIMENTAL 0.65 of the page's (about 640 a brow). At the old count the longer hairs covered the brow three
  times over and the body read as one dark band. No source found gives a native brow's hairs per cm2.

## After (the Warden, same camera)

| measure | after |
|---|---|
| hair length, median head / body / tail | 5.3 / 8.7 / 7.1 mm |
| height off the skin, median / max | 0.24 to 0.36 / 0.49 mm |
| lower edge over the margin, x 20 to 41 | 1.5 to 4.6 mm (head 1.1) |
| the skin's crest inside the brow | x 14 to 41 |
| turn of the skin's facing across the brow band | 30 to 70 deg (from -40 under the ridge to +20 to +40 on the forehead) |
| tail end over the head's lowest point | +1.9 mm |
| peak of the centre line / upper edge | 35.5 / 34.5 mm (band 36.5 to 44.2: 1 mm short) |

Uncovered by the move: the ridge's lit top plane above the brow, which the old brow hid. It is light on geometry, not
paint (a render with the brow removed shows it), and it is the plane break itself.

## Running it

```bash
node tools/gauges/face/brow_shots.cjs PAGE OUT Warden          # shots, brow_geo (hairs, frame grid), head dump
BROW_FRAME=OLD/current-frame.json node tools/gauges/face/brow_shots.cjs PAGE NEW Warden    # same camera as OLD
python3 blender/face/skull_sdf.py SKULL ; python3 blender/face/guide_face.py SKULL GUIDE   # once
python3 tools/gauges/face/face_flow.py model ...  (the wing landmarks, FLOW_JSON)
python3 tools/gauges/face/brow_bone.py OUT current SKULL GUIDE FLOW_JSON bone              # sheet + json
python3 tools/solvers/face/brow_place.py bone.json OUT/current-brow_geo.json PAGE tools/face-creator/blender-head/brow_bone.json
python3 tools/face-creator/apply-brow-bone.py tools/face-creator/face-creator.html
```

Stage times: page load and four shots about 75 s (the page's own paint cache keeps repeat views cheap); `brow_bone.py`
3 s; `brow_place.py` under 1 s; the skull 26 s and the guide head once (cached on disk by their own scripts).
`brow_shots.cjs` skips a variant whose shots are newer than the page.

## The eyeshadow gauge (kept, unchanged look)

`eyeshadow_dump.cjs` and `eyeshadow_ramp.py` measure the lid wash per column (lash, crease, brow-bone turn, brow edge):
TPS, BFS, strength, reach, feather, steps, lid against crease, ΔLab and chroma. On the Warden: a plateau from the lash to
0.5 BFS that drops from 50 to 10 % in 0.15 BFS, lid as dark as the crease, chroma 22 down to 15 (an alpha lerp greys the
skin), TPS 4.7 to 5.3, BFS 13.6 to 14.5. Placement references: Temptalia's eye diagram, e.l.f. and Charlotte Tilbury
guides; a pigment layer would be Kubelka-Munk (Pang et al. 2025, arXiv 2507.07333). Not applied: John said it is good.

## Lessons

- A table solved for one head is a measurement of that head. When the head under the faces changed, every table solved
  on the old one (the brow's here) went stale silently. Re-run the solver on the new head, do not carry the numbers.
- "Flat" was a placement fault before it was a hair fault: no hair model reads as volume on a surface that does not
  turn under it. Cut sections through bone, skin and hair first.
- A row angle is set for a hair length and a brow width: change the length and the rows' tips move. Check the cover
  profile across the brow (where the tips end) after any change to length, width or angle.
- Measure the anchor rules against the bone they assume: Kashkouli's "3 mm at the apex" assumes a level rim.

## Lashes and lids, SHELVED (John 2026-12-14: "shelve all the eye changes for now until the anatomy is fixed for eyes"; the scripts stay, out of build_page.sh) (John 2026-12-14: "Proper fixes now to eyelash shading as well", "Eye lids also need the gradient and gloss and roughness")

What made them before:

| | where it came from |
|---|---|
| lash shading | the strand shader (`apply-strands.py`): Kajiya-Kay with Marschner's R and TRT lobes, a root shade; **no shadow cast or received** (the strand mesh had castShadow off and its ShaderMaterial no shadow lookup) |
| lid value gradient | the eyeshadow wash (`washAt`; socket-aware through `apply-blush-normal.py`; Warden `#6a4a70`, strength 0.75, smoke 0.8, lower 0.35) and the light on the carved socket (`socketCarve`, `sockets` 1.35; shadow map, `apply-light-bake.py`, `apply-shadow-tone.py`). `apply-cavity-shade.py` has `CAV_SHADE` 0 |
| lid roughness | the one face roughness map, `0.56 - 0.18 gloss oil - 0.16 highlight` (Warden oil 0: the lids at 0.56 like the cheeks); only the waterline set apart (0.18) |
| lid gloss | the one skin material: specularIntensity 0.55, ior 1.4, sheen 0.35 / 0.55; nothing for the lids |

Changes:

- `apply-lash-shading.py`: the lashes cast the key light's shadow by their coverage (the ribbon widened to one shadow
  texel, each fragment kept with probability vCov: stochastic transparency, Enderton et al. 2010; opacity shadow maps,
  Kim and Neumann 2001), and the strand shader reads the key's shadow map (deep shadow maps, Lokovic and Veach 2000),
  offset 2 texels toward the light. With this light (33 deg above the horizon, from the front left) the lashes' shadow
  falls on the lid skin above the lash line, not on the eye, as the geometry gives. Brows cast none.
- `apply-lid-finish.py`: the mobile lid takes 0.65 of the crease's wash (EXPERIMENTAL; the guides say medium lid,
  darker crease), and roughness 0.48 (Beckmann m 0.23, the low end of Weyrich et al. 2006, for the open lid's stretched
  skin; the crease keeps 0.56).

Measured (`eyeshadow_ramp.py`, Warden): lid against crease 0.82 to 0.67 mid-lid, 0.94 to 0.79 mid-outer. TPS:BFS is
now 0.51 mid-lid (BFS 9.3 mm), against Evans's 0.31: the lowered brow (above) shortened the fold-to-brow span, the
conflict already flagged there.

Open: the outer lashes' white R highlight still covers most of their length (neutral 95 to 115 grey, front view). It
is the key's own reflection (it stays with fill and rim off, and these lashes are in the key's light); the lobe's
strength (0.12, no Fresnel term) is the next thing to check against Marschner's R.

## Lid folds and the wet under-eye, SHELVED with the lashes and lids above (John 2026-12-14: "Remove the lashes for now and improve the edge shading so the folds and creases read as 3d read how shaders do it")

Lashes off (`apply-lashes-off.py`, `LASHES_OFF`; the liner and margin coordinates stay). Then `apply-lid-folds.py`.

Measured on John's photo and our front render, a vertical line 0.95 iris radii (r) out from the pupil
(the photo is in the shared folder, `brow-study/ref/eye-photo.jpg`):

| | photo | before | after |
|---|---|---|---|
| crease height | -1.8 r | -1.88 r | -1.78 r |
| crease value against the lid under it | 0.31 | 0.70 | 0.41 |
| crease width (FWHM) | 0.15 r | 0.22 r | 0.12 r |
| lit roll just under it, against the lid | 1.1 to 1.3x | 1.03x | 1.20x |

What was wrong: the mesh already has the fold (going up from the wet line the lid plate faces forward, up normal
about -0.2, then the fold's underside faces down, about -0.8, 3 mm over the margin), but nothing in the shading made
that corner read: no normal detail below the mesh's resolution (the bump is off, `texture` 0), no occlusion in it.

How shaders do it, and what the page now does (a full-resolution map `lidDet` beside the face, painted and cached
with it, plus a step in the skin shader):

- **Where**: the head is baked into the eye's box at full texture resolution (`lidBake`: position and normal per
  pixel). The crease is the steepest fall of the up normal 0.8 to 5 mm over the mesh's wet line (`orbitMarginZ`),
  followed outward from mid-lid within 0.5 mm a column and faded over 2 mm where the corner gives out.
- **Normals**: a height map turned into a per-pixel normal (Mikkelsen 2010, surface gradient in world units): a groove
  0.45 mm deep with a steep upper wall (0.35 mm, the fold coming over) and a gentle lower one (0.9 mm, the plate rolling
  out), so the key darkens the fold's side and lifts a lit roll on the plate. EXPERIMENTAL depth and walls, set
  against the photo's ratios.
- **Occlusion**: 0.7 at the corner, Gaussian 0.54 mm (FWHM 0.9 mm, the photo's band). Indirect diffuse times the
  visibility; indirect specular times Lagarde and de Rousiers 2014's specular occlusion; every direct light times Chan
  2018's micro-shadow, clamp(N.L / sqrt(1 - V), 0, 1) squared (Call of Duty WWII, as in Filament).
- **Under-eye** (the thin infraorbital skin, glossy in the photo): roughness 0.48 from 0.3 to about 7 mm under the
  lower wet line (the mobile lid's Weyrich value), with microrelief beads (0.7 mm cells, 0.22 mm radius, 0.035 mm high,
  roughness pulled 0.85 of the way to 0.05; inside Leveque's 0.2 to 1 mm plateaus, EXPERIMENTAL sizes).
- **Tear meniscus**: roughness 0.05 (water) on the lower margin strip from 0.8 to 0.9 of the way to the wet line
  (`vMarg`, about the last 0.2 to 0.4 mm: Mainstone 1996, 0.24 mm; Shen 2009, about 0.3 mm).

Open: the meniscus highlight does not show from the front. The strip's wet edge sits behind the eyeball, and a normal
sweep from the shelf to the globe only lit a pink sliver at the outer corner (rejection 732). The real meniscus is a
fillet of water on the globe's side of the contact line, so it belongs in the eye's own shader as a thin ring where
the lower lid meets the globe. The under-eye sheen reads only as small specks: the page's key is one directional
light, and the photo's broad wet sheen comes from a large soft source.

Lessons (the crease took four placements, rejection 731): the face's painted lid frame (`washAt`'s `lidTop`) sits
about 3.6 mm under the mesh's real lids on this head, so anything that must sit on the mesh is found on the mesh
(baked into texture space) and measured from `orbitMarginZ`. The 1.5 mm normals smear the 2 to 3 mm plate into the
margin and the fold. Check a derivative's sign on a known column before trusting a search.

## The field on the ridge (John 2026-12-14: "make the brow line follow the ridges ... lines over the lines and twisting on that brow ridge", "solve the field of how the ridge deforms the eyebrows get that beautiful planebreak")

Measured first (repeat correction): hair direction against the brow's line, front view, ten stations from head to
tail. The photo is read with a structure tensor on the image (`orient.py` method: angle along the hairs, weighted by
coherence, above and below the brow's middle line); ours from the strand mesh (`brow_geo.json`, root to tip).

| station | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| photo upper rows | 41 | 24 | 2 | 0 | -4 | -5 | -2 | 1 | 7 | -54 |
| photo lower rows | 41 | 3 | 5 | 1 | 3 | 2 | 6 | 19 | 14 | -19 |
| before, upper | 32 | 3 | -12 | -19 | -26 | -32 | -44 | -49 | -52 | -53 |
| before, lower | 35 | 11 | 4 | -2 | -5 | -14 | -36 | -40 | -47 | -49 |
| after, upper | 32 | 8 | -6 | -11 | -10 | -7 | -8 | -7 | -5 | -4 |
| after, lower | 35 | 14 | 8 | 4 | 5 | 8 | 0 | 3 | -1 | 2 |

Cause (3D, not tuning): the field (`flow`, drawn in the front view) was right, but `growBrowStrands` carried each step
onto the skin by dropping it onto the tangent plane. Where the ridge turns back toward the temple that drop loses the
sideways part and keeps the downward part, so the lateral half's hairs turned 26 to 53 degrees down across the brow.
`apply-brow-ridge.py` carries each step along the one tangent direction whose front view is the field's direction,
for the hair's length along the skin: the hairs follow the ridge back into the temple and bend over the crest with the
skin. The rows now cross by 15 degrees through the body (photo 1 to 18).

Still apart from the photo: the head's hairs stand at 32 to 35 degrees (photo 41), and the photo's tail closes in at
its last tenth (upper rows -54, lower -19), where ours runs out flat.
