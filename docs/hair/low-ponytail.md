# A low ponytail from the standard hair, in Blender

John, 2026-12-13: "begin a thread on pulling back hair and how to do it on blender, use the standard hair as the base",
then "begin with a simple low ponytail". This is the method, written so it repeats. It starts from the accepted
standard profile (`docs/hair/standard-profile.md` section 6) and changes only where the hair goes. Every guide keeps its
root, its exit angle and its length.

## How a stylist does it, and the stage that does each step

| Step (stylist) | Rule and source | Here |
| --- | --- | --- |
| Place the tie | A low ponytail is secured "at the very nape of the neck" (Patrick Wilson, SheerLuxe, "How to create a sleek, low ponytail"). The nape is "the area at the back of the neck below the occipital bone" (Milady reference points, as open-exam-prep's cosmetology guides quote them) | `low_pony.py` stage `tie`: the back midline profile is measured on the head. The band's lowest point sits on the nape hairline (the lowest midline root), so no nape hair is left below the band |
| Size of the band | Bundle radius from packing r = sqrt(N a / (pi phi)). Packing is 0.5 in a tight band (`tie_funnel.py`). Goldstein, Warren & Ball 2012 give 0.95 at a hard clamp, and the Warden photo's loose tie read 0.2 | stage `tie`: N = 90,826 hairs (the standard groom), 80 um shaft, giving r = 17 mm |
| Brush each section back with tension | Patrick Wilson: "keep tension with the brush and your hands" while securing, or the base goes baggy. Under tension a hair lies on the shortest way over the head to where it is held | stage `paths`: each guide follows a great arc from its root to the band (the ponytail recipe's funnel, step 3). Arcs to one point never cross and never turn back |
| Brushed straight back from the hairline | The front hair leaves the hairline square to it | the arcs are drawn round a pole at the front hairline's own centre (a circle fitted to the front-most roots). The pole lands on the nose tip. The band is the pole's antipode, so the arcs fan back like meridians |
| Over the ear | The side hair passes over the top of the ear and back onto the head behind it | a line that would enter the ear is moved out from the skull centre until it clears the ear by 4 mm. The lift is smoothed over 12 mm and cleared again (`standard_profile.over_ear`'s method) |
| Layers | A hair grows out under the hair already brushed over its root, so hair from further away lies on top | height = the hair at that point that has travelled less, by area / packing (recipe step 6). Packing rises from 0.165 (loose, groom.py) to the band's 0.5 over the last 60 mm. The root rises on the standard natural curve h = T(1-(1-s/L)^2), L = 2T/tan(exit). Pulled-back hair is brushed flat, "off base" (Zoltan, eHair College lesson 5), so it has no styled lift |
| Into the band | (ponytail recipe, step 7) | the scalp line stops 34 mm outside the band's radius. From there a cubic runs into the band, matched in place and direction. Outer hair (from further away) sits at the band's edge and inner hair nearer its centre, each keeping its bearing round the tie |
| The tail | It hangs from the band | the rest of each hair's length runs straight down the bundle's axis, and Blender hangs it |

## Running it

```
A=/mnt/project-files/hair-rebuild/standard-profile/blender-head
python3 tools/hair/low_pony.py $A/head-blender.json.gz $A/accepted/settled.npz $A/accepted/groom.npz OUT --quick
python3 tools/hair/blender_settle.py OUT/pony-lines.npz HEADMESH BODY OUT/settle --hold-len
python3 tools/hair/low_pony.py sections $A/head-blender.json.gz OUT/settle/settled.npz OUT/settle
python3 tools/hair/low_pony.py groom OUT/settle/settled.npz $A/accepted/groom.npz OUT/groom
python3 tools/hair/render.py $A/head-blender.json.gz OUT/groom OUT/render --children 30000 --size 750 --edge-mm 2
```

HEADMESH and BODY are the ones the standard settle used: `hair-rebuild/curtain-bangs/headmesh.json.gz` and `body.npz`.

**In Blender** (`blender_settle.py --hold-len`): each strand is held as brushed, from its root to the band, over the
length that `low_pony.py` writes as `hold`. The tail is a new hair whose root is a tiny surface triangle at the band.
Blender's Hair Dynamics pins a root's position and its rotation (Pin Positions, Pin Rotation on the curve's first
point, at the Root Bendiness compliance), so the band clamps both the place and the direction. The skin, the ears and
the capped body are colliders. The settle is at rest by frame 80 (largest step 0.5 mm) and takes 4.7 min for 2,014
guides.

Why the head is held and not settled: Hair Dynamics has no hair-on-hair contact (standard profile retrospective). A
head settled between a pinned root and a pinned band would be pulled onto the skin and lose its layers. Holding the
brushed head and settling only the tail is the usual Blender split: groom the scalp, simulate what hangs.

Stages are cached on their own inputs (`stage_cache`): the tie (0 s), the paths (11 s), the settle (cached by
`blender_settle`'s own key). The render is the slow step (about 12 min at 30,000 children, 750 px).

## Rounds

| Round | Change | Result |
| --- | --- | --- |
| lines v1 | great arcs round the skull centre | the front hairline is antipodal to a nape tie, so its arcs went down over the face |
| lines v3 | geodesic streamlines on the skin mesh (Dijkstra) | the streamlines merged into trunks along ridges, and the stack piled 60 mm |
| lines v4 | arcs round a centre halfway between the glabella and the band | a clean fan, but every arc ended at one skin point, so the stack counted all 2,014 guides in one disc (a hump at the band) |
| v5 (round 1, settled and rendered) | scalp line stopped where the handover starts | reads as a low ponytail; 2,011 of 2,014 reach the band. Faults: a bare line on the front midline (the glabella pole, 51 mm below the hairline, fanned the front hair apart) and a shelf behind the ears (a 25 mm max-filtered lift kept the hair off the head) |
| v6 (round 2) | pole at the front hairline's centre; drape only as wide as the ear | see below |

## Kinds of pull (John, 2026-12-13: "research different pulls not a full comb over")

Round 1 was one kind: slicked straight back. A pull is five choices, each an option of `low_pony.py`:

| Choice | Options | Source |
| --- | --- | --- |
| Part | none (slicked back); centre (`--part centre`); side (not built) | "Part the hair in the middle and tuck the front sections behind the ears" (Aveda, low ponytail tutorial); "super sharp, middle-straight parting", tie at the nape (Jason Collier, Woman & Home) |
| Ear | over the ear's top; behind it (`--ear behind`) | Aveda, as above |
| Tension | tight (built); loose: tie loosely, tease the crown, "pull some hair loose from the elastic for volume" (not built) | Aveda; Skye Edwards (Woman & Home) |
| How much | all the hair (built); half-up: the top section only (not built) | Skye Edwards |
| Left out | none (built); face-framing pieces (not built; `front_locks.py` has the method) | Skye Edwards |

John's photo (`hair-rebuild/low-ponytail/ref/parted-low-pony.png`, gridded beside it; refmeasure is not in this
checkout, so it was read off a 50 px grid, DRAFT): centre part from the hairline to about the crown; strands 36 deg
below the horizontal on top and 62 deg above the ear (in the photo's 3/4 camera); the whole ear showing, the hair's
edge on the ear's rear rim; the tie's narrowest point about 0.2 head below the earlobe along the head's axis (61 mm
below our nape hairline, `--tie-drop-mm 61`); bundle 0.15 head wide at the tie and 0.37 head 0.25 head below it.

With a part, the lines are drawn in the fan's own coordinates (theta from the pole, beta the bearing round the
pole-band axis): hair by the part moves out round the head by 35 deg exp(-|beta| / 50 deg) over its first 60 mm (all
DRAFT), a map that keeps the order round the head, fading out behind the crown. A dropped tie hangs below the hairline:
the hair is still brushed to the nape and runs down to the tie from there.

Bug found on the way: v5 and v6 laid the arcs on the skin along rays from the skull centre, so the lines started 3.6 mm
(v5, round 1) and 11.8 mm (v6) off their roots, median. The lines are now laid along rays from the fan's own centre
and start at their roots (1.0 mm, the skin clearance).

## Hair round the ear, behind it (rounds on the parted lines)

| Try | Method | Result |
| --- | --- | --- |
| slide | each point inside the ear slid up and back over the skin, smoothed over 12 then 30 mm | every line in front of the ear met at one corner above it (a V) |
| lanes | the ponytail recipe's lanes: lines that met the ear sent through 12 mm of lanes over its top by root height | the same pinch, and lines from the other side went through the ear |
| flow (kept) | the comb near the ear as potential flow past a cylinder with circulation Gamma = -4 pi U a (Milne-Thomson, flow past a circular cylinder with circulation): both stagnation points at the ear's bottom, so all the hair goes over the top; the footprint scaled to the unit circle (affine: still no crossings); the disturbance faded over 0.8 ear radii | a smooth arch over the ear, no pinch, no crossing |

The diagnosis: the slide and the lanes moved lines one at a time, so nothing kept their spacing; a single flow field
does. A taut hair also bridges the nape's hollow: it leaves the head where a straight span to the band first clears the
skin (the lowered tie had left a corner where the scalp line met the drop).

## The hairline edge (John 2026-12-13: "why is the front bare")

The scalp field's transition zone (Wu 2025: about 2 cm behind the leading edge, 1-hair units) ramps the density up
over 20 mm: the first 7 mm hold 11.6 hairs/cm2 against about 149 elsewhere. The standard style hides it with hair falling
forward over it; pulled back, nothing covers it, and the hairline gauge (`hairline_gap.py`) found 22 + 23 bare cells
along the front (round 1: 18 + 20; the standard: 0). John chose a dense edge for pulled-back styles (decision card):
`--edge-mm 2` on `render.py` and `hairline_gap.py` (STYLE, flagged; default 20 mm, [W25]) narrows the ramp to 2 mm,
like the photo's crisp hairline. The gauge then reads 0 + 3 bare cells (left temple and by the left ear).

## Known, open

- **The tail is a thin rope the width of the band.** It needs volume: in real hair the tail swells below the band
  (the ponytail shape equation, Goldstein, Warren & Ball 2012, Pi0 0.85, R* from a photo). Blender's Hair Dynamics
  has no hair-on-hair contact, so a settled tail cannot swell by itself. Options: lay the envelope into the tail's
  rest shape before the settle (the recipe's free-fall step 8), or add contact.
- **No band object** is modelled yet. The hair dives into a 17 mm ring.
- **No reference photo of a low ponytail** was measured. The tie is placed by the stylists' rules on our own head.
  Measure a photo with refmeasure when John picks a look.

## The tail hung with the cheap rod solver (John 2026-12-13: "do it with our cheap solver ... for free hang first")

Blender's Hair Dynamics hung the tail as a 31 x 32 mm rod standing off the back: every tail strand leaves the band
parallel and Hair Dynamics has no hair-on-hair contact. `tools/hair/pony_hang.py` hangs it with `hang_rods.py`
instead: the head as drawn is a fixed fill, each tail is a rod pinned at the band, hung against the head, neck and back
(one signed field, inside by ray parity along y), and the hair's fill spreads the bundle below the tie (Goldstein,
Warren & Ball 2012). The rest fill is calibrated to the photo: the tail 0.37 head wide 0.25 head below the tie.

| fill_rest (every 8th strand) | width 55 mm below the band |
| --- | --- |
| 0.016 | 0.66 head |
| 0.05 | 0.41 head |
| 0.06 | 0.38 head (chosen) |
| 0.12 | 0.27 head |

Full run (2,014 guides, 4,000 passes, 9 min): 34 mm wide at the band, 69 at 25 mm, 84 at 55 mm, 93 at 100 mm, 107 at
150 mm; the tail lies on the neck and back, D-shaped in section (flat against the back). Largest last step 3.9 mm, 33
nodes in the skin, worst stretched segment 147 % (at the kink). Open: the bundle spreads evenly like a broom (no locks yet).

    python3 tools/hair/pony_hang.py OUT/pony-lines.npz HEADMESH BODY OUT/hang [--every 8]

### The joint at the band (John 2026-12-13: "solve the 3d joint properly that connects the 2 fields"): open

Measured on the first hang: below the band the hair turns 33 deg (median, 71 worst) in its first 2.5 mm and stands
30 mm off the axis by 20 mm down. Goldstein, Warren & Ball 2012 (arXiv 1204.0371): at a clamp R(0) = R_c and
R_s(0) = tan(theta_c), the outer fibres launching at about 17 deg; under about 2 cm elasticity and pressure balance;
a hair's bending length (A / lambda g)^(1/3) is about 5 cm.

| Try (every 8th strand) | Angle to the axis 2.5 mm below the band (median) |
| --- | --- |
| two nodes pinned on the axis (first hang) | 32 deg |
| soft hold to the launch line over 20 mm (`styled`) | 13 deg |
| the launch angle pinned at the band's lower edge | 24 deg |
| and the tie's own packing allowed (a negative fixed fill) | 30 deg |

Stopped after three tries. Cause, by a cantilever test: one hair clamped level in `hang_rods.solve`, nothing round
it, hangs 89 deg down at its first free segment. The solver's bending is a smoothing of each node toward the middle
of its neighbours (second order: a chain), not a rod's (fourth order), so a pinned direction is not carried into the
hair. `pony_hang.py` keeps the joint code (`joint`, `clamp_allowance`, `--soft`, `--no-allowance`) as EXPERIMENTAL
until the bending is a rod's.

### The joint solved with a rod's bending (John chose "Add rod bending to the tail hang")

`tools/solvers/hair/clamped_rods.py`: hang rods' rest state with an implicit fourth-order bending step at the hair's
own bending length (5 cm, Goldstein et al. 2012). Cantilever gauge, a level-clamped 200 mm hair: 6 deg at 2.5 mm, 45
at 20 mm (the chain: 89 at 2.5 mm). `pony_hang.py` lays the hair's run through the band (7.5 mm, turning to its launch
angle) and hangs the rod from the band's lower edge.

| Full run, 2,014 guides | chain (first hang) | rod |
| --- | --- | --- |
| sharpest turn in one 2.5 mm step at the band, median / worst | 33 / 71 deg | 9.5 / 21.6 deg (at the band's lower edge; 5 deg or less everywhere else) |
| tightest bend radius | 1.7 mm | 6.8 mm |
| width at the band, 55 mm, 150 mm below | 34, 84, 107 mm | 32, 81, 105 mm (0.147, 0.368, 0.481 head; photo 0.15 and 0.37) |
| in the skin, worst stretched segment | 33 nodes, 147 % (one segment at the kink; reported as 1.5 % at first, misread) | 0 nodes, 5 % |
| run time | 9 min | 12.5 min |

The rest fill recalibrated for the rod: 0.052 (0.06 gave 0.345 head at 55 mm). Clamped parallel instead
(`--launch-deg 0`), the outer quarter of the bundle launches at 21.5 deg (median) by itself, against Goldstein's
measured 17: the photo's tail flares faster than their tight switch. The turn that is left sits on one node at the
band's lower edge (12 deg clamped parallel, 9.5 with the 17 deg launch laid in): a rigid clamp's moment. Open: a soft
band (an elastic is not rigid), locks, the band object.

### The hump at the back corner (John 2026-12-13, circled on the 3/4 back view: "not tight enough")

Measured (height of the head's hair off the skull, p90, z 0.55 to 0.78): 6.7 mm on the midline, 14.0 mm at 30 deg of
bearing from the back (19.0 worst), 7.3 at 60 deg. Lines crossing z 0.68 per 15 deg of bearing: 323, 435, 270, 119,
94: the lines keep their own bearing, so the hair lies where the roots are thick, and the part moves the pile from the
midline to +-30 deg (no part: 14.8 mm on the midline). Not the ears (ears off: 14.6 mm).

| Round | Change (`--even`, `EVEN`) | p90 at 0 / 15 / 30 / 45 / 60 deg | worst |
| --- | --- | --- | --- |
| before | | 6.7 / 8.1 / 14.0 / 9.5 / 7.3 | 19.0 |
| 1 (kept) | behind the ears the lines move round the head, in order, toward an even spacing round the band (smoothstep along the way) | 6.4 / 6.1 / 9.4 / 10.1 / 7.9 | 14.1 |
| 2 (dropped) | the same, moved earlier (ease out) | 6.1 / 5.7 / 6.8 / 8.5 / 12.6 | 17.5: the pile jams at +-60 deg, where the ears leave no room |

Open: the packing of hair pulled under tension (PHI_LOOSE 0.165 is combed, loose hair) has no source yet; a denser
packing for a tight pull would lower the whole layer.

### Merging the head's flow into the tail's (John 2026-12-13: "how do we merge properly ... the beautiful curves implied by inner hair")

Gauge: `tools/hair/pony_joint_gauge.py LINES SETTLED OUT.png` (turning per step and the angle to the axis along every
strand, from 80 mm above the band to 60 mm below; order across the band). On the rod hang of the evened lines:
the head closes on the axis from -31 deg to 0 over 80 mm at 1 to 3 deg a step; the tail opens to +16 deg (median)
inside 8 mm, 9.5 deg of it on one node, then runs straight. Two curves with a corner between them.

`pony_hang.py --merge`: the tail's first 25 mm is laid as the continuation of the head's turning (the same sense, the
rate falling in a line to zero) from the hair's direction in the band to the direction the hung tail itself took (its
mean over 20 to 40 mm below the band in the first hang), and the rod is hung again from the end of that curve.
Quick mode (every 8th guide): the angle runs as one S through the band; the median turning per step is 2.8 arriving,
5.0 at the band, falling to 1 by 20 mm, with 3.7 at the rod's first node (was 9.5). Tail width 55 mm below the band
unchanged within 3 %.

Still there: bearing round the axis shifts 17 deg (median; 33 p90) between 30 mm above and 30 mm below the band, and
the rank by distance from the axis correlates 0.52: a strand outside going in is only loosely outside coming out.
One head line by the ear kinks 71 deg at 50 mm above the band (the worst-case curve in the gauge).

Full merged run (2,014 guides, 11 min for the second rod solve; the first hang is cached): tail 0.225 / 0.346 / 0.432 /
0.487 head wide at 25 / 55 / 100 / 150 mm below the band (photo 0.37 at 55), 6 nodes in the skin, worst stretched
segment 24 %, tightest bend radius 3.7 mm (the quick run: 0 / 7 %, 6.3). The skin clearance cut the launch line of
117 strands (quick run: 15): the merge curve lies on the neck side of the band for them. Gauge unchanged: bearing shift
17.6 deg median, rank match 0.525, the 71 deg kink 50 mm above the band.

### Curves in the tail that follow the head's flow (John 2026-12-13: "give the pony tail slight curves that follow the implied flow lines", "of white": the head lines)

`tools/hair/pony_curves.py LINES SETTLED OUT [--gain G] [--smooth S]`: each tail strand carries on the swing round the
band's axis that its head line arrived with (bearing change over the same arc length before the band, 80 mm), by GAIN
times it, faded to nothing by 200 mm, as a rotation about the axis (distances from the axis and the order round it
are kept), then pushed off the neck and back and re-measured to its own segment lengths.

| Round | Change | Result |
| --- | --- | --- |
| 1 | each strand's own swing, gain 0.25 and 0.5 | strands cross (a head line's swing differs from its neighbour's by tens of degrees); 154 and 572 nodes in the skin, the back dented |
| 2 | the swing smoothed across the strands in order of their bearing at the band (8 % of the strands) | no crossings; gain 0.5: swing 3.6 median / 8.7 p90 deg, 115 nodes in the skin (worst 0.8 mm), gain 0.8: 330 nodes (worst 2.3 mm) |

Left: a dent at the top of the back edge of the tail (the rotation turns strands into the back and the push-out
bunches them there); the correct fix is the swing solved in the rod hang (a rest shape for `clamped_rods`), not applied after.

### Curly tail (John 2026-12-13: "make the hair curly so it can follow that field")

`clamped_rods.solve(rest=R)`: the bending relaxes toward the rest shape's curvature, (I + kappa K) X_new = X + kappa K R.
`pony_hang.py --curl SIZE` gives each tail a helical rest (radius 9 mm, pitch 45 mm at SIZE 1: type 3A, Behind the Chair's
classification, "large loose curls ... ringlet diameter ~chalk size" and 3B "marker-sized spirals", no numbers given: DRAFT),
the root left straight and the coil grown in over 20 to 60 mm, one phase per strand from its bearing at the band so
neighbours coil together. Quick run (every 8th guide): under gravity the coils open to waves; the tail is 0.37 head
wide at 55 mm (photo 0.37) and 0.55 at 100 mm, 0 nodes in the skin, tightest bend 3.8 mm, and the tail is shorter
(curly hair's shrinkage: the rest's path is 1.6 times its drop). Open: full run (two rod solves, about 25 minutes), a
tighter size, locks.

### The straight tail as one undulating curve (John 2026-12-13, two drawn lines as "the idea", not exact)

`tools/hair/pony_envelope.py LINES SETTLED OUT [--amp A] [--wave W]`: the tail's width is set to a single smooth
envelope in depth below the band (HH): 0.15 at the band, the photo's 0.37 by 0.25 HH, then an undulation about it
(amplitude 0.035, wavelength 0.5 HH, eased in over 0.15 HH) and an ease out over the last quarter (+0.06) for the
ends. Nodes move sideways about the bundle's centreline by the ratio of the envelope to the width the hang gave them
(so the order across the bundle is kept and nothing crosses), segment lengths kept, the head field untouched. The
hang alone kept opening (0.38 at 0.3 HH to 0.50 at 0.7 HH, never narrowing). The sketch's lines: 0.37 HH wide down the
neck, hooking out by 0.08 HH each side at the end; only the idea is used. DRAFT: amplitude, wavelength, the tip
flare; the envelope is shaped after the hang, not solved (no skin check yet: only x moves, the back's y is kept).

## Blender interpolation: does it flatten the field? (2026-12-13)

John: "get the settings right in Blender so you don't over interpolate our field, it turns into a flat sheet".
`tools/hair/pony_blender_interp.py` builds 20,000 hairs from the 2,014 shaped guides (`/tmp/lp/pm2`) with Blender 5.3's
Interpolate Curves and the bundled hair node groups; `pony_sheet_gauge.py` (tail section cuts: width, depth, depth/width,
grid fill) and `pony_curve_gauge.py` (each tail's sag off its chord and turning per 100 mm) compare them with the guides.

| setting | tail depth/width at z -0.15, -0.45, -0.60 | sag median | turning /100 mm |
|---|---|---|---|
| our guides | 0.76, 0.63, 0.47 | 10.0 mm | 70.7 deg |
| Max Neighbors 4, no groups | 0.76, 0.63, 0.47 | 9.8 | 67.8 |
| Max Neighbors 8, no groups | 0.76, 0.63, 0.47 | 9.8 | 67.2 |
| Max Neighbors 2, 12 lock groups | 0.76, 0.63, 0.47 | 9.9 | 68.2 |
| + clumps 12 mm 0.35, 4.5 mm 0.45 | 0.76, 0.63, 0.47 | 9.7 | 66.8 |
| + Hair Curves Noise 1.5 mm, scale 18 | 0.87, 0.79, 0.77 (width 92 to 120 mm at the top) | 9.2 | 59.8 |
| + Trim 25 mm | 0.76, 0.63, 0.48 | 7.0 | 51.0 |

With 2,014 guides, Interpolate does not flatten anything at any neighbour count: sections match the guides within
0.5 mm. Noise is what breaks the field (puffs the tail 30 mm and scatters it), and Trim's resample costs a quarter of
the curves. Settings for this groom: Max Neighbors 2 with lock group IDs (doc `blender-hair-tools.md`, b51), the two clump
levels, no noise on the tail, no Trim until it is tested at a smaller offset. The sheet look is in the field itself: the
tail is 80 mm deep at every height while the width grows to 170 mm (depth/width 0.47), because the contour envelope
scales the width only.

Noise sweep (John: "you need less noise for the tail"), tail width/depth in mm at z -0.15 and -0.60 (field 92/70, 170/80):
0.1 mm: 92/70, 170/80; 0.25 mm: 93/71, 170/83; 0.5 mm: 95/74, 166/91; 1.5 mm: 120/104, 186/144. Turning per 100 mm stays
67 deg up to 0.25 mm. Setting: Hair Curves Noise 0.25 mm, scale 18, on the tail (every section within 3 mm of the field).

## The hair tie (2026-12-13)

`tools/hair/pony_tie.py LINES SETTLED OUT`: a 4 mm elastic, 50.8 mm relaxed (MODANU 4 mm ties, "2inch diameter"), two
wraps on the hung hair's own band centre and axis (mean strand tangent at the band), helix radius = bundle radius
(98%, 15.9 mm) + 2 mm, pitch 4 mm, stretch 1.41. The elastic holds the hair: no hair past the cord's inner face over the
wraps (squeeze fades over 3 mm), and an EXPERIMENTAL 1.5 mm puff either side over 10 mm. Result on /tmp/lp/pm2: 0 hair
nodes inside the cord, 0.2 mm gap, hair moved 1.5 mm at most. The section cut found two faults upstream of the tie:
the bundle is hollow at the band (no hair within 8 to 10 mm of the axis) and flattened against the neck on one side.

## Lesson: a stale render sent as current (2026-12-13)

Asked for "the render on the mannequin", I sent round 1's render (the 31 mm rod tail, on `render.py`'s radius-table
mannequin) without comparing it to the current lines. Three misses: (1) no render was made for 13 rounds, so the
drawings and the last render drifted apart unnoticed; (2) the image was not checked against the latest line sheet
before sending; (3) the render setup was not taken from the threads that render this head (curtain bangs:
`blender/hair/curtain/build.py`, the Face Creator head and its mannequin). Now: `tools/hair/pony_render.py` renders on
that scene in about 20 s for a clay draft, so every accepted line change gets a draft render with the same cameras;
before any image is sent, its source round is checked against the current state and named in the message.

Noise by region (John 2026-12-13: "the band and tension look better on 0.25, the tail looks right on 0.5"): 0.25 mm on
the head and through the tie, easing (smoothstep) to 0.5 mm from 10 to 40 mm below the tie along its axis. Built by
blending the two Blender builds point by point (same roots, clumps and seeds; only the noise differs).

## In the Face Creator (accepted 2026-12-13)

Build the asset with `tools/hair/pony_creator_asset.py HAIR.npz TIE.npz GUIDES.npz CAP_ASSET.json OUT.json` (with
`BODY_SDF=` the hang's body SDF, `LIGHT_FLOOR=0.4`), then `apply-hair-fidelity.py ... ponytail=OUT.json --open
ponytail=strands`. Draw only the real hairs (`BLENDER_LIKE=1`, the default): the page's mid tier, coverage layer and cap
painted an inner layer over the real one and made the locks read as one mass. Retrospective:
`docs/clothing-solvers/creator-pony-render-retrospective.md`.

### The joint below the band (John 2026-12-13: "Pony tail joint is too long keep the same size as the band")

Section cuts about the tail's centre line (radius p50 / p90, mm): the band 12.7 / 15.8; 10 mm below 15.2 / 20.4, 20 mm
17.5 / 25.7, 40 mm 24.0 / 38.9. The outer hairs flared at the band's edge but the core stayed packed (p50 / p90 0.80 at
the band, 0.68 at 20 mm), a narrow column about 30 mm long under a 12 mm band. `tools/hair/pony_joint.py` spreads the
bundle as a whole from the band's lower edge (Goldstein, Warren & Ball 2012: even fibre density across a section): in
each 1 mm slice each point keeps its rank in the radius distribution and takes the band section's radius at that rank,
scaled to the slice's p90; the weight eases from 1 at the edge to 0 at 40 mm (EXPERIMENTAL), segment lengths restored,
wisps untouched. After: 10 mm 16.8 / 20.3, 20 mm 20.0 / 25.6 (p50 / p90 0.83 and 0.78), 40 mm unchanged.

    python3 tools/hair/pony_joint.py HAIR.npz TIE.npz OUT.npz [--edge-mm 6] [--merge-mm 40]

### The tie on the nape (John 2026-12-13: "shorten this", "should be seamless", "you only see tie", "nape of the neck", "match the line with the last inner hair")

Measured: with the tie 61 mm below the nape hairline (the first photo), the hair bridged the gap from the head to the
band as a column: the bundle stayed within 15 % of the band's width for 10 mm above the band (24 mm narrow run against
a 12 mm band). John's photos (`ref/seamless-low-pony.jpg`, `ref/nape-low-pony-profile.png`) show no hair between the
head and the tie: the band sits on the nape, and the hair lies on the head right into it. Rebuilt with the band's lower
edge on the nape hairline, where the lowest nape hair meets it lying on the skin (`low_pony.py --tie-drop-mm 0`; band
centre z 0.385 HH, was 0.117). Chain, all scratch under one folder:

    low_pony.py HEAD SETTLED GROOM L --part centre --even 1.0 --tie-drop-mm 0 --tail-mm 186
    pony_hang.py (merged rod hang) ; pony_envelope.py L SETTLED PE --mesh ; pony_tie.py L PE TIE
    pony_wisps.py TIE/settled.npz W2 --count 3 --cut-z -0.36 ; pony_wisps_mesh.py W2/settled.npz W2/wisps.npy W4
    pony_blender_interp.py W2/settled.npz L BL '{"nz0.25": {... "noise_mm": 0.25, "wisps": W2/wisps.npy}, "nz0.5": {...}}'
    pony_holdmix.py BL/nz0.25.npz BL/nz0.5.npz BL/mix.npz TIE/tie.npz
    FAN_MM=87,106,126 WISP_MESH=W4/settled.npz WISP_MASK=W2/wisps.npy HAIR=BL/mix.npz TIE=TIE/tie.npz OUT=BL/fan.npz pony_wisps_fan.py
    pony_joint.py BL/fan.npz TIE/tie.npz BL/joint.npz

The wisps meet the tail at the same heights as before (87, 106, 126 mm below the raised tie = the old 30, 50, 70 mm).
Tie section: the hair edge goes from the head's radius (30 mm) to the band's (16.3) in 3 mm at the band's top edge; below
it 16.4 / 19.3 / 24.8 mm (p90) at 6 / 10 / 20 mm. `pony_envelope.py` and `pony_wisps_mesh.py` now read the one
mannequin (`/mnt/project-files/mannequin/body.npz`, PR #123; `PONY_BODY` to change it); the hang's body SDF is still the
old one's.

### Guides-only page and the density test (2026-12-13)

`GUIDE_FRAC=0.25 pony_creator_asset.py ...`: the page stores each lock's guides (29 % of the hairs, farthest point
sampling) and the 150 wisp hairs in full, and rebuilds the other hairs in `hair-fidelity.js` (`expandInterp`) as a blend
of up to 3 guides of the same lock, roots exact. Child fit 0.63 mm median, 2.4 mm p90. The pony's share of the page:
19.9 MB to 6.1 MB. Shots against the every-hair page: 4 to 10 / 255 mean difference, a little paler. Putting back each
child's fine wiggle (0.22 mm rms) changed nothing (10.0 against 9.5 / 255) and was removed.

Regrown at real root density (42,082 hairs, about 160 / cm2, Lin & Sinclair 2020): saturation under the band 0.41 to
0.48, the hairline above the ear unchanged (0.29 to 0.30). John: "no difference, revert". The pony stays at 20,109.

## Roots that rise, and depth from the hair over them (2026-12-13)

John: "fix the problems with how you shade how roots rise. How do you give depth proper information so they don't look
flat". Measured first, on 400 front strands:
- The roots left the scalp at a median of 3.9 degrees (p10 −2, p90 10) and stood 0.13 mm off it 2 mm along.
- Measured anatomy: 10-20 degrees at the frontal hairline (Ramesh et al. mean 17.4), 10-15 at the frontotemporal
  angle, 5-10 at the temples, 30-45 mid-scalp.
- The depth bake was flat along each root: 0.91 at the root and 0.91 at 20 mm. Its probes started 2.5 mm out and it
  smoothed over 8 mm, against a layer 0.9-2.2 mm thick.

What changed:
1. `tools/hair/root_lift.py`: each root leaves the scalp at its region's angle, eased to mid-scalp over the 10 mm
   hairline transition zone. It lies over by `BEND_MM` 4 (EXPERIMENTAL). The hair past it is lifted by the rise of the
   roots under it, and segment lengths are kept. After the lift, front exit angles are 13.0 median (target 14.4) and
   heights off the scalp are 0.45 / 0.67 / 0.91 mm at 2 / 5 / 12 mm (were 0.13 / 0.28 / 0.58).
   `python3 tools/hair/root_lift.py joint.npz lift.npz --report rep.json`.
2. `hair_depth.shade_beer` (`PONY_DEPTH=beer` in pony_creator_asset.py): T = exp(−tau). Tau is hair length per volume
   × the real hair width, read in 0.75 mm spheres from the point outward and smoothed 2 mm along the strand. The front
   root shade is now 0.44 at the root, 0.49 at 2 mm and 0.53 at 10 mm (was 0.91 throughout). The older calibrated
   `shade()` stays the default for other styles.
Outputs: /mnt/project-files/hair-rebuild/low-ponytail/round19-root-lift/.

Tail depth (same day, John: "what depth information is missing here", "ribbons fall wrong in this view"):
- With pure opacity, the Beer bake left the tail at the 0.38 floor except its outer 10% (0.64).
- `shade_beer(a_f=0.75)` now keeps the dual-scattering forward share per hair crossed (Zinke et al. 2008; the page's
  `SC_AF`). From core to surface the tail rings read 0.38 / 0.55 / 0.72 / 0.88, and front roots 0.79 at the root to
  0.84 at 20 mm.
- Under the coverage renderer every strand faces the camera (`oitFlat` 0), since a hair is a round fibre. The flat
  ribbons turned edge-on in 3/4 and read as twisted bands.

## The crown whorl (John 2026-12-18: "the hair is saying it wants a crown whorl, you can see that cross")

Diagnosis: every hair ran on its meridian to the band and the growth field's whorl was ignored. With the centre part,
the part's fan fades out by root position (PART_FADE_Y), so neighbours in front of and behind the fade land on
different bearings and cross: 4,829 crossing pairs of hair within 60 mm of the whorl, against 1,573 with no part. The
crossing hair left the crown thin: the outer surface stood 2 to 3 mm over the skin across the crown (a bald spot).

Fix (`--whorl flow`): near the whorl the comb is the pull's flow past a source with a vortex on it (the Rankine
half-body with circulation, Milne-Thomson; a whorl is a source plus a vortex,
`docs/hair/root-patterns-and-guide-compression.md`). Streamlines of one field never cross. The hair rooted round the
whorl leaves it in a clockwise spiral (its own growth), and the hair brushed back from the front parts round it at a
saddle 3 mm in front of it: the cross becomes the saddle a whorl always has (Poincare-Hopf). WHORL_A_MM 3 and
WHORL_SWIRL_DEG 60 are EXPERIMENTAL; WHORL_FADE_MM 50 is DRAFT.

| | before | after |
| --- | --- | --- |
| crossing hair pairs within 60 mm of the whorl | 4,829 | 1,547 |
| root direction against growth, roots within 20 mm | 92 deg | 67 deg |
| outer surface across the crown, min within 40 mm | 2.4 mm | 4.4 mm (7 to 11 mm either side of the whorl's opening) |
| outer surface along the pull, min within 40 mm | 2.0 mm | 4.7 mm |

Renders: `tools/hair/crown_render.py` (back, back from 55 deg above, top; clay and full; sections), output in
`hair-rebuild/low-ponytail/whorl-w2/`. The lines are rendered as held: the head part is held as brushed in the
Blender settle, so the crown does not change there.

## The pull as a flow of hair (John 2026-12-18: "you can see the seam", "the tail has to obey the whorl", "rethink tail and pull location: how do you read where the tail wants to go, how do you make the pull follow the curves")

Diagnosis (upstream of the whorl): the pull was drawn, not carried. `arc_lines` puts each hair on a meridian of a fan
round a chosen pole, so moving a line moves no hair. The whorl's point source in w2 pushed lines aside and nothing
filled the space behind it: a source that carries no hair opens a Rankine half-body m / U = 2 pi a wide far
downstream, 19 mm at a = 3 mm, which is the seam. The band also took each hair by its root's bearing, whatever way it
arrived, so the tail could not carry the whorl's turn.

Where the tail wants to go (`tools/hair/tie_map.py`, 20 s): for ~400 candidate ties 10 mm apart on the back of the
head, the heat method (Crane, Weischedel and Wardetzky 2013) gives the geodesic pull from every root, and the score is
the hair-weighted turn (1 - cos)/2 between that pull and the root's growth. The turn rises with height (nape 0.33 to
0.40, jawline height about 0.55, crown 0.85 to 0.9): a low pony fights the growth least, as the stylists' jawline rule
says (from the chin, along the jaw, straight back behind the ears, the pony just above the occipital bone). The lowest
is at the nape 25 to 45 mm to the character's left (0.32 to 0.35), the current tie scores 0.387. The tie stays where
John placed it until he asks to move it.

How the pull follows the curves (`tools/hair/pull_field.py`, `low_pony.py --pull flow`): the pull is a flow of hair on
the skin, solved once.
1. Continuity: every root is a source of its own hair (density times area), the tie is the one sink, L Phi = rho -
   Q delta_tie on the skin's point-cloud Laplacian, flow -grad Phi. Hair is conserved, so the stack thickens evenly
   toward the tie and no wake opens. Flow lines of one field never cross.
2. The domain is the scalp. On the whole skin (round f1) the drain went under the ear, down the cheek and along the
   jaw (356 of 2,014 lines dipped to z 0.18). With the scalp only, the hairline is a wall that the side hair runs
   along to the tie, behind the ears.
3. The part is a barrier in the graph (Houdini Part Guides, MetaHuman parting lines) with a line of sources along it
   (PART_SHARE 0.12, EXPERIMENTAL).
4. The whorl is a vortex with its counter-vortex at the tie (zero net vorticity on the closed skin): its circulation
   reaches the band, and the band is filled by each line's arrival bearing, so the tail twists with it
   (TWIST_LEN_MM 45, DRAFT). It has no extra source (WHORL_A_MM 0): its own roots are sources already.
5. The ears are holes in the graph (EAR_TUCK_MM 4, DRAFT).

| round | crossings within 60 mm of the whorl | too short to reach the band | points inside the ear | tail twist |
| --- | --- | --- | --- | --- |
| before (fan, centre part) | 4,829 | 19 | 161 | 0 |
| w2 (fan + whorl source and vortex) | 1,547 | | | 0 |
| f1 (flow, whole skin) | 361 | 139 | 332 | 8.6 deg |
| f2 (flow, scalp only) | 443 | 9 | 224 | 13.6 deg |
| f3 (f2, no hairless source) | 422 | 9 | 224 | 15.5 deg |

Crown section cuts (`crown_render.py`, 20,000 children; minimum within 40 mm of the whorl):

| | before | w2 | f3 |
| --- | --- | --- | --- |
| child hair points in the cut across the pull | 37 | 23 (the seam) | 43 |
| child hair points in the cut along the pull | 25 | 22 | 34 |
| outer surface across, mm | 2.4 | 4.4 | 3.7 |

In w2 the count across the pull drops to 25 at the whorl against 100 to 150 beside it: the seam. In f3 it peaks at
the whorl and falls off smoothly. Still open after f3: the outer surface along the pull is lumpy near the whorl (5 to
11 mm in 5 mm steps), 224 line points still pass inside the ear's footprint, and roots within 20 mm of the whorl run
105 deg against their growth on average (the hair in front of a crown whorl grows forward and is brushed back over it;
a stylist blow-dries it against its growth first, Pure Spa Direct).

### The tail hung spectrally (John 2026-12-18: "solve tail hangs spectrally as well, you don't want to simulate every strand")

`tools/hair/tail_spectral.py`: 128 guide rods picked by pivoted QR on the first 128 modes of the band points' graph
(as the head study, `docs/hair/root-patterns-and-guide-compression.md`), hung alone (`pony_hang.py --guides`, each rod
carrying the hair of the strands it stands for), the rest filled by a least-squares fit on the same modes. On the flow
pull's tail against the full merged hang of all 2,014 strands:

| | full hang | 128 guides |
| --- | --- | --- |
| time | 27 min | 141 s + 1 s fill |
| width / depth at 55 mm | 60 / 76 mm | 66 / 72 mm |
| width / depth at 150 mm | 83 / 101 mm | 89 / 99 mm |

Per strand the two hangs differ by 13 mm mean (31 mm p95), and the hung guides themselves by 13.7 mm: a tangled tail's
strand places are not repeatable between hangs, so score a tail fill by its cuts, not by strand distance. The usual
3-nearest child blend scores the same as the band-limited fit (13.1 mm): across the band the tail is smooth.

Collider: hang with `/mnt/project-files/mannequin/body.npz`. `body-mesh.npz`'s neck reaches z 0.5 HH and fills the
nape: every launch line was cut for skin and the tail burst outward (rejection 739).

Declumped (John 2026-12-18, "declump", "move out of tail as well"): `pony_blender_interp.py` with `"use": [2]` (noise
only, no Clump Hair Curves) on both builds; the clump passes drew children into streaks along the flow's guides.

### Symmetry as a condition (John 2026-12-18: "use symmetry as a condition")

Measured: the head is mirror-symmetric (skin 1.1 mm median off its mirror, scalp mask 0.3 % different), and so is
every term of the continuity problem (rho, the tie on the midline, the part, the ears), so its exact solution is even
under x -> -x. The solved field was 7.5 deg off its mirror (median; 16 p90): discretisation error. `pull_field.SYMMETRY`
keeps the field's even part, (v(p) + M v(Mp)) / 2, the projection onto the symmetric solutions, and adds the whorl (the
head's one asymmetry) after it. Field: 7.5 -> 0.7 deg off its mirror (median; 16 -> 2.6 p90). Head lines against their
mirror partner's: 6.4 -> 4.2 mm (median; 12.7 -> 8.0 p90), the rest being the whorl's turn and the roots' own 2.3 mm.

Tail guides as mirror pairs (`tail_spectral.py select --mirror`): QR on the band's left half, each pick's mirror
partner added (123 guides, hung in 135 s). The mode fit is unstable on pairs (condition 1.6e13: some mode combinations
are unseen), so the fill is the 3-nearest blend, which scored the same as the mode fit on the full set (13.1 against
13.2 mm).

### A curved part into the whorl (John 2026-12-18: "how do we even out part for a whorled hair", "get a proper curve shape", "no zig zags")

Stylists (Schwarzkopf, "how to tame a hair whorl": the whorl decides where hair falls, a part against it falls back;
Makeup.com/Stenson: the part from a tail comb on the nose; Into The Gloss: set wet, dry into place; Healthline: weight
flattens a cowlick) translate to: the natural part is the growth field's dividing line, and a style part is held as a
line no hair crosses. Measured dividing line (growth's x turning across the midline): on the midline in front, 15 to 20
mm on the whorl's side from y 0.05 to 0.20; the whorl 14.9 mm off. `pull_field.PART_CURVE`: one smoothstep from the
midline at y -0.10 to the whorl's x at y 0.10, then straight into the whorl, where the part ends. Whorl side over other
side along the part: 0.71 to 1.75 (straight) -> 0.74 to 1.35 behind the bend; 0.32 just behind the whorl; crossings near
the whorl 374 -> 713 (both sides meet at the whorl). Tried first and dropped: the swirl's stream function zeroed on the
part (PART_EVEN, off): 0.24 to 5.5, a jet along the ramp.

The groove down the tail was the left/right guide groups (kept for the part) applied to the tail too: the tail build
now uses one group (`"groups": 0`) and `pony_holdmix.py` resamples a child whose point count differs between the builds
(527 of 90,826).

### Frame locks: declumped (EXPERIMENTAL constants)

Round f13 laid each lock as copies within 1.5 mm of one guide root, sharing one wave, so every lock rendered as a rope
(John 2026-12-18, "too clumped"). `pony_frame_locks.py hair` now seeds roots over the whole parted-off section at the
groom's own density (density times area, about 1,570 hairs), and each hair takes its start direction and length from
its 3 nearest guides.

The four numbers that shape the declumped lock were set by eye on one render and are **experimental, not defaults**:

| Constant | Value | Meaning |
| --- | --- | --- |
| `SPREAD_MM` | 70 | the wave's phase drifts one full turn over this much hairline |
| `PHASE_JIT` | 0.5 rad | each hair's own phase scatter |
| `AMP_RANGE` | 0.6 to 1.15 | each hair's wave radius as a share of `WAVE_R_MM` |
| `TAPER` | 0.30 | point-cut ends, up to 30% shorter |

Before they become defaults, ground them: trace the creator's own front locks from the same cameras (per-strand
wave phase, radius and end lengths), or take measured per-fibre curl spread (Journal of Cosmetic Science curl-radius
studies) and stylists' point-cutting depth.

### Thickness by width, not by strand count (Face Creator, 2026-12-18)

John: "you don't need to simulate a lot of strands to get the thickness exactly". The rule is stochastic simplification
(Cook, Halstead, Planck & Ryu, SIGGRAPH 2007; on Ratatouille it dropped 94% of the hairs): keep a random fraction u of
the hairs and scale each kept hair's area by 1/u, so the hair's total cross-section, and the light it blocks, stay the
same. Unreal's groom LOD does it by hand (Curve Decimation plus a Thickness Scale "for manually compensating the
reduction of curves"). For the finished groom (91,102 hairs): keep one hair in three everywhere, wisps included, so
one u holds for the whole groom (u = 0.333), draw them 1/u wider (`--hairs-per-strand` 0.571 / u = 1.70) and bake
depth and light as the full groom (`--bake-hairs` 1.143 / u = 3.41). 30,368 strands, built in 3 min; the full 91k
build did not finish in 10. Not done yet: the paper's contrast correction (fewer, wider strands show more strand-to-
strand tone variance; scale per-strand tone deviations by sqrt(u) if the page adds any).

## Stored compressed (John 2026-12-18: "store hair compressed from now")

A finished groom is kept as the generator's inputs, not its hairs. The low ponytail's 91,102 hairs (13.7 M points) are
the output of Blender's Interpolate Hair Curves on about 2,000 guides, so the stored form is 2.9 MB: the settled
guides (`graft`), the head lines (`lines`), the let-out wisps' guides and tie (`locks`, `tie`), quantised to 0.017 mm
(`tools/hair/groom_pack.py`). Spectral analysis of the finished groom backs this: a hair is about 16 numbers, and
about 2,000 guides rebuild all hairs to 2 mm even with a plain interpolation (`hair-rebuild/low-ponytail/groom-compressed/spectral/`, with its scripts).

    python3 tools/hair/groom_pack.py unpack PACK.npz DIR            # graft, lines, locks, tie
    PONY_NC=90826 python3 tools/hair/pony_blender_interp.py DIR/graft.npz DIR/lines.npz DIR/bl \
        '{"r25": {"nb": 4, "groups": 2, "clump": 1, "use": [2], "noise_mm": 0.25}, "r5": {"nb": 4, "groups": 0, "clump": 1, "use": [2], "noise_mm": 0.5}}'
    python3 tools/hair/pony_holdmix.py DIR/bl/r25.npz DIR/bl/r5.npz DIR/bl/mix.npz DIR/tie.npz
    python3 tools/hair/pony_joint.py DIR/bl/mix.npz DIR/tie.npz DIR/bl/joint.npz
    python3 tools/hair/pony_frame_locks.py hair HEAD.json.gz DIR/locks.npz DIR/bl/joint.npz DIR/groom.npz --section back

Checked 2026-12-18: the rebuild (2 min 39 s) gives the same 91,102 hairs, roots within 0.005 mm of the original,
sampled curves within 0.014 mm median (0.054 mm at the 95th percentile) and lengths within 0.01 mm. Keep the pack
beside a MANIFEST.md naming the repo commit (the Blender settings and the wisp section are code and flags).
Keep the guides, not the hairs, for every groom from now; keep a full groom only while it is being judged.
