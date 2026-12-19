# Render request pitfalls

What has gone wrong with render requests in this project, and how each one is fixed. The reviewer
(`review.py check`) reads this file on every request. An entry with a **Pattern** is matched
automatically against the lines a branch adds under `blender/` (and skipped for a file that matches its
**Unless**); the rest are listed in every review
for the reviewer to keep in mind while reading the diff.

Add an entry whenever a request is sent back or a render comes out wrong:

    python3 tools/render-review/review.py learn --title "..." --spot "..." --fix "..." [--pattern REGEX [--unless REGEX]] [--seen "..."]

Keep each entry to what was seen, how to spot it before rendering, and the fix. Refine an entry in
place when it turns out to be too broad; do not add a near copy.

## P001 The full sprite sheet requested by a thread

- **Seen:** John's rule since 2026-11-15. The sheet takes far longer than any quick job and blocks the queue.
- **Spot:** `sheet` in outputs; a character script (`blender/ranger/ranger.py`, `blender/rogue/rogue.py`) run as a view; `frames` or `--cells` covering 60 or more of the 80 cells.
- **Fix:** Ask for the cells that show the change (`0-7:2,4,6` is the usual set). The full sheet, `.blend` and world model run only as the scheduled task; send `{"branch": "...", "ready": true}` to be included.

## P002 A before render, or a faked one

- **Seen:** Requests #14, #18 and #26 rendered main as a "before"; #29 asked for a before by hiding the new lip paint on the branch.
- **Spot:** The commit is already on main; the note says before or baseline; a view hides or switches off exactly the layer the branch adds (`--hide`, `--set X=False`) only to imitate the old look. Hiding a layer to diagnose a problem in the new work is fine.
- **Fix:** Ask only for the after views. Compare with a cached render of main under `render-queue/results/` (the queue's refusal lists them).

## P003 A name used but never defined, or any crash during the build

- **Seen:** Request #5 died 45 s in with `NameError: name '_jaw_width' is not defined` after a merge dropped the helper that `head_front_y` still called. Main still carries that reference in a path that no longer runs, which is why it is ignored there.
- **Spot:** pyflakes "undefined name" that main does not have; a function moved between files (`ranger.py` to `base/female.py`) whose helpers stayed behind; a merge that takes one side's deletion and the other side's caller. The smoke run (`smoke.py`) builds the scene for real and settles it.
- **Fix:** Define the name or restore what the merge or move dropped. Run `python3 tools/render-review/smoke.py <script> <args> --out /tmp/x` before asking.

## P004 PNG output set while the scene is still on multilayer EXR

- **Seen:** Request #2 failed after 60 s: `enum "PNG" not found in ('OPEN_EXR_MULTILAYER')` in `face_views.py`. The build leaves the scene's output on the multilayer media type, where PNG is not a choice.
- **Spot:** A view script that sets `image_settings.file_format = 'PNG'` (or JPEG) after `build()` without setting `image_settings.media_type = 'IMAGE'` first.
- **Fix:** Before choosing the format add `if hasattr(sc.render.image_settings, 'media_type'): sc.render.image_settings.media_type = 'IMAGE'`.
- **Pattern:** `file_format\s*=\s*['"](PNG|JPEG|TIFF)['"]`
- **Unless:** `media_type`

## P005 A function defined twice after a clean merge

- **Seen:** Main has two `_srgb_lin` in `blender/ranger/ranger.py` since the skin merge (#10). Git merged both sides without a conflict; Python uses the second for every caller.
- **Spot:** The same top-level `def` or `class` name twice in one file with different bodies, after merging main. Both sides added a helper with the same name, or one side moved a function the other edited.
- **Fix:** Keep one definition. If both are needed, rename one and update its callers. A duplicate that main already has is main's to fix, not the branch's.

## P006 The branch is not pushed, or conflicts with main

- **Seen:** Requests #22, #35 and #36 were held: main had gained merges that edit `ranger.py` where the branch had moved code into `base/female.py`.
- **Spot:** The branch or commit is missing on origin; `git merge-tree` of main and the commit reports conflicts in code. A branch that moves code between files conflicts with every later edit of the old location.
- **Fix:** `git fetch origin main && git merge origin/main`, port main's edits to where the code now lives, push, and ask again.

## P007 Rendered files changed on a feature branch

- **Seen:** README rule: feature branches carry code only, so merges never conflict on binaries and nothing is re-rendered after a rebase.
- **Spot:** `blender/ranger/ranger-blender.png`, `blender/ranger/ranger.blend` or `public/models/ranger.glb` differ from main on the branch.
- **Fix:** `git checkout origin/main -- blender/ranger/ranger-blender.png blender/ranger/ranger.blend public/models/ranger.glb` and commit.

## P008 Asking for isolation

- **Seen:** A night of requests marked `mode: isolated` ran one at a time (2026-11-15).
- **Spot:** `"mode": "isolated"` in the request.
- **Fix:** Leave it out. It is ignored: branches are combined whenever their code does not overlap, and up to three quick jobs run side by side.

## P009 Hair that does not blend into the head

- **Seen:** Rogue rounds 5 to 12: a ledge at the hairline, temple locks standing off the cheek like blades with a slit of shadow under them, a ridge where hair shells meet, side locks reading as one thick strand. Each took a render round to find because the lit view hides them.
- **Spot:** The branch edits hair functions but asks for no clay view. In the code: a hair piece added without a joining shape where it meets the skull; a shell whose inner edge is not pulled flush to the skin; strands in one flat tone; a new piece's root starting outside the surface it grows from.
- **Fix:** Ask for `--head --clay` together with the lit view, so form and seam are judged in the same round. Give every added piece a joining shape, end edges flush with the skin, and group painted strands into locks with their own tone.

## P010 A view flag the script does not read

- **Seen:** View scripts parse `sys.argv` by hand (`opt('--size')`, `'--turn' in argv`). A misspelt or unsupported flag is ignored without a word, and the render shows the default instead of what was asked.
- **Spot:** A `--flag` in the view command that never appears as a string in the script at that commit; a view script path that is not in the commit (for example `blender/base/views.py` on a branch that predates the base figure).
- **Fix:** Use the flags the script reads (the review lists them), or add the flag to the script in the same commit.

## P011 Asking again for code that was already rendered or already failed

- **Seen:** Identical code is never rendered twice; a job that failed stays failed for that exact code.
- **Spot:** The job's key already has a folder under `render-queue/results/` (done, or `-failed`), or the same request is pending.
- **Fix:** Read the existing result or `render.log`. Push a new commit before asking again.

## P012 Shell characters in a view command

- **Seen:** The queue runs each view command through a shell exactly as written.
- **Spot:** `;`, `&`, `|`, `<`, `>`, `$`, backticks, a backslash or `..` in a view command, an absolute path, or an `--out` of its own.
- **Fix:** Give a script path relative to the repo root and plain arguments. Quotes around one argument are fine (`--hide 'Eyeshadow,Lashes'`).

## P013 Checking a change from the front only

- **Seen:** CLAUDE.md: one good front view proves nothing; most problems show up in the 3/4 and profile rows.
- **Spot:** `cells` or `--cells` with fewer than all 8 facing rows, for a change that alters the silhouette, hair, shoulders or clothing.
- **Fix:** Use rows `0-7` with a few columns (`0-7:2,4,6`, or `0-7:0,3,6` to include the idle).

## P014 A face check sent to the render queue

- **Seen:** John's rule since 2026-11-16: every figure face check goes through the face check API, not a render. Of the first 41 requests, 17 were face views of a face-only change (eyes, brows, lips, nose, jaw), each costing minutes of render time.
- **Spot:** The change since the branch was last rendered touches only face sculpt or face paint (`face_relief`, `mouth_relief`, `jaw_relief`, lids, `eye_relief`, iris, sclera, eyeshadow, lashes, brows, lips) and the request asks only for face views (`face_views.py`, `sculpt_views.py`, or `views.py --head` without `--cells` or `--turn`).
- **Fix:** Run `python blender/facecheck/facecheck.py <figure> --before origin/main` (no Blender, about 17 s, and a before is free there). Ask the queue only for what it cannot show: hair, cloth, final lighting, subsurface scattering and the sprite palette; say which in `"needs_render"`.

# Proposed from logged rejections (nightly, 2026-11-19)

These come from `render-queue/rejections.jsonl` (37 rejections on 2026-11-18, six garment branches). Each one
repeated on more than one garment. The reviewer applies them once John merges this.

## R001 The underarm and armhole edge left to chance

- **Seen:** 5 rejections on 3 garments: a crumpled wedge at the front of the armhole (sleeves, m2odto), a ragged slit
  and a knot of cloth at the bottom of each armhole and torn linen at both armholes (chemise, mjx1su), and a slit at the
  armpit with skin showing in the final turn (bodice #178, ffan3z). In each case a shared armhole cut ended in a flat
  edge or hard corner at the underarm.
- **Spot:** The diff adds or changes an armhole, a sleeve seam or a side slit (`armhole`, `sleeve`, `slit`, `underarm`
  in the garment script), and the request has no view of the underarm.
- **Fix:** Close the armhole as one rounded loop with no corner under the arm, and check the build's clearance report
  round that loop. Ask first for a 3/4 `--head` view of that side, with the arm at rest and raised, before any turn.

## R002 A long hem in the walk with no look at the feet

- **Seen:** 4 rejections on 2 skirts: toes through the hem at toe-off, the hem sinking into the floor when the body
  dips (riding skirt, fva9xp), and the front hem catching on the toes and folding between the feet (petticoat,
  ybma5q).
- **Spot:** A skirt, petticoat, robe or gown whose hem reaches below the knee, asked for with `--walk` or `--run`
  but without a profile view, or a hem change checked only standing.
- **Fix:** Give the hem a foot clearance and a floor limit in the build. Check the walk in profile, because frames 6
  and 7 (toe-off) and the body's lowest frame are where it fails.

## R003 Cloth solver numbers guessed instead of measured

- **Seen:** 4 rejections on 2 garments: cloth hung like tissue with a bending length of about 0 cm (petticoat,
  ybma5q), fabric too heavy with thick rolled folds, and crumpled like paper (chemise, mjx1su). The numbers were at
  the wrong scale until they were found on the swatch bench.
- **Spot:** The diff changes cloth settings (`bending`, `compression`, `tension`, `mass`, weight per point) and
  no swatch-bench result at that commit is cited.
- **Fix:** Find the numbers on the swatch bench first (a strip of the cloth, rendered in seconds), cite the bending
  length it shows, and only then render the garment.

## R004 Foot and toe meshes with inward normals or a melted forefoot

- **Seen:** 3 rejections on the foot thread (2026-11-21, 06:56 to 07:47Z): toes flat and melted into a plate, a dark
  notch at the toes' base in profile and 3/4, and a sheet of skin between the shins with inward normals on folded
  forefoot sections.
- **Spot:** The diff rebuilds or smooths the forefoot, toes or heel (SDF fillet, section lofts) and no normals or
  toe-separation check is in the build output.
- **Fix:** Check that every section loft has outward normals and no folded sections before the fillet, and render
  the profile and 3/4 crop of the toes (the notch and the plate show there first).

## R005 Render framing that does not match the request

- **Seen:** 3 rejections in the day: `--zoom` read as closeness when it is the view's width (the lips came out about
  100 px across), a body left unparented so every angle showed one side, and a figure rebuilt with the wrong parts
  because a module-level set was lost when the worker reused the module.
- **Spot:** A view or crop request that sets `--zoom`, takes a part off the rig, or relies on a module-level setting
  made at import.
- **Fix:** State the visible width in the request and check the first frame's size; keep the body parented to the
  rig; set per-figure parts inside the build, not at import.

## R006 Free lace ends longer than the reference line

- **Seen:** 2 rejections on the boot thread (2026-11-21, 02:25 and 02:38Z): free ends of 22/17 cm ran past the sole
  and hung in the air, and after the first fix 15/12 cm still ran below the mid-shin line John drew on the front view.
- **Spot:** The diff sets a free end length (bow tails, tie ends) as a fixed number, or sets it without a line to
  compare against on the garment.
- **Fix:** Derive the length from a landmark on the garment (mid-shin, hem, knee), put that line on the clay view,
  and check the ends against it in the first round, not after John's circle.

## R007 Lapels and collars laid on, not cut from the front

- **Seen:** 2 rejections from John on the redingote (2026-11-20, 14:37 and 15:47Z): lapels added as ready-shaped
  triangles laid on the chest, and a bodice front fold that came out as a flat striped flap with ragged cut edges.
- **Spot:** The diff adds a lapel, collar or revers as its own flat piece placed over the chest instead of
  drafting it as part of the front panel with a fold line.
- **Fix:** Draft the lapel as the folded-back part of the front panel (roll line, break point, return), solve the
  fold, and check the 3/4 view for a flap standing off the chest before sending it.

## P015 Colours that touch but do not separate

- **Seen:** 2026-11-20: a near-black lace darkened the tongue; a first linen replacement matched the brass eyelets' hue
- **Spot:** Run tools/render-review/colorcheck.py FIGURE before a render that changes a material colour: it flags touching parts with a small lightness gap and the same hue, and a cord darker than the shadow of what it lies on
- **Fix:** Pick the colour from the check's table, not by eye: keep dL 12+ or dE 25+, and 20 degrees of hue when the values are close; a lace over a dark opening must be lighter than the surface's shadow tone

## R008 Hair guides placed or combed without a check against the scalp and the face

- **Seen:** 11 of the day's 17 hair rejections, all on one thread (2026-11-21, 18:38 to 20:21Z, logged by the thread
  itself): guides rooted behind the crown that flipped forward over the face, bang guides planted on bare skin in front
  of it, sideburn guides whose first segment ended 5 mm inside the head, and four bang rounds (hung straight like a
  sheet, then swept out like antennae, then the inner tips still over the pupil, then dipped 15 mm into the eye socket).
- **Spot:** The diff plants, combs or sets hair guides (a bang section, a part, a sideburn, a framing lock) and the
  first render of the round is the first time anyone looks at where they ended up.
- **Fix:** Before the render, check each guide numerically: its root lies inside the hair-bearing scalp mask, its first
  segment clears the skin, and no node lies inside the eye socket; for bangs compare the inner tip's |x| with the pupil's
  and the bang's outward angle with the head's width at that height, and fix the set in one pass from a styled target
  shape instead of one parameter per round.

## R009 Hair face-frame ends cut square, rolled, or hooked

- **Seen:** 3 rejections on the Ranger hair (2026-11-22, 11:26Z, logged by the thread itself): the face frame cut
  straight across read as a shelf at the cheek, ends rolled outward flicked into wings at the jaw, and cut ends hooked
  out where the push-back had bent them.
- **Spot:** The diff cuts or styles the ends of the face-framing locks (a cut height, a roll, a push-back) and the
  first render of the round is the first look at the ends in front, 3/4 and profile.
- **Fix:** Point cut the ends with a 2 cm stagger instead of a straight line, leave the ends unrolled, let a cut end hang
  toward plumb, and check the ends at the jaw in the 3/4 and profile views before the front view.

## R010 A collar's end or a lapel's gorge patched after the cloth is laid

- **Seen:** 5 rejections on the lapel and collar solver (2026-11-24, 00:08 to 03:35Z, logged by the thread itself): dragging
  the laid collar's end onto the lapel's top edge gave a 90 degree tip fold, moving the seam inside the build left the
  outline gap at 0.081 and 0.068 against 0.055, moving part of the end after it was laid tore it, a gorge laid flush point
  by point tore into a knot (91 degrees), and a gorge drafted to each point's own lapel normal zigzagged (176 degrees).
  Four parameter searches around the collar on 2026-11-23 never moved the crease or the knot either.
- **Spot:** The diff moves, drags, flushes or relaxes part of a collar's end, stand or the gorge after the fall is laid, or
  adds one more collar parameter to a search while the same crease or fold persists.
- **Fix:** Build the collar's end and the lapel's gorge as one surface from the draft, with the seam crossing the roll line
  and running on under the fold; check tip fold and outline gap after each change, and stop after two rounds without gain.

## R011 Side and temple hair built from separate locks or one slope

- **Seen:** 7 rejections on the Warden hair (2026-11-24, 10:20 to 22:38Z, 5 logged by the thread itself, 2 by John), plus
  3 on the ponytail's temple lock (23:24 to 23:39Z): the hair behind a draped side left a bare V over the shoulder, a side
  swept back at one slope streamed out behind the back, combing only toward the hair behind the ear moved nothing, curtain
  bangs gathered into three separate locks left the cheek and ear bare, the hairline left 10 to 15 mm of scalp at both
  temples, the hair behind the ear hooked back along the neck, and the temple lock hung plumb instead of following the
  fringe.
- **Spot:** The diff builds or combs the side hair, a curtain, a temple lock or the hair behind the ear, and the first
  render of the round is the first look at the side in profile and 3/4.
- **Fix:** Define the side as one solid shape in front of the ear and feed the temple and sideburn hair into it; turn the
  drape from forward to back over a range of roots, not at one slope; sweep back only to below the shoulder's top, then
  plumb; cap the backward fall per unit of drop; and run the hairline-gap gauge before the render (bare scalp at the
  hairline's edge, a bare wedge between the front lock and the back hair).

## R012 Hair strand noise, glints or coverage set in one large step

- **Seen:** 3 rejections on the hair rebuild (2026-11-25, 21:02 to 22:48Z, logged by the thread itself): lock noise of 3 mm
  with a third harmonic and per-hair noise turned straight hair into frizzy curl, glints at 9 mm cycles and strength 1.1
  read as glitter or dandruff specks over the whole head, and a coverage layer 1.2 mm under the strands, 3 times wide at
  tone 0.42, buried the detail strands so the hair read near black. Each was fixed in the next round by going the other
  way (longer quieter noise, 24 mm glints at strength 0.5, a deeper narrower lighter coverage).
- **Spot:** The diff adds or retunes strand noise, glints or a coverage and darkening layer, and the first render of the
  round is the first look at the whole head at full strength.
- **Fix:** Start each of these at the quiet end (no short harmonic, per-hair noise near zero, glints as short streaks
  inside the highlight band, coverage deeper, narrower and lighter than the detail layer), render one close-up from the side
  and the back, and raise one parameter at a time.

## R013 A hair section drawn through hand-set points instead of solved from its roots and its neighbours

- **Seen:** 14 rejections on the wavy hair rebuild (2026-11-28 17:29Z to 2026-11-29 03:42Z, logged by the thread itself)
  across the fringe and the back-hair-brought-forward section. A fringe traced as a sheet from its own roots, or with a
  heading set by height, turned a corner at the brow or drew one arc with no S and no bend in depth; fringe hairs solved one
  line at a time left no shared surface; the forward back section was pushed out node by node through hold points
  (cheek, neck, collarbone), dropped behind the jaw, swooped 30 to 50 mm off the neck, or ran edge-on over the shoulder to a
  point. Each round fixed the one symptom John named and the next round showed another, until he said to scrap the
  hand-built paths and research a proper solver.
- **Spot:** The diff places hold points, heights or headings for a section's path by hand, or solves each strand alone,
  and the section's roots are not the creator's own blue lines.
- **Fix:** Solve the section as one surface from its true roots to its end points, with the neighbouring sections and the
  neck and shoulder as the surfaces it must lie on, then check one side view and one three-quarter view before the render
  goes in. Judge the path by how far it stands off the neck and by its depth order against the sections beside it.

## R013 A hair section built as its own solve beside the flow field

- **Seen:** about 25 rejections on the wavy Warden hair (2026-11-28 13:38Z to 2026-11-29 05:04Z, 21 by John), each one a
  section built apart from the rest: 36 sections each solved as its own free rod (13:38Z, "falling all over the place"),
  the fringe as a trapezoid, a traced sheet, then a separate `bang_sheet` solve laid over the flow (17:13Z to 20:00Z), a
  fringe heading authored by height that turned a corner at the brow and a two-end cubic that cannot make an S (20:07Z,
  20:11Z), the back section dropped behind the jaw or swung 30 to 50 mm off the neck (00:21Z to 01:54Z), then drawn by hand
  through hold points (03:42Z, "scrap everything"), a 30 mm rope of ruled straight strands (04:45Z), and sides that stopped at
  the jaw with a gap above the chest pieces (05:04Z).
- **Spot:** The diff builds, solves or hand-places a fringe, a back fall, inner locks or a side section on its own (own roots,
  own path, own length) instead of growing it from the same roots and flow field as the hair beside it, or sets a path
  through hold points.
- **Fix:** Grow every section from the one root set and the one flow field, solved in 3D (bend in more than one axis,
  an S where the photo has one), with the layering order by depth (back section over the sides at the shoulder) and the end
  tapering to a tip. Check each section's join with its neighbour (roots shared, no crease, no gap) before the render,
  and stop hand-placing hold points after the first rejection.

## R014 Root lift and crown shape set by patches or by height

- **Seen:** 10 rejections on the wavy Warden hair (2026-11-28 14:38Z to 19:44Z, 2026-11-29 05:13Z and 05:19Z, 9 by John): hair too
  flat at the roots (14:38Z), a flat-steep-flat ramp at the crown that read as spikes (14:44Z), only the back lifted (14:48Z),
  a lift of base plus front and back patches that left the section over the ear lower than the front (14:53Z), two humps
  with a cleft at the part (18:03Z, twice), a top outline 8 to 12 mm above the photo with a cleft (19:36Z), every root laid
  along the skin in its comb direction (19:44Z), and a wave from 15 mm off the root that wiggled the whole scalp and bared the
  part (05:19Z, worse than the straight roots it replaced).
- **Spot:** The diff changes the root lift, the part or the crown (a lift curve, a patch per region, a root-rise in mm, the
  point where the wave starts) and the first look at the result is the first time the top outline is compared with the photo.
- **Fix:** Define the lift as one smooth field over the whole scalp (a dome with the part's valley as one term, not a base
  plus patches), start the wave a few inches off the root where the photo's roots turn from straight to S, and compare the
  top outline and the part with the photo in the front and side views before the render.

## R015 Root solve that draws one arch, one level line or an averaged depth

- **Seen:** 4 rejections on the wavy Warden hair (2026-11-30, 3 by John and one by the thread): every root made one identical arch
  so the top read as a moulded cap (neighbours 2 degrees and under 1 mm apart), recesses at both temples because the averaged
  depth share sank the outer face from 15-22 mm to 5-13 mm off the skin (the roots were also rebuilt on every hang change), a
  hard level rim at the brow because every combed line ran straight down to one height and turned back with a square corner,
  and bangs built as a separate sheet that ended as a flat blade at each outer brow.
- **Spot:** The diff changes the root solve (the turn over the root, the depth or contact share, the height where lines turn
  back) and applies one number to every root, or averages a quantity across the scalp or across a region's roots.
- **Fix:** Let each root take its own turn, depth and exit angle from the field at its place, with a little variation between
  neighbours. Never average a depth or contact share over a region. Spread the point where lines turn back so no level line
  runs round the head. Cache the root stage on its inputs so a hang change does not rebuild it, and check the temples and the
  brow in the side view before the render.

## R016 Shadow terms that shade each lock separately or leave a bright part

- **Seen:** 2 rejections on the wavy Warden hair (2026-11-30, both by John): the part line drawn as bright clay with the hair
  equally bright right up to it, so the hair did not look like it rises from the roots, and dark flanks on each lock that made
  the locks read as tubes. The tubes came from the key light's self-shadow at a 2 px texel, found by testing each shadow term
  alone, not from the sky occlusion.
- **Spot:** The diff adds or strengthens a shadow or occlusion term (key-light self-shadow, sky directions, a darker root band)
  and the first look is the full render, or the part skin is left in the clay colour.
- **Fix:** Test each shadow term alone on a close-up of the part and the temples, soften the key-light self-shadow before
  adding more terms, draw the part skin in shadow, and darken the hair toward the roots in a band beside the part. Judge the
  locks against the photo for flanks and separation before the full render.

## R017 Lock ends tuned one knob at a time between choppy, ropy, ringlet and stranded

- **Seen:** 7 rejections on the wavy Warden hair (2026-11-30 09:57Z to 15:29Z, 3 by John): the front falls ended as one flat sheet
  (11:17Z), then as a choppy edge when one level of thin locks switched on over the last 30% (12:21Z), then as ringlets in the
  side view because each piece swung a quarter-turn in depth behind its side swing and END_LOCKS gathered them into ropes
  (13:30Z), then as separate thin strands with gaps over the last third because the pieces gathered too weakly (14:36Z), then
  as a tight twisted rope beside the jaw because the two face-frame layers waved half a wave apart (15:29Z).
- **Spot:** The diff changes how lock ends clump or end (END_LOCKS gather, a clump level, the tip taper, curl or end turn, the
  phase between layers) and the next look is the side view or the front alone.
- **Fix:** Set the end behaviour as one ramp from the photo's measured clump sizes (primary pieces, thin locks, tip taper)
  with the layers' phases tied, then check the front, the side and the three-quarter views together and the jaw lock up close
  before the render. A change that fixes the front and was not looked at in the side view goes back.

## R018 Creator look judged from the render, not from the Face Creator

- **Seen:** 3 rejections by John (2026-11-30 22:34Z, 23:03Z, 2026-12-01 03:08Z): the photo groom in the creator "looks a lot
  worse" than the render (fairing at 8 degrees moved 46% of points up to 37 mm, and per-strand tone and twist under a flat
  baked light made streaks over a dark fall), black blotches on the outer waves where the baked light flipped point to point
  with single-pixel glint flecks, and a painted face-frame strip that read as one flat smear.
- **Spot:** The diff changes a baked look (tone, twist, light, glint, strip share) for the creator and the only check was a
  render of the Blender hair.
- **Fix:** Open the creator export itself in the front and side views at the creator's own camera before reporting. Bake the
  light smoothed along each strand and over voxels, keep the glint at 0 until the flecks are gone, and vary a painted strip per
  strand instead of per piece.

## R019 Bangs shaped after the root solve by a sweep, a gather or a cut

- **Seen:** 9 rejections on the wavy Warden hair (2026-12-01 15:57Z to 2026-12-02 08:29Z, 8 by John): the right fringe's
  sweep fought the solved roots (roots leave out and up, the sweep turned 47 degrees down in the first 30 mm, a hook; 15:57Z),
  the gravity solve's front hair rose 39 degrees off the part, ran flat and turned down at 40 mm and the bangs bent against it
  (a shelf; 00:25Z), bangs cut from the fallen front strands came out as stubs at the temples with a tuft at the part (00:43Z),
  hooked scalloped ends from a sweep plus a gather to a mean path (01:01Z), thin strands because the gather squeezed pieces to
  2-5 mm ropes (02:26Z), tangled clumps at the part where children blended two guides from the root (03:02Z), and a bend that was
  not smooth and not following the arch of the roots, with only the ends bent and the inner hairs curving inwards (08:17Z,
  08:17Z, 08:29Z).
- **Spot:** The diff shapes the bangs or fringe with a step that runs after the root solve (a sweep, a gather to a mean path, a
  cut from fallen strands, a bend over the last part of the length) and gives that step its own direction instead of the roots'.
- **Fix:** Let the root solve own the bangs' direction from the root out: the twist and bend start in the roots, follow the
  arch of the roots over the first 30 to 40 mm, and the sweep only continues that line. Gather by clump (pieces of the measured
  width), not to one mean path. Compare the first 40 mm against the solved roots in the side and front views and check that the
  inner hairs curve outward before the render.

## R020 Parting line set by a cap tone or a straight strip

- **Seen:** 3 rejections on the wavy Warden hair (2026-12-01 10:29Z to 12:24Z, 2 by John): raised roots reused from the natural
  part so the part read as a stitched seam (10:29Z), the cap's root tone (0.4 of the hair) showing between the raised roots as a
  dark furrow (11:40Z), and a 1.6 mm even, straight line of scalp that read as a bald strip (12:24Z).
- **Spot:** The diff changes the part (root reuse, the cap's tone, the width or the straightness of the scalp line) and the part
  is checked only from the front.
- **Fix:** Give the part a width that varies along its length with the roots on each side of it taking their own solved shape,
  shade the scalp at the hair's own tone (not a darker cap), and break the line where the photo's part wanders. Check it from
  above and at an angle, not only from the front.

## R021 A join between eye parts made by projection or by matching tone

- **Seen:** 3 rejections on the eye (2026-12-01 16:29Z to 17:15Z, 1 by John): the caruncle's outer edge (plica) drew as a hard white
  outline with facets against the eye white (16:29Z), pulling the plica band onto the eyeball's sphere crumpled the edge into a
  zigzag because the caruncle lies beyond 11.4 mm from the axis where the sphere is steep (16:29Z), and toning the band down to the
  white's level darkened the groove at the edge and left the vertical line, which is the eyeball's own side turning away
  (17:15Z).
- **Spot:** The diff joins two eye parts (caruncle, plica, eyeball, lid margin) by projecting one onto the other's surface or by
  matching their tones, and the check is a single close-up.
- **Fix:** Build the join as one surface (a shared edge loop or a blend that follows the sphere's own turn) rather than a
  projection beyond the sphere's steep zone, check the groove value on both sides of the edge, and look at the inner corner from
  the front, the three-quarter and the side before the next round.

## R022 Eyelid skin patched inside a block whose border does not agree with the head

- **Seen:** 12 eye rejections on the Warden's rebuilt lids (2026-12-02 10:57Z to 2026-12-03 08:01Z, 3 by John), 9 of them one fault
  moving round the lid. A height-field patch left a stair-stepped ridge at the nasal corner (11:14Z). A fold filled out to the carve
  block's border and the skin was forced back onto the head, so a hard ellipse ringed the eye, and a wider blend changed nothing
  because the ring was the border (11:47Z). Lifting the bed nasally opened a serrated gap at the inner corner (16:48Z) and two
  ripples beside it (17:01Z). Rounding the corner pinched it (17:43Z), then moved the lids 0.4 to 1.0 mm off the photo (00:39Z).
  Outside the orbital rim the loft used the raw head, 2-5 mm behind the live surface, and a dark trough ringed each eye
  (01:19Z, John). Spoke rings left a pale line to the nose (02:06Z) and offset rings put a hook under the corner (03:14Z). The
  rebuild then added a line from the outer corner (03:42Z) and handing the skin past the fold crest left a hollow band above the
  fold (08:01Z).
- **Also seen (2026-12-03 10:28Z to 17:59Z, 4 by John):** a knob under the inner corner where the lower plate's height was cut twice
  (10:28Z), extra lines hooking down by the nose because the membrane met the fold crest at an angle all round the eye (11:56Z), a
  beak with a dark slot under the caruncle from a 0.5 mm fillet on a 24 degree slit (17:22Z), and a ridge at the outer corner and a
  hollow at the inner one where plate and sheet met side by side with no smoothness across the spokes (17:59Z).
- **Spot:** The diff changes the lid, the corner or the socket inside a patch (carve block, height field, loft rings, a lifted
  bed) and the patch's border, or its edge at the canthus, is not stated against the live head surface.
- **Fix:** Fix the surface the patch ends on first: its border and everything outside the orbital rim must lie on the live skin
  field (within 1 mm), and the patch must ease into it over the rim width. Then look at the corner and the border in the front,
  the three-quarter, the side and from above in clay before judging the lid itself. After the second round on the same corner,
  stop adjusting the corner and measure what the border does. Do not pick a new method (spokes, offsets, distance field, membrane)
  until the previous one's border error is measured.

## R023 Bun or gathered hair sized and lifted by one scalar after the solve

- **Seen:** 9 rejections on the low bun (2026-12-03 02:14Z to 08:43Z, 2 by John). The inner layer was the hair rooted nearest the
  base, which lay on top at its roots (r1, 02:14Z). A pill-shaped tuft stood at the front of the part (r2, 02:14Z) and temple face
  pieces 8 mm deep held 0.2% of the hair (r3, 03:11Z). The tail axis turned the hair 91 degrees at the base (r6, 04:39Z), and root
  lift pushed on after the solve humped every hair 20 mm and dived to the skin by 100 mm (r2-r5, 04:39Z). 3% slack gained 0.5 mm
  of volume (r8, 04:48Z), a stack sized from flux raised the surface 0.8 mm (r9, 07:09Z), and three rope builds read as thin cords,
  8 mm ropes for a 26 mm section, and two rings and four cords, with 68 cm3 of hair in a 590 cm3 outline (08:18Z to 08:43Z).
- **Spot:** The diff shapes a bun, a tail or a gather with a lift, a slack, a packing or a stack value applied after the solve,
  and the check is the outline of one view.
- **Fix:** Put the lift and the base in the solve (the lifted start is the rest shape, the base lies on the skin with its axis along
  the skin's normal), and size the form from the hair itself: its volume against the photo's outline volume, the surface height at
  100 mm from the root and the sharpest turn at the base, in numbers before the render. If two rounds of one scalar gain under
  1 mm, stop turning it; the missing volume comes from somewhere upstream (curl texture, side pieces as ribbons, length) and goes to
  John as a diagnosis.

## R024 Hair colour moved by one number on one region while the renderer shifts it elsewhere

- **Seen:** 9 rejections on the blonde dye (2026-12-02 16:55Z to 2026-12-03 02:57Z, 4 by John). The scalp cap stayed dark brown and
  showed between blonde strands (16:55Z), the toner met its chroma target by darkening the root to near black (16:55Z), and the
  mid-length hair sat 16 degrees of hue from the skin (16:55Z). John then saw platinum and washed (17:22Z, back median L* 48), green
  (17:26Z, hue 74-80 against the photo's 60-63 lit and 50-53 in shade), rose pink (00:47Z, front locks at chroma 24 against 14-18
  because render.COLOUR_SHADOW tints per channel), and yellows lit like white (01:09Z, SPEC_GAIN 1.7 bleached the highlights to
  chroma 11-12). Round 3g read salmon at the roots (02:02Z, chroma 26-29), and the Blender render had white patches on 15% of the
  front curls (02:57Z).
- **Spot:** The diff changes a dye, toner, gloss or lift value, or a renderer term (shadow tint, specular gain, exposure, sun), and
  states the result as one lightness, chroma or hue at one place.
- **Fix:** Check the colour against the photo in three bands (lit, mid, shadow) and at three places (roots, mid-length, front
  locks), as lightness, chroma and hue together. First render a single-colour swatch under the mannequin light and require it to come
  back as its own colour; only then move the dye. Change the dye or the renderer in a round, not both. Keep the toner from solving a
  chroma target by darkening, and give the scalp cap the colour of the dyed root zone.

## R025 A bun built from separate pieces laid on the head instead of one tail wound from the head hair

- **Seen:** 33 bun rejections (2026-12-03 09:56Z to 2026-12-04 08:31Z, 12 by John). Ribbons left holes in the base, ended square and
  read as faceted slabs (10:25Z, 10:33Z). John: the process is wrong, it should start with roots, pulling back and sectioning like a
  stylist, while the bun was built outside in and 0.01% of its hair continued a head hair (11:03Z). The hair was pulled in five
  pieces to five points and the side pieces stopped at the ear-to-ear parting (12:52Z, 13:08Z). A dark groove stood where the bun
  meets the head hair (23:57Z, 00:25Z: the head hair surface was 18-20 mm off the skin from 85 mm out). The wound form then went
  through coils, spirals, flat rings, whorls and alternating hands (w20 to w31, 02:31Z to 06:32Z), each fixing one number and breaking
  another, and ended as four C-loops each in its own quarter: four humps with creases 8 mm deep, a scalloped outline and 20% voids,
  where the photo is one twisted tail wrapped round the tie in laps that span the whole bun (08:31Z).
- **Also seen (2026-12-04 09:41Z to 2026-12-05 04:06Z, 5 by John):** a coil that began 100 mm round an empty well (c1, 09:41Z) and a
  first turn sunk into a pit 70 mm deep (c4), a flat-faced drum "like a pastry roll" (c5, John, 10:13Z), a coil that reads as seven
  separate cords with a loose outer loop (lay 6, 15:16Z), locks as separate discs with 10 to 20 mm of air between them and the top
  half floating 40 to 80 mm off the head hair (lay 9, 23:50Z), a collar standing off the head like a flange (03:28Z), the bun a
  tall flat slab 121 x 51 mm (03:44Z, John), and loops standing off the core with air between layers (04:06Z).
- **Also seen (2026-12-07 00:51Z to 04:16Z, 5 by John, on the updo):** a bun wound on a sphere still read as loose separate rings with hairs outside the outline when the lock flatness was raised (02:51Z), the knob came off an inner turn of a 1.85-turn spiral and dived into a pit (John: it comes from the outer ring, 03:51Z), the side view split between the back ring and a separate base wrap with a tight vortex for a knob (04:08Z), and the bun was 67 mm of hair against the reference's 94, too small and low (04:16Z).
- **Spot:** The diff builds a bun, chignon or knot from pieces (ribbons, coils, spirals, loops, one per section) placed against the
  photo's outline or bands, and the head hair does not run on into it.
- **Fix:** Build in the stylist's order: roots, sections (left, middle, right), pull the whole head back as one sheet, tie, wind one
  tail round the tie in laps that each span the whole bun, pin. The photo's outline and bands are checks at the end, not the way to
  build. Check the share of bun hair that continues a head hair, the section spans against the bun's width, and the head hair's
  height off the skin near the tie before the render. When the form changes (coil to spiral to loop), the number that failed has to be
  named first, so a swap of construction does not hide the same fault.

## R026 Eye proportions and tints set by feel and corrected from a published norm after John saw them

- **Seen:** 3 rejections by John on the Warden's eye and the shape presets (2026-12-03 23:06Z to 23:32Z): the caruncle tint
  (0.81, 0.37, 0.24) read as an orange bead at the inner corner (23:06Z), the lower lid sat 6.2-7.8 mm below the pupil so white
  showed under an 11.7 mm iris (23:26Z, the norm for women is 5.0 mm), and the presets looked worried because the upper lid peaked
  4-5 mm nasal of the pupil and left the inner corner at 65-76 degrees (23:32Z, the norm puts the peak 0.25 mm lateral of mid-pupil
  and the angle at 31-44 degrees).
- **Spot:** The diff sets a lid height, a peak, an angle, an iris show or a tint by eye, with no value from the photo or a published
  measurement beside it.
- **Fix:** Put the measured value next to every eye proportion before the render: the lower lid's distance below the pupil, the upper
  lid's peak position against mid-pupil, the inner and outer corner angles, the iris diameter, and the caruncle's hue and lightness
  against the photo. Check each in the front view and the three-quarter, with the full face, not the close-up of one corner.

## R027 A gathered section built as locks, ropes or round tubes instead of one wide volume

- **Seen:** 7 rejections on the chignon (2026-12-05 00:52Z to 03:32Z, 4 by John). Side twists were 9 mm wide against the photo's 19
  (3.9 percent of the hair each) and flew off the head as bars (00:52Z). Only two thin locks were taken for the twists: "gather a lot
  more hair first" (John, 01:08Z). Four 19 mm twists were the right amount but each was a perfectly round tube (01:32Z), and John
  said a gathered section is a wide volume, his second correction on gathering (01:35Z). The band gather left bald spots at the lower
  back because the low hair stood up at a 22 mm root lift and ran to the hand (01:57Z). The twists drew as uniform 28 x 10 mm ellipse
  tubes (02:11Z). Side hair reached the bun as one tiny lock, a repeat of "gather as wide volumes" (John, 03:32Z).
- **Spot:** The diff gathers a section of hair (a twist, a band, side hair, a ponytail's top) as a lock, a rope or a tube of
  fixed cross-section, or takes a count of locks, not the hair of the whole section, and the section's width is not measured.
- **Fix:** Take the section as everything rooted in its region (a share of the whole head's hair, measured on the photo), let it keep
  its width as a flat ribbon where it is pulled and gathered only where the hand closes, and check before the render the section's
  width against the photo, the share of the hair it holds, bare skin behind it, and a cut through it that is not a circle.

## R028 A wound rope or tail driven by a sliding hand or index-matched guides without a stretch limit

- **Seen:** 9 rejections on the chignon's tie and lay (2026-12-04 13:17Z to 23:50Z, all by the thread). The hand held each twist at
  280 mm and left 100 to 180 mm of every section hanging (t1, 13:17Z). Sections 2 and 3 started under the first and stacked outward
  (t2, 13:57Z). The inner locks went slack and the hand's slide carried their grip nodes 150 mm into the air with stretch 3.7 (t3,
  14:05Z), the hold slid back and the end passes took up nothing (t4, 14:10Z), the hand stopped after 0.15 turn with stretch 4.5
  (t5, 14:14Z). Carrying the rope by increments sprang it 206 mm off the spiral (lay 1, 14:58Z), guides taken by node index
  stretched it 6x (lay 2, 15:01Z), and snapping each centre to the bare curve stretched the locks 2.9x (lay 3, 15:04Z). One pin per
  inch left six locks to spring out (lay 4, 15:07Z) and carrying the rope rigidly round the bend left some locks too long and some too
  short, stretch 15 percent (lay 7, 23:37Z).
- **Spot:** The diff winds a tail or rope round a form with a hand that slides, grip nodes matched by index, or a rigid carry, and
  the check after each pass is the outline, not the stretch of the locks.
- **Fix:** Bound the stretch in the solve itself (a lock may not be longer than its measured length plus a few percent, so no 3x or 6x
  stretch ever reaches a render), match locks to the path by arc length rather than node index, and print stretch, the turns won, and
  the length left hanging after every pass. After two passes that fail on the same number, stop and name what holds the rope's end.

## R029 A gathered section outlined by the comb path and its width, with the V's angle and the pull never measured on the photo

- **Seen:** 6 rejections on the half-up and the topsy (2026-12-05 11:21Z to 2026-12-06 06:29Z, 5 by John). The gather read as a round
  swirl with hair converging from all round, sides sectioned level, not as panel 1's tight triangular pull (11:21Z). The tie pinched to
  a thin point with the sides not gathered (11:41Z), then the same again, side hair hanging loose, 68 percent of the loose hair at the
  sides, a boxy tie top and no spray (11:51Z). The next round gathered too tightly and too far to the sides, every root behind the ears,
  packing 0.5 (12:27Z). After the tie was lowered the V stayed a U: the outline from behind was 56 to 69 degrees at the sides against
  the photo's 30, and John marked it a repeat (06:29Z). The thread traced it to the comb path, where each side hair drops at an even rate
  while still going round the head, and the later steps (stack offset, rolls) were not to blame.
- **Spot:** The diff changes the tie's height, the packing or the section's width and judges the result by the render, while the section's
  outline from behind (half-width at 20, 30 and 40 mm above the tie) and the side pull angle are not printed beside the photo's.
- **Fix:** Measure the photo's V first (edge angle, half-width at three heights, tie height on the head) and print the same numbers for
  the comb stage, the stack and the settled hair before the render. When a number is off, trace one side strand through each stage to
  find the first stage where it goes wrong, and fix that stage, not the last. A "repeat" from John on the same shape means no render until
  the stage-by-stage numbers are shown.

## R030 Rolls built as ropes, rods or one spiral instead of two mirrored halves that end side by side at the tie

- **Seen:** 7 rejections on the topsy (2026-12-05 17:01Z to 2026-12-06 06:09Z, 2 by John). Rolls read as scattered crossing strands with
  loops and strays (try 2, 17:01Z). A rope-first build converged but the half twist lay flat on the head at about 20 degrees (try 3,
  17:24Z). The roll angle matched panel 2 at 30 degrees but the rolls read as thin twisted rods and the top hair kinked into them at the
  join (try 5, 04:06Z). Both rolls were turned the same sense, so they swirled round the knot as one spiral (try 6, John, 04:46Z). Spikes
  stood at the tie and the rolls joined on a thin lock 20 mm across (try 7, John, 05:07Z), and the spikes were the 88 back-section strands
  swept up from the nape (try 10, 05:26Z). The ear coils after the tie was lowered were already in the combed paths as 50 to 80 degree
  zigzags from the lift over the loose hair (try 11 to 13, 06:09Z).
- **Also seen (2026-12-06 09:40Z to 13:39Z, 8 by John, on half-up try 30 and the updo blockout):** rolls carried 6k hairs at their outer end against 11k in the middle and were 7 to 9 mm thick against 19 (09:40Z), the lower section still converged as a funnel, John: "this is worse" (10:05Z), step 4 had four straight parallel rods with the first rolls on top where panel 4 has them as lower loops under the second tail (13:29Z), the loops lay flat on the scalp with no gap behind them (13:34Z), and at step 5 the tuck sat on the surface as a blob while the loops were too closed to pass the tail, John: "open up the rolls more" (13:39Z).
- **Spot:** The diff builds each roll as a rope or a twisted rod along an axis, both halves with the same twist sense, and the hair that
  does not belong to a roll (back section, hair beside the tie) is swept to the tie.
- **Fix:** Turn the section's sheet over about the tie line, the halves in mirror senses (the elastic flips about the head's left-right
  axis), end both rolls side by side at the elastic and start the tail where each ends. Give the back and nape hair a flat path under the
  tail or leave it out. Before the render print the roll thickness, its angle, the join width, the sharpest turn per hair and the count of
  hairs turning more than 30 degrees, and smooth any lift along the hair so no zigzag exists in the combed paths.

## R031 An inner layer built as one shell and patched region by region instead of measured for coverage against the reference

- **Seen:** 8 rejections on the updo (2026-12-07 05:13Z to 07:41Z, all by John). One sheet of hair 4 mm over the scalp, 12 percent of the scalp with a root, nape and behind-ear cards giving no guides (05:13Z). The inner layer under the bun was a herringbone of short crossed hairs where the reference is a smooth dark mass from the nape into the bun (05:59Z). "Still not fixed (third time)": behind the ear and from the nape up to the bun the reference is solid dark and ours showed skin (06:10Z), then the fourth time after nape roots and a stop rule under the bun (06:26Z). Then hair that did not settle on the neck, bare neck between the jaw and the bun (06:46Z), inner hair too thick and not brushing the neck (07:18Z), the under layer lying over the outer hair (07:29Z), and the nape hair standing out (07:41Z).
- **Spot:** The diff adds roots, cards or a stop rule for one region (nape, behind the ear, under the bun) and the check is the render, not a coverage map and layer order against the reference.
- **Fix:** Before the render, print the coverage map of the reference against ours (visible hair per region, from the same cameras), the share of the scalp with a root, the hair shell thickness off the skin per region, and the layer order on section cuts. After the second correction of the same region stop patching: render the reference mesh itself with our cameras and compare it to the groom region by region, and settle the hair on the real skin mesh.

## R032 Pulled side hair built as rods, strips or slabs instead of hair pulled straight from where it grows

- **Seen:** 6 rejections on the updo blockout (2026-12-06 12:25Z to 13:05Z, all by John, the third correction on the sides by 12:31Z). Side hair was gathered into rods (locks) where John wants a tight sheet lying above the rolls (12:25Z). The sheet was a strip laid along the roll from over the ear, not hair pulled from its roots (12:31Z). The fan and second tail were rejected and the step restored (12:35Z). The restored sheet was a square slab 54 mm wide and 150 mm long where panel 2 shows one loose lock a side 30 mm wide (12:38Z). The pulled sides ran under the rolls where panel 3 shows them crossing over (13:03Z), and a flip loop of the new tail was not wanted at that step (13:05Z).
- **Spot:** The diff draws the side hair as a shape (rods, a strip, a slab, a fan) placed on the head against the photo, with its width and layer order set by feel.
- **Fix:** Build each side from the creator's side roots, each hair pulled straight to the gather point, with the width, the thickness (packing) and which layer it lies over measured on the photo's panel before the render. Add only what the panel's step shows: no extra loop or tail that the step does not have.

## R033 A face region moved by a banded offset without carrying the parts that depend on it

- **Seen:** 7 rejections on the Warden face study (2026-12-07 07:57Z to 08:42Z, all by the thread). The midface setback built from smoothstep bands gave horizontal shading stripes across the cheek and pushed the mouth corners through the lips (07:57Z). The face was set back but the nose wing was not, so section cuts showed the wing standing free with an undercut (07:57Z). Skin crumpled beside the upper lip because the nose grid's ray centre stayed where it was (07:57Z). A radix lift moved the measured nasion up and made the nose 59 mm long, and a subnasale lift did not move the measured point (07:57Z). A level setback band left a dark band across the cheek at the wing's height (07:57Z). In the textured renders, a hard tone line across the cheeks and a flat nose base with a dark slit remained (08:26Z, 08:42Z), traced to face mesh rows jumping from 0.9 to 1.7 mm apart.
- **Spot:** The diff moves the face surface back or forward by bands or steps and judges the result in the clay front view, without section cuts through the nose and the textured render.
- **Fix:** Use one smooth falloff in height and width, move every part tied to the moved region (nose wing, grid ray centres, patches) by the same offset, and check section cuts at sn+4 to 7 mm, the spacing of mesh rows (neighbours within a few percent) and the textured render in front, 3/4 and profile before reporting.

## R034 Strand noise added per point, so strands read as wire wool, kinks and zigzags

- **Seen:** 4 rejections on the updo strand render (2026-12-07 00:51Z to 08:12Z, all by John). The cap was a dotted grid, 16k strands 1 px wide and 3.5 px apart (00:51Z). Strands were kinked 0.3 mm at every 2 mm point because the Frizz node offsets each point at random, reading as wire wool (05:13Z). Braid-like zigzag strands, lace wisps and square-cut clumps stood at the temple, where the head-fit displacement was point-by-point and rough (05:45Z). A broken, kinked strand stood at the front (08:12Z).
- **Spot:** The diff adds frizz, jitter or a displacement to every point of a strand, or fits strands to the head point by point.
- **Fix:** Use long-wavelength noise only, measure the sharpest turn along every strand and bound it by a bend radius before the render, and make head-fit displacement a smooth field. Print the strand count against the reference's and the share of strands over the bend limit.

## R035 Hair outlined from automatically detected edges instead of the silhouette John drew or traced

- **Seen:** 9 rejections on the curtain bangs (2026-12-08 03:26Z to 04:52Z, all by John, one repeat on the bell four times). g03 had no bell: the guides lay flat on the skin, 13 mm falling to 3 mm (03:26Z). g04 followed the bang's inner edge, a diagonal across the eye, instead of the outer sweep (03:35Z). g08 was built straight from John's rough strokes and g09 snapped them to a detected edge, which put the left stroke on the face edge (03:59Z). g11 and g12 still fell too quickly, with no bell (04:13Z, 04:32Z), and g15 crossed in the front view 52 times (04:52Z). The thread's own diagnosis at 03:56Z: it pulled bang edges out of the photo automatically (the hair-to-skin edge is a slash across the face), rooted them in a triangle sized from salon guidance, and then patched lift and corners on the wrong outline.
- **Spot:** The diff derives a bang or lock outline from a mask, gradient or flow field of the photo, or from a published measurement, where John has drawn or described the shape.
- **Fix:** Treat John's drawn or hand-traced silhouette as the ground truth and the photo as the check. Show the outline beside the photo before any guide is built, put the roots where his lines start, and report the crossing count in the front view next to the render.

## R036 Lift built as straight lines and corners instead of one curve per root

- **Seen:** 6 rejections on the curtain bangs and long hair (2026-12-07 15:25Z to 2026-12-08 08:04Z, all by John). b27 to b29 were "completely wrong lift": a slab lifted forward only, with a slit at the part (15:25Z). b35 had a lift that was not smooth and bangs not joined to the locks (15:47Z). g10 fell too straight from the roots with no ease-in (04:09Z). h24 hooked the locks up 70° at the bell tip (06:22Z). h39 long lines left the scalp straight (back 56° for 12 to 20 mm, front 90° for 10 mm) and met the hair surface at a corner of 44 to 75° (08:04Z, a repeat).
- **Spot:** The diff sets the lift as an offset, a slab or a fixed curl length, or lets guides leave the scalp straight and join the line at a corner.
- **Fix:** Give every root one cubic arc, an exit angle of about 60° leaning toward the line, landing tangent on it. Scale any curl with the hair's own length. Cut section cuts through the roots, and check that no corner over 20° remains where a guide meets the hair surface.

## R037 A seam between two hair layers left bare because the second layer was rooted by distance from the first

- **Seen:** 4 rejections (2026-12-08 07:52Z to 08:25Z, all by John, one repeat). The long hair lay on the photo's 24 to 30 mm crown shell and its front lines blended out to the photo outline, 87 mm outside the bang (07:52Z). Long hair stood 20 mm or more under the bang's outer line, with the first long line 10 to 12 mm away on a 10 mm shell (08:21Z). After the fix a 6 to 8 mm strip outside the bang edge still had 0 hairs per mm cell at z 140 to 180 (08:25Z).
- **Spot:** The diff roots a second layer beside the first without checking hair density across the seam.
- **Fix:** Root the first line of the outer layer along the edge of the inner one as copies of its guides, tucked under its edge. Print hairs per mm cell across every seam in the front view before rendering.

## R038 Face outline fitted by one field, then swung between too sharp, too oval and too heavy

- **Seen:** 9 rejections on the face import and the other faces (2026-12-07 15:12Z to 2026-12-08 08:36Z, all by John). Lower face and cheeks too narrow after an inverted mask (15:12Z). Jaw "a tad too sharp" (15:45Z), then the narrowed cheeks read as a long oval (04:44Z), then the jaw 94 mm against 117 mm with no corner (07:59Z), then the face looked fat and sagging at the jaw (08:27Z), then sharp lines from eyes to the mouth corners and a big nose (08:36Z). The cheek rounds (15:18Z, 15:53Z, 16:27Z) came from an even arc with no malar structure, then from a carved hollow that dropped 7 mm over 24 mm.
- **Spot:** The diff changes the jaw or cheek by one width target and judges it in the front view.
- **Fix:** Fix the outline by measured widths at three heights (cheekbone, mouth, jaw) against the photo, keep the widths John liked, and report the jaw angle and the depth of the soft-tissue step beside the mouth in section cuts. Make each change small enough that the next one is not a reversal.

## R039 A feature rebuilt in place on the game mesh by local bends, then judged from one view

- **Seen:** 12 rejections on the ears and chin of the standard sculpt (2026-12-07 12:07Z to 15:12Z, all by John). The ear was pointed (12:07Z), flat (12:19Z), still sharp from the front (12:57Z), worse (13:16Z), bent (13:46Z), slanted (13:55Z), with an ugly lobe (14:02Z). The jaw read square in 3/4 four times. The thread's diagnosis at 12:19Z: local vertex bends on a dense game mesh with uneven triangles tear and facet. Reach was gauged from the wrong surface in one round (13:18Z).
- **Spot:** The diff warps an ear, chin or lip region of the sculpt, and the check is the front view.
- **Fix:** Model the part from anatomy as its own clean piece, join it to the head, and check it from the front, 3/4 and above with section cuts and its measured angles beside the norms before the first render.

## R040 A renderer fix verified only on a zoomed crop

- **Seen:** 2 rejections on the fibre renderer (2026-12-07 10:12Z and 10:24Z, both by John). The first fix cured pixel aliasing visible at 3x zoom, so at normal size nothing changed, and the hair still read as smooth paint with thick rods.
- **Spot:** The diff reports a renderer change with zoomed crops only.
- **Fix:** Show the before and after at the size John views them, next to Blender's render of the same strands, and name the cause that shows at that size first.

## R041 A hair change measured on the guides, then rebuilt rigid or in one cut and reverted

- **Seen:** 10 rejections on the curtain bangs (2026-12-08 09:37Z to 2026-12-09 08:05Z, 7 by John). The twist fix (h46) measured only guide pairs and missed the built hair, where the front was one 3 to 9 mm sheet (09:48Z). A comb under the bang dragged the long hair wide and stringy (h77, 07:26Z), and a one-cut face frame drew the outer lines 30 to 45 mm outside the mass, rigid, with straight horizontal ends (h78, 08:05Z); both went back to h76. All 1956 bang hairs ending in one 10 mm band read as pale clumps (02:04Z).
- **Spot:** The diff claims a hair fix from guide numbers, or changes how the whole front is cut or combed in one step.
- **Fix:** Measure on the built hair with section cuts in the view John reported, keep the face frame hung under gravity, and change one stage at a time (lengths, then where the fall starts). Stagger the ends of a group so no 10 mm band holds them all.

## R042 Eye parts carried from Blender into the creator, joined by displacing the old mesh

- **Seen:** 14 rejections on the Warden's eyes (2026-12-08 10:05Z to 2026-12-09 08:25Z, 8 by John). Pressing the sculpt's lid skin back onto a globe shell tore it into ragged shelves and left lashes floating (14:42Z). A caruncle right in Blender was faceted in the creator, with lining wedges of 3.8 to 5.9 mm2 against 6.0 (01:08Z, 18:53Z), a loose strip of old lining ended at the outer corner (01:44Z), a crack stood between the plica and the white (02:19Z), and bigger eyeballs broke the join (08:25Z).
- **Spot:** The diff moves or scales one eye part, or bends old lid vertices, without carrying the parts it joins.
- **Fix:** Build lids as new shell geometry, drop old faces no longer joined to the head, scale the whole eye as one from the iris, and read the lining area off the built head in the creator before any render.

## R043 A face region built as two surfaces and joined on a seam, then shown as a ridge, line or shadow

- **Seen:** 7 rejections on the face rebuild (2026-12-10 01:47Z to 05:20Z, 5 by John). A lid band and the creator's cheek were two separately shaped surfaces joined on a contour 15 mm from the opening, so a ridge stood under the outer eye (02:56Z) and an arc and diagonal line below and beside it (03:44Z). The fine eye patch stitched to the coarse head beside the nose made a thin line three times (05:09Z: edge 0.42 against 1.04 mm, 24 slivers, kinked triangles; 05:20Z: top of the strip and three folded specks). The cheek front beside the mouth was the creator's raw surface with no soft parts under it (04:35Z), and the cheek showed two hollows where its mounds met (01:47Z).
- **Spot:** The diff builds or patches a face region on its own and fills the seam from the front view.
- **Fix:** Build the unit as one surface solved on the surface, remesh any stitch band to even edges (about 0.6 to 0.8 mm), and gate it on the dihedral angle in the seam zone (95th percentile at most 2.5°) and on triangle quality before a render. Check the cuts across the seam, not the front view alone.

## R044 A lighting difference judged as a shape difference

- **Seen:** 2 rejections on the face (2026-12-10 06:19Z by John, 06:34Z by the thread). One eye looked fixed and the other not. With the face flipped left to right the difference stayed on the same side of the image, so the key light (upper left, 40°) and the brow's shadow caused it, not the shape (lids under 0.01 mm apart). The Standard view transform also clipped key-lit clay to near white and flattened the form.
- **Spot:** The diff changes one side of a paired feature after a one-sided look, with a single light.
- **Fix:** Mirror the face and the light and compare the pair; measure the left-right gap in the mesh; use a view transform that keeps the highlights (AgX) before judging form.

## R045 One height rule per region on the top of the hair, so a ridge stays where regions meet

- **Seen:** 5 rejections on the curtain bangs (2026-12-09 11:13Z to 2026-12-10 08:52Z, 3 by John). Hair at the part stood up 90° as a crest, and a 45° cap there then dug a 10 to 15 mm trench against the photo's 2 to 6 mm (11:13Z, and the 02:20Z round). A step stood at the crown where the redrawn top met the back's straight column (11:13Z). A ridge either side of the part remained after a flow field (00:22Z, second time), a 10 to 17 mm trough crossed the crown (08:33Z), and v20 still had a ridge where the bang section met the back (08:52Z).
- **Spot:** The diff sets a lift, cap or arch for one region of the top (the part, the crown, the bang section) and judges it in the front view.
- **Fix:** Take one height profile over the whole top from the photo's outline, apply it to every region, and print coronal and sagittal cuts across every border between regions, with the photo's dip (2 to 6 mm) and highs (±20 mm) beside them, before the first render.

## R046 A face part repaired again and again on the piece itself, while the cause sits upstream

- **Seen:** 12 rejections on the caruncle and inner corner (2026-12-11 17:58Z to 2026-12-12 02:56Z, 10 by John, the fifth raise at 02:36Z). The old piece was bent to follow a warp instead of rerunning the approved carve on the new 24.2 mm ball (02:16Z). Its colours were converted as sRGB, so pale pink came out saturated red (02:16Z). A 1 mm strip past the free edge carried the plica colour and drew a line across the white (02:19Z, 02:27Z). The hidden edge of a carved basin poked through the nose-wall skin (02:24Z). The bone rule had moved the inner corner 4 mm toward the nose and opened a pocket beside it (02:36Z). The rebuilt tint began 2 mm out from the corner and read red across twice the width in his picture (02:39Z). Then the whole start was wrong: a cut-open reference head with five stacked repairs, mouth 50.2 against 43 mm (02:56Z).
- **Spot:** A third change to one part in a day, the diff touching only that part, and a check against our own render and not against the picture John sent.
- **Fix:** After two rejections stop patching. Rerun the approved build on the current geometry, check what moved upstream (bone rules, warp pegs, the eyeball size), keep colour in the space the source was made in, and measure width, depth and tint against John's Face Creator picture before the first render.

## R047 Hair guides judged by their numbers while the curve in the view still bends back, hooks or ends on one line

- **Seen:** 17 rejections on the curtain bangs (2026-12-11 14:52Z to 2026-12-12 06:49Z, 6 by John). Side hair crossed the shoulder as a straight diagonal (16:19Z), the side view showed an S at z 150 to 220 (16:28Z), and round 2 still had 4 of 6 S reversals with plumb tips (17:15Z). A 16 mm brush radius was used as the worn curl, so the bend was too tight (18:08Z). Bang tips lay on one line from eye corner to cheekbone, or on one straight line again later (17:32Z, 01:30Z). Hair under the bangs stood plumb 29° off the bang ends (18:39Z). A drawn lock carried its old tail past the line end and hooked (06:10Z). Hairs blended from their 4 nearest guides, tips 80 mm apart, smeared locks into one sheet (06:49Z).
- **Spot:** The diff reshapes guides, a curl or a cut, and quotes lengths or angles but no per-lock curvature, tip spread or interpolation spacing.
- **Fix:** Before a render, print for every lock the sign changes in curvature (none allowed on a bang), the smallest radius against the worn curl, the tip positions along the front and the angle against its neighbours, and check that guides blended into one hair are less than about 20 mm apart at the tips.

## R048 A landmark warp that holds one peg far from its neighbours, so a ridge, notch or bone shows through the skin

- **Seen:** 9 rejections on the face (2026-12-11 22:54Z to 2026-12-12 03:53Z, 7 by John). A sphere union fit pushed 8 of 29 pegs outside the standard deviation and swelled cheeks and neck (23:12Z). The lip sculpt left ridges at the corners and a step at the zone edge (01:20Z). Two jaw pegs left skin inside the mandible between them, and Labrale inferius pulled the lip 4.7 mm back while the chin was held (03:25Z). The Sub canina peg pushed 3.6 mm out at one point while its neighbours asked 0.4, a ridge from the mouth corner down the chin, and John wanted the old face back (03:53Z). Strain bands ran from the cheek to the neck (01:54Z).
- **Spot:** The diff moves or reweights one landmark and reports that peg's own error.
- **Fix:** Print every peg's displacement beside its two nearest neighbours and the skin depth over bone along the span between them, refuse a spread over about 1.5 mm between neighbours, and compare against the face before the change in the same crop, so a worse face is caught before John sees it.

## R049 Parts that stand off the surface painted into the skin texture

- **Seen:** 6 rejections (2026-12-11 20:15Z to 2026-12-12 07:46Z, 3 by John). Lashes painted into the skin texture had wrong normals and lay flat on the eye, and the lower lid had no texture of its own (07:46Z). Brows painted by a front projection lay flat and smeared along the side instead of running across the ridge (07:46Z). Creator paint carried lash lines and cheek blush against the bare-face rule (01:44Z), and pores, creases and makeup came in with the skin paint (01:52Z). Skin read oily, dirty and patchy and hid the nose depth (20:15Z). An iris shader took its radius in object space with the origin at world 0, so every point fell on the dark rim (04:43Z), and one Gabor octave at one wavelength looked too regular (06:47Z).
- **Spot:** The diff paints lashes, brows or eye detail with a projection or a texture, or adds a shader whose coordinates and scale were never sampled.
- **Fix:** Make features that stand off the surface as geometry with their own normals, project brows along the surface and not along the view, strip makeup channels from the creator paint, and print the shader's coordinate range and a probe image on a flat patch before the first render. Use several octaves with different wavelengths for fibres.

## R050 Head and body joined by cutting and stitching two surfaces that never cross

- **Seen:** 11 rejections on the mannequin neck (2026-12-13 06:39Z to 07:57Z, 3 by John, "Bad join" at 07:36Z). A radial projection of 2,572 points onto the Blender skull base bunched a wrinkled band at the nape and a lump behind the jaw (07:02Z). A boolean union of the creator head and the Blender body left a ring and holes, then a gap with no join, because the creator's neck lay inside the body's tube and the surfaces never crossed (07:15Z). Raising the head cut missed the creator skull by 35 mm (07:42Z). Snapping points to the nearest target ruffled the neck and striped the skull, with ring gaps of 8.75 and 15.8 mm (07:52Z). The Blender skull base was 34 mm narrower than the creator head at the mastoids, which made a ledge (07:52Z). Projecting the stump folded it (07:52Z). A freed neck left a step at the clavicle cut and tears at the occiput (07:52Z). Six stitch rounds were rejected before one mesh was chosen.
- **Spot:** The diff cuts two meshes and bridges them by union, loft, projection or snapping, and judges the join from the front.
- **Fix:** Before any stitch, print the girth, depth and ring gap of both cut rings and the mastoid width of both heads; when they differ by more than about 5 mm or the surfaces do not cross, build one mesh from the start (wrap one surface over both) and cut the sections across the join, not the front view, before a render.

## R051 A shader or light set judged by its own numbers while the picture differs from the reference

- **Seen:** 6 rejections on the creator ponytail and skin (2026-12-13 02:11Z to 08:28Z, 2 by John). Creases at the inner corner came out far darker than Blender's, and an added hollow shade made them darker still (02:11Z). A uniform skin bounce of 2.2 flattened the shadows, lost Blender's roughness and left the ear flat (02:44Z). Pony locks drawn as ribbons with no baked occlusion read wrong (07:57Z, 08:03Z). The strands were too thick and the shader not hair-like (08:10Z). The back of the head washed pale: the new shader's transmission lobe lit the back hair through the skull, 0.55 against Blender's 0.28 (08:28Z). The Blender reference was a clay material, not a hair shader.
- **Spot:** The diff adds a term (bounce, shade, lobe) and reports its own change.
- **Fix:** Render Blender and the creator from the same view under the same lights, print mean luminance per region (head, tail, crease) and strand contrast for both, check that light cannot pass through a closed surface, and keep what the reference actually is (clay or hair shader) in view before tuning.

## R052 An automatic remesh or topology graft that closes the thin pockets of the eyes and mouth

- **Seen:** 3 rejections on the retopology (2026-12-13 03:47Z to 05:37Z). QuadriFlow sealed the eye openings into slits, pinched the mouth corners and left spikes at the brow and nostrils (03:47Z). MakeHuman's slit corner gathered many edges into one point that folded over the closed commissure, leaving spikes at both mouth corners and a small tooth mid-seam (05:37Z).
- **Spot:** The diff runs a field-aligned remesh or grafts a donor topology over the lid and lip pockets.
- **Fix:** Keep the eye and mouth regions out of the automatic step, check eye opening width and the valence at the mouth corners before a render, and compare the section across the commissure with the face before the change.

## R053 A part or section line judged as a line, not as the strip of scalp or groove it leaves in the side and front views

- **Seen:** 4 rejections on the low ponytail bangs (2026-12-13 19:19Z to 22:51Z, 3 by John). Scalp showed in triangles at the front of the centre part, with the hair near it clumped and standing off the skin (19:19Z), and still showed in patches either side of it in the next round (20:21Z). The fringe's section line read as a dark groove from the crown to the ear in the side view, with strays across the eyes (22:33Z), and as a pale streak down each side to the temple in the next round (22:51Z).
- **Spot:** The diff moves the part, the fringe's section line or the root density along it, and reports the line's own coordinates.
- **Fix:** Print the scalp cells with no root within 3 mm of the part and of the section line, compare root density across the line with 5 mm on either side (refuse a step over about 25%), shade the exposed scalp at the hair's own tone, and look at a close crop of the part from the front and of the section line from the side before the first render, not the whole head.

## R054 A hair renderer fix judged on one colour or a magnified shot

- **Seen:** 3 rejections on the creator's coverage renderer (2026-12-13 10:18Z to 2026-12-14 08:50Z, 2 by John). Brown hair read as speckle at the live 1x scale while the 2x review shots hid it (10:18Z). Alpha to coverage made thin hairs vanish, then a pale ghost, because the same sample mask served every alpha and the layers did not accumulate (10:26Z). The coverage renderer's tail came out paler than the strand-LoD page (red 127 against 102, 11:59Z), and in the low pony r63c it was washed out in every colour: ginger luma 0.265 against 0.174, black twice as bright, strand contrast 0.16 against 0.47 (08:50Z).
- **Spot:** The diff changes how the hair is blended, sampled or layered and shows one colour at review size.
- **Fix:** Render the old pass and the new pass on the same groom for black, dark brown, ginger, blonde and grey at the live 1x size, print tail luma, saturation and strand contrast beside the reference render, and refuse a tail brightness more than about 10% off or a strand contrast under half the reference.

## R055 A change wider than the words John used, or the wrong reading of them

- **Seen:** 3 rejections on the low ponytail bangs (2026-12-14 00:35Z to 04:49Z, all by John). The outer fringe locks laid back over the side seam were "moved poorly" (00:35Z). Fanning the side locks back over the ear and reshaping the whole curtain made it worse, when John wanted only the front hair changed to hide the ear in the front view (04:41Z). "Go back except like this outer lock fall and regrow to full length" was read as regrowing only the outer bangs on top of the r38c cuts (04:49Z).
- **Spot:** The diff touches more locks, layers or views than the message names, or restates the instruction in different words from John's.
- **Fix:** Before the build, write the instruction as a list of the named locks, the view and what stays as it was, count the locks the diff moves against that list, and refuse a diff that moves more than the list; when two readings fit, render the narrower one and name the other in the reply.

## R056 A blink or lid motion judged by the open pose, not by the skin at shut

- **Seen:** 8 rejections on the eyelid blink (2026-12-19 05:20Z to 08:47Z, 1 by John). Each round fixed the open pose and left the shut pose broken: 99 percent of the upper plate over 3 percent strain (05:20Z), a dark crease slot and vertical striations at shut (06:31Z), skin stretched to twice its length at shut (06:43Z), a ragged rolled lip at the fold's edge (07:36Z to 08:05Z), and a triangle where the crease groove rose to 15.6 mm mid-lid (John, 08:47Z).
- **Spot:** The diff changes how the lid, crease or fold moves (plate turn, tied skin, rolling loop, bending) and reports the open pose or one strain figure.
- **Fix:** Before a render, print per-column strain and crease height above the lashes at open, half and shut, check that the crease stays at its open height (8 to 10 mm above the lashes, bound to the levator) in every column, check that no edge stretches past about 15 percent, and look at the shut pose from the front and side. If two rounds in a row leave a shut-pose fault, stop and show John the section cuts.

## R057 Lashes rooted by a search for the lid edge instead of from tagged lash rows on the lid

- **Seen:** 8 rejections on the solved face's lashes and margin (2026-12-18 13:12Z to 2026-12-19 00:31Z, 4 by John). Lashes began at the front of the margin with a pink band behind them (John, 13:12Z). Projecting the lids onto the solved head's triangles tore and folded the mesh at the margin (15:18Z to 15:37Z). Lashes crossed the eye and rooted mid-margin because the page found 0.1 mm of the 2 mm margin (00:31Z). John also named lower lashes too long, too dense and too straight (14:40Z, 18:05Z, 18:09Z).
- **Spot:** The diff moves lashes, the lid margin or the lid mesh on the solved head and reports the lash count or the margin's own coordinates.
- **Fix:** Root the lashes on rows the eye build tags (wet row, lash row, corners), check the exit angle against the margin so no lash crosses it in view, count lashes per lid third against the photo (lower about 45 for the Warden, inner third sparser), and render front, 3/4 and side at close range before sending.
