# Standard hair profile and its settle: retrospective (2026-12-12/13)

John accepted the full Blender settle of the standard profile's drawn lines. This covers what was built, what failed
and why, the numbers, the checks, and what to do differently.

## What was built

- `tools/hair/standard_profile.py`: standard roots (scalp field, guides 4.6 mm apart by hair count) and standard
  lift, drawn as guide hairs; the stack lay (height = λ x T, lift as a raised floor); cached stages; a hang_rods solve
  stage (`--solve`) that was not accepted.
- `tools/hair/blender_head.py` (since replaced by `tools/mannequin/mannequin.py`, the one mannequin): the Blender hair head and mannequin as a creator-format head.
- `tools/hair/blender_settle.py`: the settle with Blender 5.3's bundled Hair Dynamics (`pip install bpy`); options
  `--hold-z` (head held as drawn, only the hang settled), `--set NAME=VALUE`, `--no-ears`, all for tests.
- `tools/hair/settle_sheet.py` (drawn against settled on the same gauges), `tools/hair/declump.py` (a hand spread of
  a piled band), `render_layers.py --layer all`.

## What failed and why

| Attempt | Result | Cause (tuning, modelling or solver) |
|---|---|---|
| hang_rods on the drawn lines, rounds 1-3 | 430 root bends under 5 mm, top lift 21 -> 8 mm at 40 mm, never at rest (step 1.4-2.6 mm a pass) | Solver: a Laplacian bend step with 2 pinned nodes cannot carry the moment of 300 mm of hair; its 5 mm fill grid cannot see a 4.6 mm layer (fill max 0.073 against 0.126). The rest shape changed nothing |
| Blender Hair Dynamics at its defaults | long hair stretched 2x, then 7% at rest (p99 26%) | Solver use: an XPBD chain of 70 points does not converge at 10 substeps. 7.5 mm points and 100 substeps: 0.5% (Macklin et al. 2019, small steps) |
| Body and ear colliders as given | hair thrown 1.4 m | Modelling: open meshes (384 and 200 boundary edges) have no inside; capped with holes_fill |
| Front hair after the settle | slid forward round the temple, a lock inside the curtain at the jaw | Solver: no hair-on-hair contact; friction acts only on the skin (0.6 changed nothing), so the hang pulls the hair taut along the shortest path |
| Hand declump of the band | 95th percentile 8.8 -> 6.9 mm; the inside lock unchanged | It spreads in angle; the inside lock was 88 guides layered 21 mm deep in a 3° slice |
| Holding the head on the region | lock gone (p90 6.5 mm) but a seam and a ragged hem where held met settled guides | Modelling: two states side by side |
| Lift kept above the parietal ridge only | worse (lock p90 12.5-14.5 mm, strands across the brow); reverted | With less lift the hair lay lower and slid further |
| "Messy comb round" | it was the render: 2,014 guides drawn as rods | Check: render with child hairs before changing physics |

## Checks that caught or missed problems

- Caught: the stopping rule (twice: hang_rods, the comb-round rounds); turning each force off on 120 guides (gravity
  folded the roots); the subset settle (Blender has no hair-on-hair, so a subset settles exactly as in the full run:
  every region test took 2-3 min instead of 22).
- Missed: my first diagnosis of the jaw lock blamed the drawn fan; measuring the same guides in the drawn lines
  (61-96°) against the settle (46-65°) showed it was the settle. Measure before and after on the same guides first.
- Missed: judging the comb round on guide renders. Use child hairs for any look judgement.

## Do differently next time

- Start a settle with Blender's Hair Dynamics, 7.5 mm points and 100 substeps; cap open collider meshes.
- Test a region by settling only its guides (independent in this solver).
- Render with child hairs before calling a shape messy.
- Hair-on-hair contact is the missing piece for held lift and for the jaw lock; add it (the inner hair settled first
  and used as a collider for the outer) only if John asks.
