# Curly hair with lifted roots: retrospective (PR #139, 2026-12-17 to 19)

John accepted the teased-needle finish on the grown bevel (#573). Full write-up: `docs/hair/curly-lifted-roots.md`
(sections 6 to 9).

## What was built

- A Kirchhoff lock study (`curly_roots/curly_study.py` on the Rust `tail_lock_rods`): lift as a clamped exit angle,
  curl or the creator's wave as a helix rest, root-length noise, an optional per-root length field and lock cohesion.
- A field-aware curtain (`curtain.py`), a second whorl in the root pattern, scalp-rooted drawn hair that keeps each
  rod's wave, eye cut and pull-aside.
- Blender drawn hair with a hand declump (`blender_declump.py`), finishes (soft blunt, tease) and a side mirror.
- A grown bevel (`length_field.py`) and a saved, importable root profile (`root_profile.py`).

## What failed and why

| problem | cause | kind |
| --- | --- | --- |
| bare crown spot | every drawn hair grew from its rod's root point; nothing rooted between rods | modelling |
| the wave vanished in the drawn hair | blending rods (and Blender's Interpolate at 2 neighbours) averages waves of different phase | modelling |
| forked rope ends | the drawn-hair clumps, not the rods; cohesion in the solve treated the wrong layer and was too much | modelling, diagnosed late |
| flips at the shoulder | the length: 324 locks landed on the shoulder top and ran 32 mm past it (the stylist's kick-out length) | modelling (length), not solver |
| the cut bevel left 20 flips | those locks were deflected above the contact, by the neck slope; a cut at the contact cannot reach them | modelling: fix upstream, at the root length |
| wrong head once | the creator export's head (935 roots) was used instead of the study head (1061) | process |

## Numbers that mattered

- Field cut against a hard section: neighbour spread p95 31.7 -> 19.9 mm, length jump 171 -> 80 mm.
- Flipped ends past 150 mm out: base 10, cut bevel 6, grown bevel 0.
- Needle tips: neighbouring tip gap 1.9 -> 0.4 mm. Full solve 734 s; Blender build 8 to 10 s; render about 70 s.

## Checks that caught or missed problems

- Caught: the bare-cell gauge (children per mm), the lock-end map (tip positions coloured by neighbour gap), the
  shoulder-contact count from the body field, the mirrored-root distance to the scalp.
- Missed at first: the per-rod tip spread did not measure the forks, because Blender's clumps pick clump centres by
  distance, not by rod. The lock-end map and close-up crops found them.

## Do differently next time

- Find which layer makes a fault (rods, drawn hair, render) before changing the solver: render the rods' own ends
  and the drawn hair's separately. Cohesion cost a 14-minute solve and a round for a drawn-hair fault.
- Fix a length fault with a length field at the root and a re-solve, not a cut: a cut cannot reach what bent above it.
- Wait on the queue by pinging it, not on the done notice: one notice never came and cost John seven minutes.
- Save the root profile as soon as a look is accepted, so later styles import it instead of re-deriving it.
