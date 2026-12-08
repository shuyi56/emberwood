# The updo's front and framing locks: retrospective (b26 to b56)

The Warden's messy low bun, the front and the two face-framing locks, built in Blender's hair curves from the
reference model's cards (CliffUnderside, "Messy Low Bun Female Hairstyle", CC BY 4.0). John accepted b56 on
2026-12-08 ("save this hair and the originally built bun then merge"). The tool lessons are in
`docs/hair/blender-hair-tools.md`; this file is about the process.

## What was built

- The front: the cap's own hair lifted in place (a half-off-base lift on a 35 mm round brush, R 17.5 mm by the
  part), rendered as its own part at clump 0.2.
- Two framing locks drawn out of the front hair along John's drawn line (her right) and its mirror (her left), each
  grown with Interpolate Curves from the lifted hair at the root and from 5 lock guides further down. Two clump
  levels (12 mm, then the reference's 4.5 mm wisps), long-wave noise and a random trim finish them.
- The loose wisps behind each lock are the reference's loose cards; her right's are her left's, mirrored.
- The bun is the one built at the start, from the reference's cards and settled on her body's neck. The front work
  did not touch it.

## What failed, and why

| Rounds | Fault John saw | Real cause | Kind |
| --- | --- | --- | --- |
| b27 to b33 | lift reads as a slab; hair hanging inside the curtain | hairs computed one by one; mesh-island parting let children take guides across the part | modelling, solver |
| b35 to b45 | lift not smooth; bangs not joined to locks | each hair lifted by its own root's radius: a ragged, hollow cloud (envelope roughness 2.5 mm against 1.1 to 1.8) | modelling |
| b46 to b50 | locks read as paper, a rope, then all flyaways | strand radius 2.75 times real; every hair a copy of one line; 12 wisps fanned 15° (the spread across all the face cards, wrongly used inside one lock) | modelling |
| b51 | "get the added locks to agree with the rest of the hair" | lock guides left the root 61° off the lifted hair beside them | modelling |
| b52 to b53 | braided look at her left temple (raised twice) | her left's roots ran 50 mm down the temple; the guides climbed to the line's start and folded back, a 5 to 10 mm hairpin (d15) | modelling |
| b53 to b55 | fuzz behind her right lock (raised three times) | 128 inner-layer hairs at her right sideburn followed a hanging reference card past the jaw, a 12 x 25 mm slab of fine hair (d16). b54 removed the wrong layer | modelling |
| b54 | "you made the right side worse" | unseeded skin sampling: every rebuild moved both locks up to 23 mm | pipeline |
| b55 | "bad twist" at the part | guides paired to roots by distance from the part but spread across the lock by a fixed offset, so they crossed in their first 20 mm (d17) | modelling |

None of the faults was tuning. Each one was an upstream structure: roots, guide pairing, which layer, or a random
seed.

## The numbers that mattered

- Lock hair against lifted hair, median angle at 5, 15, 30 and 50 mm: 61°, 44°, 37°, 40° (b51) to 8°, 26°, 6°, 18° (b52).
- Her left lock's guide climb above its root: 23 mm (b52) to 2 mm (b53). Turn radius at the temple: 39 mm to 75 mm.
- Inner-layer crossings of a cheek-level cut, her right against her left: 1,216 against 0 (b53) to 374 against 0 (b55).
- Two builds from scratch: up to 23 mm apart (b54) to 0.0 mm (b55).
- Net rotation of the guides' spread along her right lock: 20° (b55) to 6° (b56).

## Which checks caught it, and which missed

- **Caught:** guide plots in front view (hairpins, crossings); cheek section cuts by layer (the fuzz's real layer);
  rendering each part alone; building twice and comparing.
- **Missed:** the front view alone (the hairpin and the twist show in the 3/4 views); a crossing count in front view
  (guides on top of the head overlap in projection without crossing; use the order across the lock in 3D instead);
  a tight-turn fix by smoothing (the push off the skin restores the corner).

## What to do differently

1. Seed every random source and build twice before the first round. A pipeline that does not repeat makes every
   later diagnosis wrong.
2. When John circles fuzz or a fault, render each part alone and cut through it before removing anything.
3. Plan guides and roots together. Order roots across the lock, start each guide at its own root, and never join a
   guide to its line above its root.
4. Grow styled hair from the hair beside it (Interpolate from the lifted hair), not from separate guides that only
   meet it at the root.
5. Say which side in screen terms as well as hers. "Left" in John's notes is the screen left.
