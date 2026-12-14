# Low pony bangs: long outer locks (rounds 40d to 53)

Draft scripts from the session of 2026-12-14 (John's corrections, one per round), each reading the previous round's
lines from /tmp/tuck and writing the next. r40d (fringecover --full, outermost 6 bangs a side) is the base.
r43 cut the frame wisps to the outer line and fanned the long locks over the ear; r44 front-view outer edge;
r45/r46 follow the orange bang guides (IDW of 4) and layer 2 mm inside them; r47 face-outline hug;
r48 swing doubled; r49-r51 neck swing and drop; r52 turn back in onto the shoulder; r53 helix (Hilbert companion).
cfig.py and helixfig.py draw the line sheets. Rendered: r52 (bangs-r52/blender).

## Curve tool (round 54)

`curve-tool/index.html` (published as the "Lock curve tool" artifact) shows the r54 long locks on the bare mannequin, with the head
hiding what passes behind it. Drag the turning points and set each segment's Richards ease (k, nu, t0); Copy settings
gives the ring JSON that r54.py's KEYS/ring read. `curve-tool/prep_tool.py` rebuilds the backgrounds and data from r54.

## Rounds 59 to 63c (2026-12-14): side offset, export, even gather

- **Curve tool r59-r61b.** Locks end at `end_z_mm` (-60); the +x side's big S (keys 1 and 2) sits `phase_mm` lower
  (3 mm). Export file / Copy settings / Import file / Import pasted. Each lock below key 0 is the ring's Richards
  curve plus its offset from its side's mean, eased in over 10 mm (rebuild, not offset: see the techniques doc).
  `settings/r61.json` is an export; `r61.py SETTINGS BASE OUT` applies one to the line data.
- **r62.py** r54's long locks with the +x big S 3 mm lower (points slide down by phase * w(z), w eased in over 20 mm
  below key 0 and out to r54's end key). Rendered #537.
- **r63.py** the +x long locks mirrored from -x (pairs 43-119, 73-149, 44-120, 40-116, 31-107, 55-131; 151 back to
  the fringe). Rendered #538: no change in the children's spread.
- **r63c** `DIR/lock_mirror.json` makes `lpb_blender_render.py` replace the +x long-lock children with the -x ones
  mirrored and given the same offset. Rendered #540 (accepted look), exported to the Face Creator
  (bangs-r63c/creator).

Techniques and lessons: `docs/hair/low-pony-bangs-locks.md`.
