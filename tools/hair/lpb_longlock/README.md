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
