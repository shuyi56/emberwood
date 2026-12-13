# The one mannequin

Every hair tool takes its head and body from here: the Face Creator's head on the Blender body (John 2026-12-13:
"Delete all the old mannequins single source of truth", "Fit the head to our actual body", "The blender body").

| File | What it does |
| --- | --- |
| `mannequin.py` | Builds the set: `python3 tools/mannequin/mannequin.py build [OUT]` (default `/mnt/project-files/mannequin`, about 5 s cold, cached stages). The head is named once (`HEAD_MESH`, or `EMBERWOOD_HEAD_MESH`), the body once (`BODY_BLEND`). Python tools import it: `MQ.body_table()`, `MQ.bodies(head_json)`, `MQ.ring_body()`, `MQ.head_json()`, `MQ.body_npz()`. |
| `blend_export.py` | Stage 1, inside bpy: the .blend's Skin body, Neck, hands and Head shape at the idle frame. |
| `neck_sheet.py` | The neck seam's contour sheet (midline, coronal cut, two sections) from a build's caches. |
| `nape.py` | The creator head's nape and skull base laid onto the Blender neck, moving points only (the slider blend shapes stay bound); writes `head-nape.npz`, `nape.json`, `nape-sheet.png`. |
| `apply_creator_table.py` | Writes the radius table into the Face Creator (`MANNEQUIN` in `face-creator.html` and `main.js`). |

Outputs: `head.json.gz` (creator-format head, ears, and `bodies.mannequin` the radius table), `body.npz` (the body as
rings round its axis, metres: the layout the curtain tools' `body_map` reads), `body-mesh.npz` (the true skin, neck
and hands, metres), `fit.json` (landmarks, transform, neck sections), `neck-sheet.png`.

## The fit

The creator head is scaled so its height, menton to vertex (the chin found as `female.neck_joints` finds it: the lowest
point at the front near the middle), equals the Blender body's head height, the unit its proportions were built from
(`blender/sorceress_pendant/anatomy.py`: H = 9.39, figure 7.5 H, Richer's canon). The chin goes on the body head's chin,
centred across, mid-depth at mid-height on the body head's. The body is then expressed in the head's frame (HH,
`M_PER_HH` 0.219 m, the creator's `NOSE_LIFE.head_h`).

On the sculpt-base head (`curtain-bangs/headmesh.json.gz`): 9.258 units per HH, 23.7 mm per design unit; width and
depth agree with the Blender head to 0.2% and 0.06%, the cranium within 3 mm (median).

What the old copies got wrong: the creator's `MANNEQUIN` table (and everything built from it: `curtain-bangs/body.npz`,
`head-blender.json.gz`, `render.py`'s body) took the same Blender body to head heights by `HEAD_H` 8.6 instead of the
head's measured 9.39, so the body stood about 8% too large for the head and its shoulders about 38 mm too low.

## Swapping the head

Set `HEAD_MESH` (or `EMBERWOOD_HEAD_MESH`) to the new head's export and rebuild; every tool follows. The retopology
head (`face-sculpt-study/wrap/subdivided_o29_clean.npz`) takes `nape.py` first: its back, like the old head's, drops
straight from the occiput to an open stump about 40 mm behind the body's neck.
