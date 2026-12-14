# Standard hair profile: guidelines for roots and lift

Every hairstyle starts from this profile. A style changes only what differs from it (part, lift level, lengths, wave),
in its style file, with a flag and a source. Units: 1 HH = 219 mm. Figure: `guidelines.png`.

## 1. Roots (where hair grows, how dense, which way it leaves) — already sourced in `scalp_field.py`

| Rule | Value | Source |
| --- | --- | --- |
| Hairline | trichion 66.9 mm above nasion, 51.3 mm above glabella | Karaca Saygili 2016 [KS16] |
| Temporal point | nose tip through pupil, crossed with earlobe to hairline midpoint | Wu 2025 [W25] |
| Transition zone | 20 mm behind the leading edge (1-hair units, then 1-2) | [W25] |
| Density, hairs/cm² | front 153.9, vertex 162.6, sides 133.2, back 160.1 | Leerunyakul 2020 [LS20] |
| Hair spacing | 0.8 mm (1/sqrt(density)) | derived from [LS20] |
| Guide spacing | about 4.5 mm, each guide about 32 hairs | groom.py budget (76.6k hairs) |
| Exit angle off the skin | 15° front hairline, 12.5° sides, 35° mid-scalp | Park 2023 citing Unger 2004 [P23]; [W25] |
| Exit angle ramp | rises across the 20 mm transition zone | [W25] |
| Whorl | right of midline, clockwise | Schmidt 2008 [SDK08]: 70.8%, 83.9% |
| Frontal skew | 22.2° left-right difference | Kim 2025 [K25] (male data, until a female figure) |
| Still EXPERIMENTAL | whorl offset 15 mm, radius 20 mm, temples 30° back, ear clearance 4 mm, nape z 0.30 | none yet |

Root rule: sample roots evenly by hair count (not by mesh vertices), use a 2.5 mm step along the strand for the
first 45 mm so the lift is held by many segments, then 10 mm.

## 2. Lift (how high the hair stands before it lies down)

One curve for every level: height off the skin **h(s) = T(1 - (1 - s/L)²)** for s < L, then T.
T is the height the hair settles at, L the length over which it gets there. It leaves the skin at atan(2T/L)
and its tightest bend is L²/2T.

**Natural (unstyled, "off base").** T is the hair stack under it (6.6 mm on top, from the rod solve with packing
0.165). L = 2T / tan(exit angle), so the hair leaves at its follicle's exit angle. Check: at 35° this gives
3.0 / 5.1 / 6.6 mm at 5 / 10 / 20 mm, and the independent rod solve of the natural part gave 3.2 / 5.1 / 6.6.

**Styled levels: salon base control.** A blow-dry or roller set lifts the root by where the brush sits on its base
(Zoltan, eHair College lesson 5): off base 45°, no lift; half off base 90°, moderate, the usual default; on base
135°, maximum.
- Brush radius r = 19 mm (1.5 in round brush, the value bangs_flow and groom already use).
- **Half off base (the standard lift):** T = T_nat + r = 25.6 mm.
- **On base (full lift):** T = T_nat + 2r = 44.6 mm.
- Styled L = sqrt(2 T r): the bend is never tighter than the brush it was dried on. This gives leaving angles of 59° and 65°.
- The set holds fully over the first 20 mm and is gone by 45 mm (Iben et al. 2019 soft constraint, as in hang_rods).

Cross-checks: half off base gives 22.3 mm at 20 mm along the hair. The approved wavy lift "A" was 22 mm, and John's
lift photo reads 15-20 mm beside the part and about 30 mm at the temple.

**Where the lift applies:** the top section, from the part to the crown, at full strength. It blends to natural down
the sides and back, where hair leaves at 12.5° and falls (DRAFT: blend by skin normal, full above n_z 0.5, natural
below 0.25). The nape is always natural.

## 3. Mechanics that bound every profile

- Bending length of one hair is about 4.5 cm (groom.py; Goldstein, Warren & Ball 2012: about 5 cm, E about 4 GPa,
  79 µm). A lone hair holds a shape over only this length, so lift past it must come from the stack or the set, not
  from rest curvature.
- No node inside the skin. Minimum 1 mm clearance.

## 4. Checks the profile must pass (gauges)

- Height off the skin at 5 / 10 / 20 / 40 mm, by region (top, sides, back, hairline), against the curve above.
- Leaving angle against the exit angle (natural) or the level's angle (styled).
- Tightest bend never under r (styled) and no kinks (bend radius under 5 mm).
- Rank kept beside the part. No crossings of the midline. Hairline gap gauge: no bare cells.
- Clay drafts front, side, back and 3/4, plus section cuts through the top at 3 heights.

## 5. How styles use it

A style file names a level (`lift: natural | half_off_base | on_base`), and overrides T or r only with a flag and a
source. Existing styles stay as they are until John asks to move them onto the profile.

### Symmetry correction for a centre-parted, styled section (John 2026-12-13)

The roots keep the natural frontal skew ([K25], 22.2 deg left to right; on the accepted rest field, mirror pairs on
the front differ by 16 deg in heading). That is right for hair left as it grows, but not for a section a stylist sets:
a brush and dryer "train" the shaft's direction, and the growth pattern only comes back with new growth
(hairfinder.com, *Strong root growth patterns*). On the low ponytail's fringe, the skew left the two sides 16 to 21
deg apart: the left side ran nearly parallel to the pulled-back hair and blended, while the right met it at an angle
and read ragged and thinner. The section's guide counts differed too (76 against 69), because the groom's roots are
not mirror-placed.

Rule: a style that parts a section at the centre and sets it (a curtain fringe, face-framing locks) builds that
section from one half, mirrored across the midline: `standard_profile.symmetric_set(lines)` (the character's right
half, x < 0, by `SET_SYMMETRIC_SIDE`). Apply it to the section's start lines, before any hang or solve. Hair that is
not set (pulled back under a tie, worn loose as it grows) keeps the natural skew. The accepted rest field
(section 6) stays the natural growth state.

## 6. Settling the profile (accepted 2026-12-13)

John accepted the **full Blender settle** of the drawn lines as the standard profile's rest state ("full blender looks
right"). The pipeline:

1. `python3 tools/hair/standard_profile.py HEAD OUT --quick`: the drawn, un-hung lay (stack stage, λ x T plus lift).
2. `python3 tools/hair/blender_settle.py --export OUT/cache/stack-*.pkl LINES.npz`, then
   `python3 tools/hair/blender_settle.py LINES.npz HEADMESH BODY SETTLE_OUT`: Blender 5.3's bundled Hair Dynamics
   (XPBD rods, Physics mode), roots attached to the decimated skin, ears and body capped as colliders, lines at
   7.5 mm, 100 substeps, 80 frames (22 min for 2,014 guides, cached; at rest: largest step 0.39 mm a frame).
3. `python3 tools/hair/settle_sheet.py HEAD OUT SETTLE_OUT/settled.npz SHEET` for the gauges, then `density_heat.py`
   and `render_layers.py`; judge the look with child hairs (`render.py` on the settled groom, 30,000 children), never
   with the guides drawn as rods.

Accepted files: `/mnt/project-files/hair-rebuild/standard-profile/blender-head/accepted/` (settled.npz, groom.npz,
renders, heat map, gauges). Numbers: top off the skin 3.5 / 7.0 / 12.9 / 17.6 mm at 5 / 10 / 20 / 40 mm (drawn
20.4 at 40), stretch 0.5% median, 0 bends under 5 mm. Known: the front hair slides forward off the shoulder and
stacks at the jaw inside the curtain (90th percentile 10.8 to 12 mm thick against a 5.3 mm median), because the
solver has no hair-on-hair contact; John accepted the look with it.
