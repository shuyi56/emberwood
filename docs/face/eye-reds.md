# The eye white's reds (2026-12-12)

John: "work on proper shader map for reds in the eye". Built as one albedo texture for the eyeball
(`blender/face/sclera_tex.py`), read by Blender through a uv chart about the gaze axis (`skull_build.sclera_material`).

## Measured on the reference (John's close-up, Wikipedia "Human eye")

`python3 tools/gauges/face/sclera_reds.py photo ...` (scale from the iris, 11.7 mm = 574 px, 49.1 px/mm; the opening traced by
hand). Front-view distance from the pupil's axis; a*, b* CIELAB of the white with its vessels removed (0.6 mm median).

| ring (mm) | nose a* | nose b* | nose vessel cover | temple a* | temple cover |
|---|---|---|---|---|---|
| 6 to 7 | 3.3 | 3.0 | 0.8 % | 2.3 | 0.0 % |
| 7 to 8 | 4.0 | 5.8 | 1.7 % | 2.2 | 0.3 % |
| 8 to 9 | 6.3 | 8.1 | 3.7 % | 3.7 | 0.3 % |
| 9 to 10 | 9.8 | 10.1 | 4.4 % | 11.1 | 0.0 % |

Vessels against their white: L* -3 to -10, a* +4.4 to +5.6; skeleton widths p50 58 um, p90 91 um (the photo's blur
widens them).

## Sources

- Murphy et al. 2007, Eye 21, "Limbal and bulbar hyperaemia in normal eyes" (121 eyes, CCLRU grades): nasal 2.3,
  temporal 2.1, inferior 1.7, superior 1.6. Used for the upper and lower quadrants, which the photo's lids hide.
- PMC4591084 (conjunctival microvessels): 5 to 70 um, mean venule 30.4 um; arterioles to venules about 1 : 2.
- PMC5811746: posterior conjunctival vessels come from the lids' circulation; anterior ones from the limbal arcades.
- Murray's law for the widths at a fork.

## The map against the photo (same gauge, map drawn front-on at 49.1 px/mm)

| ring | cover photo / map | vessel dL* photo / map | vessel da* photo / map |
|---|---|---|---|
| nose 7 to 8 | 1.7 / 2.4 % | -6.1 / -6.3 | 4.8 / 5.3 |
| nose 8 to 9 | 3.7 / 5.2 % | -6.8 / -7.4 | 5.6 / 5.4 |
| nose 9 to 10 | 4.4 / 6.4 % | -3.2 / -8.0 | 5.1 / 5.7 |
| temple 7 to 9 | 0.3 / 0.1 to 0.5 % | -6.6 / -5.1 | 4.5 / 4.5 |

Widths p50 41 um, p90 81 um (photo 58, 91). Gaps: the map's vessel cover on the nose side is about 1.4 times the
photo's; the white at the limbus keeps the accepted cream (a* 0.5, b* 7.4 against the photo's 3.3 and 3.0), and only the
photo's rise outward is added. Five calibration rounds; stopped there.

EXPERIMENTAL values (set by eye against the photo): the tortuosity (wiggle 0.4 rad over 0.6 to 1.2 mm), forks per mm 0.45,
how far branches stop (6.8 to 9.8 mm).
