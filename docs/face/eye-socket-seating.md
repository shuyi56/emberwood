# How the eye is seated and the socket carved (reading, 2026-12-12)

Measured on the guide head with `tools/gauges/face/base_eye_section.py` (section through the pupil, eye frame: x from the
pupil with the nose negative, z forward of the eyeball's centre).

| Rule | Source | Number | Ours |
|---|---|---|---|
| Ball's equator to the lateral / medial orbital margin | Stephan and Davidson 2008, J Forensic Sci, Table 3 | 4.0 / 7.0 mm | 4.9 / 7.9 mm |
| Cornea ahead of the lateral rim | EyeWiki, Exophthalmometry (white women) | mean 15.4, normal to 20.1 mm | 15.4 mm |
| Outer corner medial to the lateral wall | Stephan and Davidson 2008 | 4.5 mm | 4.5 mm |
| Inner corner lateral to the medial wall | Stephan and Davidson 2008 (2 to 5 mm in the Springer 2015 review) | 4.8 mm | 7.25 mm |
| Corner to corner as a share of orbital breadth | Stephan and Davidson 2008 | 74 % | 68 % (25.25 of 37 mm) |
| Inner corner in depth | Hibbert Medical: the tendon's posterior limb "holds the medial canthus against the globe"; PMC3566239: the lids leave the ball only at the tear lake | no number found | 12.5 to 13.9 mm forward of the ball's centre (the cornea's apex is 13.2); skin 5.9 to 6.9 mm over dacryon |
| Tear duct further forward than the outer corner | Proko, How to Sculpt the Eye (instructor notes) | rule | holds (12.5 against 3.6 mm) |

Read: the ball is seated to the sources. The nose side of the socket is not carved: the inner corner stands 2.5 mm too
far from the wall and 4 to 8 mm too far forward, so the lids leave the ball 7.0 mm from the pupil and only 1.15 mm of
white shows on the nose side. A local move of the corner (inner_corner.py, rejected 691) leaves the wall in place and
makes a pit. No measured depth for the inner corner was found: any depth used is EXPERIMENTAL until one is.
