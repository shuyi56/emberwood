#!/usr/bin/env python3
"""The eye region generated from its parameters: new geometry on the eyeball, not a warp of the old lids.

    python3 tools/solvers/face/eye_region.py GEO.json OUT.json [--side 1|-1] [key=value ...]

GEO.json is tools/face-creator/dump-geo.cjs's dump. OUT.json holds one mesh {v, f} in mm (the head with the old eye
region cut out, the generated ring stitched in, the lacus at the inner corner) and the eyeballs, for
tools/gauges/face/mesh_clay.cjs and lid_standoff.py. EXPERIMENTAL: one eye, clay only, not in the page yet.

Why: lid_seat.py slid the old lids to the sourced outline and they tore (moves of 4 mm round the ball, 15 mm at
worst; the inner corner has no lid at all on this head). Here every vertex is where a parameter puts it.

The frame is the eyeball: centre c, z forward, e_r(theta) out from the pupil centre in the face's front plane
(theta 0 toward the ear, 90 up). Round the ring (2 degrees a column), each column is one path in the plane (rho, z):
  1. wet point on the opening's outline (lid_seat.outline: width, corners, MRD1, MRD2), on the eyeball, or past the
     ball's edge at the inner corner on the lacus plane (the caruncle's seat);
  2. margin MARGIN thick square to that surface, with a rounded lip;
  3. the lid on the surface's shell for the platform, MARGIN easing to lidThick;
  4. the fold: its underside rises from the crease at the platform's end for foldThick, then its edge, a roll of
     skin 1 mm in radius, turns toward the brow (foldThick is how far the fold stands off the lid: E);
  5. one curve from the roll's top through the hollow to the rim's skin, arriving along the face's own slope; the
     eyeball plus the lid is its floor.
The build is staged, and each stage is solved as one sheet (lid_shell.relax_soft), never a curve per column:
  STAGE ONE, the hollow, knows the eyeball, the rim, the brow and the nose and nothing of the lids. One sheet runs
    from a ring on the eyeball under closed-lid skin, over the fat pad (held to it) and the rim's tissue (a contact),
    through the rim's skin (pinned to eye_hollow's curve itself) and out BLEND mm over the nose's wall, the brow ridge,
    the cheek and the temple, where it is clamped to the face as it is. Cached in OUT's folder (cache/hollow_KEY.npz,
    keyed on the head, the side, the hollow's parameters and the code): about 3.2 s built, 0 s loaded. stage=1
    writes the hollow alone to look at.
  STAGE TWO, the eye, solves the lids into the hollow as built: the tarsal plate pinned on the eyeball and cornea with
    the crease a hinge, the hollow pinned from just inside the rim outward, and the skin between lying on the hollow
    and dipping to the crease over CREASE_SOFT mm. About 1.4 s; a change to the opening or the lids reruns only this.
Steps 4 and 5 above are no longer built (foldThick, hollowUp and hollowLo do nothing): the fold is the hollow's fat
pad meeting the crease.
The rim is the skull's: the bony orbit rim placed round the eyeball from CT (RIM_OUT, RIM_BACK below), with the soft
tissue's depth over it (RIM_TISSUE). That ring of skin is the region's outer edge, and the face outside it is brought
to it over BLEND mm. Above the eye the bone leans forward from the rim's edge to the brow, so the skin stands
depth / cos(lean) ahead of the edge; the lean is solved so the brow's skin is browAhead in front of the cornea at
browUp above the pupil. The eyeball itself comes forward eyeAhead (this side only, until the other eye is built).
The parameters, bounds and sources are lid_seat.FREE, plus eyeAhead, browAhead and browUp here. The fixed values and
their sources are the constants below (E = experimental). The repo's own skull (blender/face/skull_landmarks.orbit)
has this rim wrong against both CT studies: its upper rim is 4.6 mm in front of the cornea (measured 6.3 behind), its
lower rim 3.4 behind (12.4), its ear side 15.4 behind (17.9). It is not changed here.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lid_seat as LS  # noqa: E402
import lid_shell  # noqa: E402
import eye_hollow as EH  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast as _fast  # noqa: E402      (rays in Rust when face_rs is installed: face_rs/README.md)

# The orbit's bony rim against the eyeball, at the ear side, above, the nose side and below (theta 0, 90, 180, 270):
RIM_OUT = (4.6, 3.7, 7.6, 6.6)       # mm, the rim outside the eyeball's circumference seen from the front: Eckstein et al. 2011 (Arch Facial Plast Surg 13: 51, PubMed 21242432), CT, 15 orbits
RIM_BACK = (17.9, 6.3, 5.8, 12.4)    # mm, the rim behind the cornea's apex: Kim et al. 2017 (PMC5386925), CT, 71 women aged 20 to 30 (Eckstein: 20.6, 4.6, 5.9, 12.6)
RIM_TISSUE = (5.0, 5.4, 3.7, 9.4)    # mm, soft tissue over it: De Greef et al. 2006, women 18 to 29: mid lateral orbit, supraorbital, lateral nasal, suborbital
KEEP_IN_RANGE = 1      # 1: the brow and the rim's skin move only if they are outside their source's range; 0: every side to its source's mean
RIM_UP_FOLLOW = 1.0      # above the eye the rim's skin follows the brow's soft tissue (1) or bone plus tissue at the bony margin (0): see build
FACE_BLEND = 25.0      # mm (E) outside the rim over which the rest of the face (temple, cheek) is brought along with the rim's skin, so the move is a slope of a few degrees and not a step (2.8 mm over 8 mm was 19 degrees)
GAZE_DIST = 866.0      # mm: the viewer the eyes meet, the Face Creator's front camera (34 page units); 30.6 mm half spacing gives 2.0 degrees inward each
GAZE_PAINT_UP = 5.2      # degrees: the creator paints the pupil 0.96 mm above the cornea's apex (22 px of an iris 133.5 px = 5.85 mm in radius, rendered along the eye's axis), so the ball turns down by that to bring the pupil onto the gaze
EYE_AHEAD = 1.7      # mm the eyeball comes forward on this head (E, a fit): fitted on the lower rim, where the lid meets the cheek. Her skin along the lower rim (195 to 345 degrees round the eye) stands a median 1.3 mm behind bone (CT rim, Kim 2017) plus tissue along the skin's normal (De Greef 2006) when the eye is 3.0 mm ahead, so 3.0 - 1.3. The earlier 3.0 was the median over nose root, glabella, brow and three rim points (4.4, 4.3, 1.6, 6.1, 1.4, 0.5 mm); at 3.0 the lower lid stood 2 mm proud at the inner corner and the cheek's fat pads had to shed the extra (face_solve, 2026-12-15)
BROW_UP = 20.5       # mm, the brow's most forward point above the pupil's centre (E): its lower border at 15.8 (lid to brow 11.8 + MRD1 4.0, van den Bosch 1999; the CT rim's edge is at 15.8 too) plus half a 9.5 mm brow. On this head it stood at 16.5 to 17, on the rim's edge
CREASE_UP = 9.5      # mm, the upper lid's crease above the margin: 9 to 11 (Putterman), 8 to 10 (Wolfort; Kashkouli 2017), the overlap's middle (pocket=1)
POCKET_GAP = 0.2     # mm (E): the gap left between the fold's underside and the pretarsal skin it lies on (they touch; the gap keeps the two surfaces apart in the render)
POCKET_ROWS = 32     # rows the pocket adds (E: about 0.45 mm apart over the pocket's 14 mm of skin, so the 1 mm roll gets five)
POCKET_MIN = 0.02      # the least pocket, as a share of the full one (E): where the fold runs out (the lower lid, the corners) its rows still need a length, or their quads are flat
POCKET_FLAT = 0.25     # the fold's share (of its full standoff) under which the pocket is flattened onto the plate, fully at POCKET_MIN (E)
POCKET_ROLL = 0.75 * np.pi      # radians the fold's edge rolls before the sheet heads for the brow (E: the old fold's cap, eye_region's ae, 0.75 pi)
FOLD_PAST_RIM = 2.0  # mm (E): the fold's edge stands no further forward than this ahead of the rim's skin. The fold is skin hung from the rim; toward the ear the rim falls back and the fold thins out with it
HOLLOW_IN = 6.0      # mm from the pupil's axis where the hollow's sheet starts, on the eyeball under closed-lid skin (inside the opening, so it is cut away by the lids)
CREASE_SOFT = 2.5    # mm (E) over which the lid skin leaves the hollow's surface to dip into the crease
BLEND_SIDE = 8.0     # mm (E): the same toward the ear and the nose, where the face turns away sooner
NOSE_KEEP = 4.0      # mm (E): the nose's ridge this near the midline is left as it is
BLEND = 14.0         # mm outside the rim's skin over which the face is brought to it (E); upward it ends at the brow's apex
LACUS_ROUND = 3.5    # mm (E): the round between the eyeball's flank and the inner corner's seat, where the caruncle and the plica fill the angle; it must be more than the lid's thickness
LACUS_BEHIND_CREST = 3.4   # mm (E): the inner corner's seat behind the anterior lacrimal crest, where the canthal tendon is fixed. No measured depth for the canthus was found; at the crest's own depth the lids would leave the eyeball at the cornea (a tangent from there touches it 4 mm from the pupil)
LIG_K = 0.0          # the retaining ligaments as springs holding the rim's rows at their first laid depth: off. They held the sheet's first straight layout, a kink at the rim all the way round below and at the sides (the ring under the eye: line flow gauge, down 0.111 to 0.068, ear 0.243 to 0.180 without them). Was 10 (E)
LIG_MID = 0.3        # (E) its hold above and below the eye against its hold at the nose and ear sides. The orbicularis rises straight off the bone at the nose side and the ligament thickens at the ear side (the lateral orbital thickening); its central part is the weakest (PMC2884834). No stiffness is measured
PAD_MIN = 0.6        # mm (E): the least fullness that counts as a fat pad in the open eye's build
BEND_LEN = 3.0       # mm (E, derived): the length over which the skin rounds where it meets a mass, set to the thickness of what bends with it over the orbit: skin 0.85 + subcutaneous 0.81 + orbicularis 1.03 = 2.7 at the thinnest point, 3.7 to 4.6 toward the brow (ultrasound, 52 adults, PMC11748098). No measured bend radius for lid skin was found
BROW_AHEAD = 10.0      # mm, the brow's soft tissue ahead of the cornea (Yaremchuk): 0.41 of the globe. The rim's first parameter
CORNER_ROUND = 2.5      # degrees round the ring over which the outline's corners are rounded (E): a canthus is not a knife point, and a sharp one creases every row outside it
CARUNCLE_RISE, CARUNCLE_RINGS = 1.9, 4      # mm (E: in the section cut through the inner corner the margins stand 1.9 mm over the lacus floor at the commissure; the mound comes up to them), rings
# The conjunctival sleeve (sleeve=1), EXPERIMENTAL: the lid's back edge (the wet line, the line of Marx: Knop et al. 2011, PMC3077527)
# does not end in the air. The conjunctiva is one sheet from there over the eyeball, so the lid's surface runs on from
# its wet row inward, through the tear meniscus onto the ball; at the inner corner, where the wet points lie off the
# ball on the lacus, the same sheet crosses the lacus as the caruncle's swell and meets the ball in the plica's fold.
MENISCUS = 0.30            # mm, the tear meniscus's height, where the sheet comes down from the margin's back edge onto the ball (0.27 upper to 0.34 lower: Wang, Palakuru and Aquavella 2008)
SLEEVE_LAP = 0.9           # mm (E) the sheet runs on past the meniscus and ends SLEEVE_TUCK under the ball's surface, so the ball's own white (the bulbar conjunctiva over the sclera) takes over with no second surface on it
SLEEVE_TUCK = 0.3      # (0.05 lay inside the ball mesh's own facets and showed as a ragged edge; 0.3 crosses the surface at a clean line)
SLEEVE_ROWS = 8             # (with the lap, rows about 0.15 mm apart on the ball: at 0.05 mm against columns 0.26 mm apart they bunched and folded 266 quads)
CAR_STAND = 1.5            # mm, the caruncle stands this far out of the lacus (Valencia 2019: about 1.5 mm standing, 3 mm broad)
CAR_SHARE = 0.6            # the caruncle takes this share of the lacus's length from the corner (3 mm broad beside a plica of 2: Nature Eye 2009; PMC3566239)
CAR_HALF = 12.0            # degrees round the ring either side of the inner corner: 5 mm high (Nature Eye 2009, doi 10.1038/eye.2008.316) at the corner's 12 mm radius is 2 x 12 degrees
PLICA_FOLD, PLICA_W, PLICA_HALF = 0.15, 2.0, 15.0      # mm high, mm wide on the ball (2 to 4 mm, PMC3566239), degrees either side of the corner (E: it runs from the upper to the lower fornix)
PLICA_STAND, PLICA_POCKET = 0.4, 2.0      # EXPERIMENTAL (plicaEdge=1): the fold's free edge stands this far off the ball (no measured thickness read); the pocket under it, mm (about 2 mm, Wolff)
LAC_LEN = 5.0              # mm, the margin's lacrimal part: from the medial angle to the papilla (about 5 mm; the medial 1/6 of a 30 mm margin)
PAPILLA_H, PAPILLA_R = 0.25, 0.5      # mm (E): the papilla's height and radius; the punctum on it is 0.41 to 0.50 mm across (AS-OCT, 147 eyes, PMC4454766), no height was found
SAC_FROM, SAC_TO, SAC_OFF = 80.0, 125.0, 0.1      # degrees off the eye's axis, mm off the ball (E): the fornix starts past the corners' wet points (about 72 degrees) so it never shows inside the opening
NTH = 180
sm = LS.sm


def harm(v, t):
    """a smooth closed curve through four values at theta 0, 90, 180, 270 (degrees)"""
    t = np.radians(t); return sum(v) / 4 + (v[0] - v[2]) / 2 * np.cos(t) + (v[1] - v[3]) / 2 * np.sin(t) + (v[0] + v[2] - v[1] - v[3]) / 4 * np.cos(2 * t)


def ring_smooth(a, sig=3.0):
    """a value round the ring, smoothed over sig columns (the face's own facets must not rib the new skin)"""
    kk = np.arange(-9, 10); kw = np.exp(-0.5 * (kk / sig) ** 2); return sum(w_ * np.roll(a, k_) for k_, w_ in zip(kk, kw)) / kw.sum()


def lid_shell_clear(Gp, M):
    """per column, the nearest the pinned rows come to the rim's bone edge"""
    return np.linalg.norm(Gp - M[None], axis=2).min(0)


def angdist(a, b):
    return np.abs((a - b + 180) % 360 - 180)


INNER_ANGLE = 60.0         # degrees: the lids meet at about 60 degrees medially (Entokey, Anatomy of the eyelids)
CANTHAL_FOLD = 1.0          # mm (derived, foldGorge): the fold's overhang where it reaches the medial canthus. The upper lid's fold runs on to the canthus as a tarsalis-type canthal fold, skin over orbicularis over skin, graded by how much of the caruncle it covers, mild under a third (EyeWiki, Epicanthal folds); the caruncle is about 3 mm across (Nature Eye 2009): a third of it
SOOC = 0.57                 # mm, the skin-orbicularis complex at the crease (ultrasound, PMID 26914446): the least radius of the fold's roll where it runs to the canthus, a fold of that skin and muscle turned on itself
PUNCTUM_AT = 6.25          # mm from the medial canthus: the upper punctum at 6, the lower at 6.5 (eyeplastics.com, lacrimal anatomy)
FOLD_TAPER = 12.0         # mm (derived, EXPERIMENTAL): with foldPunct the fold's nasal taper runs from nothing at the upper punctum to full over this length along the outline. The crease "should not extend beyond the upper lid punctum" and its ends taper with no acute angles (Triple Arc Lift, plasticsurgerykey); the lid is "flatter medially and fuller laterally" (PMC11185332); ends steeper than 30 degrees leave dog-ears (StatPearls NBK537078). A smoothstep's steepest slope is 1.5 x its mean, so a fold of half-depth about 4 mm needs 1.5 x 4 / tan 30 = 10.4 mm or more: 12, which runs the taper over the lid's medial half
MENISCUS_REACH = 0.305     # mm: the gap a tear meniscus bridges, 0.27 to 0.34 (Wang et al. 2008)
STRING_ROUND = 2.0      # mm (E): the round of the string seat's V at the canthus itself
STRING_RELEASE = 0.15   # per mm (E): how fast the seat sinks under the ball past the band's tangent point (mm per mm squared)


def string_seat(th, rho0, a_en, r, z_a, zc0, a=0.0):
    """seatString=1, EXPERIMENTAL: the inner corner's seat as a taut band. Each lid is tied to the canthal tendon at the
    corner and lies on the eyeball further out, and a band under tension leaves a ball along a tangent and runs
    straight to its anchor. So along the wet line, u mm from the corner, the seat's height is the straight line from
    the anchor (z_a at u = 0) that just touches the wet line's own height on the ball, one line for each lid, the V
    between them rounded over STRING_ROUND. The plane-and-angle seat instead met the ball's flank at 45 degrees or
    more: the wet row fell 0.6 mm a column and then ran flat, a 34 degree turn in one column, and the lash row 52 to 93
    (the kinks where the lids join the corner's band, John 2026-12-18). u is the one measure for both lids."""
    n = len(th); ie = int(np.argmin(angdist(th, a_en))); wp = rho0[:, None] * np.c_[np.cos(np.radians(th)), np.sin(np.radians(th))]; seg = np.linalg.norm(np.roll(wp, -1, 0) - wp, axis=1)
    fw = np.cumsum(np.roll(seg, -ie)); arc = np.zeros(n); arc[(ie + 1 + np.arange(n - 1)) % n] = fw[:-1]; side = arc <= fw[-1] - arc; u = np.minimum(arc, fw[-1] - arc)
    zb = r * np.cos(np.clip((r * np.arcsin(np.minimum(rho0 / r, 1.0)) + a) / r, 0.0, np.pi))      # (the row's own height on the ball, a mm along the ball from the wet line: every row of the lid is a band of its own, with its own tangent. One line taken from the wet row and used for the whole lid left the lid's body on a shelf 2.3 to 3.4 mm off the ball for 50 degrees round the lower lid, where its thickness is 1.9, and it fell off the shelf's end as a cliff)
    ok = (rho0 < r) & (u > 0.5) & (u < 0.25 * fw[-1]); zc = np.array(zc0, float) + np.zeros(n); ms = []
    for sd in (True, False):
        k = ok & (side == sd); w = side == sd
        if not k.any(): ms.append(0.0); continue
        q = (zb - z_a) / np.maximum(u, 1e-6); jt = int(np.flatnonzero(k)[np.argmax(q[k])]); m = float(q[jt]); ut = float(u[jt]); ms.append(m)
        line = z_a + m * (np.hypot(u, STRING_ROUND) - STRING_ROUND); rel = zb - STRING_RELEASE * (u - ut) ** 2      # (past the tangent point the band is on the ball: the seat follows the ball's wet line and sinks away under it, so the rows further out come down onto the ball one after another)
        zc[w] = np.maximum(zc[w], np.where(u <= ut, line, np.minimum(line, rel))[w])
    return zc, ms      # (the line is never behind the ball's wet line where it counts: out past the tangent point it runs under the ball's surface and the lid lies on the ball)


def columns(pr, r, cornea):
    """per ring column: outline distance, corner angles, and the profile's local settings"""
    th = np.arange(NTH) * (360.0 / NTH); oa, orh = LS.outline(pr); rho0 = np.interp((th - oa[0]) % 360 + oa[0], oa, orh)
    kk = np.arange(-4, 5); kw = np.exp(-0.5 * (kk * (360.0 / NTH) / CORNER_ROUND) ** 2); rho0 = sum(w_ * np.roll(rho0, k_) for k_, w_ in zip(kk, kw)) / kw.sum()
    a_ex, a_en = oa[0] % 360, oa[64] % 360      # (the table starts at the outer corner; its 65th point is the inner)
    if pr.get('enRound', 0) > 0:      # (EXPERIMENTAL: the medial angle is rounded, a space for the lacrimal lake, the lateral acute and on the globe (Elsevier Complete Anatomy, "medial angle of eye"; the eyelid anatomy summary). The outline's inner corner rounded over enRound degrees, its apex kept where enIn puts it)
        ke = np.arange(-20, 21); we = np.exp(-0.5 * (ke * (360.0 / NTH) / pr['enRound']) ** 2); rs = sum(w_ * np.roll(rho0, k_) for k_, w_ in zip(ke, we)) / we.sum(); dn = angdist(th, a_en); wn = np.exp(-(dn / 30.0) ** 2)
        je = int(np.argmin(dn)); rho0 = rho0 + (rs - rho0) * wn + (rho0[je] - rs[je]) * np.exp(-(dn / (2.5 * pr['enRound'])) ** 2)

    if pr.get('enTip', 0) > 0:      # (EXPERIMENTAL: the corner is the outline's own tip. Rounding the corner (enRound) moved the tip one column up the upper lid from where the table puts it, so everything measured "from the canthus" started 0.5 mm down the lower lid: the upper punctum's gap read 1.07 mm and the lower's 0.27 off one and the same seat)
        nr_ = np.flatnonzero(angdist(th, a_en) <= 8.0); a_en = float(th[nr_[int(np.argmax(rho0[nr_]))]])
    up = np.sin(np.radians(th)); wu = sm(-0.35, 0.35, up); d_en, d_ex = angdist(th, a_en), angdist(th, a_ex)
    tip = sm(0, 20, np.minimum(d_en, d_ex)); nasal = sm(pr.get('nasalOut', 60), pr.get('nasalIn', 25), d_en)      # (1 at the inner corner. E: 60 to 25 degrees round the ring; with the corner hung from the crest (crestFixed) the lids left the ball 18 degrees above the corner and stood 3.6 mm off it there, a lump: try nasalOut=45 nasalIn=12, the tendon's own width, eye_mould.TENDON_DEG 10)
    show = (pr['lidShowLo'] + (pr['lidShowUp'] - pr['lidShowLo']) * wu) * (pr.get('showTip', 0.1) + (1 - pr.get('showTip', 0.1)) * tip)      # (the tarsal plates end at the corners, where the canthal tendons take over. showTip, EXPERIMENTAL: the share of the lid's band left at the corner. At 0.1 the lower lid's band is 0.4 mm there, narrower than its own lip, so the lid-cheek crease closed onto the lid edge 4 mm short of the corner and the band John drew round it (2026-12-18) was not built; 0.6 leaves 2.4 mm, the medial canthal tendon's superficial band's width (Medial palpebral ligament, Wikipedia), the band that carries both lids on to the corner)
    f_en = sm(10, 45, d_en)
    if pr.get('foldPunct', 0) > 0:      # (EXPERIMENTAL: the fold dies out at the punctum and tapers over FOLD_TAPER, measured along the outline from the corner round the upper lid. The ring-angle taper (10 to 45 degrees) left a 35 degree dart over the last 5 mm, the inner-end crumple)
        ie_ = int(np.argmin(d_en)); dth = np.radians(360.0 / NTH); s_up = np.full(NTH, 1e9); s_up[ie_] = 0.0
        sn_ = 1 if np.sin(np.radians(th[(ie_ + 1) % NTH])) > np.sin(np.radians(th[(ie_ - 1) % NTH])) else -1
        for k_ in range(1, NTH // 2):
            a_, b_ = (ie_ + sn_ * (k_ - 1)) % NTH, (ie_ + sn_ * k_) % NTH
            s_up[b_] = s_up[a_] + np.hypot(0.5 * (rho0[a_] + rho0[b_]) * dth, rho0[b_] - rho0[a_])
        f_en = sm(PUNCTUM_AT, PUNCTUM_AT + FOLD_TAPER, s_up)
    if pr.get('foldTravel', 0) > 0:      # (EXPERIMENTAL, derived: the fold is the skin the closing lid borrows, so on the nasal half its depth follows how far the lid's edge travels to shut there, the eye's opening height at that point, from full where the opening is tallest to nothing at the corner. Tapered to the punctum instead (foldPunct) the inner third stretched 20 to 50 % across at shut: its edge still travels 8 mm there. Laterally the fold keeps its own taper, fuller there (PMC11185332))
        xo, yo = rho0 * np.cos(np.radians(th)), rho0 * np.sin(np.radians(th)); upm, lom = yo > 0, yo < 0
        ol = np.argsort(xo[lom]); y_lo = np.interp(xo, xo[lom][ol], yo[lom][ol]); ap = np.where(upm, yo - y_lo, 0.0)
        nas = d_en < d_ex; f_en = np.where(nas, np.clip(ap / max(ap[upm].max(), 1e-6), 0.0, 1.0), 1.0)
    if pr.get('foldGorge', 0) > 0:      # (EXPERIMENTAL, derived: the crease is one roll line from the outer end to the inner corner, as a jacket's collar and lapel rolls are drafted as one line through the gorge; a break there leaves each rolling on its own. Shut, foldTravel's pocket fell from 4.6 mm at the punctum to nothing 1.5 mm from the corner, and the roll stopped at column 93 while a separate roll ran up from the corner (John, 2026-12-19). Medially the crease runs on into the canthal fold (a nasally tapered crease meets the epicanthal fold: EyeWiki, Single fold/double fold lid surgery). So from the punctum to the corner the pocket tapers no steeper than the dart rule allows: ends steeper than 30 degrees leave dog-ears (StatPearls NBK537078), and a smoothstep's steepest slope is 1.5 x its mean, so over the PUNCTUM_AT between them it may drop PUNCTUM_AT tan 30 / 1.5 = 2.4 mm and keeps the rest)
        ie_ = int(np.argmin(d_en)); dth = np.radians(360.0 / NTH); s_g = np.full(NTH, 1e9); s_g[ie_] = 0.0
        sn_ = 1 if np.sin(np.radians(th[(ie_ + 1) % NTH])) > np.sin(np.radians(th[(ie_ - 1) % NTH])) else -1
        for k_ in range(1, NTH // 2):
            a_, b_ = (ie_ + sn_ * (k_ - 1)) % NTH, (ie_ + sn_ * k_) % NTH
            s_g[b_] = s_g[a_] + np.hypot(0.5 * (rho0[a_] + rho0[b_]) * dth, rho0[b_] - rho0[a_])
        jp_ = int(np.argmin(np.abs(s_g - PUNCTUM_AT))); inner_ = s_g < PUNCTUM_AT
    rf = np.maximum(pr['foldThick'] * wu * sm(0, 15, d_ex) * f_en, 1e-3)
    hol = (pr['hollowLo'] + (pr['hollowUp'] - pr['hollowLo']) * wu) * (0.4 + 0.6 * tip)
    rim = EH.rim_rho(th, pr)      # (the rim's skin, out from the pupil's axis: eye_hollow's outline)
    lacus = cornea - pr['backNose'] - pr.get('lacusBack', LACUS_BEHIND_CREST)      # (ahead of the eyeball's centre)
    zc0 = -r + 0 * nasal
    if pr.get('seatBlend', 0) > 0:      # (EXPERIMENTAL: the plane starts where the lid's band ends on the ball, not at the ball's back. From the back it rose 12 mm and more over the nasal span, 0.7 mm a column, and swept through each row of the lid in one or two columns: the lash row turned 93 degrees in 0.5 mm, the kinks John marked where the lids join the corner's band, 2026-12-18. From the band's far edge the same span lifts it only the few mm the corner needs)
        s_far = r * np.arcsin(np.minimum(rho0 / r, 1.0)) + show + 2.0 * LS.MARGIN; zc0 = (r + LACUS_ROUND) * np.cos(np.minimum(s_far / r, 0.5 * np.pi)) - LACUS_ROUND
    if pr.get('seatString', 0) > 0: zs_, _ = string_seat(th, rho0, a_en, r, lacus, zc0)
    zc = zc0 + (lacus - zc0) * nasal      # (the plane the surface turns onto: far behind the ball except at the inner corner)
    if pr.get('seatString', 0) > 0: zc = zs_
    return dict(zA=lacus, th=th, rho0=rho0, wu=wu, tip=tip, nasal=nasal, show=show, rf=rf, hol=hol, rim=rim, zc=zc, zc0=zc0, a_en=a_en, a_ex=a_ex, gorge=((s_g, jp_, inner_) if pr.get('foldGorge', 0) > 0 else None))


def surf(a, rho0, zc, r):
    """the surface the lid lies on, a mm along it from the wet point: the eyeball, a hollow round of radius LACUS_ROUND,
    then the lacus plane. (rho, z, n_rho, n_z). The round matters: a lid of thickness h laid over a sharp inside
    corner crosses itself (the offsets of the two faces overlap by h), which was the crease at the inner corner"""
    Rf = LACUS_ROUND; ph1 = np.arccos(np.clip((zc + Rf) / (r + Rf), -1, 1)); rho1, rhoc = r * np.sin(ph1), (r + Rf) * np.sin(ph1)
    p0 = np.arcsin(np.minimum(rho0 / r, 1)); onb = (p0 < ph1) & (rho0 < r); onf = ~onb & (rho0 < rhoc)
    s0 = np.where(onb, r * p0, np.where(onf, r * ph1 + Rf * (ph1 - np.arcsin(np.clip((rhoc - rho0) / Rf, -1, 1))), r * ph1 + Rf * ph1 + rho0 - rhoc))
    s = s0 + a; sb, sf = r * ph1, r * ph1 + Rf * ph1; ball, fil = s < sb, (s >= sb) & (s < sf)
    ph = np.where(ball, s / r, np.where(fil, ph1 - (s - sb) / Rf, 0.0)); sn, cs = np.sin(ph), np.cos(ph)
    rho = np.where(ball, r * sn, np.where(fil, rhoc - Rf * sn, rhoc + s - sf)); z = np.where(ball, r * cs, np.where(fil, zc + Rf - Rf * cs, zc))
    return rho, z, sn, cs


def build(geo, side, pr, mesh='nt', cache=None):
    d = json.load(open(geo)); V = np.array(d[mesh]['v'], float).reshape(-1, 3) * LS.K; F = np.array(d[mesh]['f']).reshape(-1, 3)
    balls = [(np.array(e['v'], float).reshape(-1, 3) * LS.K, np.array(e['f']).reshape(-1, 3)) for e in d['eyes']]
    E, EF = [b for b in balls if np.sign(b[0][:, 0].mean()) == side][0]; E[:, 2] += pr.get('eyeAhead', EYE_AHEAD); c, r = LS.fit_ball(E)
    # the gaze: the ball turned about its centre so the painted pupil looks at a viewer GAZE_DIST ahead at eye level.
    # Inward by atan(half the eye spacing / distance) (the vergence of a fixation at that distance), down by the
    # painted pupil's own lift over the cornea (measured on the render along the eye's axis: GAZE_PAINT_UP)
    yaw = np.arctan2(abs(c[0]), pr.get('gazeDist', GAZE_DIST)); pit = -np.radians(pr.get('gazePaintUp', GAZE_PAINT_UP))
    Ry = np.array([[np.cos(yaw), 0, -side * np.sin(yaw)], [0, 1, 0], [side * np.sin(yaw), 0, np.cos(yaw)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(pit), np.sin(pit)], [0, -np.sin(pit), np.cos(pit)]]); Rg = Ry @ Rx
    E = (E - c) @ Rg.T + c
    for e in d['eyes']:      # (the eyeball written out is the moved and turned one)
        ev = np.array(e['v'], float).reshape(-1, 3)
        if np.sign(ev[:, 0].mean()) == side: ev[:, 2] += pr.get('eyeAhead', EYE_AHEAD) / LS.K; ev = (ev - c / LS.K) @ Rg.T + c / LS.K; e['v'] = ev.ravel().tolist()
    if pr.get('mould', 0) > 0 and _fast.backend() == 'rust' and not pr.get('pocket', 0):      # (pocket=1 is not in the Rust port yet: it runs the Python path)      # (the mould path in Rust, same parameters and constants: face_rs/src/eye.rs, docs/face/eye-rust-port.md)
        R = _fast.FR().eye_build(np.ascontiguousarray(V), np.ascontiguousarray(F, np.int64), np.ascontiguousarray(E), np.ascontiguousarray(c, float), float(r), float(side),
                                 {k_: float(v_) for k_, v_ in pr.items() if isinstance(v_, (int, float))}, cache)
        C = R['C']; V = R['V']; th = np.radians(C['th']); er = np.cos(th)[:, None] * np.array([side, 0, 0.]) + np.sin(th)[:, None] * np.array([0, 1., 0]); ez = np.array([0, 0, 1.]); I = R['info']
        shell = dict(masses=dict(fat_pad_max=I['fat_pad_max'], rows_crease_to_rim=int(I['rows_crease_to_rim']), rim_row=int(I['rim_row'])), backend='rust', seconds=R['seconds'], cached=R['cached'],
                     mould={k_[6:]: I[k_] for k_ in I if k_.startswith('mould_')}, carve={k_[6:]: I[k_] for k_ in I if k_.startswith('carve_')},
                     lining=({k_[7:]: I[k_] for k_ in I if k_.startswith('lining_')} | dict(sections=R['sections'])) if R['sheet_rows'] else None)
        if R['car'] is not None: print('caruncle mass: lacus %.2f mm long, lids %.2f mm apart at its middle; %.2f across, %.2f high, stands %.2f mm' % (R['car']['span'], R['car']['gap'], 2 * R['car']['ax'][0], 2 * R['car']['ax'][1], R['car']['ax'][2]))
        ex = dict(shell=shell, nose_bone_back=I['nose_bone_back'], lift=I['brow_lifted'], rim_move={q_: I['rim_move_' + q_] for q_ in ('ear', 'up', 'nose', 'down')}, lean=np.radians(I['brow_lean_deg']),
                  rb=I['brow_height'], brow_now=I['brow_before'], back=I['brow_moved_back'], sheet_rows=R['sheet_rows'], bump=lambda ps_, th_=None, cb_=R['bump_cb']: np.interp(ps_, np.arange(46.0), cb_, right=0.0))
        return _finish(V, F, d, side, pr, c, r, er, ez, C, R['rhoE'] + R['Wb'], R['G'], R['nR'], R['car'], None, trimesh.Trimesh(V, F, process=False), ex)
    # the rim: the brow brought to its sourced depth ahead of the cornea. A small, smooth move of the face above the
    # region (it is under 2 mm on this head), in the eyeball's front-plane coordinates, fading out up the forehead
    apex = E[:, 2].max(); h0 = trimesh.Trimesh(V, F, process=False); yy = np.arange(8.0, 24.0, 0.5); o = np.c_[np.full(len(yy), c[0]), c[1] + yy, np.full(len(yy), c[2] + 200.0)]
    loc, ri, _ = _fast.rays(h0.vertices, h0.faces, o, np.repeat([[0, 0, -1.0]], len(o), 0), multiple_hits=True, mesh=h0); zb = np.full(len(o), -1e9); np.maximum.at(zb, ri, loc[:, 2])
    kb = int(np.argmax(zb)); brow_now = float(zb[kb] - apex); rb = float(yy[kb]); back = brow_now - (float(np.clip(brow_now, *EH.PARAMS['browAhead'][1:3])) if pr.get('keepInRange', KEEP_IN_RANGE) else pr.get('browAhead', BROW_AHEAD))      # (inside the sourced range the brow stays where she has it)
    dv0 = V - c; rv0 = np.hypot(dv0[:, 0], dv0[:, 1]); sn0 = dv0[:, 1] / np.maximum(rv0, 1e-9)
    wb = sm(-0.2, 0.5, sn0) * sm(6.0, rb, rv0) * (1 - sm(rb, rb + 22.0, rv0)) * sm(0.0, 8.0, side * V[:, 0]) * (dv0[:, 2] > -20)
    head_in = trimesh.Trimesh(V.copy(), F, process=False)      # (the head as it came in: the old ridge, eye_mould's floor above the eye)
    V = V.copy(); V[:, 2] -= back * wb
    kl_ = 0.0 if pr.get('keepInRange', KEEP_IN_RANGE) else 1.0; lift_v = kl_ * (EH.brow_up(side * (V[:, 0] - c[0]), pr) - rb); lift = kl_ * float(EH.brow_up(0.0, pr) - rb);      # (browPeak has no source (E): her own ridge height is kept)
    rb0 = rb; V[:, 1] += lift_v * sm(rb - 9.0, rb, rv0) * (1 - sm(rb, rb + 18.0, rv0)) * sm(-0.2, 0.5, sn0) * sm(0.0, 8.0, side * V[:, 0]) * (dv0[:, 2] > -20); rb = rb + lift
    # the rim: the skin on the bony rim stands at bone plus tissue depth, and the face outside it is brought to it
    apex = float(apex); cornea = apex - c[2]; C = columns(pr, r, cornea); rhoE = C['rim']; upw = sm(-0.2, 0.6, np.sin(np.radians(C['th'])))
    # above the eye the bone leans forward from the rim's edge to the brow, so the tissue's depth, square to the bone, stands
    # further ahead of the edge: depth / cos(lean). The lean is the one that puts the brow's skin where it is (browAhead at its height rb)
    bt, tt, gap = pr['backUp'], pr['tisUp'], max(rb - float(rhoE[NTH // 4]), 0.0); lo_, hi_ = 0.0, np.radians(75.0)
    for _ in range(40):
        lean = 0.5 * (lo_ + hi_)
        if -bt + tt / np.cos(lean) + gap * np.tan(lean) < pr.get('browAhead', BROW_AHEAD): lo_ = lean
        else: hi_ = lean
    zT = cornea - EH.rim_back(C['th'], pr) + EH.rim_tissue(C['th'], pr) / np.cos(lean * upw)
    er0 = np.cos(np.radians(C['th']))[:, None] * np.array([side, 0, 0.]) + np.sin(np.radians(C['th']))[:, None] * np.array([0, 1., 0])
    h1 = trimesh.Trimesh(V, F, process=False); o = c + rhoE[:, None] * er0 + np.array([0, 0, 200.0]); loc, ri, _ = _fast.rays(h1.vertices, h1.faces, o, np.repeat([[0, 0, -1.0]], len(o), 0), multiple_hits=True, mesh=h1)
    zN = np.full(len(o), -1e9); np.maximum.at(zN, ri, loc[:, 2] - c[2])
    wn_ = EH._s(95.0, 125.0, C['th']) * (1 - EH._s(215.0, 245.0, C['th'])) * pr['noseFollow']      # (from the nose root, where the rim runs into the glabella and no rim depth is measured, down the nose's wall); zT = zT + (ring_smooth(zN) - zT) * wn_      # (the nose side is the nose's own wall)
    nose_bone_back = float(cornea - (zN[NTH // 2] - pr['tisNose']))
    if pr.get('crestFixed', 0) > 0:      # (EXPERIMENTAL: the inner corner's seat hangs from the head's own anterior lacrimal crest (her nose-side skin at the rim less its tissue), where the canthal tendon is fixed, not from the eyeball: moving the eye forward then leaves the corner behind and shortens the lacus, as it does in a head. John 2026-12-18: the eye's offset is the free parameter that sets the corner)
        C['zc'] = C['zc0'] + (float(zN[NTH // 2] - pr['tisNose']) - pr.get('lacusBack', LACUS_BEHIND_CREST) - C['zc0']) * C['nasal']
        C['zA'] = float(zN[NTH // 2] - pr['tisNose']) - pr.get('lacusBack', LACUS_BEHIND_CREST)
        if pr.get('seatPunctum', 0) > 0:      # (EXPERIMENTAL, the corner's depth derived, not guessed. Geometry: every straight line from a point A that touches a ball of radius r touches it at the same distance from A, t = sqrt(|A - centre|^2 - r^2). A lid tied at the canthus and lying on the eyeball further out is such a line, so t is where the lids leave the eye, and s mm short of that the lid stands sqrt(r^2 + s^2) - r off the ball. The puncta "touch the tear lake" (eyeplastics.com, lacrimal anatomy) 6 and 6.5 mm from the canthus, and a tear meniscus bridges 0.27 to 0.34 mm (Wang 2008): so t = PUNCTUM_AT + sqrt((r + MENISCUS_REACH)^2 - r^2), which fixes |A - centre| and, with the corner's distance from the eye's axis given by the face, its depth. The measured numbers close on themselves: with the 15.0 mm from pupil to inner corner of Gao's 59 women and r = 12.1, t is at least 8.9 mm, less the meniscus's 2.7 is 6.2, between the two puncta)
            ie_ = int(np.argmin(angdist(C['th'], C['a_en']))); rhoA = float(C['rho0'][ie_]); t_ = PUNCTUM_AT + float(np.sqrt((r + MENISCUS_REACH) ** 2 - r * r)); dA = float(np.hypot(r, t_)); zA_ = float(np.sqrt(max(dA * dA - rhoA * rhoA, 0.0)))
            print('corner depth from the puncta: tangent length %.2f mm, corner %.2f mm from the eye centre (%.2f from its axis), so %.2f mm ahead of the centre; the crest rule gave %.2f (%.2f mm behind the crest now)' % (t_, dA, rhoA, zA_, C['zA'], C['zA'] + pr.get('lacusBack', LACUS_BEHIND_CREST) - zA_))
            if dA > rhoA: C['zA'] = zA_; C['zc'] = C['zc0'] + (zA_ - C['zc0']) * C['nasal']
            if pr.get('seatCone', 0) > 0 and dA > rhoA:      # (EXPERIMENTAL: the lid edges near the corner laid on the tangent cone. All the lines from the corner that touch the ball make a cone about the line to the eye's centre, of half angle asin(r / |A - centre|), 50.9 degrees here. The lower lid was already on it (51.2 degrees, its gaps within 0.02 mm of a tangent line's); the upper left the corner at 60.6, outside the cone, and curved back to the ball: 1.07 mm off at its punctum where a tangent line is 0.37. Each lid's outline, from the corner to its touch point, becomes the cone's line that heads for where the design's lid is at the tangent distance, and blends into the design's outline beyond)
                thr = np.radians(C['th']); Ax = np.array([rhoA * np.cos(thr[ie_]), rhoA * np.sin(thr[ie_]), zA_]); ch = -Ax / dA; al = np.arcsin(min((r + LS.FILM) / dA, 1.0))
                n1 = np.array([0, 0, 1.0]) - ch[2] * ch; n1 /= np.linalg.norm(n1); n2 = np.cross(ch, n1); ps = np.radians(np.arange(0, 360, 0.25)); gen = np.cos(al) * ch + np.sin(al) * (np.cos(ps)[:, None] * n1 + np.sin(ps)[:, None] * n2)
                XY = C['rho0'][:, None] * np.c_[np.cos(thr), np.sin(thr)]; sg = np.linalg.norm(np.roll(XY, -1, 0) - XY, axis=1); new = C['rho0'].copy(); heads = []
                hds = {}
                for sn_ in (1, -1):
                    acc = 0.0
                    for k_ in range(1, 60):
                        acc += sg[(ie_ + sn_ * k_ - (1 if sn_ > 0 else 0)) % NTH]
                        if acc >= t_: h_ = XY[(ie_ + sn_ * k_) % NTH] - Ax[:2]; hds[sn_] = h_ / np.linalg.norm(h_); break
                gh = gen[:, :2] / np.maximum(np.linalg.norm(gen[:, :2], axis=1), 1e-9)[:, None]; fw = gen[:, 2] >= 0; pick = {}
                if pr['seatCone'] >= 2:      # (the two lines INNER_ANGLE apart, as measured, about the design's own bisector: "the upper and lower lids meet at about 60 degrees" (Entokey, Anatomy of the eyelids))
                    bis = hds[1] + hds[-1]; bis /= np.linalg.norm(bis); ib = int(np.argmax(gh @ bis - 1e3 * ~fw)); dl = 0.5 * np.degrees(np.arccos(np.clip((np.cos(np.radians(INNER_ANGLE)) - np.cos(al) ** 2) / np.sin(al) ** 2, -1, 1)))
                    for sg_ in (1, -1):
                        q_ = gen[int(round(ib + sg_ * dl / 0.25)) % len(gen)]; sn_ = 1 if (q_[:2] / np.linalg.norm(q_[:2])) @ hds[1] > (q_[:2] / np.linalg.norm(q_[:2])) @ hds[-1] else -1; pick[sn_] = q_
                for sn_ in (1, -1):
                    acc = 0.0; us = {}
                    for k_ in range(1, 60):
                        acc += sg[(ie_ + sn_ * k_ - (1 if sn_ > 0 else 0)) % NTH]; us[k_] = acc
                    kt = min(us, key=lambda k_: abs(us[k_] - t_)); hd = XY[(ie_ + sn_ * kt) % NTH] - Ax[:2]; hd /= np.linalg.norm(hd)
                    sc = gh @ hd - 1e3 * (gen[:, 2] < 0); q = pick.get(sn_, gen[int(np.argmax(sc))]); heads.append(float(np.degrees(np.arccos(np.clip((q[:2] / np.linalg.norm(q[:2])) @ hd, -1, 1)))))
                    ss = np.linspace(0, 1.3 * t_, 400); L_ = Ax[None] + ss[:, None] * q[None]; thl = np.degrees(np.arctan2(L_[:, 1], L_[:, 0])); rl = np.hypot(L_[:, 0], L_[:, 1])
                    for k_ in range(1, kt + 12):
                        j_ = (ie_ + sn_ * k_) % NTH; dth = (thl - C['th'][j_] + 180) % 360 - 180; i_ = int(np.argmin(np.abs(dth)))
                        if abs(dth[i_]) > 1.0: continue
                        w_ = float(sm(1.15 * t_, 0.75 * t_, us.get(k_, 1e9))); new[j_] = C['rho0'][j_] + (rl[i_] - C['rho0'][j_]) * w_
                print('cone seat: half angle %.1f deg; the two lids\' lines miss the design\'s heading by %.1f and %.1f deg; outline moved by up to %.2f mm' % (np.degrees(al), heads[0], heads[1], float(np.abs(new - C['rho0']).max())))
                C['rho0'] = new
        if pr.get('seatString', 0) > 0: C['zc'], ms_ = string_seat(C['th'], C['rho0'], C['a_en'], r, C['zA'], C['zc0']); print('string seat: slopes %.2f, %.2f mm per mm (the two lids)' % tuple(ms_))
    dz = zT - zN; kk = np.arange(-6, 7); kw = np.exp(-0.5 * (kk / 3.0) ** 2); dz = sum(w_ * np.roll(dz, k_) for k_, w_ in zip(kk, kw)) / kw.sum()
    # above the eye the rim's skin follows the brow, not the bony margin (John 2026-12-14: "the skin surrounding the
    # rings looks overly depressed to the brow ridge"). Kim's and Eckstein's superior depth (6.3, 4.6 mm behind the
    # cornea) is the bony margin's edge, which lies under the brow's fat with no ligament holding the skin to it
    # (PMC2884834), and the brow's soft tissue is placed 10 mm ahead of the cornea by its own source (Yaremchuk): bone
    # plus tissue at the margin and that brow together asked for a ledge of 11 mm over 5 mm of height, the ring John
    # saw. So above the eye the skin at the rim's radius stays on the face as the brow's move left it (rimUpFollow 1)
    # a landmark inside its source's range is left where she has it (John 2026-12-14: "everything must connect ... all
    # the lines of the face read as one"): the rim's skin is moved only by what it takes to bring the bone under it
    # (her skin less the tissue's mean depth) inside Kim 2017's mean +/- 2 SD. Moving every side to the mean took her
    # ear side 2.8 mm back and her cheek 1.7 mm forward though both were inside the range, and each move's edge was a line
    if pr.get('keepInRange', KEEP_IN_RANGE):
        lo_p = dict(pr, **{k: EH.PARAMS[k][1] for k in ('backEar', 'backUp', 'backNose', 'backDown')}); hi_p = dict(pr, **{k: EH.PARAMS[k][2] for k in ('backEar', 'backUp', 'backNose', 'backDown')})
        zhi = cornea - EH.rim_back(C['th'], lo_p) + EH.rim_tissue(C['th'], pr); zlo = cornea - EH.rim_back(C['th'], hi_p) + EH.rim_tissue(C['th'], pr)
        zs_ = ring_smooth(zN); dz = np.clip(zs_, zlo, zhi) - zs_; dz = sum(w_ * np.roll(dz, k_) for k_, w_ in zip(kk, kw)) / kw.sum()
    fol = pr.get('rimUpFollow', RIM_UP_FOLLOW) * EH._s(0.0, 0.5, np.maximum(np.sin(np.radians(C['th'])), 0.0))
    dz = dz * (1 - fol); zT = ring_smooth(zN) + dz      # (the rim's skin row is what the face is brought to, the same curve)
    Wb = BLEND_SIDE + (BLEND - BLEND_SIDE) * np.abs(np.sin(np.radians(C['th']))); Wb = Wb + (np.clip(EH.brow_up(rhoE * np.cos(np.radians(C['th'])), pr) - rhoE, 5.0, BLEND) - Wb) * upw
    cs_ = np.cos(np.radians(C['th'])); Wb = np.minimum(Wb, np.where(cs_ < -0.05, (abs(c[0]) - NOSE_KEEP) / np.maximum(-cs_, 0.05) - rhoE, 1e9)); Wb = np.maximum(ring_smooth(Wb), 3.0)      # (not across the nose's ridge)
    dv0 = V - c; rv0 = np.hypot(dv0[:, 0], dv0[:, 1]); tv0 = np.degrees(np.arctan2(dv0[:, 1], side * dv0[:, 0])) % 360; per = lambda a_: np.interp(tv0, np.r_[C['th'], 360.0], np.r_[a_, a_[0]])
    Wm = np.maximum(Wb, pr.get('faceBlend', FACE_BLEND) * (1 - upw)); Wm = np.minimum(Wm, np.where(cs_ < -0.05, (abs(c[0]) - NOSE_KEEP) / np.maximum(-cs_, 0.05) - rhoE, 1e9)); Wm = np.maximum(ring_smooth(Wm), 3.0)
    tq = np.clip((rv0 - per(rhoE)) / per(Wm), 0, 1); wo = (1 - sm(0.0, 1.0, tq) + ((1 - tq) ** 2 - 1 + sm(0.0, 1.0, tq)) * per(upw)) * sm(2.0, 8.0, side * V[:, 0]) * sm(-30.0, -18.0, dv0[:, 2]); V[:, 2] += per(dz) * wo
    rim_move = dict(zip(('ear', 'up', 'nose', 'down'), (float(dz[k]) for k in (0, NTH // 4, NTH // 2, 3 * NTH // 4))))
    th = np.radians(C['th']); er = np.cos(th)[:, None] * np.array([side, 0, 0.]) + np.sin(th)[:, None] * np.array([0, 1., 0]); ez = np.array([0, 0, 1.])
    M, FILM, LIP, tL = LS.MARGIN, LS.FILM, pr['lidLip'], pr['lidThick']; rho0, zc, show, rf = C['rho0'], C['zc'], C['show'], C['rf']
    zrow = (lambda a_: string_seat(C['th'], rho0, C['a_en'], r, C['zA'], C['zc0'], np.maximum(a_, 0.0))[0]) if pr.get('seatString', 0) > 0 else (lambda a_: zc)
    A1 = np.maximum(show, LIP + 0.2); re = np.minimum(1.0, 0.5 * rf)      # (the fold's edge is a roll of skin about 1 mm in radius; behind it the fold's underside drops straight to the crease)
    rows = [(0 * rho0, 0 * rho0 + FILM), (0 * rho0, 0 * rho0 + 0.5 * M), (0 * rho0, 0 * rho0 + M - LIP)]
    rows += [(LIP * (1 - np.cos(q)) + 0 * rho0, M - LIP + LIP * np.sin(q) + 0 * rho0) for q in np.radians([30, 60, 90])]
    a0 = LIP + 0 * rho0
    if pr.get('lacrimal', 0) > 0:
        # EXPERIMENTAL. The margin is two edges, divided at the punctum: the lateral 5/6 (ciliary) has a rounded front
        # border and a sharp back border on the globe; the medial 1/6 (lacrimal, from the papilla about 5 mm from the
        # medial angle) is rounded, with no lashes (Wolff's division, as summarised in "Anatomy of the eyelids",
        # slideshare seharasif1234; punctum on the papilla, PMC4454766). Here: within LAC_LEN of the inner corner along
        # the wet line the margin's section turns from the square strip into a half round of radius M / 2, and a papilla
        # stands on each margin where the two parts meet
        ie_ = int(np.argmin(angdist(C['th'], C['a_en']))); wp = rho0[:, None] * np.c_[np.cos(th), np.sin(th)]; seg = np.linalg.norm(np.roll(wp, -1, 0) - wp, axis=1)
        fw = np.cumsum(np.roll(seg, -ie_)); arc = np.zeros(NTH); arc[(ie_ + 1 + np.arange(NTH - 1)) % NTH] = fw[:-1]; arc = np.minimum(arc, fw[-1] - arc)      # (mm along the wet line from the inner corner, either way)
        lb_ = pr.get('lacBlend', 0.75); lac = sm(LAC_LEN + lb_, LAC_LEN - lb_, arc); Rm = 0.5 * M; rnd = [(Rm * (1 - np.cos(q)), Rm + Rm * np.sin(q)) for q in np.radians([-60, -30, 0, 30, 60, 90])]
        pap = pr.get('papillaH', PAPILLA_H) * np.exp(-((arc - LAC_LEN) / PAPILLA_R) ** 2)
        rows = [(a_ * (1 - lac) + ar * lac, np.maximum(h_ * (1 - lac) + hr * lac, FILM) + pap * np.exp(-(k_ / 2.0) ** 2)) for k_, ((a_, h_), (ar, hr)) in enumerate(zip(rows, rnd))]
        a0 = LIP * (1 - lac) + Rm * lac; A1 = np.maximum(A1, a0 + 0.2)
    pocket = None
    if pr.get('pocket', 0) > 0:
        # EXPERIMENTAL (pocket=1). The upper lid's skin folded as it is: the pretarsal skin runs on up the tarsal plate to
        # the crease, where the levator's fibres reach it, then turns back down as the fold's underside, rolls round the
        # fold's edge at the tarsal show and runs up again as the fold's front. Built before as a crease at the show line,
        # the lid had no skin to unroll: shut, the plate's top was 19.3 mm from the rim against 9.9 open (rejection 786).
        # The crease sits creaseUp above the margin: 9 to 11 mm (Putterman), 8 to 10 (Wolfort; Kashkouli 2017), so 9.5;
        # the fold's edge stays at her show (lidShowUp 3.71; tarsal show 3.9 mm, Evans 2021). The pocket's depth follows
        # the fold's own taper round the ring (rf / foldThick: 0 on the lower lid and at the corners)
        for k in np.linspace(0, 1, 9)[1:]:      # (the platform, as before)
            a = a0 + (A1 - a0) * k; rows.append((a, M + (tL - M) * np.clip(a / show, 0, 1)))
        wq = np.maximum(np.clip(rf / max(pr['foldThick'], 1e-6), 0.0, 1.0), POCKET_MIN); top = a0 + pr.get('creaseUp', CREASE_UP); pk = np.maximum(top - A1, 0.0) * wq
        if C.get('gorge') is not None:      # (foldGorge, the pocket itself: from the punctum to the corner it drops no more than the dart rule allows, PUNCTUM_AT tan 30 / 1.5 = 2.4 mm, from its own depth at the punctum, and the roll keeps its size (wq) with it. Tailoring: the under collar's roll line must meet the forepart's exactly at the gorge, "the most crucial point", with the collar given 1/4 to 1/2 in of fullness so it rolls (historical-tailoring.com masterclass, Nov 2019). Surgery: a nasally tapered crease runs on toward the canthus and the epicanthal fold (PMC4536062). A floor on the fold's standoff instead was undone by the lid's own weight toward the corner and moved the pocket 0.4 mm)
            s_g, jp_, inner_ = C['gorge']; drop_ = PUNCTUM_AT * np.tan(np.radians(30.0)) / 1.5
            pfl = np.maximum(pk[jp_] - drop_ * (1 - sm(0.0, PUNCTUM_AT, s_g)), CANTHAL_FOLD * sm(0.0, 1.5 * CANTHAL_FOLD / np.tan(np.radians(30.0)), s_g)); pk = np.where(inner_, np.maximum(pk, pfl), pk)      # (the canthal fold: CANTHAL_FOLD at least, out to the canthus, where it ends over the dart rule's 1.5 x 1.0 / tan 30 = 2.6 mm)
            wq = np.where(inner_, np.maximum(wq, np.clip(pk / np.maximum(top - A1, 1e-6), 0.0, 1.0)), wq)
            print('fold gorge: pocket %.2f mm at the punctum, %.2f at the corner' % (float(pk[jp_]), float(pk[int(np.argmin(s_g))])))
        rp = np.minimum(1.0, 0.5 * pr['foldThick'] * wq); gp = POCKET_GAP * np.minimum(1.0, 4 * wq)
        if C.get('gorge') is not None: rp = np.where(C['gorge'][2], np.maximum(rp, np.minimum(SOOC, 0.5 * pk)), rp); gp = np.where(C['gorge'][2], np.maximum(gp, POCKET_GAP * np.minimum(1.0, pk / max(CANTHAL_FOLD, 1e-6))), gp)      # (the canthal fold is skin and muscle turned on itself: its roll no smaller than the skin-orbicularis complex, where its pocket has room)      # (the roll as the fold's edge, about 1 mm in radius as before; all of it shrinks with the fold toward the corners and is a speck on the lower lid)
        seg = []; u = np.linspace(0, 1, 40)[:, None]
        seg.append((A1 + pk * u, tL + 0 * u * rho0))      # (the pretarsal skin on up to the crease)
        q = np.linspace(0, np.pi, 8)[:, None]; seg.append((A1 + pk + 0.5 * gp * np.sin(q), tL + 0.5 * gp * (1 - np.cos(q))))      # (the turn at the crease)
        seg.append((A1 + pk - (pk - rp) * u, tL + gp + 0 * u * rho0))      # (the fold's underside, back down)
        q = np.linspace(0, POCKET_ROLL, 24)[:, None]; seg.append((A1 + rp - rp * np.sin(q), tL + gp + rp - rp * np.cos(q)))      # (the roll: its lowest point at the show line; it ends heading out and up, toward the brow, where the moulded sheet takes over as the fold's front. Laid on up the ball parallel to the plate, the front ran back under the rim, away from the brow)
        Ad = np.concatenate([np.broadcast_to(s_[0], (len(s_[0]), NTH)) for s_ in seg], 0); Hd = np.concatenate([np.broadcast_to(s_[1], (len(s_[1]), NTH)) for s_ in seg], 0)
        sd = np.r_[np.zeros((1, NTH)), np.cumsum(np.hypot(np.diff(Ad, axis=0), np.diff(Hd, axis=0)), 0)]; bq = sm(POCKET_MIN, POCKET_FLAT, np.clip(rf / max(pr['foldThick'], 1e-6), 0.0, 1.0))
        if C.get('gorge') is not None: bq = np.where(C['gorge'][2], np.maximum(bq, sm(0.0, SOOC, pk)), bq)      # (the gorge's pocket is not flattened onto the plate)
        pocket = np.zeros((len(rows) + POCKET_ROWS, NTH), bool); pk_r0 = len(rows); a_hi = np.full(NTH, -1e9); pk_crease = np.zeros(NTH, int)
        for k in range(1, POCKET_ROWS + 1):      # (the pocket's rows by arc length; all of them held where laid in the moulding: a pocket's rows packed into a speck on the lower lid and left free kinked the sheet there)
            t_ = sd[-1] * k / POCKET_ROWS; a_ = np.array([np.interp(t_[j], sd[:, j], Ad[:, j]) for j in range(NTH)]); h_ = np.array([np.interp(t_[j], sd[:, j], Hd[:, j]) for j in range(NTH)])
            up_ = a_ > a_hi; pk_crease[up_] = len(rows); a_hi = np.maximum(a_hi, a_)      # (the crease: the pocket's row furthest up the lid, column by column)
            fa = A1 + pk * k / POCKET_ROWS; a_ = fa + (a_ - fa) * bq; h_ = tL + (h_ - tL) * bq      # (where the fold runs out the pocket flattens onto the plate: a turn and roll shrunk to a speck is still a 180 degree fold in the mesh)
            pocket[len(rows)] = True; rows.append((a_, h_))
        print('fold pocket: crease %.1f mm up the lid, pocket %.2f mm deep at most, %.1f mm of skin from the show line round the pocket to the fold edge' % (float(np.median(top)), float(pk.max()), float(sd[-1].max())))
    else:
        for k in np.linspace(0, 1, 9)[1:]:
            a = a0 + (A1 - a0) * k; rows.append((a, M + (tL - M) * np.clip(a / show, 0, 1)))
    # the region's edge on the face: straight in from the front
    head = trimesh.Trimesh(V, F, process=False)

    def zface(rho):
        o = c + rho[:, None] * er + ez * 200.0; loc, ri, _ = _fast.rays(head.vertices, head.faces, o, np.repeat(-ez[None], len(o), 0), multiple_hits=True, mesh=head)
        z = np.full(len(o), -1e9); np.maximum.at(z, ri, loc[:, 2] - c[2]); return z

    def zface_on(hm, rho):
        o = c + rho[:, None] * er + ez * 200.0; loc, ri, _ = _fast.rays(hm.vertices, hm.faces, o, np.repeat(-ez[None], len(o), 0), multiple_hits=True, mesh=hm)
        z = np.full(len(o), -1e9); np.maximum.at(z, ri, loc[:, 2] - c[2]); return z
    zE, zE2 = zface(rhoE), zface(rhoE + 1.5); sl = ring_smooth(zE2 - zE); zE = ring_smooth(zE, 1.0); zE2 = zE + sl; tEp, tEz = 1.5 / np.hypot(1.5, zE2 - zE), (zE2 - zE) / np.hypot(1.5, zE2 - zE)
    # the fold's roll: from under itself on the platform, round its edge, until it heads for the brow. A full half
    # turn would send the fold's front back along the eyeball and leave a cave under the brow
    # the eyeball is not a plain sphere: the cornea stands off it. Its height by angle from the eye's axis, off the mesh
    dE = E - c; rE = np.linalg.norm(dE, axis=1); psE = np.degrees(np.arccos(np.clip(dE[:, 2] / rE, -1, 1))); pb = np.arange(0.0, 46.0, 1.0)
    cb = np.array([max(rE[(psE >= a_ - 1.0) & (psE < a_ + 1.0)].max(initial=r) - r, 0.0) for a_ in pb]); cb[-3:] = 0.0
    # the cornea's bulge is round about the eye's own axis, and the eye is turned to meet the viewer (GAZE_PAINT_UP 5.2
    # degrees down, the vergence inward): read about the head's forward axis, the ring's highest point (the cornea's low
    # side) was given to every direction. Measured on the mesh at 22 degrees from forward: 0.14 mm of cornea upward,
    # 0.80 downward, the table 0.80, so the upper lid's wet row was laid 0.7 mm off the eye (the lower 0.2 to 0.3).
    # With a direction (th_ degrees round the axis, as C['th']) the bulge is read by the angle from the eye's own axis
    axc = Rg @ np.array([0, 0, 1.]); paE = np.degrees(np.arccos(np.clip(dE @ axc / rE, -1, 1))); cbA = np.array([max(rE[(paE >= a_ - 0.5) & (paE < a_ + 0.5)].max(initial=r) - r, 0.0) for a_ in pb]); cbA[-3:] = 0.0
    bump_v = lambda d_: np.interp(np.degrees(np.arccos(np.clip(d_ @ axc / np.maximum(np.linalg.norm(d_, axis=-1), 1e-9), -1, 1))), pb, cbA, right=0.0)      # (mm of cornea over the sphere along the direction d_)

    def bump(ps_, th_=None):      # (mm of cornea over the sphere at ps_ degrees from the head's forward axis; th_ None: the ring's highest)
        if th_ is None: return np.interp(ps_, pb, cb, right=0.0)
        p_, t_ = np.radians(ps_), np.radians(th_); return bump_v(np.stack([side * np.sin(p_) * np.cos(t_), np.sin(p_) * np.sin(t_), np.cos(p_)], -1))
    P = []
    for a, h in rows:
        ro2, z2, nr2, nz2 = surf(a, rho0, zrow(a), r); onball = np.abs(np.hypot(ro2, z2) - r) < 1e-6; h2 = h + bump(np.degrees(np.arctan2(ro2, z2)), C['th']) * onball; P.append((ro2 + h2 * nr2, z2 + h2 * nz2))
    Kr = len(P) - 1      # (the crease's row: up to here the lid is the tarsal plate, a stiff plate on the eyeball)
    # the fold, in the plane (rho, z): from the crease at the platform's end its underside runs toward the viewer (10
    # degrees up from the eye's axis: a radial underside sends the fold's edge up and leaves an awning), then the
    # edge rolls until it heads for the brow
    Kp, Kz = P[-1]; rf = np.minimum(rf, np.maximum(ring_smooth(zE - Kz) + FOLD_PAST_RIM, 0.6)); re = np.minimum(1.0, 0.5 * rf); up_, uz_ = np.sin(np.radians(10.0)), np.cos(np.radians(10.0)); wp_, wz_ = uz_, -up_
    for k in np.linspace(0, 1, 5)[1:]: P.append((Kp + up_ * (rf - re) * k, Kz + uz_ * (rf - re) * k))
    Wp, Wz = P[-1]; cp_, cz_ = Wp + re * wp_, Wz + re * wz_; ae = np.clip(np.arctan2((rhoE - cp_) * wp_ + (zE - cz_) * wz_, (rhoE - cp_) * up_ + (zE - cz_) * uz_), 0.0, 0.75 * np.pi)
    for k in np.linspace(0, 1, 7)[1:]: al = ae * k; P.append((cp_ - re * wp_ * np.cos(al) + re * up_ * np.sin(al), cz_ - re * wz_ * np.cos(al) + re * uz_ * np.sin(al)))
    ro, z, nr, nz = surf(A1, rho0, zrow(A1), r); tp_, tz_ = nz, -nr
    Tp, Tz = P[-1]; wr = sm(0.05, 0.4, rf); tTp, tTz = tp_ + (up_ * np.cos(ae) + wp_ * np.sin(ae) - tp_) * wr, tz_ + (uz_ * np.cos(ae) + wz_ * np.sin(ae) - tz_) * wr
    tn = np.hypot(tTp, tTz); tTp, tTz = tTp / tn, tTz / tn
    chp, chz = rhoE - Tp, zE - Tz; Lc = np.hypot(chp, chz); dt = chz / Lc; hp, hz = dt * chp / Lc, -(1 - dt * chz / Lc)      # (into the orbit: -z less its part along the line)
    D = C['hol'] / 0.75; B1 = (Tp + 0.2 * Lc * tTp + hp * D, Tz + 0.2 * Lc * tTz + hz * D); B2 = (rhoE - 0.35 * Lc * tEp + hp * D, zE - 0.35 * Lc * tEz + hz * D)
    for u in np.linspace(0, 1, 23)[1:]:
        v = 1 - u; p = v ** 3 * Tp + 3 * v * v * u * B1[0] + 3 * v * u * u * B2[0] + u ** 3 * rhoE; q = v ** 3 * Tz + 3 * v * v * u * B1[1] + 3 * v * u * u * B2[1] + u ** 3 * zE
        cr = np.hypot(p, q); rm = r + tL; k = (0.5 * (cr + rm + np.sqrt((cr - rm) ** 2 + 0.25)) - 0.25 * np.exp(-np.maximum(cr - rm, 0))) / cr
        k = np.where(u < 1, 1 + (k - 1) * (1 - C['nasal']), 1.0); P.append((p * k, q * k))      # (the ball's floor, not at the inner corner where the lid is off the ball)
    # STAGE ONE, the hollow, built on its own (it knows the eyeball, the rim, the brow and the nose, and nothing of the
    # lids): one sheet from a ring on the eyeball under closed-lid skin, over the fat pad and the rim's tissue, through
    # the rim's skin and out over the nose's wall, the brow ridge, the cheek and the temple to the face as it is.
    Rs = lambda ps_: r + tL + bump(np.degrees(ps_)); NAi, NB = 22, 14; rOut = rhoE + Wb
    Mrim = c + rhoE[:, None] * er + (cornea - EH.rim_back(C['th'], pr))[:, None] * ez; Trim = EH.rim_tissue(C['th'], pr)

    def one_sided(Pq, K, KT, centre, need, k, mask=None):
        d_ = Pq - centre; n_ = np.maximum(np.linalg.norm(d_, axis=1), 1e-9); lo = n_ < need + 0.02
        if mask is not None: lo &= mask
        K[lo] += k; KT[lo] += k * (centre + d_ * (need / n_)[:, None])[lo]

    drape = pr.get('drape', 1.0) > 0; tens = (0.6 / pr.get('bendLen', BEND_LEN)) ** 2 if drape else 0.0      # (the grid's cells are about 0.6 mm)
    zR = ring_smooth(zT, 2.0)      # (the rim's skin is the builder's curve itself. Read back off the face's facets it carried their ripple, up to 0.5 mm from column to column, and ribbed the whole hollow)

    def hollow():
        ps0 = np.arcsin(HOLLOW_IN / (r + tL)); rowsA = [(Rs(ps_) * np.sin(ps_) + 0 * rhoE, Rs(ps_) * np.cos(ps_) + 0 * rhoE) for ps_ in (ps0, ps0 + np.radians(2.0))]; p1, z1 = rowsA[1]
        for k_ in range(2, NAi + 1):
            f_ = (k_ - 1) / (NAi - 1); ro_ = p1 + (rhoE - p1) * f_; zs_ = np.sqrt(np.maximum((r + tL) ** 2 - ro_ ** 2, 0)); rowsA.append((ro_, np.maximum(z1 + (zR - z1) * f_, zs_)) if k_ < NAi else (ro_, zR))
        for k_ in range(1, NB + 1): rowsA.append((rhoE + Wb * k_ / NB, ring_smooth(zface(rhoE + Wb * k_ / NB), 1.0)))
        GA = np.stack([c + p_[:, None] * er + q_[:, None] * ez for p_, q_ in rowsA], 0); nA = len(rowsA); fixedA = np.zeros((nA, NTH), bool); fixedA[:2] = True; fixedA[NAi] = not drape; fixedA[nA - 2:] = True
        RIM0 = GA[NAi].copy(); lig = LIG_MID + (1 - LIG_MID) * np.cos(np.radians(C['th'])) ** 2
        ZF = GA[NAi:, :, 2].copy()      # (the face outside the rim as it stands: the brow ridge, the nose's wall, the cheek and the temple are masses the skin lies on)
        # the fat under the brow: a round standing pad mm forward of the line from the eyeball's skin (where a crease would be) to the rim's skin
        psc = np.arcsin(8.5 / (r + tL)); A_ = c + (Rs(psc) * np.sin(psc)) * er + (Rs(psc) * np.cos(psc)) * ez; B_ = GA[NAi]; pad = EH.fat_pad(C['th'], pr); ch = B_ - A_; Lch = np.linalg.norm(ch, axis=1)
        nn_ = np.cross(np.cross(ch, ez + 0 * ch), ch); nn_ /= np.maximum(np.linalg.norm(nn_, axis=1), 1e-9)[:, None]; Rp = (Lch ** 2 / 4 + pad ** 2) / np.maximum(2 * pad, 1e-6); Cp = (A_ + B_) / 2 + nn_ * (pad - Rp)[:, None]

        def springsA(Pq, rw, cl):
            K = np.zeros(len(Pq)); KT = np.zeros((len(Pq), 3)); d_ = Pq - c; n_ = np.linalg.norm(d_, axis=1)
            one_sided(Pq, K, KT, c, r + tL + bump_v(d_), 30.0, rw < NAi)      # (the eyeball and cornea under the lid's thickness)
            one_sided(Pq, K, KT, Mrim[cl], Trim[cl], 10.0)      # (the tissue over the bony rim)
            if drape:      # (every mass is a contact: the skin is pulled taut over them and is held nowhere but at its two edges)
                one_sided(Pq, K, KT, Cp[cl], Rp[cl], 10.0, (rw > 1) & (rw < NAi) & (pad[cl] > 0.05))
                out = rw >= NAi; kq = np.clip((np.hypot(d_[:, 0], d_[:, 1]) - rhoE[cl]) / Wb[cl] * NB, 0, NB - 1e-6); k0 = kq.astype(int); zf = ZF[k0, cl] * (1 - (kq - k0)) + ZF[np.minimum(k0 + 1, NB), cl] * (kq - k0)
                lo = out & (Pq[:, 2] < zf + 0.02); T_ = Pq.copy(); T_[:, 2] = zf; K[lo] += 10.0; KT[lo] += 10.0 * T_[lo]
                at = rw == NAi; kl = LIG_K * lig[cl] * at; K += kl; KT += kl[:, None] * RIM0[cl]; return K, KT      # (the retaining ligaments tie the skin to the rim: without them a taut sheet bridges from the eyeball straight to the nose's ridge)
            m_ = (rw > 1) & (rw < NAi); d2 = Pq - Cp[cl]; n2 = np.maximum(np.linalg.norm(d2, axis=1), 1e-9); kp = 3.0 * EH._s(0.0, 0.5, pad[cl]) * m_      # (the fat pad: the skin lies on it, held both ways. As a contact
            K += kp; KT += kp[:, None] * (Cp[cl] + d2 * (Rp[cl] / n2)[:, None])      # it lifted every few columns clear of their neighbours and ribbed the fold)
            return K, KT
        return lid_shell.relax_soft(GA, fixedA, springsA, tension=tens, iters=120 if drape else 60)
    def sleeve(W0, swell=True):
        """rows from the solved wet row inward (toward the pupil) along the surface the lid lies on: down through the
        meniscus onto the ball, and at the inner corner across the lacus (the caruncle's swell) to the ball's flank (the
        plica's fold). Returned outermost-first so they join the lid's rows as one sheet: [innermost, ..., next to wet]"""
        Rf = LACUS_ROUND; ph1 = np.arccos(np.clip((zc + Rf) / (r + Rf), -1, 1)); sb = r * ph1; rhoc = (r + Rf) * np.sin(ph1)
        p0 = np.arcsin(np.minimum(rho0 / r, 1)); onb = (p0 < ph1) & (rho0 < r); onf = ~onb & (rho0 < rhoc)
        s0 = np.where(onb, r * p0, np.where(onf, r * ph1 + Rf * (ph1 - np.arcsin(np.clip((rhoc - rho0) / Rf, -1, 1))), r * ph1 + Rf * ph1 + rho0 - rhoc))
        off = np.maximum(s0 - sb, 0.0)      # (how far the wet point lies off the ball along the surface: 0 except at the inner corner)
        d_en = angdist(C['th'], C['a_en']); cw = np.exp(-(d_en / CAR_HALF) ** 2); pw = np.exp(-(d_en / PLICA_HALF) ** 2) * sm(0.3, 1.5, off + 0.0 * d_en)
        pw = np.maximum(pw, np.exp(-(d_en / PLICA_HALF) ** 2) * sm(0.0, 0.5, ring_smooth(off, 6.0)))
        Lend = MENISCUS + SLEEVE_LAP + off + PLICA_W * pw
        ro0, z0, n0r, n0z = surf(0 * rho0, rho0, zc, r); f0 = FILM + bump(np.degrees(np.arctan2(ro0, z0)), C['th']) * (np.abs(np.hypot(ro0, z0) - r) < 1e-6); A0 = c + (ro0 + f0 * n0r)[:, None] * er + (z0 + f0 * n0z)[:, None] * ez; dW = W0 - A0      # (the wet row as laid: over the cornea it stands on the cornea's bump too; without it the sheet stepped 0.86 mm at the upper lid's wet line)
        rows_ = []
        for f_ in np.linspace(0, 1, SLEEVE_ROWS + 1)[1:]:
            L = f_ * Lend; ro_, z_, nr_, nz_ = surf(-L, rho0, zc, r)
            h_ = FILM * (1 - sm(0.0, MENISCUS, L)) - SLEEVE_TUCK * sm(MENISCUS, Lend, L)      # (the tear meniscus: from the margin's back edge down onto the ball, then just under it)
            wq = 0.0
            if pr.get('plicaEdge', 0) > 0:
                # EXPERIMENTAL. The plica is a fold with a free crescent edge and a pocket under it, about 2 mm deep
                # (Wolff's Anatomy of the Eye and Orbit, as quoted in en.wikipedia.org/wiki/Plica_semilunaris_of_conjunctiva);
                # the eyeball passes behind the edge (John 2026-12-18, with a photo: "there is a hole that joins the
                # socket"). The sheet was laid from the caruncle straight onto the ball and tucked into it, one skin with
                # the white. Here its last rows at the inner corner are the fold: up to a crest PLICA_STAND off the ball,
                # round the free edge, and back under itself PLICA_POCKET toward the corner on the ball
                wq = sm(0.0, 0.3, pw); Lc = MENISCUS + off + PLICA_W * pw; st = PLICA_STAND * pw; kk = int(round(f_ * SLEEVE_ROWS))
                if kk <= SLEEVE_ROWS - 3: Ln = Lc * kk / (SLEEVE_ROWS - 3); hx = FILM * (1 - sm(0.0, MENISCUS, Ln)) + st * sm(Lc - np.maximum(PLICA_POCKET * pw, 1e-3), Lc, Ln)
                elif kk == SLEEVE_ROWS - 2: Ln = Lc + 0.5 * st; hx = 0.5 * st
                elif kk == SLEEVE_ROWS - 1: Ln = Lc + 0.0 * st; hx = 0.02 + 0 * st
                else: Ln = Lc - PLICA_POCKET * pw; hx = -SLEEVE_TUCK + 0 * st
                L = L * (1 - wq) + Ln * wq; ro_, z_, nr_, nz_ = surf(-L, rho0, zc, r); h_ = h_ * (1 - wq) + hx * wq
            t_ = np.clip(L / np.maximum(off, 1e-6), 0, 1) * (off > 0.3); h_ = h_ + swell * CAR_STAND * cw * np.sin(np.pi * t_) ** 0.7 * (off > 0.3)      # (the caruncle: the lacus's floor swelling between the lids' wet rows and the ball)
            q_ = L - off - 0.5 * PLICA_W; h_ = h_ + (1 - wq) * PLICA_FOLD * pw * np.exp(-(q_ / np.where(q_ < 0, 0.6, 0.35)) ** 2)      # (the plica: a fold of the sheet on the ball, its steep side toward the cornea)
            bmp = bump(np.degrees(np.arctan2(ro_, z_)), C['th']) * (np.abs(np.hypot(ro_, z_) - r) < 1e-6)
            Pq = c + (ro_ + (h_ + bmp) * nr_)[:, None] * er + (z_ + (h_ + bmp) * nz_)[:, None] * ez + dW * (1 - sm(0.0, 1.0, L))[:, None]
            rows_.append(Pq)
        return np.stack(rows_[::-1], 0)
    if pr.get('mould', 0) > 0:      # (the sculptor's order: masses, moulding, carving; eye_mould.py)
        import eye_mould as EM
        G0 = np.stack([c + p_[:, None] * er + q_[:, None] * ez for p_, q_ in P[:Kr + 1]], 0)
        couple = pr.get('sleeve', 0) > 0 and pr.get('couple', 1) > 0; KrM = Kr; soft = None
        if couple:      # (the conjunctiva's rows and the lid plate solved with the skin as one shell: eye_mould.stages, soft)
            # the caruncle as a mass in the lacus (a sculptor adds the mass and lays the skin over it; as a shape the sheet was only
            # drawn to, tension pulled it down to 0.2 to 0.6 mm). Sized from the gap the lids leave, not an absolute size (John
            # 2026-12-18): it takes the nasal CAR_SHARE of the lacus's length, stays a tear meniscus off each lid, and stands
            # half its breadth (Valencia 2019: 1.5 mm standing, about 3 mm broad)
            W_ = G0[0]; ie = int(np.argmin(angdist(C['th'], C['a_en']))); e_ = er[ie]; v_ = np.cross(ez, e_); q_ = W_ - c; u_ = q_ @ e_; w_ = q_ @ v_
            rho1 = float(r * np.sin(np.arccos(np.clip((zc[ie] + LACUS_ROUND) / (r + LACUS_ROUND), -1, 1)))); span = float(u_[ie] - rho1)
            if pr.get('seatPunctum', 0) > 0:      # (EXPERIMENTAL: the lacus runs from the canthus to the puncta, which dip into its lake (eyeplastics.com): its length is the puncta's distance from the corner measured along the corner's axis, PUNCTUM_AT along each lid. With lids meeting at 60 degrees that is 6.25 cos 30 = 5.4 mm, against the 5 mm of a 3 mm caruncle beside a 2 mm plica (Nature Eye 2009; PMC3566239): the same length reached two ways. The flat seat's own length, corner to where the seat meets the ball, shrank to 3.2 mm once the depth was derived, and the caruncle with it)
                sg_ = np.linalg.norm(np.roll(W_, -1, 0) - W_, axis=1); ua_ = []
                for sn_ in (1, -1):
                    acc_ = 0.0
                    for k_ in range(1, 60):
                        acc_ += sg_[(ie + sn_ * k_ - (1 if sn_ > 0 else 0)) % NTH]
                        if acc_ >= PUNCTUM_AT: ua_.append(float(u_[(ie + sn_ * k_) % NTH])); break
                span = float(u_[ie] - np.mean(ua_))
            ax_a = 0.5 * CAR_SHARE * span; uc = float(u_[ie]) - MENISCUS - ax_a
            nr_ = angdist(C['th'], C['a_en']) < 70; up_ = nr_ & (w_ > 0); lo_ = nr_ & (w_ < 0); wu_ = np.interp(uc, np.sort(u_[up_]), w_[up_][np.argsort(u_[up_])]); wl_ = np.interp(uc, np.sort(u_[lo_]), w_[lo_][np.argsort(u_[lo_])])
            ax_b = max(0.5 * (wu_ - wl_) - MENISCUS, 0.3); ax_a = min(ax_a, 1.5 * ax_b + 10 * (ax_b > 1.0)); ax_h = min(ax_a, ax_b)
            car = dict(c=(c + uc * e_ + 0.5 * (wu_ + wl_) * v_ + zc[ie] * ez).tolist(), e=e_.tolist(), v=v_.tolist(), ax=[float(ax_a), float(ax_b), float(ax_h)], span=span, gap=float(wu_ - wl_))
            print('caruncle mass: lacus %.2f mm long, lids %.2f mm apart at its middle; %.2f across, %.2f high, stands %.2f mm' % (span, wu_ - wl_, 2 * ax_a, 2 * ax_b, ax_h))
            G0 = np.concatenate([sleeve(G0[0], swell=False), G0], 0); KrM = Kr + SLEEVE_ROWS
            if pocket is not None: pocket = np.concatenate([np.zeros((SLEEVE_ROWS, NTH), bool), pocket], 0)
            soft = dict(n_sleeve=SLEEVE_ROWS, n_margin=6, zlacus=c[2] + zc, film=FILM, car=(None if pr.get('carBody', 0) > 0 else car), tuck=SLEEVE_TUCK)
        mk = hashlib.sha1(json.dumps([hashlib.sha1(V.tobytes()).hexdigest(), side, {k: pr[k] for k in sorted(pr) if not isinstance(pr[k], str)}, hashlib.sha1(open(__file__, 'rb').read()).hexdigest(), hashlib.sha1(open(EH.__file__, 'rb').read()).hexdigest()], sort_keys=True).encode()).hexdigest()[:16]
        G, nR, shell = EM.stages(dict(c=c, r=r, tL=tL, er=er, ez=ez, G0=G0, Kr=KrM, soft=soft, pr=pr, C=C, tip=C['tip'], rhoE=rhoE, Wb=Wb, zR=zR, Mrim=Mrim, Trim=Trim, NB=14, NTH=NTH, bump_v=bump_v, zface_in=lambda q_: ring_smooth(zface_on(head_in, q_), 1.0), zface=lambda q_: ring_smooth(zface(q_), 1.0), zface_raw=zface, bump=bump, zfloor=c[2] + np.minimum(zc, zc[int(np.argmin(angdist(C['th'], C['a_en'])))]) + tL,
                                      LIG_K=LIG_K, LIG_MID=LIG_MID, BEND_LEN=BEND_LEN, key=mk, cache=cache, pocket=pocket))
    else:
        key = hashlib.sha1(json.dumps([open(geo, 'rb').read().__len__(), hashlib.sha1(V.tobytes()).hexdigest(), side, {k: pr[k] for k in sorted(pr) if k in EH.PARAMS or k in ('eyeAhead', 'lidThick', 'drape', 'bendLen')}, [hashlib.sha1(open(f_, 'rb').read()).hexdigest() for f_ in (__file__, EH.__file__, lid_shell.__file__)]], sort_keys=True).encode()).hexdigest()[:16]
        cf = os.path.join(cache, 'hollow_%s.npz' % key) if cache else None; t0 = time.time()
        if cf and os.path.exists(cf): HA = np.load(cf)['HA']; hol_info = dict(cached=True)
        else:
            HA, hol_info = hollow(); hol_info['cached'] = False
            if cf: os.makedirs(cache, exist_ok=True); np.savez_compressed(cf, HA=HA)
        hol_info['seconds'] = round(time.time() - t0, 2); t0 = time.time()
        # STAGE TWO, the eye: the lids solved into the hollow as built. Pinned: the tarsal plate (rows to the crease, the
        # crease a hinge) and the hollow from just inside the rim outward. Free: the skin between, which lies on the hollow
        # (an attachment that fades in over CREASE_SOFT mm from the crease) and dips to the crease; the eyeball and the
        # inner corner's seat are contacts
        NF, jn = 16, NAi - 2; A_ = G0 = np.stack([c + p_[:, None] * er + q_[:, None] * ez for p_, q_ in P[:Kr + 1]], 0); Kc = G0[Kr]
        free0 = np.stack([Kc + (HA[jn] - Kc) * ((i_ + 1) / (NF + 1)) for i_ in range(NF)], 0); HT = HA[jn:]
        if drape:      # (the sheet's slope at the hollow's edge is read from two pinned rows, in rows, not mm: with the hollow's rows 1.3 mm apart and the free rows 0.5, the sheet arrived three times too fast and piled up as a wall at the crease. A pinned row is added one free row's step along the hollow)
            stp = np.linalg.norm(HA[jn] - Kc, axis=1) / (NF + 1); e_ = HA[jn + 1] - HA[jn]; HT = np.concatenate([HA[jn:jn + 1], (HA[jn] + e_ * np.minimum(stp / np.maximum(np.linalg.norm(e_, axis=1), 1e-9), 0.9)[:, None])[None], HA[jn + 1:]], 0)
        G = np.concatenate([G0, free0, HT], 0); nR = len(G)
        fixed = np.ones((nR, NTH), bool); fixed[Kr + 1:Kr + 1 + NF] = False; zfloor = c[2] + np.minimum(zc, zc[int(np.argmin(angdist(C['th'], C['a_en'])))]) + tL      # (the skin's floor is the corner's own seat and no higher: with the string seat the lids' line rises away from the corner, and a floor that rose with it lifted the skin under the lower lid into a cliff)
        Hr = np.hypot(HA[:NAi + 1, :, 0] - c[0], HA[:NAi + 1, :, 1] - c[1]); Hz = HA[:NAi + 1, :, 2]

        def springsB(Pq, rw, cl):
            K = np.zeros(len(Pq)); KT = np.zeros((len(Pq), 3)); d_ = Pq - c; n_ = np.linalg.norm(d_, axis=1); rq = np.hypot(d_[:, 0], d_[:, 1])
            zt = np.array([np.interp(rq[i_], Hr[:, cl[i_]], Hz[:, cl[i_]]) for i_ in range(len(Pq))]); kf = 3.0 * EH._s(0.0, CREASE_SOFT, np.linalg.norm(Pq - Kc[cl], axis=1))
            T_ = Pq.copy(); T_[:, 2] = zt
            if drape:      # (draped: the same masses as the hollow's, and the skin taut between the crease and the hollow's pinned rows; the closed-lid hollow itself is no floor, the open lid's skin lies under it)
                kf = 0 * kf; psc = np.arcsin(8.5 / (r + tL)); A2 = c + (Rs(psc) * np.sin(psc)) * er + (Rs(psc) * np.cos(psc)) * ez; B2_ = HA[NAi]; pad = EH.fat_pad(C['th'], pr) * (1 - C['nasal']); ch = B2_ - A2; Lch = np.linalg.norm(ch, axis=1)
                nn_ = np.cross(np.cross(ch, ez + 0 * ch), ch); nn_ /= np.maximum(np.linalg.norm(nn_, axis=1), 1e-9)[:, None]; Rp = (Lch ** 2 / 4 + pad ** 2) / np.maximum(2 * pad, 1e-6); Cp = (A2 + B2_) / 2 + nn_ * (pad - Rp)[:, None]
                tq_ = ((Pq - A2[cl]) * ch[cl]).sum(1) / Lch[cl] ** 2      # (the pad lies between the crease's ring and the rim, and not over the inner corner: the canthal tendon is there, the nasal fat is above it)
                one_sided(Pq, K, KT, Cp[cl], Rp[cl], 10.0, (pad[cl] > PAD_MIN) & (tq_ > 0) & (tq_ < 1))      # (a thin pad's sphere is the whole slab under the crease-to-rim line, which is no fat at all: below PAD_MIN there is no pad); one_sided(Pq, K, KT, Mrim[cl], Trim[cl], 10.0)
            K += kf; KT += kf[:, None] * T_      # (the skin lies on the hollow)
            one_sided(Pq, K, KT, c, r + tL + bump_v(d_), 30.0)
            lo = Pq[:, 2] < zfloor[cl] + 0.02; T_ = Pq.copy(); T_[:, 2] = zfloor[cl]; K[lo] += 30.0; KT[lo] += 30.0 * T_[lo]      # (the inner corner's seat)
            return K, KT
        G, shell = lid_shell.relax_soft(G, fixed, springsB, hinge=Kr, tension=tens, iters=240 if drape else 60, damp=0.35 if drape else 0.7); shell['seconds'] = round(time.time() - t0, 2); shell = dict(hollow=hol_info, eye=shell)
    if pr.get('stage', 2) < 2 and not pr.get('mould', 0): G = HA; nR = len(G)      # (stage=1 writes the hollow alone, under closed-lid skin, to look at)
    return _finish(V, F, d, side, pr, c, r, er, ez, C, rOut, G, nR, locals().get('car'), sleeve, head,
                   dict(shell=shell, nose_bone_back=nose_bone_back, lift=lift, rim_move=rim_move, lean=lean, rb=rb, brow_now=brow_now, back=back, bump=bump, zc=zc,
                        pocket=(dict(r0=pk_r0, n=POCKET_ROWS, crease=pk_crease.tolist()) if pocket is not None else None)))


def _finish(V, F, d, side, pr, c, r, er, ez, C, rOut, G, nR, car, sleeve, head, ex):
    """the build's tail, shared by the Python and the Rust paths: the uncoupled sheet, the faces, the fornix, the lacus,
    the cut and the stitch, the conjunctiva's tag and the info"""
    th, rho0 = np.radians(C['th']), C['rho0']; shell, nose_bone_back, lift, rim_move, lean, rb, brow_now, back = (ex[k_] for k_ in ('shell', 'nose_bone_back', 'lift', 'rim_move', 'lean', 'rb', 'brow_now', 'back'))
    bump, zc = ex['bump'], np.asarray(C['zc'])      # (the cornea's height off the sphere; the corner's plane, crest-hung when crestFixed)
    sleeve_on = pr.get('sleeve', 0) > 0      # (EXPERIMENTAL, off by default until accepted: pass sleeve=1)
    sleeve_on = sleeve_on and pr.get('stage', 2) >= 2
    if sleeve_on and sleeve is not None and not (pr.get('mould', 0) > 0 and pr.get('couple', 1) > 0): G = np.concatenate([sleeve(G[0]), G], 0); nR = len(G)      # (uncoupled: laid on after the solve)
    pv = G.reshape(-1, 3); idx = lambda i, j: i * NTH + (j % NTH); pf = []
    for i in range(nR - 1):
        for j in range(NTH): pf += [(idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)), (idx(i, j), idx(i + 1, j + 1), idx(i, j + 1))]
    # the fornix: the conjunctiva lining the orbit behind the lids, a band just off the eyeball from SAC_FROM degrees off
    # its axis back to SAC_TO. Unseen except through the corners, where the opening runs to the ball's edge (the outer
    # corner's wet point is 11 mm off the axis, 72 degrees round the ball): without it the corner showed the head's
    # inside as a black triangle. Lit by the bake it is the canthal angle's shadow
    if pr.get('stage', 2) >= 2:
        o0 = len(pv); phs = np.radians(np.linspace(SAC_FROM, SAC_TO, 9)); sac = np.concatenate([c + (r + SAC_OFF) * (np.sin(f_) * er + np.cos(f_) * ez) for f_ in phs], 0)
        pv = np.r_[pv, sac]
        for i in range(len(phs) - 1):
            for j in range(NTH): a_, b_ = o0 + i * NTH + j, o0 + i * NTH + (j + 1) % NTH; pf += [(a_, a_ + NTH, b_ + NTH), (a_, b_ + NTH, b_)]
    # the lacus: the inner corner's floor between the lids, behind the ball's edge
    nas = np.nonzero(-np.cos(th) * rho0 > 9.5)[0]
    if len(nas) > 2 and pr.get('stage', 2) >= 2 and not sleeve_on:      # (with the sleeve the lacus is the sheet's own swell)
        # the caruncle fills it: a soft ovoid mound (5 mm high, 3 mm broad: Eye 2008, doi 10.1038/eye.2008.316), not a pit.
        # A flat floor 0.3 mm behind the wet row sat 1.2-1.7 mm under the corner's margins (section cut), so the bake
        # shadowed it and the corner read as a dark triangle. Rings from the wet row in to a centre raised CARUNCLE_RISE,
        # in an elliptical cap (rise * sqrt(1 - t^2) at fraction t of the way out)
        order = nas[np.argsort((C['th'][nas] - C['a_en'] + 180) % 360)]; B = pv[order]; ctr = B.mean(0)
        prev = order; ts = np.linspace(1, 0, CARUNCLE_RINGS + 1)[1:]
        for t_ in ts:
            if t_ > 1e-9:
                ring = ctr + t_ * (B - ctr) + ez * CARUNCLE_RISE * np.sqrt(1 - t_ * t_); ri = len(pv) + np.arange(len(order)); pv = np.r_[pv, ring]
                for k in range(len(order) - 1): pf += [(prev[k], ri[k + 1], prev[k + 1]), (prev[k], ri[k], ri[k + 1])]
                prev = ri
            else:
                ci = len(pv); pv = np.r_[pv, (ctr + ez * CARUNCLE_RISE)[None]]
                for a, b in zip(prev[:-1], prev[1:]): pf.append((ci, b, a))
    # the head with the old region cut out, and the two edges stitched
    dv = V - c; rv = np.hypot(dv[:, 0], dv[:, 1]); tv = np.degrees(np.arctan2(dv[:, 1], side * dv[:, 0])) % 360
    rEv = np.interp(tv, np.r_[C['th'], 360.0], np.r_[rOut, rOut[0]]); inside = (rv < rEv + 0.8) & (dv[:, 2] > -24)
    cut = inside[F].any(1); keep = F[~cut]; cutv = np.zeros(len(V), bool); cutv[F[cut].ravel()] = True; keptv = np.zeros(len(V), bool); keptv[keep.ravel()] = True
    # the hole's edge, walked along its own edges (a jagged edge is not in angle order)
    ke = np.sort(np.r_[keep[:, [0, 1]], keep[:, [1, 2]], keep[:, [2, 0]]], 1); ue, cnt = np.unique(ke, axis=0, return_counts=True); be = ue[cnt == 1]
    be = be[cutv[be].all(1) & (dv[be, 2] > -24).all(1) & (rv[be] < rEv[be] + 6).all(1)]; nb = {}
    for u_, v_ in be: nb.setdefault(int(u_), []).append(int(v_)); nb.setdefault(int(v_), []).append(int(u_))
    start = int(be[np.argmax(dv[be[:, 0], 2]), 0]); loop = [start]; prev = -1
    while True:
        nx = [w for w in nb[loop[-1]] if w != prev]
        if not nx or nx[0] == start or len(loop) > len(be) + 5: break
        prev = loop[-1]; loop.append(nx[0])
    loop = np.array(loop); tl = np.degrees(np.unwrap(np.radians(tv[loop])))
    if tl[-1] < tl[0]: loop = loop[::-1]
    loop = np.roll(loop, -int(np.argmin(tv[loop]))); tl = np.degrees(np.unwrap(np.radians(tv[loop]))); tl = np.maximum.accumulate(tl)
    off = len(V); outer = (nR - 1) * NTH + np.arange(NTH) + off; st = []; i = j = 0; nl = len(loop); ta = C['th']; tb = tl
    while i < NTH or j < nl:      # (zip the two rings by angle)
        a_next = ta[i + 1] if i + 1 < NTH else 360.0 + ta[0]; b_next = tb[j + 1] if j + 1 < nl else 360.0 + tb[0]
        if j >= nl or (i < NTH and a_next <= b_next): st.append((outer[i % NTH], loop[j % nl], outer[(i + 1) % NTH])); i += 1
        else: st.append((outer[i % NTH], loop[j % nl], loop[(j + 1) % nl])); j += 1
    # the seam's triangles span the gap between the ring and the hole's jagged edge (up to a mesh edge wide) as flat
    # chords; over the brow ridge the chords stood off the curved surface and shaded as a comb of teeth (line flow
    # gauge). Each rung (ring point to hole point) gets a midpoint laid on the face, so the seam follows the surface
    allv = np.r_[V, pv]; ring_set = set(int(q_) for q_ in outer); mids = {}; mp = []; st2 = []

    def mid(u_, v_):
        k_ = (min(u_, v_), max(u_, v_))
        if k_ not in mids: mids[k_] = len(allv) + len(mp); mp.append(0.5 * (allv[u_] + allv[v_]))
        return mids[k_]
    for a_, b_, c_ in st:
        a_, b_, c_ = int(a_), int(b_), int(c_)
        if (a_ in ring_set) and (c_ in ring_set): m1, m2 = mid(a_, b_), mid(b_, c_); st2 += [(a_, m1, c_), (m1, m2, c_), (m1, b_, m2)]
        else: m1, m2 = mid(a_, b_), mid(a_, c_); st2 += [(a_, m1, m2), (m1, b_, c_), (m1, c_, m2)]
    if mp:
        mp = np.array(mp); o_ = mp + np.array([0, 0, 60.0]); loc, ri, _ = _fast.rays(head.vertices, head.faces, o_, np.repeat([[0, 0, -1.0]], len(o_), 0), multiple_hits=True, mesh=head)
        zb_ = np.full(len(mp), -1e9); np.maximum.at(zb_, ri, loc[:, 2]); ok_ = np.abs(zb_ - mp[:, 2]) < 4.0; mp[ok_, 2] = zb_[ok_]; allv = np.r_[allv, mp]
    allf = np.r_[keep, np.array(pf) + off, np.array(st2)]
    # windings: the generated faces must face out of the head like the skin's
    m = trimesh.Trimesh(allv, allf, process=False); gen = np.arange(len(keep), len(allf)); fn = m.face_normals[gen]; fc = m.triangles_center[gen] - c
    if (fn * fc).sum(1).mean() < 0: allf[gen] = allf[gen][:, ::-1]
    corner_part = None
    if pr.get('carBody', 0) > 0 and sleeve_on and pr.get('mould', 0) > 0 and pr.get('couple', 1) > 0:
        # EXPERIMENTAL. The inner corner as its own parts, not one taut skin (John 2026-12-18, with a photo: "there is a
        # hole that joins the socket"). Duane's Foundations vol. 1 ch. 29 (oculist.net/downaton502/prof/ebook/duanes/pages/
        # v7/v7c029.html): the caruncle is "a small, flesh-like body" lying in the lacus lacrimalis "to the medial side
        # of the plica semilunaris", a cut-off piece of the lower lid's margin; the plica is a fold of conjunctiva, more
        # or less vertical, its concavity facing laterally, and "because the lateral border is free, a cul-de-sac of
        # approximately 2 mm in depth is formed when the globe is adducted" (practically nonexistent in abduction);
        # medially "the forniceal structures are replaced by the caruncle and the plica semilunaris".
        # So: the lids' skin is only the lacus's floor (no mass under it). The caruncle is a body standing on that
        # floor, a meniscus off each lid. The plica is a band of thickness PLICA_STAND on the eyeball's flank, from the
        # hollow out to a free rounded edge PLICA_W on. Between the two the floor shows: the cleft. They are the eye
        # mesh's own caruncle grid (the page's orbitCaruncle, 29 x 17 points, u from the nose to the plica's edge), so
        # they take the eye's wet finish and its flesh tint.
        nu_, nv_ = 28, 16; ie = int(np.argmin(angdist(C['th'], C['a_en']))); e_ = np.array(car['e']); v_ = np.array(car['v']); cc = np.array(car['c']); ax_a, ax_b, ax_h = car['ax']; uc = float((cc - c) @ e_)
        TH = float(pr.get('plicaSpan', 26.0)); Tp = PLICA_STAND; dth = (np.arange(nv_ + 1) / nv_ - 0.5) * 2 * TH; kcol = ie + dth / (360.0 / NTH)
        zcj = np.interp(kcol, np.arange(-NTH, 2 * NTH), np.tile(zc, 3)); thj = np.radians(C['th'][ie] + dth); erj = np.cos(thj)[:, None] * np.array([side, 0, 0.]) + np.sin(thj)[:, None] * np.array([0, 1., 0])
        Rf = LACUS_ROUND; ph1 = np.arccos(np.clip((zcj + Rf) / (r + Rf), -1, 1)); sb = r * ph1; sf = sb + Rf * ph1; rhoc = (r + Rf) * np.sin(ph1); gj = np.exp(-(dth / PLICA_HALF) ** 2)
        s_n = sf + (uc + ax_a + 0.4 - rhoc); s_l = np.maximum(sf + (uc - ax_a - rhoc), sb + 0.2); s_e = sb - PLICA_W; NC = 16; pts = np.zeros((nu_ + 1, nv_ + 1, 3))
        Sh_ = G[:SLEEVE_ROWS].reshape(-1, 3); dS_ = np.hypot((Sh_ - cc) @ e_, (Sh_ - cc) @ v_); zs0 = float(np.median(Sh_[dS_ < max(0.6 * min(ax_a, ax_b), 0.8), 2]))      # (the skin's floor under the caruncle: it hangs between the lids' wet rows, about 1 mm over the lacus's plane)
        for i in range(nu_ + 1):
            if i <= NC: s_ = s_n + (s_l - s_n) * i / NC; hx = None
            elif i <= nu_ - 3: s_ = s_l + (s_e + Tp - s_l) * (i - NC) / (nu_ - 3 - NC); hx = None
            elif i == nu_ - 2: s_ = s_e + 0.3 * Tp; hx = 0.95 * Tp
            elif i == nu_ - 1: s_ = s_e + 0.0 * Tp; hx = 0.5 * Tp
            else: s_ = s_e - 0.05; hx = -0.15
            ball, fil = s_ < sb, (s_ >= sb) & (s_ < sf); ph = np.where(ball, s_ / r, np.where(fil, ph1 - (s_ - sb) / Rf, 0.0)); sn_, cs_ = np.sin(ph), np.cos(ph)
            rho = np.where(ball, r * sn_, np.where(fil, rhoc - Rf * sn_, rhoc + s_ - sf)); z_ = np.where(ball, r * cs_, np.where(fil, zcj + Rf - Rf * cs_, zcj))
            bmp = bump(np.degrees(np.arctan2(rho, z_)), np.degrees(thj)) * ball
            tp = -0.15 + (Tp + 0.15) * sm(sb + 0.5 * (sf - sb), sb + 0.1 * (sf - sb), s_) * gj if hx is None else -0.15 + (hx + 0.15) * gj
            Pq = c + (rho + (tp + bmp) * sn_)[:, None] * erj + (z_ + (tp + bmp) * cs_)[:, None] * ez
            q_ = 1 - (((Pq - cc) @ e_) / ax_a) ** 2 - (((Pq - cc) @ v_) / ax_b) ** 2; pass      # (the caruncle's body is stood on the floor by apply-solved-head.py, from info.corner_parts: face_solve lifts the lacus's floor about 1.3 mm after this stage, measured, and a body placed here was buried to its top)
            pts[i] = Pq
        for e in d['eyes']:
            ev = np.array(e['v'], float).reshape(-1, 3)
            if np.sign(ev[:, 0].mean()) != side: continue
            n0 = len(ev) - (nu_ + 1) * (nv_ + 1); old = ev[n0:].reshape(nu_ + 1, nv_ + 1, 3); nrm = lambda g_: np.cross(g_[1:, :-1] - g_[:-1, :-1], g_[:-1, 1:] - g_[:-1, :-1]).sum((0, 1))
            if np.sign(nrm(old)[2]) != np.sign(nrm(pts)[2]): pts = pts[:, ::-1]      # (the grid's faces keep the winding they had)
            ev[n0:] = pts.reshape(-1, 3) / LS.K; e['v'] = ev.ravel().tolist()
        corner_part = dict(side=int(side), c=cc.tolist(), e=e_.tolist(), v=v_.tolist(), ax=[float(ax_a), float(ax_b), float(ax_h)], n=int((nu_ + 1) * (nv_ + 1)), sink=0.15)
        print('corner parts: caruncle %.2f x %.2f, stands %.2f; plica %.2f thick, free edge %.2f mm onto the ball; cleft %.2f mm wide; floor %.2f mm over the lacus plane' % (2 * ax_a, 2 * ax_b, ax_h, Tp, PLICA_W, float((s_l - sb)[nv_ // 2]), zs0 - cc[2]))
    tag = None
    if sleeve_on and pr.get('mould', 0) > 0 and pr.get('couple', 1) > 0:
        # the conjunctiva's points tagged for the page (the chain keeps the points' order): conj 1 on the sheet's rows and
        # half at the wet row (the mucocutaneous junction, the line of Marx, is the wet line: Knop 2011), car 1 on the
        # caruncle's mass, fading over a quarter of its size
        nS_ = ex.get('sheet_rows') or SLEEVE_ROWS; Gs = G[:nS_ + 1]; cj = np.ones((nS_ + 1, NTH)); cj[nS_] = 0.5
        qc = Gs - np.array(car['c']); sn_ = np.sqrt((qc @ np.array(car['e']) / car['ax'][0]) ** 2 + (qc @ np.array(car['v']) / car['ax'][1]) ** 2 + (qc[..., 2] / car['ax'][2]) ** 2); cr_ = sm(1.3, 1.0, sn_) * cj * (0.0 if pr.get('carBody', 0) > 0 else 1.0)
        tag = dict(i0=int(len(V)), n=int((nS_ + 1) * NTH), conj=np.round(cj, 3).ravel().tolist(), car=np.round(cr_, 3).ravel().tolist())
    # the lid margin's own lines for the page's lashes and liner (the chain keeps the points' order): the wet row, the
    # margin's front lip where the lashes leave it (the 6th margin row: the cilia stand on the rounded anterior border,
    # StatPearls NBK537278), and the columns of the two corners. The page found these lines by search and, on the
    # coupled lids, took a row half way up the margin for the wet line and no margin at all for the upper lid
    lid_tag = None
    if pr.get('stage', 2) >= 2 or pr.get('mould', 0) > 0:
        w0_ = (ex.get('sheet_rows') or SLEEVE_ROWS) if sleeve_on else 0
        lid_tag = dict(i0=int(len(V)), nth=int(NTH), wet=int(w0_), lash=int(w0_ + 5), en=int(np.argmin(angdist(C['th'], C['a_en']))), ex=int(np.argmin(angdist(C['th'], C['a_ex']))), side=int(side))
        if ex.get('pocket'): lid_tag['pocket'] = [int(w0_ + ex['pocket']['r0']), int(ex['pocket']['n'])]; lid_tag['crease'] = [int(w0_ + k_) for k_ in ex['pocket']['crease']]      # (pocket=1: the fold's pocket rows, and the crease's row in each column: skin up to it is pretarsal, held to the tarsus; past it, the fold's own skin)
    info = dict(corner_parts=(list((d.get('info') or {}).get('corner_parts') or []) + ([corner_part] if corner_part else [])), shell=shell, lid_tag=(list((d.get('info') or {}).get('lid_tag') or []) + ([lid_tag] if lid_tag else [])), conj_tag=(list((d.get('info') or {}).get('conj_tag') or []) + ([tag] if tag else [])), nose_bone_back=nose_bone_back, brow_lifted=float(lift), rim_skin_moved=rim_move, brow_lean_deg=float(np.degrees(lean)), brow_height=rb, eye_ahead=float(pr.get('eyeAhead', EYE_AHEAD)), brow_before=brow_now, brow_moved_back=float(back), side=int(side), c=c.tolist(), r=float(r), rows=nR, cols=NTH, cut_faces=int(cut.sum()), loop=int(nl), new_points=int(len(pv)),
                en=[float(-pr['enIn']), float(-pr['enDown'])], ex=[float(pr['openW'] - pr['enIn']), float(pr['exUp'] - pr['enDown'])])
    return allv, allf, info, d


def main(a):
    side = int(a[a.index('--side') + 1]) if '--side' in a else 1; pr = {k: v[0] for k, v in LS.FREE.items()}
    pr.update(EH.defaults()); pr.update(hollowUp=0.0, foldThick=4.0)      # (E: a full fold, no hollow, until the fold's fullness has a source)
    for kv in a[2:]:
        if '=' in kv: k, v = kv.split('='); pr[k] = float(v)
    v, f, info, d = build(a[0], side, pr, cache=os.path.join(os.path.dirname(os.path.abspath(a[1])), 'cache')); info['params'] = pr
    json.dump(dict(nt=dict(v=(v / LS.K).ravel().tolist(), f=f.ravel().tolist()), eyes=d['eyes'], info=info), open(a[1], 'w'))
    print(json.dumps({k: info[k] for k in ('side', 'rows', 'cols', 'cut_faces', 'loop', 'new_points', 'brow_before', 'brow_moved_back', 'rim_skin_moved', 'brow_lean_deg', 'brow_height', 'brow_lifted', 'shell', 'nose_bone_back')}))


if __name__ == '__main__':
    main(sys.argv[1:])
