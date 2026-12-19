"""Thick waves from a barrel set, brushed out: a test of the diagnosis in hair-rebuild/thick-waves/diagnosis.md
(John 2026-12-18, back-view reference: long hair, big soft S waves about a hand wide, stacked in phase down the back).

The diagnosis: the curl is set, not grown. Straight hair is wound round a curling iron, so its rest shape below the
point where the iron starts becomes a helix of the barrel's radius (keratin's glass transition: Kaplan, J Cosmet Sci
62(2) 2011). Gravity then opens it (Miller, Lazarus, Audoly, Reis, PRL 112 068103, 2014: a hanging curved rod keeps
its helix only over its last 1.5 EI k0^2 / w). Every section is wound from the same height, so the waves start level
and stay in step across the back.

Cases (all on the standard profile's head and roots, natural root lift, 550 mm one length):
  set_D32, set_D38, set_D44   barrel sets of 1.25, 1.5 and 1.75 in (Paul Mitchell, curling irons 101; Tymo)
  natural_R21                 the counter-test: the same curl radius as the 1.5 in set, grown from the root with
                              each lock its own hand and phase (Thibaut 2005; the curly study's ringlet model)

Each guide is one lock, a Kirchhoff rod (tools/solvers/hair/tail_lock_rods.py, Rust), as in curly_roots/curly_study.py,
whose stages (scalp, roots, walk, guides) this reuses. The body field reaches down to the lower back here, because the
hair is long.

    python3 tools/hair/thick_waves/barrel_set.py HEAD.json.gz OUT [--cache DIR] [--K 128] [--cases a,b]

Gauges (gauges.py): the back guides' lateral wave seen from behind, measured the way the photo was measured
(measure.py in hair-rebuild/thick-waves): wavelength, half amplitude by height band, onset, phase coherence across
neighbours. The contour sheet (sheet.py): back and side profiles and section cuts.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '../curly_roots'))
import curly_study as CS  # noqa: E402
SF, SC, HR, TR, RP = CS.SF, CS.SC, CS.HR, CS.TR, CS.RP
MM = SF.MM
HH_MM = 1 / MM

LENGTH_MM = 650.0          # DERIVED (round 11): the grown length before the cut; the crown's roots need about 610 mm to reach
                           # CUT_Z_MM on the straight hang (rounds 1-10: 550 from every root, STYLE)
CUT_Z_MM = -387.0          # DERIVED (round 11, John 2026-12-19 "yes"): a one-length cut is a level line on the hanging hair,
                           # here the median tip height of the 550 mm hang (rounds 1-10), so the length matched to the photo
                           # stays. Measured from each root, the tips spread 152 mm in height (1.5 waves) and every end
                           # stopped at a different point of its wave (round 11 diagnosis).
SHOULDER_Z = -0.40         # MEASURED: the mannequin's shoulder (warden-photo-waves body_at_z)
SET_ABOVE_SHOULDER_MM = 125.0   # MEASURED (photo): the waves start this far above the shoulder line, level across the back
SET_EASE_TURNS = 1.0       # EXPERIMENTAL: the set grows in over one turn (the photo's first wave is the lowest)
END_FREE_MM = 25.0         # DRAFT: the last inch left off the iron (stylists, as warden-photo-waves; ends are cropped in the photo)
SECTION_MM = 25.0          # SOURCED: a 1 in section (Dyson, flat-iron waves: "Take a 1-inch section")
LOCK_THICK_MM = 4.0        # EXPERIMENTAL: a 1 in section wound flat on the barrel is about this thick
PHASE_JITTER = 0.25        # MEASURED target: crests across the back within +/-45 deg (+/-0.125 turn): uniform +/-0.125 turn
CASES = {
    'set_D32': dict(kind='set', D=32.0),
    'set_D38': dict(kind='set', D=38.0),
    'set_D44': dict(kind='set', D=44.0),
    'natural_R21': dict(kind='natural', D=38.0),
    'brushed_D38': dict(kind='brushed', D=38.0),
    'aimed_D38': dict(kind='aimed', D=38.0),
    'aimed_D32': dict(kind='aimed', D=32.0),
    'straight': dict(kind='straight', D=38.0),
    'framed_D32': dict(kind='aimed', D=32.0, route=True),
    'framed_straight': dict(kind='straight', D=32.0, route=True),
}
# framed_D32 (round 5, John 2026-12-19: "this section wants to be a framing lock"): the full solve hung 92 locks, rooted
# on top at the ear-to-ear line, straight down onto the shoulder and over the arm, between the front and back falls.
# Sections as a stylist takes them:
#  - FRAMING: the front hairline section, from beside the part to the temple in front of the ear, FRAME_DEPTH_MM
#    behind the hairline (warden-photo-waves framing: section_rad 1.45, depth 0.12 HH), combed forward and down so it
#    falls in front of the shoulder onto the collarbone; set from the cheekbone (FRAME_SET_Z), curled away from the face
#    (stylists alternate sections but curl the face frame away from the face: Dyson, beach waves).
#  - BACK: everything else, combed back over the ear-to-ear line so the split over the shoulder lies behind the ear
#    (warden-photo-waves split_rad 2.2: "well behind the ear"; the photo shows nothing hanging over the shoulder).
FRAME_RAD = (0.25, 1.45)    # SOURCED (warden-photo-waves framing section_rad 1.45); 0.25 keeps the part's edge out (DRAFT)
FRAME_DEPTH_MM = 26.0       # SOURCED: warden-photo-waves framing depth 0.12 HH
FRAME_SET_Z = 0.25          # DRAFT: the cheekbone, HH (warden-photo-waves face_keep_z ends at 0.2 by the cheekbone)
# Round 10 (John 2026-12-19 "yes", after how the style is worn from the front): the framing section is cut as a face
# frame, short at the face and longer going back: the shortest guide "between the cheekbone and the jawline", the next
# section back longer, "connect the dots" short to long away from the face (Sam Villa, Long Layering and Face Framing);
# "the lip is a good guideline" (American Salon, How to cut face-framing layers). Cut on the straight hang, then set.
FRAME_CUT_Z = 0.0           # HH: tip height of the face frame's front edge on the straight hang, the chin (front_locks.py
                            # MEASURED the jaw at 0.10 and below the chin at -0.02; DRAFT, the long end of the sources'
                            # cheekbone-to-jaw). From there the length runs straight ("connect the dots", Sam Villa) to the
                            # full length at the section's back edge: round 10a cut the whole section chin to collarbone
                            # and the front read as a bob (every front lock ended above the chest)
# Round 16 (John 2026-12-19, circling the straight face-frame pieces beside the cheek: "No frames let the front do the
# work curve should follow the rhythm"): no short face-frame layer (the front falls keep their full length and frame
# the face), and every wave on one rhythm by height (RHYTHM), which replaces the frame's own out-first start.
FRAME_LAYER = False         # round 10's graduated face-frame cut (chin to full length); John: no frames
RHYTHM = True               # crests at the same heights round the head (phase from the back's set height)
FRAME_OUT_FIRST = True      # SOURCED: the face frame is curled away from the face, so its first bend below the set swings
                            # out (stylists alternate the rest; Dyson, beach waves). The wave starts at its crest, not at 0.
FRAME_EASE_TURNS = 0.5      # DRAFT: the framing set grows in over half a turn (the back's ramp is a full turn)
COMB_BIAS = 0.8             # DRAFT: how far the comb turns each section's roots toward its fall (front or back)
# TOP band (round 6, John 2026-12-19 "fix that and also how this part is styled"): the roots between the framing
# section and the ear-to-ear line (in front of the head's centre, y < CENTRE y). With the back's comb they left the head
# sideways and a lock dropped over the arm. A stylist takes this band with the back, combed straight back from the part
# and laid flat over the crown (the photo: a smooth, flat top with no lift), so it is combed back harder and less down.
TOP_BIAS = 1.5              # DRAFT (2.5 in round 6 drove the band up over the hair beneath it in the full solve)
# Round 7 (John 2026-12-19 "yes"): the band is blow-dried flat with a paddle brush, held off base (no lift: Zoltan,
# eHair College lesson 5, as standard_profile), so its first TOP_SET_MM is a set lying along the skull: the root leaves
# at TOP_EXIT_DEG and the rest curvature bends it onto the head at the skull's radius (standard_profile: the first
# 20 to 45 mm held as a set, Iben et al. 2019).
TOP_SET_MM = 40.0           # SOURCED range 20-45 mm (standard_profile); 40 DRAFT
TOP_EXIT_DEG = 10.0         # DRAFT: laid flat by the brush
# Round 9 (John 2026-12-19: "add noise, break up the waves ... think about how real hair varies, read about it in
# dermatology"). Per lock (keyed on its root), each from how real hair and a real set vary:
#   diam  hair diameter, SD 11% (Cottington, Kissinger, Tolgyesi, J Soc Cosmet Chem 28, 1977: within one woman's head
#         the SD is 5-17% of the mean, max/min 1.2-2.1). Stiffness goes as d^4 and weight as d^2, so a thicker lock keeps
#         its set further up (Miller et al. 2014: s_LH ~ EI/w ~ d^2). SOURCED
#   lam   wavelength spread +/-11% uniform (MEASURED: the photo's wavelength IQR 182-229 px about 204)
#   amp   set strength +/-25% (EXPERIMENTAL: a hand-wound set varies in hold time and tension; Kaplan 2011: the longer
#         it is held while it cools, the less it relaxes)
#   along curvature varies along one hair: 2 to 60 separate curves per hair, irregularity max/min (Lasisi et al. 2016,
#         values not printed), so a smooth modulation of +/-25% over about one wavelength (EXPERIMENTAL)
#   len   length +/-6%, the thinner locks shorter (Hayashi et al. 2004, "Normal head-hair length is correlated with its
#         diameter": sign SOURCED, size EXPERIMENTAL)
#   phase the photo's in-step 0.73-0.85 (MEASURED target; tuned on the filled hair)
NOISE = dict(diam=0.11, lam=0.06, amp=0.25, along=0.25, len=0.06, phase=0.25)
# Round 10 (John 2026-12-19 "yes": the bottom ends read as frizz, coherence 0.58 at the bottom vs the photo's 0.79).
#   Cause: a per-lock wavelength drifts the phase by (dlam/lam) x the waves below the set; at +/-11% uniform (SD 6.4%) and
#   three waves that is SD 1.2 rad, coherence exp(-sd^2/2) = 0.49. DERIVED from the photo instead: its bottom coherence
#   0.79 allows a total phase SD of sqrt(-2 ln 0.79) = 0.69 rad; less the 0.15-turn jitter (SD 0.27 rad) that leaves
#   0.63 rad over three waves (18.8 rad), a wavelength SD of 3.4%, uniform +/-6%. The photo's wavelength IQR is then the
#   wave-to-wave spread within a lock (the along term), not lock to lock.
#   The set's own numbers (wavelength, strength, phase, along) are drawn per SECTION, not per lock: the stylist winds a
#   1 in section on the barrel at once (Dyson; SECTION_MM), so every hair in it takes the same set and the section hangs
#   as one ribbon (the photo: ribbons 12-15 mm). Diameter and length stay per lock (biology, Cottington, Hayashi).
NOISY = False                # --noise
STAGED = True               # round 8 (John 2026-12-19 "yes"): settle without contact, then contact from there (w0)
CIRC_AIM = True             # round 13 (John 2026-12-19 "we want it to echo the front"): every lock but the face frame waves
                            # across its own part of the hair sheet (round the body at the set height), not along +x for
                            # all: at the sides +x points into the body and the side camera saw the waves edge-on
                            # (lateral.py: side half amplitude 2.4 mm against the front's 8.0)
# Round 14 (John 2026-12-19 "we want it to echo the front", "a lateral test that somehow mirrors the front"): the side
# section, from the face frame's edge (FRAME_RAD[1]) back to behind the ear (SIDE_RAD), takes the face frame's finish,
# fading out toward the back: SIDE_SET carries the cheekbone set height, SIDE_CUT the graduated cut ("the section behind
# the face frame is cut to about the length of the base of the neck", Sam Villa, Long Layering and Face Framing).
SIDE = set()                # --side set,cut,ease (ease, round 14b: the side layer's set grows in over the face frame's half
                            # turn; the sweep showed the full-turn ramp kept short side locks from reaching full set)
SIDE_RAD = 2.2              # SOURCED: warden-photo-waves split_rad 2.2, "well behind the ear"
NECK_Z = -0.30              # HH: the base of the neck, the collarbone (pony_frame_locks.py; DRAFT for the base of the neck)
CIRC_FROM = (0.8, 1.3)      # DRAFT: radians round the body from the back's centre: +x up to 46 deg, round the body past 74
COH_MATCH = 'arc'           # round 15 (John 2026-12-19 "Cohesion for layers"): pair neighbours at the same arc from the root,
                            # not the same node number (lock_cohesion match); lengths differ in the level and layered cuts
COHESION = False            # --cohesion (round 12, John 2026-12-19 "get rid of these clumps", "get the proper gauge"): friction
                            # between neighbouring locks in the contact stage (lock_cohesion.py, MU 0.25: Robbins ch. 9),
                            # in place of drawing the ends into ribbons after the solve (the lock-ends gauge: 27% roped)
STAGE2_ITERS = 1500         # TOOL: contact's iterations from the combed settle (residual checked in the report)
SKULL_R_MM = 85.0           # DERIVED: head breadth 146 mm and length 190 mm (ANSUR II female means), radius about 85
TOP_WANT = (0.0, 1.0, -0.15)  # DRAFT: back along the head, barely down


def hairline_dist(R):
    """Per root, its angle round the head and its distance (mm) behind the front hairline. The hairline is, per angle
    round the head, the root farthest from the crown."""
    P = R['P'] / MM
    th = np.arctan2(P[:, 0], -(P[:, 1] - SF.CENTRE[1] / MM))
    top = P[np.argmax(P[:, 2])]
    far = np.linalg.norm(P - top, axis=1)
    b = np.round(th / 0.05).astype(int)
    edge = np.zeros(len(P), bool)
    for k in np.unique(b):
        m = np.where(b == k)[0]
        edge[m[np.argmax(far[m])]] = True
    front_edge = np.where(edge & (np.abs(th) < 1.6))[0]
    from scipy.spatial import cKDTree
    dist, _ = cKDTree(P[front_edge]).query(P)
    return th, dist


# Round 19 (John 2026-12-19 "find better location for the fronts", "how is it typically draped"): long waves with a middle
# part are split at the ear: the hair in front of the ear falls forward over the collarbone, the rest goes back over the
# shoulders, and one side is often pushed back so the front is not two matched curtains (stylists' face-framing waves:
# Who What Wear; the wave starts in line with the cheekbones, turned out). --front ear[,back=left|right]
FRONT = dict(split='hairline', back=None)   # 'hairline': the 26 mm framing strip (rounds 5-18); 'ear': everything in front
                                            # of the ear-to-ear line (the head's axis, SF.AXIS y) outside the part's edge
# Round 19c (John 2026-12-19 "yes": add the ear as a support). Hair pushed back is tucked behind the ear and held there by it;
# turning the comb at the root alone let the temple's forward-pointing follicles drop it forward (19a) or spring it off the
# head (19b). Each pushed lock is held at a waypoint over the back of the ear's top (TUCK_TH past the ear's angle, the
# ear's top height EAR_TOP from scalp_field, TUCK_OUT_MM off the scalp) by a capped spring at the node whose arc is the
# root-to-waypoint distance times TUCK_SLACK; below it the lock hangs free.
TUCK_TH = 0.15              # rad past the ear's angle round the head (the hairline goes over the ear at the ear's angle,
                            # and 0.25 behind it is the ear's back root: scalp_field.make_hairline)
TUCK_OUT_MM = 8.0           # DRAFT: off the scalp, over the ear's helix (the ear stands 15-20 mm off the head; the tuck
                            # sits in the fold behind it)
TUCK_SLACK = 1.12           # DRAFT: the lock's arc to the waypoint over the straight distance (it follows the skull)
TUCK_K = 2e-3               # N/mm, DRAFT: 2 mm off the waypoint carries about twice a lock's weight below it
TUCK_CAP = 8e-3             # N: a 72-hair, 650 mm lock weighs about 2.3e-3 N (70 um, 1.32 g/cm3: Robbins); the ear holds
                            # a few times that


def pushed_mask(R):
    """The pushed-back side's front-of-ear roots (FRONT back=left|right), else none."""
    P = R['P'] / MM
    if FRONT['split'] != 'ear' or FRONT['back'] not in ('left', 'right', 'both'):
        return np.zeros(len(P), bool)
    th, dist = hairline_dist(R)
    if FRONT['back'] == 'both':
        return (P[:, 1] < SF.AXIS[1] / MM) & ~frame_strip(th, dist)
    side = (P[:, 0] > 0) if FRONT['back'] == 'left' else (P[:, 0] < 0)
    return (np.abs(th) > FRAME_RAD[0]) & (P[:, 1] < SF.AXIS[1] / MM) & side


# Round 22 (John 2026-12-19 "stop fighting, the hair is saying drape both back, she uses frame locks"): both sides go back
# behind the ears on the tuck, and the hairline strip (FRAME_DEPTH_MM behind the front hairline, as rounds 5-18, now from
# the part itself, so the roots on the part line belong to it) hangs as frame locks beside the face. Each frame lock rests
# at the cheekbone on its own side (FRAME_REST: the zygomatic arch, level with the ear canal, SF.EAR_CANAL; FRAME_REST_TH
# round the head from the front; FRAME_REST_OUT_MM off the skin), held there the way the tuck holds the back, below the
# root (the hair rule): its root still leaves along the growth field.
FRAME_REST_TH = 0.95        # rad: beside the cheekbone (DRAFT, between the eye's outer corner and the temple)
FRAME_REST_OUT_MM = 10.0    # DRAFT: off the cheek


def frame_strip(th, dist):
    return (np.abs(th) < FRAME_RAD[1]) & (dist < FRAME_DEPTH_MM)


class Tuck:
    """Capped springs that hold each pushed lock over the back of the ear (the force callback of tail_lock_rods.solve)."""
    def __init__(self, roots_mm, pushed, seg_mm, R_all_mm):
        self.idx = np.where(pushed)[0]
        sgn = np.sign(roots_mm[self.idx, 0])
        ax = np.array(SF.AXIS) / MM
        # the scalp point behind the ear's top: the root nearest (angle, height), pushed out from the head's axis
        th_all = np.arctan2(R_all_mm[:, 0] - ax[0], -(R_all_mm[:, 1] - ax[1]))
        self.W = np.zeros((len(self.idx), 3))
        for k, sg in enumerate(sgn):
            want = sg * (np.pi / 2 + TUCK_TH)
            d = np.hypot((th_all - want) * 80.0, R_all_mm[:, 2] - SF.EAR_TOP / MM)
            q = R_all_mm[np.argmin(d)].copy()
            r = np.array([q[0] - ax[0], q[1] - ax[1], 0.0]); r /= np.linalg.norm(r)
            self.W[k] = q + TUCK_OUT_MM * r
        dist = np.linalg.norm(self.W - roots_mm[self.idx], axis=1)
        self.node = np.round(TUCK_SLACK * dist / seg_mm[self.idx]).astype(int)
        self.err = []

    def __call__(self, X, it):
        F = np.zeros_like(X)
        nd = np.clip(self.node, 1, X.shape[1] - 1)
        d = self.W - X[self.idx, nd]
        f = TUCK_K * d
        m = np.linalg.norm(f, axis=1, keepdims=True)
        F[self.idx, nd] = f * np.minimum(1.0, TUCK_CAP / np.maximum(m, 1e-30))
        if it % 500 == 0:
            self.err.append(round(float(np.median(np.linalg.norm(d, axis=1))), 1))
        return F


class Rest(Tuck):
    """The frame locks' rest beside the cheekbone on their own side (same capped springs as the tuck)."""
    def __init__(self, roots_mm, mask, seg_mm, head_hh):
        self.idx = np.where(mask)[0]
        H = head_hh / MM; ax = np.array(SF.AXIS) / MM
        thh = np.arctan2(H[:, 0] - ax[0], -(H[:, 1] - ax[1]))
        self.W = np.zeros((len(self.idx), 3))
        for k, i in enumerate(self.idx):
            sg = 1.0 if roots_mm[i, 0] >= 0 else -1.0
            d = np.hypot((thh - sg * FRAME_REST_TH) * 80.0, H[:, 2] - SF.EAR_CANAL[0] / MM)
            q = H[np.argmin(d)].copy()
            r = np.array([q[0] - ax[0], q[1] - ax[1], 0.0]); r /= np.linalg.norm(r)
            self.W[k] = q + FRAME_REST_OUT_MM * r
        dist = np.linalg.norm(self.W - roots_mm[self.idx], axis=1)
        self.node = np.round(TUCK_SLACK * dist / seg_mm[self.idx]).astype(int)
        self.err = []
        # Round 23: a one-sided wall, not a pull to one point (round 22 pulled every frame lock to one waypoint per side
        # and they met in a V at the cheek). The wall runs the cutting line from the part at the hairline to the
        # cheekbone (bangs_flow.derive_d_deg: the section's sides are directed toward the cheekbone [BTC][CC]), then
        # straight down beside the face to the jaw. A node inside it is pushed out sideways only, so the lock rests on
        # it and hangs free along it.
        self.sg = np.sign(roots_mm[self.idx, 0]) + (roots_mm[self.idx, 0] == 0)
        self.xw = np.abs(self.W[:, 0])
        self.zw = self.W[:, 2]
        self.ztop = np.full(len(self.idx), roots_mm[self.idx, 2].max())
        self.zlow = self.zw - REST_DROP_MM
        self.year = SF.EAR_CANAL[1] / MM
        self.cap = TUCK_CAP / REST_NODES

    def __call__(self, X, it):
        F = np.zeros_like(X)
        Xi = X[self.idx]
        z = Xi[..., 2]
        ramp = np.clip((self.ztop[:, None] - z) / np.maximum(self.ztop - self.zw, 1.0)[:, None], 0.0, 1.0)
        wall = self.xw[:, None] * ramp
        inside = wall - self.sg[:, None] * Xi[..., 0]
        on = (inside > 0) & (z > self.zlow[:, None]) & (Xi[..., 1] < self.year)
        f = np.minimum(TUCK_K * np.where(on, inside, 0.0), self.cap)
        F[self.idx, :, 0] = self.sg[:, None] * f
        if it % 500 == 0:
            self.err.append(round(float(np.median(np.max(np.where(on, inside, 0.0), axis=1))), 1))
        return F


REST_DROP_MM = 95.0         # DRAFT: cheekbone (orbitale-porion level, the Frankfort plane) to the jaw line; Farkas
                            # nasion-gnathion about 120 mm in women, nasion about 25 mm above orbitale
REST_NODES = 10             # the wall spreads the ear's cap (TUCK_CAP) over about 10 nodes (40 mm) of lock

HEAD_HH = None              # the head's point cloud (HH), set in main for Rest


def sections(R):
    """1 for the framing section (forward), 2 for the top band, 0 for the back."""
    P = R['P'] / MM
    th, dist = hairline_dist(R)
    if FRONT['split'] == 'ear' and FRONT['back'] == 'both':
        frame = frame_strip(th, dist)
    elif FRONT['split'] == 'ear':
        frame = (np.abs(th) > FRAME_RAD[0]) & (P[:, 1] < SF.AXIS[1] / MM)
    else:
        frame = (np.abs(th) > FRAME_RAD[0]) & (np.abs(th) < FRAME_RAD[1]) & (dist < FRAME_DEPTH_MM)
    pushed = np.zeros(len(P), bool)
    if FRONT['back'] in ('left', 'right'):           # (the character's left is +x)
        pushed = frame & ((P[:, 0] > 0) if FRONT['back'] == 'left' else (P[:, 0] < 0))
        frame &= ~pushed
    elif FRONT['back'] == 'both':
        pushed = pushed_mask(R)
    # the pushed side's front section is combed back behind the ear with the back (round 19a: left in the top band, laid
    # flat from the hairline, 23 of its locks still fell in front of the shoulder as a thin straight strip)
    top = ~frame & ~pushed & (P[:, 1] < SF.CENTRE[1] / MM)
    return np.where(frame, 1, np.where(top, 2, 0))


# Round 20 (John 2026-12-19 "bend angle relative to roots is wrong", "you need to drape according to the root field",
# "that's why the hair is pulling"): route() turned each root's comb toward its section's fall, 18 deg (back, median) to 54
# deg (top band) off the scalp's growth field, and the top band left at 10 deg instead of its follicle's angle; the locks
# then turned 35-49 deg within 25-50 mm of the root, hair pulled against its follicles. FIELD_COMB: every root leaves
# along the growth field at its follicle's exit angle; which way a section falls is left to the field and gravity (and
# the ear tuck for the pushed-back side).
FIELD_COMB = False          # --comb field


def route(fr, Pm, N, group, exit_deg):
    """Turn each root's comb toward its section's fall: framing forward and down, the back back and down. The
    root still leaves the skin at its follicle's angle."""
    t, d1 = fr[:, :, 2], fr[:, :, 0]
    h = t - (t * N).sum(1, keepdims=True) * N; h /= np.linalg.norm(h, axis=1, keepdims=True)
    want = np.where(group[:, None] == 1, np.array([0.0, -1.0, -0.6]),
                    np.where(group[:, None] == 2, np.array(TOP_WANT), np.array([0.0, 1.0, -0.6])))
    want = want - (want * N).sum(1, keepdims=True) * N
    want /= np.maximum(np.linalg.norm(want, axis=1, keepdims=True), 1e-9)
    if FIELD_COMB:
        return fr
    h2 = h + np.where(group == 2, TOP_BIAS, COMB_BIAS)[:, None] * want; h2 /= np.linalg.norm(h2, axis=1, keepdims=True)
    a = np.radians(np.where(group == 2, TOP_EXIT_DEG, exit_deg))[:, None]
    t2 = np.cos(a) * h2 + np.sin(a) * N; t2 /= np.linalg.norm(t2, axis=1, keepdims=True)
    d1 = np.cross(t2, h2); d1 /= np.linalg.norm(d1, axis=1, keepdims=True)
    return np.stack([d1, np.cross(t2, d1), t2], 2)
# aimed_D38 (round 4, John 2026-12-19 "yes"): brushed_D38 aimed where the set starts. brushed_D38 set the wave's
# direction in the root frame, but the set starts about 200 mm down the hair, and over the skull the hair's frame turns
# by a different amount in every lock (wave_plane.py: planes spread evenly over 0-180 deg; 40x the twist stiffness
# changed nothing, so it is not twist). Here a straight hang (rest 0) gives each lock's path; its root frame is carried
# down that path without twist (Bishop frame: a rod with no rest twist and no twist load settles in it) to the arc where
# the hair passes the set height, and the wave is aimed there across the sheet, toward +x as seen from behind (the
# brush pulls every section the same way at once). The set start and phase are taken at that arc, not at P_z - s.
# brushed_D38 (EXPERIMENTAL, round 1b): the brush lays each wound turn flat in the hair sheet, so a turn of the helix
# becomes one S of a planar wave with the same arc (pi D, DERIVED: brushing does not change the fibre's length) and the
# same peak curvature (no loss of set assumed), bending across the sheet (the lock's d1), in step by height because
# every section was wound from the same height and the brush passes them together.


def set_helix(D):
    """The wound lock: centreline radius D/2 + half the lock's thickness, pitch one section width (a spiral wrap)."""
    R = D / 2 + LOCK_THICK_MM / 2
    c = SECTION_MM / (2 * math.pi)
    return R, R / (R * R + c * c), c / (R * R + c * c)


def stage_sdf(head):
    import loose_hang as LH
    import mannequin as MQ
    surf = SF.Surface(SF.load_head(head))
    body = MQ.body_table()
    return HR.body_field(lambda Q: (surf.depth(Q) > 0) | LH.body_inside(body, Q), (-0.85, -0.85, -2.2),
                         (0.85, 0.9, 1.2), 4.0 * MM)


def bishop_aim(X0, fr, z_on, seg, away=None, circ=None):
    """Per lock: the arc (mm) where the straight hang passes z_on (mm) and the angle, in the root frame carried down
    without twist, of the direction across the sheet (+x projected off the tangent) there."""
    n, N, _ = X0.shape
    s_on, phi = np.zeros(n), np.zeros(n)
    z_on = np.broadcast_to(np.asarray(z_on, float), (n,))
    away = np.ones(n) if away is None else away
    for i in range(n):
        x = X0[i]
        t = np.diff(x, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
        below = np.where(x[:, 2] < z_on[i])[0]
        k = int(below[0]) if len(below) else N - 1
        k = max(1, min(k, N - 2))
        d1 = fr[i, :, 0].copy()
        tp = fr[i, :, 2]
        for j in range(k):                                  # parallel transport: rotate d1 with the tangent
            tn = t[j]
            ax = np.cross(tp, tn); sa = np.linalg.norm(ax); ca = float(np.dot(tp, tn))
            if sa > 1e-12:
                ax /= sa; ang = math.atan2(sa, ca)
                d1 = d1 * math.cos(ang) + np.cross(ax, d1) * math.sin(ang) + ax * np.dot(ax, d1) * (1 - math.cos(ang))
            tp = tn
        d1 -= np.dot(d1, tp) * tp; d1 /= np.linalg.norm(d1)
        d2 = np.cross(tp, d1)
        if circ is not None and circ[i]:
            # across the lock's own part of the sheet: round the body's axis at the set height (+x at the back's
            # centre, as before; front to back at the sides, so the side camera sees the wave)
            r = x[k, :2] - np.array([0.0, SF.CENTRE[1] / MM])
            c = np.array([r[1], -r[0], 0.0]) / max(np.linalg.norm(r), 1e-9)
            # (only at the sides: across the back the brush's +x stays; round 13a turned the whole back and its
            # waves lost 12% of their amplitude to depth)
            a = abs(math.atan2(r[0], r[1]))
            wgt = float(np.clip((a - CIRC_FROM[0]) / (CIRC_FROM[1] - CIRC_FROM[0]), 0, 1)); wgt = wgt * wgt * (3 - 2 * wgt)
            b = (1 - wgt) * np.array([1.0, 0.0, 0.0]) + wgt * c
        else:
            b = np.array([away[i], 0.0, 0.0])
        b = b - np.dot(b, tp) * tp; b /= np.linalg.norm(b)
        s_on[i] = k * seg
        # (the solver's rest K0 is the curvature vector, t x dt/ds, a quarter turn on from the way the hair bends)
        phi[i] = math.atan2(np.dot(b, d2), np.dot(b, d1)) + math.pi / 2
    return s_on, phi


def flat_set(fr, N, g):
    """Per lock, the curvature vector's angle in the root frame that bends the hair onto the skull (toward -N), and
    its size (0 outside the top band)."""
    t, d1 = fr[:, :, 2], fr[:, :, 0]
    d2 = fr[:, :, 1]
    b = -N - (-N * t).sum(1, keepdims=True) * t
    psi = np.arctan2((b * d2).sum(1), (b * d1).sum(1)) + np.pi / 2
    return psi, np.where(g == 2, 1.0 / SKULL_R_MM, 0.0)


def with_flat(kk, phi, s, psi, kf):
    """Add the flat set over the first TOP_SET_MM (eased out over its last 10 mm) to a planar rest bend kk at angle
    phi: its part along phi goes into kk, the rest into tail_lock_rods' lead term (a bend a quarter turn on)."""
    w = kf[:, None] * SF.sm(TOP_SET_MM, TOP_SET_MM - 10.0, s)
    return kk + w * np.cos(psi - phi)[:, None], w * np.sin(psi - phi)[:, None]


def hang_case(R, sel, sdf, name, hairs_each, keys, X0=None, group=None):
    cfg = CASES[name]
    Rc, kap, tau = set_helix(cfg['D'])
    P = R['P'][sel] / MM
    n = len(sel)
    fr = CS.root_frames(dict(P=R['P'][sel], N=R['N'][sel], exit=R['exit'][sel]), None)
    g = np.zeros(n, int) if group is None else group[sel]
    if cfg.get('route'):
        fr = route(fr, P, R['N'][sel], g, R['exit'][sel])
    turn = 2 * math.pi * math.sqrt(Rc ** 2 + (SECTION_MM / 2 / math.pi) ** 2)
    TR.SEG_MM = min(4.0, turn / CS.SEGS_PER_TURN)
    TR.ITERS, TR.RAMP = CS.ITERS, CS.RAMP
    Ls = np.full(n, LENGTH_MM)
    ds = None
    # (round 11: no per-lock diameter or length in the solve. A lock here is a bundle of ~70 hairs, and fibre-to-fibre
    # variation averages inside it and shows as texture within a ribbon: clumps.py adds it after the solve. The length
    # comes from the cut line.)
    if cfg['kind'] == 'set':
        # sections round the head, each SECTION_MM of arc at the head's widest; the iron's direction alternates by
        # section (Dyson: "Alternate curl direction for each section"); every section wound from the same height
        th = np.arctan2(P[:, 0], -(P[:, 1] - SF.CENTRE[1] / MM))
        sec = np.floor(th * 75.0 / SECTION_MM).astype(int)
        hand = np.where(sec % 2 == 0, 1.0, -1.0)
        phase = 2 * np.pi * PHASE_JITTER * (SC.unit_hash(keys, 22) - 0.5)
        z_on = (SHOULDER_Z * HH_MM + SET_ABOVE_SHOULDER_MM)        # mm

        def rest(s):
            z = P[:, 2:3] - s                                           # the depth the hair reaches, hanging (mm)
            grow = SF.sm(z_on, z_on - SET_EASE_TURNS * turn, z) * SF.sm(Ls[:, None], Ls[:, None] - END_FREE_MM, s)
            return kap * grow, hand * tau, phase
    elif cfg['kind'] == 'brushed':
        phase0 = 2 * np.pi * PHASE_JITTER * (SC.unit_hash(keys, 22) - 0.5)
        phase0 = phase0 + np.where(fr[:, 0, 0] < 0, np.pi, 0.0)     # (d1 to the same side for all: in step as seen from behind)
        z_on = (SHOULDER_Z * HH_MM + SET_ABOVE_SHOULDER_MM)

        def rest(s):
            z = P[:, 2:3] - s
            grow = SF.sm(z_on, z_on - SET_EASE_TURNS * turn, z) * SF.sm(Ls[:, None], Ls[:, None] - END_FREE_MM, s)
            wave = np.sin(2 * np.pi * (z_on - z) / turn + phase0[:, None])
            return kap * grow * wave, np.zeros(n), np.zeros(n)
    elif cfg['kind'] == 'straight':
        psi, kf = flat_set(fr, R['N'][sel], g)

        def rest(s):
            kk, lead = with_flat(np.zeros_like(s), np.zeros(n), s, psi, kf)
            return kk, np.zeros(n), np.zeros(n), lead
    elif cfg['kind'] == 'aimed':
        z_on = np.where(g == 1, FRAME_SET_Z * HH_MM, SHOULDER_Z * HH_MM + SET_ABOVE_SHOULDER_MM)
        us = np.zeros(n)
        if cfg.get('route') and SIDE:
            th_all, _ = hairline_dist(R)
            us = np.clip((SIDE_RAD - np.abs(th_all[sel])) / (SIDE_RAD - FRAME_RAD[1]), 0, 1) * (g != 1)
            us = us * us * (3 - 2 * us)
            if 'set' in SIDE:
                z_on = z_on + us * (FRAME_SET_Z * HH_MM - z_on)
        away = np.where(g == 1, np.sign(P[:, 0]) + (P[:, 0] == 0), 1.0)      # framing: away from the face
        s_on, phi = bishop_aim(X0 / MM, fr, z_on, LENGTH_MM / (X0.shape[1] - 1), away,
                               (g != 1) if (CIRC_AIM and cfg.get('route')) else None)
        if cfg.get('route') and FRAME_CUT_Z is not None:
            # the face frame cut on the straight hang: the arc where it passes its tip height, by depth behind the hairline
            _, dist = hairline_dist(R)
            u = np.clip(dist[sel] / FRAME_DEPTH_MM, 0, 1)
            seg0 = LENGTH_MM / (X0.shape[1] - 1)
            if CUT_Z_MM is not None:
                # the one-length cut: a level line across the straight hang (each lock to the arc where it crosses it)
                for i in range(n):
                    below = np.where(X0[i, :, 2] / MM < CUT_Z_MM)[0]
                    if len(below):
                        Ls[i] = below[0] * seg0
            if 'cut' in SIDE:
                for i in np.where(us > 0)[0]:
                    zt = CUT_Z_MM + us[i] * (NECK_Z * HH_MM - CUT_Z_MM)
                    below = np.where(X0[i, :, 2] / MM < zt)[0]
                    if len(below):
                        Ls[i] = min(Ls[i], below[0] * seg0)
            for i in np.where(g == 1)[0] if FRAME_LAYER else []:
                below = np.where(X0[i, :, 2] / MM < FRAME_CUT_Z * HH_MM)[0]
                if len(below):
                    Ls[i] = min(Ls[i], below[0] * seg0 + (Ls[i] - below[0] * seg0) * u[i])
        # (the set's numbers per 1 in section when noisy: every hair of a section is wound on the barrel at once)
        sk = SC.point_keys(np.floor(P / SECTION_MM), step=1.0) if NOISY else keys
        jit = 2 * np.pi * (NOISE['phase'] if NOISY else PHASE_JITTER) * (SC.unit_hash(sk, 22) - 0.5)
        if FRAME_OUT_FIRST and not RHYTHM:
            jit = jit + np.where(g == 1, np.pi / 2, 0.0)
        # (a face-frame piece is wound whole from the cheekbone; at chin length it has no room for a turn-long ramp)
        ease = np.where(g == 1, FRAME_EASE_TURNS, SET_EASE_TURNS) * turn
        if 'ease' in SIDE:          # (the side layer set as the face frame: its ramp blends to the frame's half turn)
            ease = ease + us * (FRAME_EASE_TURNS * turn - ease)
        psi, kf = flat_set(fr, R['N'][sel], g)
        lam = np.full(n, turn)
        ka = np.full(n, kap)
        if NOISY:
            lam = turn * (1 + NOISE['lam'] * (2 * SC.unit_hash(sk, 61) - 1))
            ka = kap * (1 + NOISE['amp'] * (2 * SC.unit_hash(sk, 62) - 1))
            wa = [SC.unit_hash(sk, 63 + j) for j in range(3)]
        if RHYTHM:
            # (every lock's wave on one rhythm by height: a lock set from higher up starts at the phase the back's
            # wave has at that height, so the crests run level round the head instead of each set starting at 0)
            z_back = SHOULDER_Z * HH_MM + SET_ABOVE_SHOULDER_MM
            jit = jit + 2 * np.pi * (z_back - z_on) / lam

        def along(s):
            if not NOISY:
                return 1.0
            o = 0.0
            for j, (f, a) in enumerate(((1.0, 1.0), (1.7, 0.5), (2.9, 0.25))):
                o = o + a * np.sin(2 * np.pi * f * s / lam[:, None] + 2 * np.pi * wa[j][:, None])
            return 1 + NOISE['along'] * np.clip(o / 0.8, -1.5, 1.5)

        def rest(s):
            u = s - s_on[:, None]
            grow = SF.sm(0.0, ease[:, None], u) * SF.sm(Ls[:, None], Ls[:, None] - END_FREE_MM, s)
            wave = np.sin(2 * np.pi * u / lam[:, None] + jit[:, None])
            kk, lead = with_flat(ka[:, None] * grow * wave * along(s), phi, s, psi, kf)
            return kk, np.zeros(n), phi, lead
    else:
        hand = np.where(SC.unit_hash(keys, 21) < 0.5, -1.0, 1.0)
        phase = 2 * np.pi * SC.unit_hash(keys, 22)

        def rest(s):
            grow = np.clip(s / CS.CURL_FROM_MM, 0, 1)
            return kap * grow * grow * (3 - 2 * grow), hand * tau, phase
    rad = np.full(n, math.sqrt(hairs_each * HR.HAIR_AREA_MM2 / (math.pi * CS.PACKING)))
    t0 = time.time()
    # the body field sampled natively in Rust (same contact as curly_study.head_fn; a Python head cost 55 ms an iteration
    # on 1,061 locks: thick-waves telemetry)
    hd = dict(sdf=sdf, mm_per_unit=1 / MM, clear_mm=CS.CLEAR_MM)
    lg = lambda m: print('   ', m, file=sys.stderr)
    if STAGED and cfg.get('route'):
        # (a cold start of many locks jams them in the order they fall: settle without contact first, the combed
        # state, then switch contact on from there at full load)
        ck, it0, rp0 = TR.CONTACT_K, TR.ITERS, TR.RAMP
        try:
            TR.CONTACT_K = 0.0
            M = int(np.ceil(Ls.max() / TR.SEG_MM))
            pm = pushed_mask(R)[sel]
            tuck = Tuck(P, pm, Ls / M, R['P'] / MM) if pm.any() else None
            if FRONT['back'] == 'both':
                rest_ = Rest(P, g == 1, Ls / M, HEAD_HH)
                t0_ = tuck
                tuck = rest_ if t0_ is None else (lambda X, it, a_=t0_, b_=rest_: a_(X, it) + b_(X, it))
                tuck.idx = getattr(t0_, 'idx', np.zeros(0)) if t0_ is not None else rest_.idx
                tuck.err = rest_.err
            o1 = TR.solve(P, fr, Ls, np.full(n, float(hairs_each)), rad, head=hd, rest=rest, log=lg, diam_scale=ds, force=tuck)
            TR.CONTACT_K, TR.ITERS, TR.RAMP = ck, STAGE2_ITERS, 1
            coh = None
            if COHESION:
                # (hair resting on hair holds by friction where the weight below runs out: lock_cohesion, PR #139;
                # the part side for the framing and top band, none behind the crown)
                import lock_cohesion as LC
                M = int(np.ceil(Ls.max() / TR.SEG_MM))
                side = np.where(g == 0, 0, np.sign(P[:, 0]) + (P[:, 0] == 0))
                coh = LC.Cohesion(P, side, Ls / M, np.full(n, float(hairs_each)), ramp=1, match=COH_MATCH)
            both = coh if tuck is None else (tuck if coh is None else (lambda X, it: coh(X, it) + tuck(X, it)))
            out = TR.solve(P, fr, Ls, np.full(n, float(hairs_each)), rad, head=hd, rest=rest, log=lg, w0=o1['w'],
                           diam_scale=ds, force=both)
            if tuck is not None:
                out['report'] = dict(out['report'], tuck_locks=len(tuck.idx), tuck_err_mm=tuck.err)
            if coh is not None:
                out['report'] = dict(out['report'], cohesion_at_cap=coh.stats)
        finally:
            TR.CONTACT_K, TR.ITERS, TR.RAMP = ck, it0, rp0
    else:
        out = TR.solve(P, fr, Ls, np.full(n, float(hairs_each)), rad, head=hd, rest=rest, log=lg, diam_scale=ds)
    rep = dict(out['report'], seconds=round(time.time() - t0, 1), seg_mm=round(TR.SEG_MM, 2), R_mm=Rc,
               kappa=kap, tau=tau, turn_mm=turn, lock_radius_mm=float(rad[0]),
               miller_helix_mm=round(1.5 * TR.EI_HAIR / TR.W_HAIR * kap * kap, 0))
    return out['x'] * MM, rep


# (the straight hang reads none of these: they set the waves, the cut and the friction of the aimed solve. Keyed on
# hang_case's whole read list, every sweep of one of them rebuilt the straight hang, 3 minutes a run: round 14)
AIMED_ONLY = {'NOISY', 'NOISE', 'COHESION', 'CIRC_AIM', 'CIRC_FROM', 'SIDE', 'SIDE_RAD', 'NECK_Z', 'SIDE_EASE',
              'CUT_Z_MM', 'FRAME_CUT_Z', 'FRAME_LAYER', 'RHYTHM', 'FRAME_OUT_FIRST', 'FRAME_EASE_TURNS', 'FRAME_SET_Z', 'PHASE_JITTER',
              'SET_ABOVE_SHOULDER_MM', 'SET_EASE_TURNS', 'END_FREE_MM'}


def straight_key():
    return [k for k in SC.fn_key(hang_case) if not (isinstance(k, tuple) and k[0] in AIMED_ONLY)]


def fill(method, sel, Xk, Pall, L, group=None):
    """Every root's strand from the guides' settle (HH). 'naive': each node's offset from its root filled
    harmonically over the root graph (curly_study.fill, the root-pattern study's decompression): it averages
    neighbouring guides, so waves out of step cancel (the curly study measured -31% on curls). 'clump': each root
    copies its nearest guide's shape from its own root (XGen Clump with Copy 1): the wave is kept whole and every root
    of a guide's patch waves in step with it, at the cost of patches that move as one."""
    if method == 'naive':
        return CS.fill('naive', sel, Xk, Pall, L, 'straight', 4.0, None)
    from scipy.spatial import cKDTree
    if group is None:
        _, j = cKDTree(Pall[sel]).query(Pall)
    else:                                   # (a root copies a guide of its own section only)
        j = np.zeros(len(Pall), int)
        for gv in np.unique(group):
            gi = np.where(group[sel] == gv)[0]
            m = group == gv
            j[m] = gi[cKDTree(Pall[sel][gi]).query(Pall[m])[1]]
    return Pall[:, None] + (Xk - Xk[:, :1])[j]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('head'); ap.add_argument('out')
    ap.add_argument('--cache', default=None)
    ap.add_argument('--K', type=int, default=128)
    ap.add_argument('--cases', default=','.join(CASES))
    ap.add_argument('--iters', type=int, default=CS.ITERS, help='rod iterations (a short run for telemetry)')
    ap.add_argument('--fill', default='', help="fill every root from the guides: naive (harmonic, as the root-pattern "
                    "study) and/or clump (each root takes its nearest guide's shape at its own root), comma-separated")
    ap.add_argument('--gj', type=float, default=None, help='EXPERIMENTAL: a lock\'s twist to bend stiffness ratio (tune)')
    ap.add_argument('--packing', type=float, default=None, help='hair share of a lock\'s volume (curly_study PACKING 0.165)')
    ap.add_argument('--noise', action='store_true', help='per-lock variation (NOISE)')
    ap.add_argument('--cohesion', action='store_true', help='friction between neighbouring locks (lock_cohesion)')
    ap.add_argument('--side', default='', help='the side section takes the face frame finish: set, cut (comma-separated)')
    ap.add_argument('--comb', default='', help="'field': every root combed along the scalp's growth field (no section comb)")
    ap.add_argument('--pattern', default=None, help="the growth field's pattern (root_patterns/study.py), e.g. middle_sweep")
    ap.add_argument('--front', default='', help="front drape: 'ear' splits at the ear; add ',back=left' or ',back=right'")
    ap.add_argument('--phase', type=float, default=None, help='phase spread in turns (tune)')
    ap.add_argument('--full', action='store_true', help='every root a lock (the check the guides are held to)')
    a = ap.parse_args()
    CS.ITERS = a.iters
    global NOISY
    NOISY = a.noise
    global COHESION
    COHESION = a.cohesion
    global SIDE
    SIDE = set(v for v in a.side.split(',') if v)
    global FIELD_COMB
    FIELD_COMB = a.comb == 'field'
    if a.pattern:
        CS.PATTERN = a.pattern
    for v in [v for v in a.front.split(',') if v]:
        if v == 'ear':
            FRONT['split'] = 'ear'
        elif v.startswith('back='):
            FRONT['back'] = v[5:]
    if a.phase is not None:
        NOISE['phase'] = a.phase
    if a.packing is not None:
        CS.PACKING = a.packing
    if a.gj is not None:
        TR.GJ_OVER_EI = a.gj
    CS.RAMP = min(CS.RAMP, max(1, a.iters // 3))
    os.makedirs(a.out, exist_ok=True)
    cache = a.cache or os.path.join(a.out, 'cache')
    t0 = time.time()
    global HEAD_HH
    HEAD_HH = SF.load_head(a.head)
    hk = SC.arr_key(HEAD_HH)
    F = SC.cached(cache, 'scalp', (hk, SC.file_key(SF.__file__)), lambda: RP.stage_scalp(a.head))
    R = SC.cached(cache, 'roots', (SC.arr_key(F['P'], F['density']), SC.fn_key(RP.stage_roots), RP.GUIDE_MM),
                  lambda: RP.stage_roots(F))
    sdf = SC.cached(cache, 'sdf_long', (hk, SC.fn_key(stage_sdf)), lambda: stage_sdf(a.head))
    pat = RP.PATTERNS['straight']
    code = [SC.fn_key(f) for f in (RP.growth, RP.comb, RP.chart, RP.frame, RP.to3d, RP.part_x, RP._noise, RP.stage_walk)]
    Xd = SC.cached(cache, 'walk_straight', (SC.arr_key(R['P']), repr(pat), code), lambda: RP.stage_walk(a.head, R, pat))
    K = a.K
    sel, L1 = SC.cached(cache, 'guides', (SC.arr_key(Xd), K, SC.fn_key(CS.pick_guides), SC.fn_key(RP.graph)),
                       lambda: CS.pick_guides(R, Xd, K))
    if a.full:
        sel, K = np.arange(len(R['P'])), len(R['P'])
    keys = SC.point_keys(R['P'])
    hpg = RP.HAIRS / len(R['P'])
    tr_key = SC.file_key(TR.__file__)
    res = {}
    group = sections(R)
    np.save(os.path.join(a.out, 'sections.npy'), group)
    X0 = None
    for name in a.cases.split(','):
        if CASES[name]['kind'] == 'aimed' and X0 is None:
            sname = 'framed_straight' if CASES[name].get('route') else 'straight'
            k0 = (SC.arr_key(R['P'][sel]), K, straight_key(), tr_key, SC.arr_key(sdf['d']), LENGTH_MM, CS.ITERS,
                  TR.GJ_OVER_EI, CS.PACKING, STAGED, STAGE2_ITERS) + ((SC.fn_key(route), SC.fn_key(sections), (FRONT['split'], FRONT['back'], FIELD_COMB, CS.PATTERN), SC.fn_key(Tuck.__init__), SC.fn_key(Tuck.__call__), SC.fn_key(pushed_mask), (TUCK_TH, TUCK_OUT_MM, TUCK_SLACK, TUCK_K, TUCK_CAP, FRAME_REST_TH, FRAME_REST_OUT_MM), SC.fn_key(Rest.__init__), SC.fn_key(Rest.__call__), (REST_DROP_MM, REST_NODES), SC.fn_key(frame_strip), FRAME_RAD, FRAME_DEPTH_MM, COMB_BIAS, TOP_BIAS, TOP_WANT, TOP_SET_MM, TOP_EXIT_DEG, SKULL_R_MM, SC.fn_key(flat_set), SC.fn_key(with_flat))
                                    if CASES[name].get('route') else ())
            X0, _ = SC.cached(cache, 'hang_%s_K%d_p%g' % (sname, K, CS.PACKING), k0,
                              lambda: hang_case(R, sel, sdf, sname, hpg * len(R['P']) / K, keys[sel], group=group), keep=3)
            np.savez_compressed(os.path.join(a.out, 'settle_%s.npz' % sname), X=X0, P=R['P'][sel], seg=4.0, lock_radius=0.0)
        key = (SC.arr_key(R['P'][sel]), K, CASES[name], SC.fn_key(hang_case), SC.fn_key(set_helix), tr_key,
               SC.arr_key(sdf['d']), LENGTH_MM, SET_ABOVE_SHOULDER_MM, SET_EASE_TURNS, END_FREE_MM, SECTION_MM,
               LOCK_THICK_MM, PHASE_JITTER, CS.ITERS, TR.GJ_OVER_EI, SC.fn_key(bishop_aim), CS.PACKING, STAGED, STAGE2_ITERS, NOISY, NOISE if NOISY else None, COHESION, COH_MATCH, CIRC_AIM, CIRC_FROM, tuple(sorted(SIDE)), SIDE_RAD, NECK_Z, SC.file_key(os.path.join(os.path.dirname(TR.__file__), 'lock_cohesion.py')) if COHESION else None) + \
              ((SC.fn_key(route), SC.fn_key(sections), (FRONT['split'], FRONT['back'], FIELD_COMB, CS.PATTERN), SC.fn_key(Tuck.__init__), SC.fn_key(Tuck.__call__), SC.fn_key(pushed_mask), (TUCK_TH, TUCK_OUT_MM, TUCK_SLACK, TUCK_K, TUCK_CAP, FRAME_REST_TH, FRAME_REST_OUT_MM), SC.fn_key(Rest.__init__), SC.fn_key(Rest.__call__), (REST_DROP_MM, REST_NODES), SC.fn_key(frame_strip), SC.fn_key(hairline_dist), FRAME_CUT_Z, FRAME_LAYER, RHYTHM, FRAME_OUT_FIRST, FRAME_EASE_TURNS, CUT_Z_MM, FRAME_RAD, FRAME_DEPTH_MM, COMB_BIAS, FRAME_SET_Z, TOP_BIAS, TOP_WANT, TOP_SET_MM, TOP_EXIT_DEG, SKULL_R_MM, SC.fn_key(flat_set), SC.fn_key(with_flat))
               if CASES[name].get('route') else ())
        X, rep = SC.cached(cache, 'hang_%s_K%d_gj%g_p%g%s' % (name, K, TR.GJ_OVER_EI, CS.PACKING, ('_noise' if NOISY else '') + ('_coh' if COHESION else '') + ''.join('_' + v for v in sorted(SIDE)) + (('' if FRONT['split'] == 'hairline' and not FRONT['back'] else '_front-%s-%s' % (FRONT['split'], FRONT['back'])) + ('_field' if FIELD_COMB else '') + ('' if CS.PATTERN == 'straight' else '_' + CS.PATTERN))), key,
                           lambda: hang_case(R, sel, sdf, name, hpg * len(R['P']) / K, keys[sel], X0, group), keep=3)
        res[name] = dict(rep={k: v for k, v in rep.items() if not isinstance(v, np.ndarray)})
        np.savez_compressed(os.path.join(a.out, 'settle_%s.npz' % name), X=X, P=R['P'][sel], seg=rep['seg_mm'],
                            lock_radius=rep['lock_radius_mm'])
        print(name, json.dumps(res[name]['rep'], default=str), file=sys.stderr)
        for meth in [m for m in a.fill.split(',') if m] if not a.full else []:
            t1 = time.time()
            Xf = fill(meth, sel, X, R['P'], L1, group if CASES[name].get('route') else None)
            np.savez_compressed(os.path.join(a.out, 'settle_%s_fill_%s.npz' % (name, meth)), X=Xf, P=R['P'],
                                seg=rep['seg_mm'], lock_radius=rep['lock_radius_mm'])
            print('fill', meth, '%.1f s' % (time.time() - t1), file=sys.stderr)
    json.dump(dict(cases=res, stages=SC.report(), seconds=round(time.time() - t0, 1), K=K, roots=len(R['P'])),
              open(os.path.join(a.out, 'solve.json'), 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
