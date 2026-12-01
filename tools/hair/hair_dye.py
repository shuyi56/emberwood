"""Hand-painted colour on a groom: balayage highlights and lowlights, as a per-point dye value the Face Creator's strand
shader reads (hair-fidelity.js, strands.dye and look.dye).

    import hair_dye as HD
    dye, rep = HD.paint(paths, surface, frame, fringe)     # paths: list of (n, 3) arrays in head heights

dye is per point in [-1, 1]: 0 the hair's own tone, +1 fully lifted (look.dye['lift'], a multiplier on the tone per
channel), -1 a full lowlight (look.dye['low']).

John 2026-11-30: "research highlighting and layered dyes then apply". What colourists do, and what is done here:
  - Balayage is painted on the surface of each section and most of the underside "remains untouched by lightener"
    (OpenTextBC, Hair Colour for Hairstylists Level 2, ch. 6 Hair Painting): only the top layer is painted (`surface`,
    the strands that are not the inner mid layer).
  - "The three places the client sees are around the face, on the ends in front and along the part", and "in the
    face-frame sections, you can place the highlights closer to the roots" (behindthechair.com, 11 Tips for Your Best
    Balayage); "the money piece ... is where the client wants to see the most light" (behindthechair.com, 3 Balayage
    Tips for Blended Dimension): the face frame (`frame`) is painted at a higher share (FRAME_SHARE) and from higher
    up (FRAME_START_Z) than the rest (SHARE, START_Z).
  - The stroke starts "in the middle of your section" and is feathered up in finer slices, with the lightener "light
    near the roots and thicker near the ends" (same two sources): the lift grows from its start down over RAMP_HH,
    the start feathered per piece by START_JIT, so no line of demarcation shows.
  - Pieces are thin strips (V, W and half-V shapes in the OpenTextBC figures): a piece here is one lock's strands in a
    PIECE_MM strip round the head at mid-fall, painted or not as a whole.
  - Dimension: darker lowlights woven between the lifts (LOW_SHARE of the unpainted surface pieces), and the root
    left at the base (a shadow root: the shader's own ROOT_DARK).
MEASURED on the reference photo (hair-rebuild/wavy-photo/reference.jpg, boxes of hair only): the base at the jaw
L* 25 (sRGB about #4f3723), the painted pieces L* 45 (#8b6c52); the lighter pieces show from the cheekbone down at the
front and from about the jaw down elsewhere. Part of the photo's difference is light: the lift (LIFT) was first set
to half the measured luminance ratio (2.0) and raised to 2.4 when the strips did not read apart in the creator. STYLE: the shares, the strip width and the lowlight.
"""
import numpy as np

import scalp_field as SF

MM = SF.MM
SHARE = 0.35                   # STYLE: the share of the surface pieces painted
FRAME_SHARE = 0.5              # STYLE: around the face (the money piece; at 0.7 half the front was lifted and read as
                               # one lighter wash, not pieces, first creator shots)
LOW_SHARE = 0.2                # STYLE: of the unpainted surface pieces, this share takes a lowlight
START_Z = 0.20                 # MEASURED (photo): the lift shows from about the jaw line down (HH above the chin)
FRAME_START_Z = 0.42           # MEASURED (photo): around the face from the cheekbone (pupils at 0.53)
LOW_START_Z = 0.30             # STYLE
START_JIT = 0.08               # STYLE: each piece's start up or down by up to this (HH), the feathered stroke
RAMP_HH = 0.30                 # STYLE: from its start to full lift over this (light near the top, saturated at the ends)
SLICE_SHARE = 0.6             # STYLE: of a painted strip's strands, this share takes the lightener, each by 0.45 to 1 of the
                               # full lift. John 2026-12-01 "fix this smearing": every strand of a strip lifted the same read
                               # as one flat smear of colour (the stroke is fed "in finer slices", behindthechair.com, above)
PIECE_MM = 9.0                 # STYLE: a painted strip's width round the head at mid-fall (14 read as a fine wash with every
                               # strand lifted; 20 read as a smudge beside the jaw, John 2026-12-01: narrower)
LIFT = (2.4, 2.3, 2.1)        # MEASURED (half the photo's luminance ratio, 3.0, as a gain on linear RGB) and STYLE
                               # (the hue: a little less red than the base, caramel rather than copper)
LOW = (0.62, 0.62, 0.68)       # STYLE: a lowlight a level down, a touch cooler
ZREAD = -0.1                   # where the strips are read round the head (HH): in the fall


def _hash(v):
    return ((np.asarray(v, np.int64) * 2654435761 + 97531) >> 9) % 1000 / 1000.0


def pieces(paths, lock, seed=11):
    """Each strand's piece: its lock's strands in a PIECE_MM strip round the head at mid-fall (an int key)."""
    arc = np.zeros(len(paths))
    for i, p in enumerate(paths):
        k = int(np.argmin(np.abs(p[:, 2] - ZREAD))) if p[:, 2].min() < ZREAD else len(p) - 1
        r = np.hypot(p[k, 0] - SF.AXIS[0], p[k, 1] - SF.AXIS[1])
        arc[i] = SF.theta(p[k][None])[0] * r / MM
    return np.floor(arc / PIECE_MM).astype(np.int64) * 7919 + np.asarray(lock, np.int64) * 13 + seed


def paint(paths, surface, frame, lock, seed=11):
    """paths: list of point arrays (HH); surface, frame: per strand bools; lock: per strand lock id (-1 none).
    Returns the per-point dye (concatenated as the paths are) and a report."""
    n = len(paths)
    piece = pieces(paths, lock, seed)
    h = _hash(piece); h2 = _hash(piece * 31 + 7)
    share = np.where(frame, FRAME_SHARE, SHARE)
    rng = np.random.default_rng(seed)
    lift = surface & (h < share) & (rng.random(n) < SLICE_SHARE)     # (the strip painted in fine slices, not solid)
    amt = 0.45 + 0.55 * rng.random(n)                                # (and each slice takes the lightener its own way)
    low = surface & ~lift & (h2 < LOW_SHARE)
    z0 = np.where(frame, FRAME_START_Z, START_Z) + START_JIT * (2 * _hash(piece * 17 + 3) - 1)
    out = []
    for i, p in enumerate(paths):
        if lift[i]:
            out.append(amt[i] * SF.sm(z0[i], z0[i] - RAMP_HH, p[:, 2]))
        elif low[i]:
            out.append(-SF.sm(LOW_START_Z, LOW_START_Z - RAMP_HH, p[:, 2]))
        else:
            out.append(np.zeros(len(p)))
    d = np.concatenate(out)
    rep = dict(lifted_strands=int(lift.sum()), lowlight_strands=int(low.sum()), strands=n,
               frame_lifted=int((lift & frame).sum()), frame=int(frame.sum()), points_lifted_over_half=round(float((d > 0.5).mean()), 3))
    return d, rep
