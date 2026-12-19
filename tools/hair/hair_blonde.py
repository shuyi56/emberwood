"""Blonde hair dyed the way a colourist does it, from a natural dark brown: lightened through the underlying pigment,
a shadow root melted in, golden lowlights woven back, and a violet gloss over the lot. The result is a colour per
point of a Face Creator strands asset (strands.col, sRGB bytes) and a porosity per point (strands.por), read by the
creator's strand shader (tools/face-creator/hair-fidelity.js).

    python3 tools/hair/hair_blonde.py ASSET.json OUT_DIR [--name blonde] [--quick]

Writes OUT_DIR/asset-wavyFull-<name>.json (the same groom, the new colour and look), OUT_DIR/swatches.png (the lift
ladder, the toned ladder, root-to-tip strips of each kind of strand, and the colour-map check against skin and the
Warden's clothes, in colour and in grayscale), and OUT_DIR/recipe.json (the recipe, the ladder and the check's
numbers). Stages are cached in OUT_DIR/stages (stage_cache): the pigment fit, the per-point recipe, the swatches.

THE RECIPE (what a colourist does for a level 3 brunette who wants a lived-in blonde, and where each number is from)

 1. Natural: level 3 dark brown, the Warden's creator tone #36251c. Dark brown hair is mostly eumelanin with "a trace
    but constant level of pheomelanin" (Ito & Wakamatsu 2011, J Eur Acad Dermatol Venereol 25:1369, PubMed 22077870).
 2. Lighten (bleach in foils, fine weave, every section; ends heavier). Lightener oxidises the melanin, and
    "pheomelanin in hair is more resistant than eumelanin to oxidative or photo-degradation", the red shift being
    "the breakdown and the solubilization of the pigment particles" (Albrecht et al. 1987, J Soc Cosmet Chem 38:3,
    pp 188-191). So the hair goes through its underlying pigment as it lifts: levels 3-4 red / red-brown, 5 red-orange,
    6 orange, 7 yellow-orange, 8 yellow, 9 pale yellow, 10 extra pale yellow (contributing pigment chart, open-exam-prep
    CA cosmetology 5.1; OpenTextBC Hair Colour for Hairstylists L2 ch. 4 agrees at 7, 8 and 9). Targets: level 9 at
    mid-length, 10 at the ends; the balayage pieces and the face frame (the money piece) a half level higher.
 3. Shadow root: a level 7 neutral (7N, as Faye's level 3 base lifted to 8/9 corrected with 7N/7NA, behindthechair.com
    "6 toning & root smudge tips") over the first 25 mm ("applied to first 3/4 inch - 1 inch at regrowth", OpenTextBC
    ch. 5), melted down to 51 mm at the front and sides and 76 mm at the back ("from the scalp to about 2 inches down
    ... bring it down about 3 inches" in the back, J. Park, behindthechair.com "Rooty blonde blend"), the face frame
    left out (M. Hancock, behindthechair.com "Shadow root + blonde balayage": "face-framing excluded"). Within 2-3 levels
    of the toner (Faye) so no band shows.
 4. Lowlights: a golden demi at level 7 (Hancock's formula C, a golden gloss in foils), woven through: LOW_SHARE of the
    surface, more in the under layer (LOW_SHARE_UNDER) where depth reads best.
 5. Toner: a violet gloss (9V) on the pale yellow, as "at a level 8 yellow, the recommended neutralizing tone is
    violet" (OpenTextBC ch. 4). Porous ends "reject warmth and absorb cool tones", so the ends formula is 15 ml 9V +
    5 ml 9G (3:1 violet to gold) against 20 ml 9V on the mid-lengths (OpenTextBC ch. 4, "Uneven porosity"). The amount
    is solved: the gloss takes the bleached hair back to the chroma of natural (unbleached, eumelanin) blonde at the
    same lightness, so it reads as blonde, not as a yellow cast or a grey.

THE OPTICS
 - Absorption per melanin unit: eumelanin (0.506, 0.841, 1.653), pheomelanin (0.343, 0.733, 1.924) per RGB
   (d'Eon et al. 2011, as Blender's Principled Hair BSDF uses them). Colour from absorption by Chiang et al. 2016
   (c = exp(-sqrt(sigma_a) * D(beta_n)), azimuthal roughness 0.3). The creator shows a hair at A * c + B: B is the
   uncoloured surface reflection (the R lobe is not coloured: Marschner et al. 2003), A the coloured light that has been
   inside the fibre. A, B and the natural eumelanin are fitted to the creator's own tone, so the natural root draws
   exactly as before.
 - The oxidised eumelanin (Albrecht's solubilised pigment, between eumelanin and nothing) is one intermediate species,
   eu -> ox -> colourless at rates 1 and K2. Its absorption, K2, the pheomelanin's rate RHO and its trace amount are
   FITTED to the chart in step 2 (the hue of each level), with the levels equal steps in L* from the natural (L* 16.5)
   to level 10 (L10_STAR). The fit is the chart's, not tuning by eye; its residual is in recipe.json.
 - Melanin removed, light passes the fibre: the TRT glints scale with the fibre's transmittance squared, so the
   blonde's look switches them back on (glint) where the brunette's had them off, at GLINT * the luminance of T^2 at
   level 9 (path of two diameters). The primary highlight stays near white (spec1_hue low).
 - Porosity (bleach damage plus weathering toward the ends, Robbins ch. 5): the toner's uptake rises with it, and the
   shader takes the primary highlight down by look.por_spec * por (a lifted, broken cuticle scatters it).
STYLE (labelled where they are set): the per-foil spread, the shares, the porosity weights, L10_STAR.
"""
import argparse, base64, json, os, sys
import numpy as np
from scipy.optimize import least_squares, brentq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scalp_field as SF, stage_cache as SC

# --- pigments (d'Eon et al. 2011 via Blender's manual) and the artificial dyes (complementary absorbers)
EU = np.array([0.506, 0.841, 1.653])
PH = np.array([0.343, 0.733, 1.924])
VIOLET = np.array([0.35, 1.0, 0.25])     # SOURCED as a rule (violet absorbs yellow-green, its complement: OpenTextBC
GOLD = np.array([0.05, 0.3, 1.0])        # ch. 1 colour wheel); the spectra are complementary-colour assumptions
BLUE = np.array([1.0, 0.55, 0.1])       # blue absorbs orange-red, its complement
_n = lambda v: v / v.mean()
TONER_N, TONER_V = _n(EU), _n(VIOLET)
TONER_G = _n(np.array([0.05, 0.35, 1.0]))    # a golden gloss
TONER_W = _n(np.array([0.05, 0.6, 1.0]))     # a golden-copper gloss (absorbs blue and some green), for the pale
                                             # levels that sit too yellow and too pale for the photo's honey blonde: a
                                             # golden gloss in foils (Hancock's formula C, behindthechair.com). A gold
                                             # alone (0.05, 0.35, 1) left levels 9.5-10 at hue 74 against the photo's 62
                                             # (round 3b, once the renderer was calibrated with render_swatch.py)
TONER = 0.5 * TONER_N + 0.5 * TONER_V          # (for reports: the gloss's mix is solved per dose, Tables._toner)
# (round 3) the gloss as the salon's neutral-violet: 7NV with 9NA (behindthechair.com "Neutral balayage: 6 tips to add
# depth to blondes", formula B): N a neutral (brown, like eumelanin), V violet. The share of violet in it is solved per
# dose with the amount, so the toned hair lands on the photo's chroma (TONER_C) and hue (TONER_H). An ash (blue) share
# drove the hue to 107+ (green, toner_try round 3); all violet to 26-36 (red)
NEUTRAL = EU / EU[0] * 0.506            # an N shade: brown like eumelanin
BETA_N = 0.3                             # Chiang et al. 2016 default azimuthal roughness
TONE = '#36251c'                         # the Warden's creator tone, natural level 3
BLEACH_LAB = (58.6, 9.02, 27.71)          # bleached Caucasian hair, CIELAB (Cosmetics 11(5):150, 2024, "Bleached hair as
                                         # standard template..."): chroma 29 at L* 59. The chart-only fit drew chroma 54
                                         # there, twice the measured: the yellow-green of rounds 1-2 (round 3)
TONER_C = 17.0                           # the toned blonde's chroma: John's reference photo, lit hair, 14-18 (round 3,
                                         # photo-vs-render.png), inside the light-hair cluster of Mengel-From et al. 2009
                                         # (b* 9.7-19.9)
TONER_H_CURVE = ((40.0, 52.0), (55.0, 62.0), (72.0, 75.0))   # the toned hue by the hair's lightness (L*, hue): John's
                                         # photo climbs from 50 in the shade to 60 in the mid tones and 72 in its brightest
                                         # strands (yellow-diagnosis.png); John 2026-12-03 chose "yellow lights, warm shade"
                                         # with "slightly more yellow", so the top is 75. Interpolated, held past the ends
TONER_H = 68.0                           # the toned blonde's hue. John's reference photo, lit hair, 60-63 (round 3); then
                                         # John 2026-12-03 "make it slightly more yellow": 68, the photo's brightest hair
                                         # (p95-p99 hue 65-67) and inside the light-hair cluster of Mengel-From et al. 2009
                                         # (hue about 60-77 from a* 2.3-11, b* 9.7-19.9)
INNER_SLICE = 0.2                        # STYLE: the share of the inner layer in the nape's "paper-thin slices"
                                         # (behindthechair.com "Rooty sandy blonde balayage", step 2); the rest of the
                                         # under-sections stay the natural base ("don't over foil the hair, otherwise you
                                         # will lose dimension", "Neutral balayage" tip 6)
L10_STAR = 88.0                          # STYLE: L* of level 10 (extra pale yellow), the top of the ladder
UP_HUE = {4: 35, 5: 48, 6: 60, 7: 70, 8: 80, 9: 88, 10: 92}   # the chart's names as Lab hue angles: red 35,
UP_NAME = {3: 'natural dark brown', 4: 'red', 5: 'red-orange', 6: 'orange', 7: 'yellow-orange', 8: 'yellow',
           9: 'pale yellow', 10: 'extra pale yellow'}             # red-orange 48, orange 60, yellow 85-92

# --- the recipe (step numbers as in the docstring)
DROP_MM = 3.0            # STYLE: the foils start this far off the scalp
LIFT_SHIFT = 1.0        # John 2026-12-03 chose "match the photo's lightness": every lift target this many levels up from
                        # round 3's (8 / 9 / 8.5 / 8.8 / 7.5, set after "too light" while the model still washed the
                        # colour out), measured against the photo's lightness on the mannequin-head render. It also takes
                        # the under layer out of level 7's orange, which the capped gloss left salmon-pink (round 3)
LV_MID, LV_END = 8.0 + LIFT_SHIFT, min(10.0, 9.0 + LIFT_SHIFT)
LV_PIECE, LV_FRAME, LV_UNDER = (min(10.0, v + LIFT_SHIFT) for v in (8.5, 8.8, 7.5))   # pieces, face frame, under layer
FOIL_SPREAD = 0.35       # STYLE: each foil packet lifts its own way (saturation, timing), +- levels
END_FROM = 0.55          # STYLE: the ends' extra lift grows from this share of the length
ROOT_FULL_MM, MELT_FRONT_MM, MELT_BACK_MM = 25.0, 51.0, 76.0     # OpenTextBC; Park (2 in front/sides, 3 in back)
MELT_JIT = 0.3          # STYLE: each strand's smudge length +-30%: a flat 76 mm edge drew a band across the back (draft r2)
FRAME_ROOT_MM = 8.0      # STYLE: the face frame left out of the smudge: only a touch at the very root
ROOT_LV, LOW_LV = 6.0, 7.0                        # 6NV shadow root over a filler (within 2-3 levels of the gloss, Faye); lowlights
                                                  # at 7 (7NW: ROOT_DYE, LOW_DYE; round 3 was 7NV + 7NA, behindthechair.com "Neutral balayage" tip 5)
LOW_SHARE, LOW_SHARE_UNDER = 0.15, 0.35           # STYLE
# the shadow root and the lowlights: N with gold-copper (W) and a touch of violet (V) over the filler, not N alone or ash.
# N alone on lifted hair came out hue 78-82 (khaki), 7NV + 7NA hue 62 at chroma 10 (mushroom): neutral or cool brown over
# a pale yellow canvas goes green or muddy (OpenTextBC Hair Colour level 2, ch. 7 "Corrective colour": blue + yellow =
# green; behindthechair.com "Why filling blonde hair is a must before going darker": fades "green, mushroom brown").
# Round 3g tried N + half W: hue right (59-61) but chroma 26 (photo 17), the root read salmon. The shares below are
# solved (fill_test3) for the photo's hue and chroma at the root's and the lowlights' lightness: hue 59 C 17 at L* 47
# (level 6), hue 61 C 17.5 at L* 57 (level 7). The root's warmth comes from the filler, so it wants no copper and a
# violet touch to hold the chroma down (an NV / NB root); the lowlights want the copper.
ROOT_DYE = 0.725 * _n(EU) + 0.05 * TONER_W + 0.225 * _n(VIOLET)
LOW_DYE = 0.575 * _n(EU) + 0.35 * TONER_W + 0.075 * _n(VIOLET)
FILL_LEVELS = 2          # before going darker the lifted hair is filled back to its underlying pigment "two levels lighter than our
                         # target" (OpenTextBC ch. 7, tint-back): the root (6) is filled to 8, the lowlights (7) to 9
END_TONER_GOLD = 0.25    # 5 ml 9G in 20 ml (OpenTextBC)
TONER_MAX_DROP = 1.0    # a level 9 gloss on level 9-10 hair: at most a level down (STYLE bound)
POR_UPTAKE = 0.5         # STYLE: toner taken up by fully porous hair against average
TONER_JIT = 0.15         # STYLE: uneven porosity strand to strand
POR_SPEC = 0.45          # STYLE: the primary highlight lost on fully porous hair
CAP_FROM_MM, CAP_TO_MM = 10.0, 40.0   # STYLE: the root zone whose mean colour the cap takes
FRAME_DEG = 60.0         # the face frame: strands whose root lies within this of the front, beside the face


def D(bn):
    return 5.969 - 0.215 * bn + 2.532 * bn ** 2 - 10.73 * bn ** 3 + 5.574 * bn ** 4 + 0.245 * bn ** 5


def albedo(sig):
    return np.exp(-np.sqrt(np.maximum(sig, 0)) * D(BETA_N))


def s2l(c):
    c = np.asarray(c, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def l2s(l):
    l = np.clip(l, 0, 1)
    return np.where(l <= 0.0031308, 12.92 * l, 1.055 * l ** (1 / 2.4) - 0.055) * 255


def lab(lin):
    lin = np.asarray(lin, float)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = (lin @ M.T) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def hexlin(h):
    return s2l([int(h[i:i + 2], 16) for i in (1, 3, 5)])


class Pigment:
    """The fitted model: sigma(x) for a lift dose x, and how the creator draws a sigma."""
    def __init__(self, par, tone=TONE):
        self.par = np.asarray(par)
        self.ox = np.exp(par[0:3]); self.k2 = np.exp(par[3]); self.rho = np.exp(par[4]); self.p0 = np.exp(par[5])
        t = hexlin(tone)
        r = lambda v: np.log(v[1] * albedo(v[0] * EU + self.p0 * PH) + v[2]) - np.log(t)
        self.e0, self.A, self.B = least_squares(r, [1.0, 2, 0.01], bounds=([0.05, 0.05, 0], [10, 1000, 0.05])).x
        self.L3 = float(lab(t)[0])

    def sigma(self, x):
        x = np.asarray(x, float)[..., None]
        k2 = self.k2 if abs(self.k2 - 1) > 1e-6 else 1 + 1e-6
        eu = self.e0 * np.exp(-x); ox = self.e0 * (np.exp(-x) - np.exp(-k2 * x)) / (k2 - 1)
        return eu * EU + ox * self.ox + self.p0 * np.exp(-self.rho * x) * PH

    def show(self, sig):
        return self.A * albedo(sig) + self.B

    def level_L(self, lv):
        return self.L3 + (np.asarray(lv, float) - 3) * (L10_STAR - self.L3) / 7


def fit_pigment(tone=TONE):
    """Fit the oxidised eumelanin's absorption, K2, RHO and the trace pheomelanin to the underlying pigment chart."""
    def cost(par):
        P = Pigment(par, tone); err = []
        for lv, h in UP_HUE.items():
            try:
                x = brentq(lambda x: lab(P.show(P.sigma(x)))[0] - P.level_L(lv), 0, 40)
            except ValueError:
                err.append(10.0); continue
            L = lab(P.show(P.sigma(x))); err.append((np.degrees(np.arctan2(L[2], L[1])) - h) / 5)
        try:                                      # (round 3) the bleached hair's measured chroma at its lightness
            x = brentq(lambda x: lab(P.show(P.sigma(x)))[0] - BLEACH_LAB[0], 0, 40); L = lab(P.show(P.sigma(x)))
            err.append((np.hypot(L[1], L[2]) - np.hypot(*BLEACH_LAB[1:])) / 3)
        except ValueError:
            err.append(10.0)
        return np.array(err)
    best = None
    for s in range(12):
        g = np.random.default_rng(s)
        p0 = np.r_[np.log(g.uniform(0.2, 3, 3)), np.log(g.uniform(0.2, 3)), np.log(g.uniform(0.1, 0.8)), np.log(g.uniform(0.02, 0.5))]
        r = least_squares(cost, p0, bounds=(np.r_[[-4] * 3, -3, -4, -5], np.r_[[3] * 3, 3, 0, 0]))
        if best is None or r.cost < best.cost:
            best = r
    return best.x, float(best.cost)


class Tables:
    """Everything per lift dose, on a grid, so a groom's 600k points are interpolated, not solved."""
    def __init__(self, P, n=600):
        self.P = P
        self.x = np.linspace(0, 40, n)
        Ls = lab(P.show(P.sigma(self.x)))[:, 0]
        self.Lx = np.maximum.accumulate(Ls)
        lv = np.arange(3, 10.001, 0.05)
        self.lv = lv; self.x_of_lv = np.interp(P.level_L(lv), self.Lx, self.x)
        self.x_of_lv[0] = 0.0          # (level 3 is the untouched hair; the first dose darkens a little as ox forms)
        # natural blonde (eumelanin and its trace pheomelanin, never bleached): chroma by lightness
        e = np.linspace(P.e0, 0, 400)[:, None]
        nat = lab(P.show(e * EU + P.p0 * PH)); o = np.argsort(nat[:, 0])
        self.natL, self.natC = nat[o, 0], np.hypot(nat[o, 1], nat[o, 2])
        self.dep_root = self._deposit(ROOT_DYE, ROOT_LV)
        self.dep_low = self._deposit(LOW_DYE, LOW_LV)
        self.ton_mid, self.f_mid, self.w_mid = self._toner(0.0)
        self.ton_end, self.f_end, self.w_end = self._toner(END_TONER_GOLD)

    def _deposit(self, dye, lv):
        """The amount of a deposit-only dye that takes hair at each dose down to level lv (0 where it is darker)."""
        P, tgt = self.P, self.P.level_L(lv); out = np.zeros_like(self.x)
        for i, x in enumerate(self.x):
            s = P.sigma(x)
            f = lambda a: lab(P.show(s + a * dye))[0] - tgt
            out[i] = 0.0 if f(0) <= 0 else brentq(f, 0, 50)
        return out

    def _toner(self, gold):
        """The gloss per dose: the amount and the share f of (1 - |f|) N + |f| V (f > 0) or W (f < 0), plus the ends' gold, that take
        bleached hair nearest TONER_H and TONER_C (a little amount is preferred). A toner is a level 9 demi: it may take the hair down by at
        most TONER_MAX_DROP levels, so the amount stops there."""
        P = self.P; amt = np.zeros_like(self.x); fr = np.zeros_like(self.x); cw = np.zeros_like(self.x); step = (L10_STAR - P.L3) / 7
        fs = np.linspace(-1, 1, 41)                     # (f < 0: the warm side, f > 0: the violet)
        ws = np.linspace(0, 1, 5)                       # the warm side's copper share against gold (TONER_G to TONER_W)
        for i, x in enumerate(self.x):
            s = P.sigma(x); L0 = lab(P.show(s))[0]
            Ht = float(np.interp(L0 - 0.5 * TONER_MAX_DROP * step, *zip(*TONER_H_CURVE)))   # (at about the toned lightness)
            best = None
            for f, w in [(f, w) for f in fs for w in (ws if f < 0 else ws[:1])]:
                warm = (1 - w) * TONER_G + w * TONER_W
                dye = (1 - gold) * ((1 - abs(f)) * TONER_N + abs(f) * (TONER_V if f > 0 else warm)) + gold * GOLD
                LC = lambda a: lab(P.show(s + a * dye))
                Ld = lambda a: L0 - LC(a)[0] - TONER_MAX_DROP * step
                amax = brentq(Ld, 0, 50) if Ld(50) > 0 else 50.0
                for a in np.linspace(0, amax, 41):        # (the hue nearest TONER_H, the chroma no more than TONER_C)
                    Lt = LC(a); C = np.hypot(Lt[1], Lt[2])
                    err = abs((np.degrees(np.arctan2(Lt[2], Lt[1])) - Ht + 180) % 360 - 180) + 2 * abs(C - TONER_C) + 0.5 * a
                    if best is None or err < best[2]:
                        best = (a, f, err, w)
            amt[i], fr[i], cw[i] = best[0], best[1], best[3]
        return amt, fr, cw

    def dye(self, x, end):
        """The gloss's absorption per unit amount at dose x (mid-lengths, or the ends with their gold)."""
        f = self.at(self.f_end if end else self.f_mid, x)[..., None]
        g = END_TONER_GOLD if end else 0.0
        w = self.at(self.w_end if end else self.w_mid, x)[..., None]
        side = np.where(f > 0, 1.0, 0.0) * TONER_V + np.where(f > 0, 0.0, 1.0) * ((1 - w) * TONER_G + w * TONER_W)
        return (1 - g) * ((1 - np.abs(f)) * TONER_N + np.abs(f) * side) + g * GOLD

    def at(self, tab, x):
        return np.interp(x, self.x, tab)


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def decode(asset):
    S = asset['strands']; b = lambda k: base64.b64decode(S[k])
    cnt = np.frombuffer(b('counts'), np.uint16).astype(int)
    pos = np.frombuffer(b('pos'), np.int16).reshape(-1, 3) * S['q']
    dye = (np.frombuffer(b('dye'), np.uint8).astype(float) - 128) / 127 if 'dye' in S else np.zeros(len(pos))
    ao = np.frombuffer(b('ao'), np.uint8) / 255 if 'ao' in S else np.ones(len(pos))
    return cnt, pos, dye, ao


def tier_of(asset):
    S = asset['strands']
    return np.frombuffer(base64.b64decode(S['tier']), np.uint8).astype(bool) if 'tier' in S else None


def strand_info(cnt, pos, dye, ao, inner=None):
    """Per point: mm from the root, share of the length; per strand: its kind, all from the groom itself."""
    st = np.r_[0, np.cumsum(cnt)[:-1]]
    sid = np.repeat(np.arange(len(cnt)), cnt)
    seg = np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1)]
    seg[st] = 0
    arc = np.cumsum(seg); arc -= np.repeat(arc[st], cnt); arc_mm = arc / SF.MM
    Lmm = np.maximum(np.repeat(arc_mm[st + cnt - 1], cnt), 1e-6); t = arc_mm / Lmm
    th = np.degrees(SF.theta(pos[st]))
    mid = st + cnt // 2
    frame = (np.abs(th) < FRAME_DEG) & (pos[mid, 2] < 0.6)
    under = ao[mid] < np.percentile(ao[mid], 35)
    dmax = np.maximum.reduceat(dye, st); dmin = np.minimum.reduceat(dye, st)
    piece = dmax > 0.3; lowpiece = dmin < -0.3
    inner = np.zeros(len(cnt), bool) if inner is None else np.asarray(inner, bool)   # (inner_layer.py's tier)
    frame &= ~inner; piece &= ~inner; lowpiece &= ~inner
    return dict(sid=sid, arc=arc_mm, t=t, th=th, frame=frame, under=under | inner, piece=piece, lowpiece=lowpiece,
                inner=inner, n=len(cnt))


def recipe(info, T, seed=7, lv_add=None):
    """The colour and porosity of every point, and the report. lv_add (optional, per point): levels added to each point's lift
    before the drop off the scalp, for placement painted along a strand (thick_waves/blonde.py's wave-crest paint)."""
    g = np.random.default_rng(seed); n = info['n']; sid, s, t = info['sid'], info['arc'], info['t']
    fr, un, pc = info['frame'], info['under'], info['piece']
    lv_mid = np.where(fr, LV_FRAME, np.where(pc, LV_PIECE, np.where(un, LV_UNDER, LV_MID))) + FOIL_SPREAD * (2 * g.random(n) - 1)
    # the inner layer: the natural base, but for the nape's paper-thin slices (INNER_SLICE), lifted as the under layer
    inn = info.get('inner', np.zeros(n, bool)); base = inn & (g.random(n) >= INNER_SLICE)
    lv_mid = np.where(base, 3.0, lv_mid)
    lv = lv_mid[sid] + (LV_END - LV_MID) * SF.sm(END_FROM, 1.0, t) * ~base[sid]
    if lv_add is not None:
        lv = np.clip(lv + lv_add * ~base[sid], 3.0, 10.0)
    lv = 3 + (np.minimum(lv, 10.0) - 3) * SF.sm(DROP_MM, 2 * DROP_MM, s)          # (the foil's drop off the scalp)
    x = np.interp(lv, T.lv, T.x_of_lv)
    # 3. shadow root: full to 25 mm, melted to 51 mm (front, sides) to 76 mm (back); the face frame left out
    melt = MELT_FRONT_MM + (MELT_BACK_MM - MELT_FRONT_MM) * SF.sm(90, 150, np.abs(info['th']))
    full = np.where(fr, 0.4 * FRAME_ROOT_MM, ROOT_FULL_MM); melt = np.where(fr, FRAME_ROOT_MM, melt)
    mj = 1 + MELT_JIT * (2 * g.random(n) - 1)        # (melted by hand, strand by strand: no line of demarcation)
    wr = (1 - SF.sm((full * mj)[sid], (melt * mj)[sid], s)) * ~base[sid]
    # 4. lowlights, woven (and the groom's own lowlight pieces)
    low = (g.random(n) < np.where(un, LOW_SHARE_UNDER, LOW_SHARE)) | info['lowpiece']
    low &= ~fr & ~base
    wl = low[sid] * SF.sm(ROOT_FULL_MM * 0.6, ROOT_FULL_MM * 1.4, s)
    # 5. porosity, toner
    por = np.clip(0.5 * (lv - 3) / 7 + 0.5 * SF.sm(0.3, 1.0, t), 0, 1)
    up = (1 + POR_UPTAKE * por) * (1 + TONER_JIT * (2 * g.random(n) - 1))[sid]
    we = SF.sm(END_FROM, 1.0, t)
    P = T.P
    # the filler: where the root or a lowlight goes on, the hair carries the underlying pigment of FILL_LEVELS over the target
    xr = np.minimum(x, np.interp(ROOT_LV + FILL_LEVELS, T.lv, T.x_of_lv)); xl = np.minimum(x, np.interp(LOW_LV + FILL_LEVELS, T.lv, T.x_of_lv))
    wlo = wl * (1 - wr)
    x = x - wr * (x - xr) - wlo * (x - xl)
    sig = P.sigma(x)
    sig = sig + (wr * T.at(T.dep_root, x))[:, None] * ROOT_DYE
    sig = sig + (wlo * T.at(T.dep_low, x))[:, None] * LOW_DYE
    tm, te = T.at(T.ton_mid, x), T.at(T.ton_end, x)
    ton = (up * (1 - wr) * (1 - we) * tm)[:, None] * T.dye(x, False) + (up * (1 - wr) * we * te)[:, None] * T.dye(x, True)
    sig = sig + ton
    col = P.show(sig)
    L = lab(col)
    rep = dict(strands=n, inner=int(inn.sum()), inner_base=int(base.sum()), frame=int(fr.sum()), under=int(un.sum()), pieces=int(pc.sum()), lowlights=int(low.sum()),
               level_mid_mean=round(float(lv_mid.mean()), 2),
               L_root_mean=round(float(L[s < 15, 0].mean()), 1), L_mid_mean=round(float(L[(t > 0.4) & (t < 0.6), 0].mean()), 1),
               L_end_mean=round(float(L[t > 0.9, 0].mean()), 1), por_mean=round(float(por.mean()), 3))
    return col, por, rep, sig


def make_asset(asset, col, por, P, name, cap_col):
    """The asset with the dye: strands.col (sRGB bytes per point), strands.por, and the blonde's look."""
    A = json.loads(json.dumps({k: v for k, v in asset.items() if k != 'strands'}))
    S = dict(asset['strands'])
    S['col'] = b64(np.round(l2s(col)).astype(np.uint8)); S['por'] = b64(np.round(por * 255).astype(np.uint8))
    S.pop('dye', None)
    lk = A.setdefault('look', {}); lk.pop('dye', None)
    # the TRT glints by the fibre's transmittance squared at level 9, two diameters' path (see the docstring)
    x9 = brentq(lambda x: lab(P.show(P.sigma(x)))[0] - P.level_L(9), 0, 40)
    T2 = np.exp(-2 * 2 * P.sigma(x9)); T2n = np.exp(-2 * 2 * P.sigma(0))
    Y = lambda v: float(v @ np.array([0.2126, 0.7152, 0.0722]))
    # (glint_hue 0.8: TRT light crosses the fibre twice and carries its colour, Marschner et al. 2003 sect. 5.2.3; at
    # 0.5 the glints read white over the blonde and washed it out, John 2026-12-02 "too washed")
    lk.update(glint=round(0.5 * Y(T2), 3), glint_hue=0.8, spec1_hue=0.35, por_spec=POR_SPEC,
              cap_col='#%02x%02x%02x' % tuple(int(round(u)) for u in l2s(cap_col)))   # (the cap: the dyed root zone's colour)
    A['dye_recipe'] = dict(name=name, builder='tools/hair/hair_blonde.py', glint_T2=[round(Y(T2n), 4), round(Y(T2), 4)])
    A['strands'] = S
    return A


SKIN = '#efcfb9'
NEIGH = {'skin (Warden)': SKIN, 'robe #2e1d33': '#2e1d33', 'cape #23162a': '#23162a', 'robe trim #9c7c45': '#9c7c45',
         'cape lining #8e2b22': '#8e2b22', 'backdrop': '#252a28'}


def colour_check(hair):
    """Each hair tone against its neighbours: L gap, dE, hue gap, grayscale gap (colorcheck.py's limits)."""
    out = []
    for hn, hl in hair.items():
        Lh = lab(hl)
        for nn, nh in NEIGH.items():
            Ln = lab(hexlin(nh)); dL = abs(Lh[0] - Ln[0]); dE = float(np.linalg.norm(Lh - Ln))
            hg = abs((np.degrees(np.arctan2(Lh[2], Lh[1])) - np.degrees(np.arctan2(Ln[2], Ln[1])) + 180) % 360 - 180)
            gy = abs(float(hl @ [0.2126, 0.7152, 0.0722]) - float(hexlin(nh) @ [0.2126, 0.7152, 0.0722])) * 100
            ok = (dL >= 12 or dE >= 25) and (dL >= 25 or hg >= 20) and gy >= 6
            out.append(dict(hair=hn, other=nn, dL=round(float(dL), 1), dE=round(dE, 1), hue_gap=round(float(hg), 0),
                            gray_gap=round(gy, 1), ok=bool(ok)))
    return out


def swatches(P, T, strips, check, path):
    from PIL import Image, ImageDraw
    W, sw, H = 1500, 80, 0
    rows = []
    lvs = list(range(3, 11))
    lad = [P.show(P.sigma(np.interp(v, T.lv, T.x_of_lv))) for v in lvs]
    ton = [P.show(P.sigma(x) + T.at(T.ton_mid, x) * T.dye(x, False)) for x in [np.interp(v, T.lv, T.x_of_lv) for v in lvs]]
    im = Image.new('RGB', (W, 1250), (37, 42, 40)); d = ImageDraw.Draw(im)
    y = 10
    d.text((10, y), 'Lightening a natural level 3 through its underlying pigment (fitted to the chart), untoned', fill=(230, 230, 230)); y += 18
    for half in (False, True):
        for i, (v, c) in enumerate(zip(lvs, lad)):
            cc = tuple(int(u) for u in l2s(c)); cc = (int(lab(c)[0] * 2.55),) * 3 if half else cc
            d.rectangle([10 + i * 175, y, 175 + i * 175, y + 60], fill=cc)
            if not half:
                d.text((12 + i * 175, y + 62), 'L%d %s' % (v, UP_NAME[v]), fill=(230, 230, 230))
        y += 80
    d.text((10, y), 'After the gloss (neutral-violet or golden, solved to the reference photo hue and chroma, at most a level down)', fill=(230, 230, 230)); y += 18
    for i, c in enumerate(ton):
        d.rectangle([10 + i * 175, y, 175 + i * 175, y + 60], fill=tuple(int(u) for u in l2s(c)))
    y += 80
    d.text((10, y), 'Root to tip (left to right): one strand of each kind, colour and grayscale', fill=(230, 230, 230)); y += 18
    for nm, c in strips:
        n = len(c); xs = np.linspace(0, n - 1, 1200).astype(int)
        for j, k in enumerate(xs):
            d.line([250 + j, y, 250 + j, y + 22], fill=tuple(int(u) for u in l2s(c[k])))
            g = int(np.clip(lab(c[k])[0] * 2.55, 0, 255)); d.line([250 + j, y + 24, 250 + j, y + 34], fill=(g, g, g))
        d.text((10, y + 8), nm, fill=(230, 230, 230)); y += 42
    y += 8
    d.text((10, y), 'Colour-map check: hair tone (left) against each neighbour; red = flagged', fill=(230, 230, 230)); y += 18
    for r in check:
        okc = (140, 200, 140) if r['ok'] else (240, 110, 110)
        d.text((10, y), '%-16s vs %-20s dL %5.1f  dE %5.1f  hue %4.0f  gray %5.1f  %s' % (r['hair'], r['other'], r['dL'], r['dE'], r['hue_gap'], r['gray_gap'], 'ok' if r['ok'] else 'FLAG'), fill=okc)
        y += 14
    im = im.crop((0, 0, W, y + 10)); im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('asset'); ap.add_argument('out'); ap.add_argument('--name', default='blonde')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); cache = os.path.join(a.out, 'stages')
    code = SC.file_key(os.path.abspath(__file__))
    import inspect
    pkey = [SC.src_key(inspect.getsource(f)) for f in (fit_pigment, Pigment, albedo, D, lab, hexlin)]
    par, fcost = SC.cached(cache, 'pigment', (pkey, BLEACH_LAB, TONE, L10_STAR, BETA_N, list(EU), list(PH), sorted(UP_HUE.items())), fit_pigment, keep=4)
    P = Pigment(par)
    T = SC.cached(cache, 'tables', (code, list(np.round(par, 6))), lambda: Tables(P), keep=4); T.P = P
    akey = SC.arr_key(np.frombuffer(open(a.asset, 'rb').read(), np.uint8))
    asset = json.load(open(a.asset))
    cnt, pos, dye, ao = decode(asset)
    info = SC.cached(cache, 'groom', (akey, code), lambda: strand_info(cnt, pos, dye, ao, tier_of(asset)), keep=4)
    col, por, rep, _sig = SC.cached(cache, 'recipe', (akey, code, list(np.round(par, 6))), lambda: recipe(info, T), keep=4)
    st = np.r_[0, np.cumsum(cnt)[:-1]]
    def pick(mask):
        # (the lightest at mid-length of the mask's 40 longest strands: a lifted one, not a woven-back lowlight)
        ii = np.argsort(-(cnt * mask))[:40]
        i = int(ii[np.argmax([lab(col[st[k] + cnt[k] // 2])[0] for k in ii])]); return col[st[i]:st[i] + cnt[i]]
    kinds = [('lowlight (woven back)', None), ('highlight', ~info['frame'] & ~info['under'] & ~info['piece']), ('balayage piece', info['piece'] & ~info['frame']),
             ('face frame', info['frame']), ('under layer', info['under'] & ~info['frame'])]
    lowm = np.zeros(len(cnt), bool); lowm[np.argsort(-(cnt * ~info['frame']))[:400]] = True
    Lmid = np.array([lab(col[st[k] + cnt[k] // 2])[0] for k in np.where(lowm)[0]])
    ilow = np.where(lowm)[0][np.argmin(Lmid)]
    strips = [(nm, pick(m) if m is not None else col[st[ilow]:st[ilow] + cnt[ilow]]) for nm, m in kinds]
    sel = lambda m: col[m].mean(0)
    hair = {'root (0-15 mm)': sel(info['arc'] < 15), 'mid-length': sel((info['t'] > 0.4) & (info['t'] < 0.6)),
            'ends': sel(info['t'] > 0.9)}
    check = colour_check(hair)
    swatches(P, T, strips, check, os.path.join(a.out, 'swatches.png'))
    cap = col[(info['arc'] > CAP_FROM_MM) & (info['arc'] < CAP_TO_MM)].mean(0)
    A = make_asset(asset, col, por, P, a.name, cap)
    outp = os.path.join(a.out, 'asset-wavyFull-%s.json' % a.name)
    json.dump(A, open(outp, 'w'), separators=(',', ':'))
    ladder = []
    for v in range(3, 11):
        x = float(np.interp(v, T.lv, T.x_of_lv)); c = P.show(P.sigma(x)); L = lab(c)
        ct = P.show(P.sigma(x) + T.at(T.ton_mid, x) * T.dye(x, False)); Lt = lab(ct)
        ladder.append(dict(level=v, pigment=UP_NAME[v], dose=round(x, 2), srgb='#%02x%02x%02x' % tuple(int(u) for u in l2s(c)),
                           L=round(float(L[0]), 1), C=round(float(np.hypot(L[1], L[2])), 1), hue=round(float(np.degrees(np.arctan2(L[2], L[1]))), 0),
                           toned='#%02x%02x%02x' % tuple(int(u) for u in l2s(ct)), toned_C=round(float(np.hypot(Lt[1], Lt[2])), 1)))
    json.dump(dict(fit=dict(par=list(map(float, par)), cost=fcost, e0=P.e0, A=P.A, B=P.B, ox=list(P.ox), k2=P.k2, rho=P.rho, p0=P.p0),
                   ladder=ladder, report=rep, check=check, look=A['look'], dye_recipe=A['dye_recipe'], stages=SC.report()),
              open(os.path.join(a.out, 'recipe.json'), 'w'), indent=1)
    print(json.dumps(dict(report=rep, stages=SC.report(), flags=[c for c in check if not c['ok']]), indent=1))
    print(outp)


if __name__ == '__main__':
    main()
